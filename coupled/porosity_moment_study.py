#!/usr/bin/env python3
"""Fixed-shape porosity x angle-of-attack sweep for the 6 m2 closed circular canopy.

Isolates the aerodynamic stability bifurcation dm_z/dalpha(0) as a function of
fabric permeability (0 to 274 CFM at 124.5 Pa, similarity-scaled from Rysev 1981
fabric 56011P: D = 33.2 m/s, Cw = 28.65) on a single rigid inflated geometry
(8928/a00 rotated around the confluence, matching fixed_shape_study.py).

Single-sbatch cluster workflow:
  - 6 porosity levels x 6 angles (0, 10, 20, 30, 40, 45 deg) = 36 array tasks
  - Strictly <= 3 nodes x 72 cores (`--array=0-35%3`)
  - OpenFOAM 2212 startup stability controls (`--relax=0.5 --non-ortho=2 --fabric-relax=0.1`)
    with one automatic gentle retry (`--relax=0.4 --fabric-relax=0.05`) if simpleFoam fails
  - Per-case meridian-band (tau) and windward/leeward moment & pressure breakdown
  - Atomic POSIX mkdir setup & archiving locks, squeue fallback, SIGTERM handling,
    and mail-ready outer .zip <= 32 MB with SHA256SUMS*.txt inside.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

NAME = "nos6_held"
RHO = 1.225
SPEED = 30.0
NU = 1.46e-5
D0 = float(math.sqrt(24.0 / math.pi))
S0 = 6.0
CORD_MM = 3.2
CORD_CD = 1.2
TURBULENCE_LENGTH = 1.24

# Base fabric law: Rysev (1981) fabric 56011P (cw0 = 57.3, d* = 1.26e-5 m, nu = 1.46e-5 m2/s)
# dp / rho = D * Un + Cw * |Un| * Un
BASE_D = 33.2
BASE_CW = 28.65
CFM_DP_PA = 124.5       # 0.5 in H2O standard permeability test pressure drop
CFM_TO_MS = 0.00508     # 1 ft3/(ft2*min) = 0.3048 / 60 m/s
GOST_DP_PA = 49.03325   # 5 mm H2O (50 Pa nominal in Nosarev / Rysev)

ANGLES_DEG: tuple[int, ...] = (0, 10, 20, 30, 40, 45)
TAU_EDGES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

PRUNE_DIRS = {
    "polyMesh",
    "dynamicCode",
    "0_uniform_backup",
    "__pycache__",
    "code",
}
SKIP_EXTS = {
    ".stl", ".obj", ".png", ".svg", ".pdf", ".gif",
    ".zip", ".gz", ".tar", ".o", ".dep", ".pyc",
}
KEEP_EXTS = {
    ".json", ".csv", ".md", ".txt", ".dat", ".npy",
    ".done", ".failed", ".fixed",
}
KEEP_NAMES = {
    "driver.log", "solve.log", "cords",
    "transportProperties", "turbulenceProperties",
}

DEFAULT_ITERS = 2400
DEFAULT_LIMIT_BYTES = 34_500_000
DEFAULT_PART_BYTES = 34_000_000
STALE_LOCK_SECONDS = 1800.0


def validate_iters(iters: int) -> int:
    """Require steady SIMPLEC iteration count to be a positive multiple of 200 = lcm(8, 25).

    coupled.py sets ``writeInterval = max(ITERS // 8, 1)`` for volume fields and
    ``writeInterval = 25`` for the ``forces`` functionObject. run_guard.check_cfd()
    requires both volume fields and force.dat/moment.dat to contain ``ITERS`` exactly
    (2500 failed because 2500 % 8 != 0; 2400 satisfies both 2400 % 8 == 0 and 2400 % 25 == 0).
    """
    val = int(iters)
    if val < 200 or val % 200 != 0:
        raise ValueError(
            f"Steady ITERS must be an integer >= 200 and divisible by 200 = lcm(8, 25) "
            f"(got {iters!r}); use e.g. 2400, 2600, 3000, or 3200."
        )
    return val


def simplefoam_ended_cleanly(log_path: Path) -> bool:
    """Return True if log.simpleFoam finished cleanly without fatal errors or NaN."""
    if not log_path.is_file():
        return False
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if "FOAM FATAL" in text or re.search(r"\b(?:nan|infinity)\b", text, re.I):
        return False
    return bool(re.search(r"^\s*End\s*$", text, re.M))


@dataclass(frozen=True)
class PorosityLevel:
    key: str
    label: str
    canopy_model: str      # "wall" | "fabric"
    target_cfm: float
    scale_factor: float
    D: float | None
    Cw: float | None
    w50_l_m2_s: float
    c_eff_30ms: float
    reference_note: str


@dataclass(frozen=True)
class StudyTask:
    index: int
    task_id: str
    porosity_key: str
    angle_deg: int
    canopy_model: str
    target_cfm: float
    D: float | None
    Cw: float | None
    c_eff_30ms: float


def fabric_speed(dp_pa: float, D: float, Cw: float, rho: float = RHO) -> float:
    """Invert dp / rho = D * u + Cw * |u| * u for normal velocity u [m/s]."""
    if dp_pa == 0.0:
        return 0.0
    sign = 1.0 if dp_pa > 0.0 else -1.0
    kin_dp = abs(dp_pa) / rho
    if Cw > 0.0:
        u = 2.0 * kin_dp / (D + math.sqrt(D * D + 4.0 * Cw * kin_dp))
    else:
        u = kin_dp / D
    return sign * u


def cfm_of(D: float, Cw: float, rho: float = RHO) -> float:
    """Standard permeability in CFM (ft3/(ft2*min)) at 0.5 in H2O (124.5 Pa)."""
    return fabric_speed(CFM_DP_PA, D, Cw, rho) / CFM_TO_MS


def scale_fabric_law(target_cfm: float) -> tuple[float, float, float]:
    """Scale (BASE_D, BASE_CW) so u(dp) = f * u_base(dp) identically at all dp.

    Because (D/f)*(f*u) + (Cw/f^2)*(f*u)^2 = D*u + Cw*u^2, the functional shape
    of the Darcy-Forchheimer curve is preserved while permeability scales by f.
    """
    if not math.isfinite(target_cfm) or target_cfm <= 0.0:
        raise ValueError(f"target_cfm must be finite and positive, got {target_cfm!r}")
    base_cfm = cfm_of(BASE_D, BASE_CW)
    factor = target_cfm / base_cfm
    D = BASE_D / factor
    Cw = BASE_CW / (factor * factor)
    return factor, D, Cw


def build_porosity_levels() -> list[PorosityLevel]:
    """Build the 6-level permeability ladder ordered for high-value early completion.

    Order of execution:
      1. 0 CFM (wall baseline)
      2. 274 CFM (exact Rysev 56011P / Nosarev Fig. 12 / H&H 275 CFM)
      3. 120 CFM (H&H 120 CFM / NASA TN D-6423 transition bracket)
      4. 180 CFM (upper bifurcation bracket)
      5. 80 CFM  (lower standard-fabric bracket)
      6. 30 CFM  (H&H 30 CFM low-porosity bracket)
    """
    base_cfm = cfm_of(BASE_D, BASE_CW)
    q30 = 0.5 * RHO * SPEED * SPEED

    def make_porous(key: str, label: str, target_cfm: float | None, note: str) -> PorosityLevel:
        if target_cfm is None:
            factor, D, Cw = 1.0, BASE_D, BASE_CW
            actual_cfm = base_cfm
        else:
            factor, D, Cw = scale_fabric_law(target_cfm)
            actual_cfm = cfm_of(D, Cw)
        w50 = fabric_speed(GOST_DP_PA, D, Cw) * 1000.0
        ceff = fabric_speed(q30, D, Cw) / SPEED
        return PorosityLevel(
            key=key,
            label=label,
            canopy_model="fabric",
            target_cfm=round(actual_cfm, 4),
            scale_factor=round(factor, 6),
            D=round(D, 6),
            Cw=round(Cw, 6),
            w50_l_m2_s=round(w50, 2),
            c_eff_30ms=round(ceff, 6),
            reference_note=note,
        )

    return [
        PorosityLevel(
            key="p000_wall",
            label="0 CFM (wall)",
            canopy_model="wall",
            target_cfm=0.0,
            scale_factor=0.0,
            D=None,
            Cw=None,
            w50_l_m2_s=0.0,
            c_eff_30ms=0.0,
            reference_note="Impermeable baseline matching 9393/05_fixed_shape_m15",
        ),
        make_porous(
            "p274_56011p",
            "274 CFM (56011P)",
            None,
            "Exact Rysev 1981 56011P (D=33.2, Cw=28.65); Nosarev Fig. 12 & H&H 275 CFM",
        ),
        make_porous(
            "p120_cfm",
            "120 CFM",
            120.0,
            "Heinrich & Haak (1971) 120 CFM / NASA TN D-6423 stability boundary",
        ),
        make_porous(
            "p180_cfm",
            "180 CFM",
            180.0,
            "Upper critical-porosity bifurcation band (C_eff ~ 0.075)",
        ),
        make_porous(
            "p080_cfm",
            "80 CFM",
            80.0,
            "Standard low-porosity canopy fabric (C_eff ~ 0.033)",
        ),
        make_porous(
            "p030_cfm",
            "30 CFM",
            30.0,
            "Heinrich & Haak (1971) 30 CFM (positive dm_z/dalpha near 0 deg)",
        ),
    ]


def build_tasks(angles: tuple[int, ...] = ANGLES_DEG) -> list[StudyTask]:
    levels = build_porosity_levels()
    tasks: list[StudyTask] = []
    for lv in levels:
        for ang in angles:
            tasks.append(
                StudyTask(
                    index=len(tasks),
                    task_id=f"{lv.key}_a{ang:02d}",
                    porosity_key=lv.key,
                    angle_deg=int(ang),
                    canopy_model=lv.canopy_model,
                    target_cfm=lv.target_cfm,
                    D=lv.D,
                    Cw=lv.Cw,
                    c_eff_30ms=lv.c_eff_30ms,
                )
            )
    return tasks


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def acquire_mkdir_lock(lock_dir: Path, timeout_s: float = 900.0) -> bool:
    deadline = time.monotonic() + timeout_s
    owner = f"{socket.gethostname()}:{os.getpid()}:{time.time():.1f}\n"
    while True:
        try:
            lock_dir.mkdir(parents=False, exist_ok=False)
            try:
                (lock_dir / "owner.txt").write_text(owner, encoding="utf-8")
            except OSError:
                pass
            return True
        except FileExistsError:
            try:
                age = time.time() - lock_dir.stat().st_mtime
                if age > STALE_LOCK_SECONDS:
                    shutil.rmtree(lock_dir, ignore_errors=True)
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.25)


def release_mkdir_lock(lock_dir: Path) -> None:
    shutil.rmtree(lock_dir, ignore_errors=True)


def discover_reference_8928(repo: Path, explicit: str | None = None) -> Path | None:
    """Locate 8928/a00 case directory or frozen reference_a00.npy shape file."""
    candidates: list[Path] = []
    if explicit:
        p = Path(explicit).expanduser()
        candidates.extend([p, p / "a00"])
    env_ref = os.environ.get("NOS6_REF_8928", "").strip()
    if env_ref:
        p = Path(env_ref).expanduser()
        candidates.extend([p, p / "a00"])

    home = Path.home()
    roots = [
        repo / "run" / "nos6wall" / "8928",
        repo.parent / "porousDisk_bundle" / "run" / "nos6wall" / "8928",
        home / "porousDisk_bundle" / "run" / "nos6wall" / "8928",
    ]
    for pat_root in (repo.parent, home):
        if pat_root.is_dir():
            for child in sorted(pat_root.glob("parachute_openfoam*")):
                roots.append(child / "run" / "nos6wall" / "8928")
    for r in roots:
        candidates.append(r / "a00")
        candidates.append(r)

    # Also auto-discover already-prepared reference_a00.npy from validation_all/fixed_shape runs
    for base in (repo, repo.parent / "porousDisk_bundle", home / "porousDisk_bundle"):
        if not base.is_dir():
            continue
        for pat in (
            "run/validation_all/*/05_fixed_shape_m15/setup/reference_a00.npy",
            "run/fixed_shape*/*/setup/reference_a00.npy",
            "run/porosity_study/*/setup/seed_a00.npy",
            "run/porosity_v2/*/setup/reference_a00.npy",
        ):
            for hit in sorted(base.glob(pat)):
                candidates.append(hit)

    seen: set[str] = set()
    for c in candidates:
        try:
            rc = c.resolve()
        except OSError:
            continue
        key = str(rc)
        if key in seen:
            continue
        seen.add(key)
        if rc.is_file() and rc.suffix == ".npy":
            return rc
        if (rc / "out" / f"{NAME}.json").is_file():
            return rc
        if (rc / "a00" / "out" / f"{NAME}.json").is_file():
            return rc / "a00"
    return None


def _load_or_build_base_shape(repo: Path, ref_8928: str | None) -> tuple[Any, dict[str, Any]]:
    """Load frozen axisymmetric a00 geometry from 8928 (or reference_a00.npy), or inflate fallback."""
    from aero_diagnostics import input_shape, make_mesh
    from nos6_geometry import closed_circular
    from parafoil.inflation import inflate, uniform_pressure

    found = discover_reference_8928(repo, ref_8928)
    if found is not None and found.is_file() and found.suffix == ".npy":
        positions = np.load(found, allow_pickle=False)
        mesh = closed_circular(D0, D0, gores=96, rings=12, line_stride=4, shear_ratio=0.02)
        if positions.shape != mesh.position.shape or not np.isfinite(positions).all():
            raise ValueError(f"Invalid reference shape array: {found}")
        if float(np.linalg.norm(positions[mesh.confluence[0]])) > 1e-8:
            positions = positions - positions[mesh.confluence[0]]
        mesh.position = positions.copy()
        prov = {
            "geometry_source": "reference_npy",
            "source_case": None,
            "source_shape": str(found),
            "source_shape_sha256": sha256_file(found),
            "source_dp_d0": float(mesh.projected_diameter() / D0),
        }
        return mesh, prov

    if found is not None:
        a00_dir = found
        history = a00_dir / "out" / f"{NAME}.json"
        rows = json.loads(history.read_text(encoding="utf-8"))
        row = dict(max(rows, key=lambda r: int(r["pass"])))
        row.setdefault("D0", D0)
        shape_path = input_shape(a00_dir, NAME, row)
        positions = np.load(shape_path, allow_pickle=False)
        mesh = make_mesh(row, float(row["D0"]))
        if positions.shape != mesh.position.shape or not np.isfinite(positions).all():
            raise ValueError(f"Invalid 8928/a00 geometry: {shape_path}")
        if row.get("coordinate_frame") == "nosarev_speed":
            from nosarev_frame import to_native
            positions = to_native(positions)
        if float(np.linalg.norm(positions[mesh.confluence[0]])) > 1e-8:
            positions = positions - positions[mesh.confluence[0]]
        mesh.position = positions.copy()
        prov = {
            "geometry_source": "reference_8928_a00",
            "source_case": str(a00_dir),
            "source_pass": int(row["pass"]),
            "source_shape": str(shape_path),
            "source_shape_sha256": sha256_file(shape_path),
            "source_history_sha256": sha256_file(history),
            "source_dp_d0": float(mesh.projected_diameter() / D0),
        }
        return mesh, prov

    # Deterministic fallback when 8928 is absent: preload closed circular 6 m2 canopy at dCp = 1.6
    mesh = closed_circular(D0, D0, gores=96, rings=12, line_stride=4, shear_ratio=0.02)
    q = 0.5 * RHO * SPEED * SPEED
    res = inflate(
        mesh,
        uniform_pressure(1.6, dynamic_pressure=q),
        damping=0.98,
        tolerance=2e-3,
        drift_tolerance=1e-8,
        max_steps=150_000,
    )
    mesh.position = mesh.position - mesh.position[mesh.confluence[0]]
    prov = {
        "geometry_source": "fallback_preload_dcp1.6",
        "source_case": None,
        "preload_dcp": 1.6,
        "preload_converged": bool(res.converged),
        "preload_residual": float(res.residual),
        "source_dp_d0": float(mesh.projected_diameter() / D0),
    }
    return mesh, prov


def ensure_study_setup(
    study_root: Path,
    repo: Path,
    *,
    ref_8928: str | None,
    mesh_factor: float,
    iters: int,
    relax: float,
    non_ortho: int,
    fabric_relax: float,
    fabric_tan: float,
    pressure_gradient: str,
    angles: tuple[int, ...] = ANGLES_DEG,
) -> dict[str, Any]:
    """Create shared rotated seed_aXX.npy files once under an atomic mkdir lock."""
    setup_dir = study_root / "setup"
    manifest_path = setup_dir / "study_manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    study_root.mkdir(parents=True, exist_ok=True)
    lock_dir = study_root / ".setup.lock"
    if not acquire_mkdir_lock(lock_dir, timeout_s=600.0):
        raise RuntimeError(f"Timed out acquiring setup lock {lock_dir}")
    try:
        if manifest_path.is_file():
            return json.loads(manifest_path.read_text(encoding="utf-8"))

        from parafoil.inflation.constraints import MeanAxisConstraint

        mesh, prov = _load_or_build_base_shape(repo, ref_8928)
        setup_dir.mkdir(parents=True, exist_ok=True)
        seeds: dict[str, dict[str, Any]] = {}
        for ang in angles:
            rotated = MeanAxisConstraint(mesh, float(ang)).align_initial(mesh.position)
            rotated = rotated - rotated[mesh.confluence[0]]
            seed_name = f"seed_a{ang:02d}.npy"
            seed_path = setup_dir / seed_name
            np.save(seed_path, rotated)
            seeds[str(ang)] = {
                "file": seed_name,
                "sha256": sha256_file(seed_path),
            }

        levels = [asdict(lv) for lv in build_porosity_levels()]
        tasks = [asdict(t) for t in build_tasks(angles)]
        manifest = {
            "study": "porosity_moment_bifurcation",
            "created_utc": utc_now(),
            "D0": D0,
            "S0": S0,
            "V": SPEED,
            "rho": RHO,
            "nu": NU,
            "cord_mm": CORD_MM,
            "cord_cd": CORD_CD,
            "turbulence_length_m": TURBULENCE_LENGTH,
            "mesh_factor": mesh_factor,
            "iters": iters,
            "relax": relax,
            "non_ortho": non_ortho,
            "fabric_relax": fabric_relax,
            "fabric_tan": fabric_tan,
            "pressure_gradient": pressure_gradient,
            "angles_deg": list(angles),
            "geometry_provenance": prov,
            "seeds": seeds,
            "porosity_levels": levels,
            "tasks": tasks,
        }
        atomic_write_json(manifest_path, manifest)
        return manifest
    finally:
        release_mkdir_lock(lock_dir)


def build_cs_command(
    repo: Path,
    python_exe: str,
    task: StudyTask,
    seed_path: Path,
    *,
    mesh_factor: float,
    iters: int,
    relax: float,
    non_ortho: int,
    fabric_relax: float,
    fabric_tan: float,
    pressure_gradient: str,
) -> list[str]:
    iters_val = validate_iters(iters)
    cmd = [
        python_exe,
        "-B",
        "-u",
        str(repo / "coupled" / "cs.py"),
        NAME,
        "0",
        "0",
        str(iters_val),
        "1",
        str(seed_path),
        "--patch=nos6,cords,validation_flags",
        "--fixed-shape",
        "--attitude=legacy",
        f"--угол={task.angle_deg}",
        "--полотнищ=96",
        "--шаг=4",
        "--сдвиг=0.02",
        f"--V={SPEED:g}",
        f"--nu={NU:g}",
        f"--cord-mm={CORD_MM:g}",
        f"--cord-cd={CORD_CD:g}",
        f"--mesh={mesh_factor:g}",
        f"--relax={relax:g}",
        f"--non-ortho={int(non_ortho)}",
        f"--turbulence-length={TURBULENCE_LENGTH:g}",
        "--write-yplus",
        "--write-checkmesh",
    ]
    if pressure_gradient != "default":
        cmd.append(f"--pressure-gradient={pressure_gradient}")
    if task.canopy_model == "fabric":
        if task.D is None or task.Cw is None:
            raise ValueError(f"Missing fabric coefficients for {task.task_id}")
        cmd.append(f"--fabric={task.D:.6g},{task.Cw:.6g}")
        cmd.append(f"--fabric-relax={fabric_relax:g}")
        if fabric_tan > 0.0:
            cmd.append(f"--fabric-tan={fabric_tan:g}")
    return cmd


def parse_fabric_log(log_path: Path) -> dict[str, Any]:
    """Parse final fabricWall diagnostic line and final yPlus stats from log.simpleFoam."""
    out: dict[str, Any] = {}
    if not log_path.is_file():
        return out
    text = log_path.read_text(encoding="utf-8", errors="replace")

    fab_re = re.compile(
        r"fabricWall:\s+time\s+(\S+)\s+mean dp\s+(\S+)\s+mean Un\s+(\S+)\s+"
        r"max\|Un\|\s+(\S+)\s+flux\s+(\S+)\s+pairGap\s+(\S+)"
    )
    matches = fab_re.findall(text)
    if matches:
        t_s, dp_s, un_s, max_s, flux_s, gap_s = matches[-1]
        out["fabric_last_time"] = t_s
        out["fabric_mean_dp_kin"] = float(dp_s)
        out["fabric_mean_dp_Pa"] = float(dp_s) * RHO
        out["fabric_mean_Un_ms"] = float(un_s)
        out["fabric_max_abs_Un_ms"] = float(max_s)
        out["fabric_flux_m3s"] = float(flux_s)
        out["fabric_pair_gap_m"] = float(gap_s)

    # Parse yPlus lines for canopy / canopy_slave
    yp_re = re.compile(
        r"patch\s+(canopy(?:_slave)?)\s+y\+\s*:\s*min\s*=\s*([0-9.eE+-]+),\s*"
        r"max\s*=\s*([0-9.eE+-]+),\s*average\s*=\s*([0-9.eE+-]+)"
    )
    yp_map: dict[str, tuple[float, float, float]] = {}
    for pname, mn, mx, avg in yp_re.findall(text):
        yp_map[pname] = (float(mn), float(mx), float(avg))
    if yp_map:
        out["yplus_min"] = min(v[0] for v in yp_map.values())
        out["yplus_max"] = max(v[1] for v in yp_map.values())
        out["yplus_mean"] = sum(v[2] for v in yp_map.values()) / len(yp_map)
        for k, v in yp_map.items():
            out[f"yplus_{k}_mean"] = v[2]

    return out


def parse_checkmesh_log(log_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not log_path.is_file():
        return out
    text = log_path.read_text(encoding="utf-8", errors="replace")
    m_no = re.search(r"Mesh non-orthogonality Max:\s*([0-9.eE+-]+)\s*average:\s*([0-9.eE+-]+)", text)
    if m_no:
        out["checkmesh_max_nonortho_deg"] = float(m_no.group(1))
        out["checkmesh_avg_nonortho_deg"] = float(m_no.group(2))
    m_sk = re.search(r"Max skewness\s*=\s*([0-9.eE+-]+)", text)
    if m_sk:
        out["checkmesh_max_skewness"] = float(m_sk.group(1))
    m_cells = re.search(r"cells:\s*([0-9]+)", text)
    if m_cells:
        out["checkmesh_cells"] = int(m_cells.group(1))
    if "Mesh OK." in text:
        out["checkmesh_status"] = "OK"
    else:
        m_fail = re.search(r"Failed\s+(\d+)\s+mesh checks", text)
        out["checkmesh_status"] = f"failed_{m_fail.group(1)}" if m_fail else "unknown"
    return out


def parse_tail_forces(case_work: Path, row: dict[str, Any], tail_iters: int = 500) -> dict[str, Any]:
    """Compute tail-500 peak-to-peak ranges for cx, cy, mz from forces functionObject."""
    out: dict[str, Any] = {}
    pdir = case_work / "fields" / NAME / f"pass{int(row.get('pass', 1)):02d}" / "postProcessing" / "forces" / "0"
    f_path = pdir / "force.dat"
    m_path = pdir / "moment.dat"
    if not (f_path.is_file() and m_path.is_file()):
        return out

    def load_vec(p: Path) -> tuple[np.ndarray, np.ndarray]:
        rows_v = []
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            nums = [float(x) for x in s.replace("(", " ").replace(")", " ").split()]
            if len(nums) >= 4:
                rows_v.append(nums)
        arr = np.asarray(rows_v, dtype=np.float64)
        # Prefer total force (cols 1:4) when available; columns are t, total(3), pressure(3), viscous(3)
        return arr[:, 0], arr[:, 1:4]

    t_f, F = load_vec(f_path)
    t_m, M = load_vec(m_path)
    if len(t_f) < 2 or len(t_f) != len(t_m):
        return out

    q = 0.5 * RHO * SPEED * SPEED
    qs = q * S0
    qsd = qs * D0
    # Native frame axes: drag=+Z, side=+X, pitch=+Y; confluence is at (0,0,0)
    cx = F[:, 2] / qs
    cy = F[:, 0] / qs
    mz = M[:, 1] / qsd

    mask = t_f >= (t_f[-1] - float(tail_iters))
    if mask.sum() < 2:
        mask = np.ones_like(t_f, dtype=bool)
    out["tail500_samples"] = int(mask.sum())
    out["tail500_cx_range"] = float(cx[mask].max() - cx[mask].min())
    out["tail500_cy_range"] = float(cy[mask].max() - cy[mask].min())
    out["tail500_mz_range"] = float(mz[mask].max() - mz[mask].min())
    out["tail500_cx_mean"] = float(cx[mask].mean())
    out["tail500_mz_mean"] = float(mz[mask].mean())
    return out


def analyze_canopy_zones(case_work: Path, row: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute windward/leeward and meridian-tau (0=pole..1=rim) pressure & moment breakdown.

    Directly measures windward-rim pressure unloading (tau > 0.6, xi >= 0), the
    physical mechanism governing the sign flip of dm_z/dalpha(0).
    """
    import vtp
    from aero_diagnostics import input_shape, make_mesh, pressure_folder

    folder = pressure_folder(case_work, NAME, row)
    orig_arrays = vtp.arrays
    common_fields = orig_arrays(folder / "master.vtp").keys() & orig_arrays(folder / "slave.vtp").keys()
    pressure_field = next((k for k in ("pMean", "p") if k in common_fields), None)
    if pressure_field is None:
        raise ValueError(f"No common pressure field (pMean or p) in {folder}")

    def _pressure_reader(path: Path) -> dict[str, Any]:
        data = orig_arrays(path)
        data["p"] = data[pressure_field]
        return data

    try:
        vtp.arrays = _pressure_reader
        c_m, a_m, n_m, p_m = vtp.faces_of(folder / "master.vtp")
        c_s, _, _, p_s = vtp.faces_of(folder / "slave.vtp")
    finally:
        vtp.arrays = orig_arrays
    mate = vtp.nearest(c_m, c_s)
    back = vtp.nearest(c_s, c_m)
    dist = np.linalg.norm(c_m - c_s[mate], axis=1)
    paired = (dist <= 1e-4) & (back[mate] == np.arange(len(c_m)))

    kin = 0.5 * SPEED * SPEED
    q = 0.5 * RHO * SPEED * SPEED
    scale_f = q * S0
    scale_m = q * S0 * D0

    cp_m = p_m / kin
    cp_s = p_s[mate] / kin
    dcp = cp_m - cp_s

    shape_p = input_shape(case_work, NAME, row)
    mesh = make_mesh(row, float(row.get("D0", D0)))
    mesh.position = np.load(shape_p, allow_pickle=False)
    anchor = mesh.position[mesh.confluence[0]]
    canopy_pts = mesh.position[: (int(row["rings"]) + 1) * int(row["gores"])]
    pole_pt = canopy_pts[: int(row["gores"])].mean(axis=0)
    rim_pt = mesh.position[mesh.skirt].mean(axis=0)

    # Canopy axis from pole (tau=0) toward skirt rim (tau=1)
    pole_to_rim = rim_pt - pole_pt
    height = max(float(np.linalg.norm(pole_to_rim)), 1e-12)
    u_pr = pole_to_rim / height
    tau = np.clip(((c_m - pole_pt) @ u_pr) / height, 0.0, 1.0)

    # Body-transverse coordinate xi: +x' is windward side when tilted by +angle_deg in native frame
    theta = math.radians(float(row.get("hold") or 0.0))
    e1 = np.array([math.cos(theta), 0.0, -math.sin(theta)], dtype=np.float64)
    half_width = max(float(np.max(np.abs((mesh.position[mesh.skirt] - rim_pt) @ e1))), 1e-12)
    xi = ((c_m - rim_pt) @ e1) / half_width

    # Identify interior vs exterior side using geometric outward normal relative to rim_pt
    # Force on canopy is dcp * area * q * n_m; for positive inflation pressure, n_m points outward
    # so master (p_m) is the inside face and slave (p_s) is the outside face.
    outward_dot = np.einsum("ij,ij->i", n_m, c_m - rim_pt)
    master_is_inside = bool(np.average(outward_dot[paired], weights=a_m[paired]) >= 0.0) if paired.any() else True
    cp_in = cp_m if master_is_inside else cp_s
    cp_out = cp_s if master_is_inside else cp_m
    dcp_oriented = cp_in - cp_out

    # Aerodynamic forces & moments about confluence in native axes: drag=+Z, side=+X, pitch=+Y
    face_f = (dcp * a_m * q)[:, None] * n_m
    face_m = np.cross(c_m - anchor, face_f)
    dmz = face_m[:, 1] / scale_m
    dcx = face_f[:, 2] / scale_f
    dcy = face_f[:, 0] / scale_f

    def wavg(vals: np.ndarray, m: np.ndarray) -> float | None:
        if not m.any() or float(a_m[m].sum()) <= 0.0:
            return None
        return float(np.average(vals[m], weights=a_m[m]))

    wind_all = paired & (xi >= 0.0)
    lee_all = paired & (xi < 0.0)
    wind_rim = wind_all & (tau >= 0.6)
    lee_rim = lee_all & (tau >= 0.6)
    wind_crown = wind_all & (tau < 0.6)
    lee_crown = lee_all & (tau < 0.6)

    summary = {
        "paired_area_fraction": float(a_m[paired].sum() / max(float(a_m.sum()), 1e-30)),
        "unpaired_faces": int((~paired).sum()),
        "master_is_inside": master_is_inside,
        "cx_pressure_faces": float(dcx[paired].sum()),
        "cy_pressure_faces": float(dcy[paired].sum()),
        "mz_pressure_faces": float(dmz[paired].sum()),
        "mz_windward": float(dmz[wind_all].sum()),
        "mz_leeward": float(dmz[lee_all].sum()),
        "mz_windward_rim": float(dmz[wind_rim].sum()),
        "mz_leeward_rim": float(dmz[lee_rim].sum()),
        "mz_windward_crown": float(dmz[wind_crown].sum()),
        "mz_leeward_crown": float(dmz[lee_crown].sum()),
        "cp_in_mean": wavg(cp_in, paired),
        "cp_out_mean": wavg(cp_out, paired),
        "dcp_mean": wavg(dcp_oriented, paired),
        "cp_in_windward": wavg(cp_in, wind_all),
        "cp_out_windward": wavg(cp_out, wind_all),
        "dcp_windward": wavg(dcp_oriented, wind_all),
        "cp_in_leeward": wavg(cp_in, lee_all),
        "cp_out_leeward": wavg(cp_out, lee_all),
        "dcp_leeward": wavg(dcp_oriented, lee_all),
        "cp_in_windward_rim": wavg(cp_in, wind_rim),
        "cp_out_windward_rim": wavg(cp_out, wind_rim),
        "dcp_windward_rim": wavg(dcp_oriented, wind_rim),
        "cp_in_leeward_rim": wavg(cp_in, lee_rim),
        "cp_out_leeward_rim": wavg(cp_out, lee_rim),
        "dcp_leeward_rim": wavg(dcp_oriented, lee_rim),
    }

    bands: list[dict[str, Any]] = []
    for side_name, side_mask in (("windward", xi >= 0.0), ("leeward", xi < 0.0)):
        for i, (t0, t1) in enumerate(zip(TAU_EDGES[:-1], TAU_EDGES[1:])):
            in_band = (tau >= t0) & (tau <= t1 if i == len(TAU_EDGES) - 2 else tau < t1)
            m = paired & side_mask & in_band
            bands.append({
                "side": side_name,
                "tau_min": t0,
                "tau_max": t1,
                "faces": int(m.sum()),
                "area_m2": float(a_m[m].sum()),
                "cp_in": wavg(cp_in, m),
                "cp_out": wavg(cp_out, m),
                "dcp": wavg(dcp_oriented, m),
                "dcx": float(dcx[m].sum()),
                "dcy": float(dcy[m].sum()),
                "dmz": float(dmz[m].sum()),
            })
    return summary, bands


def run_child_with_sigterm(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    term_flag: dict[str, bool],
) -> int:
    """Launch child in its own process group so SIGTERM cleanly stops OpenFOAM."""
    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "env": env,
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
    with log_path.open("w", encoding="utf-8") as fh:
        popen_kwargs["stdout"] = fh
        popen_kwargs["stderr"] = subprocess.STDOUT
        proc = subprocess.Popen(cmd, **popen_kwargs)
        while True:
            rc = proc.poll()
            if rc is not None:
                return int(rc)
            if term_flag["triggered"]:
                try:
                    if os.name != "nt":
                        os.killpg(proc.pid, signal.SIGTERM)
                    else:
                        proc.terminate()
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    try:
                        if os.name != "nt":
                            os.killpg(proc.pid, signal.SIGKILL)
                        else:
                            proc.kill()
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=10)
                return 143
            time.sleep(0.5)


def other_active_array_tasks(job_id: str, self_task_id: int) -> int | None:
    """Return count of other PD/R Slurm array tasks for job_id, or None if squeue unavailable."""
    if not shutil.which("squeue"):
        return None
    try:
        proc = subprocess.run(
            ["squeue", "-h", "-j", str(job_id), "-t", "PD,R", "-o", "%i"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    self_tok = f"{job_id}_{self_task_id}"
    others = 0
    for raw in proc.stdout.splitlines():
        tok = raw.strip()
        if not tok or tok == self_tok:
            continue
        if tok.startswith(f"{job_id}_") or tok == str(job_id):
            others += 1
    return others


def compute_curve_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute per-porosity dm_z/dalpha(0->10 deg), peak m_z, and zero-crossing trim angle."""
    by_key: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r.get("mz") is None:
            continue
        by_key.setdefault(str(r["porosity_key"]), []).append(r)

    out: list[dict[str, Any]] = []
    for key, items in by_key.items():
        pts = sorted(items, key=lambda x: float(x["angle_deg"]))
        angs = [float(p["angle_deg"]) for p in pts]
        mzs = [float(p["mz"]) for p in pts]
        cxs = [float(p["cx"]) for p in pts if p.get("cx") is not None]

        dmz_dalpha_0_10 = None
        if len(pts) >= 2 and angs[0] == 0.0:
            dmz_dalpha_0_10 = (mzs[1] - mzs[0]) / (angs[1] - angs[0])

        # First zero crossing from positive to negative (stable trim)
        trim_deg = None
        for (a0, m0), (a1, m1) in zip(zip(angs[:-1], mzs[:-1]), zip(angs[1:], mzs[1:])):
            if m0 > 0.0 and m1 <= 0.0 and (m0 - m1) > 1e-12:
                trim_deg = a0 + (a1 - a0) * (m0 / (m0 - m1))
                break
        if trim_deg is None and len(pts) >= 2 and mzs[1] < 0.0 and abs(mzs[0]) < 0.01:
            trim_deg = 0.0

        max_idx = int(np.argmax(mzs))
        out.append({
            "porosity_key": key,
            "target_cfm": float(pts[0]["target_cfm"]),
            "c_eff_30ms": float(pts[0]["c_eff_30ms"]),
            "n_angles": len(pts),
            "mz_a00": next((float(p["mz"]) for p in pts if int(p["angle_deg"]) == 0), None),
            "mz_a10": next((float(p["mz"]) for p in pts if int(p["angle_deg"]) == 10), None),
            "mz_a30": next((float(p["mz"]) for p in pts if int(p["angle_deg"]) == 30), None),
            "mz_a45": next((float(p["mz"]) for p in pts if int(p["angle_deg"]) == 45), None),
            "dmz_dalpha_0_10_per_deg": dmz_dalpha_0_10,
            "mz_max": float(mzs[max_idx]),
            "angle_at_mz_max_deg": float(angs[max_idx]),
            "trim_angle_deg": trim_deg,
            "cx_a00": next((float(p["cx"]) for p in pts if int(p["angle_deg"]) == 0), None),
            "cx_a30": next((float(p["cx"]) for p in pts if int(p["angle_deg"]) == 30), None),
            "cx_mean": float(np.mean(cxs)) if cxs else None,
        })
    out.sort(key=lambda r: (r["target_cfm"], r["porosity_key"]))
    return out


def collect_study(study_root: Path) -> dict[str, Any]:
    """Aggregate all completed cases into CSV, JSON, and Markdown summaries."""
    tasks = build_tasks()
    summary_rows: list[dict[str, Any]] = []
    zone_rows: list[dict[str, Any]] = []

    for task in tasks:
        cdir = study_root / "cases" / task.task_id
        meta_p = cdir / "task_meta.json"
        hist_p = cdir / "out" / f"{NAME}.json"
        zones_p = cdir / "out" / "porosity_zones.json"

        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        row_h = None
        if hist_p.is_file():
            hlist = json.loads(hist_p.read_text(encoding="utf-8"))
            if hlist:
                row_h = hlist[-1]
        zdata = json.loads(zones_p.read_text(encoding="utf-8")) if zones_p.is_file() else {}
        zsum = zdata.get("summary", {})
        zbands = zdata.get("bands", [])

        rec: dict[str, Any] = {
            "index": task.index,
            "task_id": task.task_id,
            "porosity_key": task.porosity_key,
            "canopy_model": task.canopy_model,
            "target_cfm": task.target_cfm,
            "D": task.D,
            "Cw": task.Cw,
            "c_eff_30ms": task.c_eff_30ms,
            "angle_deg": task.angle_deg,
            "status": meta.get("status", "missing"),
            "rc": meta.get("rc"),
            "retry_used": meta.get("retry_used", False),
            "elapsed_s": meta.get("elapsed_s"),
            "mesh_factor": meta.get("mesh_factor"),
            "iters": meta.get("iters"),
            "relax": meta.get("relax_used", meta.get("relax")),
            "non_ortho": meta.get("non_ortho"),
            "fabric_relax": meta.get("fabric_relax_used", meta.get("fabric_relax")),
            "cells": row_h.get("cells") if row_h else None,
            "cx": row_h.get("cx") if row_h else None,
            "cy": row_h.get("cy") if row_h else None,
            "mz": row_h.get("mz") if row_h else None,
            "cord_cx": row_h.get("cord_cx") if row_h else None,
            "cord_cy": row_h.get("cord_cy") if row_h else None,
            "cord_mz": row_h.get("cord_mz") if row_h else None,
            "dcp_mean_history": row_h.get("dcp") if row_h else None,
            "ratio_seen": row_h.get("ratio_seen") if row_h else None,
            "cfd_accepted": row_h.get("cfd_accepted") if row_h else None,
            "mz_pressure_faces": zsum.get("mz_pressure_faces"),
            "mz_windward": zsum.get("mz_windward"),
            "mz_leeward": zsum.get("mz_leeward"),
            "mz_windward_rim": zsum.get("mz_windward_rim"),
            "mz_leeward_rim": zsum.get("mz_leeward_rim"),
            "cp_in_mean": zsum.get("cp_in_mean"),
            "cp_out_mean": zsum.get("cp_out_mean"),
            "cp_out_windward_rim": zsum.get("cp_out_windward_rim"),
            "cp_out_leeward_rim": zsum.get("cp_out_leeward_rim"),
            "dcp_windward": zsum.get("dcp_windward"),
            "dcp_leeward": zsum.get("dcp_leeward"),
            "dcp_windward_rim": zsum.get("dcp_windward_rim"),
            "dcp_leeward_rim": zsum.get("dcp_leeward_rim"),
            "paired_area_fraction": zsum.get("paired_area_fraction"),
            "tail500_cx_range": meta.get("tail500_cx_range"),
            "tail500_mz_range": meta.get("tail500_mz_range"),
            "fabric_mean_Un_ms": meta.get("fabric_mean_Un_ms"),
            "fabric_flux_m3s": meta.get("fabric_flux_m3s"),
            "fabric_pair_gap_m": meta.get("fabric_pair_gap_m"),
            "yplus_mean": meta.get("yplus_mean"),
            "yplus_max": meta.get("yplus_max"),
            "checkmesh_max_nonortho_deg": meta.get("checkmesh_max_nonortho_deg"),
            "checkmesh_max_skewness": meta.get("checkmesh_max_skewness"),
            "checkmesh_status": meta.get("checkmesh_status"),
        }
        summary_rows.append(rec)

        for b in zbands:
            zone_rows.append({
                "task_id": task.task_id,
                "porosity_key": task.porosity_key,
                "target_cfm": task.target_cfm,
                "angle_deg": task.angle_deg,
                **b,
            })

    summary_rows.sort(key=lambda r: (float(r["target_cfm"]), int(r["angle_deg"])))
    curves = compute_curve_metrics(summary_rows)

    csv_path = study_root / "porosity_moment_summary.csv"
    if summary_rows:
        cols = list(summary_rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(summary_rows)

    zcsv_path = study_root / "porosity_zones_summary.csv"
    if zone_rows:
        zcols = list(zone_rows[0].keys())
        with zcsv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=zcols)
            w.writeheader()
            w.writerows(zone_rows)

    payload = {
        "created_utc": utc_now(),
        "study_root": str(study_root),
        "n_tasks": len(summary_rows),
        "n_ok": sum(1 for r in summary_rows if r["status"] == "ok"),
        "curves": curves,
        "cases": summary_rows,
    }
    atomic_write_json(study_root / "porosity_moment_summary.json", payload)

    # Human-readable Markdown report
    md_lines = [
        "# Porosity x Angle-of-Attack Stability Bifurcation Summary",
        "",
        f"- Generated UTC: `{payload['created_utc']}`",
        f"- Completed OK: **{payload['n_ok']} / {payload['n_tasks']}**",
        "",
        "## Per-Porosity Stability Curve Metrics",
        "",
        "| Porosity | CFM (124.5 Pa) | C_eff (30 m/s) | dm_z/dalpha (0->10 deg) | m_z(10 deg) | m_z(30 deg) | m_z(45 deg) | Trim alpha, deg | c_x(30 deg) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def fmt(v: Any, spec: str = ".4f") -> str:
        return "-" if v is None else format(float(v), spec)
    for c in curves:
        md_lines.append(
            f"| `{c['porosity_key']}` | {fmt(c['target_cfm'], '.1f')} | {fmt(c['c_eff_30ms'], '.4f')} | "
            f"{fmt(c['dmz_dalpha_0_10_per_deg'], '+.5f')} | {fmt(c['mz_a10'], '+.4f')} | "
            f"{fmt(c['mz_a30'], '+.4f')} | {fmt(c['mz_a45'], '+.4f')} | "
            f"{fmt(c['trim_angle_deg'], '.1f')} | {fmt(c['cx_a30'], '.3f')} |"
        )
    md_lines.extend([
        "",
        "## Case Table",
        "",
        "| Task | CFM | alpha | Status | c_x | c_y | m_z | m_z_wind_rim | Cp_out_wind_rim | Un, m/s | tail500_mz |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in summary_rows:
        md_lines.append(
            f"| `{r['task_id']}` | {fmt(r['target_cfm'], '.1f')} | {r['angle_deg']} | `{r['status']}` | "
            f"{fmt(r['cx'], '.4f')} | {fmt(r['cy'], '+.4f')} | {fmt(r['mz'], '+.4f')} | "
            f"{fmt(r['mz_windward_rim'], '+.4f')} | {fmt(r['cp_out_windward_rim'], '+.3f')} | "
            f"{fmt(r['fabric_mean_Un_ms'], '.3f')} | {fmt(r['tail500_mz_range'], '.4f')} |"
        )
    (study_root / "porosity_moment_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def want_file(rel_posix: str, name: str, include_vtp: bool) -> bool:
    low = name.lower()
    if any(low.endswith(ext) for ext in SKIP_EXTS):
        return False
    if name.endswith(".НЕСОШЁЛСЯ"):
        return True
    _, ext = os.path.splitext(name)
    if ext.lower() in KEEP_EXTS:
        return True
    if name in KEEP_NAMES or name.startswith("log.") or (name.startswith("boundary.") and name.endswith("Split")):
        return True
    if "/system/" in rel_posix or "/out/." in rel_posix:
        return True
    if "/postProcessing/forces" in rel_posix or "/postProcessing/yPlus" in rel_posix:
        return True
    if include_vtp and "/postProcessing/surfacePressure/" in rel_posix and name in {"master.vtp", "slave.vtp"}:
        return True
    return False


def build_archive(
    repo: Path,
    study_root: Path,
    job_id: str,
    tag: str,
    *,
    limit_bytes: int = DEFAULT_LIMIT_BYTES,
    part_bytes: int = DEFAULT_PART_BYTES,
    include_vtp: bool = False,
) -> list[Path]:
    """Collect summaries, sacct, CHAIN_STATUS, and pack mail-ready outer .zip <= 32 MB."""
    collect_study(study_root)
    state_dir = study_root / ".state"

    if shutil.which("sacct"):
        try:
            sp = subprocess.run(
                [
                    "sacct", "-j", str(job_id),
                    "--format=JobIDRaw,JobName%18,State%16,ExitCode,Elapsed,NNodes,NCPUS,NodeList%24",
                ],
                capture_output=True, text=True, timeout=15, check=False,
            )
            if sp.stdout.strip():
                (study_root / f"sacct_{job_id}.txt").write_text(sp.stdout, encoding="utf-8")
        except Exception:
            pass

    selected: set[str] = set()
    if study_root.is_dir():
        for cur, dnames, fnames in os.walk(study_root, followlinks=False):
            dnames[:] = sorted(
                d for d in dnames
                if d not in PRUNE_DIRS
                and not d.startswith("processor")
                and d not in {".pack.lock", ".setup.lock"}
            )
            cur_p = Path(cur)
            for fn in sorted(fnames):
                fp = cur_p / fn
                if fp.is_symlink() or not fp.is_file():
                    continue
                rel = fp.relative_to(repo).as_posix()
                if want_file(rel, fn, include_vtp):
                    selected.add(rel)

    sys.stdout.flush()
    sys.stderr.flush()
    out_pat = re.compile(rf"-{re.escape(str(job_id))}(?:_\d+)?\.out$")
    for p in sorted(repo.iterdir()):
        if p.is_file() and out_pat.search(p.name):
            selected.add(p.name)

    task_rows: list[dict[str, Any]] = []
    if state_dir.is_dir():
        for dp in sorted(state_dir.glob("task_*.done")):
            try:
                task_rows.append(json.loads(dp.read_text(encoding="utf-8")))
            except Exception:
                task_rows.append({"file": dp.name, "status": "unreadable"})

    if not selected and not task_rows:
        raise RuntimeError(f"No compact files found to archive in {study_root}")

    sorted_files = sorted(selected)
    stage = Path(tempfile.mkdtemp(prefix=f"pack_{tag}_"))
    try:
        now = utc_now()
        status_name = f"CHAIN_STATUS_{tag}.txt"
        counts: dict[str, int] = {}
        task_lines: list[str] = []
        for row in sorted(task_rows, key=lambda r: int(r.get("task_id", -1))):
            st = str(row.get("status", "unknown"))
            counts[st] = counts.get(st, 0) + 1
            task_lines.append(
                f"  [{int(row.get('task_id', -1)):02d}] {row.get('label', '?'):<22} "
                f"status={st:<18} rc={row.get('rc', '?')} retry={int(bool(row.get('retry_used')))} "
                f"elapsed={row.get('elapsed_s', '?')}s host={row.get('host', '?')} cores={row.get('cores', '?')}"
            )
        status_lines = [
            f"tag={tag}",
            f"job_id={job_id}",
            f"created_utc={now}",
            f"repo_root={repo}",
            f"study_root={study_root}",
            f"recorded_done_tasks={len(task_rows)}",
            f"packed_files={len(sorted_files)}",
            "status_counts=" + json.dumps(counts, ensure_ascii=False, sort_keys=True),
            "",
            "--- TASKS ---",
            *task_lines,
        ]
        status_path = stage / status_name
        status_path.write_text("\n".join(status_lines) + "\n", encoding="utf-8")

        manifest_name = f"TRANSFER_MANIFEST_{tag}.txt"
        manifest_path = stage / manifest_name
        manifest_path.write_text(
            f"tag={tag}\njob_id={job_id}\ncreated_utc={now}\nrepo_root={repo}\n"
            f"study_root={study_root}\nfile_count={len(sorted_files)}\n"
            f"include_vtp={int(include_vtp)}\nlimit_bytes={limit_bytes}\npart_bytes={part_bytes}\n"
            f"--- FILES ---\n" + "\n".join(sorted_files) + "\n",
            encoding="utf-8",
        )

        inner_name = f"{tag}_data.tar.gz"
        inner_path = stage / inner_name
        with tarfile.open(inner_path, mode="w:gz", compresslevel=6, format=tarfile.PAX_FORMAT) as tf:
            tf.add(manifest_path, arcname=manifest_name)
            tf.add(status_path, arcname=status_name)
            for rel in sorted_files:
                fp = repo / rel
                if fp.is_file():
                    tf.add(fp, arcname=rel, recursive=False)

        with gzip.open(inner_path, "rb") as gf:
            while gf.read(1 << 20):
                pass

        inner_size = inner_path.stat().st_size
        inner_sha = sha256_file(inner_path)

        tmp_out = stage / "out_zips"
        tmp_out.mkdir()
        built_names: list[str] = []

        if inner_size <= limit_bytes:
            sums_path = stage / "SHA256SUMS.txt"
            sums_path.write_text(f"{inner_sha}  {inner_name}\n", encoding="utf-8")
            zname = f"{tag}_mail.zip"
            with zipfile.ZipFile(tmp_out / zname, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.write(inner_path, inner_name)
                zf.write(sums_path, "SHA256SUMS.txt")
            built_names.append(zname)
        else:
            n_parts = (inner_size + part_bytes - 1) // part_bytes
            with inner_path.open("rb") as src_f:
                for idx in range(1, n_parts + 1):
                    pname = f"{inner_name}.part{idx:03d}"
                    ppath = stage / pname
                    rem = part_bytes
                    with ppath.open("wb") as dst_f:
                        while rem > 0:
                            buf = src_f.read(min(1 << 20, rem))
                            if not buf:
                                break
                            dst_f.write(buf)
                            rem -= len(buf)
                    psha = sha256_file(ppath)
                    sname = f"SHA256SUMS_{tag}_part{idx:03d}.txt"
                    spath = stage / sname
                    spath.write_text(
                        f"{psha}  {pname}\n"
                        f"# Full archive ({inner_size} bytes, {n_parts} parts): {inner_sha}  {inner_name}\n",
                        encoding="utf-8",
                    )
                    zname = f"{tag}_mail_part{idx:03d}_of_{n_parts:03d}.zip"
                    with zipfile.ZipFile(tmp_out / zname, "w", compression=zipfile.ZIP_STORED) as zf:
                        zf.write(ppath, pname)
                        zf.write(spath, sname)
                    ppath.unlink()
                    built_names.append(zname)

        for zname in built_names:
            with zipfile.ZipFile(tmp_out / zname, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    raise RuntimeError(f"Corrupt entry {bad} in {zname}")

        out_dir = repo / f"transfer_{tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob(f"{tag}_mail*.zip"):
            old.unlink()
        final_paths: list[Path] = []
        for zname in built_names:
            dst = out_dir / zname
            shutil.move(str(tmp_out / zname), str(dst))
            final_paths.append(dst)

        print(f"\n=== AUTO-ARCHIVE READY ({tag}) ===", flush=True)
        print(f"Packed files : {len(sorted_files)} (inner {inner_name}: {inner_size:,} B, sha256={inner_sha})", flush=True)
        print(f"Output dir   : {out_dir}", flush=True)
        print("Do NOT unpack outer .zip on work PC; email each .zip as a single attachment.", flush=True)
        for zp in final_paths:
            print(f"  {zp.relative_to(repo)}  ({zp.stat().st_size:,} B = {zp.stat().st_size/1e6:.2f} MB)  sha256={sha256_file(zp)}", flush=True)
        return final_paths
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def finalize_and_maybe_pack(
    repo: Path,
    study_root: Path,
    job_id: str,
    task_id: int,
    expected_tasks: int,
    done_record: dict[str, Any],
    *,
    limit_bytes: int = DEFAULT_LIMIT_BYTES,
    part_bytes: int = DEFAULT_PART_BYTES,
    include_vtp: bool = False,
) -> list[Path] | None:
    """Record task completion and build archive once when last task finishes."""
    state_dir = study_root / ".state"
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_dir = study_root / ".pack.lock"
    marker = state_dir / ".packed"
    tag = f"porosity_{job_id}"

    if not acquire_mkdir_lock(lock_dir, timeout_s=900.0):
        print(f"[WARN] Could not acquire {lock_dir}; writing task status without packing.", flush=True)
        atomic_write_json(state_dir / f"task_{task_id:03d}.done", done_record)
        return None

    try:
        atomic_write_json(state_dir / f"task_{task_id:03d}.done", done_record)
        if marker.is_file():
            return None
        done_count = len(list(state_dir.glob("task_*.done")))
        should_pack = done_count >= expected_tasks
        reason = f"done_count={done_count}/{expected_tasks}"
        if not should_pack:
            others = other_active_array_tasks(job_id, task_id)
            if others == 0:
                should_pack = True
                reason = f"squeue_fallback (done_count={done_count}/{expected_tasks}, other_active=0)"
        if not should_pack:
            print(f"[STATE] Recorded task {task_id} ({reason}); waiting for remaining tasks.", flush=True)
            return None

        print(f"[PACK] Triggering automatic final archive ({reason})...", flush=True)
        paths = build_archive(
            repo,
            study_root,
            job_id,
            tag,
            limit_bytes=limit_bytes,
            part_bytes=part_bytes,
            include_vtp=include_vtp,
        )
        atomic_write_json(marker, {"packed_utc": utc_now(), "trigger_task": task_id, "reason": reason})
        return paths
    finally:
        release_mkdir_lock(lock_dir)


def run_single_task(
    repo: Path,
    study_root: Path,
    task: StudyTask,
    *,
    python_exe: str,
    ref_8928: str | None,
    mesh_factor: float,
    iters: int,
    relax: float,
    non_ortho: int,
    fabric_relax: float,
    fabric_tan: float,
    pressure_gradient: str,
    retry_on_blowup: bool,
    dry_run: bool,
    term_flag: dict[str, bool],
) -> dict[str, Any]:
    t0 = time.monotonic()
    iters = validate_iters(iters)
    manifest = ensure_study_setup(
        study_root,
        repo,
        ref_8928=ref_8928,
        mesh_factor=mesh_factor,
        iters=iters,
        relax=relax,
        non_ortho=non_ortho,
        fabric_relax=fabric_relax,
        fabric_tan=fabric_tan,
        pressure_gradient=pressure_gradient,
    )
    seed_path = study_root / "setup" / manifest["seeds"][str(task.angle_deg)]["file"]
    case_dir = study_root / "cases" / task.task_id
    case_dir.mkdir(parents=True, exist_ok=True)

    cmd = build_cs_command(
        repo,
        python_exe,
        task,
        seed_path,
        mesh_factor=mesh_factor,
        iters=iters,
        relax=relax,
        non_ortho=non_ortho,
        fabric_relax=fabric_relax,
        fabric_tan=fabric_tan,
        pressure_gradient=pressure_gradient,
    )

    if dry_run:
        print(f"[DRY-RUN] task[{task.index:02d}] {task.task_id}: {' '.join(cmd)}", flush=True)
        return {
            "task_id": task.index,
            "label": task.task_id,
            "status": "dry_run",
            "rc": 0,
            "retry_used": False,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "host": socket.gethostname(),
            "cores": int(os.environ.get("SLURM_NTASKS", "1")),
            "cmd": cmd,
        }

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    print(
        f"[START] task[{task.index:02d}] {task.task_id} | model={task.canopy_model} "
        f"CFM={task.target_cfm:.1f} alpha={task.angle_deg} deg | mesh={mesh_factor:g} iters={iters} "
        f"relax={relax:g} non-ortho={non_ortho} fabric-relax={fabric_relax:g}",
        flush=True,
    )
    rc = run_child_with_sigterm(cmd, cwd=case_dir, env=env, log_path=case_dir / "driver.log", term_flag=term_flag)

    retry_used = False
    retry_attempts = 0
    relax_used = relax
    frel_used = fabric_relax
    retry_ladder = (
        (min(relax, 0.4), min(fabric_relax, 0.05)),
        (min(relax, 0.35), min(fabric_relax, 0.02)),
    )
    for attempt_idx, (cand_relax, cand_frel) in enumerate(retry_ladder, start=1):
        if rc == 0 or term_flag["triggered"] or not retry_on_blowup or task.canopy_model != "fabric":
            break
        sf_log = case_dir / "case" / "log.simpleFoam"
        if simplefoam_ended_cleanly(sf_log):
            print(
                f"[NO-RETRY] {task.task_id} exited rc={rc} AFTER clean simpleFoam End; "
                "skipping CFD retry (inspect driver.log for post-CFD check failure).",
                flush=True,
            )
            break
        if cand_relax >= relax_used and cand_frel >= frel_used:
            continue
        retry_used = True
        retry_attempts = attempt_idx
        relax_used = cand_relax
        frel_used = cand_frel
        print(
            f"[RETRY {attempt_idx}] {task.task_id} exited rc={rc}; retrying with "
            f"--relax={relax_used:g} --fabric-relax={frel_used:g}",
            flush=True,
        )
        for nm in ("driver.log",):
            p = case_dir / nm
            if p.is_file():
                shutil.copy2(p, case_dir / f"{nm}.attempt{attempt_idx}")
        if sf_log.is_file():
            shutil.copy2(sf_log, case_dir / f"log.simpleFoam.attempt{attempt_idx}")
        for sub_dir in ("case", "fields", "out"):
            sp = case_dir / sub_dir
            if sp.exists():
                shutil.rmtree(sp, ignore_errors=True)
        cmd_retry = build_cs_command(
            repo,
            python_exe,
            task,
            seed_path,
            mesh_factor=mesh_factor,
            iters=iters,
            relax=relax_used,
            non_ortho=non_ortho,
            fabric_relax=frel_used,
            fabric_tan=fabric_tan,
            pressure_gradient=pressure_gradient,
        )
        rc = run_child_with_sigterm(
            cmd_retry, cwd=case_dir, env=env, log_path=case_dir / "driver.log", term_flag=term_flag
        )

    status = "timeout_sigterm" if term_flag["triggered"] else ("ok" if rc == 0 else "failed")
    diag_extra: dict[str, Any] = {}
    if status == "ok":
        hist_p = case_dir / "out" / f"{NAME}.json"
        if hist_p.is_file():
            hrows = json.loads(hist_p.read_text(encoding="utf-8"))
            if hrows:
                last_row = hrows[-1]
                diag_extra.update(parse_fabric_log(case_dir / "case" / "log.simpleFoam"))
                diag_extra.update(parse_checkmesh_log(case_dir / "case" / "log.checkMesh"))
                diag_extra.update(parse_tail_forces(case_dir, last_row))
                try:
                    zsum, zbands = analyze_canopy_zones(case_dir, last_row)
                    atomic_write_json(
                        case_dir / "out" / "porosity_zones.json",
                        {"task": asdict(task), "summary": zsum, "bands": zbands},
                    )
                    with (case_dir / "out" / "porosity_zones.csv").open("w", newline="", encoding="utf-8") as fh:
                        w = csv.DictWriter(fh, fieldnames=list(zbands[0].keys()))
                        w.writeheader()
                        w.writerows(zbands)
                    diag_extra["mz_windward_rim"] = zsum.get("mz_windward_rim")
                    diag_extra["cp_out_windward_rim"] = zsum.get("cp_out_windward_rim")
                except Exception as exc:
                    diag_extra["zones_error"] = str(exc)

    elapsed = round(time.monotonic() - t0, 2)
    meta = {
        "task_id": task.index,
        "label": task.task_id,
        "porosity_key": task.porosity_key,
        "canopy_model": task.canopy_model,
        "target_cfm": task.target_cfm,
        "D": task.D,
        "Cw": task.Cw,
        "angle_deg": task.angle_deg,
        "status": status,
        "rc": int(rc),
        "retry_used": retry_used,
        "mesh_factor": mesh_factor,
        "iters": iters,
        "relax": relax,
        "relax_used": relax_used,
        "non_ortho": non_ortho,
        "fabric_relax": fabric_relax,
        "fabric_relax_used": frel_used,
        "fabric_tan": fabric_tan,
        "pressure_gradient": pressure_gradient,
        "elapsed_s": elapsed,
        "finished_utc": utc_now(),
        "host": socket.gethostname(),
        "cores": int(os.environ.get("SLURM_NTASKS", "1")),
        **diag_extra,
    }
    atomic_write_json(case_dir / "task_meta.json", meta)
    print(f"[DONE] task[{task.index:02d}] {task.task_id} status={status} rc={rc} elapsed={elapsed}s", flush=True)
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fixed-shape porosity x angle-of-attack bifurcation study")
    ap.add_argument("--repo", default=str(HERE.parent), help="Repository root directory")
    ap.add_argument("--python", default=sys.executable, help="Python interpreter for cs.py")
    ap.add_argument("--job-id", default=os.environ.get("SLURM_ARRAY_JOB_ID", "local"), help="Slurm array job ID")
    ap.add_argument("--task-id", type=int, default=None, help="Task index 0..35 (defaults to SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--expected-tasks", type=int, default=None, help="Total expected tasks (defaults to 36)")
    ap.add_argument("--ref-8928", default=None, help="Optional path to 8928 (or 8928/a00) reference shape")
    ap.add_argument("--mesh-factor", type=float, default=float(os.environ.get("POROSITY_MESH_FACTOR", "1.25")))
    ap.add_argument("--iters", type=int, default=int(os.environ.get("POROSITY_ITERS", str(DEFAULT_ITERS))))
    ap.add_argument("--relax", type=float, default=float(os.environ.get("POROSITY_RELAX", "0.5")))
    ap.add_argument("--non-ortho", type=int, default=int(os.environ.get("POROSITY_NON_ORTHO", "2")))
    ap.add_argument("--fabric-relax", type=float, default=float(os.environ.get("POROSITY_FABRIC_RELAX", "0.1")))
    ap.add_argument("--fabric-tan", type=float, default=float(os.environ.get("POROSITY_FABRIC_TAN", "0.0")))
    ap.add_argument("--pressure-gradient", default=os.environ.get("POROSITY_PRESSURE_GRADIENT", "default"))
    ap.add_argument("--no-retry", action="store_true", help="Disable automatic gentle retry on porous startup failure")
    ap.add_argument("--list", action="store_true", help="Print the 36-task matrix and exit")
    ap.add_argument("--dry-run", action="store_true", help="Prepare setup and print exact cs.py command without running CFD")
    ap.add_argument("--collect-only", action="store_true", help="Aggregate summary tables without packing")
    ap.add_argument("--pack-only", action="store_true", help="Aggregate and build mail-ready archive for --job-id")
    ap.add_argument("--include-vtp", action="store_true", default=(os.environ.get("PACK_INCLUDE_VTP", "0") == "1"))
    ap.add_argument("--limit-bytes", type=int, default=DEFAULT_LIMIT_BYTES)
    ap.add_argument("--part-bytes", type=int, default=DEFAULT_PART_BYTES)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo = Path(args.repo).resolve()
    tasks = build_tasks()
    levels = build_porosity_levels()

    if args.list:
        print("Porosity levels (similarity-scaled from Rysev 1981 fabric 56011P):")
        for lv in levels:
            d_s = "-" if lv.D is None else f"{lv.D:.3f}"
            cw_s = "-" if lv.Cw is None else f"{lv.Cw:.3f}"
            print(
                f"  {lv.key:<13} {lv.target_cfm:6.1f} CFM | W50={lv.w50_l_m2_s:6.1f} l/(m2*s) | "
                f"C_eff(30m/s)={lv.c_eff_30ms:.4f} | D={d_s:>8} Cw={cw_s:>8} | {lv.reference_note}"
            )
        print(f"\nTasks ({len(tasks)} total):")
        for t in tasks:
            print(f"  [{t.index:02d}] {t.task_id:<18} model={t.canopy_model:<6} CFM={t.target_cfm:6.1f} alpha={t.angle_deg:2d} deg")
        return 0

    study_root = repo / "run" / "porosity_study" / str(args.job_id)

    if args.collect_only:
        res = collect_study(study_root)
        print(f"Collected {res['n_ok']}/{res['n_tasks']} OK cases in {study_root}", flush=True)
        return 0

    if args.pack_only:
        build_archive(
            repo,
            study_root,
            str(args.job_id),
            f"porosity_{args.job_id}",
            limit_bytes=args.limit_bytes,
            part_bytes=args.part_bytes,
            include_vtp=args.include_vtp,
        )
        return 0

    task_id = args.task_id
    if task_id is None:
        raw = os.environ.get("SLURM_ARRAY_TASK_ID")
        if raw is None:
            raise SystemExit("Pass --task-id N or run inside a Slurm job array (SLURM_ARRAY_TASK_ID).")
        task_id = int(raw)
    if not (0 <= task_id < len(tasks)):
        raise SystemExit(f"Invalid task_id={task_id}; expected 0..{len(tasks) - 1}")

    expected_tasks = args.expected_tasks
    if expected_tasks is None:
        expected_tasks = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", str(len(tasks))))

    term_flag = {"triggered": False}

    def handle_term(signum: int, _frame: Any) -> None:
        print(f"\n[SIGNAL] Caught signal {signum}; stopping solver and finalizing archive...", flush=True)
        term_flag["triggered"] = True

    signal.signal(signal.SIGTERM, handle_term)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, handle_term)

    task = tasks[task_id]
    meta = run_single_task(
        repo,
        study_root,
        task,
        python_exe=args.python,
        ref_8928=args.ref_8928,
        mesh_factor=args.mesh_factor,
        iters=args.iters,
        relax=args.relax,
        non_ortho=args.non_ortho,
        fabric_relax=args.fabric_relax,
        fabric_tan=args.fabric_tan,
        pressure_gradient=args.pressure_gradient,
        retry_on_blowup=(not args.no_retry),
        dry_run=args.dry_run,
        term_flag=term_flag,
    )

    if not args.dry_run:
        finalize_and_maybe_pack(
            repo,
            study_root,
            str(args.job_id),
            task_id,
            expected_tasks,
            meta,
            limit_bytes=args.limit_bytes,
            part_bytes=args.part_bytes,
            include_vtp=args.include_vtp,
        )
    return 0 if meta["rc"] == 0 else int(meta["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
