#!/usr/bin/env python3
"""Combo A + B cluster campaign: native porousBafflePressure + fixed unsteady moving-mesh FSI.

Single-sbatch 8-task Slurm array (`--array=0-7%3`, <= 3 nodes x 72 cores = 216 cores max):

  Group A (0..3, pb)    : Native OpenFOAM coupled cyclic ``porousBafflePressure`` (full
                          implicit momentum + k/omega convection across zero-thickness canopy,
                          exact Rysev 1981 D_OF = D_fab/(nu*L), I_OF = 2*Cw/L, relax in 0/p):
                            0. pb_rans_p120_a30  (120 CFM, 30 deg, RANS 2400 iters, m=1.25)
                            1. pb_rans_p274_a30  (274 CFM 56011P, 30 deg, RANS 2400 iters, m=1.25)
                            2. pb_ddes_p274_a30  (274 CFM 56011P, 30 deg, kOmegaSSTDDES, wake=2.5, T=2.0 s)
                            3. pb_rans_p274_a00  (274 CFM 56011P, 0 deg, RANS 2400 iters, m=1.25)

  Group B (4..7, ufsi2) : Fixed unsteady moving-mesh FSI (``unsteady_morph_fsi.py --morph-mode=movemesh``,
                          always-on ``preserveBaffles``, persistent ``Un`` across segment restarts,
                          one-shot ``moveMesh`` between segments + pure ``staticFvMesh`` ``pimpleFoam``):
                            4. ufsi2_imp_a00     (0 CFM wall, 0 deg, T=2.0 s = 40 x 0.05 s, Aitken)
                            5. ufsi2_imp_a30     (0 CFM wall, 30 deg, T=1.5 s = 30 x 0.05 s, IQN-ILS)
                            6. ufsi2_imp_a49     (0 CFM wall, 49 deg, T=1.5 s = 30 x 0.05 s, IQN-ILS)
                            7. ufsi2_p274_a30    (true 274 CFM 56011P, 30 deg, T=1.5 s = 30 x 0.05 s, IQN-ILS)

Automatically aggregates porous_ufsi_summary.{csv,json,md}, porous_ufsi_zones_summary.csv,
porous_ufsi_ufsi_segments.csv and packs mail-ready outer .zip (<= 32 MB each, SHA256SUMS*.txt
inside) in transfer_porous_ufsi_<JOBID>/ under an atomic POSIX mkdir lock + squeue fallback.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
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

import porosity_moment_study as pms  # noqa: E402

STUDY_DIR_NAME = "porous_ufsi"
TAG_PREFIX = "porous_ufsi"
COMBO_ANGLES: tuple[int, ...] = (0, 30, 49)

DEFAULT_PB_MESH_FACTOR = 1.25
DEFAULT_PB_RANS_ITERS = 2400
DEFAULT_PB_DDES_WARMUP_ITERS = 600
DEFAULT_PB_DDES_DURATION = 2.0
DEFAULT_PB_DDES_AVG_START = 1.0
DEFAULT_PB_DDES_SAMPLE_INTERVAL = 0.01
DEFAULT_PB_DDES_MAX_CO = 0.25
DEFAULT_PB_DDES_MAX_DT = 0.001
DEFAULT_PB_DDES_OUTER = 2
DEFAULT_PB_DDES_NON_ORTHO = 1
DEFAULT_PB_DDES_WAKE = 2.5

DEFAULT_UFSI_MESH_FACTOR = 1.0
DEFAULT_UFSI_WARMUP_ITERS = 600
DEFAULT_UFSI_DURATION_A00 = 2.0
DEFAULT_UFSI_DURATION_TILT = 1.5
DEFAULT_UFSI_SEG = 0.05
DEFAULT_UFSI_MAX_CO = 0.5
DEFAULT_UFSI_MAX_DT = 0.001
DEFAULT_UFSI_OUTER = 2
DEFAULT_UFSI_NON_ORTHO = 1
DEFAULT_UFSI_SURFACE_STRIDE = 20
DEFAULT_UFSI_FABRIC_RELAX = 0.001
DEFAULT_UFSI_IQN_MAX_RATIO = 1.0


@dataclass(frozen=True)
class ComboTask:
    index: int
    task_id: str
    group: str                 # "pb" | "ufsi2"
    mode: str                  # "rans" | "ddes" | "movemesh"
    porosity_key: str
    canopy_model: str          # "wall" | "fabric"
    target_cfm: float
    D: float | None
    Cw: float | None
    c_eff_30ms: float
    angle_deg: int
    wake_d0: float
    jump_relax: float | None
    eq_relax: float | None
    ufsi_accel: str | None     # "aitken" | "iqn_ils" | None
    ufsi_duration_s: float | None
    pack_vtp_default: bool
    purpose: str


def _level_map() -> dict[str, pms.PorosityLevel]:
    return {lv.key: lv for lv in pms.build_porosity_levels()}


def build_combo_tasks(
    *,
    ddes_wake: float = DEFAULT_PB_DDES_WAKE,
    ufsi_duration_a00: float = DEFAULT_UFSI_DURATION_A00,
    ufsi_duration_tilt: float = DEFAULT_UFSI_DURATION_TILT,
) -> list[ComboTask]:
    """Return the fixed 8-task matrix for Combo A + B (indices 0..7)."""
    lmap = _level_map()
    specs: list[tuple[Any, ...]] = [
        # Group A: Native coupled cyclic porousBafflePressure
        (
            "pb_rans_p120_a30", "pb", "rans", "p120_cfm", 30, 0.0, 0.01, 0.5, None, None, True,
            "Coupled cyclic porousBafflePressure RANS at 120 CFM, 30 deg (vs fabricU -0.0245 / H&H -0.038)",
        ),
        (
            "pb_rans_p274_a30", "pb", "rans", "p274_56011p", 30, 0.0, 0.02, 0.5, None, None, True,
            "Coupled cyclic porousBafflePressure RANS at 274 CFM (56011P), 30 deg (vs fabricU -0.0885 / Nosarev +0.026)",
        ),
        (
            "pb_ddes_p274_a30", "pb", "ddes", "p274_56011p", 30, float(ddes_wake), 0.02, 0.5, None, None, True,
            "Coupled cyclic porousBafflePressure kOmegaSSTDDES + wake=2.5 at 274 CFM, 30 deg (vs fabricU DDES -0.1243)",
        ),
        (
            "pb_rans_p274_a00", "pb", "rans", "p274_56011p", 0, 0.0, 0.02, 0.5, None, None, True,
            "Coupled cyclic porousBafflePressure RANS at 274 CFM (56011P), 0 deg (Cx, Un, meridian Cp vs fabricU)",
        ),
        # Group B: Fixed moving-mesh unsteady FSI (movemesh + preserveBaffles + persistent Un)
        (
            "ufsi2_imp_a00", "ufsi2", "movemesh", "p000_wall", 0, 0.0, None, None, "aitken", float(ufsi_duration_a00), False,
            "Fixed moving-mesh uFSI at impermeable 0 deg (T=2.0 s, ~18 Nosarev breathing periods Sh~1.2)",
        ),
        (
            "ufsi2_imp_a30", "ufsi2", "movemesh", "p000_wall", 30, 0.0, None, None, "iqn_ils", float(ufsi_duration_tilt), False,
            "Fixed moving-mesh uFSI + IQN-ILS at impermeable 30 deg (breathing impact on m_z vs rigid DDES +0.0329)",
        ),
        (
            "ufsi2_imp_a49", "ufsi2", "movemesh", "p000_wall", 49, 0.0, None, None, "iqn_ils", float(ufsi_duration_tilt), False,
            "Fixed moving-mesh uFSI + IQN-ILS at impermeable 49 deg (bistable trim + displacementLaplacian ceiling)",
        ),
        (
            "ufsi2_p274_a30", "ufsi2", "movemesh", "p274_56011p", 30, 0.0, None, None, "iqn_ils", float(ufsi_duration_tilt), False,
            "Fixed moving-mesh porous uFSI + persistent Un at true 274 CFM (56011P), 30 deg",
        ),
    ]

    tasks: list[ComboTask] = []
    for idx, sp in enumerate(specs):
        tid, grp, mode, pkey, ang, wake, jrel, erel, accel, udur, pvtp, purp = sp
        lv = lmap[pkey]
        tasks.append(
            ComboTask(
                index=idx,
                task_id=tid,
                group=grp,
                mode=mode,
                porosity_key=lv.key,
                canopy_model=lv.canopy_model,
                target_cfm=lv.target_cfm,
                D=lv.D,
                Cw=lv.Cw,
                c_eff_30ms=lv.c_eff_30ms,
                angle_deg=int(ang),
                wake_d0=float(wake),
                jump_relax=jrel,
                eq_relax=erel,
                ufsi_accel=accel,
                ufsi_duration_s=udur,
                pack_vtp_default=bool(pvtp),
                purpose=str(purp),
            )
        )
    return tasks


def ensure_combo_setup(
    study_root: Path,
    repo: Path,
    *,
    ref_8928: str | None,
    pb_mesh_factor: float,
    pb_rans_iters: int,
    pb_ddes_duration: float,
    pb_ddes_wake: float,
    ufsi_mesh_factor: float,
    ufsi_duration_a00: float,
    ufsi_duration_tilt: float,
    ufsi_seg: float,
) -> dict[str, Any]:
    """Create shared rotated seed_aXX.npy files once under an atomic POSIX mkdir lock."""
    setup_dir = study_root / "setup"
    manifest_path = setup_dir / "study_manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    study_root.mkdir(parents=True, exist_ok=True)
    lock_dir = study_root / ".setup.lock"
    if not pms.acquire_mkdir_lock(lock_dir, timeout_s=600.0):
        raise RuntimeError(f"Timed out acquiring setup lock {lock_dir}")
    try:
        if manifest_path.is_file():
            return json.loads(manifest_path.read_text(encoding="utf-8"))

        from parafoil.inflation.constraints import MeanAxisConstraint

        mesh, prov = pms._load_or_build_base_shape(repo, ref_8928)
        setup_dir.mkdir(parents=True, exist_ok=True)
        ref_a00_path = setup_dir / "reference_a00.npy"
        np.save(ref_a00_path, mesh.position)

        seeds: dict[str, dict[str, Any]] = {}
        for ang in COMBO_ANGLES:
            rotated = MeanAxisConstraint(mesh, float(ang)).align_initial(mesh.position)
            rotated = rotated - rotated[mesh.confluence[0]]
            seed_name = f"seed_a{ang:02d}.npy"
            seed_path = setup_dir / seed_name
            np.save(seed_path, rotated)
            seeds[str(ang)] = {
                "file": seed_name,
                "sha256": pms.sha256_file(seed_path),
            }

        tasks = build_combo_tasks(
            ddes_wake=pb_ddes_wake,
            ufsi_duration_a00=ufsi_duration_a00,
            ufsi_duration_tilt=ufsi_duration_tilt,
        )
        manifest = {
            "study": "porous_baffle_and_ufsi_v2",
            "created_utc": pms.utc_now(),
            "D0": pms.D0,
            "S0": pms.S0,
            "V": pms.SPEED,
            "rho": pms.RHO,
            "nu": pms.NU,
            "cord_mm": pms.CORD_MM,
            "cord_cd": pms.CORD_CD,
            "turbulence_length_m": pms.TURBULENCE_LENGTH,
            "pb_mesh_factor": pb_mesh_factor,
            "pb_rans_iters": pb_rans_iters,
            "pb_ddes_duration": pb_ddes_duration,
            "pb_ddes_wake": pb_ddes_wake,
            "ufsi_mesh_factor": ufsi_mesh_factor,
            "ufsi_duration_a00": ufsi_duration_a00,
            "ufsi_duration_tilt": ufsi_duration_tilt,
            "ufsi_seg": ufsi_seg,
            "angles_deg": list(COMBO_ANGLES),
            "geometry_provenance": prov,
            "reference_a00_sha256": pms.sha256_file(ref_a00_path),
            "seeds": seeds,
            "tasks": [asdict(t) for t in tasks],
        }
        pms.atomic_write_json(manifest_path, manifest)
        return manifest
    finally:
        pms.release_mkdir_lock(lock_dir)


def build_combo_command(
    repo: Path,
    python_exe: str,
    task: ComboTask,
    seed_path: Path,
    case_dir: Path,
    *,
    pb_mesh_factor: float = DEFAULT_PB_MESH_FACTOR,
    pb_rans_iters: int = DEFAULT_PB_RANS_ITERS,
    pb_ddes_warmup_iters: int = DEFAULT_PB_DDES_WARMUP_ITERS,
    pb_ddes_duration: float = DEFAULT_PB_DDES_DURATION,
    pb_ddes_avg_start: float = DEFAULT_PB_DDES_AVG_START,
    pb_ddes_sample_interval: float = DEFAULT_PB_DDES_SAMPLE_INTERVAL,
    pb_ddes_max_co: float = DEFAULT_PB_DDES_MAX_CO,
    pb_ddes_max_dt: float = DEFAULT_PB_DDES_MAX_DT,
    pb_ddes_outer: int = DEFAULT_PB_DDES_OUTER,
    pb_ddes_non_ortho: int = DEFAULT_PB_DDES_NON_ORTHO,
    jump_relax_override: float | None = None,
    eq_relax_override: float | None = None,
    ufsi_mesh_factor: float = DEFAULT_UFSI_MESH_FACTOR,
    ufsi_warmup_iters: int = DEFAULT_UFSI_WARMUP_ITERS,
    ufsi_seg: float = DEFAULT_UFSI_SEG,
    ufsi_max_co: float = DEFAULT_UFSI_MAX_CO,
    ufsi_max_dt: float = DEFAULT_UFSI_MAX_DT,
    ufsi_outer: int = DEFAULT_UFSI_OUTER,
    ufsi_non_ortho: int = DEFAULT_UFSI_NON_ORTHO,
    ufsi_surface_stride: int = DEFAULT_UFSI_SURFACE_STRIDE,
    ufsi_fabric_relax: float = DEFAULT_UFSI_FABRIC_RELAX,
    ufsi_iqn_max_ratio: float = DEFAULT_UFSI_IQN_MAX_RATIO,
    cores: int | None = None,
) -> list[str]:
    """Construct exact CLI command for Group A (porousBafflePressure) or Group B (uFSI v2)."""
    n_cores = int(cores if cores is not None else os.environ.get("SLURM_NTASKS", "72"))

    if task.group == "pb":
        if task.D is None or task.Cw is None:
            raise ValueError(f"Group A porousBafflePressure task {task.task_id} requires D and Cw")
        jrel = task.jump_relax if jump_relax_override is None else float(jump_relax_override)
        erel = task.eq_relax if eq_relax_override is None else float(eq_relax_override)
        iters = pb_ddes_warmup_iters if task.mode == "ddes" else pb_rans_iters
        cmd = [
            python_exe,
            "-B",
            "-u",
            str(repo / "coupled" / "porous_baffle_driver.py"),
            "--work-dir", str(case_dir),
            "--seed", str(seed_path),
            "--angle", str(task.angle_deg),
            "--fabric", f"{task.D:.6g},{task.Cw:.6g}",
            "--mode", task.mode,
            "--mesh", f"{pb_mesh_factor:g}",
            "--wake", f"{task.wake_d0:g}",
            "--iters", str(int(iters)),
            "--eq-relax", f"{erel:g}",
            "--jump-relax", f"{jrel:g}",
            "--non-ortho", "2",
            "--cores", str(n_cores),
        ]
        if task.mode == "ddes":
            cmd.extend([
                "--ddes-duration", f"{pb_ddes_duration:g}",
                "--ddes-avg-start", f"{pb_ddes_avg_start:g}",
                "--ddes-sample-interval", f"{pb_ddes_sample_interval:g}",
                "--ddes-max-co", f"{pb_ddes_max_co:g}",
                "--ddes-max-dt", f"{pb_ddes_max_dt:g}",
                "--ddes-outer", str(int(pb_ddes_outer)),
                "--ddes-non-ortho", str(int(pb_ddes_non_ortho)),
            ])
        return cmd

    if task.group == "ufsi2":
        if task.ufsi_accel is None or task.ufsi_duration_s is None:
            raise ValueError(f"Group B uFSI task {task.task_id} missing ufsi_accel or ufsi_duration_s")
        cmd = [
            python_exe,
            "-B",
            "-u",
            str(repo / "coupled" / "unsteady_morph_fsi.py"),
            "--work-dir", str(case_dir),
            "--seed", str(seed_path),
            "--angle", str(task.angle_deg),
            "--mesh", f"{ufsi_mesh_factor:g}",
            "--warmup-iters", str(int(ufsi_warmup_iters)),
            "--duration", f"{task.ufsi_duration_s:g}",
            "--seg", f"{ufsi_seg:g}",
            "--max-co", f"{ufsi_max_co:g}",
            "--max-dt", f"{ufsi_max_dt:g}",
            "--outer", str(int(ufsi_outer)),
            "--non-ortho", str(int(ufsi_non_ortho)),
            "--surface-stride", str(int(ufsi_surface_stride)),
            "--ufsi-accel", task.ufsi_accel,
            "--iqn-max-ratio", f"{ufsi_iqn_max_ratio:g}",
            "--morph-mode", "movemesh",
            "--unsteady-fabric-relax", f"{ufsi_fabric_relax:g}",
            "--cores", str(n_cores),
        ]
        if task.canopy_model == "fabric":
            if task.D is None or task.Cw is None:
                raise ValueError(f"Missing fabric coefficients for {task.task_id}")
            cmd.extend(["--fabric", f"{task.D:.6g},{task.Cw:.6g}"])
        return cmd

    raise ValueError(f"Unknown task group: {task.group!r}")


def run_combo_task(
    repo: Path,
    study_root: Path,
    task: ComboTask,
    *,
    python_exe: str,
    ref_8928: str | None,
    pb_mesh_factor: float,
    pb_rans_iters: int,
    pb_ddes_warmup_iters: int,
    pb_ddes_duration: float,
    pb_ddes_avg_start: float,
    pb_ddes_sample_interval: float,
    pb_ddes_max_co: float,
    pb_ddes_max_dt: float,
    pb_ddes_outer: int,
    pb_ddes_non_ortho: int,
    pb_ddes_wake: float,
    ufsi_mesh_factor: float,
    ufsi_warmup_iters: int,
    ufsi_duration_a00: float,
    ufsi_duration_tilt: float,
    ufsi_seg: float,
    ufsi_max_co: float,
    ufsi_max_dt: float,
    ufsi_outer: int,
    ufsi_non_ortho: int,
    ufsi_surface_stride: int,
    ufsi_fabric_relax: float,
    ufsi_iqn_max_ratio: float,
    retry_on_blowup: bool,
    dry_run: bool,
    term_flag: dict[str, bool],
) -> dict[str, Any]:
    t0 = time.monotonic()
    manifest = ensure_combo_setup(
        study_root,
        repo,
        ref_8928=ref_8928,
        pb_mesh_factor=pb_mesh_factor,
        pb_rans_iters=pb_rans_iters,
        pb_ddes_duration=pb_ddes_duration,
        pb_ddes_wake=pb_ddes_wake,
        ufsi_mesh_factor=ufsi_mesh_factor,
        ufsi_duration_a00=ufsi_duration_a00,
        ufsi_duration_tilt=ufsi_duration_tilt,
        ufsi_seg=ufsi_seg,
    )
    seed_path = study_root / "setup" / manifest["seeds"][str(task.angle_deg)]["file"]
    case_dir = study_root / "cases" / task.task_id
    case_dir.mkdir(parents=True, exist_ok=True)

    cmd = build_combo_command(
        repo,
        python_exe,
        task,
        seed_path,
        case_dir,
        pb_mesh_factor=pb_mesh_factor,
        pb_rans_iters=pb_rans_iters,
        pb_ddes_warmup_iters=pb_ddes_warmup_iters,
        pb_ddes_duration=pb_ddes_duration,
        pb_ddes_avg_start=pb_ddes_avg_start,
        pb_ddes_sample_interval=pb_ddes_sample_interval,
        pb_ddes_max_co=pb_ddes_max_co,
        pb_ddes_max_dt=pb_ddes_max_dt,
        pb_ddes_outer=pb_ddes_outer,
        pb_ddes_non_ortho=pb_ddes_non_ortho,
        ufsi_mesh_factor=ufsi_mesh_factor,
        ufsi_warmup_iters=ufsi_warmup_iters,
        ufsi_seg=ufsi_seg,
        ufsi_max_co=ufsi_max_co,
        ufsi_max_dt=ufsi_max_dt,
        ufsi_outer=ufsi_outer,
        ufsi_non_ortho=ufsi_non_ortho,
        ufsi_surface_stride=ufsi_surface_stride,
        ufsi_fabric_relax=ufsi_fabric_relax,
        ufsi_iqn_max_ratio=ufsi_iqn_max_ratio,
    )

    if dry_run:
        subprocess.run([*cmd, "--dry-run"], cwd=case_dir, check=True)
        print(f"[DRY-RUN] task[{task.index:02d}] {task.task_id} ({task.group}): {' '.join(cmd)}", flush=True)
        return {
            "task_id": task.index,
            "label": task.task_id,
            "group": task.group,
            "mode": task.mode,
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
        f"[START] task[{task.index:02d}] {task.task_id} | group={task.group} mode={task.mode} "
        f"CFM={task.target_cfm:.1f} alpha={task.angle_deg} deg",
        flush=True,
    )
    rc = pms.run_child_with_sigterm(cmd, cwd=case_dir, env=env, log_path=case_dir / "driver.log", term_flag=term_flag)

    retry_used = False
    jrel_used = task.jump_relax
    erel_used = task.eq_relax

    # Gentle jump-relaxation retry for Group A porousBafflePressure if solver diverges
    if rc != 0 and not term_flag["triggered"] and retry_on_blowup and task.group == "pb":
        cand_jrel = min(0.005 if task.target_cfm < 150.0 else 0.01, float(jrel_used or 0.02) * 0.5)
        cand_erel = 0.4
        retry_used = True
        jrel_used = cand_jrel
        erel_used = cand_erel
        print(
            f"[RETRY 1] {task.task_id} rc={rc}; retrying porousBafflePressure with "
            f"jump_relax={jrel_used:g}, eq_relax={erel_used:g}",
            flush=True,
        )
        for fname in ("driver.log", "rans.log", "ddes.log"):
            fp = case_dir / fname
            if fp.is_file():
                shutil.copy2(fp, case_dir / f"{fname}.attempt1")
        for sf_name in ("log.simpleFoam", "log.pimpleFoam.ddes"):
            sf = case_dir / "case" / sf_name
            if sf.is_file():
                shutil.copy2(sf, case_dir / f"{sf_name}.attempt1")
        for sub_d in ("case", "out"):
            sp = case_dir / sub_d
            if sp.exists():
                shutil.rmtree(sp, ignore_errors=True)
        cmd_retry = build_combo_command(
            repo,
            python_exe,
            task,
            seed_path,
            case_dir,
            pb_mesh_factor=pb_mesh_factor,
            pb_rans_iters=pb_rans_iters,
            pb_ddes_warmup_iters=pb_ddes_warmup_iters,
            pb_ddes_duration=pb_ddes_duration,
            pb_ddes_avg_start=pb_ddes_avg_start,
            pb_ddes_sample_interval=pb_ddes_sample_interval,
            pb_ddes_max_co=pb_ddes_max_co,
            pb_ddes_max_dt=pb_ddes_max_dt,
            pb_ddes_outer=pb_ddes_outer,
            pb_ddes_non_ortho=pb_ddes_non_ortho,
            jump_relax_override=jrel_used,
            eq_relax_override=erel_used,
        )
        rc = pms.run_child_with_sigterm(
            cmd_retry, cwd=case_dir, env=env, log_path=case_dir / "driver.log", term_flag=term_flag
        )

    status = "timeout_sigterm" if term_flag["triggered"] else ("ok" if rc == 0 else "failed")
    diag_extra: dict[str, Any] = {}
    if task.group == "pb":
        pb_p = case_dir / "out" / "porous_baffle_summary.json"
        if pb_p.is_file():
            psum = json.loads(pb_p.read_text(encoding="utf-8"))
            diag_extra.update({
                k: psum.get(k)
                for k in (
                    "cells", "cx_total", "cy_total", "mz_total", "cord_cx", "cord_mz",
                    "mean_Un_ms", "flux_m3s", "law_median_rel_err",
                    "mz_windward", "mz_leeward", "mz_windward_rim",
                    "cp_out_windward_rim", "dcp_windward_rim", "dcp_mean",
                    "ddes_cx_total", "ddes_mz_total", "ddes_mz_std", "ddes_freq_hz", "ddes_strouhal",
                )
            })
    else:
        ufsi_p = case_dir / "out" / "ufsi_summary.json"
        if ufsi_p.is_file():
            usum = json.loads(ufsi_p.read_text(encoding="utf-8"))
            if usum.get("status") == "morph_limit_reached":
                status = "morph_limit_reached"
            diag_extra.update({
                "ufsi_segments_completed": usum.get("segments_completed"),
                "ufsi_last_time_s": usum.get("last_time_s"),
                "ufsi_max_cum_disp_mm": usum.get("max_cum_disp_mm"),
                "ufsi_max_non_ortho": usum.get("max_observed_non_ortho"),
                "ufsi_max_skewness": usum.get("max_observed_skewness"),
                "ufsi_2nd_half_cx": usum.get("second_half_cx_mean"),
                "ufsi_2nd_half_mz": usum.get("second_half_mz_mean"),
                "ufsi_2nd_half_mz_std": usum.get("second_half_mz_std"),
                "ufsi_2nd_half_dp_d0": usum.get("second_half_dp_d0_mean"),
                "ufsi_2nd_half_Un_ms": usum.get("second_half_fabric_Un_ms"),
                "ufsi_breakdown": usum.get("morph_breakdown"),
            })

    elapsed = round(time.monotonic() - t0, 2)
    meta = {
        "task_id": task.index,
        "label": task.task_id,
        "group": task.group,
        "mode": task.mode,
        "porosity_key": task.porosity_key,
        "canopy_model": task.canopy_model,
        "target_cfm": task.target_cfm,
        "angle_deg": task.angle_deg,
        "wake_d0": task.wake_d0,
        "jump_relax_used": jrel_used,
        "eq_relax_used": erel_used,
        "ufsi_accel": task.ufsi_accel,
        "status": status,
        "rc": int(rc),
        "retry_used": retry_used,
        "elapsed_s": elapsed,
        "finished_utc": pms.utc_now(),
        "host": socket.gethostname(),
        "cores": int(os.environ.get("SLURM_NTASKS", "1")),
        **diag_extra,
    }
    pms.atomic_write_json(case_dir / "task_meta.json", meta)
    print(f"[DONE] task[{task.index:02d}] {task.task_id} status={status} rc={rc} elapsed={elapsed}s", flush=True)
    return meta


def collect_combo_study(study_root: Path) -> dict[str, Any]:
    """Aggregate all 8 tasks across Groups A (pb) and B (ufsi2) into CSV, JSON, and Markdown."""
    tasks = build_combo_tasks()
    summary_rows: list[dict[str, Any]] = []
    zone_rows: list[dict[str, Any]] = []
    ufsi_seg_rows: list[dict[str, Any]] = []

    for task in tasks:
        cdir = study_root / "cases" / task.task_id
        meta_p = cdir / "task_meta.json"
        pb_p = cdir / "out" / "porous_baffle_summary.json"
        zones_p = cdir / "out" / "porosity_zones.json"
        ufsi_sum_p = cdir / "out" / "ufsi_summary.json"
        ufsi_hist_p = cdir / "out" / "ufsi_history.json"

        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        psum = json.loads(pb_p.read_text(encoding="utf-8")) if pb_p.is_file() else {}
        zpayload = json.loads(zones_p.read_text(encoding="utf-8")) if zones_p.is_file() else {}
        zsum = zpayload.get("summary", {})
        usum = json.loads(ufsi_sum_p.read_text(encoding="utf-8")) if ufsi_sum_p.is_file() else {}
        uhist = json.loads(ufsi_hist_p.read_text(encoding="utf-8")) if ufsi_hist_p.is_file() else []

        rec: dict[str, Any] = {
            "index": task.index,
            "task_id": task.task_id,
            "group": task.group,
            "mode": task.mode,
            "target_cfm": task.target_cfm,
            "angle_deg": task.angle_deg,
            "status": meta.get("status", "missing"),
            "rc": meta.get("rc"),
            "retry_used": meta.get("retry_used", False),
            "elapsed_s": meta.get("elapsed_s"),
            "cells": psum.get("cells") or (usum.get("base_checkmesh") or {}).get("cells"),
            "cx": psum.get("cx_total") if psum else usum.get("second_half_cx_mean"),
            "cy": psum.get("cy_total") if psum else None,
            "mz": psum.get("mz_total") if psum else usum.get("second_half_mz_mean"),
            "mz_std": psum.get("ddes_mz_std") if psum else usum.get("second_half_mz_std"),
            "mean_Un_ms": psum.get("mean_Un_ms") if psum else usum.get("second_half_fabric_Un_ms"),
            "flux_m3s": psum.get("flux_m3s") if psum else usum.get("second_half_fabric_flux_m3s"),
            "law_median_rel_err": psum.get("law_median_rel_err"),
            "mz_windward_rim": zsum.get("mz_windward_rim"),
            "cp_out_windward_rim": zsum.get("cp_out_windward_rim"),
            "dcp_windward_rim": zsum.get("dcp_windward_rim"),
            "ddes_freq_hz": psum.get("ddes_freq_hz"),
            "ddes_strouhal": psum.get("ddes_strouhal"),
            "ufsi_segments": usum.get("segments_completed"),
            "ufsi_last_time_s": usum.get("last_time_s"),
            "ufsi_max_disp_mm": usum.get("max_cum_disp_mm"),
            "ufsi_max_non_ortho": usum.get("max_observed_non_ortho"),
            "ufsi_max_skewness": usum.get("max_observed_skewness"),
            "ufsi_dp_d0_mean": usum.get("second_half_dp_d0_mean"),
            "ufsi_dp_d0_std": usum.get("second_half_dp_d0_std"),
        }
        summary_rows.append(rec)

        for zb in zpayload.get("bands", []):
            zone_rows.append({
                "index": task.index,
                "task_id": task.task_id,
                "mode": task.mode,
                "target_cfm": task.target_cfm,
                "angle_deg": task.angle_deg,
                **zb,
            })

        for seg_r in uhist:
            iqd = seg_r.get("iqn_diag") or {}
            ufsi_seg_rows.append({
                "index": task.index,
                "task_id": task.task_id,
                "target_cfm": task.target_cfm,
                "angle_deg": task.angle_deg,
                "ufsi_accel": task.ufsi_accel,
                "seg": seg_r.get("seg"),
                "t_end": seg_r.get("t_end"),
                "cx_total": seg_r.get("cx_total"),
                "mz_total": seg_r.get("mz_total"),
                "dp_d0": seg_r.get("dp_d0"),
                "gap_mean_mm": seg_r.get("gap_mean_mm"),
                "seg_max_disp_mm": seg_r.get("seg_max_disp_mm"),
                "cum_max_disp_mm": seg_r.get("cum_max_disp_mm"),
                "max_non_ortho": seg_r.get("max_non_ortho"),
                "max_skewness": seg_r.get("max_skewness"),
                "checkmesh_ok": seg_r.get("checkmesh_ok"),
                "fabric_first_Un_ms": seg_r.get("fabric_first_Un_ms"),
                "fabric_last_Un_ms": seg_r.get("fabric_last_Un_ms"),
                "fabric_last_flux_m3s": seg_r.get("fabric_last_flux_m3s"),
                "omega_eff": seg_r.get("omega_eff"),
                "iqn_method": iqd.get("method"),
            })

    if summary_rows:
        with (study_root / "porous_ufsi_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
    if zone_rows:
        with (study_root / "porous_ufsi_zones_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(zone_rows[0].keys()))
            w.writeheader()
            w.writerows(zone_rows)
    if ufsi_seg_rows:
        with (study_root / "porous_ufsi_ufsi_segments.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ufsi_seg_rows[0].keys()))
            w.writeheader()
            w.writerows(ufsi_seg_rows)

    payload = {
        "created_utc": pms.utc_now(),
        "study_root": str(study_root),
        "n_tasks": len(summary_rows),
        "n_ok": sum(1 for r in summary_rows if r["status"] in {"ok", "morph_limit_reached"}),
        "cases": summary_rows,
    }
    pms.atomic_write_json(study_root / "porous_ufsi_summary.json", payload)

    def fmt(v: Any, spec: str = ".4f") -> str:
        return "-" if v is None else format(float(v), spec)

    md = [
        "# Combo A + B Summary (porousBafflePressure + Fixed uFSI v2)",
        "",
        f"- Generated UTC: `{payload['created_utc']}`",
        f"- Completed (OK / morph_limit_reached): **{payload['n_ok']} / {payload['n_tasks']}**",
        "",
        "| # | Task | Group | Mode | CFM | alpha | Status | c_x | m_z (std) | Un m/s | uFSI disp / maxSkew |",
        "|---:|---|---|---|---:|---:|---|---:|---|---:|---|",
    ]
    for r in summary_rows:
        mz_str = fmt(r["mz"], "+.4f") if r["mz_std"] is None else f"{r['mz']:+.4f} ({r['mz_std']:.4f})"
        u_str = (
            "-"
            if r["ufsi_segments"] is None
            else f"{fmt(r['ufsi_max_disp_mm'], '.1f')} mm / {fmt(r['ufsi_max_skewness'], '.2f')}"
        )
        md.append(
            f"| {r['index']} | `{r['task_id']}` | `{r['group']}` | `{r['mode']}` | "
            f"{fmt(r['target_cfm'], '.1f')} | {r['angle_deg']} | `{r['status']}` | "
            f"{fmt(r['cx'], '.4f')} | {mz_str} | {fmt(r['mean_Un_ms'], '.2f')} | {u_str} |"
        )
    (study_root / "porous_ufsi_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


def want_file_combo(
    rel_posix: str,
    name: str,
    *,
    include_pb_vtp: bool,
    include_ufsi_vtp: bool,
    pb_vtp_ids: set[str],
) -> bool:
    low = name.lower()
    if any(low.endswith(ext) for ext in pms.SKIP_EXTS):
        return False
    _, ext = os.path.splitext(name)
    if ext.lower() in pms.KEEP_EXTS:
        return True
    if name in pms.KEEP_NAMES or name.startswith("log.") or name.endswith(".log"):
        return True
    if "/system/" in rel_posix:
        return True
    for pp_keep in ("/postProcessing/forces", "/postProcessing/cords", "/postProcessing/canopyFlux", "/postProcessing/pMaster", "/postProcessing/pSlave"):
        if pp_keep in rel_posix:
            return True
    if name in {"master.vtp", "slave.vtp"} and ("/postProcessing/surfacePressure/" in rel_posix or "/postProcessing/surfacePressureMean/" in rel_posix):
        if include_pb_vtp and any(f"/cases/{tid}/" in rel_posix for tid in pb_vtp_ids):
            return True
        if include_ufsi_vtp:
            return True
    return False


def build_combo_archive(
    repo: Path,
    study_root: Path,
    job_id: str,
    tag: str,
    *,
    limit_bytes: int = pms.DEFAULT_LIMIT_BYTES,
    part_bytes: int = pms.DEFAULT_PART_BYTES,
    include_pb_vtp: bool = True,
    include_ufsi_vtp: bool = False,
) -> list[Path]:
    """Collect summaries, sacct, CHAIN_STATUS, and pack mail-ready outer .zip <= 32 MB."""
    collect_combo_study(study_root)
    state_dir = study_root / ".state"
    pb_vtp_ids = {t.task_id for t in build_combo_tasks() if t.pack_vtp_default}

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
                if d not in pms.PRUNE_DIRS
                and not d.startswith("processor")
                and d not in {".pack.lock", ".setup.lock", "cut", "sets", "0.orig"}
            )
            cur_p = Path(cur)
            for fn in sorted(fnames):
                fp = cur_p / fn
                if fp.is_symlink() or not fp.is_file():
                    continue
                rel = fp.relative_to(repo).as_posix()
                if want_file_combo(
                    rel,
                    fn,
                    include_pb_vtp=include_pb_vtp,
                    include_ufsi_vtp=include_ufsi_vtp,
                    pb_vtp_ids=pb_vtp_ids,
                ):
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
        now = pms.utc_now()
        status_name = f"CHAIN_STATUS_{tag}.txt"
        counts: dict[str, int] = {}
        task_lines: list[str] = []
        for row in sorted(task_rows, key=lambda r: int(r.get("task_id", -1))):
            st = str(row.get("status", "unknown"))
            counts[st] = counts.get(st, 0) + 1
            task_lines.append(
                f"  [{int(row.get('task_id', -1)):02d}] {row.get('label', '?'):<20} "
                f"group={str(row.get('group', '?')):<5} mode={str(row.get('mode', '?')):<8} "
                f"status={st:<20} rc={row.get('rc', '?')} retry={int(bool(row.get('retry_used')))} "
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
            f"include_pb_vtp={int(include_pb_vtp)}\ninclude_ufsi_vtp={int(include_ufsi_vtp)}\n"
            f"limit_bytes={limit_bytes}\npart_bytes={part_bytes}\n"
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
        inner_sha = pms.sha256_file(inner_path)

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
                    psha = pms.sha256_file(ppath)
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
            print(f"  {zp.relative_to(repo)}  ({zp.stat().st_size:,} B = {zp.stat().st_size/1e6:.2f} MB)  sha256={pms.sha256_file(zp)}", flush=True)
        return final_paths
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def finalize_combo_and_maybe_pack(
    repo: Path,
    study_root: Path,
    job_id: str,
    task_id: int,
    expected_tasks: int,
    done_record: dict[str, Any],
    *,
    limit_bytes: int = pms.DEFAULT_LIMIT_BYTES,
    part_bytes: int = pms.DEFAULT_PART_BYTES,
    include_pb_vtp: bool = True,
    include_ufsi_vtp: bool = False,
) -> list[Path] | None:
    """Record task completion and build archive exactly once when last task finishes."""
    state_dir = study_root / ".state"
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_dir = study_root / ".pack.lock"
    marker = state_dir / ".packed"
    tag = f"{TAG_PREFIX}_{job_id}"

    if not pms.acquire_mkdir_lock(lock_dir, timeout_s=900.0):
        print(f"[WARN] Could not acquire {lock_dir}; writing task status without packing.", flush=True)
        pms.atomic_write_json(state_dir / f"task_{task_id:03d}.done", done_record)
        return None

    try:
        pms.atomic_write_json(state_dir / f"task_{task_id:03d}.done", done_record)
        if marker.is_file():
            return None
        done_count = len(list(state_dir.glob("task_*.done")))
        should_pack = done_count >= expected_tasks
        reason = f"done_count={done_count}/{expected_tasks}"
        if not should_pack:
            others = pms.other_active_array_tasks(job_id, task_id)
            if others == 0:
                should_pack = True
                reason = f"squeue_fallback (done_count={done_count}/{expected_tasks}, other_active=0)"
        if not should_pack:
            print(f"[STATE] Recorded task {task_id} ({reason}); waiting for remaining tasks.", flush=True)
            return None

        print(f"[PACK] Triggering automatic final archive ({reason})...", flush=True)
        paths = build_combo_archive(
            repo,
            study_root,
            job_id,
            tag,
            limit_bytes=limit_bytes,
            part_bytes=part_bytes,
            include_pb_vtp=include_pb_vtp,
            include_ufsi_vtp=include_ufsi_vtp,
        )
        pms.atomic_write_json(marker, {"packed_utc": pms.utc_now(), "trigger_task": task_id, "reason": reason})
        return paths
    finally:
        pms.release_mkdir_lock(lock_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Combo A + B cluster study (8 tasks)")
    ap.add_argument("--repo", default=str(HERE.parent))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--job-id", default=os.environ.get("SLURM_ARRAY_JOB_ID", "local"))
    ap.add_argument("--task-id", type=int, default=None)
    ap.add_argument("--expected-tasks", type=int, default=None)
    ap.add_argument("--ref-8928", default=None)
    ap.add_argument("--pb-mesh-factor", type=float, default=float(os.environ.get("PB_MESH_FACTOR", str(DEFAULT_PB_MESH_FACTOR))))
    ap.add_argument("--pb-rans-iters", type=int, default=int(os.environ.get("PB_RANS_ITERS", str(DEFAULT_PB_RANS_ITERS))))
    ap.add_argument("--pb-ddes-warmup-iters", type=int, default=int(os.environ.get("PB_DDES_WARMUP_ITERS", str(DEFAULT_PB_DDES_WARMUP_ITERS))))
    ap.add_argument("--pb-ddes-duration", type=float, default=float(os.environ.get("PB_DDES_DURATION", str(DEFAULT_PB_DDES_DURATION))))
    ap.add_argument("--pb-ddes-avg-start", type=float, default=float(os.environ.get("PB_DDES_AVG_START", str(DEFAULT_PB_DDES_AVG_START))))
    ap.add_argument("--pb-ddes-sample-interval", type=float, default=float(os.environ.get("PB_DDES_SAMPLE_INTERVAL", str(DEFAULT_PB_DDES_SAMPLE_INTERVAL))))
    ap.add_argument("--pb-ddes-max-co", type=float, default=float(os.environ.get("PB_DDES_MAX_CO", str(DEFAULT_PB_DDES_MAX_CO))))
    ap.add_argument("--pb-ddes-max-dt", type=float, default=float(os.environ.get("PB_DDES_MAX_DT", str(DEFAULT_PB_DDES_MAX_DT))))
    ap.add_argument("--pb-ddes-outer", type=int, default=int(os.environ.get("PB_DDES_OUTER", str(DEFAULT_PB_DDES_OUTER))))
    ap.add_argument("--pb-ddes-non-ortho", type=int, default=int(os.environ.get("PB_DDES_NON_ORTHO", str(DEFAULT_PB_DDES_NON_ORTHO))))
    ap.add_argument("--pb-ddes-wake", type=float, default=float(os.environ.get("PB_DDES_WAKE", str(DEFAULT_PB_DDES_WAKE))))
    ap.add_argument("--ufsi-mesh-factor", type=float, default=float(os.environ.get("UFSI_MESH_FACTOR", str(DEFAULT_UFSI_MESH_FACTOR))))
    ap.add_argument("--ufsi-warmup-iters", type=int, default=int(os.environ.get("UFSI_WARMUP_ITERS", str(DEFAULT_UFSI_WARMUP_ITERS))))
    ap.add_argument("--ufsi-duration-a00", type=float, default=float(os.environ.get("UFSI_DURATION_A00", str(DEFAULT_UFSI_DURATION_A00))))
    ap.add_argument("--ufsi-duration-tilt", type=float, default=float(os.environ.get("UFSI_DURATION_TILT", str(DEFAULT_UFSI_DURATION_TILT))))
    ap.add_argument("--ufsi-seg", type=float, default=float(os.environ.get("UFSI_SEG", str(DEFAULT_UFSI_SEG))))
    ap.add_argument("--ufsi-max-co", type=float, default=float(os.environ.get("UFSI_MAX_CO", str(DEFAULT_UFSI_MAX_CO))))
    ap.add_argument("--ufsi-max-dt", type=float, default=float(os.environ.get("UFSI_MAX_DT", str(DEFAULT_UFSI_MAX_DT))))
    ap.add_argument("--ufsi-outer", type=int, default=int(os.environ.get("UFSI_OUTER", str(DEFAULT_UFSI_OUTER))))
    ap.add_argument("--ufsi-non-ortho", type=int, default=int(os.environ.get("UFSI_NON_ORTHO", str(DEFAULT_UFSI_NON_ORTHO))))
    ap.add_argument("--ufsi-surface-stride", type=int, default=int(os.environ.get("UFSI_SURFACE_STRIDE", str(DEFAULT_UFSI_SURFACE_STRIDE))))
    ap.add_argument("--ufsi-fabric-relax", type=float, default=float(os.environ.get("UFSI_FABRIC_RELAX", str(DEFAULT_UFSI_FABRIC_RELAX))))
    ap.add_argument("--ufsi-iqn-max-ratio", type=float, default=float(os.environ.get("UFSI_IQN_MAX_RATIO", str(DEFAULT_UFSI_IQN_MAX_RATIO))))
    ap.add_argument("--no-retry", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--collect-only", action="store_true")
    ap.add_argument("--pack-only", action="store_true")
    ap.add_argument("--no-pb-vtp", action="store_true", default=(os.environ.get("PACK_INCLUDE_PB_VTP", "1") == "0"))
    ap.add_argument("--include-ufsi-vtp", action="store_true", default=(os.environ.get("PACK_INCLUDE_UFSI_VTP", "0") == "1"))
    ap.add_argument("--limit-bytes", type=int, default=pms.DEFAULT_LIMIT_BYTES)
    ap.add_argument("--part-bytes", type=int, default=pms.DEFAULT_PART_BYTES)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo = Path(args.repo).resolve()
    tasks = build_combo_tasks(
        ddes_wake=args.pb_ddes_wake,
        ufsi_duration_a00=args.ufsi_duration_a00,
        ufsi_duration_tilt=args.ufsi_duration_tilt,
    )

    if args.list:
        print(f"Combo A + B cluster campaign ({len(tasks)} tasks):")
        for t in tasks:
            info = (
                f"pb {t.mode} jrel={t.jump_relax:g}"
                if t.group == "pb"
                else f"uFSI2 {t.ufsi_duration_s:g}s ({t.ufsi_accel})"
            )
            print(
                f"  [{t.index:02d}] {t.task_id:<20} grp={t.group:<5} CFM={t.target_cfm:5.1f} "
                f"a={t.angle_deg:2d} | {info:<22} | {t.purpose}"
            )
        return 0

    study_root = repo / "run" / STUDY_DIR_NAME / str(args.job_id)

    if args.collect_only:
        res = collect_combo_study(study_root)
        print(f"Collected {res['n_ok']}/{res['n_tasks']} completed cases in {study_root}", flush=True)
        return 0

    if args.pack_only:
        build_combo_archive(
            repo,
            study_root,
            str(args.job_id),
            f"{TAG_PREFIX}_{args.job_id}",
            limit_bytes=args.limit_bytes,
            part_bytes=args.part_bytes,
            include_pb_vtp=(not args.no_pb_vtp),
            include_ufsi_vtp=args.include_ufsi_vtp,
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
    meta = run_combo_task(
        repo,
        study_root,
        task,
        python_exe=args.python,
        ref_8928=args.ref_8928,
        pb_mesh_factor=args.pb_mesh_factor,
        pb_rans_iters=args.pb_rans_iters,
        pb_ddes_warmup_iters=args.pb_ddes_warmup_iters,
        pb_ddes_duration=args.pb_ddes_duration,
        pb_ddes_avg_start=args.pb_ddes_avg_start,
        pb_ddes_sample_interval=args.pb_ddes_sample_interval,
        pb_ddes_max_co=args.pb_ddes_max_co,
        pb_ddes_max_dt=args.pb_ddes_max_dt,
        pb_ddes_outer=args.pb_ddes_outer,
        pb_ddes_non_ortho=args.pb_ddes_non_ortho,
        pb_ddes_wake=args.pb_ddes_wake,
        ufsi_mesh_factor=args.ufsi_mesh_factor,
        ufsi_warmup_iters=args.ufsi_warmup_iters,
        ufsi_duration_a00=args.ufsi_duration_a00,
        ufsi_duration_tilt=args.ufsi_duration_tilt,
        ufsi_seg=args.ufsi_seg,
        ufsi_max_co=args.ufsi_max_co,
        ufsi_max_dt=args.ufsi_max_dt,
        ufsi_outer=args.ufsi_outer,
        ufsi_non_ortho=args.ufsi_non_ortho,
        ufsi_surface_stride=args.ufsi_surface_stride,
        ufsi_fabric_relax=args.ufsi_fabric_relax,
        ufsi_iqn_max_ratio=args.ufsi_iqn_max_ratio,
        retry_on_blowup=(not args.no_retry),
        dry_run=args.dry_run,
        term_flag=term_flag,
    )

    if not args.dry_run:
        finalize_combo_and_maybe_pack(
            repo,
            study_root,
            str(args.job_id),
            task_id,
            expected_tasks,
            meta,
            limit_bytes=args.limit_bytes,
            part_bytes=args.part_bytes,
            include_pb_vtp=(not args.no_pb_vtp),
            include_ufsi_vtp=args.include_ufsi_vtp,
        )
    return 0 if meta["rc"] == 0 else int(meta["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
