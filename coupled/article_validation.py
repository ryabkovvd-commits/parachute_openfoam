"""Cluster validation drivers and diagnostics for the Nosarev 6 m² round canopy.

Provides isolated, provenance-checked workflows for:
1. ``grid-lt`` / ``collect-grid-lt``: fixed-shape volume-grid convergence
   (factors 1.00, 1.25, 1.50, 1.75), SIMPLEC relaxation (0.5),
   nNonOrthogonalCorrectors (2), and inlet turbulence length scale L_t
   (nu_t,in/nu ~ 100 and ~ 10).
2. ``urans-prepare`` / ``urans-check-mesh`` / ``urans-audit``: fixed-shape
   physical-time URANS (pimpleFoam) staged from any saved angle case
   (e.g. ``run/nos6wall/8928/a15``, ``a45``, ``a50``) with optional steady
   SIMPLEC warmup and strict equal-count baffle check.
3. ``check-intersections``: pure-NumPy non-adjacent triangle self-intersection
   and cord-slack audit for single ``.npy`` shapes or full coupled cases.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cords import SAMPLES as CORD_SAMPLES, read_cord_load, write_cords
from fixed_shape_study import load_case
from fixed_urans import histories, weighted_stats
from nos6_geometry import closed_circular, export_closed_surface
from parafoil.inflation.constraints import MeanAxisConstraint
from validation_flags import turbulence_viscosity_ratio

NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
DEFAULT_D0 = float(math.sqrt(24.0 / math.pi))
DEFAULT_S0 = 6.0
DEFAULT_V = 30.0
DEFAULT_RHO = 1.225
DEFAULT_NU = 1.46e-5
DEFAULT_TI = 0.01
DEFAULT_CORD_MM = 3.2
DEFAULT_CORD_CD = 1.2

# Eight controlled fixed-shape variants isolating mesh density, relaxation,
# non-orthogonal pressure correctors, and inlet turbulence length scale L_t.
# At V=30 m/s, I=1%, nu=1.46e-5 m^2/s: nu_t,in/nu = 13783.97 * L_t.
GRID_LT_MATRIX: tuple[dict, ...] = (
    dict(index=0, name="m1.00_base", mesh=1.00, relax=0.9, non_ortho=0, lt=1.24,
         purpose="Baseline 8928 mesh (40x40x64) and solver settings"),
    dict(index=1, name="m1.25_base", mesh=1.25, relax=0.9, non_ortho=0, lt=1.24,
         purpose="Refined mesh matching 9105/9121 (50x50x80)"),
    dict(index=2, name="m1.50_base", mesh=1.50, relax=0.9, non_ortho=0, lt=1.24,
         purpose="Medium-fine mesh passing retest 9115 (60x60x96)"),
    dict(index=3, name="m1.75_base", mesh=1.75, relax=0.9, non_ortho=0, lt=1.24,
         purpose="Fine mesh passing retest 9115 (70x70x112)"),
    dict(index=4, name="m1.50_r05", mesh=1.50, relax=0.5, non_ortho=0, lt=1.24,
         purpose="Isolate SIMPLEC equation relaxation 0.9 -> 0.5"),
    dict(index=5, name="m1.50_r05_no2", mesh=1.50, relax=0.5, non_ortho=2, lt=1.24,
         purpose="Isolate nNonOrthogonalCorrectors 0 -> 2"),
    dict(index=6, name="m1.50_r05_no2_lt100", mesh=1.50, relax=0.5, non_ortho=2, lt=0.0073,
         purpose="Wind-tunnel inlet eddy viscosity ratio nu_t,in/nu ~ 100"),
    dict(index=7, name="m1.50_r05_no2_lt10", mesh=1.50, relax=0.5, non_ortho=2, lt=0.00073,
         purpose="Clean wind-tunnel inlet eddy viscosity ratio nu_t,in/nu ~ 10"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, data: object) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def foam_header(cls: str, obj: str, location: str | None = None) -> str:
    loc = f' location "{location}";' if location else ""
    return f"FoamFile {{ version 2.0; format ascii; class {cls};{loc} object {obj}; }}\n"


def parse_boundary_counts(boundary_path: Path) -> dict[str, int]:
    text = Path(boundary_path).read_text(encoding="utf-8", errors="replace")
    counts: dict[str, int] = {}
    for patch in ("canopy", "canopy_slave"):
        match = re.search(r"\b" + patch + r"\s*\{([^{}]*)\}", text, re.S)
        faces = re.search(r"\bnFaces\s+(\d+)\s*;", match[1]) if match else None
        if not faces:
            raise ValueError(f"Patch {patch!r} not found in {boundary_path}")
        counts[patch] = int(faces[1])
    counts["difference"] = counts["canopy"] - counts["canopy_slave"]
    return counts


def parse_checkmesh_log(log_path: Path) -> dict:
    if not log_path.is_file():
        return {"present": False}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    cells_m = re.search(r"^\s*cells:\s*(\d+)", text, re.M)
    non_ortho_m = re.search(
        r"Mesh non-orthogonality Max:\s*(" + NUM + r")\s+average:\s*(" + NUM + r")", text
    )
    skew_m = re.search(r"Max skewness\s*=\s*(" + NUM + r")", text)
    aspect_m = re.search(r"Max aspect ratio\s*=\s*(" + NUM + r")", text)
    failed_m = re.search(r"Failed\s+(\d+)\s+mesh checks", text)
    ok_m = bool(re.search(r"Mesh OK\.", text))
    return {
        "present": True,
        "cells": int(cells_m[1]) if cells_m else None,
        "max_non_orthogonality_deg": float(non_ortho_m[1]) if non_ortho_m else None,
        "avg_non_orthogonality_deg": float(non_ortho_m[2]) if non_ortho_m else None,
        "max_skewness": float(skew_m[1]) if skew_m else None,
        "max_aspect_ratio": float(aspect_m[1]) if aspect_m else None,
        "failed_checks": 0 if ok_m else (int(failed_m[1]) if failed_m else None),
        "mesh_ok": ok_m,
    }


def parse_solver_diagnostics(log_path: Path) -> dict:
    if not log_path.is_file():
        return {"present": False}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    bounding: dict[str, dict] = {}
    for field, value in re.findall(r"^bounding (\w+),\s*min:\s*(" + NUM + r")", text, re.M):
        entry = bounding.setdefault(field, {"messages": 0, "lowest_prebounding_minimum": 0.0})
        entry["messages"] += 1
        entry["lowest_prebounding_minimum"] = min(entry["lowest_prebounding_minimum"], float(value))
    yplus: dict[str, dict] = {}
    for patch, vmin, vmax, vavg in re.findall(
        r"patch\s+(\S+)\s+y\+:\s*min\s*=\s*(" + NUM + r"),\s*max\s*=\s*(" + NUM
        + r"),\s*average\s*=\s*(" + NUM + r")",
        text,
    ):
        yplus[patch] = {"min": float(vmin), "max": float(vmax), "average": float(vavg)}
    clock = re.findall(r"ExecutionTime\s*=\s*(" + NUM + r")\s*s\s+ClockTime\s*=\s*(" + NUM + r")\s*s", text)
    return {
        "present": True,
        "ended_cleanly": bool(re.search(r"^\s*End\s*$", text, re.M)),
        "has_fatal_or_nan": bool(re.search(r"FOAM FATAL|\b(?:nan|infinity)\b", text, re.I)),
        "bounding": bounding,
        "yplus": yplus,
        "execution_seconds": float(clock[-1][0]) if clock else None,
        "wall_seconds": float(clock[-1][1]) if clock else None,
    }


def parse_steady_tail_stats(case_dir: Path, q_s0: float, d0: float, window_iters: int = 1000) -> dict | None:
    forces_root = case_dir / "postProcessing" / "forces"
    if not forces_root.is_dir():
        return None
    try:
        force = histories(case_dir, "force.dat")
        moment = histories(case_dir, "moment.dat")
    except ValueError as exc:
        return {"error": str(exc)}
    if not force or len(force) != len(moment):
        return None
    end_it = force[-1][0]
    start_it = max(force[0][0], end_it - window_iters)
    f_tail = [r for r in force if r[0] >= start_it]
    m_tail = [r for r in moment if r[0] >= start_it]
    if not f_tail:
        return None
    cx = [r[3] / q_s0 for r in f_tail]
    cy = [r[1] / q_s0 for r in f_tail]
    mz = [r[2] / (q_s0 * d0) for r in m_tail]

    def _stats(vals: list[float]) -> dict[str, float]:
        return {
            "mean": float(sum(vals) / len(vals)),
            "min": float(min(vals)),
            "max": float(max(vals)),
            "range": float(max(vals) - min(vals)),
        }

    return {
        "first_iter": float(f_tail[0][0]),
        "last_iter": float(f_tail[-1][0]),
        "samples": len(f_tail),
        "Cx_canopy": _stats(cx),
        "Cy_canopy_native": _stats(cy),
        "mz_canopy": _stats(mz),
    }


def roache_gci(h_coarse: float, h_med: float, h_fine: float,
               f_coarse: float, f_med: float, f_fine: float, fs: float = 1.25) -> dict:
    """Diagnostic three-grid Roache GCI (Celik et al. 2008 fixed-point p)."""
    r21 = h_med / h_fine
    r32 = h_coarse / h_med
    if r21 <= 1.0 or r32 <= 1.0:
        return {"valid": False, "reason": "Grid spacing ratios must exceed 1"}
    e32 = f_coarse - f_med
    e21 = f_med - f_fine
    if abs(e21) < 1e-12 or abs(e32) < 1e-12:
        return {"valid": False, "reason": "Near-zero difference between grids"}
    if e32 * e21 <= 0.0:
        return {"valid": False, "reason": "Oscillatory convergence (sign change)", "e32": e32, "e21": e21}
    ratio = abs(e32 / e21)
    if ratio <= 1.0 and abs(r21 - r32) < 1e-9:
        return {"valid": False, "reason": "Monotone divergence", "e32": e32, "e21": e21}
    p = max(0.1, math.log(ratio) / math.log(r21))
    s = 1.0 if (e32 / e21) > 0 else -1.0
    converged = False
    for _ in range(100):
        arg = (r21 ** p - s) / (r32 ** p - s)
        if arg <= 0:
            break
        q = math.log(arg)
        val = ratio
        p_new = abs(math.log(val) + q) / math.log(r21)
        if not math.isfinite(p_new) or p_new <= 0.05 or p_new > 10.0:
            break
        if abs(p_new - p) < 1e-8:
            p = p_new
            converged = True
            break
        p = 0.5 * (p + p_new)
    if not converged:
        return {"valid": False, "reason": "Apparent order p did not converge in (0.05, 10)", "e32": e32, "e21": e21}
    denom = r21 ** p - 1.0
    f_ext = (r21 ** p * f_fine - f_med) / denom
    ea21 = abs(e21 / f_fine) if abs(f_fine) > 1e-12 else None
    gci_fine_pct = (100.0 * fs * ea21 / denom) if ea21 is not None else None
    return {
        "valid": True,
        "r21": float(r21),
        "r32": float(r32),
        "apparent_order_p": float(p),
        "extrapolated_value": float(f_ext),
        "gci_fine_abs": float(fs * abs(e21) / denom),
        "gci_fine_percent": float(gci_fine_pct) if gci_fine_pct is not None else None,
        "note": "Diagnostic only; check inner iterative convergence before accepting as GCI.",
    }


def grid_lt_config(source_case: Path, task_index: int, iterations: int = 4000,
                   pressure_gradient: str = "default") -> dict:
    if not 0 <= task_index < len(GRID_LT_MATRIX):
        raise ValueError(f"task_index must be in 0..{len(GRID_LT_MATRIX) - 1}, got {task_index}")
    if iterations < 200 or iterations % 200 != 0:
        raise ValueError("iterations must be >= 200 and a multiple of 200")
    if pressure_gradient not in ("default", "gauss"):
        raise ValueError("pressure_gradient must be 'default' or 'gauss'")
    spec = dict(GRID_LT_MATRIX[task_index])
    row, mesh, provenance = load_case(source_case)
    angle = float(row["hold"])
    v_speed = float(row.get("V", DEFAULT_V))
    nu = float(row.get("nu", DEFAULT_NU))
    rho = float(row.get("rho", DEFAULT_RHO))
    d0 = float(row["D0"])
    ti = DEFAULT_TI
    k_in, omega_in, nu_t_in, ratio = turbulence_viscosity_ratio(v_speed, ti, spec["lt"], nu)
    bg = [round(c * spec["mesh"]) for c in (40, 40, 64)]
    return {
        "study": "article_grid_nonortho_lt_study",
        "task": spec,
        "background_cells": bg,
        "angle_deg": angle,
        "iterations": iterations,
        "pressure_gradient": pressure_gradient,
        "physics": {
            "D0": d0,
            "S0": DEFAULT_S0,
            "V": v_speed,
            "rho": rho,
            "nu": nu,
            "cord_mm": DEFAULT_CORD_MM,
            "cord_cd": DEFAULT_CORD_CD,
            "turbulence_intensity": ti,
            "turbulence_length_m": spec["lt"],
            "k_in": k_in,
            "omega_in": omega_in,
            "nu_t_in": nu_t_in,
            "nu_t_ratio_in": ratio,
        },
        "topology": {
            "gores": int(row["gores"]),
            "rings": int(row["rings"]),
            "stride": int(row["stride"]),
            "lines": float(row["lines"]),
            "shear": float(row.get("shear", 0.02)),
        },
        "source": provenance,
        "source_coefficients": {k: float(row[k]) for k in ("cx", "cy", "mz")},
        "mesh_position_shape": list(mesh.position.shape),
        "scope": (
            "Isolated fixed-shape steady SIMPLEC control on frozen input_shape.npy. "
            "No structural update. Review iterative moment histories independently."
        ),
    }


def run_grid_lt(source_case: Path, task_index: int, output_dir: Path, *,
                iterations: int = 4000, pressure_gradient: str = "default",
                plan_only: bool = False) -> int:
    source_case = Path(source_case).resolve()
    cfg = grid_lt_config(source_case, task_index, iterations=iterations, pressure_gradient=pressure_gradient)
    if plan_only:
        print(json.dumps(cfg, ensure_ascii=False, indent=2))
        return 0
    output_dir = Path(output_dir).resolve()
    if output_dir == source_case or source_case in output_dir.parents or output_dir in source_case.parents:
        raise ValueError("Output directory must be separate from source case")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing directory: {output_dir}")

    row, mesh, _ = load_case(source_case)
    frozen = MeanAxisConstraint(mesh, float(row["hold"])).align_initial(mesh.position)
    output_dir.mkdir(parents=True)
    seed_path = output_dir / "input_shape.npy"
    np.save(seed_path, frozen)
    seed_sha = sha256_file(seed_path)
    cfg["prepared_seed_sha256"] = seed_sha

    topo = cfg["topology"]
    phys = cfg["physics"]
    spec = cfg["task"]
    cmd = [
        sys.executable,
        str(HERE / "cs.py"),
        "nos6_held",
        "0",
        "0",
        str(iterations),
        "1",
        str(seed_path),
        "--patch=nos6,cords,validation_flags",
        "--fixed-shape",
        "--attitude=legacy",
        f"--угол={cfg['angle_deg']:g}",
        f"--полотнищ={topo['gores']}",
        f"--колец={topo['rings']}",
        f"--шаг={topo['stride']}",
        f"--сдвиг={topo['shear']}",
        f"--V={phys['V']}",
        f"--nu={phys['nu']}",
        f"--cord-mm={phys['cord_mm']}",
        f"--cord-cd={phys['cord_cd']}",
        f"--mesh={spec['mesh']}",
        f"--relax={spec['relax']}",
        f"--non-ortho={spec['non_ortho']}",
        f"--turbulence-length={spec['lt']}",
        f"--turbulence-intensity={phys['turbulence_intensity']}",
        f"--pressure-gradient={pressure_gradient}",
        "--write-yplus",
        "--write-checkmesh",
    ]
    cfg["command"] = cmd
    save_json(output_dir / "grid_lt_input.json", cfg)

    done = subprocess.run(cmd, cwd=output_dir)
    q_s0 = 0.5 * phys["rho"] * (phys["V"] ** 2) * phys["S0"]
    history_path = output_dir / "out" / "nos6_held.json"
    result_row = None
    if history_path.is_file():
        rows = json.loads(history_path.read_text(encoding="utf-8"))
        if rows:
            result_row = rows[-1]

    seed_preserved = (
        done.returncode == 0
        and (output_dir / "fields/nos6_held/pass01/input_shape.npy").is_file()
        and sha256_file(output_dir / "fields/nos6_held/pass01/input_shape.npy") == seed_sha
        and (output_dir / "out/nos6_held_shape.npy").is_file()
        and sha256_file(output_dir / "out/nos6_held_shape.npy") == seed_sha
    )
    baffle = None
    bnd_path = output_dir / "case/constant/polyMesh/boundary"
    if bnd_path.is_file():
        try:
            baffle = parse_boundary_counts(bnd_path)
        except ValueError as exc:
            baffle = {"error": str(exc)}

    summary = {
        **cfg,
        "returncode": int(done.returncode),
        "seed_preserved": bool(seed_preserved),
        "baffle_counts": baffle,
        "checkmesh": parse_checkmesh_log(output_dir / "case/log.checkMesh"),
        "solver_log": parse_solver_diagnostics(output_dir / "case/log.simpleFoam"),
        "tail_1000": parse_steady_tail_stats(output_dir / "case", q_s0, phys["D0"], window_iters=1000),
        "result": (
            {
                k: result_row.get(k)
                for k in (
                    "cells", "cx", "cy", "mz", "cord_cx", "cord_cy", "cord_mz",
                    "force_last_window_range", "moment_last_window_range",
                    "equation_relaxation", "non_orthogonal_correctors",
                    "turbulence_length_m", "turbulence_viscosity_ratio_in",
                    "CFD_convergence",
                )
            }
            if result_row
            else None
        ),
    }
    save_json(output_dir / "case_summary.json", summary)
    return int(done.returncode)


def collect_grid_lt(root_dir: Path) -> dict:
    root_dir = Path(root_dir).resolve()
    items = []
    for path in sorted(root_dir.glob("*/case_summary.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        spec = data["task"]
        res = data.get("result") or {}
        cm = data.get("checkmesh") or {}
        sl = data.get("solver_log") or {}
        t1k = data.get("tail_1000") or {}
        bnd = sl.get("bounding") or {}
        yp = sl.get("yplus") or {}
        yp_avg = yp.get("canopy", {}).get("average")
        yp_max = max(
            [v["max"] for v in yp.values() if isinstance(v, dict) and "max" in v],
            default=None,
        )
        items.append({
            "index": spec["index"],
            "name": spec["name"],
            "angle_deg": data.get("angle_deg"),
            "mesh": spec["mesh"],
            "relax": spec["relax"],
            "non_ortho": spec["non_ortho"],
            "L_t_m": spec["lt"],
            "nu_t_ratio_in": round(float(data["physics"]["nu_t_ratio_in"]), 2),
            "returncode": data.get("returncode"),
            "seed_preserved": data.get("seed_preserved"),
            "cells": res.get("cells") or cm.get("cells"),
            "max_non_ortho_deg": cm.get("max_non_orthogonality_deg"),
            "max_skewness": cm.get("max_skewness"),
            "failed_mesh_checks": cm.get("failed_checks"),
            "cx": res.get("cx"),
            "cy_native": res.get("cy"),
            "cy_nosarev": (-res["cy"] if res.get("cy") is not None else None),
            "mz": res.get("mz"),
            "cord_cx": res.get("cord_cx"),
            "cord_mz": res.get("cord_mz"),
            "tail1000_cx_mean": (t1k.get("Cx_canopy") or {}).get("mean"),
            "tail1000_cx_range": (t1k.get("Cx_canopy") or {}).get("range"),
            "tail1000_mz_mean": (t1k.get("mz_canopy") or {}).get("mean"),
            "tail1000_mz_range": (t1k.get("mz_canopy") or {}).get("range"),
            "bounding_k": (bnd.get("k") or {}).get("messages", 0),
            "bounding_omega": (bnd.get("omega") or {}).get("messages", 0),
            "yplus_canopy_avg": yp_avg,
            "yplus_max": yp_max,
            "wall_min": (round(sl["wall_seconds"] / 60.0, 2) if sl.get("wall_seconds") else None),
        })
    items.sort(key=lambda r: r["index"])

    by_name = {r["name"]: r for r in items if r["returncode"] == 0 and r["seed_preserved"]}
    gci: dict[str, dict] = {}
    for label, triplet in (
        ("1.00_1.25_1.50", ("m1.00_base", "m1.25_base", "m1.50_base")),
        ("1.25_1.50_1.75", ("m1.25_base", "m1.50_base", "m1.75_base")),
    ):
        if all(k in by_name for k in triplet):
            r_c, r_m, r_f = (by_name[k] for k in triplet)
            if all(r["cells"] for r in (r_c, r_m, r_f)):
                hc, hm, hf = (r["cells"] ** (-1.0 / 3.0) for r in (r_c, r_m, r_f))
                gci[label] = {
                    field: roache_gci(hc, hm, hf, r_c[field], r_m[field], r_f[field])
                    for field in ("cx", "cy_native", "mz")
                    if all(r[field] is not None for r in (r_c, r_m, r_f))
                }

    report = {
        "root": str(root_dir),
        "expected_count": len(GRID_LT_MATRIX),
        "found_count": len(items),
        "ok_count": sum(1 for r in items if r["returncode"] == 0 and r["seed_preserved"]),
        "rows": items,
        "gci_diagnostic": gci,
        "caveat": (
            "Fixed frozen geometry; verify tail1000_mz_range and bounding counts "
            "before citing steady GCI as validated discretization error."
        ),
    }
    save_json(root_dir / "grid_lt_summary.json", report)

    fields = [
        "index", "name", "angle_deg", "mesh", "relax", "non_ortho", "L_t_m",
        "nu_t_ratio_in", "returncode", "cells", "max_non_ortho_deg", "max_skewness",
        "failed_mesh_checks", "cx", "cy_nosarev", "mz", "cord_cx", "cord_mz",
        "tail1000_cx_range", "tail1000_mz_mean", "tail1000_mz_range",
        "bounding_k", "bounding_omega", "yplus_canopy_avg", "yplus_max", "wall_min",
    ]
    with (root_dir / "grid_lt_table.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(items)

    md_lines = [
        "# Сводка контроля сетки, неортогональных корректоров и L_t",
        "",
        f"Найдено вариантов: {len(items)} / {len(GRID_LT_MATRIX)}, успешно: {report['ok_count']}.",
        "",
        "| # | Вариант | Сетка | Ячеек | relax | nonOrtho | L_t, м | nu_t/nu | Cx | Cy (Нос.) | mz | Δmz (1000) | bound k/ω | y+ avg | RC |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    fmt = lambda v, p=4: "—" if v is None else f"{v:.{p}f}"
    for r in items:
        md_lines.append(
            f"| {r['index']} | {r['name']} | {r['mesh']:.2f} | {r['cells'] or '—'} | "
            f"{r['relax']} | {r['non_ortho']} | {r['L_t_m']:g} | {r['nu_t_ratio_in']:.1f} | "
            f"{fmt(r['cx'], 4)} | {fmt(r['cy_nosarev'], 4)} | {fmt(r['mz'], 5)} | "
            f"{fmt(r['tail1000_mz_range'], 5)} | {r['bounding_k']}/{r['bounding_omega']} | "
            f"{fmt(r['yplus_canopy_avg'], 0)} | {r['returncode']} |"
        )
    if gci:
        md_lines.extend(["", "## Диагностический GCI (Роуч)", ""])
        for label, gdict in gci.items():
            md_lines.append(f"- **{label}**: `{json.dumps(gdict, ensure_ascii=False)}`")
    (root_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def _write_urans_case_files(output: Path, positions: np.ndarray, mesh, *,
                            mesh_factor: float, non_ortho: int, outer: int,
                            duration: float, average_start: float, max_dt: float,
                            max_co: float, warmup_iters: int, warmup_relax: float,
                            lt: float, ti: float, speed: float, rho: float,
                            nu: float, cord_mm: float, cord_cd: float,
                            cores: int, pressure_gradient: str,
                            subdivide: int = 12) -> dict:
    d0 = float(mesh.rest_length[mesh.line_rods][0]) if len(mesh.line_rods) else DEFAULT_D0
    # Use exact nominal diameter sqrt(24/pi) as in nos6.py
    d0_nom = DEFAULT_D0
    scale = d0_nom / 19.51
    bg = [round(c * mesh_factor) for c in (40, 40, 64)]
    # In closed_circular: 0..confluence-1 are annulus nodes, confluence is anchor, last is pole.
    canopy_nodes = int(mesh.confluence[0])
    centre = positions[:canopy_nodes].mean(axis=0)
    radius = 11.0 * scale
    k_in, omega_in, nu_t_in, ratio = turbulence_viscosity_ratio(speed, ti, lt, nu)

    (output / "system").mkdir(parents=True, exist_ok=True)
    (output / "constant" / "triSurface").mkdir(parents=True, exist_ok=True)
    (output / "0").mkdir(parents=True, exist_ok=True)

    mesh.position = positions.copy()
    stl_path = output / "constant" / "triSurface" / "canopy.stl"
    export_closed_surface(mesh, stl_path, subdivide=subdivide)
    write_cords(mesh, output, foam_header, cord_mm / 1000.0, cord_cd)

    (output / "system" / "blockMeshDict").write_text(
        foam_header("dictionary", "blockMeshDict")
        + f"\nscale {scale:.9f};\n"
        "vertices ( (-80 -80 -48) (80 -80 -48) (80 80 -48) (-80 80 -48)\n"
        "           (-80 -80 208) (80 -80 208) (80 80 208) (-80 80 208) );\n"
        f"blocks ( hex (0 1 2 3 4 5 6 7) ({bg[0]} {bg[1]} {bg[2]}) simpleGrading (1 1 1) );\n"
        "edges ();\n"
        "boundary ( farfield { type patch; faces (\n"
        "    (0 3 2 1) (4 5 6 7) (0 1 5 4) (2 3 7 6) (1 2 6 5) (0 4 7 3) ); } );\n",
        encoding="utf-8",
    )

    (output / "system" / "snappyHexMeshDict").write_text(
        foam_header("dictionary", "snappyHexMeshDict")
        + "castellatedMesh true;  snap true;  addLayers false;\n"
        "geometry\n{\n"
        "    canopy.stl { type triSurfaceMesh; name canopy; }\n"
        f"    nearField {{ type searchableBox; min ({-26*scale:.6f} {-26*scale:.6f} {-10*scale:.6f}); "
        f"max ({26*scale:.6f} {26*scale:.6f} {75*scale:.6f}); }}\n"
        f"    wake {{ type searchableSphere; centre ({centre[0]:.4f} {centre[1]:.4f} {centre[2]:.4f}); "
        f"radius {radius:.4f}; }}\n"
        "}\n"
        "castellatedMeshControls\n{\n"
        "    maxLocalCells 6000000;  maxGlobalCells 12000000;\n"
        "    minRefinementCells 10;  maxLoadUnbalance 0.10;  nCellsBetweenLevels 3;\n"
        "    features ();\n"
        "    refinementSurfaces { canopy { level (3 4); faceZone canopyFaces; faceType baffle; } }\n"
        "    resolveFeatureAngle 30;\n"
        "    refinementRegions\n    {\n"
        "        nearField { mode inside; levels ((1e15 1)); }\n"
        "        wake { mode inside; levels ((1e15 4)); }\n"
        "    }\n"
        f"    locationInMesh (0 0 {-36*scale:.6f});\n"
        "    allowFreeStandingZoneFaces true;\n"
        "}\n"
        "snapControls\n{\n"
        "    nSmoothPatch 3; tolerance 2.0; nSolveIter 50; nRelaxIter 5;\n"
        "    nFeatureSnapIter 10; implicitFeatureSnap true; explicitFeatureSnap false;\n"
        "    multiRegionFeatureSnap false;\n"
        "}\n"
        "addLayersControls { relativeSizes true; layers {} expansionRatio 1.2;\n"
        "    finalLayerThickness 0.3; minThickness 0.1; nGrow 0; featureAngle 60;\n"
        "    nRelaxIter 3; nSmoothSurfaceNormals 1; nSmoothNormals 3;\n"
        "    nSmoothThickness 10; maxFaceThicknessRatio 0.5;\n"
        "    maxThicknessToMedialRatio 0.3; minMedialAxisAngle 90;\n"
        "    nBufferCellsNoExtrude 0; nLayerIter 50; }\n"
        'meshQualityControls { #includeEtc "caseDicts/meshQualityDict"\n'
        "    nSmoothScale 4; errorReduction 0.75; }\n"
        "writeFlags ( scalarLevels );  mergeTolerance 1e-6;\n",
        encoding="utf-8",
    )

    (output / "constant" / "transportProperties").write_text(
        foam_header("dictionary", "transportProperties", "constant")
        + f"\ntransportModel Newtonian;\nnu {nu};\n",
        encoding="utf-8",
    )
    (output / "constant" / "turbulenceProperties").write_text(
        foam_header("dictionary", "turbulenceProperties", "constant")
        + "\nsimulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }\n",
        encoding="utf-8",
    )

    vec = f"(0 0 {speed:.12g})"
    (output / "0" / "U").write_text(
        foam_header("volVectorField", "U", "0")
        + f"dimensions [0 1 -1 0 0 0 0];\ninternalField uniform {vec};\n"
        f'boundaryField {{ farfield {{ type freestreamVelocity; freestreamValue uniform {vec}; }} '
        '".*canopy.*" { type noSlip; } }\n',
        encoding="utf-8",
    )
    (output / "0" / "p").write_text(
        foam_header("volScalarField", "p", "0")
        + "dimensions [0 2 -2 0 0 0 0];\ninternalField uniform 0;\n"
        'boundaryField { farfield { type freestreamPressure; freestreamValue uniform 0; } '
        '".*canopy.*" { type zeroGradient; } }\n',
        encoding="utf-8",
    )
    (output / "0" / "k").write_text(
        foam_header("volScalarField", "k", "0")
        + f"dimensions [0 2 -2 0 0 0 0];\ninternalField uniform {k_in:.6g};\n"
        f'boundaryField {{ farfield {{ type freestream; freestreamValue uniform {k_in:.6g}; }} '
        f'".*canopy.*" {{ type kqRWallFunction; value uniform {k_in:.6g}; }} }}\n',
        encoding="utf-8",
    )
    (output / "0" / "omega").write_text(
        foam_header("volScalarField", "omega", "0")
        + f"dimensions [0 0 -1 0 0 0 0];\ninternalField uniform {omega_in:.6g};\n"
        f'boundaryField {{ farfield {{ type freestream; freestreamValue uniform {omega_in:.6g}; }} '
        f'".*canopy.*" {{ type omegaWallFunction; value uniform {omega_in:.6g}; }} }}\n',
        encoding="utf-8",
    )
    (output / "0" / "nut").write_text(
        foam_header("volScalarField", "nut", "0")
        + "dimensions [0 2 -1 0 0 0 0];\ninternalField uniform 0;\n"
        'boundaryField { farfield { type calculated; value uniform 0; } '
        '".*canopy.*" { type nutUSpaldingWallFunction; value uniform 0; } }\n',
        encoding="utf-8",
    )

    grad_line = (
        "gradSchemes { default cellLimited Gauss linear 1; grad(p) Gauss linear; }"
        if pressure_gradient == "gauss"
        else "gradSchemes { default cellLimited Gauss linear 1; }"
    )
    fv_schemes_warmup = (
        foam_header("dictionary", "fvSchemes", "system")
        + "ddtSchemes { default steadyState; }\n"
        + grad_line + "\n"
        "divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U);\n"
        "    div(phi,k) bounded Gauss limitedLinear 1;\n"
        "    div(phi,omega) bounded Gauss limitedLinear 1;\n"
        "    div((nuEff*dev2(T(grad(U))))) Gauss linear; }\n"
        "laplacianSchemes { default Gauss linear limited corrected 0.33; }\n"
        "interpolationSchemes { default linear; }\n"
        "snGradSchemes { default limited corrected 0.33; }\n"
        "wallDist { method meshWave; }\n"
    )
    fv_schemes_urans = (
        foam_header("dictionary", "fvSchemes", "system")
        + "ddtSchemes { default backward; }\n"
        + grad_line + "\n"
        "divSchemes { default none; div(phi,U) Gauss linearUpwind grad(U);\n"
        "    div(phi,k) Gauss limitedLinear 1;\n"
        "    div(phi,omega) Gauss limitedLinear 1;\n"
        "    div((nuEff*dev2(T(grad(U))))) Gauss linear; }\n"
        "laplacianSchemes { default Gauss linear limited corrected 0.33; }\n"
        "interpolationSchemes { default linear; }\n"
        "snGradSchemes { default limited corrected 0.33; }\n"
        "wallDist { method meshWave; }\n"
    )
    fv_sol_warmup = (
        foam_header("dictionary", "fvSolution", "system")
        + "solvers\n{\n"
        "    p { solver GAMG; tolerance 1e-6; relTol 0.01; smoother GaussSeidel; }\n"
        '    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; }\n'
        "}\n"
        f"SIMPLE {{ nNonOrthogonalCorrectors {non_ortho}; consistent yes; }}\n"
        f'relaxationFactors {{ equations {{ ".*" {warmup_relax:g}; }} }}\n'
    )
    fv_sol_urans = (
        foam_header("dictionary", "fvSolution", "system")
        + "solvers\n{\n"
        "    p { solver GAMG; tolerance 1e-7; relTol 0.01; smoother GaussSeidel; }\n"
        "    pFinal { $p; relTol 0; }\n"
        '    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.05; }\n'
        '    "(U|k|omega)Final" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0; }\n'
        "}\n"
        f"PIMPLE {{ momentumPredictor yes; nOuterCorrectors {outer}; nCorrectors 2; "
        f"nNonOrthogonalCorrectors {non_ortho}; turbOnFinalIter false; }}\n"
        'relaxationFactors { equations { ".*" 1; } }\n'
    )
    w_end = max(warmup_iters, 1)
    ctrl_warmup = (
        foam_header("dictionary", "controlDict", "system")
        + f"application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {w_end};\n"
        f"deltaT 1; writeControl timeStep; writeInterval {w_end}; purgeWrite 1;\n"
        "writeFormat binary; writePrecision 10; writeCompression off;\n"
        "timeFormat general; timePrecision 10; runTimeModifiable false;\n"
        "functions {}\n"
    )
    ctrl_urans = (
        foam_header("dictionary", "controlDict", "system")
        + "application pimpleFoam;\n"
        f"startFrom startTime; startTime 0; stopAt endTime; endTime {duration:.12g};\n"
        f"deltaT {min(max_dt / 10.0, 1e-4):.12g}; adjustTimeStep yes; "
        f"maxCo {max_co:.12g}; maxDeltaT {max_dt:.12g};\n"
        f"writeControl adjustableRunTime; writeInterval {duration / 10.0:.12g}; purgeWrite 0;\n"
        "writeFormat binary; writePrecision 10; writeCompression off;\n"
        "timeFormat general; timePrecision 12; runTimeModifiable false;\n"
        "functions\n{\n"
        "    forces\n    {\n"
        "        type forces; libs (forces); writeControl timeStep; writeInterval 1;\n"
        f'        patches ( ".*canopy.*" ); rho rhoInf; rhoInf {rho:.12g}; CofR (0 0 0);\n'
        "    }\n"
        "    average\n    {\n"
        "        type fieldAverage; libs (fieldFunctionObjects);\n"
        f"        timeStart {average_start:.12g}; executeControl timeStep; executeInterval 1; "
        "writeControl writeTime;\n"
        "        restartOnRestart false; restartOnOutput false;\n"
        "        fields ( p { mean on; prime2Mean off; base time; } "
        "U { mean on; prime2Mean off; base time; } );\n"
        "    }\n"
        "    surfacePressure\n    {\n"
        "        type surfaces; libs (sampling); writeControl onEnd; surfaceFormat vtk;\n"
        "        fields (p pMean); interpolate false;\n"
        "        surfaces { master { type patch; patches (canopy); } "
        "slave { type patch; patches (canopy_slave); } }\n"
        "    }\n"
        "    yPlus\n    {\n"
        "        type yPlus; libs (fieldFunctionObjects); writeControl onEnd;\n"
        "        writeFields false; log true;\n"
        "    }\n"
        "}\n"
    )
    (output / "system" / "fvSchemes.warmup").write_text(fv_schemes_warmup, encoding="utf-8")
    (output / "system" / "fvSolution.warmup").write_text(fv_sol_warmup, encoding="utf-8")
    (output / "system" / "controlDict.warmup").write_text(ctrl_warmup, encoding="utf-8")
    (output / "system" / "fvSchemes.urans").write_text(fv_schemes_urans, encoding="utf-8")
    (output / "system" / "fvSolution.urans").write_text(fv_sol_urans, encoding="utf-8")
    (output / "system" / "controlDict.urans").write_text(ctrl_urans, encoding="utf-8")

    # Active dicts start in warmup mode (for blockMesh/snappyHexMesh + optional simpleFoam).
    shutil.copyfile(output / "system/fvSchemes.warmup", output / "system/fvSchemes")
    shutil.copyfile(output / "system/fvSolution.warmup", output / "system/fvSolution")
    shutil.copyfile(output / "system/controlDict.warmup", output / "system/controlDict")
    (output / "system" / "decomposeParDict").write_text(
        foam_header("dictionary", "decomposeParDict", "system")
        + f"numberOfSubdomains {cores}; method scotch;\n",
        encoding="utf-8",
    )
    return {
        "background_cells": bg,
        "sphere_centre": [float(x) for x in centre],
        "sphere_radius_m": float(radius),
        "stl_sha256": sha256_file(stl_path),
        "k_in": k_in,
        "omega_in": omega_in,
        "nu_t_in": nu_t_in,
        "nu_t_ratio_in": ratio,
        "cord_samples": CORD_SAMPLES,
        "line_length_m": float(d0),
    }


def urans_prepare(source_case: Path, output_dir: Path, *,
                  mesh_factor: float = 1.5, duration: float = 2.0,
                  average_start: float = 1.0, max_dt: float = 0.002,
                  max_co: float = 0.5, outer: int = 2, non_ortho: int = 2,
                  warmup_iters: int = 1000, warmup_relax: float = 0.5,
                  lt: float = 1.24, cores: int = 36,
                  pressure_gradient: str = "default",
                  subdivide: int = 12) -> dict:
    source_case = Path(source_case).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir == source_case or source_case in output_dir.parents or output_dir in source_case.parents:
        raise ValueError("Output directory must be separate from source case")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing directory: {output_dir}")
    if not all(math.isfinite(v) and v > 0 for v in (mesh_factor, duration, average_start, max_dt, max_co, lt, warmup_relax)):
        raise ValueError("Positive finite parameters required")
    if not (0.0 < average_start < duration) or max_dt > (duration / 10.0) * (1.0 + 1e-12) or max_co > 1.0:
        raise ValueError("Need 0 < average_start < duration, max_dt <= duration/10, max_co <= 1")
    if outer not in (1, 2, 3, 4) or not (0 <= non_ortho <= 6) or warmup_iters < 0 or cores < 1:
        raise ValueError("Invalid outer/non_ortho/warmup_iters/cores")
    if not (0.0 < warmup_relax <= 1.0):
        raise ValueError("warmup_relax must be in (0, 1]")
    if pressure_gradient not in ("default", "gauss"):
        raise ValueError("pressure_gradient must be 'default' or 'gauss'")

    row, mesh, provenance = load_case(source_case)
    angle = float(row["hold"])
    frozen = MeanAxisConstraint(mesh, angle).align_initial(mesh.position)
    output_dir.mkdir(parents=True)
    seed_path = output_dir / "input_shape.npy"
    np.save(seed_path, frozen)

    speed = float(row.get("V", DEFAULT_V))
    rho = float(row.get("rho", DEFAULT_RHO))
    nu = float(row.get("nu", DEFAULT_NU))
    d0 = float(row["D0"])
    q_s0 = 0.5 * rho * (speed ** 2) * DEFAULT_S0

    built = _write_urans_case_files(
        output_dir, frozen, mesh,
        mesh_factor=mesh_factor, non_ortho=non_ortho, outer=outer,
        duration=duration, average_start=average_start, max_dt=max_dt,
        max_co=max_co, warmup_iters=warmup_iters, warmup_relax=warmup_relax,
        lt=lt, ti=DEFAULT_TI, speed=speed, rho=rho, nu=nu,
        cord_mm=DEFAULT_CORD_MM, cord_cd=DEFAULT_CORD_CD, cores=cores,
        pressure_gradient=pressure_gradient, subdivide=subdivide,
    )
    record = {
        "study": "article_urans_angle",
        "angle_deg": angle,
        "source": provenance,
        "source_coefficients": {k: float(row[k]) for k in ("cx", "cy", "mz")},
        "seed_sha256": sha256_file(seed_path),
        "mesh_factor": mesh_factor,
        "duration": duration,
        "average_start": average_start,
        "max_dt": max_dt,
        "max_co": max_co,
        "outer_correctors": outer,
        "non_orthogonal_correctors": non_ortho,
        "warmup_iters": warmup_iters,
        "warmup_relax": warmup_relax,
        "pressure_gradient": pressure_gradient,
        "turbulence_length_m": lt,
        "turbulence_intensity": DEFAULT_TI,
        "cores": cores,
        "V": speed,
        "rhoInf": rho,
        "nu": nu,
        "D0": d0,
        "S0": DEFAULT_S0,
        "qS0": q_s0,
        "topology": {
            "gores": int(row["gores"]),
            "rings": int(row["rings"]),
            "stride": int(row["stride"]),
            "lines": float(row["lines"]),
            "shear": float(row.get("shear", 0.02)),
        },
        **built,
        "scope": (
            "Fixed frozen canopy geometry with cordDrag body force in wake. "
            "Physical time starts at t=0 after optional steady warmup; no structural motion. "
            "Time-series forces cover canopy patches (pressure + viscous); direct cord loads "
            "are evaluated separately from postProcessing/cords at write times when available."
        ),
    }
    save_json(output_dir / "urans_input.json", record)
    print(f"Prepared URANS angle case (alpha={angle:g} deg, mesh={mesh_factor:g}): {output_dir}", flush=True)
    return record


def urans_activate_pimple(work_dir: Path, warmup_time: str | None = None) -> None:
    """Switch prepared case to pimpleFoam at physical t=0, optionally promoting warmup fields."""
    work_dir = Path(work_dir).resolve()
    if warmup_time:
        src = work_dir / warmup_time
        if not src.is_dir():
            raise FileNotFoundError(f"Missing warmup time folder: {src}")
        zero = work_dir / "0"
        backup = work_dir / "0_uniform_backup"
        if not backup.exists():
            shutil.copytree(zero, backup)
        for name in ("U", "p", "phi", "k", "omega", "nut"):
            hits = [src / (name + s) for s in ("", ".gz") if (src / (name + s)).is_file()]
            if len(hits) == 1:
                for old in (zero / name, zero / (name + ".gz")):
                    if old.exists():
                        old.unlink()
                shutil.copy2(hits[0], zero / hits[0].name)
        # Never carry old uniform/time into physical t=0!
        uni = zero / "uniform"
        if uni.exists():
            shutil.rmtree(uni)
        shutil.rmtree(src)
    pp = work_dir / "postProcessing"
    if pp.exists():
        shutil.rmtree(pp)
    shutil.copyfile(work_dir / "system/fvSchemes.urans", work_dir / "system/fvSchemes")
    shutil.copyfile(work_dir / "system/fvSolution.urans", work_dir / "system/fvSolution")
    shutil.copyfile(work_dir / "system/controlDict.urans", work_dir / "system/controlDict")


def urans_audit(work_dir: Path, status: int = 0) -> int:
    work_dir = Path(work_dir).resolve()
    meta = json.loads((work_dir / "urans_input.json").read_text(encoding="utf-8"))
    log_path = work_dir / "log.pimpleFoam"
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    times = [float(t) for t in re.findall(r"^Time = (" + NUM + r")\s*$", log_text, re.M)]
    cors = [float(v) for v in re.findall(r"Courant Number mean:\s*" + NUM + r"\s+max:\s*(" + NUM + r")", log_text)]

    force = histories(work_dir, "force.dat") if (work_dir / "postProcessing/forces").is_dir() else []
    moment = histories(work_dir, "moment.dat") if (work_dir / "postProcessing/forces").is_dir() else []
    solver_diag = parse_solver_diagnostics(log_path)
    cm_diag = parse_checkmesh_log(work_dir / "log.checkMesh")

    stl_ok = sha256_file(work_dir / "constant/triSurface/canopy.stl") == meta["stl_sha256"]
    seed_ok = sha256_file(work_dir / "input_shape.npy") == meta["seed_sha256"]
    baffle = parse_boundary_counts(work_dir / "constant/polyMesh/boundary") if (work_dir / "constant/polyMesh/boundary").is_file() else None
    baffle_ok = bool(baffle and baffle["canopy"] > 0 and baffle["difference"] == 0)

    complete = bool(
        times
        and math.isclose(times[-1], meta["duration"], abs_tol=1e-9)
        and solver_diag.get("ended_cleanly")
        and not solver_diag.get("has_fatal_or_nan")
    )
    same_times = bool(
        force
        and moment
        and [r[0] for r in force] == [r[0] for r in moment]
        and len(force) == len(times)
        and all(math.isclose(a[0], t, abs_tol=1e-9) for a, t in zip(force, times))
    )

    final_dirs = []
    for folder in work_dir.iterdir():
        try:
            tval = float(folder.name)
        except ValueError:
            continue
        if folder.is_dir() and math.isclose(tval, meta["duration"], abs_tol=1e-9):
            final_dirs.append(folder)
    mean_fields = bool(
        len(final_dirs) == 1
        and all(any((final_dirs[0] / (nm + s)).is_file() for s in ("", ".gz")) for nm in ("pMean", "UMean"))
    )

    surf = {}
    for p in (work_dir / "postProcessing/surfacePressure").glob("*/*.vtp"):
        try:
            tval = float(p.parent.name)
        except ValueError:
            continue
        if math.isclose(tval, meta["duration"], abs_tol=1e-9) and p.stem in ("master", "slave"):
            names = set(re.findall(r'<DataArray[^>]*\bName=["\']([^"\']+)', p.read_text(encoding="utf-8", errors="replace")))
            surf[p.stem] = {"path": str(p.relative_to(work_dir)), "has_p": "p" in names, "has_pMean": "pMean" in names}
    surfaces_ok = bool(set(surf) == {"master", "slave"} and all(v["has_p"] and v["has_pMean"] for v in surf.values()))

    averages = {}
    if same_times and complete:
        q_s0 = float(meta["qS0"])
        d0 = float(meta["D0"])
        for label, rows, col, scale in (
            ("Cx_canopy", force, 3, q_s0),
            ("Cy_canopy_native", force, 1, q_s0),
            ("Cy_canopy_nosarev", force, 1, -q_s0),
            ("mz_canopy", moment, 2, q_s0 * d0),
        ):
            pts = [(r[0], r[col] / scale) for r in rows]
            st = weighted_stats(pts, meta["average_start"], meta["duration"])
            width = (meta["duration"] - meta["average_start"]) / 4.0
            st["four_blocks"] = [
                weighted_stats(pts, meta["average_start"] + i * width, meta["average_start"] + (i + 1) * width)
                for i in range(4)
            ]
            averages[label] = st

    # Optional direct cord drag summary at write times >= average_start
    cord_summary = None
    cords_root = work_dir / "postProcessing/cords"
    if cords_root.is_dir():
        topo = meta["topology"]
        cmesh = closed_circular(
            meta["D0"], topo["lines"], gores=topo["gores"], rings=topo["rings"],
            line_stride=topo["stride"], shear_ratio=topo["shear"],
        )
        cmesh.position = np.load(work_dir / "input_shape.npy", allow_pickle=False)
        anchor = cmesh.position[cmesh.confluence[0]]
        rel = cmesh.position - anchor
        samples = []
        for tdir in sorted(cords_root.iterdir()):
            try:
                tval = float(tdir.name)
            except ValueError:
                continue
            if not tdir.is_dir() or tval < meta["average_start"] - 1e-12:
                continue
            try:
                dummy_sp = work_dir / "postProcessing/surfacePressure" / tdir.name
                cload = read_cord_load(cmesh, dummy_sp, meta["rhoInf"])
            except ValueError:
                continue
            ctot = cload.sum(axis=0)
            samples.append({
                "time": tval,
                "cord_cx": float(ctot[2] / meta["qS0"]),
                "cord_cy_native": float(ctot[0] / meta["qS0"]),
                "cord_mz": float(np.cross(rel, cload).sum(axis=0)[1] / (meta["qS0"] * meta["D0"])),
            })
        if samples:
            cord_summary = {
                "write_time_samples": len(samples),
                "mean_cord_cx": float(sum(s["cord_cx"] for s in samples) / len(samples)),
                "mean_cord_cy_nosarev": float(-sum(s["cord_cy_native"] for s in samples) / len(samples)),
                "mean_cord_mz": float(sum(s["cord_mz"] for s in samples) / len(samples)),
                "samples": samples,
            }

    for nm, rows in (("force.dat", force), ("moment.dat", moment)):
        with (work_dir / ("combined_" + nm)).open("w", encoding="utf-8") as stream:
            for r in rows:
                stream.write(" ".join(format(x, ".12g") for x in r) + "\n")

    dt_steps = [b - a for a, b in zip([0.0] + times, times)]
    passed = bool(
        status == 0 and complete and stl_ok and seed_ok and baffle_ok
        and same_times and cors and mean_fields and surfaces_ok
    )
    report = {
        **meta,
        "solver_pipeline_exit_code": int(status),
        "complete_finite_log": complete,
        "integrity": {"stl_unchanged": stl_ok, "seed_unchanged": seed_ok, "equal_baffle_faces": baffle_ok},
        "baffle_counts": baffle,
        "checkmesh": cm_diag,
        "steps": len(times),
        "last_time": times[-1] if times else None,
        "observed_time_step": (
            {"min": min(dt_steps), "max": max(dt_steps), "mean": sum(dt_steps) / len(dt_steps)}
            if dt_steps else None
        ),
        "max_logged_Courant": max(cors) if cors else None,
        "bounding": solver_diag.get("bounding", {}),
        "yplus": solver_diag.get("yplus", {}),
        "solver_wall_seconds": solver_diag.get("wall_seconds"),
        "every_time_step_has_force_and_moment": same_times,
        "mean_fields_written": mean_fields,
        "pressure_surfaces": surf,
        "averages": averages,
        "cord_loads_at_write_times": cord_summary,
        "run_checks_passed": passed,
    }
    save_json(work_dir / "urans_report.json", report)
    lines = [
        f"URANS angle={meta['angle_deg']:g} deg | mesh={meta['mesh_factor']:g} | nonOrtho={meta['non_orthogonal_correctors']} | L_t={meta['turbulence_length_m']:g} m (nu_t/nu={meta['nu_t_ratio_in']:.1f})",
        f"RUN CHECKS PASSED: {passed} | steps={len(times)} | last_time={report['last_time']} / {meta['duration']}",
        f"BAFFLE: {baffle} | MAX COURANT: {report['max_logged_Courant']}",
        f"BOUNDING: {report['bounding']} | YPLUS: {report['yplus']}",
        f"AVERAGES (t={meta['average_start']}..{meta['duration']} s): {averages}",
        f"CORD LOADS (write times): {cord_summary}",
    ]
    (work_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0 if passed else (int(status) or 3)


# ---- Pure-NumPy triangle self-intersection & cord-slack audit ---------------

def quads_to_triangles(quads: np.ndarray) -> np.ndarray:
    """Convert mesh quads (including degenerate pole fan quads) to unique non-degenerate triangles."""
    tris = []
    for a, b, c, d in np.asarray(quads, dtype=int):
        for t in ((a, b, c), (a, c, d)):
            if t[0] != t[1] and t[1] != t[2] and t[0] != t[2]:
                tris.append(t)
    return np.asarray(tris, dtype=int)


def _segment_interval_on_line(verts: np.ndarray, dists: np.ndarray,
                              origin: np.ndarray, direction: np.ndarray) -> tuple[float, float] | None:
    """Compute scalar parameter interval [t0, t1] where triangle crosses plane defined by dists."""
    pts: list[float] = []
    for i in range(3):
        j = (i + 1) % 3
        di, dj = float(dists[i]), float(dists[j])
        if abs(di) <= 1e-12:
            pts.append(float(np.dot(verts[i] - origin, direction)))
        if (di > 1e-12 and dj < -1e-12) or (di < -1e-12 and dj > 1e-12):
            alpha = di / (di - dj)
            p = verts[i] + alpha * (verts[j] - verts[i])
            pts.append(float(np.dot(p - origin, direction)))
    if not pts:
        return None
    return min(pts), max(pts)


def _coplanar_tri_overlap(t1: np.ndarray, t2: np.ndarray, normal: np.ndarray, eps: float = 1e-11) -> float:
    """Separating-axis check for strict 2D overlap of two coplanar triangles (returns char. overlap length or 0)."""
    drop = int(np.argmax(np.abs(normal)))
    axes = [k for k in (0, 1, 2) if k != drop]
    p1 = t1[:, axes]
    p2 = t2[:, axes]
    min_pen = float("inf")
    for poly in (p1, p2):
        for i in range(3):
            edge = poly[(i + 1) % 3] - poly[i]
            elen = float(math.hypot(edge[0], edge[1]))
            if elen <= eps:
                continue
            ax_x, ax_y = -edge[1] / elen, edge[0] / elen
            proj1 = p1[:, 0] * ax_x + p1[:, 1] * ax_y
            proj2 = p2[:, 0] * ax_x + p2[:, 1] * ax_y
            pen = min(float(proj1.max() - proj2.min()), float(proj2.max() - proj1.min()))
            if pen <= eps:
                return 0.0
            if pen < min_pen:
                min_pen = pen
    return float(min_pen) if math.isfinite(min_pen) and min_pen > eps else 0.0


def _tri_tri_intersection_length(t1: np.ndarray, t2: np.ndarray, eps: float = 1e-12) -> float:
    """Return intersection segment length (m) for two non-adjacent triangles (0 if disjoint)."""
    n1 = np.cross(t1[1] - t1[0], t1[2] - t1[0])
    n1_norm = float(np.linalg.norm(n1))
    if n1_norm <= eps:
        return 0.0
    n1 /= n1_norm
    d2 = (t2 - t1[0]) @ n1
    if (d2 > eps).all() or (d2 < -eps).all():
        return 0.0

    n2 = np.cross(t2[1] - t2[0], t2[2] - t2[0])
    n2_norm = float(np.linalg.norm(n2))
    if n2_norm <= eps:
        return 0.0
    n2 /= n2_norm
    d1 = (t1 - t2[0]) @ n2
    if (d1 > eps).all() or (d1 < -eps).all():
        return 0.0

    direction = np.cross(n1, n2)
    dir_norm = float(np.linalg.norm(direction))
    if dir_norm <= 1e-10:
        if float(np.max(np.abs(d2))) <= 1e-9:
            return _coplanar_tri_overlap(t1, t2, n1)
        return 0.0
    direction /= dir_norm
    # Point on intersection line (n1·p = c1, n2·p = c2)
    c1 = float(np.dot(n1, t1[0]))
    c2 = float(np.dot(n2, t2[0]))
    n12 = float(np.dot(n1, n2))
    det = 1.0 - n12 * n12
    if det <= 1e-14:
        return 0.0
    origin = ((c1 - c2 * n12) * n1 + (c2 - c1 * n12) * n2) / det

    iv1 = _segment_interval_on_line(t1, d1, origin, direction)
    iv2 = _segment_interval_on_line(t2, d2, origin, direction)
    if iv1 is None or iv2 is None:
        return 0.0
    lo = max(iv1[0], iv2[0])
    hi = min(iv1[1], iv2[1])
    return float(hi - lo) if hi > lo + 1e-11 else 0.0


def inspect_shape_geometry(positions: np.ndarray, mesh, *, max_reported: int = 20) -> dict:
    """Audit non-adjacent structural triangle self-intersections and suspension-cord slack."""
    pos = np.asarray(positions, dtype=float)
    tris = quads_to_triangles(mesh.quads)
    v = pos[tris]  # (T, 3, 3)
    bmin = v.min(axis=1)
    bmax = v.max(axis=1)
    n_tri = len(tris)

    hits: list[dict] = []
    # Vectorized AABB sweep on upper triangle pairs (fast for ~2400 canopy triangles)
    for i in range(n_tri - 1):
        sl = slice(i + 1, n_tri)
        mask = (
            (bmax[i, 0] >= bmin[sl, 0] - 1e-12) & (bmin[i, 0] <= bmax[sl, 0] + 1e-12)
            & (bmax[i, 1] >= bmin[sl, 1] - 1e-12) & (bmin[i, 1] <= bmax[sl, 1] + 1e-12)
            & (bmax[i, 2] >= bmin[sl, 2] - 1e-12) & (bmin[i, 2] <= bmax[sl, 2] + 1e-12)
        )
        candidates = np.nonzero(mask)[0] + (i + 1)
        if not len(candidates):
            continue
        ti = tris[i]
        for j in candidates:
            tj = tris[j]
            if (
                ti[0] == tj[0] or ti[0] == tj[1] or ti[0] == tj[2]
                or ti[1] == tj[0] or ti[1] == tj[1] or ti[1] == tj[2]
                or ti[2] == tj[0] or ti[2] == tj[1] or ti[2] == tj[2]
            ):
                continue
            seg = _tri_tri_intersection_length(v[i], v[j])
            if seg > 0.0:
                hits.append({
                    "tri_a": int(i),
                    "tri_b": int(j),
                    "nodes_a": [int(x) for x in ti],
                    "nodes_b": [int(x) for x in tj],
                    "length_mm": float(seg * 1000.0),
                })

    hits.sort(key=lambda h: h["length_mm"], reverse=True)
    # Cord tension / slack diagnostics
    c_idx = mesh.line_rods
    ends = mesh.rods[c_idx]
    lengths = np.linalg.norm(pos[ends[:, 1]] - pos[ends[:, 0]], axis=1)
    rest = mesh.rest_length[c_idx]
    strain = (lengths / rest) - 1.0
    tension = mesh.stiffness[c_idx] * np.maximum(strain, 0.0)
    slack = int(np.sum(lengths <= rest))

    return {
        "triangle_count": int(n_tri),
        "intersecting_pairs": len(hits),
        "max_segment_mm": float(hits[0]["length_mm"]) if hits else 0.0,
        "total_segment_mm": float(sum(h["length_mm"] for h in hits)),
        "top_pairs": hits[:max_reported],
        "cords": {
            "count": int(len(lengths)),
            "slack_count": slack,
            "min_strain_percent": float(strain.min() * 100.0),
            "max_strain_percent": float(strain.max() * 100.0),
            "min_tension_N": float(tension.min()),
            "max_tension_N": float(tension.max()),
        },
    }


def audit_case_intersections(target: Path, *, gores: int = 96, rings: int = 12,
                             stride: int = 4, shear: float = 0.02,
                             diameter: float = DEFAULT_D0) -> dict:
    target = Path(target).resolve()
    mesh = closed_circular(diameter, diameter, gores=gores, rings=rings,
                           line_stride=stride, shear_ratio=shear)
    if target.is_file() and target.suffix == ".npy":
        pos = np.load(target, allow_pickle=False)
        res = {"target": str(target), **inspect_shape_geometry(pos, mesh)}
        return res

    entries = []
    hist_path = target / "out/nos6_held.json"
    if hist_path.is_file():
        rows = json.loads(hist_path.read_text(encoding="utf-8"))
        if rows:
            r0 = rows[-1]
            mesh = closed_circular(
                float(r0.get("D0", diameter)), float(r0.get("lines", diameter)),
                gores=int(r0.get("gores", gores)), rings=int(r0.get("rings", rings)),
                line_stride=int(r0.get("stride", stride)), shear_ratio=float(r0.get("shear", shear)),
            )
    for p in sorted(target.glob("fields/nos6_held/pass*/input_shape.npy")):
        pos = np.load(p, allow_pickle=False)
        entries.append({"label": p.parent.name + "/input_shape", "path": str(p.relative_to(target)),
                        **inspect_shape_geometry(pos, mesh)})
    final_shape = target / "out/nos6_held_shape.npy"
    if final_shape.is_file():
        pos = np.load(final_shape, allow_pickle=False)
        entries.append({"label": "final_relaxed_shape", "path": "out/nos6_held_shape.npy",
                        **inspect_shape_geometry(pos, mesh)})
    report = {
        "case": str(target),
        "shapes_checked": len(entries),
        "any_intersections": any(e["intersecting_pairs"] > 0 for e in entries),
        "max_segment_mm": max((e["max_segment_mm"] for e in entries), default=0.0),
        "any_slack_cords": any(e["cords"]["slack_count"] > 0 for e in entries),
        "entries": entries,
    }
    save_json(target / "self_intersection_audit.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gl = sub.add_parser("grid-lt", help="Run one fixed-shape grid / non-ortho / L_t task (0..7)")
    p_gl.add_argument("source", type=Path)
    p_gl.add_argument("index", type=int)
    p_gl.add_argument("output", type=Path)
    p_gl.add_argument("--iterations", type=int, default=4000)
    p_gl.add_argument("--pressure-gradient", choices=("default", "gauss"), default="default")
    p_gl.add_argument("--plan-only", action="store_true")

    p_cgl = sub.add_parser("collect-grid-lt", help="Aggregate completed grid-lt tasks")
    p_cgl.add_argument("root", type=Path)

    p_up = sub.add_parser("urans-prepare", help="Prepare fixed-shape pimpleFoam case from a saved angle")
    p_up.add_argument("source", type=Path)
    p_up.add_argument("output", type=Path)
    p_up.add_argument("--mesh", type=float, default=1.5)
    p_up.add_argument("--duration", type=float, default=2.0)
    p_up.add_argument("--average-start", type=float, default=1.0)
    p_up.add_argument("--max-dt", type=float, default=0.002)
    p_up.add_argument("--max-co", type=float, default=0.5)
    p_up.add_argument("--outer", type=int, default=2)
    p_up.add_argument("--non-ortho", type=int, default=2)
    p_up.add_argument("--warmup", type=int, default=1000)
    p_up.add_argument("--warmup-relax", type=float, default=0.5)
    p_up.add_argument("--turbulence-length", type=float, default=1.24)
    p_up.add_argument("--cores", type=int, default=36)
    p_up.add_argument("--pressure-gradient", choices=("default", "gauss"), default="default")

    p_uc = sub.add_parser("urans-check-mesh", help="Verify equal canopy/canopy_slave face counts")
    p_uc.add_argument("boundary", type=Path)

    p_ua_sw = sub.add_parser("urans-activate", help="Switch staged case to pimpleFoam at physical t=0")
    p_ua_sw.add_argument("work", type=Path)
    p_ua_sw.add_argument("--warmup-time", default=None)

    p_ua = sub.add_parser("urans-audit", help="Audit completed fixed-shape URANS angle case")
    p_ua.add_argument("work", type=Path)
    p_ua.add_argument("--status", type=int, default=0)

    p_ci = sub.add_parser("check-intersections", help="Audit non-adjacent triangle intersections and slack cords")
    p_ci.add_argument("target", type=Path)
    p_ci.add_argument("--gores", type=int, default=96)
    p_ci.add_argument("--rings", type=int, default=12)
    p_ci.add_argument("--stride", type=int, default=4)
    p_ci.add_argument("--shear", type=float, default=0.02)

    args = parser.parse_args()
    if args.cmd == "grid-lt":
        return run_grid_lt(
            args.source, args.index, args.output,
            iterations=args.iterations, pressure_gradient=args.pressure_gradient,
            plan_only=args.plan_only,
        )
    if args.cmd == "collect-grid-lt":
        rep = collect_grid_lt(args.root)
        print(f"Collected {rep['ok_count']}/{rep['expected_count']} OK tasks in {args.root}")
        return 0
    if args.cmd == "urans-prepare":
        urans_prepare(
            args.source, args.output,
            mesh_factor=args.mesh, duration=args.duration, average_start=args.average_start,
            max_dt=args.max_dt, max_co=args.max_co, outer=args.outer,
            non_ortho=args.non_ortho, warmup_iters=args.warmup,
            warmup_relax=args.warmup_relax, lt=args.turbulence_length,
            cores=args.cores, pressure_gradient=args.pressure_gradient,
        )
        return 0
    if args.cmd == "urans-check-mesh":
        counts = parse_boundary_counts(args.boundary)
        print(json.dumps(counts))
        if counts["canopy"] <= 0 or counts["difference"] != 0:
            print(f"REJECTED: unequal canopy/canopy_slave face counts: {counts}", file=sys.stderr)
            return 3
        return 0
    if args.cmd == "urans-activate":
        urans_activate_pimple(args.work, warmup_time=args.warmup_time)
        return 0
    if args.cmd == "urans-audit":
        return urans_audit(args.work, status=args.status)
    if args.cmd == "check-intersections":
        rep = audit_case_intersections(
            args.target, gores=args.gores, rings=args.rings,
            stride=args.stride, shear=args.shear,
        )
        print(json.dumps({k: v for k, v in rep.items() if k != "entries"}, ensure_ascii=False, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
