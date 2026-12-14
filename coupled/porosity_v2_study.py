#!/usr/bin/env python3
"""Targeted Porosity v2 cluster campaign for the 6 m2 closed circular canopy.

Single-sbatch 11-task Slurm array (`--array=0-10%3`, <= 3 nodes x 72 cores = 216 cores max):
  Group A (0..3, zonal) : 0, 30, 120, 274 CFM at 30 deg (fixed shape, 2400 iters) with full
                          meridian-tau / windward-leeward breakdown and archived VTP surfaces.
  Group A (4, retry)    : 274 CFM (56011P) at 40 deg with gentle start (--relax=0.35,
                          --fabric-relax=0.02; fallback 0.30/0.01) to close the single
                          diverged point of sweep 9533.
  Group B (5..8, fsi)   : Coupled deformable FSI (8 passes, 2400 iters/pass, --all-passes)
                          at realistic permeabilities 30 CFM (20, 30 deg) and 120 CFM
                          (15, 30 deg), with per-pass self-intersection and cord-slack audit.
  Group C (9..10, urans): Verified fixed-shape unsteady URANS (pimpleFoam, T=2.0 s, avg 1..2 s,
                          Co<=0.25, dt<=0.001 s, outer=2, nonOrtho=1, fabric-relax=0.001) at
                          120 CFM and 274 CFM (30 deg) via additive coupled/urans_controls.py.

Automatically aggregates porosity_v2_summary.{csv,json,md}, porosity_v2_zones_summary.csv,
porosity_v2_fsi_passes.csv and packs mail-ready outer .zip (<= 32 MB each, SHA256SUMS*.txt
inside) in transfer_porosity_v2_<JOBID>/ under an atomic POSIX mkdir lock + squeue fallback.
"""
from __future__ import annotations

import argparse
import csv
import gzip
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

import porosity_moment_study as pms  # noqa: E402

NUM_RE = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"

STUDY_DIR_NAME = "porosity_v2"
TAG_PREFIX = "porosity_v2"
V2_ANGLES: tuple[int, ...] = (15, 20, 30, 40)

DEFAULT_MESH_FACTOR = 1.25
DEFAULT_ITERS = pms.DEFAULT_ITERS  # 2400 (divisible by 8)
DEFAULT_FSI_PASSES = 8
DEFAULT_URANS_DURATION = 2.0
DEFAULT_URANS_MAX_CO = 0.25
DEFAULT_URANS_MAX_DT = 0.001
DEFAULT_URANS_OUTER = 2
DEFAULT_URANS_NON_ORTHO = 1
DEFAULT_URANS_FABRIC_RELAX = 0.001
DEFAULT_SHAPE_TOL = 0.03
DEFAULT_MZ_TOL = 0.001
DEFAULT_MZ_REL_TOL = 0.02


@dataclass(frozen=True)
class V2Task:
    index: int
    task_id: str
    group: str                 # "zonal" | "retry" | "fsi" | "urans"
    porosity_key: str
    canopy_model: str          # "wall" | "fabric"
    target_cfm: float
    D: float | None
    Cw: float | None
    c_eff_30ms: float
    angle_deg: int
    fixed_shape: bool
    passes: int
    is_urans: bool
    default_relax: float | None
    default_non_ortho: int
    default_fabric_relax: float
    pack_vtp_default: bool
    purpose: str


def _level_map() -> dict[str, pms.PorosityLevel]:
    return {lv.key: lv for lv in pms.build_porosity_levels()}


def build_v2_tasks(
    *,
    fsi_passes: int = DEFAULT_FSI_PASSES,
    urans_non_ortho: int = DEFAULT_URANS_NON_ORTHO,
    urans_fabric_relax: float = DEFAULT_URANS_FABRIC_RELAX,
) -> list[V2Task]:
    """Return the fixed 11-task matrix for Porosity v2 (indices 0..10)."""
    if int(fsi_passes) < 1:
        raise ValueError(f"fsi_passes must be >= 1, got {fsi_passes!r}")
    lmap = _level_map()

    specs: list[tuple[str, str, str, int, bool, int, bool, float | None, int, float, bool, str]] = [
        # Group A: Zonal meridian mechanism at 30 deg + gentle closure of 9533's single blowup
        ("zonal_p000_a30", "zonal", "p000_wall", 30, True, 1, False, 0.5, 2, 0.1, True,
         "Impermeable wall baseline at 30 deg with full meridian-tau pressure/moment zones + VTP"),
        ("zonal_p030_a30", "zonal", "p030_cfm", 30, True, 1, False, 0.5, 2, 0.1, True,
         "Low-porosity 30 CFM at 30 deg (pre-bifurcation positive m_z) with meridian zones + VTP"),
        ("zonal_p120_a30", "zonal", "p120_cfm", 30, True, 1, False, 0.5, 2, 0.1, True,
         "Bifurcation-threshold 120 CFM at 30 deg (windward-rim unloading mechanism) + VTP"),
        ("zonal_p274_a30", "zonal", "p274_56011p", 30, True, 1, False, 0.5, 2, 0.1, True,
         "Exact Rysev 56011P (274 CFM) at 30 deg (post-bifurcation unloading) + VTP"),
        ("retry_p274_a40", "retry", "p274_56011p", 40, True, 1, False, 0.35, 2, 0.02, False,
         "Gentle-start closure of 274 CFM at 40 deg (single diverged point of 9533)"),
        # Group B: Coupled deformable FSI at realistic permeabilities (below collapse regime)
        ("fsi_p030_a20", "fsi", "p030_cfm", 20, False, int(fsi_passes), False, 0.5, 2, 0.1, False,
         "Coupled FSI 30 CFM at 20 deg: elastic deformation below trim angle"),
        ("fsi_p030_a30", "fsi", "p030_cfm", 30, False, int(fsi_passes), False, 0.5, 2, 0.1, False,
         "Coupled FSI 30 CFM at 30 deg: elastic deformation near peak m_z"),
        ("fsi_p120_a15", "fsi", "p120_cfm", 15, False, int(fsi_passes), False, 0.5, 2, 0.1, False,
         "Coupled FSI 120 CFM at 15 deg: deformation effect near bifurcation trim angle"),
        ("fsi_p120_a30", "fsi", "p120_cfm", 30, False, int(fsi_passes), False, 0.5, 2, 0.1, False,
         "Coupled FSI 120 CFM at 30 deg: elastic shift of restoring moment and C_x"),
        # Group C: Verified fixed-shape unsteady URANS (pimpleFoam) at 30 deg
        ("urans_p120_a30", "urans", "p120_cfm", 30, True, 1, True, None, int(urans_non_ortho), float(urans_fabric_relax), False,
         "Unsteady URANS at 120 CFM, 30 deg (bifurcation threshold check)"),
        ("urans_p274_a30", "urans", "p274_56011p", 30, True, 1, True, None, int(urans_non_ortho), float(urans_fabric_relax), False,
         "Unsteady URANS at 274 CFM (56011P), 30 deg (Nosarev Fig. 12 vs H&H test)"),
    ]

    tasks: list[V2Task] = []
    for idx, (tid, grp, pkey, ang, fixed, passes, is_u, rel, no, frel, pvtp, purp) in enumerate(specs):
        lv = lmap[pkey]
        tasks.append(
            V2Task(
                index=idx,
                task_id=tid,
                group=grp,
                porosity_key=lv.key,
                canopy_model=lv.canopy_model,
                target_cfm=lv.target_cfm,
                D=lv.D,
                Cw=lv.Cw,
                c_eff_30ms=lv.c_eff_30ms,
                angle_deg=ang,
                fixed_shape=fixed,
                passes=passes,
                is_urans=is_u,
                default_relax=rel,
                default_non_ortho=no,
                default_fabric_relax=frel,
                pack_vtp_default=pvtp,
                purpose=purp,
            )
        )
    return tasks


def ensure_v2_setup(
    study_root: Path,
    repo: Path,
    *,
    ref_8928: str | None,
    mesh_factor: float,
    iters: int,
    fsi_passes: int,
    urans_duration: float,
    urans_max_co: float,
    urans_max_dt: float,
    urans_outer: int,
    urans_non_ortho: int,
    urans_fabric_relax: float,
) -> dict[str, Any]:
    """Create shared rotated seed_aXX.npy files once under an atomic mkdir lock."""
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
        for ang in V2_ANGLES:
            rotated = MeanAxisConstraint(mesh, float(ang)).align_initial(mesh.position)
            rotated = rotated - rotated[mesh.confluence[0]]
            seed_name = f"seed_a{ang:02d}.npy"
            seed_path = setup_dir / seed_name
            np.save(seed_path, rotated)
            seeds[str(ang)] = {
                "file": seed_name,
                "sha256": pms.sha256_file(seed_path),
            }

        tasks = build_v2_tasks(
            fsi_passes=fsi_passes,
            urans_non_ortho=urans_non_ortho,
            urans_fabric_relax=urans_fabric_relax,
        )
        manifest = {
            "study": "porosity_v2_zonal_fsi_urans",
            "created_utc": pms.utc_now(),
            "D0": pms.D0,
            "S0": pms.S0,
            "V": pms.SPEED,
            "rho": pms.RHO,
            "nu": pms.NU,
            "cord_mm": pms.CORD_MM,
            "cord_cd": pms.CORD_CD,
            "turbulence_length_m": pms.TURBULENCE_LENGTH,
            "mesh_factor": mesh_factor,
            "iters": iters,
            "fsi_passes": fsi_passes,
            "urans_duration": urans_duration,
            "urans_max_co": urans_max_co,
            "urans_max_dt": urans_max_dt,
            "urans_outer": urans_outer,
            "urans_non_ortho": urans_non_ortho,
            "urans_fabric_relax": urans_fabric_relax,
            "angles_deg": list(V2_ANGLES),
            "geometry_provenance": prov,
            "reference_a00_sha256": pms.sha256_file(ref_a00_path),
            "seeds": seeds,
            "tasks": [asdict(t) for t in tasks],
        }
        pms.atomic_write_json(manifest_path, manifest)
        return manifest
    finally:
        pms.release_mkdir_lock(lock_dir)


def build_v2_cs_command(
    repo: Path,
    python_exe: str,
    task: V2Task,
    seed_path: Path,
    *,
    mesh_factor: float = DEFAULT_MESH_FACTOR,
    iters: int = DEFAULT_ITERS,
    relax_override: float | None = None,
    non_ortho_override: int | None = None,
    fabric_relax_override: float | None = None,
    urans_duration: float = DEFAULT_URANS_DURATION,
    urans_max_co: float = DEFAULT_URANS_MAX_CO,
    urans_max_dt: float = DEFAULT_URANS_MAX_DT,
    urans_outer: int = DEFAULT_URANS_OUTER,
    urans_write_div: int = 8,
    shape_tol: float = DEFAULT_SHAPE_TOL,
    mz_tol: float = DEFAULT_MZ_TOL,
    mz_rel_tol: float = DEFAULT_MZ_REL_TOL,
) -> list[str]:
    """Construct exact cs.py CLI for Groups A (zonal/retry), B (fsi), and C (urans)."""
    if task.is_urans:
        if not (math.isfinite(urans_duration) and urans_duration > 0.0):
            raise ValueError(f"urans_duration must be finite and positive, got {urans_duration!r}")
        if relax_override is not None:
            raise ValueError("Steady --relax is forbidden for URANS tasks")
        iters_arg = 8  # placeholder positional ITERS; overridden by --urans=T
        patches = "nos6,cords,validation_flags,urans_controls"
    else:
        iters_arg = pms.validate_iters(iters)
        patches = "nos6,cords,validation_flags"

    non_ortho = task.default_non_ortho if non_ortho_override is None else int(non_ortho_override)
    fabric_relax = task.default_fabric_relax if fabric_relax_override is None else float(fabric_relax_override)

    cmd = [
        python_exe,
        "-B",
        "-u",
        str(repo / "coupled" / "cs.py"),
        pms.NAME,
        "0",
        "0",
        str(iters_arg),
        str(int(task.passes)),
        str(seed_path),
        f"--patch={patches}",
        "--attitude=legacy",
        f"--угол={task.angle_deg}",
        "--полотнищ=96",
        "--шаг=4",
        "--сдвиг=0.02",
        f"--V={pms.SPEED:g}",
        f"--nu={pms.NU:g}",
        f"--cord-mm={pms.CORD_MM:g}",
        f"--cord-cd={pms.CORD_CD:g}",
        f"--mesh={mesh_factor:g}",
        f"--non-ortho={non_ortho}",
        f"--turbulence-length={pms.TURBULENCE_LENGTH:g}",
        "--write-yplus",
        "--write-checkmesh",
    ]

    if task.fixed_shape:
        cmd.append("--fixed-shape")
    else:
        cmd.extend([
            "--all-passes",
            f"--shape-tol={shape_tol:g}",
            f"--mz-tol={mz_tol:g}",
            f"--mz-rel-tol={mz_rel_tol:g}",
        ])

    if task.is_urans:
        cmd.extend([
            f"--urans={urans_duration:g}",
            f"--urans-max-co={urans_max_co:g}",
            f"--urans-max-dt={urans_max_dt:g}",
            f"--urans-outer={int(urans_outer)}",
        ])
        if int(urans_write_div) != 8:
            cmd.append(f"--urans-write-div={int(urans_write_div)}")
    else:
        relax = task.default_relax if relax_override is None else float(relax_override)
        if relax is None:
            raise ValueError(f"Missing steady relax for non-URANS task {task.task_id}")
        cmd.append(f"--relax={relax:g}")

    if task.canopy_model == "fabric":
        if task.D is None or task.Cw is None:
            raise ValueError(f"Missing fabric coefficients for {task.task_id}")
        cmd.append(f"--fabric={task.D:.6g},{task.Cw:.6g}")
        cmd.append(f"--fabric-relax={fabric_relax:g}")

    return cmd


def weighted_stats(points: list[tuple[float, float]], start: float, end: float) -> dict[str, float]:
    """Piecewise-linear time-weighted mean/std/min/max over [start, end] for adaptive dt."""
    if not points or points[0][0] > start + 1e-12 or points[-1][0] < end - 1e-12 or not (start < end):
        raise ValueError(f"Incomplete averaging interval [{start}, {end}] for data range")
    area = 0.0
    square = 0.0
    values: list[float] = []
    for (ta, ya), (tb, yb) in zip(points, points[1:]):
        if tb <= ta:
            continue
        left = max(start, ta)
        right = min(end, tb)
        if right <= left:
            continue
        a = ya + (yb - ya) * (left - ta) / (tb - ta)
        b = ya + (yb - ya) * (right - ta) / (tb - ta)
        dt = right - left
        area += dt * (a + b) / 2.0
        square += dt * (a * a + a * b + b * b) / 3.0
        values.extend([a, b])
    if not values:
        raise ValueError(f"No samples inside [{start}, {end}]")
    mean = area / (end - start)
    var = max(0.0, square / (end - start) - mean * mean)
    return {
        "start": float(start),
        "end": float(end),
        "mean": float(mean),
        "std": float(math.sqrt(var)),
        "min": float(min(values)),
        "max": float(max(values)),
        "range": float(max(values) - min(values)),
    }


def _load_force_history(path: Path) -> list[list[float]]:
    records: dict[float, list[float]] = {}
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        vals = [float(x) for x in s.replace("(", " ").replace(")", " ").split()]
        if len(vals) >= 4 and all(math.isfinite(x) for x in vals):
            records[vals[0]] = vals
    return [records[t] for t in sorted(records)]


def analyze_urans_case(
    case_dir: Path,
    row: dict[str, Any],
    *,
    duration: float,
    average_start: float | None = None,
) -> dict[str, Any]:
    """Compute time-weighted URANS averages (4 blocks), Courant/step stats, and cord loads."""
    avg_start = duration / 2.0 if average_start is None else float(average_start)
    pdir = case_dir / "fields" / pms.NAME / f"pass{int(row.get('pass', 1)):02d}" / "postProcessing"
    f_path = pdir / "forces" / "0" / "force.dat"
    m_path = pdir / "forces" / "0" / "moment.dat"
    if not (f_path.is_file() and m_path.is_file()):
        f_path = case_dir / "case" / "postProcessing" / "forces" / "0" / "force.dat"
        m_path = case_dir / "case" / "postProcessing" / "forces" / "0" / "moment.dat"

    force = _load_force_history(f_path) if f_path.is_file() else []
    moment = _load_force_history(m_path) if m_path.is_file() else []

    log_p = case_dir / "case" / "log.simpleFoam"
    log_txt = log_p.read_text(encoding="utf-8", errors="replace") if log_p.is_file() else ""
    times = [float(t) for t in re.findall(r"^Time = (" + NUM_RE + r")\s*$", log_txt, re.M)]
    cors = [float(v) for v in re.findall(r"Courant Number mean:\s*" + NUM_RE + r"\s+max:\s*(" + NUM_RE + r")", log_txt)]
    dt_steps = [b - a for a, b in zip([0.0] + times, times) if b > a]

    q = 0.5 * pms.RHO * pms.SPEED * pms.SPEED
    q_s0 = q * pms.S0
    q_s0_d0 = q_s0 * pms.D0

    averages: dict[str, Any] = {}
    if force and moment and force[-1][0] >= duration - 1e-6:
        end_t = min(duration, force[-1][0], moment[-1][0])
        for label, rows_data, col, scale in (
            ("Cx_canopy", force, 3, q_s0),
            ("Cy_canopy_native", force, 1, q_s0),
            ("Cy_canopy_nosarev", force, 1, -q_s0),
            ("mz_canopy", moment, 2, q_s0_d0),
        ):
            pts = [(r[0], r[col] / scale) for r in rows_data]
            st = weighted_stats(pts, avg_start, end_t)
            width = (end_t - avg_start) / 4.0
            st["four_blocks"] = [
                weighted_stats(pts, avg_start + i * width, avg_start + (i + 1) * width)
                for i in range(4)
            ]
            averages[label] = st

    # Direct cord loads across write times >= average_start
    cord_summary: dict[str, Any] | None = None
    cords_root = pdir / "cords"
    if cords_root.is_dir():
        try:
            from aero_diagnostics import input_shape, make_mesh
            from cords import read_cord_load

            shape_p = input_shape(case_dir, pms.NAME, row)
            cmesh = make_mesh(row, float(row.get("D0", pms.D0)))
            cmesh.position = np.load(shape_p, allow_pickle=False)
            anchor = cmesh.position[cmesh.confluence[0]]
            rel = cmesh.position - anchor
            samples: list[dict[str, float]] = []
            for tdir in sorted(cords_root.iterdir()):
                try:
                    tval = float(tdir.name)
                except ValueError:
                    continue
                if not tdir.is_dir() or tval < avg_start - 1e-12:
                    continue
                try:
                    dummy_sp = pdir / "surfacePressure" / tdir.name
                    cload = read_cord_load(cmesh, dummy_sp, pms.RHO)
                except ValueError:
                    continue
                ctot = cload.sum(axis=0)
                samples.append({
                    "time": tval,
                    "cord_cx": float(ctot[2] / q_s0),
                    "cord_cy_native": float(ctot[0] / q_s0),
                    "cord_mz": float(np.cross(rel, cload).sum(axis=0)[1] / q_s0_d0),
                })
            if samples:
                cord_summary = {
                    "write_time_samples": len(samples),
                    "mean_cord_cx": float(sum(s["cord_cx"] for s in samples) / len(samples)),
                    "mean_cord_cy_native": float(sum(s["cord_cy_native"] for s in samples) / len(samples)),
                    "mean_cord_mz": float(sum(s["cord_mz"] for s in samples) / len(samples)),
                    "samples": samples,
                }
        except Exception as exc:
            cord_summary = {"error": str(exc)}

    totals: dict[str, float] = {}
    if "Cx_canopy" in averages and "mz_canopy" in averages:
        c_cx = float(cord_summary["mean_cord_cx"]) if (cord_summary and "mean_cord_cx" in cord_summary) else float(row.get("cord_cx", 0.0))
        c_cy = float(cord_summary["mean_cord_cy_native"]) if (cord_summary and "mean_cord_cy_native" in cord_summary) else float(row.get("cord_cy", 0.0))
        c_mz = float(cord_summary["mean_cord_mz"]) if (cord_summary and "mean_cord_mz" in cord_summary) else float(row.get("cord_mz", 0.0))
        totals = {
            "urans_cx_canopy": averages["Cx_canopy"]["mean"],
            "urans_cx_std": averages["Cx_canopy"]["std"],
            "urans_cy_canopy_native": averages["Cy_canopy_native"]["mean"],
            "urans_mz_canopy": averages["mz_canopy"]["mean"],
            "urans_mz_std": averages["mz_canopy"]["std"],
            "urans_cord_cx": c_cx,
            "urans_cord_cy_native": c_cy,
            "urans_cord_mz": c_mz,
            "urans_cx_total": averages["Cx_canopy"]["mean"] + c_cx,
            "urans_cy_total_native": averages["Cy_canopy_native"]["mean"] + c_cy,
            "urans_mz_total": averages["mz_canopy"]["mean"] + c_mz,
        }

    return {
        "duration_s": float(duration),
        "average_start_s": float(avg_start),
        "steps": len(times),
        "last_time_s": times[-1] if times else None,
        "mean_dt_us": float(1e6 * sum(dt_steps) / len(dt_steps)) if dt_steps else None,
        "max_logged_Courant": max(cors) if cors else None,
        "force_samples": len(force),
        "averages": averages,
        "cord_loads": cord_summary,
        "totals": totals,
    }


def audit_fsi_passes(case_dir: Path, history_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit self-intersections, slack cords, and Dp/D0 across all FSI passes."""
    from aero_diagnostics import input_shape, make_mesh
    from article_validation import inspect_shape_geometry

    if not history_rows:
        return {"passes_audited": 0, "any_self_intersection": False, "max_intersection_length_mm": 0.0, "passes": []}

    mesh = make_mesh(history_rows[-1], float(history_rows[-1].get("D0", pms.D0)))
    pass_audits: list[dict[str, Any]] = []
    any_hit = False
    max_len_mm = 0.0
    max_slack = 0

    for r in history_rows:
        pno = int(r["pass"])
        try:
            sp = input_shape(case_dir, pms.NAME, r)
            pos = np.load(sp, allow_pickle=False)
            geom = inspect_shape_geometry(pos, mesh)
        except Exception as exc:
            pass_audits.append({"pass": pno, "error": str(exc)})
            continue
        pairs = int(geom.get("intersecting_pairs", 0) or 0)
        len_mm = float(geom.get("max_segment_mm", 0.0) or 0.0)
        hit = pairs > 0
        cords = geom.get("cords", {})
        slack = int(cords.get("slack_count", 0) or 0)
        any_hit = any_hit or hit
        max_len_mm = max(max_len_mm, len_mm)
        max_slack = max(max_slack, slack)
        dp_val = r.get("ratio_seen", r.get("ratio", r.get("dp_d0")))
        pass_audits.append({
            "pass": pno,
            "dp_d0": dp_val,
            "cx": r.get("cx"),
            "cy": r.get("cy"),
            "mz": r.get("mz"),
            "dcp": r.get("dcp"),
            "shift": r.get("shift"),
            "relaxed": r.get("relaxed"),
            "has_self_intersection": hit,
            "intersection_pairs": pairs,
            "max_intersection_length_mm": len_mm,
            "slack_cords": slack,
            "min_cord_tension_N": cords.get("min_tension_N"),
            "max_cord_tension_N": cords.get("max_tension_N"),
        })

    # Also audit final relaxed shape out/<NAME>.npy if present
    final_shape_p = case_dir / "out" / f"{pms.NAME}.npy"
    final_geom: dict[str, Any] | None = None
    if final_shape_p.is_file():
        pos_f = np.load(final_shape_p, allow_pickle=False)
        mesh.position = pos_f.copy()
        geom_f = inspect_shape_geometry(pos_f, mesh)
        pairs_f = int(geom_f.get("intersecting_pairs", 0) or 0)
        len_f = float(geom_f.get("max_segment_mm", 0.0) or 0.0)
        hit_f = pairs_f > 0
        cords_f = geom_f.get("cords", {})
        slack_f = int(cords_f.get("slack_count", 0) or 0)
        any_hit = any_hit or hit_f
        max_len_mm = max(max_len_mm, len_f)
        max_slack = max(max_slack, slack_f)
        final_geom = {
            "dp_d0": float(mesh.projected_diameter() / pms.D0),
            "has_self_intersection": hit_f,
            "intersection_pairs": pairs_f,
            "max_intersection_length_mm": len_f,
            "slack_cords": slack_f,
            "min_cord_tension_N": cords_f.get("min_tension_N"),
            "max_cord_tension_N": cords_f.get("max_tension_N"),
        }

    # Second-half pass averages (for steady FSI oscillatory characterization)
    half_idx = max(len(history_rows) // 2, 0)
    tail = history_rows[half_idx:]
    tail_cx = [float(r["cx"]) for r in tail if r.get("cx") is not None]
    tail_cy = [float(r["cy"]) for r in tail if r.get("cy") is not None]
    tail_mz = [float(r["mz"]) for r in tail if r.get("mz") is not None]
    tail_dp = [
        float(v) for r in tail
        if (v := r.get("ratio_seen", r.get("ratio", r.get("dp_d0")))) is not None
    ]

    return {
        "passes_audited": len(pass_audits),
        "any_self_intersection": any_hit,
        "max_intersection_length_mm": round(max_len_mm, 4),
        "max_slack_cords": max_slack,
        "second_half_count": len(tail),
        "second_half_cx_mean": float(np.mean(tail_cx)) if tail_cx else None,
        "second_half_cx_std": float(np.std(tail_cx, ddof=0)) if tail_cx else None,
        "second_half_cy_mean": float(np.mean(tail_cy)) if tail_cy else None,
        "second_half_mz_mean": float(np.mean(tail_mz)) if tail_mz else None,
        "second_half_mz_std": float(np.std(tail_mz, ddof=0)) if tail_mz else None,
        "second_half_dp_d0_mean": float(np.mean(tail_dp)) if tail_dp else None,
        "final_shape_audit": final_geom,
        "passes": pass_audits,
    }


def run_v2_task(
    repo: Path,
    study_root: Path,
    task: V2Task,
    *,
    python_exe: str,
    ref_8928: str | None,
    mesh_factor: float,
    iters: int,
    fsi_passes: int,
    urans_duration: float,
    urans_max_co: float,
    urans_max_dt: float,
    urans_outer: int,
    urans_non_ortho: int,
    urans_fabric_relax: float,
    urans_write_div: int,
    retry_on_blowup: bool,
    dry_run: bool,
    term_flag: dict[str, bool],
) -> dict[str, Any]:
    t0 = time.monotonic()
    if not task.is_urans:
        iters = pms.validate_iters(iters)

    manifest = ensure_v2_setup(
        study_root,
        repo,
        ref_8928=ref_8928,
        mesh_factor=mesh_factor,
        iters=iters,
        fsi_passes=fsi_passes,
        urans_duration=urans_duration,
        urans_max_co=urans_max_co,
        urans_max_dt=urans_max_dt,
        urans_outer=urans_outer,
        urans_non_ortho=urans_non_ortho,
        urans_fabric_relax=urans_fabric_relax,
    )
    seed_path = study_root / "setup" / manifest["seeds"][str(task.angle_deg)]["file"]
    case_dir = study_root / "cases" / task.task_id
    case_dir.mkdir(parents=True, exist_ok=True)

    cmd = build_v2_cs_command(
        repo,
        python_exe,
        task,
        seed_path,
        mesh_factor=mesh_factor,
        iters=iters,
        urans_duration=urans_duration,
        urans_max_co=urans_max_co,
        urans_max_dt=urans_max_dt,
        urans_outer=urans_outer,
        urans_write_div=urans_write_div,
    )

    if dry_run:
        print(f"[DRY-RUN] task[{task.index:02d}] {task.task_id} ({task.group}): {' '.join(cmd)}", flush=True)
        return {
            "task_id": task.index,
            "label": task.task_id,
            "group": task.group,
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
        f"[START] task[{task.index:02d}] {task.task_id} | group={task.group} model={task.canopy_model} "
        f"CFM={task.target_cfm:.1f} alpha={task.angle_deg} deg | mesh={mesh_factor:g} passes={task.passes} "
        f"urans={task.is_urans}",
        flush=True,
    )
    rc = pms.run_child_with_sigterm(cmd, cwd=case_dir, env=env, log_path=case_dir / "driver.log", term_flag=term_flag)

    retry_used = False
    relax_used = task.default_relax
    frel_used = task.default_fabric_relax

    # Targeted retries on porous CFD blowup only (never after clean solver End)
    if rc != 0 and not term_flag["triggered"] and retry_on_blowup and task.canopy_model == "fabric":
        sf_log = case_dir / "case" / "log.simpleFoam"
        if pms.simplefoam_ended_cleanly(sf_log):
            print(
                f"[NO-RETRY] {task.task_id} exited rc={rc} AFTER clean solver End; skipping retry.",
                flush=True,
            )
        else:
            if task.is_urans:
                ladder: list[tuple[float | None, float]] = [(None, min(frel_used, 0.02))]
            elif task.group == "retry":
                ladder = [(0.30, 0.01)]
            else:
                ladder = [(0.40, 0.05), (0.35, 0.02)]

            for attempt_idx, (cand_rel, cand_frel) in enumerate(ladder, start=1):
                if rc == 0 or term_flag["triggered"]:
                    break
                if cand_rel == relax_used and cand_frel >= frel_used:
                    continue
                retry_used = True
                relax_used = cand_rel
                frel_used = cand_frel
                print(
                    f"[RETRY {attempt_idx}] {task.task_id} exited rc={rc}; retrying with "
                    f"relax={relax_used} fabric_relax={frel_used:g}",
                    flush=True,
                )
                drv = case_dir / "driver.log"
                if drv.is_file():
                    shutil.copy2(drv, case_dir / f"driver.log.attempt{attempt_idx}")
                if sf_log.is_file():
                    shutil.copy2(sf_log, case_dir / f"log.simpleFoam.attempt{attempt_idx}")
                for sub_dir in ("case", "fields", "out"):
                    sp = case_dir / sub_dir
                    if sp.exists():
                        shutil.rmtree(sp, ignore_errors=True)
                cmd_retry = build_v2_cs_command(
                    repo,
                    python_exe,
                    task,
                    seed_path,
                    mesh_factor=mesh_factor,
                    iters=iters,
                    relax_override=relax_used,
                    fabric_relax_override=frel_used,
                    urans_duration=urans_duration,
                    urans_max_co=urans_max_co,
                    urans_max_dt=urans_max_dt,
                    urans_outer=urans_outer,
                    urans_write_div=urans_write_div,
                )
                rc = pms.run_child_with_sigterm(
                    cmd_retry, cwd=case_dir, env=env, log_path=case_dir / "driver.log", term_flag=term_flag
                )

    status = "timeout_sigterm" if term_flag["triggered"] else ("ok" if rc == 0 else "failed")
    diag_extra: dict[str, Any] = {}
    hist_p = case_dir / "out" / f"{pms.NAME}.json"
    if hist_p.is_file():
        hrows = json.loads(hist_p.read_text(encoding="utf-8"))
        if hrows:
            last_row = hrows[-1]
            diag_extra["completed_passes"] = len(hrows)
            diag_extra.update(pms.parse_fabric_log(case_dir / "case" / "log.simpleFoam"))
            diag_extra.update(pms.parse_checkmesh_log(case_dir / "case" / "log.checkMesh"))
            if not task.is_urans:
                diag_extra.update(pms.parse_tail_forces(case_dir, last_row))
            try:
                zsum, zbands = pms.analyze_canopy_zones(case_dir, last_row)
                pms.atomic_write_json(
                    case_dir / "out" / "porosity_zones.json",
                    {"task": asdict(task), "summary": zsum, "bands": zbands},
                )
                with (case_dir / "out" / "porosity_zones.csv").open("w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(zbands[0].keys()))
                    w.writeheader()
                    w.writerows(zbands)
                diag_extra["mz_windward_rim"] = zsum.get("mz_windward_rim")
                diag_extra["cp_out_windward_rim"] = zsum.get("cp_out_windward_rim")
                diag_extra["dcp_windward_rim"] = zsum.get("dcp_windward_rim")
                diag_extra["dcp_leeward_rim"] = zsum.get("dcp_leeward_rim")
            except Exception as exc:
                diag_extra["zones_error"] = str(exc)

            if task.group == "fsi":
                try:
                    faudit = audit_fsi_passes(case_dir, hrows)
                    pms.atomic_write_json(case_dir / "out" / "fsi_geometry_audit.json", faudit)
                    diag_extra["fsi_any_self_intersection"] = faudit["any_self_intersection"]
                    diag_extra["fsi_max_intersection_mm"] = faudit["max_intersection_length_mm"]
                    diag_extra["fsi_max_slack_cords"] = faudit["max_slack_cords"]
                    diag_extra["fsi_2nd_half_cx"] = faudit["second_half_cx_mean"]
                    diag_extra["fsi_2nd_half_mz"] = faudit["second_half_mz_mean"]
                    diag_extra["fsi_2nd_half_mz_std"] = faudit["second_half_mz_std"]
                    diag_extra["fsi_2nd_half_dp_d0"] = faudit["second_half_dp_d0_mean"]
                except Exception as exc:
                    diag_extra["fsi_audit_error"] = str(exc)

            if task.is_urans:
                try:
                    urep = analyze_urans_case(case_dir, last_row, duration=urans_duration)
                    pms.atomic_write_json(case_dir / "out" / "urans_v2_report.json", urep)
                    diag_extra["urans_steps"] = urep["steps"]
                    diag_extra["urans_mean_dt_us"] = urep["mean_dt_us"]
                    diag_extra["urans_max_courant"] = urep["max_logged_Courant"]
                    diag_extra.update(urep.get("totals", {}))
                except Exception as exc:
                    diag_extra["urans_audit_error"] = str(exc)

    elapsed = round(time.monotonic() - t0, 2)
    meta = {
        "task_id": task.index,
        "label": task.task_id,
        "group": task.group,
        "porosity_key": task.porosity_key,
        "canopy_model": task.canopy_model,
        "target_cfm": task.target_cfm,
        "D": task.D,
        "Cw": task.Cw,
        "c_eff_30ms": task.c_eff_30ms,
        "angle_deg": task.angle_deg,
        "fixed_shape": task.fixed_shape,
        "passes_requested": task.passes,
        "is_urans": task.is_urans,
        "status": status,
        "rc": int(rc),
        "retry_used": retry_used,
        "mesh_factor": mesh_factor,
        "iters": None if task.is_urans else iters,
        "relax_used": relax_used,
        "non_ortho_used": task.default_non_ortho,
        "fabric_relax_used": frel_used,
        "elapsed_s": elapsed,
        "finished_utc": pms.utc_now(),
        "host": socket.gethostname(),
        "cores": int(os.environ.get("SLURM_NTASKS", "1")),
        **diag_extra,
    }
    pms.atomic_write_json(case_dir / "task_meta.json", meta)
    print(f"[DONE] task[{task.index:02d}] {task.task_id} status={status} rc={rc} elapsed={elapsed}s", flush=True)
    return meta


def collect_v2_study(study_root: Path, fsi_passes: int = DEFAULT_FSI_PASSES) -> dict[str, Any]:
    """Aggregate all 11 Porosity v2 tasks into CSV, JSON, and Markdown summaries."""
    tasks = build_v2_tasks(fsi_passes=fsi_passes)
    summary_rows: list[dict[str, Any]] = []
    zone_rows: list[dict[str, Any]] = []
    fsi_pass_rows: list[dict[str, Any]] = []

    for task in tasks:
        cdir = study_root / "cases" / task.task_id
        meta_p = cdir / "task_meta.json"
        hist_p = cdir / "out" / f"{pms.NAME}.json"
        zones_p = cdir / "out" / "porosity_zones.json"
        fsi_p = cdir / "out" / "fsi_geometry_audit.json"
        urans_p = cdir / "out" / "urans_v2_report.json"

        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        hlist = json.loads(hist_p.read_text(encoding="utf-8")) if hist_p.is_file() else []
        row_h = hlist[-1] if hlist else None
        zdata = json.loads(zones_p.read_text(encoding="utf-8")) if zones_p.is_file() else {}
        zsum = zdata.get("summary", {})
        zbands = zdata.get("bands", [])
        faudit = json.loads(fsi_p.read_text(encoding="utf-8")) if fsi_p.is_file() else {}
        urep = json.loads(urans_p.read_text(encoding="utf-8")) if urans_p.is_file() else {}
        utot = urep.get("totals", {})

        rec: dict[str, Any] = {
            "index": task.index,
            "task_id": task.task_id,
            "group": task.group,
            "porosity_key": task.porosity_key,
            "canopy_model": task.canopy_model,
            "target_cfm": task.target_cfm,
            "c_eff_30ms": task.c_eff_30ms,
            "angle_deg": task.angle_deg,
            "fixed_shape": task.fixed_shape,
            "is_urans": task.is_urans,
            "status": meta.get("status", "missing"),
            "rc": meta.get("rc"),
            "retry_used": meta.get("retry_used", False),
            "elapsed_s": meta.get("elapsed_s"),
            "completed_passes": len(hlist) if hlist else 0,
            "cells": row_h.get("cells") if row_h else None,
            "dp_d0": row_h.get("ratio_seen", row_h.get("ratio", row_h.get("dp_d0"))) if row_h else None,
            "cx": row_h.get("cx") if row_h else None,
            "cy": row_h.get("cy") if row_h else None,
            "mz": row_h.get("mz") if row_h else None,
            "cord_cx": row_h.get("cord_cx") if row_h else None,
            "cord_cy": row_h.get("cord_cy") if row_h else None,
            "cord_mz": row_h.get("cord_mz") if row_h else None,
            "dcp": row_h.get("dcp") if row_h else None,
            "fsi_2nd_half_cx": faudit.get("second_half_cx_mean"),
            "fsi_2nd_half_mz": faudit.get("second_half_mz_mean"),
            "fsi_2nd_half_mz_std": faudit.get("second_half_mz_std"),
            "fsi_2nd_half_dp_d0": faudit.get("second_half_dp_d0_mean"),
            "fsi_any_self_intersection": faudit.get("any_self_intersection"),
            "fsi_max_intersection_mm": faudit.get("max_intersection_length_mm"),
            "fsi_max_slack_cords": faudit.get("max_slack_cords"),
            "urans_steps": urep.get("steps"),
            "urans_mean_dt_us": urep.get("mean_dt_us"),
            "urans_max_courant": urep.get("max_logged_Courant"),
            "urans_cx_total": utot.get("urans_cx_total"),
            "urans_cx_std": utot.get("urans_cx_std"),
            "urans_cy_total_native": utot.get("urans_cy_total_native"),
            "urans_mz_total": utot.get("urans_mz_total"),
            "urans_mz_std": utot.get("urans_mz_std"),
            "mz_windward": zsum.get("mz_windward"),
            "mz_leeward": zsum.get("mz_leeward"),
            "mz_windward_rim": zsum.get("mz_windward_rim"),
            "mz_leeward_rim": zsum.get("mz_leeward_rim"),
            "cp_in_mean": zsum.get("cp_in_mean"),
            "cp_out_mean": zsum.get("cp_out_mean"),
            "cp_out_windward_rim": zsum.get("cp_out_windward_rim"),
            "cp_out_leeward_rim": zsum.get("cp_out_leeward_rim"),
            "dcp_windward_rim": zsum.get("dcp_windward_rim"),
            "dcp_leeward_rim": zsum.get("dcp_leeward_rim"),
            "paired_area_fraction": zsum.get("paired_area_fraction"),
            "fabric_mean_Un_ms": meta.get("fabric_mean_Un_ms"),
            "fabric_flux_m3s": meta.get("fabric_flux_m3s"),
            "yplus_mean": meta.get("yplus_mean"),
            "tail500_cx_range": meta.get("tail500_cx_range"),
            "tail500_mz_range": meta.get("tail500_mz_range"),
        }
        summary_rows.append(rec)

        for b in zbands:
            zone_rows.append({
                "index": task.index,
                "task_id": task.task_id,
                "group": task.group,
                "porosity_key": task.porosity_key,
                "target_cfm": task.target_cfm,
                "angle_deg": task.angle_deg,
                **b,
            })

        for pr in faudit.get("passes", []):
            fsi_pass_rows.append({
                "index": task.index,
                "task_id": task.task_id,
                "porosity_key": task.porosity_key,
                "target_cfm": task.target_cfm,
                "angle_deg": task.angle_deg,
                **pr,
            })

    if summary_rows:
        with (study_root / "porosity_v2_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

    if zone_rows:
        with (study_root / "porosity_v2_zones_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(zone_rows[0].keys()))
            w.writeheader()
            w.writerows(zone_rows)

    if fsi_pass_rows:
        fcols = list(dict.fromkeys(k for r in fsi_pass_rows for k in r.keys()))
        with (study_root / "porosity_v2_fsi_passes.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fcols)
            w.writeheader()
            w.writerows(fsi_pass_rows)

    payload = {
        "created_utc": pms.utc_now(),
        "study_root": str(study_root),
        "n_tasks": len(summary_rows),
        "n_ok": sum(1 for r in summary_rows if r["status"] == "ok"),
        "cases": summary_rows,
    }
    pms.atomic_write_json(study_root / "porosity_v2_summary.json", payload)

    def fmt(v: Any, spec: str = ".4f") -> str:
        return "-" if v is None else format(float(v), spec)

    md = [
        "# Porosity v2 Summary (Zonal Mechanism, Coupled FSI, Unsteady URANS)",
        "",
        f"- Generated UTC: `{payload['created_utc']}`",
        f"- Completed OK: **{payload['n_ok']} / {payload['n_tasks']}**",
        "",
        "## All 11 Cases",
        "",
        "| # | Task | Group | CFM | alpha | Status | c_x | m_z | FSI 2nd-half m_z | URANS m_z (std) | m_z_wind_rim | dCp_wind_rim | Intersect mm |",
        "|---:|---|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in summary_rows:
        u_mz = "-" if r["urans_mz_total"] is None else f"{r['urans_mz_total']:+.4f} ({r['urans_mz_std']:.4f})"
        md.append(
            f"| {r['index']} | `{r['task_id']}` | `{r['group']}` | {fmt(r['target_cfm'], '.1f')} | {r['angle_deg']} | "
            f"`{r['status']}` | {fmt(r['cx'], '.4f')} | {fmt(r['mz'], '+.4f')} | {fmt(r['fsi_2nd_half_mz'], '+.4f')} | "
            f"{u_mz} | {fmt(r['mz_windward_rim'], '+.4f')} | {fmt(r['dcp_windward_rim'], '+.3f')} | "
            f"{fmt(r['fsi_max_intersection_mm'], '.2f')} |"
        )
    (study_root / "porosity_v2_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


def want_file_v2(
    rel_posix: str,
    name: str,
    *,
    include_zonal_vtp: bool,
    include_all_vtp: bool,
    zonal_task_ids: set[str],
) -> bool:
    low = name.lower()
    if any(low.endswith(ext) for ext in pms.SKIP_EXTS):
        return False
    if name.endswith(".НЕСОШЁЛСЯ"):
        return True
    _, ext = os.path.splitext(name)
    if ext.lower() in pms.KEEP_EXTS:
        return True
    if name in pms.KEEP_NAMES or name.startswith("log.") or (name.startswith("boundary.") and name.endswith("Split")):
        return True
    if "/system/" in rel_posix or "/out/." in rel_posix:
        return True
    if "/postProcessing/forces" in rel_posix or "/postProcessing/yPlus" in rel_posix or "/postProcessing/cords" in rel_posix:
        return True
    if "/postProcessing/surfacePressure/" in rel_posix and name in {"master.vtp", "slave.vtp"}:
        if include_all_vtp:
            return True
        if include_zonal_vtp and any(f"/cases/{tid}/" in rel_posix for tid in zonal_task_ids):
            return True
    return False


def build_v2_archive(
    repo: Path,
    study_root: Path,
    job_id: str,
    tag: str,
    *,
    limit_bytes: int = pms.DEFAULT_LIMIT_BYTES,
    part_bytes: int = pms.DEFAULT_PART_BYTES,
    include_zonal_vtp: bool = True,
    include_all_vtp: bool = False,
    fsi_passes: int = DEFAULT_FSI_PASSES,
) -> list[Path]:
    """Collect summaries, sacct, CHAIN_STATUS, and pack mail-ready outer .zip <= 32 MB."""
    collect_v2_study(study_root, fsi_passes=fsi_passes)
    state_dir = study_root / ".state"
    zonal_ids = {t.task_id for t in build_v2_tasks(fsi_passes=fsi_passes) if t.pack_vtp_default}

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
                and d not in {".pack.lock", ".setup.lock", "cut", "sets"}
            )
            cur_p = Path(cur)
            for fn in sorted(fnames):
                fp = cur_p / fn
                if fp.is_symlink() or not fp.is_file():
                    continue
                rel = fp.relative_to(repo).as_posix()
                if want_file_v2(
                    rel,
                    fn,
                    include_zonal_vtp=include_zonal_vtp,
                    include_all_vtp=include_all_vtp,
                    zonal_task_ids=zonal_ids,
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
                f"  [{int(row.get('task_id', -1)):02d}] {row.get('label', '?'):<18} "
                f"group={str(row.get('group', '?')):<6} status={st:<16} rc={row.get('rc', '?')} "
                f"retry={int(bool(row.get('retry_used')))} elapsed={row.get('elapsed_s', '?')}s "
                f"host={row.get('host', '?')} cores={row.get('cores', '?')}"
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
            f"include_zonal_vtp={int(include_zonal_vtp)}\ninclude_all_vtp={int(include_all_vtp)}\n"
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


def finalize_v2_and_maybe_pack(
    repo: Path,
    study_root: Path,
    job_id: str,
    task_id: int,
    expected_tasks: int,
    done_record: dict[str, Any],
    *,
    limit_bytes: int = pms.DEFAULT_LIMIT_BYTES,
    part_bytes: int = pms.DEFAULT_PART_BYTES,
    include_zonal_vtp: bool = True,
    include_all_vtp: bool = False,
    fsi_passes: int = DEFAULT_FSI_PASSES,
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
        paths = build_v2_archive(
            repo,
            study_root,
            job_id,
            tag,
            limit_bytes=limit_bytes,
            part_bytes=part_bytes,
            include_zonal_vtp=include_zonal_vtp,
            include_all_vtp=include_all_vtp,
            fsi_passes=fsi_passes,
        )
        pms.atomic_write_json(marker, {"packed_utc": pms.utc_now(), "trigger_task": task_id, "reason": reason})
        return paths
    finally:
        pms.release_mkdir_lock(lock_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Porosity v2 study: zonal mechanism, coupled FSI, and unsteady URANS")
    ap.add_argument("--repo", default=str(HERE.parent), help="Repository root directory")
    ap.add_argument("--python", default=sys.executable, help="Python interpreter for cs.py")
    ap.add_argument("--job-id", default=os.environ.get("SLURM_ARRAY_JOB_ID", "local"), help="Slurm array job ID")
    ap.add_argument("--task-id", type=int, default=None, help="Task index 0..10 (defaults to SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--expected-tasks", type=int, default=None, help="Total expected tasks (defaults to 11)")
    ap.add_argument("--ref-8928", default=None, help="Optional path to 8928 (or seed_a00.npy) reference shape")
    ap.add_argument("--mesh-factor", type=float, default=float(os.environ.get("PORV2_MESH_FACTOR", str(DEFAULT_MESH_FACTOR))))
    ap.add_argument("--iters", type=int, default=int(os.environ.get("PORV2_ITERS", str(DEFAULT_ITERS))))
    ap.add_argument("--fsi-passes", type=int, default=int(os.environ.get("PORV2_FSI_PASSES", str(DEFAULT_FSI_PASSES))))
    ap.add_argument("--urans-duration", type=float, default=float(os.environ.get("PORV2_URANS_DURATION", str(DEFAULT_URANS_DURATION))))
    ap.add_argument("--urans-max-co", type=float, default=float(os.environ.get("PORV2_URANS_MAX_CO", str(DEFAULT_URANS_MAX_CO))))
    ap.add_argument("--urans-max-dt", type=float, default=float(os.environ.get("PORV2_URANS_MAX_DT", str(DEFAULT_URANS_MAX_DT))))
    ap.add_argument("--urans-outer", type=int, default=int(os.environ.get("PORV2_URANS_OUTER", str(DEFAULT_URANS_OUTER))))
    ap.add_argument("--urans-non-ortho", type=int, default=int(os.environ.get("PORV2_URANS_NON_ORTHO", str(DEFAULT_URANS_NON_ORTHO))))
    ap.add_argument("--urans-fabric-relax", type=float, default=float(os.environ.get("PORV2_URANS_FABRIC_RELAX", str(DEFAULT_URANS_FABRIC_RELAX))))
    ap.add_argument("--urans-write-div", type=int, default=int(os.environ.get("PORV2_URANS_WRITE_DIV", "8")))
    ap.add_argument("--no-retry", action="store_true", help="Disable automatic retry on porous CFD failure")
    ap.add_argument("--list", action="store_true", help="Print the 11-task matrix and exit")
    ap.add_argument("--dry-run", action="store_true", help="Prepare setup and print exact cs.py command without running CFD")
    ap.add_argument("--collect-only", action="store_true", help="Aggregate summary tables without packing")
    ap.add_argument("--pack-only", action="store_true", help="Aggregate and build mail-ready archive for --job-id")
    ap.add_argument("--no-zonal-vtp", action="store_true", default=(os.environ.get("PACK_INCLUDE_ZONAL_VTP", "1") == "0"))
    ap.add_argument("--include-all-vtp", action="store_true", default=(os.environ.get("PACK_INCLUDE_ALL_VTP", "0") == "1"))
    ap.add_argument("--limit-bytes", type=int, default=pms.DEFAULT_LIMIT_BYTES)
    ap.add_argument("--part-bytes", type=int, default=pms.DEFAULT_PART_BYTES)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo = Path(args.repo).resolve()
    tasks = build_v2_tasks(
        fsi_passes=args.fsi_passes,
        urans_non_ortho=args.urans_non_ortho,
        urans_fabric_relax=args.urans_fabric_relax,
    )

    if args.list:
        print(f"Porosity v2 campaign ({len(tasks)} tasks):")
        for t in tasks:
            mode = f"URANS {args.urans_duration:g}s" if t.is_urans else (
                f"FSI {t.passes}p x {args.iters}it" if not t.fixed_shape else f"fixed {args.iters}it"
            )
            print(
                f"  [{t.index:02d}] {t.task_id:<16} group={t.group:<5} CFM={t.target_cfm:6.1f} "
                f"alpha={t.angle_deg:2d} deg | {mode:<16} | {t.purpose}"
            )
        return 0

    study_root = repo / "run" / STUDY_DIR_NAME / str(args.job_id)

    if args.collect_only:
        res = collect_v2_study(study_root, fsi_passes=args.fsi_passes)
        print(f"Collected {res['n_ok']}/{res['n_tasks']} OK cases in {study_root}", flush=True)
        return 0

    if args.pack_only:
        build_v2_archive(
            repo,
            study_root,
            str(args.job_id),
            f"{TAG_PREFIX}_{args.job_id}",
            limit_bytes=args.limit_bytes,
            part_bytes=args.part_bytes,
            include_zonal_vtp=(not args.no_zonal_vtp),
            include_all_vtp=args.include_all_vtp,
            fsi_passes=args.fsi_passes,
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
    meta = run_v2_task(
        repo,
        study_root,
        task,
        python_exe=args.python,
        ref_8928=args.ref_8928,
        mesh_factor=args.mesh_factor,
        iters=args.iters,
        fsi_passes=args.fsi_passes,
        urans_duration=args.urans_duration,
        urans_max_co=args.urans_max_co,
        urans_max_dt=args.urans_max_dt,
        urans_outer=args.urans_outer,
        urans_non_ortho=args.urans_non_ortho,
        urans_fabric_relax=args.urans_fabric_relax,
        urans_write_div=args.urans_write_div,
        retry_on_blowup=(not args.no_retry),
        dry_run=args.dry_run,
        term_flag=term_flag,
    )

    if not args.dry_run:
        finalize_v2_and_maybe_pack(
            repo,
            study_root,
            str(args.job_id),
            task_id,
            expected_tasks,
            meta,
            limit_bytes=args.limit_bytes,
            part_bytes=args.part_bytes,
            include_zonal_vtp=(not args.no_zonal_vtp),
            include_all_vtp=args.include_all_vtp,
            fsi_passes=args.fsi_passes,
        )
    return 0 if meta["rc"] == 0 else int(meta["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
