#!/usr/bin/env python3
"""Diagnostic cluster campaign testing Nosarev (1976, Fig. 12) structural & rig effects.

Single-sbatch 8-task Slurm array (`--array=0-7%3`, <= 3 nodes x 72 cores = 216 cores max,
~25 minutes total wall time on compute1). All 8 tasks run at alpha = 30 deg, V = 30 m/s,
Rysev 56011P fabric (274 CFM, D=33.2, Cw=28.65), fixed 8928 canopy shape, mesh_factor=1.25,
2400 SIMPLEC iterations:

  0. base_p274_a30   : Homogeneous 274 CFM control (exact reference)
  1. ribs_25mm       : 24 impermeable radial reinforcement tapes (25 mm wide)
  2. ribs_rim_ring   : 24 ribs (25 mm) + impermeable skirt hem (50 mm) + metal pole ring (Ø120 mm)
  3. rim_wide_150mm  : Wide impermeable skirt band (150 mm) only (Scher & Gale sensitivity)
  4. fab_tan_015     : Homogeneous 274 CFM + 15% blowing-side tangential carry-over (Taylor-Batchelor)
  5. fab_tan_050     : Homogeneous 274 CFM + 50% blowing-side tangential carry-over (upper bound)
  6. sting_55mm      : Homogeneous 274 CFM + TsAGI Ø55 mm longitudinal support tube + Ø120 mm pole ring
  7. combined_rig    : Full TsAGI model: 24 ribs (25 mm) + rim (50 mm) + Ø120 mm ring + Ø55 mm sting + fab_tan=0.15

Automatically aggregates nosarev_diagnostics_summary.{csv,json,md} and
nosarev_diagnostics_zones.csv and builds mail-ready archive(s) (<= 32 MB each with
SHA256SUMS*.txt inside) in transfer_nosarev_diag_<JOBID>/ via atomic POSIX mkdir lock.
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

STUDY_DIR_NAME = "nosarev_diagnostics"
TAG_PREFIX = "nosarev_diag"
TARGET_ANGLE_DEG = 30
DEFAULT_MESH_FACTOR = 1.25
DEFAULT_ITERS = pms.DEFAULT_ITERS  # 2400 (multiple of lcm(8,25)=200)
DEFAULT_RELAX = 0.5
DEFAULT_NON_ORTHO = 2
DEFAULT_FABRIC_RELAX = 0.1

# Nosarev (1976, Fig. 12, W_mean = 750 l/(m2*s) at 50 Pa, alpha = 30 deg)
NOSAREV_FIG12_A30 = {
    "cx": 0.555,
    "cy_abs": 0.354,
    "mz": 0.026,
}


@dataclass(frozen=True)
class DiagTask:
    index: int
    task_id: str
    porosity_key: str
    D: float
    Cw: float
    target_cfm: float
    angle_deg: int
    ribs_mm: float
    rim_band_mm: float
    rim_tau_min: float | None
    pole_ring_mm: float
    sting_mm: float
    fabric_tan: float
    purpose: str


def build_diag_tasks() -> list[DiagTask]:
    """Return the fixed 8-task Nosarev structural & rig diagnostic matrix (0..7)."""
    lv = {x.key: x for x in pms.build_porosity_levels()}["p274_56011p"]
    assert lv.D is not None and lv.Cw is not None

    specs: list[tuple[str, float, float, float | None, float, float, float, str]] = [
        ("base_p274_a30", 0.0, 0.0, None, 0.0, 0.0, 0.0,
         "Homogeneous 274 CFM (56011P) baseline control at 30 deg"),
        ("ribs_25mm", 25.0, 0.0, None, 0.0, 0.0, 0.0,
         "24 impermeable radial reinforcement tapes + lock seams (25 mm wide)"),
        ("ribs_rim_ring", 25.0, 50.0, None, 120.0, 0.0, 0.0,
         "Realistic sewn canopy skeleton: 24 ribs (25 mm) + skirt hem (50 mm) + pole ring (120 mm)"),
        ("rim_wide_150mm", 0.0, 150.0, None, 0.0, 0.0, 0.0,
         "Wide impermeable skirt band (150 mm) only (Scher & Gale sensitivity upper bound)"),
        ("fab_tan_015", 0.0, 0.0, None, 0.0, 0.0, 0.15,
         "Blowing-side tangential velocity carry-over 15% (Taylor-Batchelor D_theta ~ 0.12-0.15)"),
        ("fab_tan_050", 0.0, 0.0, None, 0.0, 0.0, 0.50,
         "Blowing-side tangential velocity carry-over 50% (strong sensitivity bound)"),
        ("sting_55mm", 0.0, 0.0, None, 120.0, 55.0, 0.0,
         "TsAGI longitudinal support tube (Ø55 mm) + metal pole ring (Ø120 mm)"),
        ("combined_rig", 25.0, 50.0, None, 120.0, 55.0, 0.15,
         "Full TsAGI model: 24 ribs (25 mm) + rim (50 mm) + Ø120 mm ring + Ø55 mm sting + fab_tan=0.15"),
    ]

    return [
        DiagTask(
            index=i,
            task_id=tid,
            porosity_key=lv.key,
            D=lv.D,
            Cw=lv.Cw,
            target_cfm=lv.target_cfm,
            angle_deg=TARGET_ANGLE_DEG,
            ribs_mm=ribs,
            rim_band_mm=rim,
            rim_tau_min=rtau,
            pole_ring_mm=ring,
            sting_mm=sting,
            fabric_tan=ftan,
            purpose=purp,
        )
        for i, (tid, ribs, rim, rtau, ring, sting, ftan, purp) in enumerate(specs)
    ]


def ensure_diag_setup(
    study_root: Path,
    repo: Path,
    *,
    ref_8928: str | None,
    mesh_factor: float,
    iters: int,
) -> dict[str, Any]:
    """Create shared rotated seed_a30.npy once under an atomic mkdir lock."""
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

        rotated = MeanAxisConstraint(mesh, float(TARGET_ANGLE_DEG)).align_initial(mesh.position)
        rotated = rotated - rotated[mesh.confluence[0]]
        seed_name = f"seed_a{TARGET_ANGLE_DEG:02d}.npy"
        seed_path = setup_dir / seed_name
        np.save(seed_path, rotated)

        manifest = {
            "study": "nosarev_structural_and_rig_diagnostics",
            "created_utc": pms.utc_now(),
            "D0": pms.D0,
            "S0": pms.S0,
            "V": pms.SPEED,
            "rho": pms.RHO,
            "nu": pms.NU,
            "angle_deg": TARGET_ANGLE_DEG,
            "mesh_factor": mesh_factor,
            "iters": iters,
            "geometry_provenance": prov,
            "reference_a00_sha256": pms.sha256_file(ref_a00_path),
            "seed_file": seed_name,
            "seed_sha256": pms.sha256_file(seed_path),
            "tasks": [asdict(t) for t in build_diag_tasks()],
        }
        pms.atomic_write_json(manifest_path, manifest)
        return manifest
    finally:
        pms.release_mkdir_lock(lock_dir)


def build_diag_cs_command(
    repo: Path,
    python_exe: str,
    task: DiagTask,
    seed_path: Path,
    *,
    mesh_factor: float = DEFAULT_MESH_FACTOR,
    iters: int = DEFAULT_ITERS,
    relax: float = DEFAULT_RELAX,
    non_ortho: int = DEFAULT_NON_ORTHO,
    fabric_relax: float = DEFAULT_FABRIC_RELAX,
) -> list[str]:
    """Construct exact cs.py CLI for a Nosarev structural/rig diagnostic task."""
    iters_valid = pms.validate_iters(iters)
    uses_features = (
        task.ribs_mm > 0.0
        or task.rim_band_mm > 0.0
        or task.rim_tau_min is not None
        or task.pole_ring_mm > 0.0
        or task.sting_mm > 0.0
    )
    patches = "nos6,cords,validation_flags,canopy_features" if uses_features else "nos6,cords,validation_flags"

    cmd = [
        python_exe,
        "-B",
        "-u",
        str(repo / "coupled" / "cs.py"),
        pms.NAME,
        "0",
        "0",
        str(iters_valid),
        "1",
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
        f"--relax={relax:g}",
        f"--non-ortho={int(non_ortho)}",
        f"--turbulence-length={pms.TURBULENCE_LENGTH:g}",
        "--fixed-shape",
        "--write-yplus",
        "--write-checkmesh",
        f"--fabric={task.D:.6g},{task.Cw:.6g}",
        f"--fabric-relax={fabric_relax:g}",
    ]
    if task.fabric_tan > 0.0:
        cmd.append(f"--fabric-tan={task.fabric_tan:g}")
    if task.ribs_mm > 0.0:
        cmd.append(f"--ribs-mm={task.ribs_mm:g}")
    if task.rim_band_mm > 0.0:
        cmd.append(f"--rim-band-mm={task.rim_band_mm:g}")
    if task.rim_tau_min is not None:
        cmd.append(f"--rim-tau-min={task.rim_tau_min:g}")
    if task.pole_ring_mm > 0.0:
        cmd.append(f"--pole-ring-mm={task.pole_ring_mm:g}")
    if task.sting_mm > 0.0:
        cmd.append(f"--sting-mm={task.sting_mm:g}")
    return cmd


def parse_features_log(log_path: Path) -> dict[str, Any]:
    """Extract canopyFeatures blocked area stats from log.simpleFoam."""
    out: dict[str, Any] = {
        "blocked_area_m2": None,
        "total_canopy_area_m2": None,
        "blocked_area_pct": None,
        "fully_blocked_faces": None,
    }
    if not log_path.is_file():
        return out
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    hits = re.findall(
        r"canopyFeatures:\s+blockedArea\s+([-+0-9.eE]+)\s+/\s+totalArea\s+([-+0-9.eE]+)\s+"
        r"\(([-+0-9.eE]+)%\)\s+fullyBlockedFaces\s+(\d+)",
        txt,
    )
    if hits:
        ba, ta, pct, nf = hits[-1]
        out["blocked_area_m2"] = float(ba)
        out["total_canopy_area_m2"] = float(ta)
        out["blocked_area_pct"] = float(pct)
        out["fully_blocked_faces"] = int(nf)
    return out


def run_diag_task(
    repo: Path,
    study_root: Path,
    task: DiagTask,
    *,
    python_exe: str,
    ref_8928: str | None,
    mesh_factor: float,
    iters: int,
    relax: float,
    non_ortho: int,
    fabric_relax: float,
    retry_on_blowup: bool,
    dry_run: bool,
    term_flag: dict[str, bool],
) -> dict[str, Any]:
    t0 = time.monotonic()
    iters = pms.validate_iters(iters)
    manifest = ensure_diag_setup(
        study_root,
        repo,
        ref_8928=ref_8928,
        mesh_factor=mesh_factor,
        iters=iters,
    )
    seed_path = study_root / "setup" / manifest["seed_file"]
    case_dir = study_root / "cases" / task.task_id
    case_dir.mkdir(parents=True, exist_ok=True)

    cmd = build_diag_cs_command(
        repo,
        python_exe,
        task,
        seed_path,
        mesh_factor=mesh_factor,
        iters=iters,
        relax=relax,
        non_ortho=non_ortho,
        fabric_relax=fabric_relax,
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
        f"[START] task[{task.index:02d}] {task.task_id} | ribs={task.ribs_mm:g}mm rim={task.rim_band_mm:g}mm "
        f"ring={task.pole_ring_mm:g}mm sting={task.sting_mm:g}mm tan={task.fabric_tan:g} | mesh={mesh_factor:g} iters={iters}",
        flush=True,
    )
    rc = pms.run_child_with_sigterm(cmd, cwd=case_dir, env=env, log_path=case_dir / "driver.log", term_flag=term_flag)

    retry_used = False
    relax_used = relax
    frel_used = fabric_relax

    if rc != 0 and not term_flag["triggered"] and retry_on_blowup:
        sf_log = case_dir / "case" / "log.simpleFoam"
        if pms.simplefoam_ended_cleanly(sf_log):
            print(f"[NO-RETRY] {task.task_id} exited rc={rc} AFTER clean solver End.", flush=True)
        else:
            for attempt_idx, (cand_rel, cand_frel) in enumerate(((0.40, 0.05), (0.35, 0.02)), start=1):
                if rc == 0 or term_flag["triggered"]:
                    break
                if cand_rel >= relax_used and cand_frel >= frel_used:
                    continue
                retry_used = True
                relax_used = cand_rel
                frel_used = cand_frel
                print(
                    f"[RETRY {attempt_idx}] {task.task_id} exited rc={rc}; retrying with "
                    f"relax={relax_used:g} fabric_relax={frel_used:g}",
                    flush=True,
                )
                drv = case_dir / "driver.log"
                if drv.is_file():
                    shutil.copy2(drv, case_dir / f"driver.log.attempt{attempt_idx}")
                if sf_log.is_file():
                    shutil.copy2(sf_log, case_dir / f"log.simpleFoam.attempt{attempt_idx}")
                for sd in ("case", "fields", "out"):
                    sp = case_dir / sd
                    if sp.exists():
                        shutil.rmtree(sp, ignore_errors=True)
                cmd_retry = build_diag_cs_command(
                    repo,
                    python_exe,
                    task,
                    seed_path,
                    mesh_factor=mesh_factor,
                    iters=iters,
                    relax=relax_used,
                    non_ortho=non_ortho,
                    fabric_relax=frel_used,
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
            sf_log = case_dir / "case" / "log.simpleFoam"
            diag_extra.update(pms.parse_fabric_log(sf_log))
            diag_extra.update(parse_features_log(sf_log))
            diag_extra.update(pms.parse_checkmesh_log(case_dir / "case" / "log.checkMesh"))
            diag_extra.update(pms.parse_tail_forces(case_dir, last_row))
            try:
                zsum, zbands = pms.analyze_canopy_zones(case_dir, last_row)
                pms.atomic_write_json(
                    case_dir / "out" / "porosity_zones.json",
                    {"task": asdict(task), "summary": zsum, "bands": zbands},
                )
                with (case_dir / "out" / "porosity_zones.csv").open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(zbands[0].keys()))
                    w.writeheader()
                    w.writerows(zbands)
                diag_extra["zones_ok"] = True
            except Exception as exc:
                diag_extra["zones_ok"] = False
                diag_extra["zones_error"] = str(exc)

    meta = {
        "task_id": task.index,
        "label": task.task_id,
        "status": status,
        "rc": int(rc),
        "retry_used": retry_used,
        "relax": relax_used,
        "non_ortho": non_ortho,
        "fabric_relax": frel_used,
        "mesh_factor": mesh_factor,
        "iters": iters,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "finished_utc": pms.utc_now(),
        "host": socket.gethostname(),
        "cores": int(os.environ.get("SLURM_NTASKS", "1")),
        "task": asdict(task),
        **diag_extra,
    }
    pms.atomic_write_json(case_dir / "task_meta.json", meta)
    print(f"[END] task[{task.index:02d}] {task.task_id} status={status} rc={rc} elapsed={meta['elapsed_s']:.1f}s", flush=True)
    return meta


def collect_diag_study(study_root: Path) -> dict[str, Any]:
    """Aggregate all 8 diagnostic tasks, computing deltas against base_p274_a30."""
    tasks = build_diag_tasks()
    rows: list[dict[str, Any]] = []
    zone_rows: list[dict[str, Any]] = []

    for task in tasks:
        case_dir = study_root / "cases" / task.task_id
        meta_p = case_dir / "task_meta.json"
        hist_p = case_dir / "out" / f"{pms.NAME}.json"
        zone_p = case_dir / "out" / "porosity_zones.json"

        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        hrows = json.loads(hist_p.read_text(encoding="utf-8")) if hist_p.is_file() else []
        last = hrows[-1] if hrows else {}
        zdata = json.loads(zone_p.read_text(encoding="utf-8")) if zone_p.is_file() else {}
        zsum = zdata.get("summary", {})

        for band in zdata.get("bands", []):
            zone_rows.append({"index": task.index, "task_id": task.task_id, **band})

        rec: dict[str, Any] = {
            "index": task.index,
            "task_id": task.task_id,
            "ribs_mm": task.ribs_mm,
            "rim_band_mm": task.rim_band_mm,
            "pole_ring_mm": task.pole_ring_mm,
            "sting_mm": task.sting_mm,
            "fabric_tan": task.fabric_tan,
            "status": meta.get("status", "missing"),
            "rc": meta.get("rc"),
            "retry_used": meta.get("retry_used"),
            "elapsed_s": meta.get("elapsed_s"),
            "cells": last.get("cells"),
            "cx": last.get("cx"),
            "cy": last.get("cy"),
            "mz": last.get("mz"),
            "cord_cx": last.get("cord_cx"),
            "cord_mz": last.get("cord_mz"),
            "dcp": last.get("dcp"),
            "blocked_area_m2": meta.get("blocked_area_m2"),
            "blocked_area_pct": meta.get("blocked_area_pct"),
            "fabric_mean_Un_ms": meta.get("fabric_mean_Un_ms"),
            "fabric_flux_m3s": meta.get("fabric_flux_m3s"),
            "mz_windward": zsum.get("mz_windward"),
            "mz_leeward": zsum.get("mz_leeward"),
            "mz_windward_rim": zsum.get("mz_windward_rim"),
            "mz_leeward_rim": zsum.get("mz_leeward_rim"),
            "cp_in_windward_rim": zsum.get("cp_in_windward_rim"),
            "cp_out_windward_rim": zsum.get("cp_out_windward_rim"),
            "dcp_windward_rim": zsum.get("dcp_windward_rim"),
            "paired_area_fraction": zsum.get("paired_area_fraction"),
            "yplus_mean": meta.get("yplus_mean"),
            "tail500_cx_range": meta.get("tail500_cx_range"),
            "tail500_mz_range": meta.get("tail500_mz_range"),
            "delta_cx_vs_base": None,
            "delta_cy_vs_base": None,
            "delta_mz_vs_base": None,
        }
        rows.append(rec)

    base_row = next((r for r in rows if r["task_id"] == "base_p274_a30" and r["status"] == "ok"), None)
    if base_row and base_row["cx"] is not None and base_row["mz"] is not None:
        for r in rows:
            if r["status"] == "ok" and r["cx"] is not None and r["mz"] is not None:
                r["delta_cx_vs_base"] = float(r["cx"]) - float(base_row["cx"])
                r["delta_cy_vs_base"] = float(r["cy"]) - float(base_row["cy"])
                r["delta_mz_vs_base"] = float(r["mz"]) - float(base_row["mz"])

    study_root.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with (study_root / "nosarev_diagnostics_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    if zone_rows:
        with (study_root / "nosarev_diagnostics_zones.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(zone_rows[0].keys()))
            w.writeheader()
            w.writerows(zone_rows)

    summary_obj = {
        "generated_utc": pms.utc_now(),
        "study_root": str(study_root),
        "n_tasks": len(rows),
        "n_ok": sum(1 for r in rows if r["status"] == "ok"),
        "nosarev_fig12_a30": NOSAREV_FIG12_A30,
        "cases": rows,
    }
    pms.atomic_write_json(study_root / "nosarev_diagnostics_summary.json", summary_obj)

    def _f(v: Any, fmt: str = ".4f") -> str:
        return "-" if v is None else format(float(v), fmt)

    md = [
        "# Nosarev (1976, Fig. 12) Structural & Rig Diagnostics Summary",
        "",
        f"- Generated UTC: `{summary_obj['generated_utc']}`",
        f"- Completed OK: **{summary_obj['n_ok']} / {summary_obj['n_tasks']}**",
        f"- Nosarev Fig. 12 reference (`alpha = 30 deg`, `W = 750`): "
        f"`c_x = {NOSAREV_FIG12_A30['cx']:.3f}`, `|c_y| = {NOSAREV_FIG12_A30['cy_abs']:.3f}`, "
        f"`m_z = {NOSAREV_FIG12_A30['mz']:+.3f}`",
        "",
        "| # | Task | Blocked % | c_x (Δ vs base) | |c_y| | m_z (Δ vs base) | m_z_wind_rim | Cp_out_w_rim | Un, m/s | Status |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        cx_s = f"{_f(r['cx'])} ({_f(r['delta_cx_vs_base'], '+.4f')})" if r["delta_cx_vs_base"] is not None else _f(r["cx"])
        mz_s = f"{_f(r['mz'], '+.4f')} ({_f(r['delta_mz_vs_base'], '+.4f')})" if r["delta_mz_vs_base"] is not None else _f(r["mz"], "+.4f")
        md.append(
            f"| {r['index']} | `{r['task_id']}` | {_f(r['blocked_area_pct'], '.1f')} | {cx_s} | "
            f"{_f(abs(r['cy']) if r['cy'] is not None else None)} | {mz_s} | "
            f"{_f(r['mz_windward_rim'], '+.4f')} | {_f(r['cp_out_windward_rim'], '+.3f')} | "
            f"{_f(r['fabric_mean_Un_ms'], '.2f')} | `{r['status']}` |"
        )
    (study_root / "nosarev_diagnostics_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary_obj


def want_file_diag(rel_posix: str, name: str, *, include_vtp: bool) -> bool:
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
    if include_vtp and "/postProcessing/surfacePressure/" in rel_posix and name in {"master.vtp", "slave.vtp"}:
        return True
    return False


def build_diag_archive(
    repo: Path,
    study_root: Path,
    job_id: str,
    tag: str,
    *,
    limit_bytes: int = pms.DEFAULT_LIMIT_BYTES,
    part_bytes: int = pms.DEFAULT_PART_BYTES,
    include_vtp: bool = True,
) -> list[Path]:
    """Collect summaries, sacct, CHAIN_STATUS, and pack mail-ready outer .zip <= 32 MB."""
    collect_diag_study(study_root)
    state_dir = study_root / ".state"

    if shutil.which("sacct"):
        try:
            sp = subprocess.run(
                ["sacct", "-j", str(job_id), "--format=JobIDRaw,JobName%18,State%16,ExitCode,Elapsed,NNodes,NCPUS,NodeList%24"],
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
                if want_file_diag(rel, fn, include_vtp=include_vtp):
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
                f"status={st:<16} rc={row.get('rc', '?')} retry={int(bool(row.get('retry_used')))} "
                f"elapsed={row.get('elapsed_s', '?')}s host={row.get('host', '?')} cores={row.get('cores', '?')}"
            )
        status_path = stage / status_name
        status_path.write_text(
            "\n".join([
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
            ]) + "\n",
            encoding="utf-8",
        )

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
                    sfile = stage / f"SHA256SUMS_{tag}_part{idx:03d}.txt"
                    sfile.write_text(
                        f"{psha}  {pname}\n# Full archive ({inner_size} bytes, {n_parts} parts): {inner_sha}  {inner_name}\n",
                        encoding="utf-8",
                    )
                    zname = f"{tag}_mail_part{idx:03d}_of_{n_parts:03d}.zip"
                    with zipfile.ZipFile(tmp_out / zname, "w", compression=zipfile.ZIP_STORED) as zf:
                        zf.write(ppath, pname)
                        zf.write(sfile, sfile.name)
                    built_names.append(zname)

        out_dir = repo / f"transfer_{tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for stale in out_dir.glob(f"{tag}_mail*.zip"):
            stale.unlink(missing_ok=True)

        final_paths: list[Path] = []
        for zname in built_names:
            dst = out_dir / zname
            tmp_dst = out_dir / f".{zname}.tmp.{os.getpid()}"
            shutil.copy2(tmp_out / zname, tmp_dst)
            os.replace(tmp_dst, dst)
            with zipfile.ZipFile(dst, "r") as zf:
                if zf.testzip() is not None:
                    raise RuntimeError(f"Zip integrity check failed: {dst}")
            final_paths.append(dst)

        print(f"ARCHIVE_READY: {out_dir}", flush=True)
        for p in final_paths:
            print(f"  {p.name} ({p.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
        return final_paths
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def finalize_diag_and_maybe_pack(
    repo: Path,
    study_root: Path,
    job_id: str,
    task_id: int,
    expected_tasks: int,
    done_record: dict[str, Any],
    *,
    limit_bytes: int = pms.DEFAULT_LIMIT_BYTES,
    part_bytes: int = pms.DEFAULT_PART_BYTES,
    include_vtp: bool = True,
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
        paths = build_diag_archive(
            repo,
            study_root,
            job_id,
            tag,
            limit_bytes=limit_bytes,
            part_bytes=part_bytes,
            include_vtp=include_vtp,
        )
        pms.atomic_write_json(marker, {"packed_utc": pms.utc_now(), "trigger_task": task_id, "reason": reason})
        return paths
    finally:
        pms.release_mkdir_lock(lock_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Nosarev (1976, Fig. 12) structural & rig diagnostics")
    ap.add_argument("--repo", default=str(HERE.parent), help="Repository root directory")
    ap.add_argument("--python", default=sys.executable, help="Python interpreter for cs.py")
    ap.add_argument("--job-id", default=os.environ.get("SLURM_ARRAY_JOB_ID", "local"), help="Slurm array job ID")
    ap.add_argument("--task-id", type=int, default=None, help="Task index 0..7 (defaults to SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--expected-tasks", type=int, default=None, help="Total expected tasks (defaults to 8)")
    ap.add_argument("--ref-8928", default=None, help="Optional path to 8928 (or reference_a00.npy) shape")
    ap.add_argument("--mesh-factor", type=float, default=float(os.environ.get("NDIAG_MESH_FACTOR", str(DEFAULT_MESH_FACTOR))))
    ap.add_argument("--iters", type=int, default=int(os.environ.get("NDIAG_ITERS", str(DEFAULT_ITERS))))
    ap.add_argument("--relax", type=float, default=float(os.environ.get("NDIAG_RELAX", str(DEFAULT_RELAX))))
    ap.add_argument("--non-ortho", type=int, default=int(os.environ.get("NDIAG_NON_ORTHO", str(DEFAULT_NON_ORTHO))))
    ap.add_argument("--fabric-relax", type=float, default=float(os.environ.get("NDIAG_FABRIC_RELAX", str(DEFAULT_FABRIC_RELAX))))
    ap.add_argument("--no-retry", action="store_true", help="Disable automatic retry on CFD failure")
    ap.add_argument("--list", action="store_true", help="Print the 8-task matrix and exit")
    ap.add_argument("--dry-run", action="store_true", help="Prepare setup and print cs.py command without running CFD")
    ap.add_argument("--collect-only", action="store_true", help="Aggregate summary tables without packing")
    ap.add_argument("--pack-only", action="store_true", help="Aggregate and build mail-ready archive for --job-id")
    ap.add_argument("--no-vtp", action="store_true", default=(os.environ.get("PACK_INCLUDE_VTP", "1") == "0"))
    ap.add_argument("--limit-bytes", type=int, default=pms.DEFAULT_LIMIT_BYTES)
    ap.add_argument("--part-bytes", type=int, default=pms.DEFAULT_PART_BYTES)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo = Path(args.repo).resolve()
    tasks = build_diag_tasks()

    if args.list:
        print(f"Nosarev structural & rig diagnostics ({len(tasks)} tasks, alpha={TARGET_ANGLE_DEG} deg, 274 CFM):")
        for t in tasks:
            print(
                f"  [{t.index:02d}] {t.task_id:<16} ribs={t.ribs_mm:4.0f}mm rim={t.rim_band_mm:3.0f}mm "
                f"ring={t.pole_ring_mm:3.0f}mm sting={t.sting_mm:2.0f}mm tan={t.fabric_tan:4.2f} | {t.purpose}"
            )
        return 0

    study_root = repo / "run" / STUDY_DIR_NAME / str(args.job_id)

    if args.collect_only:
        res = collect_diag_study(study_root)
        print(f"Collected {res['n_ok']}/{res['n_tasks']} OK cases in {study_root}", flush=True)
        return 0

    if args.pack_only:
        build_diag_archive(
            repo,
            study_root,
            str(args.job_id),
            f"{TAG_PREFIX}_{args.job_id}",
            limit_bytes=args.limit_bytes,
            part_bytes=args.part_bytes,
            include_vtp=(not args.no_vtp),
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
    meta = run_diag_task(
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
        retry_on_blowup=(not args.no_retry),
        dry_run=args.dry_run,
        term_flag=term_flag,
    )

    if not args.dry_run:
        finalize_diag_and_maybe_pack(
            repo,
            study_root,
            str(args.job_id),
            task_id,
            expected_tasks,
            meta,
            limit_bytes=args.limit_bytes,
            part_bytes=args.part_bytes,
            include_vtp=(not args.no_vtp),
        )
    return 0 if meta["rc"] == 0 else int(meta["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
