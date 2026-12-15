#!/usr/bin/env python3
"""OpenFOAM FSI theory-testing & unsteady campaign for the 6 m2 closed circular canopy.

Single-sbatch 14-task Slurm array (`--array=0-13%3`, <= 3 nodes x 72 cores = 216 cores max):

  Group A (0..3, grad)  : Gradient schemes on skewed snappyHexMesh baffle cells (Cardiff 2016)
                          — cellLimited leastSquares 1 & cellLimited pointCellsLeastSquares 1
                          at impermeable 30/50 deg and permeable 56011P (274 CFM) 30 deg,
                          comparing directly against 9590 cellLimited Gauss linear 1 baselines.
  Group B (4..7, iqn)   : Quasi-Newton IQN-ILS (Degroote 2009 / Cardiff 2017) vs scalar Aitken
                          head-to-head FSI benchmarks (10 passes, --all-passes):
                            - Impermeable 49 deg bistable trim: Aitken control vs IQN-ILS
                            - Permeable 120 CFM at 30 deg: IQN-ILS (vs 9590 Aitken trajectory)
                            - Permeable 274 CFM (56011P) at 30 deg: coupled IQN-ILS FSI
  Group C (8..10, ddes) : Unsteady scale-resolving hybrid RANS-LES (kOmegaSSTDDES + maxDeltaxyz
                          + Gauss LUST grad(U) + --wake=2.5 wake refinement, T=2.0 s, avg 1..2 s,
                          Co<=0.25, dt<=0.001 s, outer=2, nonOrtho=1, fabric-relax=0.001):
                            - Impermeable 30 deg (m_z vs Nosarev Fig. 32)
                            - Permeable 274 CFM at 30 deg (vs 9610 URANS; Article 2 §4.2 test)
                            - Permeable 274 CFM at 40 deg (closes steady-RANS blowup in DDES)
  Group D (11..13, ufsi): Unsteady moving-mesh quasi-static FSI (pimpleFoam + displacementLaplacian
                          + closed-pole meshmorph + per-segment checkMesh quality audit, T=1.5 s
                          in 30 x 0.05 s segments, testing Shcheglov-3 Laplacian deformation ceiling):
                            - Impermeable 0 deg (axisymmetric breathing pulsations, Aitken)
                            - Impermeable 49 deg (bistable trim deformable response, IQN-ILS)
                            - Permeable 274 CFM at 30 deg (moving porous baffle + IQN-ILS)

Automatically aggregates fsi_theories_summary.{csv,json,md}, fsi_theories_fsi_passes.csv,
fsi_theories_ufsi_segments.csv and packs mail-ready outer .zip (<= 32 MB each, SHA256SUMS*.txt
inside) in transfer_fsi_theories_<JOBID>/ under an atomic POSIX mkdir lock + squeue fallback.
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
import porosity_v2_study as pv2  # noqa: E402

STUDY_DIR_NAME = "fsi_theories"
TAG_PREFIX = "fsi_theories"
THEORY_ANGLES: tuple[int, ...] = (0, 30, 40, 49, 50)

DEFAULT_MESH_FACTOR = 1.25
DEFAULT_ITERS = pms.DEFAULT_ITERS  # 2400 (divisible by lcm(8,25)=200)
DEFAULT_FSI_PASSES = 10
DEFAULT_DDES_DURATION = 2.0
DEFAULT_DDES_MAX_CO = 0.25
DEFAULT_DDES_MAX_DT = 0.001
DEFAULT_DDES_OUTER = 2
DEFAULT_DDES_NON_ORTHO = 1
DEFAULT_DDES_WAKE = 2.5
DEFAULT_DDES_FABRIC_RELAX = 0.001
DEFAULT_UFSI_MESH_FACTOR = 1.0
DEFAULT_UFSI_WARMUP_ITERS = 600
DEFAULT_UFSI_DURATION = 1.5
DEFAULT_UFSI_SEG = 0.05
DEFAULT_UFSI_MAX_CO = 0.5
DEFAULT_UFSI_MAX_DT = 0.001
DEFAULT_UFSI_OUTER = 2
DEFAULT_UFSI_NON_ORTHO = 1
DEFAULT_UFSI_FABRIC_RELAX = 0.001
DEFAULT_SHAPE_TOL = 0.03
DEFAULT_MZ_TOL = 0.001
DEFAULT_MZ_REL_TOL = 0.02


@dataclass(frozen=True)
class TheoryTask:
    index: int
    task_id: str
    group: str                  # "grad" | "iqn" | "ddes" | "ufsi"
    porosity_key: str
    canopy_model: str           # "wall" | "fabric"
    target_cfm: float
    D: float | None
    Cw: float | None
    c_eff_30ms: float
    angle_deg: int
    fixed_shape: bool
    passes: int
    is_urans: bool
    is_ufsi: bool
    grad_scheme: str            # "gauss_cl" | "lsq_cl" | "pcls_cl"
    fsi_accel: str              # "aitken" | "iqn_ils"
    turb_model: str             # "kOmegaSST" | "kOmegaSSTDDES"
    div_u: str                  # "linearUpwind" | "LUST"
    wake_d0: float
    default_relax: float | None
    default_non_ortho: int
    default_fabric_relax: float
    pack_vtp_default: bool
    purpose: str


def _level_map() -> dict[str, pms.PorosityLevel]:
    return {lv.key: lv for lv in pms.build_porosity_levels()}


def build_theory_tasks(
    *,
    fsi_passes: int = DEFAULT_FSI_PASSES,
    ddes_wake: float = DEFAULT_DDES_WAKE,
    ddes_non_ortho: int = DEFAULT_DDES_NON_ORTHO,
    ddes_fabric_relax: float = DEFAULT_DDES_FABRIC_RELAX,
    ufsi_non_ortho: int = DEFAULT_UFSI_NON_ORTHO,
    ufsi_fabric_relax: float = DEFAULT_UFSI_FABRIC_RELAX,
) -> list[TheoryTask]:
    """Return the fixed 14-task matrix for the OpenFOAM FSI theory campaign (indices 0..13)."""
    if int(fsi_passes) < 1:
        raise ValueError(f"fsi_passes must be >= 1, got {fsi_passes!r}")
    lmap = _level_map()

    # Tuple schema:
    # (tid, grp, pkey, ang, fixed, passes, is_urans, is_ufsi, grad, accel, turb, divu, wake, rel, no, frel, pvtp, purp)
    specs: list[tuple[Any, ...]] = [
        # Group A: Gradient schemes on high-skewness snappyHexMesh baffles (Cardiff 2016)
        (
            "grad_lsq_imp_a30", "grad", "p000_wall", 30, True, 1, False, False,
            "lsq_cl", "aitken", "kOmegaSST", "linearUpwind", 0.0, 0.5, 2, 0.1, True,
            "cellLimited leastSquares 1 at impermeable 30 deg (vs 9590 Gauss linear baseline)",
        ),
        (
            "grad_pcls_imp_a30", "grad", "p000_wall", 30, True, 1, False, False,
            "pcls_cl", "aitken", "kOmegaSST", "linearUpwind", 0.0, 0.5, 2, 0.1, True,
            "cellLimited pointCellsLeastSquares 1 (extended stencil) at impermeable 30 deg",
        ),
        (
            "grad_lsq_imp_a50", "grad", "p000_wall", 50, True, 1, False, False,
            "lsq_cl", "aitken", "kOmegaSST", "linearUpwind", 0.0, 0.5, 2, 0.1, False,
            "cellLimited leastSquares 1 at impermeable 50 deg (high-skewness rim / bistable regime)",
        ),
        (
            "grad_lsq_p274_a30", "grad", "p274_56011p", 30, True, 1, False, False,
            "lsq_cl", "aitken", "kOmegaSST", "linearUpwind", 0.0, 0.5, 2, 0.1, True,
            "cellLimited leastSquares 1 at 274 CFM (56011P) 30 deg (windward-rim unloading check)",
        ),
        # Group B: Head-to-head Quasi-Newton IQN-ILS vs scalar Aitken FSI (Cardiff 2017)
        (
            "fsi_aitken_imp_a49", "iqn", "p000_wall", 49, False, int(fsi_passes), False, False,
            "gauss_cl", "aitken", "kOmegaSST", "linearUpwind", 0.0, 0.5, 2, 0.1, False,
            "Aitken FSI control at impermeable 49 deg bistable trim (10 passes, --all-passes)",
        ),
        (
            "fsi_iqn_imp_a49", "iqn", "p000_wall", 49, False, int(fsi_passes), False, False,
            "gauss_cl", "iqn_ils", "kOmegaSST", "linearUpwind", 0.0, 0.5, 2, 0.1, False,
            "IQN-ILS FSI at impermeable 49 deg bistable trim (head-to-head vs Aitken control)",
        ),
        (
            "fsi_iqn_p120_a30", "iqn", "p120_cfm", 30, False, int(fsi_passes), False, False,
            "gauss_cl", "iqn_ils", "kOmegaSST", "linearUpwind", 0.0, 0.5, 2, 0.1, False,
            "IQN-ILS FSI at 120 CFM, 30 deg (vs 9590 Aitken 8-pass trajectory)",
        ),
        (
            "fsi_iqn_p274_a30", "iqn", "p274_56011p", 30, False, int(fsi_passes), False, False,
            "gauss_cl", "iqn_ils", "kOmegaSST", "linearUpwind", 0.0, 0.45, 2, 0.05, False,
            "IQN-ILS FSI at 274 CFM (56011P), 30 deg (first coupled FSI at full 56011P permeability)",
        ),
        # Group C: Unsteady scale-resolving hybrid RANS-LES (kOmegaSSTDDES + wake tube)
        (
            "ddes_imp_a30", "ddes", "p000_wall", 30, True, 1, True, False,
            "gauss_cl", "aitken", "kOmegaSSTDDES", "LUST", float(ddes_wake),
            None, int(ddes_non_ortho), float(ddes_fabric_relax), False,
            "Unsteady kOmegaSSTDDES + LUST + wake=2.5 D0 at impermeable 30 deg (Nosarev Fig. 32 m_z)",
        ),
        (
            "ddes_p274_a30", "ddes", "p274_56011p", 30, True, 1, True, False,
            "gauss_cl", "aitken", "kOmegaSSTDDES", "LUST", float(ddes_wake),
            None, int(ddes_non_ortho), float(ddes_fabric_relax), False,
            "Unsteady kOmegaSSTDDES + LUST + wake=2.5 D0 at 274 CFM 30 deg (Article 2 §4.2 test)",
        ),
        (
            "ddes_p274_a40", "ddes", "p274_56011p", 40, True, 1, True, False,
            "gauss_cl", "aitken", "kOmegaSSTDDES", "LUST", float(ddes_wake),
            None, int(ddes_non_ortho), float(ddes_fabric_relax), False,
            "Unsteady kOmegaSSTDDES + LUST + wake=2.5 D0 at 274 CFM 40 deg (closes steady blowup)",
        ),
        # Group D: Unsteady moving-mesh quasi-static FSI (pimpleFoam + displacementLaplacian)
        (
            "ufsi_imp_a00_breath", "ufsi", "p000_wall", 0, False, 1, False, True,
            "gauss_cl", "aitken", "kOmegaSST", "linearUpwind", 0.0,
            None, int(ufsi_non_ortho), float(ufsi_fabric_relax), False,
            "Unsteady moving-mesh FSI at impermeable 0 deg (Nosarev breathing pulsations Sh~1.2)",
        ),
        (
            "ufsi_imp_a49_iqn", "ufsi", "p000_wall", 49, False, 1, False, True,
            "gauss_cl", "iqn_ils", "kOmegaSST", "linearUpwind", 0.0,
            None, int(ufsi_non_ortho), float(ufsi_fabric_relax), False,
            "Unsteady moving-mesh FSI + IQN-ILS at impermeable 49 deg (bistable trim + Laplacian limit)",
        ),
        (
            "ufsi_p274_a30_morph", "ufsi", "p274_56011p", 30, False, 1, False, True,
            "gauss_cl", "iqn_ils", "kOmegaSST", "linearUpwind", 0.0,
            None, int(ufsi_non_ortho), float(ufsi_fabric_relax), False,
            "Unsteady moving-mesh porous FSI + IQN-ILS at 274 CFM 30 deg (moving baffle + quality audit)",
        ),
    ]

    tasks: list[TheoryTask] = []
    for idx, sp in enumerate(specs):
        (
            tid, grp, pkey, ang, fixed, passes, is_u, is_uf, grad, accel, turb,
            divu, wake, rel, no, frel, pvtp, purp,
        ) = sp
        lv = lmap[pkey]
        tasks.append(
            TheoryTask(
                index=idx,
                task_id=tid,
                group=grp,
                porosity_key=lv.key,
                canopy_model=lv.canopy_model,
                target_cfm=lv.target_cfm,
                D=lv.D,
                Cw=lv.Cw,
                c_eff_30ms=lv.c_eff_30ms,
                angle_deg=int(ang),
                fixed_shape=bool(fixed),
                passes=int(passes),
                is_urans=bool(is_u),
                is_ufsi=bool(is_uf),
                grad_scheme=str(grad),
                fsi_accel=str(accel),
                turb_model=str(turb),
                div_u=str(divu),
                wake_d0=float(wake),
                default_relax=rel,
                default_non_ortho=int(no),
                default_fabric_relax=float(frel),
                pack_vtp_default=bool(pvtp),
                purpose=str(purp),
            )
        )
    return tasks


def ensure_theory_setup(
    study_root: Path,
    repo: Path,
    *,
    ref_8928: str | None,
    mesh_factor: float,
    iters: int,
    fsi_passes: int,
    ddes_duration: float,
    ddes_max_co: float,
    ddes_max_dt: float,
    ddes_outer: int,
    ddes_non_ortho: int,
    ddes_wake: float,
    ddes_fabric_relax: float,
    ufsi_mesh_factor: float,
    ufsi_duration: float,
    ufsi_seg: float,
    ufsi_non_ortho: int,
    ufsi_fabric_relax: float,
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
        for ang in THEORY_ANGLES:
            rotated = MeanAxisConstraint(mesh, float(ang)).align_initial(mesh.position)
            rotated = rotated - rotated[mesh.confluence[0]]
            seed_name = f"seed_a{ang:02d}.npy"
            seed_path = setup_dir / seed_name
            np.save(seed_path, rotated)
            seeds[str(ang)] = {
                "file": seed_name,
                "sha256": pms.sha256_file(seed_path),
            }

        tasks = build_theory_tasks(
            fsi_passes=fsi_passes,
            ddes_wake=ddes_wake,
            ddes_non_ortho=ddes_non_ortho,
            ddes_fabric_relax=ddes_fabric_relax,
            ufsi_non_ortho=ufsi_non_ortho,
            ufsi_fabric_relax=ufsi_fabric_relax,
        )
        manifest = {
            "study": "openfoam_fsi_theories_and_unsteady",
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
            "ddes_duration": ddes_duration,
            "ddes_max_co": ddes_max_co,
            "ddes_max_dt": ddes_max_dt,
            "ddes_outer": ddes_outer,
            "ddes_non_ortho": ddes_non_ortho,
            "ddes_wake": ddes_wake,
            "ddes_fabric_relax": ddes_fabric_relax,
            "ufsi_mesh_factor": ufsi_mesh_factor,
            "ufsi_duration": ufsi_duration,
            "ufsi_seg": ufsi_seg,
            "angles_deg": list(THEORY_ANGLES),
            "geometry_provenance": prov,
            "reference_a00_sha256": pms.sha256_file(ref_a00_path),
            "seeds": seeds,
            "tasks": [asdict(t) for t in tasks],
        }
        pms.atomic_write_json(manifest_path, manifest)
        return manifest
    finally:
        pms.release_mkdir_lock(lock_dir)


def build_theory_command(
    repo: Path,
    python_exe: str,
    task: TheoryTask,
    seed_path: Path,
    case_dir: Path,
    *,
    mesh_factor: float = DEFAULT_MESH_FACTOR,
    iters: int = DEFAULT_ITERS,
    relax_override: float | None = None,
    non_ortho_override: int | None = None,
    fabric_relax_override: float | None = None,
    div_u_override: str | None = None,
    ddes_duration: float = DEFAULT_DDES_DURATION,
    ddes_max_co: float = DEFAULT_DDES_MAX_CO,
    ddes_max_dt: float = DEFAULT_DDES_MAX_DT,
    ddes_outer: int = DEFAULT_DDES_OUTER,
    ddes_write_div: int = 8,
    ufsi_mesh_factor: float = DEFAULT_UFSI_MESH_FACTOR,
    ufsi_warmup_iters: int = DEFAULT_UFSI_WARMUP_ITERS,
    ufsi_duration: float = DEFAULT_UFSI_DURATION,
    ufsi_seg: float = DEFAULT_UFSI_SEG,
    ufsi_max_co: float = DEFAULT_UFSI_MAX_CO,
    ufsi_max_dt: float = DEFAULT_UFSI_MAX_DT,
    ufsi_outer: int = DEFAULT_UFSI_OUTER,
    shape_tol: float = DEFAULT_SHAPE_TOL,
    mz_tol: float = DEFAULT_MZ_TOL,
    mz_rel_tol: float = DEFAULT_MZ_REL_TOL,
) -> list[str]:
    """Construct exact CLI command for Groups A (grad), B (iqn), C (ddes), and D (ufsi)."""
    if task.is_ufsi:
        if relax_override is not None:
            raise ValueError("Steady --relax is forbidden for Group D unsteady_morph_fsi tasks")
        non_ortho = task.default_non_ortho if non_ortho_override is None else int(non_ortho_override)
        frel = task.default_fabric_relax if fabric_relax_override is None else float(fabric_relax_override)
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
            "--duration", f"{ufsi_duration:g}",
            "--seg", f"{ufsi_seg:g}",
            "--max-co", f"{ufsi_max_co:g}",
            "--max-dt", f"{ufsi_max_dt:g}",
            "--outer", str(int(ufsi_outer)),
            "--non-ortho", str(non_ortho),
            "--ufsi-accel", task.fsi_accel,
            "--unsteady-fabric-relax", f"{frel:g}",
        ]
        if task.canopy_model == "fabric":
            if task.D is None or task.Cw is None:
                raise ValueError(f"Missing fabric coefficients for {task.task_id}")
            cmd.extend(["--fabric", f"{task.D:.6g},{task.Cw:.6g}"])
        return cmd

    # Groups A, B, C run through coupled/cs.py with additive patches
    if task.is_urans:
        if not (math.isfinite(ddes_duration) and ddes_duration > 0.0):
            raise ValueError(f"ddes_duration must be finite and positive, got {ddes_duration!r}")
        if relax_override is not None:
            raise ValueError("Steady --relax is forbidden for Group C DDES/URANS tasks")
        iters_arg = 8
        patches = "nos6,cords,validation_flags,urans_controls,fsi_theory_patches"
    else:
        iters_arg = pms.validate_iters(iters)
        patches = "nos6,cords,validation_flags,fsi_theory_patches"

    non_ortho = task.default_non_ortho if non_ortho_override is None else int(non_ortho_override)
    fabric_relax = task.default_fabric_relax if fabric_relax_override is None else float(fabric_relax_override)
    div_u = task.div_u if div_u_override is None else str(div_u_override)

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
        f"--grad-scheme={task.grad_scheme}",
        f"--fsi-accel={task.fsi_accel}",
        f"--turb-model={task.turb_model}",
    ]

    if task.wake_d0 > 0.0:
        cmd.append(f"--wake={task.wake_d0:g}")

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
            f"--urans={ddes_duration:g}",
            f"--urans-max-co={ddes_max_co:g}",
            f"--urans-max-dt={ddes_max_dt:g}",
            f"--urans-outer={int(ddes_outer)}",
            f"--div-u={div_u}",
        ])
        if task.turb_model == "kOmegaSSTDDES":
            cmd.append("--ddes-delta=maxDeltaxyz")
        if int(ddes_write_div) != 8:
            cmd.append(f"--urans-write-div={int(ddes_write_div)}")
    else:
        relax = task.default_relax if relax_override is None else float(relax_override)
        if relax is None:
            raise ValueError(f"Missing steady relax for task {task.task_id}")
        cmd.append(f"--relax={relax:g}")

    if task.canopy_model == "fabric":
        if task.D is None or task.Cw is None:
            raise ValueError(f"Missing fabric coefficients for {task.task_id}")
        cmd.append(f"--fabric={task.D:.6g},{task.Cw:.6g}")
        cmd.append(f"--fabric-relax={fabric_relax:g}")

    return cmd


def run_theory_task(
    repo: Path,
    study_root: Path,
    task: TheoryTask,
    *,
    python_exe: str,
    ref_8928: str | None,
    mesh_factor: float,
    iters: int,
    fsi_passes: int,
    ddes_duration: float,
    ddes_max_co: float,
    ddes_max_dt: float,
    ddes_outer: int,
    ddes_non_ortho: int,
    ddes_wake: float,
    ddes_fabric_relax: float,
    ddes_write_div: int,
    ufsi_mesh_factor: float,
    ufsi_warmup_iters: int,
    ufsi_duration: float,
    ufsi_seg: float,
    ufsi_max_co: float,
    ufsi_max_dt: float,
    ufsi_outer: int,
    ufsi_non_ortho: int,
    ufsi_fabric_relax: float,
    retry_on_blowup: bool,
    dry_run: bool,
    term_flag: dict[str, bool],
) -> dict[str, Any]:
    t0 = time.monotonic()
    if not task.is_urans and not task.is_ufsi:
        iters = pms.validate_iters(iters)

    manifest = ensure_theory_setup(
        study_root,
        repo,
        ref_8928=ref_8928,
        mesh_factor=mesh_factor,
        iters=iters,
        fsi_passes=fsi_passes,
        ddes_duration=ddes_duration,
        ddes_max_co=ddes_max_co,
        ddes_max_dt=ddes_max_dt,
        ddes_outer=ddes_outer,
        ddes_non_ortho=ddes_non_ortho,
        ddes_wake=ddes_wake,
        ddes_fabric_relax=ddes_fabric_relax,
        ufsi_mesh_factor=ufsi_mesh_factor,
        ufsi_duration=ufsi_duration,
        ufsi_seg=ufsi_seg,
        ufsi_non_ortho=ufsi_non_ortho,
        ufsi_fabric_relax=ufsi_fabric_relax,
    )
    seed_path = study_root / "setup" / manifest["seeds"][str(task.angle_deg)]["file"]
    case_dir = study_root / "cases" / task.task_id
    case_dir.mkdir(parents=True, exist_ok=True)

    cmd = build_theory_command(
        repo,
        python_exe,
        task,
        seed_path,
        case_dir,
        mesh_factor=mesh_factor,
        iters=iters,
        ddes_duration=ddes_duration,
        ddes_max_co=ddes_max_co,
        ddes_max_dt=ddes_max_dt,
        ddes_outer=ddes_outer,
        ddes_write_div=ddes_write_div,
        ufsi_mesh_factor=ufsi_mesh_factor,
        ufsi_warmup_iters=ufsi_warmup_iters,
        ufsi_duration=ufsi_duration,
        ufsi_seg=ufsi_seg,
        ufsi_max_co=ufsi_max_co,
        ufsi_max_dt=ufsi_max_dt,
        ufsi_outer=ufsi_outer,
    )

    if dry_run:
        if task.is_ufsi:
            cmd_dr = [*cmd, "--dry-run"]
            subprocess.run(cmd_dr, cwd=case_dir, check=True)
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
        f"CFM={task.target_cfm:.1f} alpha={task.angle_deg} deg | grad={task.grad_scheme} "
        f"accel={task.fsi_accel} turb={task.turb_model} divU={task.div_u}",
        flush=True,
    )
    rc = pms.run_child_with_sigterm(cmd, cwd=case_dir, env=env, log_path=case_dir / "driver.log", term_flag=term_flag)

    retry_used = False
    relax_used = task.default_relax
    frel_used = task.default_fabric_relax
    div_u_used = task.div_u

    # Targeted retries:
    # - Group C (DDES with LUST): if pimpleFoam diverges on skewed baffle cells, retry with linearUpwind
    # - Group A/B porous cases: gentle relaxation fallback if simpleFoam diverges
    if rc != 0 and not term_flag["triggered"] and retry_on_blowup and not task.is_ufsi:
        sf_log = case_dir / "case" / "log.simpleFoam"
        if pms.simplefoam_ended_cleanly(sf_log):
            print(f"[NO-RETRY] {task.task_id} exited rc={rc} AFTER clean solver End; skipping retry.", flush=True)
        else:
            ladder: list[tuple[float | None, float, str]] = []
            if task.is_urans and div_u_used == "LUST":
                ladder.append((None, min(frel_used, 0.001), "linearUpwind"))
            elif task.canopy_model == "fabric" and not task.is_urans:
                ladder.extend([(0.40, 0.05, div_u_used), (0.35, 0.02, div_u_used)])

            for attempt_idx, (cand_rel, cand_frel, cand_divu) in enumerate(ladder, start=1):
                if rc == 0 or term_flag["triggered"]:
                    break
                if cand_rel == relax_used and cand_frel >= frel_used and cand_divu == div_u_used:
                    continue
                retry_used = True
                relax_used = cand_rel
                frel_used = cand_frel
                div_u_used = cand_divu
                print(
                    f"[RETRY {attempt_idx}] {task.task_id} rc={rc}; retrying with "
                    f"relax={relax_used} fabric_relax={frel_used:g} div_u={div_u_used}",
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
                cmd_retry = build_theory_command(
                    repo,
                    python_exe,
                    task,
                    seed_path,
                    case_dir,
                    mesh_factor=mesh_factor,
                    iters=iters,
                    relax_override=relax_used,
                    fabric_relax_override=frel_used,
                    div_u_override=div_u_used,
                    ddes_duration=ddes_duration,
                    ddes_max_co=ddes_max_co,
                    ddes_max_dt=ddes_max_dt,
                    ddes_outer=ddes_outer,
                    ddes_write_div=ddes_write_div,
                )
                rc = pms.run_child_with_sigterm(
                    cmd_retry, cwd=case_dir, env=env, log_path=case_dir / "driver.log", term_flag=term_flag
                )

    status = "timeout_sigterm" if term_flag["triggered"] else ("ok" if rc == 0 else "failed")
    diag_extra: dict[str, Any] = {}

    if task.is_ufsi:
        ufsi_p = case_dir / "out" / "ufsi_summary.json"
        if ufsi_p.is_file():
            usum = json.loads(ufsi_p.read_text(encoding="utf-8"))
            if usum.get("status") == "morph_limit_reached":
                status = "morph_limit_reached"
            diag_extra["ufsi_segments_completed"] = usum.get("segments_completed")
            diag_extra["ufsi_last_time_s"] = usum.get("last_time_s")
            diag_extra["ufsi_max_cum_disp_mm"] = usum.get("max_cum_disp_mm")
            diag_extra["ufsi_max_non_ortho"] = usum.get("max_observed_non_ortho")
            diag_extra["ufsi_max_skewness"] = usum.get("max_observed_skewness")
            diag_extra["ufsi_2nd_half_cx"] = usum.get("second_half_cx_mean")
            diag_extra["ufsi_2nd_half_mz"] = usum.get("second_half_mz_mean")
            diag_extra["ufsi_2nd_half_dp_d0"] = usum.get("second_half_dp_d0_mean")
            diag_extra["ufsi_breakdown"] = usum.get("morph_breakdown")
    else:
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

                if task.group == "iqn":
                    try:
                        faudit = pv2.audit_fsi_passes(case_dir, hrows)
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
                        urep = pv2.analyze_urans_case(case_dir, last_row, duration=ddes_duration)
                        pms.atomic_write_json(case_dir / "out" / "ddes_report.json", urep)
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
        "angle_deg": task.angle_deg,
        "grad_scheme": task.grad_scheme,
        "fsi_accel": task.fsi_accel,
        "turb_model": task.turb_model,
        "div_u_used": div_u_used,
        "wake_d0": task.wake_d0,
        "status": status,
        "rc": int(rc),
        "retry_used": retry_used,
        "relax_used": relax_used,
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


def collect_theory_study(study_root: Path, fsi_passes: int = DEFAULT_FSI_PASSES) -> dict[str, Any]:
    """Aggregate all 14 tasks across Groups A/B/C/D into CSV, JSON, and Markdown summaries."""
    tasks = build_theory_tasks(fsi_passes=fsi_passes)
    summary_rows: list[dict[str, Any]] = []
    fsi_pass_rows: list[dict[str, Any]] = []
    ufsi_seg_rows: list[dict[str, Any]] = []

    for task in tasks:
        cdir = study_root / "cases" / task.task_id
        meta_p = cdir / "task_meta.json"
        hist_p = cdir / "out" / f"{pms.NAME}.json"
        zones_p = cdir / "out" / "porosity_zones.json"
        fsi_p = cdir / "out" / "fsi_geometry_audit.json"
        ddes_p = cdir / "out" / "ddes_report.json"
        ufsi_sum_p = cdir / "out" / "ufsi_summary.json"
        ufsi_hist_p = cdir / "out" / "ufsi_history.json"

        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        hlist = json.loads(hist_p.read_text(encoding="utf-8")) if hist_p.is_file() else []
        row_h = hlist[-1] if hlist else None
        zsum = json.loads(zones_p.read_text(encoding="utf-8")).get("summary", {}) if zones_p.is_file() else {}
        faudit = json.loads(fsi_p.read_text(encoding="utf-8")) if fsi_p.is_file() else {}
        drep = json.loads(ddes_p.read_text(encoding="utf-8")) if ddes_p.is_file() else {}
        dtot = drep.get("totals", {})
        usum = json.loads(ufsi_sum_p.read_text(encoding="utf-8")) if ufsi_sum_p.is_file() else {}
        uhist = json.loads(ufsi_hist_p.read_text(encoding="utf-8")) if ufsi_hist_p.is_file() else []

        rec: dict[str, Any] = {
            "index": task.index,
            "task_id": task.task_id,
            "group": task.group,
            "target_cfm": task.target_cfm,
            "angle_deg": task.angle_deg,
            "grad_scheme": task.grad_scheme,
            "fsi_accel": task.fsi_accel,
            "turb_model": task.turb_model,
            "div_u_used": meta.get("div_u_used", task.div_u),
            "wake_d0": task.wake_d0,
            "status": meta.get("status", "missing"),
            "rc": meta.get("rc"),
            "retry_used": meta.get("retry_used", False),
            "elapsed_s": meta.get("elapsed_s"),
            "completed_passes": len(hlist) if hlist else 0,
            "cells": row_h.get("cells") if row_h else (usum.get("base_checkmesh") or {}).get("cells"),
            "cx": row_h.get("cx") if row_h else usum.get("second_half_cx_mean"),
            "cy": row_h.get("cy") if row_h else None,
            "mz": row_h.get("mz") if row_h else usum.get("second_half_mz_mean"),
            "final_gap": row_h.get("gap") if row_h else None,
            "final_dload": row_h.get("dload") if row_h else None,
            "fsi_2nd_half_mz": faudit.get("second_half_mz_mean"),
            "fsi_2nd_half_mz_std": faudit.get("second_half_mz_std"),
            "fsi_max_intersection_mm": faudit.get("max_intersection_length_mm"),
            "ddes_cx_total": dtot.get("urans_cx_total"),
            "ddes_mz_total": dtot.get("urans_mz_total"),
            "ddes_mz_std": dtot.get("urans_mz_std"),
            "ddes_max_courant": drep.get("max_logged_Courant"),
            "ufsi_segments": usum.get("segments_completed"),
            "ufsi_last_time_s": usum.get("last_time_s"),
            "ufsi_max_disp_mm": usum.get("max_cum_disp_mm"),
            "ufsi_max_non_ortho": usum.get("max_observed_non_ortho"),
            "ufsi_max_skewness": usum.get("max_observed_skewness"),
            "ufsi_dp_d0_mean": usum.get("second_half_dp_d0_mean"),
            "ufsi_dp_d0_std": usum.get("second_half_dp_d0_std"),
            "mz_windward_rim": zsum.get("mz_windward_rim"),
            "cp_out_windward_rim": zsum.get("cp_out_windward_rim"),
            "dcp_windward_rim": zsum.get("dcp_windward_rim"),
        }
        summary_rows.append(rec)

        for hr in hlist:
            if task.group == "iqn":
                iqd = hr.get("iqn_diagnostics") or {}
                fsi_pass_rows.append({
                    "index": task.index,
                    "task_id": task.task_id,
                    "fsi_accel": task.fsi_accel,
                    "target_cfm": task.target_cfm,
                    "angle_deg": task.angle_deg,
                    "pass": hr.get("pass"),
                    "cx": hr.get("cx"),
                    "mz": hr.get("mz"),
                    "gap": hr.get("gap"),
                    "dload": hr.get("dload"),
                    "omega": hr.get("omega"),
                    "ratio_seen": hr.get("ratio_seen"),
                    "relaxed": hr.get("relaxed"),
                    "iqn_method": iqd.get("method"),
                    "iqn_cols_kept": iqd.get("cols_kept"),
                    "iqn_cond_r": iqd.get("cond_r"),
                    "iqn_step_ratio": iqd.get("step_ratio"),
                    "iqn_clamped": iqd.get("clamped"),
                })

        for seg_r in uhist:
            iqd = seg_r.get("iqn_diag") or {}
            ufsi_seg_rows.append({
                "index": task.index,
                "task_id": task.task_id,
                "target_cfm": task.target_cfm,
                "angle_deg": task.angle_deg,
                "fsi_accel": task.fsi_accel,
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
                "omega_eff": seg_r.get("omega_eff"),
                "iqn_method": iqd.get("method"),
                "iqn_cols_kept": iqd.get("cols_kept"),
            })

    if summary_rows:
        with (study_root / "fsi_theories_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

    if fsi_pass_rows:
        with (study_root / "fsi_theories_fsi_passes.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(fsi_pass_rows[0].keys()))
            w.writeheader()
            w.writerows(fsi_pass_rows)

    if ufsi_seg_rows:
        with (study_root / "fsi_theories_ufsi_segments.csv").open("w", newline="", encoding="utf-8") as fh:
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
    pms.atomic_write_json(study_root / "fsi_theories_summary.json", payload)

    def fmt(v: Any, spec: str = ".4f") -> str:
        return "-" if v is None else format(float(v), spec)

    md = [
        "# OpenFOAM FSI Theories & Unsteady Campaign Summary",
        "",
        f"- Generated UTC: `{payload['created_utc']}`",
        f"- Completed (OK / morph_limit_reached): **{payload['n_ok']} / {payload['n_tasks']}**",
        "",
        "| # | Task | Group | CFM | alpha | Config | Status | c_x | m_z | DDES m_z (std) | uFSI disp mm / maxSkew |",
        "|---:|---|---|---:|---:|---|---|---:|---:|---|---|",
    ]
    for r in summary_rows:
        cfg = f"{r['grad_scheme']}/{r['fsi_accel']}/{r['turb_model']}"
        d_mz = "-" if r["ddes_mz_total"] is None else f"{r['ddes_mz_total']:+.4f} ({r['ddes_mz_std']:.4f})"
        u_info = (
            "-"
            if r["ufsi_segments"] is None
            else f"{fmt(r['ufsi_max_disp_mm'], '.1f')} mm / {fmt(r['ufsi_max_skewness'], '.2f')}"
        )
        md.append(
            f"| {r['index']} | `{r['task_id']}` | `{r['group']}` | {fmt(r['target_cfm'], '.1f')} | "
            f"{r['angle_deg']} | `{cfg}` | `{r['status']}` | {fmt(r['cx'], '.4f')} | "
            f"{fmt(r['mz'], '+.4f')} | {d_mz} | {u_info} |"
        )
    (study_root / "fsi_theories_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


def want_file_theory(
    rel_posix: str,
    name: str,
    *,
    include_grad_vtp: bool,
    include_all_vtp: bool,
    grad_vtp_ids: set[str],
) -> bool:
    low = name.lower()
    if any(low.endswith(ext) for ext in pms.SKIP_EXTS):
        return False
    if name.endswith(".НЕСОШЁЛСЯ"):
        return True
    _, ext = os.path.splitext(name)
    if ext.lower() in pms.KEEP_EXTS:
        return True
    if name in pms.KEEP_NAMES or name.startswith("log.") or name.endswith(".log"):
        return True
    if "/system/" in rel_posix or "/out/." in rel_posix:
        return True
    if "/postProcessing/forces" in rel_posix or "/postProcessing/yPlus" in rel_posix or "/postProcessing/cords" in rel_posix:
        return True
    if "/postProcessing/surfacePressure/" in rel_posix and name in {"master.vtp", "slave.vtp"}:
        if include_all_vtp:
            return True
        if include_grad_vtp and any(f"/cases/{tid}/" in rel_posix for tid in grad_vtp_ids):
            return True
    return False


def build_theory_archive(
    repo: Path,
    study_root: Path,
    job_id: str,
    tag: str,
    *,
    limit_bytes: int = pms.DEFAULT_LIMIT_BYTES,
    part_bytes: int = pms.DEFAULT_PART_BYTES,
    include_grad_vtp: bool = True,
    include_all_vtp: bool = False,
    fsi_passes: int = DEFAULT_FSI_PASSES,
) -> list[Path]:
    """Collect summaries, sacct, CHAIN_STATUS, and pack mail-ready outer .zip <= 32 MB."""
    collect_theory_study(study_root, fsi_passes=fsi_passes)
    state_dir = study_root / ".state"
    grad_vtp_ids = {t.task_id for t in build_theory_tasks(fsi_passes=fsi_passes) if t.pack_vtp_default}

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
                if want_file_theory(
                    rel,
                    fn,
                    include_grad_vtp=include_grad_vtp,
                    include_all_vtp=include_all_vtp,
                    grad_vtp_ids=grad_vtp_ids,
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
                f"  [{int(row.get('task_id', -1)):02d}] {row.get('label', '?'):<22} "
                f"group={str(row.get('group', '?')):<5} status={st:<20} rc={row.get('rc', '?')} "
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
            f"include_grad_vtp={int(include_grad_vtp)}\ninclude_all_vtp={int(include_all_vtp)}\n"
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


def finalize_theory_and_maybe_pack(
    repo: Path,
    study_root: Path,
    job_id: str,
    task_id: int,
    expected_tasks: int,
    done_record: dict[str, Any],
    *,
    limit_bytes: int = pms.DEFAULT_LIMIT_BYTES,
    part_bytes: int = pms.DEFAULT_PART_BYTES,
    include_grad_vtp: bool = True,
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
        paths = build_theory_archive(
            repo,
            study_root,
            job_id,
            tag,
            limit_bytes=limit_bytes,
            part_bytes=part_bytes,
            include_grad_vtp=include_grad_vtp,
            include_all_vtp=include_all_vtp,
            fsi_passes=fsi_passes,
        )
        pms.atomic_write_json(marker, {"packed_utc": pms.utc_now(), "trigger_task": task_id, "reason": reason})
        return paths
    finally:
        pms.release_mkdir_lock(lock_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="OpenFOAM FSI theory-testing & unsteady campaign (14 tasks)")
    ap.add_argument("--repo", default=str(HERE.parent), help="Repository root directory")
    ap.add_argument("--python", default=sys.executable, help="Python interpreter")
    ap.add_argument("--job-id", default=os.environ.get("SLURM_ARRAY_JOB_ID", "local"), help="Slurm array job ID")
    ap.add_argument("--task-id", type=int, default=None, help="Task index 0..13 (defaults to SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--expected-tasks", type=int, default=None, help="Total expected tasks (defaults to 14)")
    ap.add_argument("--ref-8928", default=None, help="Optional path to 8928 (or reference_a00.npy) shape")
    ap.add_argument("--mesh-factor", type=float, default=float(os.environ.get("THEORY_MESH_FACTOR", str(DEFAULT_MESH_FACTOR))))
    ap.add_argument("--iters", type=int, default=int(os.environ.get("THEORY_ITERS", str(DEFAULT_ITERS))))
    ap.add_argument("--fsi-passes", type=int, default=int(os.environ.get("THEORY_FSI_PASSES", str(DEFAULT_FSI_PASSES))))
    ap.add_argument("--ddes-duration", type=float, default=float(os.environ.get("THEORY_DDES_DURATION", str(DEFAULT_DDES_DURATION))))
    ap.add_argument("--ddes-max-co", type=float, default=float(os.environ.get("THEORY_DDES_MAX_CO", str(DEFAULT_DDES_MAX_CO))))
    ap.add_argument("--ddes-max-dt", type=float, default=float(os.environ.get("THEORY_DDES_MAX_DT", str(DEFAULT_DDES_MAX_DT))))
    ap.add_argument("--ddes-outer", type=int, default=int(os.environ.get("THEORY_DDES_OUTER", str(DEFAULT_DDES_OUTER))))
    ap.add_argument("--ddes-non-ortho", type=int, default=int(os.environ.get("THEORY_DDES_NON_ORTHO", str(DEFAULT_DDES_NON_ORTHO))))
    ap.add_argument("--ddes-wake", type=float, default=float(os.environ.get("THEORY_DDES_WAKE", str(DEFAULT_DDES_WAKE))))
    ap.add_argument("--ddes-fabric-relax", type=float, default=float(os.environ.get("THEORY_DDES_FABRIC_RELAX", str(DEFAULT_DDES_FABRIC_RELAX))))
    ap.add_argument("--ddes-write-div", type=int, default=int(os.environ.get("THEORY_DDES_WRITE_DIV", "8")))
    ap.add_argument("--ufsi-mesh-factor", type=float, default=float(os.environ.get("THEORY_UFSI_MESH_FACTOR", str(DEFAULT_UFSI_MESH_FACTOR))))
    ap.add_argument("--ufsi-warmup-iters", type=int, default=int(os.environ.get("THEORY_UFSI_WARMUP_ITERS", str(DEFAULT_UFSI_WARMUP_ITERS))))
    ap.add_argument("--ufsi-duration", type=float, default=float(os.environ.get("THEORY_UFSI_DURATION", str(DEFAULT_UFSI_DURATION))))
    ap.add_argument("--ufsi-seg", type=float, default=float(os.environ.get("THEORY_UFSI_SEG", str(DEFAULT_UFSI_SEG))))
    ap.add_argument("--ufsi-max-co", type=float, default=float(os.environ.get("THEORY_UFSI_MAX_CO", str(DEFAULT_UFSI_MAX_CO))))
    ap.add_argument("--ufsi-max-dt", type=float, default=float(os.environ.get("THEORY_UFSI_MAX_DT", str(DEFAULT_UFSI_MAX_DT))))
    ap.add_argument("--ufsi-outer", type=int, default=int(os.environ.get("THEORY_UFSI_OUTER", str(DEFAULT_UFSI_OUTER))))
    ap.add_argument("--ufsi-non-ortho", type=int, default=int(os.environ.get("THEORY_UFSI_NON_ORTHO", str(DEFAULT_UFSI_NON_ORTHO))))
    ap.add_argument("--ufsi-fabric-relax", type=float, default=float(os.environ.get("THEORY_UFSI_FABRIC_RELAX", str(DEFAULT_UFSI_FABRIC_RELAX))))
    ap.add_argument("--no-retry", action="store_true", help="Disable automatic fallback retries")
    ap.add_argument("--list", action="store_true", help="Print the 14-task matrix and exit")
    ap.add_argument("--dry-run", action="store_true", help="Prepare setup and print exact command without running CFD")
    ap.add_argument("--collect-only", action="store_true", help="Aggregate summary tables without packing")
    ap.add_argument("--pack-only", action="store_true", help="Aggregate and build mail-ready archive for --job-id")
    ap.add_argument("--no-grad-vtp", action="store_true", default=(os.environ.get("PACK_INCLUDE_GRAD_VTP", "1") == "0"))
    ap.add_argument("--include-all-vtp", action="store_true", default=(os.environ.get("PACK_INCLUDE_ALL_VTP", "0") == "1"))
    ap.add_argument("--limit-bytes", type=int, default=pms.DEFAULT_LIMIT_BYTES)
    ap.add_argument("--part-bytes", type=int, default=pms.DEFAULT_PART_BYTES)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo = Path(args.repo).resolve()
    tasks = build_theory_tasks(
        fsi_passes=args.fsi_passes,
        ddes_wake=args.ddes_wake,
        ddes_non_ortho=args.ddes_non_ortho,
        ddes_fabric_relax=args.ddes_fabric_relax,
        ufsi_non_ortho=args.ufsi_non_ortho,
        ufsi_fabric_relax=args.ufsi_fabric_relax,
    )

    if args.list:
        print(f"OpenFOAM FSI theories & unsteady campaign ({len(tasks)} tasks):")
        for t in tasks:
            if t.is_ufsi:
                mode = f"uFSI {args.ufsi_duration:g}s ({t.fsi_accel})"
            elif t.is_urans:
                mode = f"DDES {args.ddes_duration:g}s w={t.wake_d0:g}"
            elif not t.fixed_shape:
                mode = f"FSI {t.passes}p ({t.fsi_accel})"
            else:
                mode = f"grad={t.grad_scheme}"
            print(
                f"  [{t.index:02d}] {t.task_id:<22} grp={t.group:<4} CFM={t.target_cfm:5.1f} "
                f"a={t.angle_deg:2d} | {mode:<20} | {t.purpose}"
            )
        return 0

    study_root = repo / "run" / STUDY_DIR_NAME / str(args.job_id)

    if args.collect_only:
        res = collect_theory_study(study_root, fsi_passes=args.fsi_passes)
        print(f"Collected {res['n_ok']}/{res['n_tasks']} completed cases in {study_root}", flush=True)
        return 0

    if args.pack_only:
        build_theory_archive(
            repo,
            study_root,
            str(args.job_id),
            f"{TAG_PREFIX}_{args.job_id}",
            limit_bytes=args.limit_bytes,
            part_bytes=args.part_bytes,
            include_grad_vtp=(not args.no_grad_vtp),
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
    meta = run_theory_task(
        repo,
        study_root,
        task,
        python_exe=args.python,
        ref_8928=args.ref_8928,
        mesh_factor=args.mesh_factor,
        iters=args.iters,
        fsi_passes=args.fsi_passes,
        ddes_duration=args.ddes_duration,
        ddes_max_co=args.ddes_max_co,
        ddes_max_dt=args.ddes_max_dt,
        ddes_outer=args.ddes_outer,
        ddes_non_ortho=args.ddes_non_ortho,
        ddes_wake=args.ddes_wake,
        ddes_fabric_relax=args.ddes_fabric_relax,
        ddes_write_div=args.ddes_write_div,
        ufsi_mesh_factor=args.ufsi_mesh_factor,
        ufsi_warmup_iters=args.ufsi_warmup_iters,
        ufsi_duration=args.ufsi_duration,
        ufsi_seg=args.ufsi_seg,
        ufsi_max_co=args.ufsi_max_co,
        ufsi_max_dt=args.ufsi_max_dt,
        ufsi_outer=args.ufsi_outer,
        ufsi_non_ortho=args.ufsi_non_ortho,
        ufsi_fabric_relax=args.ufsi_fabric_relax,
        retry_on_blowup=(not args.no_retry),
        dry_run=args.dry_run,
        term_flag=term_flag,
    )

    if not args.dry_run:
        finalize_theory_and_maybe_pack(
            repo,
            study_root,
            str(args.job_id),
            task_id,
            expected_tasks,
            meta,
            limit_bytes=args.limit_bytes,
            part_bytes=args.part_bytes,
            include_grad_vtp=(not args.no_grad_vtp),
            include_all_vtp=args.include_all_vtp,
            fsi_passes=args.fsi_passes,
        )
    return 0 if meta["rc"] == 0 else int(meta["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
