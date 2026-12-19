#!/usr/bin/env python3
"""Deep-analysis 40-task cluster campaign for the 6 m2 closed circular parachute.

Single-sbatch 40-task Slurm array (`--array=0-39%3`, <= 3 nodes x 72 cores = 216 cores max)
covering nine complementary research blocks without duplicating completed 9590 / 9748 cases:

  Block 1 (0..5,   cfm)       : Full permeability bifurcation curve on native coupled cyclic
                                ``porousBafflePressure`` RANS (alpha=30 deg, m=1.25, Function1
                                table ramp on stiff fabrics): 20, 30, 60, 90, 180, 400 CFM
                                (completes 9-point curve 0..400 CFM with 9590 0 CFM and 9748 120/274 CFM).
  Block 2 (6..11,  polar)     : Angular polars c_x, c_y, m_z(alpha) on native
                                ``porousBafflePressure`` RANS for 120 CFM (10, 20, 45 deg) and
                                274 CFM / 56011P (10, 20, 45 deg).
  Block 3 (12..15, verif)     : Formal numerical & physical verification at 274 CFM, 30 deg:
                                3-grid Roache GCI (m=1.00 and m=1.50 paired with 9748 m=1.25),
                                alternative turbulence model (realizableKE vs kOmegaSST), and
                                velocity / Darcy-Forchheimer nonlinearity test (V=10 m/s, q=61 Pa).
  Block 4 (16..18, ddes)      : Scale-resolving kOmegaSSTDDES (m=1.25, wake=2.5 D0, T=2.0 s,
                                avg 1..2 s) on native ``porousBafflePressure`` at 120 CFM 30 deg,
                                274 CFM 0 deg, and 274 CFM 45 deg (with 9748 274 CFM 30 deg).
  Block 5 (19..21, pbfsi)     : Coupled static FSI with full per-pass remeshing on native
                                ``porousBafflePressure`` (``coupled/porous_baffle_fsi.py``, m=1.0,
                                1400 iters/pass, up to 14 passes, IQN-ILS/Aitken) at 120 CFM 30 deg,
                                274 CFM 0 deg, and 274 CFM 30 deg — bypasses the ~137-149 mm
                                displacementLaplacian morphing ceiling measured in 9748.
  Block 6 (22..23, ufsi_ddes) : Moving-mesh unsteady FSI with kOmegaSSTDDES wake resolution
                                (``unsteady_morph_fsi.py --morph-mode movemesh --turb ddes
                                --wake 2.0``) at impermeable 0 deg (T=2.0 s) and 30 deg (T=1.5 s)
                                to test self-sustained canopy breathing vs URANS damping in 9748.
  Block 7 (24..32, ext_env)   : Extended flight envelope & reference controls: 120 CFM 0/50/60 deg,
                                274 CFM 50/60 deg (complete 0..60 deg polars), V=6 & V=50 m/s
                                (4-point Darcy-Forchheimer curve 6/10/30/50 m/s), no-cords wake
                                ablation (274 CFM 30 deg), and impermeable 0 deg kOmegaSSTDDES
                                benchmark matching pb_ddes_p274_a00.
  Block 8 (33..34, pbfsi_ext) : Extended remeshing FSI on native ``porousBafflePressure``:
                                pre-bifurcation 60 CFM 30 deg (ramp=300) and high-angle 274 CFM
                                45 deg (canopy reshaping / rim-folding boundary).
  Block 9 (35..39, geom_zone) : Causal permeability localization & geometric apex-vent ablations:
                                crown-only (tau<0.6) vs rim-only (tau>=0.6) 274 CFM at 30 deg, and
                                impermeable canopy with open apex vent d_v/D0=0.08 (30 deg) and
                                d_v/D0=0.14 (30 deg and 0 deg).

Automatically aggregates deep_analysis_summary.{csv,json,md}, deep_analysis_zones_summary.csv,
deep_analysis_pbfsi_passes.csv, deep_analysis_ufsi_segments.csv and packs mail-ready outer
.zip archive(s) (<= 35 MB each, 34.0 MB parts, SHA256SUMS*.txt inside) in transfer_deep_analysis_<JOBID>/
under an atomic POSIX mkdir lock + squeue fallback.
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

STUDY_DIR_NAME = "deep_analysis"
TAG_PREFIX = "deep_analysis"
DEEP_ANGLES: tuple[int, ...] = (0, 10, 20, 30, 45, 50, 60)

# Verified mail-transfer ceiling (2026-12-19): <= 35.0 MB per outer .zip (39 MB rejected;
# 34.5 MB single / 34.0 MB parts passed cleanly with headroom for SHA256SUMS*.txt and ZIP headers).
DEFAULT_LIMIT_BYTES = 34_500_000
DEFAULT_PART_BYTES = 34_000_000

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

DEFAULT_PBFSI_MESH_FACTOR = 1.0
DEFAULT_PBFSI_ITERS = 1400
DEFAULT_PBFSI_PASSES = 14
DEFAULT_PBFSI_MIN_PASSES = 8
DEFAULT_PBFSI_CONV_TOL_MM = 1.5
DEFAULT_PBFSI_MZ_TOL = 0.002
DEFAULT_PBFSI_MAX_STEP_DISP = 0.08
DEFAULT_PBFSI_IQN_MAX_RATIO = 1.0

DEFAULT_UFSI_MESH_FACTOR = 1.0
DEFAULT_UFSI_WARMUP_ITERS = 600
DEFAULT_UFSI_DURATION_A00 = 2.0
DEFAULT_UFSI_DURATION_TILT = 1.5
DEFAULT_UFSI_SEG = 0.05
DEFAULT_UFSI_MAX_CO = 0.35
DEFAULT_UFSI_MAX_DT = 0.001
DEFAULT_UFSI_OUTER = 2
DEFAULT_UFSI_NON_ORTHO = 1
DEFAULT_UFSI_SURFACE_STRIDE = 20
DEFAULT_UFSI_WAKE = 2.0
DEFAULT_UFSI_IQN_MAX_RATIO = 1.0


@dataclass(frozen=True)
class DeepTask:
    index: int
    task_id: str
    group: str                  # "cfm" | "polar" | "verif" | "ddes" | "pbfsi" | "ufsi_ddes" | "ext_env" | "pbfsi_ext" | "geom_zone"
    driver: str                 # "pb" | "pbfsi" | "ufsi2"
    mode: str                   # "rans" | "ddes" | "pbfsi" | "movemesh"
    porosity_key: str
    canopy_model: str           # "wall" | "fabric"
    target_cfm: float
    D: float | None
    Cw: float | None
    c_eff_30ms: float
    angle_deg: int
    mesh_factor: float
    wake_d0: float
    speed_ms: float
    ras_model: str              # "kOmegaSST" | "realizableKE"
    ufsi_turb: str | None       # "ras" | "ddes" | None
    jump_relax: float | None
    eq_relax: float | None
    ramp_iters: int
    rans_iters_override: int | None
    accel: str | None           # "aitken" | "iqn_ils" | None
    fsi_passes: int | None
    ufsi_duration_s: float | None
    pack_vtp_default: bool
    purpose: str
    porosity_zone: str = "full"  # "full" | "crown" | "rim"
    vent_ratio: float = 0.0      # open apex vent d_v/D0 (0 = closed pole)
    use_cords: bool = True       # False disables suspension-cord fvOptions drag


def _porosity_spec(cfm_tag: float) -> tuple[str, str, float, float | None, float | None, float]:
    """Return (key, canopy_model, actual_cfm, D, Cw, c_eff_30ms) using exact Rysev 1981 scaling."""
    if cfm_tag <= 0.0:
        return "p000_wall", "wall", 0.0, None, None, 0.0
    base_cfm = pms.cfm_of(pms.BASE_D, pms.BASE_CW)
    q30 = 0.5 * pms.RHO * pms.SPEED ** 2
    if abs(cfm_tag - base_cfm) < 0.6 or abs(cfm_tag - 274.0) < 0.6:
        D, Cw = pms.BASE_D, pms.BASE_CW
        c_eff = pms.fabric_speed(q30, D, Cw) / pms.SPEED
        return "p274_56011p", "fabric", base_cfm, D, Cw, c_eff
    _f, D, Cw = pms.scale_fabric_law(float(cfm_tag))
    c_eff = pms.fabric_speed(q30, D, Cw) / pms.SPEED
    key = f"p{int(round(cfm_tag)):03d}_cfm"
    return key, "fabric", float(cfm_tag), D, Cw, c_eff


def build_deep_tasks(
    *,
    ddes_wake: float = DEFAULT_PB_DDES_WAKE,
    pbfsi_mesh_factor: float = DEFAULT_PBFSI_MESH_FACTOR,
    pbfsi_passes: int = DEFAULT_PBFSI_PASSES,
    ufsi_mesh_factor: float = DEFAULT_UFSI_MESH_FACTOR,
    ufsi_wake: float = DEFAULT_UFSI_WAKE,
    ufsi_duration_a00: float = DEFAULT_UFSI_DURATION_A00,
    ufsi_duration_tilt: float = DEFAULT_UFSI_DURATION_TILT,
) -> list[DeepTask]:
    """Return the fixed 40-task deep-analysis matrix (indices 0..39)."""
    if int(pbfsi_passes) < 1:
        raise ValueError(f"pbfsi_passes must be >= 1, got {pbfsi_passes!r}")

    # Tuple schema (20 base fields + optional 3-tuple (porosity_zone, vent_ratio, use_cords)):
    # (tid, grp, drv, mode, cfm, ang, mesh, wake, speed, ras, uturb, jrel, erel, ramp, r_it, accel, passes, udur, pvtp, purp, [zone, vent, cords])
    specs: list[tuple[Any, ...]] = [
        # Block 1 (0..5): Full permeability bifurcation curve on native porousBafflePressure (alpha=30 deg)
        (
            "pb_cfm_p020_a30", "cfm", "pb", "rans", 20.0, 30, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0012, 0.45, 600, 3600, None, None, None, False,
            "Native porousBafflePressure RANS at 20 CFM, 30 deg (low-permeability end; ramp=600, 3600 iters)",
        ),
        (
            "pb_cfm_p030_a30", "cfm", "pb", "rans", 30.0, 30, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0020, 0.50, 400, 3000, None, None, None, True,
            "Native porousBafflePressure RANS at 30 CFM, 30 deg (vs 9590 fabricU; ramp=400, 3000 iters)",
        ),
        (
            "pb_cfm_p060_a30", "cfm", "pb", "rans", 60.0, 30, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0060, 0.50, 300, None, None, None, None, False,
            "Native porousBafflePressure RANS at 60 CFM, 30 deg (pre-bifurcation transition branch)",
        ),
        (
            "pb_cfm_p090_a30", "cfm", "pb", "rans", 90.0, 30, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0080, 0.50, 200, None, None, None, None, False,
            "Native porousBafflePressure RANS at 90 CFM, 30 deg (approaching m_z = 0 bifurcation point)",
        ),
        (
            "pb_cfm_p180_a30", "cfm", "pb", "rans", 180.0, 30, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0150, 0.50, 100, None, None, None, None, False,
            "Native porousBafflePressure RANS at 180 CFM, 30 deg (post-bifurcation stabilizing branch)",
        ),
        (
            "pb_cfm_p400_a30", "cfm", "pb", "rans", 400.0, 30, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0300, 0.50, 0, None, None, None, None, False,
            "Native porousBafflePressure RANS at 400 CFM, 30 deg (high-permeability saturation limit)",
        ),
        # Block 2 (6..11): Complete angular polars c_x, c_y, m_z(alpha) for 120 CFM and 274 CFM (56011P)
        (
            "pb_pol_p120_a10", "polar", "pb", "rans", 120.0, 10, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0100, 0.50, 150, None, None, None, None, False,
            "120 CFM native porousBafflePressure polar at 10 deg (small-angle slope dm_z/dalpha)",
        ),
        (
            "pb_pol_p120_a20", "polar", "pb", "rans", 120.0, 20, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0100, 0.50, 150, None, None, None, None, False,
            "120 CFM native porousBafflePressure polar at 20 deg (mid-angle static stability curve)",
        ),
        (
            "pb_pol_p120_a45", "polar", "pb", "rans", 120.0, 45, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0100, 0.50, 150, None, None, None, None, False,
            "120 CFM native porousBafflePressure polar at 45 deg (high-angle trim / stall branch)",
        ),
        (
            "pb_pol_p274_a10", "polar", "pb", "rans", 274.0, 10, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, None, None, None, False,
            "274 CFM (56011P) native porousBafflePressure polar at 10 deg ((dm_z/dalpha)_0 vs H&H / Nosarev)",
        ),
        (
            "pb_pol_p274_a20", "polar", "pb", "rans", 274.0, 20, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, None, None, None, False,
            "274 CFM (56011P) native porousBafflePressure polar at 20 deg (complete 0..60 deg polar)",
        ),
        (
            "pb_pol_p274_a45", "polar", "pb", "rans", 274.0, 45, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, None, None, None, False,
            "274 CFM (56011P) native porousBafflePressure polar at 45 deg (high-angle porous stability)",
        ),
        # Block 3 (12..15): Formal verification (3-grid GCI, realizableKE turbulence sensitivity, V=10 m/s Re/dP)
        (
            "pb_gci_m100_a30", "verif", "pb", "rans", 274.0, 30, 1.00, 0.0, 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, None, None, None, False,
            "GCI coarse grid (m=1.00) at 274 CFM, 30 deg (paired with 9748 m=1.25 and m=1.50)",
        ),
        (
            "pb_gci_m150_a30", "verif", "pb", "rans", 274.0, 30, 1.50, 0.0, 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, None, None, None, False,
            "GCI fine grid (m=1.50, ~1.7M cells) at 274 CFM, 30 deg (formal 3-grid Roache GCI)",
        ),
        (
            "pb_rke_p274_a30", "verif", "pb", "rans", 274.0, 30, 1.25, 0.0, 30.0, "realizableKE", None,
            0.0200, 0.45, 0, None, None, None, None, False,
            "Alternative turbulence closure realizableKE at 274 CFM, 30 deg (eq_relax=0.45 vs kOmegaSST 9748/1)",
        ),
        (
            "pb_vel_v10_p274_a30", "verif", "pb", "rans", 274.0, 30, 1.25, 0.0, 10.0, "kOmegaSST", None,
            0.0100, 0.50, 0, None, None, None, None, True,
            "Velocity / Darcy-Forchheimer nonlinearity test at V=10 m/s (q=61 Pa, C_eff(dP) drop vs 30 m/s)",
        ),
        # Block 4 (16..18): Scale-resolving kOmegaSSTDDES on native porousBafflePressure (ramp=0 for DDES!)
        (
            "pb_ddes_p120_a30", "ddes", "pb", "ddes", 120.0, 30, 1.25, float(ddes_wake), 30.0, "kOmegaSST", None,
            0.0100, 0.50, 0, None, None, None, None, True,
            "Native porousBafflePressure kOmegaSSTDDES at 120 CFM, 30 deg (unsteady bifurcation threshold)",
        ),
        (
            "pb_ddes_p274_a00", "ddes", "pb", "ddes", 274.0, 0, 1.25, float(ddes_wake), 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, None, None, None, True,
            "Native porousBafflePressure kOmegaSSTDDES at 274 CFM, 0 deg (axisymmetric wake & C_x drop)",
        ),
        (
            "pb_ddes_p274_a45", "ddes", "pb", "ddes", 274.0, 45, 1.25, float(ddes_wake), 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, None, None, None, False,
            "Native porousBafflePressure kOmegaSSTDDES at 274 CFM, 45 deg (high-angle unsteady wake vs RANS)",
        ),
        # Block 5 (19..21): Coupled static FSI with full per-pass remeshing on native porousBafflePressure
        (
            "pbfsi_p120_a30", "pbfsi", "pbfsi", "pbfsi", 120.0, 30, float(pbfsi_mesh_factor), 0.0, 30.0, "kOmegaSST", None,
            0.0100, 0.50, 0, None, "iqn_ils", int(pbfsi_passes), None, False,
            "Coupled remeshing FSI on native porousBafflePressure at 120 CFM, 30 deg (IQN-ILS, 14 passes)",
        ),
        (
            "pbfsi_p274_a00", "pbfsi", "pbfsi", "pbfsi", 274.0, 0, float(pbfsi_mesh_factor), 0.0, 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, "aitken", int(pbfsi_passes), None, False,
            "Coupled remeshing FSI on native porousBafflePressure at 274 CFM, 0 deg (inflated Dp/D0 vs 0 CFM)",
        ),
        (
            "pbfsi_p274_a30", "pbfsi", "pbfsi", "pbfsi", 274.0, 30, float(pbfsi_mesh_factor), 0.0, 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, "iqn_ils", int(pbfsi_passes), None, True,
            "Coupled remeshing FSI on native porousBafflePressure at 274 CFM, 30 deg (bypasses 137 mm morph limit)",
        ),
        # Block 6 (22..23): Scale-resolving DDES moving-mesh unsteady FSI
        (
            "ufsi_ddes_imp_a00", "ufsi_ddes", "ufsi2", "movemesh", 0.0, 0, float(ufsi_mesh_factor), float(ufsi_wake), 30.0,
            "kOmegaSST", "ddes", None, None, 0, None, "aitken", None, float(ufsi_duration_a00), False,
            "DDES moving-mesh uFSI at impermeable 0 deg (T=2.0 s, wake=2.0 D0; self-sustained breathing test)",
        ),
        (
            "ufsi_ddes_imp_a30", "ufsi_ddes", "ufsi2", "movemesh", 0.0, 30, float(ufsi_mesh_factor), float(ufsi_wake), 30.0,
            "kOmegaSST", "ddes", None, None, 0, None, "iqn_ils", None, float(ufsi_duration_tilt), False,
            "DDES moving-mesh uFSI at impermeable 30 deg (T=1.5 s, wake=2.0 D0; vortex-shedding + flexible m_z)",
        ),
        # Block 7 (24..32): Extended flight envelope (0..60 deg polars, V=6/50 m/s, no-cords, imp DDES 0 deg)
        (
            "pb_pol_p120_a00", "ext_env", "pb", "rans", 120.0, 0, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0100, 0.50, 150, None, None, None, None, False,
            "120 CFM native porousBafflePressure at 0 deg (completes c_x(0 deg) vs CFM and full 0..60 deg polar)",
        ),
        (
            "pb_pol_p120_a50", "ext_env", "pb", "rans", 120.0, 50, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0100, 0.50, 150, None, None, None, None, False,
            "120 CFM native porousBafflePressure at 50 deg (high-angle stall / collapse boundary)",
        ),
        (
            "pb_pol_p120_a60", "ext_env", "pb", "rans", 120.0, 60, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0100, 0.50, 150, None, None, None, None, False,
            "120 CFM native porousBafflePressure at 60 deg (deep stall boundary matching 274 CFM 60 deg)",
        ),
        (
            "pb_pol_p274_a50", "ext_env", "pb", "rans", 274.0, 50, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, None, None, None, False,
            "274 CFM (56011P) native porousBafflePressure at 50 deg (high-angle permeable stall check)",
        ),
        (
            "pb_pol_p274_a60", "ext_env", "pb", "rans", 274.0, 60, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, None, None, None, False,
            "274 CFM (56011P) native porousBafflePressure at 60 deg (deep stall / rim-unloading limit)",
        ),
        (
            "pb_vel_v06_p274_a30", "ext_env", "pb", "rans", 274.0, 30, 1.25, 0.0, 6.0, "kOmegaSST", None,
            0.0100, 0.50, 0, None, None, None, None, False,
            "Steady-descent Darcy regime at V=6 m/s (q=22 Pa; completes 4-point V=6/10/30/50 m/s curve)",
        ),
        (
            "pb_vel_v50_p274_a30", "ext_env", "pb", "rans", 274.0, 30, 1.25, 0.0, 50.0, "kOmegaSST", None,
            0.0100, 0.50, 0, None, None, None, None, False,
            "Opening-load quadratic Forchheimer regime at V=50 m/s (q=1531 Pa; high-Re / high-dP limit)",
        ),
        (
            "pb_nocords_p274_a30", "ext_env", "pb", "rans", 274.0, 30, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, None, None, None, False,
            "Cord-drag ablation at 274 CFM, 30 deg (--no-cords; isolates nonlinear cord-wake coupling vs 9748/1)",
            "full", 0.0, False,
        ),
        (
            "ddes_imp_a00", "ext_env", "pb", "ddes", 0.0, 0, 1.25, float(ddes_wake), 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, None, None, None, True,
            "Impermeable wall kOmegaSSTDDES at 0 deg (exact same discretization reference for pb_ddes_p274_a00)",
        ),
        # Block 8 (33..34): Extended remeshing FSI (pre-bifurcation 60 CFM & high-angle 274 CFM 45 deg)
        (
            "pbfsi_p060_a30", "pbfsi_ext", "pbfsi", "pbfsi", 60.0, 30, float(pbfsi_mesh_factor), 0.0, 30.0, "kOmegaSST", None,
            0.0040, 0.45, 300, None, "iqn_ils", int(pbfsi_passes), None, False,
            "Coupled remeshing FSI on porousBafflePressure at 60 CFM, 30 deg (pre-bifurcation deformable canopy; ramp=300)",
        ),
        (
            "pbfsi_p274_a45", "pbfsi_ext", "pbfsi", "pbfsi", 274.0, 45, float(pbfsi_mesh_factor), 0.0, 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, "iqn_ils", int(pbfsi_passes), None, False,
            "Coupled remeshing FSI on porousBafflePressure at 274 CFM, 45 deg (high-angle reshaping / rim-folding test)",
        ),
        # Block 9 (35..39): Causal zonal permeability (crown vs rim) & geometric open apex vent ablations
        (
            "pb_zone_crown_p274_a30", "geom_zone", "pb", "rans", 274.0, 30, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0100, 0.45, 0, None, None, None, None, True,
            "Causal ablation: ONLY crown (tau<0.6) permeable 274 CFM, skirt (tau>=0.6) impermeable wall (30 deg)",
            "crown", 0.0, True,
        ),
        (
            "pb_zone_rim_p274_a30", "geom_zone", "pb", "rans", 274.0, 30, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0100, 0.45, 0, None, None, None, None, True,
            "Causal ablation: ONLY skirt/rim (tau>=0.6) permeable 274 CFM, crown (tau<0.6) impermeable wall (30 deg)",
            "rim", 0.0, True,
        ),
        (
            "pb_vent_008_a30", "geom_zone", "pb", "rans", 0.0, 30, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, None, None, None, False,
            "Geometric porosity: impermeable canopy with open apex vent d_v/D0=0.08 (lambda_v~0.66%, 30 deg)",
            "full", 0.08, True,
        ),
        (
            "pb_vent_014_a30", "geom_zone", "pb", "rans", 0.0, 30, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, None, None, None, True,
            "Geometric porosity: impermeable canopy with open apex vent d_v/D0=0.14 (lambda_v~1.98%, 30 deg)",
            "full", 0.14, True,
        ),
        (
            "pb_vent_014_a00", "geom_zone", "pb", "rans", 0.0, 0, 1.25, 0.0, 30.0, "kOmegaSST", None,
            0.0200, 0.50, 0, None, None, None, None, False,
            "Geometric porosity: impermeable canopy with open apex vent d_v/D0=0.14 at 0 deg (c_x loss vs fabric)",
            "full", 0.14, True,
        ),
    ]

    tasks: list[DeepTask] = []
    for idx, sp in enumerate(specs):
        (
            tid, grp, drv, mode, cfm, ang, mesh_f, wake, spd, ras, uturb,
            jrel, erel, ramp, r_it, accel, fpass, udur, pvtp, purp,
        ) = sp[:20]
        pzone, vratio, ucords = sp[20:23] if len(sp) == 23 else ("full", 0.0, True)
        pkey, cmodel, actual_cfm, D, Cw, c_eff = _porosity_spec(float(cfm))
        tasks.append(
            DeepTask(
                index=idx,
                task_id=tid,
                group=grp,
                driver=drv,
                mode=mode,
                porosity_key=pkey,
                canopy_model=cmodel,
                target_cfm=actual_cfm,
                D=D,
                Cw=Cw,
                c_eff_30ms=c_eff,
                angle_deg=int(ang),
                mesh_factor=float(mesh_f),
                wake_d0=float(wake),
                speed_ms=float(spd),
                ras_model=str(ras),
                ufsi_turb=uturb,
                jump_relax=jrel,
                eq_relax=erel,
                ramp_iters=int(ramp),
                rans_iters_override=r_it,
                accel=accel,
                fsi_passes=fpass,
                ufsi_duration_s=udur,
                pack_vtp_default=bool(pvtp),
                purpose=str(purp),
                porosity_zone=str(pzone),
                vent_ratio=float(vratio),
                use_cords=bool(ucords),
            )
        )
    return tasks


def ensure_deep_setup(
    study_root: Path,
    repo: Path,
    *,
    ref_8928: str | None,
    pb_rans_iters: int,
    pb_ddes_duration: float,
    pb_ddes_wake: float,
    pbfsi_mesh_factor: float,
    pbfsi_iters: int,
    pbfsi_passes: int,
    ufsi_mesh_factor: float,
    ufsi_wake: float,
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
        for ang in DEEP_ANGLES:
            rotated = MeanAxisConstraint(mesh, float(ang)).align_initial(mesh.position)
            rotated = rotated - rotated[mesh.confluence[0]]
            seed_name = f"seed_a{ang:02d}.npy"
            seed_path = setup_dir / seed_name
            np.save(seed_path, rotated)
            seeds[str(ang)] = {
                "file": seed_name,
                "sha256": pms.sha256_file(seed_path),
            }

        tasks = build_deep_tasks(
            ddes_wake=pb_ddes_wake,
            pbfsi_mesh_factor=pbfsi_mesh_factor,
            pbfsi_passes=pbfsi_passes,
            ufsi_mesh_factor=ufsi_mesh_factor,
            ufsi_wake=ufsi_wake,
            ufsi_duration_a00=ufsi_duration_a00,
            ufsi_duration_tilt=ufsi_duration_tilt,
        )
        manifest = {
            "study": "deep_analysis_40_tasks",
            "created_utc": pms.utc_now(),
            "D0": pms.D0,
            "S0": pms.S0,
            "V_ref": pms.SPEED,
            "rho": pms.RHO,
            "nu": pms.NU,
            "cord_mm": pms.CORD_MM,
            "cord_cd": pms.CORD_CD,
            "turbulence_length_m": pms.TURBULENCE_LENGTH,
            "pb_rans_iters": pb_rans_iters,
            "pb_ddes_duration": pb_ddes_duration,
            "pb_ddes_wake": pb_ddes_wake,
            "pbfsi_mesh_factor": pbfsi_mesh_factor,
            "pbfsi_iters": pbfsi_iters,
            "pbfsi_passes": pbfsi_passes,
            "ufsi_mesh_factor": ufsi_mesh_factor,
            "ufsi_wake": ufsi_wake,
            "ufsi_duration_a00": ufsi_duration_a00,
            "ufsi_duration_tilt": ufsi_duration_tilt,
            "ufsi_seg": ufsi_seg,
            "mail_limit_bytes": DEFAULT_LIMIT_BYTES,
            "mail_part_bytes": DEFAULT_PART_BYTES,
            "angles_deg": list(DEEP_ANGLES),
            "geometry_provenance": prov,
            "reference_a00_sha256": pms.sha256_file(ref_a00_path),
            "seeds": seeds,
            "tasks": [asdict(t) for t in tasks],
        }
        pms.atomic_write_json(manifest_path, manifest)
        return manifest
    finally:
        pms.release_mkdir_lock(lock_dir)


def build_deep_command(
    repo: Path,
    python_exe: str,
    task: DeepTask,
    seed_path: Path,
    case_dir: Path,
    *,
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
    pbfsi_iters: int = DEFAULT_PBFSI_ITERS,
    pbfsi_min_passes: int = DEFAULT_PBFSI_MIN_PASSES,
    pbfsi_conv_tol_mm: float = DEFAULT_PBFSI_CONV_TOL_MM,
    pbfsi_mz_tol: float = DEFAULT_PBFSI_MZ_TOL,
    pbfsi_max_step_disp: float = DEFAULT_PBFSI_MAX_STEP_DISP,
    pbfsi_iqn_max_ratio: float = DEFAULT_PBFSI_IQN_MAX_RATIO,
    ufsi_warmup_iters: int = DEFAULT_UFSI_WARMUP_ITERS,
    ufsi_seg: float = DEFAULT_UFSI_SEG,
    ufsi_max_co: float = DEFAULT_UFSI_MAX_CO,
    ufsi_max_dt: float = DEFAULT_UFSI_MAX_DT,
    ufsi_outer: int = DEFAULT_UFSI_OUTER,
    ufsi_non_ortho: int = DEFAULT_UFSI_NON_ORTHO,
    ufsi_surface_stride: int = DEFAULT_UFSI_SURFACE_STRIDE,
    ufsi_iqn_max_ratio: float = DEFAULT_UFSI_IQN_MAX_RATIO,
    cores: int | None = None,
) -> list[str]:
    """Construct exact CLI command for pb, pbfsi, or ufsi2 drivers."""
    n_cores = int(cores if cores is not None else os.environ.get("SLURM_NTASKS", "72"))

    if task.driver == "pb":
        if task.canopy_model == "wall":
            fab_str = "0,0"
        elif task.D is not None and task.Cw is not None:
            fab_str = f"{task.D:.6g},{task.Cw:.6g}"
        else:
            raise ValueError(f"porousBafflePressure task {task.task_id} requires D and Cw")
        jrel = task.jump_relax if jump_relax_override is None else float(jump_relax_override)
        erel = task.eq_relax if eq_relax_override is None else float(eq_relax_override)
        if task.mode == "ddes":
            iters = pb_ddes_warmup_iters
        elif task.rans_iters_override is not None:
            iters = max(int(pb_rans_iters), int(task.rans_iters_override))
        else:
            iters = pb_rans_iters
        cmd = [
            python_exe,
            "-B",
            "-u",
            str(repo / "coupled" / "porous_baffle_driver.py"),
            "--work-dir", str(case_dir),
            "--seed", str(seed_path),
            "--angle", str(task.angle_deg),
            "--fabric", fab_str,
            "--mode", task.mode,
            "--speed", f"{task.speed_ms:g}",
            "--ras-model", task.ras_model,
            "--mesh", f"{task.mesh_factor:g}",
            "--wake", f"{task.wake_d0:g}",
            "--iters", str(int(iters)),
            "--eq-relax", f"{erel:g}",
            "--jump-relax", f"{jrel:g}",
            "--non-ortho", "2",
            "--cores", str(n_cores),
        ]
        if task.porosity_zone != "full":
            cmd.extend(["--porosity-zone", task.porosity_zone])
        if task.vent_ratio > 0.0:
            cmd.extend(["--vent-ratio", f"{task.vent_ratio:g}"])
        if not task.use_cords:
            cmd.append("--no-cords")
        if task.mode == "rans" and task.ramp_iters > 0:
            cmd.extend(["--ramp-iters", str(int(task.ramp_iters))])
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

    if task.driver == "pbfsi":
        if task.D is None or task.Cw is None or task.fsi_passes is None or task.accel is None:
            raise ValueError(f"pbfsi task {task.task_id} missing fabric/passes/accel")
        jrel = task.jump_relax if jump_relax_override is None else float(jump_relax_override)
        erel = task.eq_relax if eq_relax_override is None else float(eq_relax_override)
        cmd = [
            python_exe,
            "-B",
            "-u",
            str(repo / "coupled" / "porous_baffle_fsi.py"),
            "--work-dir", str(case_dir),
            "--seed", str(seed_path),
            "--angle", str(task.angle_deg),
            "--fabric", f"{task.D:.6g},{task.Cw:.6g}",
            "--speed", f"{task.speed_ms:g}",
            "--ras-model", task.ras_model,
            "--mesh", f"{task.mesh_factor:g}",
            "--wake", f"{task.wake_d0:g}",
            "--iters", str(int(pbfsi_iters)),
            "--eq-relax", f"{erel:g}",
            "--jump-relax", f"{jrel:g}",
            "--non-ortho", "2",
            "--passes", str(int(task.fsi_passes)),
            "--min-passes", str(int(pbfsi_min_passes)),
            "--conv-tol-mm", f"{pbfsi_conv_tol_mm:g}",
            "--mz-tol", f"{pbfsi_mz_tol:g}",
            "--accel", task.accel,
            "--iqn-max-ratio", f"{pbfsi_iqn_max_ratio:g}",
            "--max-step-disp", f"{pbfsi_max_step_disp:g}",
            "--cores", str(n_cores),
        ]
        if task.ramp_iters > 0:
            cmd.extend(["--ramp-iters", str(int(task.ramp_iters))])
        return cmd

    if task.driver == "ufsi2":
        if task.accel is None or task.ufsi_duration_s is None:
            raise ValueError(f"ufsi2 task {task.task_id} missing accel or ufsi_duration_s")
        cmd = [
            python_exe,
            "-B",
            "-u",
            str(repo / "coupled" / "unsteady_morph_fsi.py"),
            "--work-dir", str(case_dir),
            "--seed", str(seed_path),
            "--angle", str(task.angle_deg),
            "--mesh", f"{task.mesh_factor:g}",
            "--wake", f"{task.wake_d0:g}",
            "--warmup-iters", str(int(ufsi_warmup_iters)),
            "--duration", f"{task.ufsi_duration_s:g}",
            "--seg", f"{ufsi_seg:g}",
            "--max-co", f"{ufsi_max_co:g}",
            "--max-dt", f"{ufsi_max_dt:g}",
            "--outer", str(int(ufsi_outer)),
            "--non-ortho", str(int(ufsi_non_ortho)),
            "--surface-stride", str(int(ufsi_surface_stride)),
            "--ufsi-accel", task.accel,
            "--iqn-max-ratio", f"{ufsi_iqn_max_ratio:g}",
            "--morph-mode", "movemesh",
            "--turb", str(task.ufsi_turb or "ras"),
            "--cores", str(n_cores),
        ]
        if task.canopy_model == "fabric":
            if task.D is None or task.Cw is None:
                raise ValueError(f"Missing fabric coefficients for {task.task_id}")
            cmd.extend(["--fabric", f"{task.D:.6g},{task.Cw:.6g}"])
        return cmd

    raise ValueError(f"Unknown task driver: {task.driver!r}")


def run_deep_task(
    repo: Path,
    study_root: Path,
    task: DeepTask,
    *,
    python_exe: str,
    ref_8928: str | None,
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
    pbfsi_mesh_factor: float,
    pbfsi_iters: int,
    pbfsi_passes: int,
    pbfsi_min_passes: int,
    pbfsi_conv_tol_mm: float,
    pbfsi_mz_tol: float,
    pbfsi_max_step_disp: float,
    pbfsi_iqn_max_ratio: float,
    ufsi_mesh_factor: float,
    ufsi_wake: float,
    ufsi_warmup_iters: int,
    ufsi_duration_a00: float,
    ufsi_duration_tilt: float,
    ufsi_seg: float,
    ufsi_max_co: float,
    ufsi_max_dt: float,
    ufsi_outer: int,
    ufsi_non_ortho: int,
    ufsi_surface_stride: int,
    ufsi_iqn_max_ratio: float,
    retry_on_blowup: bool,
    dry_run: bool,
    term_flag: dict[str, bool],
) -> dict[str, Any]:
    t0 = time.monotonic()
    manifest = ensure_deep_setup(
        study_root,
        repo,
        ref_8928=ref_8928,
        pb_rans_iters=pb_rans_iters,
        pb_ddes_duration=pb_ddes_duration,
        pb_ddes_wake=pb_ddes_wake,
        pbfsi_mesh_factor=pbfsi_mesh_factor,
        pbfsi_iters=pbfsi_iters,
        pbfsi_passes=pbfsi_passes,
        ufsi_mesh_factor=ufsi_mesh_factor,
        ufsi_wake=ufsi_wake,
        ufsi_duration_a00=ufsi_duration_a00,
        ufsi_duration_tilt=ufsi_duration_tilt,
        ufsi_seg=ufsi_seg,
    )
    seed_path = study_root / "setup" / manifest["seeds"][str(task.angle_deg)]["file"]
    case_dir = study_root / "cases" / task.task_id
    case_dir.mkdir(parents=True, exist_ok=True)

    cmd = build_deep_command(
        repo,
        python_exe,
        task,
        seed_path,
        case_dir,
        pb_rans_iters=pb_rans_iters,
        pb_ddes_warmup_iters=pb_ddes_warmup_iters,
        pb_ddes_duration=pb_ddes_duration,
        pb_ddes_avg_start=pb_ddes_avg_start,
        pb_ddes_sample_interval=pb_ddes_sample_interval,
        pb_ddes_max_co=pb_ddes_max_co,
        pb_ddes_max_dt=pb_ddes_max_dt,
        pb_ddes_outer=pb_ddes_outer,
        pb_ddes_non_ortho=pb_ddes_non_ortho,
        pbfsi_iters=pbfsi_iters,
        pbfsi_min_passes=pbfsi_min_passes,
        pbfsi_conv_tol_mm=pbfsi_conv_tol_mm,
        pbfsi_mz_tol=pbfsi_mz_tol,
        pbfsi_max_step_disp=pbfsi_max_step_disp,
        pbfsi_iqn_max_ratio=pbfsi_iqn_max_ratio,
        ufsi_warmup_iters=ufsi_warmup_iters,
        ufsi_seg=ufsi_seg,
        ufsi_max_co=ufsi_max_co,
        ufsi_max_dt=ufsi_max_dt,
        ufsi_outer=ufsi_outer,
        ufsi_non_ortho=ufsi_non_ortho,
        ufsi_surface_stride=ufsi_surface_stride,
        ufsi_iqn_max_ratio=ufsi_iqn_max_ratio,
    )

    if dry_run:
        subprocess.run([*cmd, "--dry-run"], cwd=case_dir, check=True)
        print(f"[DRY-RUN] task[{task.index:02d}] {task.task_id} ({task.group}/{task.driver}): {' '.join(cmd)}", flush=True)
        return {
            "task_id": task.index,
            "label": task.task_id,
            "group": task.group,
            "driver": task.driver,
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
        f"[START] task[{task.index:02d}] {task.task_id} | group={task.group} drv={task.driver} "
        f"mode={task.mode} CFM={task.target_cfm:.1f} alpha={task.angle_deg} deg "
        f"m={task.mesh_factor:g} V={task.speed_ms:g}m/s ras={task.ras_model}",
        flush=True,
    )
    rc = pms.run_child_with_sigterm(cmd, cwd=case_dir, env=env, log_path=case_dir / "driver.log", term_flag=term_flag)

    retry_used = False
    jrel_used = task.jump_relax
    erel_used = task.eq_relax

    # Gentle jump-relaxation retry for pb tasks if solver diverges on attempt 1
    if rc != 0 and not term_flag["triggered"] and retry_on_blowup and task.driver == "pb":
        cand_jrel = max(1e-4, float(jrel_used or 0.02) * 0.5)
        cand_erel = min(float(erel_used or 0.5), 0.40)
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
        cmd_retry = build_deep_command(
            repo,
            python_exe,
            task,
            seed_path,
            case_dir,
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
    if task.driver == "pb":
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
    elif task.driver == "pbfsi":
        fsi_p = case_dir / "out" / "fsi_summary.json"
        if fsi_p.is_file():
            fsum = json.loads(fsi_p.read_text(encoding="utf-8"))
            if fsum.get("status") in {"partial_failed", "timeout_sigterm"}:
                status = str(fsum["status"])
            diag_extra.update({
                k: fsum.get(k)
                for k in (
                    "cells", "passes_completed", "converged",
                    "cx_total", "cy_total", "mz_total",
                    "last3_cx_mean", "last3_mz_mean", "last3_mz_std",
                    "mean_Un_ms", "flux_m3s", "law_median_rel_err",
                    "mz_windward_rim", "cp_out_windward_rim", "dcp_windward_rim",
                    "final_dp_d0", "final_gap_mean_mm", "final_cum_disp_mm", "max_cum_disp_mm",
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
                "ufsi_2nd_half_dp_d0_std": usum.get("second_half_dp_d0_std"),
                "ufsi_2nd_half_dp_freq_hz": usum.get("second_half_dp_freq_hz"),
                "ufsi_2nd_half_dp_strouhal": usum.get("second_half_dp_strouhal"),
                "ufsi_breakdown": usum.get("morph_breakdown"),
            })

    elapsed = round(time.monotonic() - t0, 2)
    meta = {
        "task_id": task.index,
        "label": task.task_id,
        "group": task.group,
        "driver": task.driver,
        "mode": task.mode,
        "porosity_key": task.porosity_key,
        "canopy_model": task.canopy_model,
        "target_cfm": task.target_cfm,
        "angle_deg": task.angle_deg,
        "mesh_factor": task.mesh_factor,
        "wake_d0": task.wake_d0,
        "speed_ms": task.speed_ms,
        "ras_model": task.ras_model,
        "ufsi_turb": task.ufsi_turb,
        "jump_relax_used": jrel_used,
        "eq_relax_used": erel_used,
        "accel": task.accel,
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


def collect_deep_study(study_root: Path) -> dict[str, Any]:
    """Aggregate all 40 tasks across 9 blocks into CSV, JSON, and Markdown tables."""
    tasks = build_deep_tasks()
    summary_rows: list[dict[str, Any]] = []
    zone_rows: list[dict[str, Any]] = []
    pbfsi_pass_rows: list[dict[str, Any]] = []
    ufsi_seg_rows: list[dict[str, Any]] = []

    for task in tasks:
        cdir = study_root / "cases" / task.task_id
        meta_p = cdir / "task_meta.json"
        pb_p = cdir / "out" / "porous_baffle_summary.json"
        fsi_sum_p = cdir / "out" / "fsi_summary.json"
        fsi_hist_p = cdir / "out" / "fsi_history.json"
        zones_p = cdir / "out" / "porosity_zones.json"
        ufsi_sum_p = cdir / "out" / "ufsi_summary.json"
        ufsi_hist_p = cdir / "out" / "ufsi_history.json"

        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        psum = json.loads(pb_p.read_text(encoding="utf-8")) if pb_p.is_file() else {}
        fsum = json.loads(fsi_sum_p.read_text(encoding="utf-8")) if fsi_sum_p.is_file() else {}
        fhist = json.loads(fsi_hist_p.read_text(encoding="utf-8")) if fsi_hist_p.is_file() else []
        zpayload = json.loads(zones_p.read_text(encoding="utf-8")) if zones_p.is_file() else {}
        zsum = zpayload.get("summary", {})
        usum = json.loads(ufsi_sum_p.read_text(encoding="utf-8")) if ufsi_sum_p.is_file() else {}
        uhist = json.loads(ufsi_hist_p.read_text(encoding="utf-8")) if ufsi_hist_p.is_file() else []

        if task.driver == "pb":
            cx_v = psum.get("cx_total")
            cy_v = psum.get("cy_total")
            mz_v = psum.get("mz_total")
            mz_sd = psum.get("ddes_mz_std")
            un_v = psum.get("mean_Un_ms")
            fl_v = psum.get("flux_m3s")
            lerr = psum.get("law_median_rel_err")
            cells_v = psum.get("cells")
        elif task.driver == "pbfsi":
            cx_v = fsum.get("cx_total")
            cy_v = fsum.get("cy_total")
            mz_v = fsum.get("mz_total")
            mz_sd = fsum.get("last3_mz_std")
            un_v = fsum.get("mean_Un_ms")
            fl_v = fsum.get("flux_m3s")
            lerr = fsum.get("law_median_rel_err")
            cells_v = fsum.get("cells")
        else:
            cx_v = usum.get("second_half_cx_mean")
            cy_v = None
            mz_v = usum.get("second_half_mz_mean")
            mz_sd = usum.get("second_half_mz_std")
            un_v = usum.get("second_half_fabric_Un_ms")
            fl_v = usum.get("second_half_fabric_flux_m3s")
            lerr = None
            cells_v = (usum.get("base_checkmesh") or {}).get("cells")

        rec: dict[str, Any] = {
            "index": task.index,
            "task_id": task.task_id,
            "group": task.group,
            "driver": task.driver,
            "mode": task.mode,
            "target_cfm": round(task.target_cfm, 2),
            "porosity_zone": task.porosity_zone,
            "vent_ratio": task.vent_ratio,
            "cords_enabled": task.use_cords,
            "angle_deg": task.angle_deg,
            "mesh_factor": task.mesh_factor,
            "wake_d0": task.wake_d0,
            "speed_ms": task.speed_ms,
            "ras_model": task.ufsi_turb or task.ras_model,
            "status": meta.get("status", "missing"),
            "rc": meta.get("rc"),
            "retry_used": meta.get("retry_used", False),
            "elapsed_s": meta.get("elapsed_s"),
            "cells": cells_v,
            "cx": cx_v,
            "cy": cy_v,
            "mz": mz_v,
            "mz_std": mz_sd,
            "wetted_area_m2": psum.get("wetted_area_m2") or zsum.get("wetted_area_m2"),
            "porous_area_m2": psum.get("porous_area_m2") or zsum.get("porous_area_m2"),
            "wall_area_m2": psum.get("wall_area_m2") or zsum.get("wall_area_m2"),
            "cx_porous": psum.get("cx_porous") or zsum.get("cx_porous"),
            "mz_porous": psum.get("mz_porous") or zsum.get("mz_porous"),
            "cx_wall": psum.get("cx_wall") or zsum.get("cx_wall"),
            "mz_wall": psum.get("mz_wall") or zsum.get("mz_wall"),
            "vent_area_fraction": psum.get("vent_area_fraction"),
            "mean_Un_ms": un_v,
            "flux_m3s": fl_v,
            "law_median_rel_err": lerr,
            "mz_windward_rim": zsum.get("mz_windward_rim"),
            "cp_out_windward_rim": zsum.get("cp_out_windward_rim"),
            "dcp_windward_rim": zsum.get("dcp_windward_rim"),
            "ddes_freq_hz": psum.get("ddes_freq_hz"),
            "ddes_strouhal": psum.get("ddes_strouhal"),
            "fsi_passes": fsum.get("passes_completed"),
            "fsi_converged": fsum.get("converged"),
            "fsi_dp_d0": fsum.get("final_dp_d0"),
            "fsi_gap_mean_mm": fsum.get("final_gap_mean_mm"),
            "fsi_max_disp_mm": fsum.get("max_cum_disp_mm"),
            "ufsi_segments": usum.get("segments_completed"),
            "ufsi_last_time_s": usum.get("last_time_s"),
            "ufsi_max_disp_mm": usum.get("max_cum_disp_mm"),
            "ufsi_max_non_ortho": usum.get("max_observed_non_ortho"),
            "ufsi_max_skewness": usum.get("max_observed_skewness"),
            "ufsi_dp_d0_mean": usum.get("second_half_dp_d0_mean"),
            "ufsi_dp_d0_std": usum.get("second_half_dp_d0_std"),
            "ufsi_dp_freq_hz": usum.get("second_half_dp_freq_hz"),
            "ufsi_dp_strouhal": usum.get("second_half_dp_strouhal"),
        }
        summary_rows.append(rec)

        for zb in zpayload.get("bands", []):
            zone_rows.append({
                "index": task.index,
                "task_id": task.task_id,
                "group": task.group,
                "mode": task.mode,
                "target_cfm": round(task.target_cfm, 2),
                "angle_deg": task.angle_deg,
                "speed_ms": task.speed_ms,
                **zb,
            })

        for pr in fhist:
            iqd = pr.get("iqn_diag") or {}
            pbfsi_pass_rows.append({
                "index": task.index,
                "task_id": task.task_id,
                "target_cfm": round(task.target_cfm, 2),
                "angle_deg": task.angle_deg,
                "accel": task.accel,
                "pass": pr.get("pass"),
                "cx_total": pr.get("cx_total"),
                "cy_total": pr.get("cy_total"),
                "mz_total": pr.get("mz_total"),
                "mean_Un_ms": pr.get("mean_Un_ms"),
                "flux_m3s": pr.get("flux_m3s"),
                "law_median_rel_err": pr.get("law_median_rel_err"),
                "dp_d0": pr.get("dp_d0"),
                "gap_mean_mm": pr.get("gap_mean_mm"),
                "step_max_disp_mm": pr.get("step_max_disp_mm"),
                "cum_max_disp_mm": pr.get("cum_max_disp_mm"),
                "omega_eff": pr.get("omega_eff"),
                "iqn_method": iqd.get("method"),
                "checkmesh_ok": pr.get("checkmesh_ok"),
                "max_non_ortho": pr.get("max_non_ortho"),
                "max_skewness": pr.get("max_skewness"),
                "retry_used": pr.get("retry_used"),
            })

        for seg_r in uhist:
            iqd = seg_r.get("iqn_diag") or {}
            ufsi_seg_rows.append({
                "index": task.index,
                "task_id": task.task_id,
                "target_cfm": round(task.target_cfm, 2),
                "angle_deg": task.angle_deg,
                "ufsi_turb": task.ufsi_turb,
                "accel": task.accel,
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
            })

    if summary_rows:
        with (study_root / "deep_analysis_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
    if zone_rows:
        with (study_root / "deep_analysis_zones_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(zone_rows[0].keys()))
            w.writeheader()
            w.writerows(zone_rows)
    if pbfsi_pass_rows:
        with (study_root / "deep_analysis_pbfsi_passes.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pbfsi_pass_rows[0].keys()))
            w.writeheader()
            w.writerows(pbfsi_pass_rows)
    if ufsi_seg_rows:
        with (study_root / "deep_analysis_ufsi_segments.csv").open("w", newline="", encoding="utf-8") as fh:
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
    pms.atomic_write_json(study_root / "deep_analysis_summary.json", payload)

    def fmt(v: Any, spec: str = ".4f") -> str:
        return "-" if v is None else format(float(v), spec)

    md = [
        "# Deep-Analysis 40-Task Campaign Summary",
        "",
        f"- Generated UTC: `{payload['created_utc']}`",
        f"- Completed (OK / morph_limit_reached): **{payload['n_ok']} / {payload['n_tasks']}**",
        "",
        "| # | Task | Group | Mode | CFM | alpha | m | V | Status | c_x | m_z (std) | Un m/s | Notes |",
        "|---:|---|---|---|---:|---:|---:|---:|---|---:|---|---:|---|",
    ]
    for r in summary_rows:
        mz_str = fmt(r["mz"], "+.4f") if r["mz_std"] is None else f"{r['mz']:+.4f} ({r['mz_std']:.4f})"
        if r["fsi_passes"] is not None:
            note = f"{r['fsi_passes']}p, Dp/D0={fmt(r['fsi_dp_d0'], '.4f')}, disp={fmt(r['fsi_max_disp_mm'], '.1f')}mm"
        elif r["ufsi_segments"] is not None:
            note = f"{r['ufsi_segments']}seg, disp={fmt(r['ufsi_max_disp_mm'], '.1f')}mm, sk={fmt(r['ufsi_max_skewness'], '.2f')}"
        elif r["ddes_freq_hz"] is not None:
            note = f"f={fmt(r['ddes_freq_hz'], '.2f')}Hz (Sh={fmt(r['ddes_strouhal'], '.3f')})"
        elif r["porosity_zone"] != "full":
            note = f"zone={r['porosity_zone']}"
        elif r["vent_ratio"] > 0.0:
            note = f"vent={r['vent_ratio']:.2f} D0"
        elif not r["cords_enabled"]:
            note = "no-cords"
        else:
            note = r["ras_model"]
        md.append(
            f"| {r['index']} | `{r['task_id']}` | `{r['group']}` | `{r['mode']}` | "
            f"{fmt(r['target_cfm'], '.1f')} | {r['angle_deg']} | {fmt(r['mesh_factor'], '.2f')} | "
            f"{fmt(r['speed_ms'], '.0f')} | `{r['status']}` | {fmt(r['cx'], '.4f')} | "
            f"{mz_str} | {fmt(r['mean_Un_ms'], '.2f')} | {note} |"
        )
    (study_root / "deep_analysis_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


def want_file_deep(
    rel_posix: str,
    name: str,
    *,
    include_vtp: bool,
    vtp_task_ids: set[str],
    include_all_vtp: bool = False,
) -> bool:
    low = name.lower()
    if any(low.endswith(ext) for ext in pms.SKIP_EXTS):
        return False
    _, ext = os.path.splitext(name)
    if ext.lower() in pms.KEEP_EXTS:
        return True
    if name in pms.KEEP_NAMES or name.startswith("log.") or name.endswith(".log"):
        return True
    if "/system/" in rel_posix or "/final_system/" in rel_posix:
        return True
    for pp_keep in (
        "/postProcessing/forces",
        "/postProcessing/cords",
        "/postProcessing/canopyFlux",
        "/postProcessing/pMaster",
        "/postProcessing/pSlave",
    ):
        if pp_keep in rel_posix:
            return True
    if name in {"master.vtp", "slave.vtp", "master_wall.vtp", "slave_wall.vtp"} and (
        "/postProcessing/surfacePressure/" in rel_posix
        or "/postProcessing/surfacePressureMean/" in rel_posix
        or "/out/final_vtp/" in rel_posix
    ):
        if include_all_vtp:
            return True
        if include_vtp and any(f"/cases/{tid}/" in rel_posix for tid in vtp_task_ids):
            return True
    return False


def build_deep_archive(
    repo: Path,
    study_root: Path,
    job_id: str,
    tag: str,
    *,
    limit_bytes: int = DEFAULT_LIMIT_BYTES,
    part_bytes: int = DEFAULT_PART_BYTES,
    include_vtp: bool = True,
    include_all_vtp: bool = False,
) -> list[Path]:
    """Collect summaries, sacct, CHAIN_STATUS, and pack mail-ready outer .zip <= 35 MB."""
    collect_deep_study(study_root)
    state_dir = study_root / ".state"
    vtp_task_ids = {t.task_id for t in build_deep_tasks() if t.pack_vtp_default}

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
                if want_file_deep(
                    rel,
                    fn,
                    include_vtp=include_vtp,
                    vtp_task_ids=vtp_task_ids,
                    include_all_vtp=include_all_vtp,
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
                f"grp={str(row.get('group', '?')):<9} mode={str(row.get('mode', '?')):<8} "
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
            f"mail_limit_bytes={limit_bytes}",
            f"mail_part_bytes={part_bytes}",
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
            f"include_vtp={int(include_vtp)}\ninclude_all_vtp={int(include_all_vtp)}\n"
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
        print("Do NOT unpack outer .zip on work PC; email each .zip (<= 35 MB) as a single attachment.", flush=True)
        for zp in final_paths:
            print(f"  {zp.relative_to(repo)}  ({zp.stat().st_size:,} B = {zp.stat().st_size/1e6:.2f} MB)  sha256={pms.sha256_file(zp)}", flush=True)
        return final_paths
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def finalize_deep_and_maybe_pack(
    repo: Path,
    study_root: Path,
    job_id: str,
    task_id: int,
    expected_tasks: int,
    done_record: dict[str, Any],
    *,
    limit_bytes: int = DEFAULT_LIMIT_BYTES,
    part_bytes: int = DEFAULT_PART_BYTES,
    include_vtp: bool = True,
    include_all_vtp: bool = False,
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
        paths = build_deep_archive(
            repo,
            study_root,
            job_id,
            tag,
            limit_bytes=limit_bytes,
            part_bytes=part_bytes,
            include_vtp=include_vtp,
            include_all_vtp=include_all_vtp,
        )
        pms.atomic_write_json(marker, {"packed_utc": pms.utc_now(), "trigger_task": task_id, "reason": reason})
        return paths
    finally:
        pms.release_mkdir_lock(lock_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Deep-analysis 40-task cluster campaign")
    ap.add_argument("--repo", default=str(HERE.parent))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--job-id", default=os.environ.get("SLURM_ARRAY_JOB_ID", "local"))
    ap.add_argument("--task-id", type=int, default=None)
    ap.add_argument("--expected-tasks", type=int, default=None)
    ap.add_argument("--ref-8928", default=None)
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
    ap.add_argument("--pbfsi-mesh-factor", type=float, default=float(os.environ.get("PBFSI_MESH_FACTOR", str(DEFAULT_PBFSI_MESH_FACTOR))))
    ap.add_argument("--pbfsi-iters", type=int, default=int(os.environ.get("PBFSI_ITERS", str(DEFAULT_PBFSI_ITERS))))
    ap.add_argument("--pbfsi-passes", type=int, default=int(os.environ.get("PBFSI_PASSES", str(DEFAULT_PBFSI_PASSES))))
    ap.add_argument("--pbfsi-min-passes", type=int, default=int(os.environ.get("PBFSI_MIN_PASSES", str(DEFAULT_PBFSI_MIN_PASSES))))
    ap.add_argument("--pbfsi-conv-tol-mm", type=float, default=float(os.environ.get("PBFSI_CONV_TOL_MM", str(DEFAULT_PBFSI_CONV_TOL_MM))))
    ap.add_argument("--pbfsi-mz-tol", type=float, default=float(os.environ.get("PBFSI_MZ_TOL", str(DEFAULT_PBFSI_MZ_TOL))))
    ap.add_argument("--pbfsi-max-step-disp", type=float, default=float(os.environ.get("PBFSI_MAX_STEP_DISP", str(DEFAULT_PBFSI_MAX_STEP_DISP))))
    ap.add_argument("--pbfsi-iqn-max-ratio", type=float, default=float(os.environ.get("PBFSI_IQN_MAX_RATIO", str(DEFAULT_PBFSI_IQN_MAX_RATIO))))
    ap.add_argument("--ufsi-mesh-factor", type=float, default=float(os.environ.get("UFSI_MESH_FACTOR", str(DEFAULT_UFSI_MESH_FACTOR))))
    ap.add_argument("--ufsi-wake", type=float, default=float(os.environ.get("UFSI_WAKE", str(DEFAULT_UFSI_WAKE))))
    ap.add_argument("--ufsi-warmup-iters", type=int, default=int(os.environ.get("UFSI_WARMUP_ITERS", str(DEFAULT_UFSI_WARMUP_ITERS))))
    ap.add_argument("--ufsi-duration-a00", type=float, default=float(os.environ.get("UFSI_DURATION_A00", str(DEFAULT_UFSI_DURATION_A00))))
    ap.add_argument("--ufsi-duration-tilt", type=float, default=float(os.environ.get("UFSI_DURATION_TILT", str(DEFAULT_UFSI_DURATION_TILT))))
    ap.add_argument("--ufsi-seg", type=float, default=float(os.environ.get("UFSI_SEG", str(DEFAULT_UFSI_SEG))))
    ap.add_argument("--ufsi-max-co", type=float, default=float(os.environ.get("UFSI_MAX_CO", str(DEFAULT_UFSI_MAX_CO))))
    ap.add_argument("--ufsi-max-dt", type=float, default=float(os.environ.get("UFSI_MAX_DT", str(DEFAULT_UFSI_MAX_DT))))
    ap.add_argument("--ufsi-outer", type=int, default=int(os.environ.get("UFSI_OUTER", str(DEFAULT_UFSI_OUTER))))
    ap.add_argument("--ufsi-non-ortho", type=int, default=int(os.environ.get("UFSI_NON_ORTHO", str(DEFAULT_UFSI_NON_ORTHO))))
    ap.add_argument("--ufsi-surface-stride", type=int, default=int(os.environ.get("UFSI_SURFACE_STRIDE", str(DEFAULT_UFSI_SURFACE_STRIDE))))
    ap.add_argument("--ufsi-iqn-max-ratio", type=float, default=float(os.environ.get("UFSI_IQN_MAX_RATIO", str(DEFAULT_UFSI_IQN_MAX_RATIO))))
    ap.add_argument("--no-retry", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--collect-only", action="store_true")
    ap.add_argument("--pack-only", action="store_true")
    ap.add_argument("--no-vtp", action="store_true", default=(os.environ.get("PACK_INCLUDE_VTP", "1") == "0"))
    ap.add_argument("--include-all-vtp", action="store_true", default=(os.environ.get("PACK_INCLUDE_ALL_VTP", "0") == "1"))
    ap.add_argument("--limit-bytes", type=int, default=int(os.environ.get("MAIL_LIMIT_BYTES", str(DEFAULT_LIMIT_BYTES))))
    ap.add_argument("--part-bytes", type=int, default=int(os.environ.get("MAIL_PART_BYTES", str(DEFAULT_PART_BYTES))))
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo = Path(args.repo).resolve()
    tasks = build_deep_tasks(
        ddes_wake=args.pb_ddes_wake,
        pbfsi_mesh_factor=args.pbfsi_mesh_factor,
        pbfsi_passes=args.pbfsi_passes,
        ufsi_mesh_factor=args.ufsi_mesh_factor,
        ufsi_wake=args.ufsi_wake,
        ufsi_duration_a00=args.ufsi_duration_a00,
        ufsi_duration_tilt=args.ufsi_duration_tilt,
    )

    if args.list:
        print(f"Deep-analysis cluster campaign ({len(tasks)} tasks, mail ceiling <= {args.limit_bytes/1e6:.1f} MB):")
        for t in tasks:
            if t.driver == "pb":
                extras = []
                if t.porosity_zone != "full":
                    extras.append(f"zone={t.porosity_zone}")
                if t.vent_ratio > 0.0:
                    extras.append(f"vent={t.vent_ratio:g}")
                if not t.use_cords:
                    extras.append("no-cords")
                ex_s = (" " + " ".join(extras)) if extras else ""
                info = f"pb {t.mode} m={t.mesh_factor:g} V={t.speed_ms:g} {t.ras_model}{ex_s}"
            elif t.driver == "pbfsi":
                info = f"pbfsi {t.fsi_passes}p ({t.accel}) m={t.mesh_factor:g}"
            else:
                info = f"ufsi2 {t.ufsi_turb} {t.ufsi_duration_s:g}s ({t.accel})"
            print(
                f"  [{t.index:02d}] {t.task_id:<22} grp={t.group:<9} CFM={t.target_cfm:5.1f} "
                f"a={t.angle_deg:2d} | {info:<32} | {t.purpose}"
            )
        return 0

    study_root = repo / "run" / STUDY_DIR_NAME / str(args.job_id)

    if args.collect_only:
        res = collect_deep_study(study_root)
        print(f"Collected {res['n_ok']}/{res['n_tasks']} completed cases in {study_root}", flush=True)
        return 0

    if args.pack_only:
        build_deep_archive(
            repo,
            study_root,
            str(args.job_id),
            f"{TAG_PREFIX}_{args.job_id}",
            limit_bytes=args.limit_bytes,
            part_bytes=args.part_bytes,
            include_vtp=(not args.no_vtp),
            include_all_vtp=args.include_all_vtp,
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
    meta = run_deep_task(
        repo,
        study_root,
        task,
        python_exe=args.python,
        ref_8928=args.ref_8928,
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
        pbfsi_mesh_factor=args.pbfsi_mesh_factor,
        pbfsi_iters=args.pbfsi_iters,
        pbfsi_passes=args.pbfsi_passes,
        pbfsi_min_passes=args.pbfsi_min_passes,
        pbfsi_conv_tol_mm=args.pbfsi_conv_tol_mm,
        pbfsi_mz_tol=args.pbfsi_mz_tol,
        pbfsi_max_step_disp=args.pbfsi_max_step_disp,
        pbfsi_iqn_max_ratio=args.pbfsi_iqn_max_ratio,
        ufsi_mesh_factor=args.ufsi_mesh_factor,
        ufsi_wake=args.ufsi_wake,
        ufsi_warmup_iters=args.ufsi_warmup_iters,
        ufsi_duration_a00=args.ufsi_duration_a00,
        ufsi_duration_tilt=args.ufsi_duration_tilt,
        ufsi_seg=args.ufsi_seg,
        ufsi_max_co=args.ufsi_max_co,
        ufsi_max_dt=args.ufsi_max_dt,
        ufsi_outer=args.ufsi_outer,
        ufsi_non_ortho=args.ufsi_non_ortho,
        ufsi_surface_stride=args.ufsi_surface_stride,
        ufsi_iqn_max_ratio=args.ufsi_iqn_max_ratio,
        retry_on_blowup=(not args.no_retry),
        dry_run=args.dry_run,
        term_flag=term_flag,
    )

    if not args.dry_run:
        finalize_deep_and_maybe_pack(
            repo,
            study_root,
            str(args.job_id),
            task_id,
            expected_tasks,
            meta,
            limit_bytes=args.limit_bytes,
            part_bytes=args.part_bytes,
            include_vtp=(not args.no_vtp),
            include_all_vtp=args.include_all_vtp,
        )
    return 0 if meta["rc"] == 0 else int(meta["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
