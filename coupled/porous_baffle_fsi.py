#!/usr/bin/env python3
"""Coupled static FSI with full per-pass remeshing on native OpenFOAM ``porousBafflePressure``.

Eliminates BOTH limitations identified in earlier campaigns:
  1. Decoupled ``fabricU`` blowing/suction bias (replaced by exact implicit coupled cyclic
     ``porousBafflePressure`` matching Rysev 1981 ``dp/rho = D_fab*Un + Cw*|Un|*Un``).
  2. The ``displacementLaplacian`` mesh-morphing ceiling (~137-149 mm measured in 9748)
     — each FSI pass rebuilds a clean ``snappyHexMesh`` + ``createBaffles`` mesh around
     the updated canopy geometry, allowing large permeable canopy reshaping (~150-300 mm)
     with zero inverted cells.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cords import read_cord_load  # noqa: E402
from iqn_ils import IQNILSAccelerator, clipped_aitken_omega  # noqa: E402
from nos6_geometry import closed_circular  # noqa: E402
from parafoil.inflation import inflate  # noqa: E402
import porosity_moment_study as pms  # noqa: E402
import porous_baffle_driver as pbd  # noqa: E402
from run_guard import geometry_quality  # noqa: E402
import unsteady_morph_fsi as umf  # noqa: E402
import vtp  # noqa: E402


def _cleanup_case_heavy(case_dir: Path) -> None:
    """Remove heavy OpenFOAM mesh/processor/time directories while keeping lightweight logs."""
    if not case_dir.is_dir():
        return
    for item in list(case_dir.iterdir()):
        name = item.name
        if (
            name.startswith("processor")
            or name in {"0", "0.orig", "dynamicCode", "postProcessing"}
            or (item.is_dir() and name.replace(".", "", 1).isdigit())
        ):
            shutil.rmtree(item, ignore_errors=True)
    for sub in ("polyMesh", "triSurface"):
        sp = case_dir / "constant" / sub
        if sp.exists():
            shutil.rmtree(sp, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Coupled static FSI with full per-pass remeshing on native porousBafflePressure"
    )
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--angle", type=float, required=True)
    ap.add_argument("--fabric", required=True, help="D_fab,Cw Rysev fabric pair")
    ap.add_argument("--speed", type=float, default=pms.SPEED, help="Freestream speed [m/s]")
    ap.add_argument("--ras-model", choices=("kOmegaSST", "realizableKE"), default="kOmegaSST")
    ap.add_argument("--mesh", type=float, default=1.0, help="Background mesh refinement multiplier")
    ap.add_argument("--wake", type=float, default=0.0, help="Optional wake tube length in D0")
    ap.add_argument("--iters", type=int, default=1400, help="simpleFoam iterations per pass")
    ap.add_argument("--eq-relax", type=float, default=0.5)
    ap.add_argument("--jump-relax", type=float, default=0.02, help="porousBafflePressure relax in 0/p")
    ap.add_argument("--ramp-iters", type=int, default=0, help="Optional Function1 table log-ramp iterations per pass for stiff low-CFM fabrics")
    ap.add_argument("--non-ortho", type=int, default=2)
    ap.add_argument("--passes", type=int, default=14, help="Maximum FSI passes")
    ap.add_argument("--min-passes", type=int, default=8, help="Minimum passes before early convergence stop")
    ap.add_argument("--conv-tol-mm", type=float, default=1.5, help="Mean nodal residual tolerance [mm]")
    ap.add_argument("--mz-tol", type=float, default=0.002, help="Consecutive pass |dm_z| tolerance")
    ap.add_argument("--all-passes", action="store_true", help="Run all --passes without early stopping")
    ap.add_argument("--accel", choices=("iqn_ils", "aitken"), default="iqn_ils")
    ap.add_argument("--omega-init", type=float, default=0.5)
    ap.add_argument("--iqn-max-ratio", type=float, default=1.0, help="IQN-ILS trust-region cap ||dx||/||r||")
    ap.add_argument("--max-step-disp", type=float, default=0.08, help="Max canopy displacement per pass [m]")
    ap.add_argument("--cores", type=int, default=int(os.environ.get("SLURM_NTASKS", "4")))
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def run_porous_baffle_fsi(args: argparse.Namespace) -> dict[str, Any]:
    work_dir = Path(args.work_dir).resolve()
    case_dir = work_dir / "case"
    out_dir = work_dir / "out"
    frames_dir = out_dir / "frames"
    logs_dir = out_dir / "logs"
    final_vtp_dir = out_dir / "final_vtp"
    case_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    parts = [float(x) for x in args.fabric.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected --fabric=D,Cw, got {args.fabric!r}")
    D_fab, Cw = parts
    D_of, I_of, length = pbd.rysev_to_porous_baffle_coeffs(D_fab, Cw)
    fs = pbd.flow_scales(args.speed)
    if int(args.passes) < 1:
        raise ValueError(f"--passes must be >= 1, got {args.passes!r}")
    if int(args.ramp_iters) < 0 or (int(args.ramp_iters) > 0 and int(args.ramp_iters) >= int(args.iters)):
        raise ValueError(f"--ramp-iters ({args.ramp_iters}) must be 0 or < --iters ({args.iters})")

    mesh = closed_circular(
        pms.D0, pms.D0, gores=pbd.GORES, rings=pbd.RINGS, line_stride=pbd.STRIDE, shear_ratio=pbd.SHEAR
    )
    seed_pos = np.load(Path(args.seed).resolve(), allow_pickle=False)
    if seed_pos.shape != mesh.position.shape:
        raise ValueError(f"Seed shape {seed_pos.shape} != expected {mesh.position.shape}")
    shape0 = umf.set_attitude(seed_pos, float(args.angle), mesh.confluence[0])
    mesh.position = shape0.copy()
    geometry_quality(mesh)
    np.save(frames_dir / "pass00.npy", shape0)

    if args.dry_run:
        pbd.write_case_dicts(
            case_dir,
            mesh,
            cores=args.cores,
            mesh_factor=args.mesh,
            iters=args.iters,
            eq_relax=args.eq_relax,
            non_ortho=args.non_ortho,
            D_of=D_of,
            I_of=I_of,
            length=length,
            jump_relax=args.jump_relax,
            wake_d0=args.wake,
            stl_subdivide=2,
            speed=args.speed,
            ras_model=args.ras_model,
            ramp_iters=args.ramp_iters,
        )
        summary = {
            "status": "dry_run",
            "rc": 0,
            "mode": "pbfsi",
            "ras_model": args.ras_model,
            "speed_ms": float(args.speed),
            "angle_deg": float(args.angle),
            "D_fab": D_fab,
            "Cw": Cw,
            "D_of": D_of,
            "I_of": I_of,
            "length": length,
            "mesh_factor": float(args.mesh),
            "iters_per_pass": int(args.iters),
            "passes_requested": int(args.passes),
            "accel": args.accel,
            "jump_relax": float(args.jump_relax),
            "eq_relax": float(args.eq_relax),
            "ramp_iters": int(args.ramp_iters),
            "max_step_disp_m": float(args.max_step_disp),
            "cores": int(args.cores),
        }
        pms.atomic_write_json(out_dir / "fsi_summary.json", summary)
        print(f"[DRY-RUN] Prepared porous_baffle_fsi case in {case_dir}", flush=True)
        return summary

    term_flag = {"triggered": False}

    def _handle_term(signum: int, _frame: Any) -> None:
        print(f"[PBFSI SIGNAL] Caught signal {signum}; stopping cleanly...", flush=True)
        term_flag["triggered"] = True

    signal.signal(signal.SIGTERM, _handle_term)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, _handle_term)

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    iqn = (
        IQNILSAccelerator(
            omega_init=args.omega_init,
            max_cols=8,
            qr_tol=1e-3,
            max_step_ratio=float(args.iqn_max_ratio),
        )
        if args.accel == "iqn_ils"
        else None
    )
    last_residual: np.ndarray | None = None
    last_omega = float(args.omega_init)

    t_start = time.monotonic()
    history: list[dict[str, Any]] = []
    status = "ok"
    final_rc = 0
    converged = False
    last_zsum: dict[str, Any] = {}

    print(
        f"[PBFSI START] alpha={args.angle:g} deg V={args.speed:g}m/s ras={args.ras_model} | "
        f"D_fab={D_fab:g} Cw={Cw:g} -> D_OF={D_of:.6g} I_OF={I_of:.6g} | "
        f"mesh={args.mesh:g} iters={args.iters} passes={args.passes} accel={args.accel} "
        f"jump_relax={args.jump_relax:g} max_step={args.max_step_disp:g}m",
        flush=True,
    )

    for p_idx in range(1, int(args.passes) + 1):
        if term_flag["triggered"]:
            status = "timeout_sigterm"
            break
        p_t0 = time.monotonic()

        # Run CFD pass on current canopy shape with automatic gentle retry on blowup
        retry_used = False
        jrel_used = float(args.jump_relax)
        erel_used = float(args.eq_relax)
        rc_cfd = 1
        for attempt in (1, 2):
            if attempt == 2:
                retry_used = True
                jrel_used = max(1e-4, float(args.jump_relax) * 0.5)
                erel_used = min(float(args.eq_relax), 0.4)
                print(
                    f"[PBFSI pass {p_idx:02d} RETRY] rc={rc_cfd}; retrying with "
                    f"jump_relax={jrel_used:g}, eq_relax={erel_used:g}",
                    flush=True,
                )
                sf_log = case_dir / "log.simpleFoam"
                if sf_log.is_file():
                    shutil.copy2(sf_log, logs_dir / f"pass{p_idx:02d}_attempt1_simpleFoam.log")

            pbd.write_case_dicts(
                case_dir,
                mesh,
                cores=args.cores,
                mesh_factor=args.mesh,
                iters=args.iters,
                eq_relax=erel_used,
                non_ortho=args.non_ortho,
                D_of=D_of,
                I_of=I_of,
                length=length,
                jump_relax=jrel_used,
                wake_d0=args.wake,
                stl_subdivide=12,
                speed=args.speed,
                ras_model=args.ras_model,
                ramp_iters=args.ramp_iters,
            )
            rc_cfd = umf._run_bash(
                pbd.build_rans_script(args.cores, args.iters, prepare_ddes_start=False),
                cwd=case_dir,
                env=env,
                log_path=work_dir / f"pass_{p_idx:02d}.log",
                term_flag=term_flag,
            )
            if rc_cfd == 0 or term_flag["triggered"]:
                break

        qm = umf.parse_checkmesh_quality(case_dir / "log.checkMesh")
        cm_log = case_dir / "log.checkMesh"
        if cm_log.is_file():
            shutil.copy2(cm_log, logs_dir / f"pass{p_idx:02d}_checkMesh.log")
        sf_log = case_dir / "log.simpleFoam"
        if sf_log.is_file():
            shutil.copy2(sf_log, logs_dir / "last_simpleFoam.log")

        if term_flag["triggered"]:
            status = "timeout_sigterm"
            break
        if rc_cfd != 0:
            if sf_log.is_file():
                shutil.copy2(sf_log, logs_dir / f"pass{p_idx:02d}_failed_simpleFoam.log")
            status = "failed" if not history else "partial_failed"
            final_rc = int(rc_cfd)
            print(f"[PBFSI STOP] Pass {p_idx:02d} CFD failed (rc={rc_cfd}); stopping.", flush=True)
            break

        # Extract aerodynamic loads & zonal diagnostics on the current shape
        sp_root = case_dir / "postProcessing" / "surfacePressure"
        tdirs = sorted(
            [d for d in sp_root.iterdir() if d.is_dir() and (d / "master.vtp").is_file()],
            key=lambda p: float(p.name),
        )
        if not tdirs:
            raise RuntimeError(f"Missing surfacePressure VTP in {sp_root} on pass {p_idx}")
        vtp_dir = tdirs[-1]

        zsum, zbands = pbd.analyze_baffle_vtp(
            mesh, vtp_dir, angle_deg=args.angle, D_fab=D_fab, Cw=Cw, speed=args.speed
        )
        last_zsum = zsum
        canopy_load, _tot_c, _dcp = vtp.nodal_load(mesh, vtp_dir, q=fs["q"], kin=fs["kin"], strict=True)
        cord_load = read_cord_load(mesh, vtp_dir, pms.RHO)

        anchor = mesh.position[mesh.confluence[0]]
        ctot = cord_load.sum(axis=0)
        cmom = np.cross(mesh.position - anchor, cord_load).sum(axis=0)
        qs = fs["q"] * pms.S0
        qsd = qs * pms.D0
        cord_cx = float(ctot[2] / qs)
        cord_cy = float(ctot[0] / qs)
        cord_mz = float(cmom[1] / qsd)
        cx_total = float(zsum["cx_canopy"] + cord_cx)
        cy_total = float(zsum["cy_canopy"] + cord_cy)
        mz_total = float(zsum["mz_canopy"] + cord_mz)

        flux_tail = pbd.parse_surface_field_tail(case_dir, "canopyFlux")

        # Persist latest VTP, zones, and system dicts (overwritten each completed pass)
        final_vtp_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(vtp_dir / "master.vtp", final_vtp_dir / "master.vtp")
        shutil.copy2(vtp_dir / "slave.vtp", final_vtp_dir / "slave.vtp")
        pms.atomic_write_json(out_dir / "porosity_zones.json", {"summary": zsum, "bands": zbands})
        with (out_dir / "porosity_zones.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(zbands[0].keys()))
            w.writeheader()
            w.writerows(zbands)
        final_sys = out_dir / "final_system"
        if final_sys.exists():
            shutil.rmtree(final_sys, ignore_errors=True)
        if (case_dir / "system").is_dir():
            shutil.copytree(case_dir / "system", final_sys)

        # Structural relaxation under total (canopy + cords) load
        before = mesh.position.copy()
        total_load = canopy_load + cord_load
        applied = umf.attitude_reaction(mesh, total_load)
        r_inf = inflate(
            mesh,
            node_force=applied,
            damping=0.98,
            tolerance=2e-3,
            drift_tolerance=1e-6,
            max_steps=150_000,
        )
        settled = umf.set_attitude(mesh.position, float(args.angle), mesh.confluence[0])
        residual = settled - before

        iqn_diag: dict[str, Any] | None = None
        if iqn is not None:
            dx, iqn_diag = iqn.update(before, settled)
            omega_used = float(iqn_diag["effective_omega"])
        else:
            omega_used = clipped_aitken_omega(
                residual.ravel(),
                None if last_residual is None else last_residual.ravel(),
                last_omega,
                omega_init=args.omega_init,
            )
            dx = omega_used * residual
            last_residual = residual.copy()
            last_omega = omega_used

        node_step_m = float(np.linalg.norm(dx, axis=1).max())
        step_capped = False
        if node_step_m > float(args.max_step_disp) and node_step_m > 1e-12:
            dx = dx * (float(args.max_step_disp) / node_step_m)
            step_capped = True

        next_pos = umf.set_attitude(before + dx, float(args.angle), mesh.confluence[0])
        mesh.position = next_pos
        geometry_quality(mesh)
        np.save(frames_dir / f"pass{p_idx:02d}.npy", next_pos)

        gap_norms = np.linalg.norm(residual, axis=1)
        gap_mean_mm = float(gap_norms.mean() * 1000.0)
        gap_max_mm = float(gap_norms.max() * 1000.0)
        step_disp_mm = float(np.linalg.norm(next_pos - before, axis=1).max() * 1000.0)
        cum_disp_mm = float(np.linalg.norm(next_pos - shape0, axis=1).max() * 1000.0)
        dp_d0 = float(umf.skirt_diameter(mesh, next_pos) / pms.D0)

        row: dict[str, Any] = {
            "pass": p_idx,
            "cells": qm.get("cells"),
            "cx_total": cx_total,
            "cy_total": cy_total,
            "mz_total": mz_total,
            "cx_canopy": zsum["cx_canopy"],
            "cy_canopy": zsum["cy_canopy"],
            "mz_canopy": zsum["mz_canopy"],
            "cord_cx": cord_cx,
            "cord_cy": cord_cy,
            "cord_mz": cord_mz,
            "mean_Un_ms": zsum.get("mean_Un_ms"),
            "flux_m3s": zsum.get("flux_m3s"),
            "law_median_rel_err": zsum.get("law_median_rel_err"),
            "mz_windward": zsum.get("mz_windward"),
            "mz_leeward": zsum.get("mz_leeward"),
            "mz_windward_rim": zsum.get("mz_windward_rim"),
            "cp_out_windward_rim": zsum.get("cp_out_windward_rim"),
            "dcp_windward_rim": zsum.get("dcp_windward_rim"),
            "dcp_mean": zsum.get("dcp_mean"),
            "dp_d0": dp_d0,
            "gap_mean_mm": round(gap_mean_mm, 3),
            "gap_max_mm": round(gap_max_mm, 3),
            "step_max_disp_mm": round(step_disp_mm, 3),
            "cum_max_disp_mm": round(cum_disp_mm, 3),
            "step_capped": step_capped,
            "relaxed": bool(r_inf.converged),
            "omega_eff": round(omega_used, 5),
            "iqn_diag": iqn_diag,
            "checkmesh_ok": qm.get("mesh_ok"),
            "max_non_ortho": qm.get("max_non_ortho"),
            "max_skewness": qm.get("max_skewness"),
            "retry_used": retry_used,
            "jump_relax_used": jrel_used,
            "elapsed_s": round(time.monotonic() - p_t0, 2),
            **flux_tail,
        }
        history.append(row)
        pms.atomic_write_json(out_dir / "fsi_history.json", history)

        _un_s = f"{row['mean_Un_ms']:.2f}" if row.get("mean_Un_ms") is not None else "-"
        print(
            f"[PBFSI pass {p_idx:02d}/{args.passes}] Cx={cx_total:.4f} mz={mz_total:+.4f} "
            f"Un={_un_s}m/s Dp/D0={dp_d0:.4f} gap={gap_mean_mm:.2f}mm "
            f"step={step_disp_mm:.1f}mm cum={cum_disp_mm:.1f}mm omega={omega_used:.3f} "
            f"({row['elapsed_s']:.1f}s)",
            flush=True,
        )

        # Clean up heavy CFD pass artifacts immediately before next remesh
        _cleanup_case_heavy(case_dir)

        if (
            not args.all_passes
            and p_idx >= int(args.min_passes)
            and len(history) >= 2
            and history[-1]["gap_mean_mm"] <= float(args.conv_tol_mm)
            and history[-2]["gap_mean_mm"] <= float(args.conv_tol_mm)
            and abs(history[-1]["mz_total"] - history[-2]["mz_total"]) <= float(args.mz_tol)
        ):
            converged = True
            print(
                f"[PBFSI CONVERGED] pass {p_idx:02d}: gap={gap_mean_mm:.2f} mm <= {args.conv_tol_mm:g} mm, "
                f"|dmz|={abs(history[-1]['mz_total'] - history[-2]['mz_total']):.5f} <= {args.mz_tol:g}",
                flush=True,
            )
            break

    _cleanup_case_heavy(case_dir)

    tail3 = history[-3:] if len(history) >= 3 else history
    last = history[-1] if history else {}
    summary = {
        "status": status,
        "rc": int(final_rc),
        "mode": "pbfsi",
        "ras_model": args.ras_model,
        "speed_ms": float(args.speed),
        "angle_deg": float(args.angle),
        "D_fab": D_fab,
        "Cw": Cw,
        "D_of": D_of,
        "I_of": I_of,
        "length": length,
        "mesh_factor": float(args.mesh),
        "iters_per_pass": int(args.iters),
        "ramp_iters": int(args.ramp_iters),
        "accel": args.accel,
        "passes_requested": int(args.passes),
        "passes_completed": len(history),
        "converged": converged,
        "cells": last.get("cells"),
        "cx_total": last.get("cx_total"),
        "cy_total": last.get("cy_total"),
        "mz_total": last.get("mz_total"),
        "last3_cx_mean": float(np.mean([r["cx_total"] for r in tail3])) if tail3 else None,
        "last3_mz_mean": float(np.mean([r["mz_total"] for r in tail3])) if tail3 else None,
        "last3_mz_std": float(np.std([r["mz_total"] for r in tail3])) if tail3 else None,
        "mean_Un_ms": last.get("mean_Un_ms"),
        "flux_m3s": last.get("flux_m3s"),
        "law_median_rel_err": last.get("law_median_rel_err"),
        "mz_windward": last_zsum.get("mz_windward"),
        "mz_leeward": last_zsum.get("mz_leeward"),
        "mz_windward_rim": last_zsum.get("mz_windward_rim"),
        "cp_out_windward_rim": last_zsum.get("cp_out_windward_rim"),
        "dcp_windward_rim": last_zsum.get("dcp_windward_rim"),
        "dcp_mean": last_zsum.get("dcp_mean"),
        "final_dp_d0": last.get("dp_d0"),
        "final_gap_mean_mm": last.get("gap_mean_mm"),
        "final_cum_disp_mm": last.get("cum_max_disp_mm"),
        "max_cum_disp_mm": max((r["cum_max_disp_mm"] for r in history), default=0.0),
        "elapsed_s": round(time.monotonic() - t_start, 2),
    }
    pms.atomic_write_json(out_dir / "fsi_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_porous_baffle_fsi(args)
    return int(summary.get("rc", 0))


if __name__ == "__main__":
    raise SystemExit(main())
