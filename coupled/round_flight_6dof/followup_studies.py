#!/usr/bin/env python3
"""Cluster-parallel follow-up flight-dynamics & control studies for the round parachute.

Implements four high-value computational studies designed to run on a 72-core
cluster node (or locally with `--smoke` / `--workers`) and save reproducible
JSON + CSV outputs ready for publication tables and figures:

  0. `dyn_mc_guidance`:
       N = 200 deterministic-seed Monte Carlo sheared-wind + gust + forecast-bias
       trials across the model hierarchy (M2, M3, M4 [CFD & Nosarev], M5, M7)
       and critical ablations (A2, A3b, A5, A6) under TWO independent controllers
       (`PredictiveEnergyController` and `AzimuthPDController`).
  1. `dyn_sensitivity_validation`:
       Sensitivity to uncalibrated hypotheses (`lateral_gain`, `spin_moment_gain`,
       added-mass scale +-30% across W/S_0 = 18..198 N/m^2, riser length l_r =
       0.25..2.0 m) plus dimensionless physical cross-validation against published
       round-parachute wind-tunnel and drop-test benchmarks.
  2. `dyn_m9_stability_map`:
       2D Hopf/LCO stability map in the (C_mq, k_w) plane comparing Shilov's
       pure convective transport delay m_z(alpha(t - tau_w)) against a 1st-order
       lag filter for both polars (Nosarev & CFD), together with Shilov's
       analytical asymptotic boundary and exact delayed-Jacobian critical curve.
  3. `dyn_12dof_snap_map`:
       Parametric 12-DOF (M8) slack-and-snap load map over initial slack
       s_0 in [0..25] cm and axial stiffness k_ax in [1.5..40] kN/m, plus
       vertical downdraft/updraft gust comparison (M5 rigid vs M8 elastic).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

# Prevent BLAS thread oversubscription when ProcessPoolExecutor fans out to 72 cores
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

if __package__ in (None, ""):
    _coupled_dir = str(Path(__file__).resolve().parents[1])
    if _coupled_dir not in sys.path:
        sys.path.insert(0, _coupled_dir)

from round_flight_6dof import extended as ex  # noqa: E402
from round_flight_6dof import model as m  # noqa: E402
from round_flight_6dof import multifidelity as mf  # noqa: E402
from round_flight_6dof import sim_core as sc  # noqa: E402


TASK_NAMES = (
    "dyn_mc_guidance",
    "dyn_sensitivity_validation",
    "dyn_m9_stability_map",
    "dyn_12dof_snap_map",
)


def _default_workers() -> int:
    for key in ("SLURM_NTASKS", "SLURM_CPUS_PER_TASK"):
        val = os.environ.get(key)
        if val and val.isdigit() and int(val) > 0:
            return int(val)
    return max(1, (os.cpu_count() or 2) - 1)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _make_controller(
    ctrl_name: str,
    ctrl_model: m.SectorControlModel,
    vh_nom: float,
    vz_nom: float,
) -> Any:
    if ctrl_name == "PredictiveEnergy":
        return sc.PredictiveEnergyController(
            target_en=(0.0, 0.0),
            control_model=ctrl_model,
            vh_nom_ms=vh_nom,
            vz_nom_ms=vz_nom,
        )
    if ctrl_name == "AzimuthPD":
        return sc.AzimuthPDController(
            target_en=(0.0, 0.0),
            control_model=ctrl_model,
            vh_nom_ms=vh_nom,
            vz_nom_ms=vz_nom,
        )
    raise ValueError(f"Unknown controller: {ctrl_name!r}")


# =========================================================================
# Task 0: Monte Carlo guidance ensemble across M2..M7 + ablations + 2 ctrls
# =========================================================================

def _run_mc_single(job: dict[str, Any]) -> dict[str, Any]:
    scen = sc.MonteCarloScenario(**job["scenario"])
    polar = m.load_polar(job["polar"])
    p_kw = dict(job.get("param_kw", {}))
    mtype = job["model"]
    if mtype == "M3":
        p_kw["k_add_scale"] = 0.0
    params = sc.make_params(**p_kw)
    cm_plant = m.SectorControlModel(**job.get("plant_cm_kw", {}))
    cm_ctrl = m.SectorControlModel(**job.get("ctrl_cm_kw", job.get("plant_cm_kw", {})))

    tr = sc.FastRoundParachute6DOF(params=params, polar=polar).solve_neutral_trim()["stable_roots"][0]
    vh_nom = float(tr["V_horiz_ms"])
    vz_nom = float(tr["V_vert_ms"])

    ctrl = _make_controller(job["controller"], cm_ctrl, vh_nom, vz_nom)
    pos0, vel0, q0 = scen.initial_conditions(vz0=vz_nom)

    wind_true = scen.wind_true
    if job.get("const_wind_forecast", False):
        mw = sc.mean_wind_over_altitude(scen.wind_forecast, scen.h0_m)
        wind_est = lambda alt, t, _mw=mw: _mw  # noqa: E731
    else:
        wind_est = scen.wind_forecast

    dt = float(job.get("dt", 0.02))
    max_t = float(job.get("max_time", 150.0))

    if mtype == "M2":
        mdl = mf.Model4DOF(params=params, polar=polar, control_model=cm_plant, wind_fn=wind_true)
        res = mdl.simulate(
            pos0, vel0, ctrl,
            initial_psi_rad=math.radians(scen.psi0_deg),
            initial_alpha_deg=float(tr["alpha_deg"]),
            dt=dt, max_time=max_t, wind_est_fn=wind_est,
        )
    elif mtype in ("M3", "M4"):
        mdl = sc.FastRoundParachute6DOF(
            params=params, polar=polar, control_model=cm_plant, wind_fn=wind_true,
            include_munk_moment=bool(job.get("include_munk_moment", False)),
        )
        res = mdl.simulate(
            pos0, vel0, ctrl,
            initial_quat_ib=q0, dt=dt, max_time=max_t, wind_est_fn=wind_est,
        )
    elif mtype == "M5":
        hinge = mf.HingeParams(**job.get("hinge_kw", {}))
        mdl = mf.Model9DOFTwoBody(
            params=params, polar=polar, control_model=cm_plant, hinge=hinge, wind_fn=wind_true,
            sensor_on_payload=bool(job.get("sensor_on_payload", False)),
        )
        res = mdl.simulate(
            pos0, vel0, ctrl,
            initial_quat_iB=q0, initial_quat_iS=q0,
            dt=dt, max_time=max_t, wind_est_fn=wind_est,
        )
    elif mtype == "M7":
        hinge = mf.HingeParams(**job.get("hinge_kw", {}))
        mdl = ex.Model8DOFGimballed(
            params=params, polar=polar, control_model=cm_plant, hinge=hinge, wind_fn=wind_true,
            sensor_on_payload=bool(job.get("sensor_on_payload", False)),
        )
        res = mdl.simulate(
            pos0, vel0, ctrl,
            initial_quat_iB=q0, initial_quat_iS=q0,
            dt=dt, max_time=max_t, wind_est_fn=wind_est,
        )
    else:
        raise ValueError(f"Unsupported MC model: {mtype!r}")

    st = sc.summarize_run(res, target_en=(0.0, 0.0))
    st["cfg"] = job["cfg"]
    st["seed_index"] = scen.seed_index
    return st


def _aggregate_mc(rows: list[dict[str, Any]]) -> dict[str, Any]:
    miss = np.array([r["miss_m"] for r in rows], dtype=float)
    me = np.array([r["miss_e_m"] for r in rows], dtype=float)
    mn = np.array([r["miss_n_m"] for r in rows], dtype=float)
    amax = np.array([r["alpha_max_deg"] for r in rows], dtype=float)
    tpeak = np.array([r["peak_line_max_N"] for r in rows], dtype=float)
    ex51 = np.array([1.0 if r["exceed_51_deg"] else 0.0 for r in rows], dtype=float)
    cov = np.cov(np.vstack((me, mn))) if len(rows) > 1 else np.zeros((2, 2))
    return {
        "n_runs": len(rows),
        "cep50_m": round(float(np.percentile(miss, 50)), 2),
        "r90_m": round(float(np.percentile(miss, 90)), 2),
        "r95_m": round(float(np.percentile(miss, 95)), 2),
        "miss_mean_m": round(float(np.mean(miss)), 2),
        "miss_std_m": round(float(np.std(miss)), 2),
        "miss_e_mean_m": round(float(np.mean(me)), 2),
        "miss_n_mean_m": round(float(np.mean(mn)), 2),
        "cov_ee_m2": round(float(cov[0, 0]), 2),
        "cov_nn_m2": round(float(cov[1, 1]), 2),
        "cov_en_m2": round(float(cov[0, 1]), 2),
        "alpha_max_p50_deg": round(float(np.percentile(amax, 50)), 2),
        "alpha_max_p95_deg": round(float(np.percentile(amax, 95)), 2),
        "alpha_max_worst_deg": round(float(np.max(amax)), 2),
        "prob_exceed_51_pct": round(float(100.0 * np.mean(ex51)), 2),
        "peak_line_p95_N": round(float(np.percentile(tpeak, 95)), 2),
    }


def run_dyn_mc_guidance(out_dir: Path, workers: int, smoke: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    h0_m = 100.0 if smoke else 600.0
    n_mc = 2 if smoke else 200
    n_mb = 1 if smoke else 100  # 100 trials for 8/9-DOF (~2-3 min on 72 cores)
    scenarios = sc.generate_mc_scenarios(n=n_mc, seed=20261214, h0_m=h0_m)
    _write_csv(out_dir / "mc_scenarios.csv", [asdict(s) for s in scenarios])

    if smoke:
        configs: list[dict[str, Any]] = [
            {"cfg": "pe_cfd_M2_4dof", "model": "M2", "polar": "8928_cfd", "controller": "PredictiveEnergy", "n": n_mc},
            {"cfg": "pe_cfd_M3_noam", "model": "M3", "polar": "8928_cfd", "controller": "PredictiveEnergy", "n": n_mc},
            {"cfg": "pe_cfd_M4_kirch", "model": "M4", "polar": "8928_cfd", "controller": "PredictiveEnergy", "n": n_mc},
            {"cfg": "pe_cfd_M5_9dof", "model": "M5", "polar": "8928_cfd", "controller": "PredictiveEnergy", "n": n_mb},
            {"cfg": "pe_cfd_M7_8dof", "model": "M7", "polar": "8928_cfd", "controller": "PredictiveEnergy", "n": n_mb},
            {"cfg": "pe_nos_M4_kirch", "model": "M4", "polar": "nosarev_exp", "controller": "PredictiveEnergy", "n": n_mc},
            {"cfg": "pd_cfd_M4_kirch", "model": "M4", "polar": "8928_cfd", "controller": "AzimuthPD", "n": n_mc},
        ]
    else:
        configs = [
            # PredictiveEnergy on CFD polar
            {"cfg": "pe_cfd_M2_4dof", "model": "M2", "polar": "8928_cfd", "controller": "PredictiveEnergy", "n": n_mc},
            {"cfg": "pe_cfd_M3_noam", "model": "M3", "polar": "8928_cfd", "controller": "PredictiveEnergy", "n": n_mc},
            {"cfg": "pe_cfd_M4_kirch", "model": "M4", "polar": "8928_cfd", "controller": "PredictiveEnergy", "n": n_mc},
            {"cfg": "pe_cfd_M5_9dof", "model": "M5", "polar": "8928_cfd", "controller": "PredictiveEnergy", "n": n_mb},
            {"cfg": "pe_cfd_M7_8dof", "model": "M7", "polar": "8928_cfd", "controller": "PredictiveEnergy", "n": n_mb},
            {"cfg": "pe_cfd_A2_munk", "model": "M4", "polar": "8928_cfd", "controller": "PredictiveEnergy", "n": n_mc,
             "include_munk_moment": True},
            {"cfg": "pe_cfd_A3b_slow", "model": "M4", "polar": "8928_cfd", "controller": "PredictiveEnergy", "n": n_mc,
             "param_kw": {"actuator_tau_s": 1.0, "actuator_rate_pct_s": 3.0}},
            {"cfg": "pe_cfd_A5_offset0", "model": "M4", "polar": "8928_cfd", "controller": "PredictiveEnergy", "n": n_mc,
             "ctrl_cm_kw": {"sector_offset_deg": 0.0}},
            {"cfg": "pe_cfd_A6_constw", "model": "M4", "polar": "8928_cfd", "controller": "PredictiveEnergy", "n": n_mc,
             "const_wind_forecast": True},
            # PredictiveEnergy on Nosarev (1976) experimental polar
            {"cfg": "pe_nos_M4_kirch", "model": "M4", "polar": "nosarev_exp", "controller": "PredictiveEnergy", "n": n_mc},
            {"cfg": "pe_nos_M3_noam", "model": "M3", "polar": "nosarev_exp", "controller": "PredictiveEnergy", "n": n_mc},
            {"cfg": "pe_nos_A2_munk", "model": "M4", "polar": "nosarev_exp", "controller": "PredictiveEnergy", "n": n_mc,
             "include_munk_moment": True},
            # Second independent controller: AzimuthPD on CFD polar
            {"cfg": "pd_cfd_M2_4dof", "model": "M2", "polar": "8928_cfd", "controller": "AzimuthPD", "n": n_mc},
            {"cfg": "pd_cfd_M3_noam", "model": "M3", "polar": "8928_cfd", "controller": "AzimuthPD", "n": n_mc},
            {"cfg": "pd_cfd_M4_kirch", "model": "M4", "polar": "8928_cfd", "controller": "AzimuthPD", "n": n_mc},
            {"cfg": "pd_cfd_M5_9dof", "model": "M5", "polar": "8928_cfd", "controller": "AzimuthPD", "n": n_mb},
            {"cfg": "pd_cfd_M7_8dof", "model": "M7", "polar": "8928_cfd", "controller": "AzimuthPD", "n": n_mb},
            {"cfg": "pd_cfd_A2_munk", "model": "M4", "polar": "8928_cfd", "controller": "AzimuthPD", "n": n_mc,
             "include_munk_moment": True},
        ]

    jobs: list[dict[str, Any]] = []
    for c in configs:
        for s in scenarios[: c["n"]]:
            j = {k: v for k, v in c.items() if k != "n"}
            j["scenario"] = asdict(s)
            j["dt"] = 0.04 if smoke else 0.02
            jobs.append(j)

    grouped: dict[str, list[dict[str, Any]]] = {c["cfg"]: [] for c in configs}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(_run_mc_single, jobs, chunksize=max(1, len(jobs) // max(workers * 4, 1))):
            grouped[row["cfg"]].append(row)

    summary_rows: list[dict[str, Any]] = []
    summary_map: dict[str, Any] = {}
    for c in configs:
        name = c["cfg"]
        rows = sorted(grouped[name], key=lambda r: r["seed_index"])
        _write_csv(out_dir / f"mc_runs_{name}.csv", rows)
        agg = _aggregate_mc(rows)
        agg["cfg"] = name
        agg["model"] = c["model"]
        agg["polar"] = c["polar"]
        agg["controller"] = c["controller"]
        summary_map[name] = agg
        summary_rows.append(agg)

    _write_csv(out_dir / "mc_summary_table.csv", summary_rows)
    out = {
        "task": "dyn_mc_guidance",
        "smoke": smoke,
        "workers": workers,
        "n_mc": n_mc,
        "n_mb": n_mb,
        "total_simulations": len(jobs),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": summary_map,
    }
    (out_dir / "mc_guidance_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return out


# =========================================================================
# Task 1: Hypothesis sensitivity + physical dimensionless cross-validation
# =========================================================================

def _run_sens_job(job: dict[str, Any]) -> dict[str, Any]:
    kind = job["kind"]
    if kind == "lat_spin":
        polar = m.load_polar("8928_cfd")
        params = sc.make_params(25.0, 0.5)
        cm = m.SectorControlModel(
            lateral_gain=float(job["lateral_gain"]),
            spin_moment_gain=float(job["spin_moment_gain"]),
        )
        tr = sc.FastRoundParachute6DOF(params=params, polar=polar).solve_neutral_trim()["stable_roots"][0]
        vh_nom, vz_nom = float(tr["V_horiz_ms"]), float(tr["V_vert_ms"])
        scen = sc.MonteCarloScenario(**job["scenario"])
        pos0, vel0, q0 = scen.initial_conditions(vz0=vz_nom)
        ctrl = sc.PredictiveEnergyController(control_model=cm, vh_nom_ms=vh_nom, vz_nom_ms=vz_nom)
        mdl = sc.FastRoundParachute6DOF(params=params, polar=polar, control_model=cm, wind_fn=scen.wind_true)
        res = mdl.simulate(pos0, vel0, ctrl, initial_quat_ib=q0, dt=job["dt"], max_time=150.0, wind_est_fn=scen.wind_forecast)
        st = sc.summarize_run(res)
        st.update(kind=kind, key=job["key"], lateral_gain=job["lateral_gain"], spin_moment_gain=job["spin_moment_gain"], seed_index=scen.seed_index)
        return st

    if kind == "am_scale_mode":
        polar = m.load_polar(job["polar"])
        mp = float(job["mp_kg"])
        ksc = float(job["k_add_scale"])
        params = sc.make_params(mp, 0.5, k_add_scale=ksc, cm_q=0.35)
        lin_am = ex.LinearizedLongitudinalStability(params, polar, include_added_mass=True)
        m_am = lin_am.jacobian_and_modes()
        lin_no = ex.LinearizedLongitudinalStability(params, polar, include_added_mass=False)
        m_no = lin_no.jacobian_and_modes()

        # Bisection for exact Hopf boundary C_mq_crit
        def max_re(cmq_val: float) -> float:
            p2 = sc.make_params(mp, 0.5, k_add_scale=ksc, cm_q=cmq_val)
            r2 = ex.LinearizedLongitudinalStability(p2, polar, include_added_mass=True).jacobian_and_modes()
            return float(r2["max_real"])

        cmq_crit = 0.0
        if max_re(0.0) > 0.0:
            lo, hi = 0.0, 0.40
            while max_re(hi) > 0.0 and hi < 2.0:
                hi *= 1.5
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                if max_re(mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
            cmq_crit = 0.5 * (lo + hi)

        m_rb = params.mass_matrix_rigid()
        m_add = params.mass_matrix_added()
        i_share = float(m_add[3, 3] / (m_rb[3, 3] + m_add[3, 3]))
        pm_am = m_am["modes"][0]
        pm_no = m_no["modes"][0]
        return {
            "kind": kind,
            "polar": job["polar"],
            "mp_kg": mp,
            "wing_loading_Nm2": round(params.total_mass() * params.gravity_ms2 / params.area_S0, 2),
            "k_add_scale": ksc,
            "i_add_share_pct": round(100.0 * i_share, 2),
            "zeta_pitch_am": round(float(pm_am["zeta"]), 4),
            "zeta_pitch_noam": round(float(pm_no["zeta"]), 4),
            "zeta_ratio_noam_to_am": round(float(pm_no["zeta"] / max(pm_am["zeta"], 1e-9)), 3),
            "sigma_pitch_am": round(float(pm_am["real"]), 4),
            "freq_pitch_am_Hz": round(float(pm_am["freq_Hz"]), 4),
            "cmq_hopf_crit": round(cmq_crit, 5),
        }

    if kind == "riser_sweep":
        polar = m.load_polar("8928_cfd")
        lr = float(job["riser_m"])
        params = sc.make_params(25.0, lr)
        cm = m.SectorControlModel()
        tr = sc.FastRoundParachute6DOF(params=params, polar=polar).solve_neutral_trim()["stable_roots"][0]
        vh_nom, vz_nom = float(tr["V_horiz_ms"]), float(tr["V_vert_ms"])
        dt = float(job["dt"])

        # Open-loop drop from alpha0 = 12 deg (W0) + closed-loop W2
        a0 = math.radians(12.0)
        q0 = m.quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), a0)
        v0_open = np.array([vz_nom * math.tan(a0), 0.0, -vz_nom])
        mw = sc.mean_wind_over_altitude(sc.wind_w2_forecast, 600.0)
        t_nom = 600.0 / vz_nom
        p0_w2 = np.array([-260.0 - float(mw[0]) * t_nom * 0.80, -110.0 - float(mw[1]) * t_nom * 0.80, 600.0])
        w0 = sc.wind_w2(600.0, 0.0)
        v0_w2 = np.array([float(w0[0]) + 1.5, float(w0[1]) + 0.5, -vz_nom])

        mtype = job["model"]
        t_open_max = 10.0 if job.get("smoke", False) else 40.0
        t_w2_max = 15.0 if job.get("smoke", False) else 150.0
        ctrl = sc.PredictiveEnergyController(control_model=cm, vh_nom_ms=vh_nom, vz_nom_ms=vz_nom)
        if mtype == "M4":
            mdl0 = sc.FastRoundParachute6DOF(params=params, polar=polar, control_model=cm, wind_fn=sc.wind_w0)
            r_open = mdl0.simulate(np.array([0.0, 0.0, 600.0]), v0_open, m.NoControl(), initial_quat_ib=q0, dt=dt, max_time=t_open_max)
            mdl2 = sc.FastRoundParachute6DOF(params=params, polar=polar, control_model=cm, wind_fn=sc.wind_w2)
            r_w2 = mdl2.simulate(p0_w2, v0_w2, ctrl, initial_quat_ib=q0, dt=dt, max_time=t_w2_max, wind_est_fn=sc.wind_w2_forecast)
        elif mtype == "M5":
            hinge = mf.HingeParams()
            mdl0 = mf.Model9DOFTwoBody(params=params, polar=polar, control_model=cm, hinge=hinge, wind_fn=sc.wind_w0)
            r_open = mdl0.simulate(np.array([0.0, 0.0, 600.0]), v0_open, m.NoControl(), initial_quat_iB=q0, initial_quat_iS=q0, dt=dt, max_time=t_open_max)
            mdl2 = mf.Model9DOFTwoBody(params=params, polar=polar, control_model=cm, hinge=hinge, wind_fn=sc.wind_w2)
            r_w2 = mdl2.simulate(p0_w2, v0_w2, ctrl, initial_quat_iB=q0, initial_quat_iS=q0, dt=dt, max_time=t_w2_max, wind_est_fn=sc.wind_w2_forecast)
        elif mtype == "M7":
            hinge = mf.HingeParams()
            mdl0 = ex.Model8DOFGimballed(params=params, polar=polar, control_model=cm, hinge=hinge, wind_fn=sc.wind_w0)
            r_open = mdl0.simulate(np.array([0.0, 0.0, 600.0]), v0_open, m.NoControl(), initial_quat_iB=q0, initial_quat_iS=q0, dt=dt, max_time=t_open_max)
            mdl2 = ex.Model8DOFGimballed(params=params, polar=polar, control_model=cm, hinge=hinge, wind_fn=sc.wind_w2)
            r_w2 = mdl2.simulate(p0_w2, v0_w2, ctrl, initial_quat_iB=q0, initial_quat_iS=q0, dt=dt, max_time=t_w2_max, wind_est_fn=sc.wind_w2_forecast)
        else:
            raise ValueError(mtype)

        s_open = sc.summarize_run(r_open)
        s_w2 = sc.summarize_run(r_w2)
        m_rb = params.mass_matrix_rigid()
        m_add = params.mass_matrix_added()
        return {
            "kind": kind,
            "model": mtype,
            "riser_m": lr,
            "i_add_share_pct": round(100.0 * float(m_add[3, 3] / (m_rb[3, 3] + m_add[3, 3])), 2),
            "open_alpha_max_deg": s_open["alpha_max_deg"],
            "w2_miss_m": s_w2["miss_m"],
            "w2_alpha_max_deg": s_w2["alpha_max_deg"],
        }

    raise ValueError(f"Unknown sensitivity job kind: {kind!r}")


def _run_physical_validation(smoke: bool = False) -> dict[str, Any]:
    """Dimensionless & literature-scale cross-validation against published experiments."""
    pol_nos = m.load_polar("nosarev_exp")
    benchmarks: list[dict[str, Any]] = []

    # 1. Baseline S0 = 6 m^2 (Nosarev 1976 / Shilov 1971 similarity)
    p6 = sc.make_params(25.0, 0.5)
    lin6 = ex.LinearizedLongitudinalStability(p6, pol_nos, include_added_mass=True)
    m6 = lin6.jacobian_and_modes()
    tr6 = m6["trim"]
    pm6 = m6["modes"][0]
    v_tot6 = float(tr6["V_ms"])
    mu6 = 2.0 * p6.total_mass() / (p6.rho_kgm3 * p6.area_S0 * p6.diameter_D0)
    f_nd6 = float(pm6["freq_Hz"]) * p6.diameter_D0 / max(v_tot6, 1e-6)
    benchmarks.append({
        "benchmark": "Baseline_S0_6m2_Nosarev",
        "reference": "Nosarev (1976) fig. 32; Shilov (1971) mu-similarity",
        "area_S0_m2": p6.area_S0,
        "D0_m": round(p6.diameter_D0, 3),
        "mass_kg": round(p6.total_mass(), 2),
        "shilov_mu": round(mu6, 3),
        "trim_alpha_deg": round(float(tr6["alpha_deg"]), 2),
        "glide_ratio_K": round(float(tr6["L_over_D"]), 3),
        "V_vert_ms": round(abs(float(tr6["vz_ms"])), 3),
        "pitch_freq_Hz": round(float(pm6["freq_Hz"]), 4),
        "strouhal_pitch_fD_V": round(f_nd6, 4),
        "pitch_zeta": round(float(pm6["zeta"]), 4),
        "literature_expected": "alpha_trim ~ 44-48 deg, K ~ 0.85-0.95, pendulum T ~ 1.5-2.2 s",
    })

    # 2. AGAS G-12 scale (D0 = 19.51 m, S0 = 299 m^2, payload = 1000 kg; Dellicker/Yakimenko 2003-2004)
    sc_len = 19.51 / p6.diameter_D0
    m_ratio_g12 = 55.0 / p6.canopy_mass_kg
    p_g12 = m.ParachuteSystemParams(
        area_S0=299.0,
        diameter_D0=19.51,
        canopy_mass_kg=55.0,
        canopy_cm_z_m=p6.canopy_cm_z_m * sc_len,
        canopy_I_axial_kgm2=p6.canopy_I_axial_kgm2 * m_ratio_g12 * (sc_len ** 2),
        canopy_I_trans_cm_kgm2=p6.canopy_I_trans_cm_kgm2 * m_ratio_g12 * (sc_len ** 2),
        canopy_center_z_m=p6.canopy_center_z_m * sc_len,
        skirt_radius_m=p6.skirt_radius_m * sc_len,
        enclosed_air_vol_m3=p6.enclosed_air_vol_m3 * (sc_len ** 3),
        payload_mass_kg=1000.0,
        payload_riser_m=3.5,
        payload_I_kgm2=(450.0, 450.0, 350.0),
        payload_cd_area_m2=1.8,
        cm_q=0.35,
        cn_r=0.08,
    )
    lin_g12 = ex.LinearizedLongitudinalStability(p_g12, pol_nos, include_added_mass=True)
    m_g12 = lin_g12.jacobian_and_modes()
    tr_g12 = m_g12["trim"]
    pm_g12 = m_g12["modes"][0]
    v_g12 = float(tr_g12["V_ms"])
    mu_g12 = 2.0 * p_g12.total_mass() / (p_g12.rho_kgm3 * p_g12.area_S0 * p_g12.diameter_D0)
    f_nd_g12 = float(pm_g12["freq_Hz"]) * p_g12.diameter_D0 / max(v_g12, 1e-6)
    benchmarks.append({
        "benchmark": "AGAS_G12_scale",
        "reference": "Dellicker (2003), Dobrokhodov (2003), Yakimenko (2004)",
        "area_S0_m2": p_g12.area_S0,
        "D0_m": round(p_g12.diameter_D0, 3),
        "mass_kg": round(p_g12.total_mass(), 2),
        "shilov_mu": round(mu_g12, 3),
        "trim_alpha_deg": round(float(tr_g12["alpha_deg"]), 2),
        "glide_ratio_K": round(float(tr_g12["L_over_D"]), 3),
        "V_vert_ms": round(abs(float(tr_g12["vz_ms"])), 3),
        "pitch_freq_Hz": round(float(pm_g12["freq_Hz"]), 4),
        "strouhal_pitch_fD_V": round(f_nd_g12, 4),
        "pitch_zeta": round(float(pm_g12["zeta"]), 4),
        "literature_expected": "V_vert ~ 7.5-8.5 m/s, K_eff ~ 0.5-0.9, T_pendulum ~ 5-8 s",
    })

    # 3. T-10 7TU scale (D0 = 10.67 m, S0 = 89.4 m^2, payload = 110 kg; Wachlin et al. 2019)
    sc_t10 = 10.67 / p6.diameter_D0
    m_ratio_t10 = 10.5 / p6.canopy_mass_kg
    p_t10 = m.ParachuteSystemParams(
        area_S0=89.4,
        diameter_D0=10.67,
        canopy_mass_kg=10.5,
        canopy_cm_z_m=p6.canopy_cm_z_m * sc_t10,
        canopy_I_axial_kgm2=p6.canopy_I_axial_kgm2 * m_ratio_t10 * (sc_t10 ** 2),
        canopy_I_trans_cm_kgm2=p6.canopy_I_trans_cm_kgm2 * m_ratio_t10 * (sc_t10 ** 2),
        canopy_center_z_m=p6.canopy_center_z_m * sc_t10,
        skirt_radius_m=p6.skirt_radius_m * sc_t10,
        enclosed_air_vol_m3=p6.enclosed_air_vol_m3 * (sc_t10 ** 3),
        payload_mass_kg=110.0,
        payload_riser_m=1.8,
        payload_I_kgm2=(14.0, 14.0, 10.0),
        payload_cd_area_m2=0.45,
        cm_q=0.35,
        cn_r=0.08,
    )
    lin_t10 = ex.LinearizedLongitudinalStability(p_t10, pol_nos, include_added_mass=True)
    m_t10 = lin_t10.jacobian_and_modes()
    tr_t10 = m_t10["trim"]
    pm_t10 = m_t10["modes"][0]
    v_t10 = float(tr_t10["V_ms"])
    mu_t10 = 2.0 * p_t10.total_mass() / (p_t10.rho_kgm3 * p_t10.area_S0 * p_t10.diameter_D0)
    f_nd_t10 = float(pm_t10["freq_Hz"]) * p_t10.diameter_D0 / max(v_t10, 1e-6)
    benchmarks.append({
        "benchmark": "T10_7TU_scale",
        "reference": "Wachlin, Ward & Costello (2019, AST 90)",
        "area_S0_m2": p_t10.area_S0,
        "D0_m": round(p_t10.diameter_D0, 3),
        "mass_kg": round(p_t10.total_mass(), 2),
        "shilov_mu": round(mu_t10, 3),
        "trim_alpha_deg": round(float(tr_t10["alpha_deg"]), 2),
        "glide_ratio_K": round(float(tr_t10["L_over_D"]), 3),
        "V_vert_ms": round(abs(float(tr_t10["vz_ms"])), 3),
        "pitch_freq_Hz": round(float(pm_t10["freq_Hz"]), 4),
        "strouhal_pitch_fD_V": round(f_nd_t10, 4),
        "pitch_zeta": round(float(pm_t10["zeta"]), 4),
        "literature_expected": "V_vert ~ 5.0-6.0 m/s, T_pendulum ~ 4-6 s, CEP ~ 28 m",
    })

    # 4. Payload torsional decoupling benchmark (Gorman & Slegers 2012)
    p_sw = sc.make_params(25.0, 1.5)
    hinge_sw = mf.HingeParams(k_twist_Nm_rad=0.5, c_twist_Nms_rad=0.08, k_bend_Nm_rad=0.0, c_bend_Nms_rad=0.35)
    mdl_sw = mf.Model9DOFTwoBody(params=p_sw, polar=pol_nos, hinge=hinge_sw, wind_fn=sc.wind_w0)
    r_sw = mdl_sw.simulate(
        np.array([0.0, 0.0, 400.0]), np.array([1.5, 0.0, -7.0]), m.NoControl(),
        initial_omega_S=np.array([0.0, 0.0, math.radians(40.0)]),
        dt=0.04 if smoke else 0.02, max_time=12.0 if smoke else 35.0,
    )
    twist_max = float(np.max(np.abs(r_sw["rel_twist_deg"])))
    canopy_yaw_max = float(np.max(np.abs(np.degrees(r_sw["omega_b"][:, 2]))))
    payload_yaw_max = float(np.max(np.abs(np.degrees(r_sw["omega_s"][:, 2]))))
    f_twist_analyt = math.sqrt(0.5 / p_sw.payload_I_kgm2[2]) / (2.0 * math.pi)
    return {
        "dimensionless_benchmarks": benchmarks,
        "torsional_decoupling_check": {
            "reference": "Gorman & Slegers (2012, J. Aircraft 49(2))",
            "max_rel_twist_deg": round(twist_max, 2),
            "max_canopy_yaw_rate_deg_s": round(canopy_yaw_max, 2),
            "max_payload_yaw_rate_deg_s": round(payload_yaw_max, 2),
            "decoupling_ratio_payload_to_canopy": round(payload_yaw_max / max(canopy_yaw_max, 1e-3), 1),
            "analytical_twist_freq_Hz": round(f_twist_analyt, 3),
        },
    }


def run_dyn_sensitivity_validation(out_dir: Path, workers: int, smoke: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_mc_s = 2 if smoke else 50
    scens = sc.generate_mc_scenarios(n=n_mc_s, seed=20261215, h0_m=(120.0 if smoke else 600.0))
    dt = 0.04 if smoke else 0.02

    jobs: list[dict[str, Any]] = []
    # S1: lateral_gain & spin_moment_gain sweep
    lat_pairs = [(0.50, 0.0), (1.00, 0.0), (1.25, 0.005)] if smoke else [
        (0.50, 0.0), (0.75, 0.0), (1.00, 0.0), (1.25, 0.0),
        (1.00, -0.005), (1.00, -0.002), (1.00, +0.002), (1.00, +0.005),
    ]
    for lg, sg in lat_pairs:
        key = f"lg{int(round(lg*100)):03d}_sg{int(round(sg*1000)):+03d}"
        for s in scens:
            jobs.append({
                "kind": "lat_spin", "key": key,
                "lateral_gain": lg, "spin_moment_gain": sg,
                "scenario": asdict(s), "dt": dt,
            })

    # S2: Added-mass uncertainty +-30% across wing loadings (both polars)
    masses = [25.0, 120.0] if smoke else [10.0, 15.0, 25.0, 40.0, 60.0, 90.0, 120.0]
    for pol_name in ("8928_cfd", "nosarev_exp"):
        for ksc in (0.70, 1.00, 1.30):
            for mp in masses:
                jobs.append({"kind": "am_scale_mode", "polar": pol_name, "k_add_scale": ksc, "mp_kg": mp})

    # S3: Riser length sweep across M4, M5, M7
    risers = [0.50, 1.50] if smoke else [0.25, 0.50, 0.75, 1.00, 1.50, 2.00]
    for mtype in ("M4", "M5", "M7"):
        for lr in risers:
            jobs.append({"kind": "riser_sweep", "model": mtype, "riser_m": lr, "dt": dt, "smoke": smoke})

    lat_grouped: dict[str, list[dict[str, Any]]] = {}
    am_rows: list[dict[str, Any]] = []
    riser_rows: list[dict[str, Any]] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_run_sens_job, jobs):
            k = res["kind"]
            if k == "lat_spin":
                lat_grouped.setdefault(res["key"], []).append(res)
            elif k == "am_scale_mode":
                am_rows.append(res)
            elif k == "riser_sweep":
                riser_rows.append(res)

    lat_summary: list[dict[str, Any]] = []
    for key, rows in sorted(lat_grouped.items()):
        agg = _aggregate_mc(rows)
        agg["key"] = key
        agg["lateral_gain"] = rows[0]["lateral_gain"]
        agg["spin_moment_gain"] = rows[0]["spin_moment_gain"]
        lat_summary.append(agg)

    am_rows.sort(key=lambda r: (r["polar"], r["k_add_scale"], r["mp_kg"]))
    riser_rows.sort(key=lambda r: (r["model"], r["riser_m"]))
    val_block = _run_physical_validation(smoke=smoke)

    _write_csv(out_dir / "sens_lateral_spin.csv", lat_summary)
    _write_csv(out_dir / "sens_added_mass_uncertainty.csv", am_rows)
    _write_csv(out_dir / "sens_riser_length.csv", riser_rows)
    _write_csv(out_dir / "validation_benchmarks.csv", val_block["dimensionless_benchmarks"])

    out = {
        "task": "dyn_sensitivity_validation",
        "smoke": smoke,
        "workers": workers,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "lateral_spin_mc_n": n_mc_s,
        "lateral_spin": lat_summary,
        "added_mass_uncertainty": am_rows,
        "riser_length": riser_rows,
        "physical_validation": val_block,
    }
    (out_dir / "sensitivity_validation_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return out


# =========================================================================
# Task 2: 2D (C_mq, k_w) stability map for M9 (pure delay vs 1st-order lag)
# =========================================================================

def _simulate_m9_pure_delay(
    params: m.ParachuteSystemParams,
    polar: m.PolarTable,
    k_wake: float,
    *,
    dtheta0_deg: float = 3.0,
    dt: float = 0.01,
    t_end: float = 30.0,
) -> dict[str, Any]:
    """Exact Shilov (1971, eq. 17) pure convective transport delay m_z(alpha(t - tau_w))."""
    lin = ex.LinearizedLongitudinalStability(params, polar, include_added_mass=True)
    tr = lin.find_trim()
    xt = tr["x_trim"]
    vx_eq, vz_eq, th_eq = float(xt[0]), float(xt[1]), float(xt[2])
    alpha_eq = float(tr["alpha_deg"])

    th0 = th_eq + math.radians(dtheta0_deg)
    q0 = m.quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), th0)
    r0 = m.quat_to_rotmat(q0)
    v_i0 = r0 @ np.array([vx_eq, 0.0, vz_eq], dtype=float)

    mdl = ex.Model6DOFWakeLagBreathing(
        params=params, polar=polar, wind_fn=sc.wind_w0,
        k_wake=k_wake, beta_wake=1.0,
    )
    v_b0 = r0.T @ v_i0
    y = np.concatenate((np.array([0.0, 0.0, 800.0]), v_b0, q0, np.zeros(3), np.zeros(4), [alpha_eq, 0.0]))
    n_steps = int(round(t_end / dt))
    # Ring/array history of instantaneous alpha(t)
    alpha_hist = np.full(n_steps + 2, alpha_eq, dtype=float)
    alpha_traj = np.empty(n_steps + 1, dtype=float)
    u_zero = np.zeros(4, dtype=float)

    def lookup_delayed(step_idx: int, tau_s: float) -> float:
        if tau_s <= 1e-9 or step_idx <= 0:
            return alpha_eq
        f_idx = step_idx - tau_s / dt
        if f_idx <= 0.0:
            return alpha_eq
        i0 = int(math.floor(f_idx))
        if i0 >= step_idx:
            return float(alpha_hist[step_idx])
        frac = f_idx - i0
        return float((1.0 - frac) * alpha_hist[i0] + frac * alpha_hist[i0 + 1])

    def rhs_delayed(y_cur: np.ndarray, a_del: float) -> np.ndarray:
        y_tmp = y_cur.copy()
        y_tmp[17] = a_del
        dy = mdl.rhs(0.0, y_tmp, u_zero)
        dy[17] = 0.0
        return dy

    t_s = 0.0
    for step in range(n_steps + 1):
        spd = float(np.linalg.norm(y[3:6]))
        if spd >= 1e-6:
            a_inst = math.degrees(math.acos(min(1.0, max(-1.0, -float(y[5]) / spd))))
        else:
            a_inst = 0.0
        alpha_hist[step] = a_inst
        alpha_traj[step] = a_inst
        if step == n_steps or not np.all(np.isfinite(y)) or a_inst > 120.0:
            alpha_traj = alpha_traj[: step + 1]
            break

        tau_w = k_wake * params.diameter_D0 / max(spd, 1.0)
        a_del = lookup_delayed(step, tau_w)
        k1 = rhs_delayed(y, a_del)
        k2 = rhs_delayed(y + 0.5 * dt * k1, a_del)
        k3 = rhs_delayed(y + 0.5 * dt * k2, a_del)
        k4 = rhs_delayed(y + dt * k3, a_del)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        y[6:10] = m.quat_normalize(y[6:10])
        t_s += dt

    i_late = min(len(alpha_traj) - 1, int(round(0.5 * t_end / dt)))
    late = alpha_traj[i_late:]
    p2p_late = float(np.max(late) - np.min(late)) if len(late) > 5 else float("nan")
    a_max = float(np.max(alpha_traj))
    tumbled = bool(a_max > 75.0 or not np.isfinite(p2p_late))
    return {
        "alpha_eq_deg": round(alpha_eq, 3),
        "alpha_max_deg": round(a_max, 3),
        "late_p2p_deg": round(p2p_late, 4) if np.isfinite(p2p_late) else 999.0,
        "exceed_51_deg": bool(a_max > 51.0),
        "lco_or_unstable": bool(tumbled or p2p_late > 0.25),
        "tumbled": tumbled,
    }


def _simulate_m9_first_order(
    params: m.ParachuteSystemParams,
    polar: m.PolarTable,
    k_wake: float,
    *,
    dtheta0_deg: float = 3.0,
    dt: float = 0.01,
    t_end: float = 30.0,
) -> dict[str, Any]:
    lin = ex.LinearizedLongitudinalStability(params, polar, include_added_mass=True)
    tr = lin.find_trim()
    xt = tr["x_trim"]
    vx_eq, vz_eq, th_eq = float(xt[0]), float(xt[1]), float(xt[2])
    alpha_eq = float(tr["alpha_deg"])

    th0 = th_eq + math.radians(dtheta0_deg)
    q0 = m.quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), th0)
    r0 = m.quat_to_rotmat(q0)
    v_i0 = r0 @ np.array([vx_eq, 0.0, vz_eq], dtype=float)

    mdl = ex.Model6DOFWakeLagBreathing(
        params=params, polar=polar, wind_fn=sc.wind_w0,
        k_wake=k_wake, beta_wake=1.0,
    )
    res = mdl.simulate(
        np.array([0.0, 0.0, 800.0]), v_i0, m.NoControl(),
        initial_quat_ib=q0, dt=dt, max_time=t_end, stop_at_ground=False,
    )
    alpha_traj = res["alpha_deg"]
    i_late = min(len(alpha_traj) - 1, int(round(0.5 * t_end / dt)))
    late = alpha_traj[i_late:]
    p2p_late = float(np.max(late) - np.min(late))
    a_max = float(np.max(alpha_traj))
    tumbled = bool(a_max > 75.0 or not np.isfinite(p2p_late))
    return {
        "alpha_eq_deg": round(alpha_eq, 3),
        "alpha_max_deg": round(a_max, 3),
        "late_p2p_deg": round(p2p_late, 4),
        "exceed_51_deg": bool(a_max > 51.0),
        "lco_or_unstable": bool(tumbled or p2p_late > 0.25),
        "tumbled": tumbled,
    }


def _run_m9_grid_point(job: dict[str, Any]) -> dict[str, Any]:
    polar = m.load_polar(job["polar"])
    params = sc.make_params(25.0, 0.5, cm_q=float(job["cm_q"]))
    kw = float(job["k_wake"])
    op = job["operator"]
    if op == "pure_delay":
        r = _simulate_m9_pure_delay(params, polar, kw, dt=job["dt"], t_end=job["t_end"])
    else:
        r = _simulate_m9_first_order(params, polar, kw, dt=job["dt"], t_end=job["t_end"])
    r.update(polar=job["polar"], operator=op, cm_q=round(float(job["cm_q"]), 4), k_wake=round(kw, 4))
    return r


def _shilov_analytical_curve(polar_name: str, kw_vals: list[float]) -> list[dict[str, Any]]:
    """Shilov (1971, eq. 19) asymptotic C_mq_crit(k_w) + baseline Hopf C_mq_crit(0)."""
    polar = m.load_polar(polar_name)
    p0 = sc.make_params(25.0, 0.5, cm_q=0.35)
    lin = ex.LinearizedLongitudinalStability(p0, polar, include_added_mass=True)
    tr = lin.find_trim()
    a_eq = float(tr["alpha_deg"])
    _, _, mz_p, _ = polar.evaluate(min(a_eq + 0.5, float(polar.angles_deg[-1])))
    _, _, mz_m, _ = polar.evaluate(max(a_eq - 0.5, float(polar.angles_deg[0])))
    dmz_dalpha_rad = (mz_p - mz_m) / math.radians(1.0)

    # Exact baseline C_mq_crit(k_w = 0) via bisection
    def max_re(cmq_v: float) -> float:
        r = ex.LinearizedLongitudinalStability(
            sc.make_params(25.0, 0.5, cm_q=cmq_v), polar, include_added_mass=True
        ).jacobian_and_modes()
        return float(r["max_real"])

    lo, hi = 0.0, 0.30
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if max_re(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    cmq0 = 0.5 * (lo + hi)

    # Compute pitch-mode |d_alpha / q| eigenvector coupling factor at trim
    eig_info = ex.LinearizedLongitudinalStability(
        sc.make_params(25.0, 0.5, cm_q=max(cmq0, 0.05)), polar, include_added_mass=True
    ).jacobian_and_modes()
    A = eig_info["A"]
    vals, vecs = np.linalg.eig(A)
    idx_p = int(np.argmax(np.abs(np.imag(vals))))
    v_mode = vecs[:, idx_p]
    # alpha = atan2(vx_b, -vz_b) -> d_alpha = (-vz_b*dvx_b + vx_b*dvz_b) / V^2
    xt = tr["x_trim"]
    vx, vz = float(xt[0]), float(xt[1])
    v2 = vx * vx + vz * vz
    d_alpha_eig = (-vz * v_mode[0] + vx * v_mode[1]) / v2
    da_dt_to_q = float(np.real((vals[idx_p] * d_alpha_eig) / v_mode[3]))

    out = []
    for kw in kw_vals:
        out.append({
            "polar": polar_name,
            "k_wake": round(kw, 4),
            "alpha_eq_deg": round(a_eq, 3),
            "dmz_dalpha_rad": round(dmz_dalpha_rad, 4),
            "cmq_crit_kw0": round(cmq0, 5),
            "da_dt_to_q_mode_factor": round(da_dt_to_q, 4),
            "cmq_shilov_raw": round(cmq0 - kw * dmz_dalpha_rad, 5),
            "cmq_shilov_modal": round(cmq0 - kw * dmz_dalpha_rad * max(da_dt_to_q, 0.0), 5),
        })
    return out


def run_dyn_m9_stability_map(out_dir: Path, workers: int, smoke: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmq_vals = [0.05, 0.25] if smoke else [round(0.025 * i, 4) for i in range(21)]
    kw_vals = [0.0, 3.0] if smoke else [round(0.20 * i, 4) for i in range(16)]
    dt = 0.025 if smoke else 0.01
    t_end = 10.0 if smoke else 30.0

    jobs = []
    for pol_name in ("8928_cfd", "nosarev_exp"):
        for op in ("pure_delay", "first_order"):
            for cmq in cmq_vals:
                for kw in kw_vals:
                    jobs.append({"polar": pol_name, "operator": op, "cm_q": cmq, "k_wake": kw, "dt": dt, "t_end": t_end})

    rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_run_m9_grid_point, jobs, chunksize=max(1, len(jobs) // max(workers * 4, 1))):
            rows.append(r)

    rows.sort(key=lambda r: (r["polar"], r["operator"], r["cm_q"], r["k_wake"]))
    shilov_rows = _shilov_analytical_curve("8928_cfd", kw_vals) + _shilov_analytical_curve("nosarev_exp", kw_vals)

    _write_csv(out_dir / "m9_stability_grid.csv", rows)
    _write_csv(out_dir / "m9_shilov_analytical.csv", shilov_rows)

    # Extract concise summary counts of unstable points per (polar, operator)
    counts: dict[str, int] = {}
    for r in rows:
        k = f"{r['polar']}__{r['operator']}"
        counts[k] = counts.get(k, 0) + (1 if r["lco_or_unstable"] else 0)

    out = {
        "task": "dyn_m9_stability_map",
        "smoke": smoke,
        "workers": workers,
        "n_cmq": len(cmq_vals),
        "n_kw": len(kw_vals),
        "total_runs": len(rows),
        "unstable_point_counts": counts,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "m9_stability_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return out


# =========================================================================
# Task 3: 12-DOF (M8) parametric slack-and-snap load & vertical gust map
# =========================================================================

def _run_12dof_job(job: dict[str, Any]) -> dict[str, Any]:
    polar = m.load_polar("8928_cfd")
    params = sc.make_params(25.0, 0.5)
    w_pay = params.payload_mass_kg * params.gravity_ms2
    kind = job["kind"]
    k_ax = float(job["k_axial"])
    zeta_ax = 0.14
    c_ax = 2.0 * zeta_ax * math.sqrt(k_ax * params.payload_mass_kg)
    wn = math.sqrt(k_ax / params.payload_mass_kg)
    # Enforce RK4 stability margin omega_n * dt <= 0.14
    dt = min(0.002, 0.14 / max(wn, 1.0))
    if job.get("smoke", False):
        dt = min(0.002, 0.22 / max(wn, 1.0))

    if kind == "slack_drop":
        s0_m = float(job["slack_cm"]) / 100.0
        tether = ex.TetherParams(l0_m=0.25, k_axial_N_m=k_ax, c_axial_Ns_m=c_ax)
        mdl = ex.Model12DOFElasticTether(params=params, polar=polar, tether=tether, wind_fn=sc.wind_w0)
        tr = sc.FastRoundParachute6DOF(params=params, polar=polar).solve_neutral_trim()["stable_roots"][0]
        vz = float(tr["V_vert_ms"])
        y0 = mdl.make_equilibrium_state(
            np.array([0.0, 0.0, 300.0]), np.array([1.5, 0.0, -vz]),
            np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3),
            pre_stretch=(s0_m == 0.0), initial_slack_m=s0_m,
        )
        t_max = 3.0 if job.get("smoke", False) else 10.0
        stride = max(1, int(round(0.004 / dt)))
        res = mdl.simulate(
            np.array([0.0, 0.0, 300.0]), np.array([1.5, 0.0, -vz]), m.NoControl(),
            initial_y=y0, dt=dt, record_stride=stride, max_time=t_max, stop_at_ground=False,
        )
        fc = res["hinge_force_N"]
        sl = res["tether_slack"]
        dt_rec = float(res["t"][1] - res["t"][0]) if len(res["t"]) > 1 else dt
        # Count distinct slack intervals (secondary bounce detection)
        transitions = int(np.sum(np.diff(sl.astype(int)) == 1)) + (1 if sl[0] else 0)
        return {
            "kind": kind,
            "slack_cm": float(job["slack_cm"]),
            "k_axial_kNm": round(k_ax / 1000.0, 2),
            "dt_ms": round(dt * 1000.0, 3),
            "snap_load_g": round(float(np.max(fc) / w_pay), 3),
            "snap_force_N": round(float(np.max(fc)), 2),
            "min_load_g": round(float(np.min(fc) / w_pay), 3),
            "slack_total_s": round(float(np.sum(sl) * dt_rec), 4),
            "slack_episodes": transitions,
            "max_stretch_mm": round(float(np.max(res["tether_stretch_mm"])), 2),
            "alpha_max_deg": round(float(np.max(res["alpha_deg"])), 2),
        }

    if kind == "vert_gust":
        wz_amp = float(job["wz_ms"])
        t_g0 = 4.0 if job.get("smoke", False) else 8.0
        dur = 1.2
        t_max = 9.0 if job.get("smoke", False) else 18.0

        def wind_vg(alt: float, t: float) -> np.ndarray:
            if t_g0 <= t <= t_g0 + dur:
                ph = math.pi * (t - t_g0) / dur
                return np.array([0.0, 0.0, wz_amp * math.sin(ph)], dtype=float)
            return np.zeros(3, dtype=float)

        tr = sc.FastRoundParachute6DOF(params=params, polar=polar).solve_neutral_trim()["stable_roots"][0]
        vz = float(tr["V_vert_ms"])
        mtype = job["model"]
        if mtype == "M5":
            mdl5 = mf.Model9DOFTwoBody(params=params, polar=polar, hinge=mf.HingeParams(), wind_fn=wind_vg)
            res = mdl5.simulate(
                np.array([0.0, 0.0, 350.0]), np.array([1.5, 0.0, -vz]), m.NoControl(),
                dt=0.005, max_time=t_max, stop_at_ground=False,
            )
            fc = res["hinge_force_N"]
            return {
                "kind": kind, "model": "M5_9dof", "k_axial_kNm": 0.0, "wz_ms": wz_amp,
                "snap_load_g": round(float(np.max(fc) / w_pay), 3),
                "min_load_g": round(float(np.min(fc) / w_pay), 3),
                "slack_total_s": 0.0,
                "max_stretch_mm": 0.0,
                "alpha_max_deg": round(float(np.max(res["alpha_deg"])), 2),
            }
        tether = ex.TetherParams(l0_m=0.25, k_axial_N_m=k_ax, c_axial_Ns_m=c_ax)
        mdl8 = ex.Model12DOFElasticTether(params=params, polar=polar, tether=tether, wind_fn=wind_vg)
        stride = max(1, int(round(0.005 / dt)))
        res = mdl8.simulate(
            np.array([0.0, 0.0, 350.0]), np.array([1.5, 0.0, -vz]), m.NoControl(),
            dt=dt, record_stride=stride, max_time=t_max, stop_at_ground=False,
        )
        fc = res["hinge_force_N"]
        sl = res["tether_slack"]
        dt_rec = float(res["t"][1] - res["t"][0]) if len(res["t"]) > 1 else dt
        return {
            "kind": kind, "model": "M8_12dof", "k_axial_kNm": round(k_ax / 1000.0, 2), "wz_ms": wz_amp,
            "snap_load_g": round(float(np.max(fc) / w_pay), 3),
            "min_load_g": round(float(np.min(fc) / w_pay), 3),
            "slack_total_s": round(float(np.sum(sl) * dt_rec), 4),
            "max_stretch_mm": round(float(np.max(res["tether_stretch_mm"])), 2),
            "alpha_max_deg": round(float(np.max(res["alpha_deg"])), 2),
        }

    raise ValueError(f"Unknown 12-DOF job kind: {kind!r}")


def run_dyn_12dof_snap_map(out_dir: Path, workers: int, smoke: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    slacks = [0.0, 15.0] if smoke else [0.0, 2.0, 5.0, 10.0, 15.0, 25.0]
    stiffs = [2500.0, 20000.0] if smoke else [1500.0, 2500.0, 5000.0, 10000.0, 20000.0, 40000.0]
    gusts = [-8.5, +5.5] if smoke else [-10.0, -8.5, -6.0, -3.0, +3.0, +5.5, +8.0]

    jobs: list[dict[str, Any]] = []
    for s_cm in slacks:
        for k_ax in stiffs:
            jobs.append({"kind": "slack_drop", "slack_cm": s_cm, "k_axial": k_ax, "smoke": smoke})
    for wz in gusts:
        jobs.append({"kind": "vert_gust", "model": "M5", "k_axial": 5000.0, "wz_ms": wz, "smoke": smoke})
        for k_ax in ([5000.0] if smoke else [2500.0, 5000.0, 20000.0]):
            jobs.append({"kind": "vert_gust", "model": "M8", "k_axial": k_ax, "wz_ms": wz, "smoke": smoke})

    slack_rows: list[dict[str, Any]] = []
    gust_rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_run_12dof_job, jobs):
            if r["kind"] == "slack_drop":
                slack_rows.append(r)
            else:
                gust_rows.append(r)

    slack_rows.sort(key=lambda r: (r["slack_cm"], r["k_axial_kNm"]))
    gust_rows.sort(key=lambda r: (r["wz_ms"], r["model"], r["k_axial_kNm"]))
    _write_csv(out_dir / "snap_slack_stiffness_map.csv", slack_rows)
    _write_csv(out_dir / "snap_vertical_gust_map.csv", gust_rows)

    out = {
        "task": "dyn_12dof_snap_map",
        "smoke": smoke,
        "workers": workers,
        "n_slack_points": len(slack_rows),
        "n_gust_points": len(gust_rows),
        "max_snap_load_g": max((r["snap_load_g"] for r in slack_rows), default=0.0),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "slack_map": slack_rows,
        "gust_map": gust_rows,
    }
    (out_dir / "snap_12dof_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return out


RUNNERS: dict[str, Callable[[Path, int, bool], dict[str, Any]]] = {
    "dyn_mc_guidance": run_dyn_mc_guidance,
    "dyn_sensitivity_validation": run_dyn_sensitivity_validation,
    "dyn_m9_stability_map": run_dyn_m9_stability_map,
    "dyn_12dof_snap_map": run_dyn_12dof_snap_map,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("all",) + TASK_NAMES, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output directory for JSON/CSV files")
    parser.add_argument("--workers", type=int, default=_default_workers(), help="Parallel worker processes")
    parser.add_argument("--smoke", action="store_true", help="Fast reduced-grid smoke test")
    args = parser.parse_args(argv)

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    selected = TASK_NAMES if args.task == "all" else (args.task,)
    for tname in selected:
        sub = args.output / tname if args.task == "all" else args.output
        print(f"[START] {tname} | workers={args.workers} | smoke={args.smoke} -> {sub}", flush=True)
        res = RUNNERS[tname](sub, workers=max(1, args.workers), smoke=args.smoke)
        print(f"[DONE ] {tname} | elapsed={res['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
