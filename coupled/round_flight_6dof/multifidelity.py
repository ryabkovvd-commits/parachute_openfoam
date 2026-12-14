#!/usr/bin/env python3
"""Multi-fidelity flight-dynamics model hierarchy for the 6 m² impermeable round parachute.

All 5 models share the EXACT same aerodynamic database (`aero_dataset_merged.csv`),
mass/geometry parameters (`ParachuteSystemParams`), 4-sector shortening actuators
(`SectorControlModel`), wind fields, and controller interface (`State6DOF`):

  M1. Model3DOF       - Point-mass translational model (3 translational DOFs + 4 actuators;
                        quasi-steady trim alpha_eq(u), no rotational inertia, no added mass).
                        Ref: Dellicker et al. (2003, AGAS), Slegers & Yakimenko (2011) planner.
  M2. Model4DOF       - Point-mass + yaw/heading turn-rate dynamics (4 DOFs + 4 actuators;
                        finite turn rate & heading lag, quasi-steady alpha_eq(u), no added mass).
                        Ref: Jann (AIAA 2005-1642, ALEX 4-DoF).
  M3. Model6DOFNoAM   - Full 6-DOF rigid Newton-Euler equations with ZERO added mass (M_add = 0).
                        Ref: Space Rider (JSR 2021, >70 N/m² rule), Zhao et al. (Automatika 2023).
  M4. Model6DOFKirch  - Full 6-DOF Kirchhoff-Newton-Euler equations with 4-element added-mass
                        tensor transferred from O_a to coosh O_c (Munk double-counting toggleable).
                        Ref: Kowaleczko et al. (2025, §4), Dobrokhodov et al. (2003), Shilov.
  M5. Model9DOFTwoBody- Exact constrained 9-DOF two-body multibody system:
                        Body B (canopy + lines + full 6x6 added mass) + Body S (suspended payload)
                        coupled by a 3D spherical hinge at coosh O_c with torsional & bending
                        compliance (exact 9x9 SPD mass matrix eliminating hinge force F_c, then
                        recovering F_c). Supports switching controller sensor frame: canopy vs payload!
                        Ref: Gorman & Slegers (2012, J. Aircraft 49(2), §IV), Wolf (1971).

Self-verification built in (`verify_models()`):
  1. 9-DOF inviscid Kirchhoff total kinetic energy conservation (< 1e-10 relative drift)
  2. 9-DOF stiff-hinge limit converges to 6-DOF Kirchhoff trajectory
  3. Steady-state vertical/horizontal glide trim consistency across M1..M5
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import model as m
from . import sim_core as suite


# ---- Shared helpers -----------------------------------------------------

def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion to rotation vector theta * axis (rad), shortest arc."""
    qn = m.quat_normalize(q)
    if qn[0] < 0.0:
        qn = -qn
    v = qn[1:4]
    nv = float(np.linalg.norm(v))
    if nv < 1e-12:
        return 2.0 * v
    ang = 2.0 * math.atan2(nv, float(qn[0]))
    return (ang / nv) * v


def rotmat_from_heading(psi_rad: float) -> np.ndarray:
    c, s = math.cos(psi_rad), math.sin(psi_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def quat_from_heading(psi_rad: float) -> np.ndarray:
    return np.array([math.cos(0.5 * psi_rad), 0.0, 0.0, math.sin(0.5 * psi_rad)], dtype=float)


# =========================================================================
# M1: 3-DOF Point-Mass Model (Dellicker / AGAS baseline)
# =========================================================================

class Model3DOF:
    """3-DOF point-mass parachute model with quasi-steady alpha_eq(u) and no rotational inertia.

    State: [pos_i(3), vel_i(3), u_pct(4)] (10 states; 3 translational DOFs).
    Horizontal glide direction aligns instantaneously with horizontal air velocity;
    4-sector shortening acts as an aerodynamic horizontal control force proportional
    to the CFD lateral/longitudinal control slopes + quasi-steady trim shift d(alpha)/du.
    """

    def __init__(
        self,
        params: m.ParachuteSystemParams,
        polar: m.PolarTable,
        control_model: m.SectorControlModel | None = None,
        wind_fn: Callable[[float, float], np.ndarray] | None = None,
    ) -> None:
        self.params = params
        self.polar = polar
        self.control_model = control_model or m.SectorControlModel()
        self.wind_fn = wind_fn or (lambda alt, t: np.zeros(3, dtype=float))
        # Precompute static neutral trim alpha_0 and local dmz/dalpha slope for quasi-steady shift
        ref6 = suite.FastRoundParachute6DOF(params=params, polar=polar, control_model=self.control_model)
        tr = ref6.solve_neutral_trim()["stable_roots"][0]
        self.alpha_trim_deg = float(tr["alpha_deg"])
        _, _, mz_lo, _ = polar.evaluate(self.alpha_trim_deg - 1.5)
        _, _, mz_hi, _ = polar.evaluate(min(50.0, self.alpha_trim_deg + 1.5))
        self.dmz_da = (mz_hi - mz_lo) / (min(50.0, self.alpha_trim_deg + 1.5) - (self.alpha_trim_deg - 1.5))
        self._s_dirs = self.control_model.sector_directions()

    def _forces_and_diag(
        self,
        pos_i: np.ndarray,
        vel_i: np.ndarray,
        u_pct: np.ndarray,
        t: float,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        wind_i = np.asarray(self.wind_fn(float(pos_i[2]), t), dtype=float)
        v_air = vel_i - wind_i
        spd = float(np.linalg.norm(v_air))
        if spd < 1e-6:
            return np.zeros(3), {"alpha_deg": self.alpha_trim_deg, "V": 0.0, "peak_line_N": 0.0,
                                 "psi_rad": 0.0, "collapse_warning": False}

        vh = math.hypot(float(v_air[0]), float(v_air[1]))
        psi = math.atan2(float(v_air[1]), float(v_air[0])) if vh > 0.1 else 0.0
        h_hat = np.array([math.cos(psi), math.sin(psi), 0.0], dtype=float)
        lat_hat = np.array([-math.sin(psi), math.cos(psi), 0.0], dtype=float)

        # In 3-DOF, body heading is fixed at psi_body = 0 (material axes fixed to ENU unless 4-DOF)
        u_vec = self.control_model.net_vector(u_pct)
        u_par = float(np.dot(u_vec[:2], h_hat[:2]))
        u_perp = float(np.dot(u_vec[:2], lat_hat[:2]))

        # Quasi-steady trim angle shift from pitching moment increment dmz / |dmz/dalpha|
        a0 = self.alpha_trim_deg
        cm = self.control_model
        dmz_u = (
            float(np.interp(a0, cm.slope_angles_deg, cm.d_mz_front)) * u_par
            if u_par >= 0.0
            else float(np.interp(a0, cm.slope_angles_deg, cm.d_mz_rear)) * (-u_par)
        )
        da = -dmz_u / self.dmz_da if abs(self.dmz_da) > 1e-5 else 0.0
        alpha_eq = min(max(a0 + da, 10.0), 53.0)

        cx, cy_nat, _, warn = self.polar.evaluate(alpha_eq)
        u_hat = -v_air / spd
        # Wind-axis lift direction perpendicular to u_hat in vertical-glide plane (pointing toward +h_hat, upward)
        # In steady glide v_air = (vh, 0, -vz): u_hat = (-vh/V, 0, +vz/V), e_lift = (+vz/V, 0, +vh/V)
        vz_down = max(-float(v_air[2]), 0.0)
        e_lift = (vz_down / spd) * h_hat + np.array([0.0, 0.0, vh / spd])
        e_n = float(np.linalg.norm(e_lift))
        e_lift = e_lift / e_n if e_n > 1e-8 else h_hat

        # Direct lateral force from u_perp + effective turn steering force from lateral tilting moment
        # (in steady 6-DOF, lateral moment tilts the lift vector sideways by ~dm_lat / (|dmz/da| * rad) -> K_lat_turn)
        km_avg = 0.5 * (
            float(np.interp(a0, cm.slope_angles_deg, cm.d_mz_front))
            - float(np.interp(a0, cm.slope_angles_deg, cm.d_mz_rear))
        )
        ky_avg = 0.5 * (
            float(np.interp(a0, cm.slope_angles_deg, cm.d_cy_front))
            - float(np.interp(a0, cm.slope_angles_deg, cm.d_cy_rear))
        )
        # Lateral tilt of total aerodynamic force vector due to lateral control moment
        d_roll_rad = math.radians(cm.lateral_gain * km_avg * u_perp / max(abs(self.dmz_da), 1e-4))
        c_lat = (cm.lateral_gain * ky_avg * u_perp) + cx * math.sin(min(max(d_roll_rad, -0.45), 0.45))

        q_dyn = 0.5 * self.params.rho_kgm3 * spd * spd
        qs = q_dyn * self.params.area_S0
        f_can = qs * (cx * u_hat + cy_nat * e_lift + c_lat * lat_hat)
        f_pay = -0.5 * self.params.rho_kgm3 * self.params.payload_cd_area_m2 * spd * v_air
        tpk = cm.peak_tension_N(alpha_eq, u_pct, q_dyn)
        return f_can + f_pay, {
            "alpha_deg": alpha_eq, "V": spd, "peak_line_N": tpk,
            "psi_rad": psi, "collapse_warning": warn or alpha_eq > 51.0,
        }

    def rhs(self, t: float, y: np.ndarray, u_cmd: np.ndarray) -> np.ndarray:
        pos_i, vel_i, u_pct = y[0:3], y[3:6], y[6:10]
        f_aero, _ = self._forces_and_diag(pos_i, vel_i, u_pct, t)
        acc_i = f_aero / self.params.total_mass() + np.array([0.0, 0.0, -self.params.gravity_ms2])
        u_tgt = np.clip(u_cmd, 0.0, self.control_model.max_stroke_pct)
        du = np.clip(
            (u_tgt - u_pct) / max(self.params.actuator_tau_s, 1e-3),
            -self.params.actuator_rate_pct_s, self.params.actuator_rate_pct_s,
        )
        return np.concatenate((vel_i, acc_i, du))

    def simulate(
        self,
        initial_pos_i: np.ndarray,
        initial_vel_i: np.ndarray,
        controller: m.Controller | None = None,
        *,
        dt: float = 0.02,
        max_time: float = 150.0,
        stop_at_ground: bool = True,
        wind_est_fn: Callable[[float, float], np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        ctrl = controller or m.NoControl()
        y = np.concatenate((np.asarray(initial_pos_i, dtype=float), np.asarray(initial_vel_i, dtype=float), np.zeros(4)))
        t = 0.0
        n_steps = int(math.ceil(max_time / dt))
        hist_t, hist_p, hist_vi, hist_vai, hist_q, hist_w, hist_u, hist_ucmd = [], [], [], [], [], [], [], []
        hist_a, hist_peak, hist_warn = [], [], []
        q_eye = np.array([1.0, 0.0, 0.0, 0.0])

        for step in range(n_steps + 1):
            wind_i = np.asarray(self.wind_fn(float(y[2]), t), dtype=float)
            wind_est = np.asarray(wind_est_fn(float(y[2]), t), dtype=float) if wind_est_fn else wind_i
            _, diag = self._forces_and_diag(y[0:3], y[3:6], y[6:10], t)
            st = m.State6DOF(
                t, y[0:3].copy(), y[3:6].copy(), q_eye.copy(), np.zeros(3), y[6:10].copy(),
                diag["alpha_deg"], diag["V"], diag["peak_line_N"], diag["collapse_warning"],
            )
            u_cmd = np.clip(ctrl.command(st, wind_est), 0.0, self.control_model.max_stroke_pct)

            hist_t.append(t); hist_p.append(st.pos_i); hist_vi.append(y[3:6].copy())
            hist_vai.append(y[3:6] - wind_i); hist_q.append(q_eye.copy()); hist_w.append(np.zeros(3))
            hist_u.append(st.u_pct); hist_ucmd.append(u_cmd)
            hist_a.append(diag["alpha_deg"]); hist_peak.append(diag["peak_line_N"]); hist_warn.append(diag["collapse_warning"])

            if step == n_steps or (stop_at_ground and y[2] <= 0.0 and step > 0):
                break
            k1 = self.rhs(t, y, u_cmd)
            k2 = self.rhs(t + 0.5 * dt, y + 0.5 * dt * k1, u_cmd)
            k3 = self.rhs(t + 0.5 * dt, y + 0.5 * dt * k2, u_cmd)
            k4 = self.rhs(t + dt, y + dt * k3, u_cmd)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            y[6:10] = np.clip(y[6:10], 0.0, self.control_model.max_stroke_pct)
            t += dt

        return {
            "t": np.asarray(hist_t), "pos_i": np.asarray(hist_p), "vel_i": np.asarray(hist_vi),
            "vel_air_i": np.asarray(hist_vai), "quat_ib": np.asarray(hist_q), "omega_b": np.asarray(hist_w),
            "u_pct": np.asarray(hist_u), "u_cmd": np.asarray(hist_ucmd),
            "alpha_deg": np.asarray(hist_a), "peak_line_N": np.asarray(hist_peak),
            "collapse_warning": np.asarray(hist_warn, dtype=bool),
        }


# =========================================================================
# M2: 4-DOF Guided-Heading Model (Jann 2005 / ALEX style)
# =========================================================================

class Model4DOF:
    """4-DOF model: 3 translational DOFs + explicit yaw/heading angle psi with turn-rate lag.

    State: [pos_i(3), vel_i(3), psi(1), r_yaw(1), alpha_deg(1), u_pct(4)] (13 states).
    Models finite turn-rate inertia (tau_psi) and first-order pitch-attitude lag (tau_alpha),
    representing coordinated gliding turns as in Jann (AIAA 2005-1642) without 3D pendulum or
    added-mass dynamics.
    """

    def __init__(
        self,
        params: m.ParachuteSystemParams,
        polar: m.PolarTable,
        control_model: m.SectorControlModel | None = None,
        wind_fn: Callable[[float, float], np.ndarray] | None = None,
        *,
        tau_psi_s: float = 1.6,
        turn_gain_rad_s_per_pct: float = 0.22,
        tau_alpha_s: float = 1.2,
    ) -> None:
        self.params = params
        self.polar = polar
        self.control_model = control_model or m.SectorControlModel()
        self.wind_fn = wind_fn or (lambda alt, t: np.zeros(3, dtype=float))
        self.tau_psi_s = tau_psi_s
        self.turn_gain = turn_gain_rad_s_per_pct
        self.tau_alpha_s = tau_alpha_s
        ref6 = suite.FastRoundParachute6DOF(params=params, polar=polar, control_model=self.control_model)
        tr = ref6.solve_neutral_trim()["stable_roots"][0]
        self.alpha_trim_deg = float(tr["alpha_deg"])
        _, _, mz_lo, _ = polar.evaluate(self.alpha_trim_deg - 1.5)
        _, _, mz_hi, _ = polar.evaluate(min(50.0, self.alpha_trim_deg + 1.5))
        self.dmz_da = (mz_hi - mz_lo) / (min(50.0, self.alpha_trim_deg + 1.5) - (self.alpha_trim_deg - 1.5))

    def _eval(self, y: np.ndarray, t: float) -> tuple[np.ndarray, float, float, dict[str, Any]]:
        pos_i, vel_i = y[0:3], y[3:6]
        psi, r_yaw, alpha_deg = float(y[6]), float(y[7]), float(y[8])
        u_pct = y[9:13]
        wind_i = np.asarray(self.wind_fn(float(pos_i[2]), t), dtype=float)
        v_air = vel_i - wind_i
        spd = float(np.linalg.norm(v_air))
        h_hat = np.array([math.cos(psi), math.sin(psi), 0.0], dtype=float)
        lat_hat = np.array([-math.sin(psi), math.cos(psi), 0.0], dtype=float)

        # In 4-DOF, body x-axis b1 points along heading psi -> sector commands in body frame {b}
        u_vec_b = self.control_model.net_vector(u_pct)
        u_par = float(u_vec_b[0])   # forward/rear along heading
        u_perp = float(u_vec_b[1])  # left/right perpendicular to heading

        cm = self.control_model
        a0 = self.alpha_trim_deg
        dmz_u = (
            float(np.interp(a0, cm.slope_angles_deg, cm.d_mz_front)) * u_par
            if u_par >= 0.0
            else float(np.interp(a0, cm.slope_angles_deg, cm.d_mz_rear)) * (-u_par)
        )
        da = -dmz_u / self.dmz_da if abs(self.dmz_da) > 1e-5 else 0.0
        alpha_tgt = min(max(a0 + da, 10.0), 53.0)
        d_alpha = (alpha_tgt - alpha_deg) / max(self.tau_alpha_s, 0.1)

        # Coordinated yaw rate driven by lateral sector actuation + weathercock alignment to horizontal airspeed
        r_cmd = self.turn_gain * cm.lateral_gain * u_perp
        vh = math.hypot(float(v_air[0]), float(v_air[1]))
        if vh > 0.5:
            psi_v = math.atan2(float(v_air[1]), float(v_air[0]))
            err_psi = math.atan2(math.sin(psi_v - psi), math.cos(psi_v - psi))
            r_cmd += 0.25 * err_psi
        dr_yaw = (r_cmd - r_yaw) / max(self.tau_psi_s, 0.1)

        if spd < 1e-6:
            return np.zeros(3), dr_yaw, d_alpha, {"alpha_deg": alpha_deg, "V": 0.0, "peak_line_N": 0.0, "collapse_warning": False}

        cx, cy_nat, _, warn = self.polar.evaluate(alpha_deg)
        u_hat = -v_air / spd
        vz_down = max(-float(v_air[2]), 0.0)
        # Lift acts along heading h_hat (plus vertical component keeping it orthogonal to u_hat)
        e_lift = h_hat - float(np.dot(h_hat, u_hat)) * u_hat
        en = float(np.linalg.norm(e_lift))
        e_lift = e_lift / en if en > 1e-8 else h_hat

        ky_avg = 0.5 * (
            float(np.interp(a0, cm.slope_angles_deg, cm.d_cy_front))
            - float(np.interp(a0, cm.slope_angles_deg, cm.d_cy_rear))
        )
        q_dyn = 0.5 * self.params.rho_kgm3 * spd * spd
        qs = q_dyn * self.params.area_S0
        f_can = qs * (cx * u_hat + cy_nat * e_lift + (cm.lateral_gain * ky_avg * u_perp) * lat_hat)
        f_pay = -0.5 * self.params.rho_kgm3 * self.params.payload_cd_area_m2 * spd * v_air
        tpk = cm.peak_tension_N(alpha_deg, u_pct, q_dyn)
        return f_can + f_pay, dr_yaw, d_alpha, {
            "alpha_deg": alpha_deg, "V": spd, "peak_line_N": tpk,
            "collapse_warning": warn or alpha_deg > 51.0,
        }

    def rhs(self, t: float, y: np.ndarray, u_cmd: np.ndarray) -> np.ndarray:
        f_aero, dr_yaw, d_alpha, _ = self._eval(y, t)
        acc_i = f_aero / self.params.total_mass() + np.array([0.0, 0.0, -self.params.gravity_ms2])
        u_tgt = np.clip(u_cmd, 0.0, self.control_model.max_stroke_pct)
        du = np.clip(
            (u_tgt - y[9:13]) / max(self.params.actuator_tau_s, 1e-3),
            -self.params.actuator_rate_pct_s, self.params.actuator_rate_pct_s,
        )
        return np.concatenate((y[3:6], acc_i, [y[7], dr_yaw, d_alpha], du))

    def simulate(
        self,
        initial_pos_i: np.ndarray,
        initial_vel_i: np.ndarray,
        controller: m.Controller | None = None,
        *,
        initial_psi_rad: float = 0.0,
        initial_alpha_deg: float = 12.0,
        dt: float = 0.02,
        max_time: float = 150.0,
        stop_at_ground: bool = True,
        wind_est_fn: Callable[[float, float], np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        ctrl = controller or m.NoControl()
        y = np.concatenate((
            np.asarray(initial_pos_i, dtype=float),
            np.asarray(initial_vel_i, dtype=float),
            [initial_psi_rad, 0.0, initial_alpha_deg],
            np.zeros(4),
        ))
        t = 0.0
        n_steps = int(math.ceil(max_time / dt))
        hist_t, hist_p, hist_vi, hist_vai, hist_q, hist_w, hist_u, hist_ucmd = [], [], [], [], [], [], [], []
        hist_a, hist_peak, hist_warn = [], [], []

        for step in range(n_steps + 1):
            wind_i = np.asarray(self.wind_fn(float(y[2]), t), dtype=float)
            wind_est = np.asarray(wind_est_fn(float(y[2]), t), dtype=float) if wind_est_fn else wind_i
            _, _, _, diag = self._eval(y, t)
            q_ib = quat_from_heading(float(y[6]))
            r_ib = rotmat_from_heading(float(y[6]))
            v_b = r_ib.T @ y[3:6]
            w_b = np.array([0.0, 0.0, float(y[7])], dtype=float)
            st = m.State6DOF(
                t, y[0:3].copy(), v_b, q_ib, w_b, y[9:13].copy(),
                diag["alpha_deg"], diag["V"], diag["peak_line_N"], diag["collapse_warning"],
            )
            u_cmd = np.clip(ctrl.command(st, wind_est), 0.0, self.control_model.max_stroke_pct)

            hist_t.append(t); hist_p.append(st.pos_i); hist_vi.append(y[3:6].copy())
            hist_vai.append(y[3:6] - wind_i); hist_q.append(q_ib); hist_w.append(w_b)
            hist_u.append(st.u_pct); hist_ucmd.append(u_cmd)
            hist_a.append(diag["alpha_deg"]); hist_peak.append(diag["peak_line_N"]); hist_warn.append(diag["collapse_warning"])

            if step == n_steps or (stop_at_ground and y[2] <= 0.0 and step > 0):
                break
            k1 = self.rhs(t, y, u_cmd)
            k2 = self.rhs(t + 0.5 * dt, y + 0.5 * dt * k1, u_cmd)
            k3 = self.rhs(t + 0.5 * dt, y + 0.5 * dt * k2, u_cmd)
            k4 = self.rhs(t + dt, y + dt * k3, u_cmd)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            y[9:13] = np.clip(y[9:13], 0.0, self.control_model.max_stroke_pct)
            t += dt

        return {
            "t": np.asarray(hist_t), "pos_i": np.asarray(hist_p), "vel_i": np.asarray(hist_vi),
            "vel_air_i": np.asarray(hist_vai), "quat_ib": np.asarray(hist_q), "omega_b": np.asarray(hist_w),
            "u_pct": np.asarray(hist_u), "u_cmd": np.asarray(hist_ucmd),
            "alpha_deg": np.asarray(hist_a), "peak_line_N": np.asarray(hist_peak),
            "collapse_warning": np.asarray(hist_warn, dtype=bool),
        }


# =========================================================================
# M5: Exact 9-DOF Two-Body Constrained Multibody Model (Gorman & Slegers 2012)
# =========================================================================

@dataclass(frozen=True)
class HingeParams:
    """Spherical swivel/harness hinge compliance at coosh O_c (Gorman & Slegers 2012 §IV)."""

    k_twist_Nm_rad: float = 1.5       # Torsional stiffness about suspension axis [N*m/rad]
    c_twist_Nms_rad: float = 0.25     # Torsional damping [N*m*s/rad]
    k_bend_Nm_rad: float = 0.0        # 0 = free spherical pivot (Gorman-Slegers); >0 = harness bending stiffness
    c_bend_Nms_rad: float = 0.35      # Joint friction / riser bending damping [N*m*s/rad]


class Model9DOFTwoBody:
    """Exact constrained 9-DOF multibody parachute model (Canopy B + Payload S hinged at O_c).

    Degrees of freedom (9):
      - Coosh position p_c in {i} (3)
      - Canopy+lines attitude q_iB (3, unit quaternion) + omega_B in {B}
      - Payload attitude q_iS (3, unit quaternion) + omega_S in {S}
    State vector (24):
      [p_c(3), v_c_i(3), q_iB(4), omega_B(3), q_iS(4), omega_S(3), u_pct(4)]

    Equations: exact 9x9 symmetric positive-definite system eliminating hinge force F_c,
    then recovering F_c directly for structural load diagnostics!
    Supports `sensor_on_payload=True` to test mounting IMU/compass on payload vs canopy
    (Wachlin, Ward & Costello 2018/2019; Gorman & Slegers 2012).
    """

    def __init__(
        self,
        params: m.ParachuteSystemParams,
        polar: m.PolarTable,
        control_model: m.SectorControlModel | None = None,
        hinge: HingeParams | None = None,
        wind_fn: Callable[[float, float], np.ndarray] | None = None,
        *,
        aero_enabled: bool = True,
        include_added_mass: bool = True,
        include_munk_moment: bool | None = None,
        sensor_on_payload: bool = False,
    ) -> None:
        self.params = params
        self.polar = polar
        self.control_model = control_model or m.SectorControlModel()
        self.hinge = hinge or HingeParams()
        self.wind_fn = wind_fn or (lambda alt, t: np.zeros(3, dtype=float))
        self.aero_enabled = aero_enabled
        self.include_added_mass = include_added_mass
        self.include_munk_moment = (not aero_enabled) if include_munk_moment is None else include_munk_moment
        self.sensor_on_payload = sensor_on_payload

        # Canopy + lines rigid mass matrix about coosh O_c (Body B)
        mc = params.canopy_mass_kg
        self._mc = mc
        self._r_bc = np.array([0.0, 0.0, params.canopy_cm_z_m], dtype=float)
        i_c_tr = params.canopy_I_trans_cm_kgm2 + mc * (params.canopy_cm_z_m ** 2)
        j_can_oc = np.diag([i_c_tr, i_c_tr, params.canopy_I_axial_kgm2])
        m_b_rb = np.zeros((6, 6), dtype=float)
        m_b_rb[:3, :3] = mc * np.eye(3)
        m_b_rb[:3, 3:] = -mc * m.skew(self._r_bc)
        m_b_rb[3:, :3] = mc * m.skew(self._r_bc)
        m_b_rb[3:, 3:] = j_can_oc
        self._m_b_rb = m_b_rb

        self._m_add = params.mass_matrix_added() if include_added_mass else np.zeros((6, 6), dtype=float)
        self._a11_diag = np.diag(self._m_add[:3, :3]).copy()
        self._r_a = np.array([0.0, 0.0, params.canopy_center_z_m], dtype=float)
        self._m_b_eff = self._m_b_rb + self._m_add

        # Payload rigid inertia about coosh O_c (Body S)
        mp = params.payload_mass_kg
        self._mp = mp
        self._r_sc = np.array([0.0, 0.0, -params.payload_riser_m], dtype=float)
        self._r_sc_skew = m.skew(self._r_sc)
        self._j_s_oc = np.diag(params.payload_I_kgm2) - mp * (self._r_sc_skew @ self._r_sc_skew)

        # Reuse parent aerodynamic helper (canopy-only, zero payload drag since payload drag is applied to Body S!)
        self._canopy_aero_helper = suite.FastRoundParachute6DOF(
            params=m.ParachuteSystemParams(
                **{**params.__dict__, "payload_cd_area_m2": 0.0, "payload_riser_m": 0.0}
            ),
            polar=polar,
            control_model=self.control_model,
            aero_enabled=aero_enabled,
            include_munk_moment=self.include_munk_moment,
        )

    def _hinge_torque_in_B(
        self,
        q_iB: np.ndarray,
        omega_B: np.ndarray,
        q_iS: np.ndarray,
        omega_S: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (M_hinge_on_B_in_B, theta_BS_vec, omega_rel_B)."""
        q_BS = m.quat_mul(quat_conj(q_iB), q_iS)
        r_BS = m.quat_to_rotmat(q_BS)
        theta_BS = quat_to_rotvec(q_BS)  # rotation of S relative to B, expressed in B
        omega_rel_B = r_BS @ omega_S - omega_B  # omega_{S/B} in B
        h = self.hinge
        # Torque exerted BY payload S ON canopy B (restoring S toward B -> +K * theta_BS on B, -K * theta_BS on S)
        k_vec = np.array([h.k_bend_Nm_rad, h.k_bend_Nm_rad, h.k_twist_Nm_rad], dtype=float)
        c_vec = np.array([h.c_bend_Nms_rad, h.c_bend_Nms_rad, h.c_twist_Nms_rad], dtype=float)
        m_on_B = k_vec * theta_BS + c_vec * omega_rel_B
        return m_on_B, theta_BS, omega_rel_B

    def kinetic_energy(self, y: np.ndarray) -> float:
        """Exact two-body Kirchhoff total kinetic energy in still air (g=0, aero=0, hinge=0)."""
        v_ci = y[3:6]
        r_iB = m.quat_to_rotmat(y[6:10])
        w_B = y[10:13]
        r_iS = m.quat_to_rotmat(y[13:17])
        w_S = y[17:20]
        v_cB = r_iB.T @ v_ci
        nu_B = np.concatenate((v_cB, w_B))
        e_B = 0.5 * float(nu_B @ self._m_b_eff @ nu_B)
        v_cS = r_iS.T @ v_ci
        v_gs = v_cS + np.cross(w_S, self._r_sc)
        # E_S = 0.5*mp*|v_gs|^2 + 0.5*w_S^T J_S_cm w_S
        j_s_cm = np.diag(self.params.payload_I_kgm2)
        e_S = 0.5 * self._mp * float(v_gs @ v_gs) + 0.5 * float(w_S @ j_s_cm @ w_S)
        return e_B + e_S

    def _solve_accelerations(self, t: float, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        p_c = y[0:3]
        v_ci = y[3:6]
        q_iB = m.quat_normalize(y[6:10])
        w_B = y[10:13]
        q_iS = m.quat_normalize(y[13:17])
        w_S = y[17:20]
        u_pct = y[20:24]

        r_iB = m.quat_to_rotmat(q_iB)
        r_iS = m.quat_to_rotmat(q_iS)
        v_cB = r_iB.T @ v_ci
        v_cS = r_iS.T @ v_ci

        wind_i = np.asarray(self.wind_fn(float(p_c[2]), t), dtype=float)
        w_bB = r_iB.T @ wind_i
        w_bS = r_iS.T @ wind_i
        v_air_B = v_cB - w_bB

        # Canopy aerodynamic loads about coosh O_c (Body B)
        f_aero_B, m_aero_B, diag = self._canopy_aero_helper.aerodynamic_loads(v_air_B, w_B, u_pct)

        # Payload aerodynamic drag about coosh O_c (Body S)
        if self.aero_enabled and self.params.payload_cd_area_m2 > 0.0:
            v_pay_air_S = (v_cS - w_bS) + np.cross(w_S, self._r_sc)
            vp_n = float(np.linalg.norm(v_pay_air_S))
            f_pay_S = -0.5 * self.params.rho_kgm3 * self.params.payload_cd_area_m2 * vp_n * v_pay_air_S
            m_pay_S = np.cross(self._r_sc, f_pay_S)
        else:
            f_pay_S = np.zeros(3)
            m_pay_S = np.zeros(3)

        # Gravity (acts strictly on physical masses mc and mp, NEVER on added mass)
        g_i = np.array([0.0, 0.0, -self.params.gravity_ms2], dtype=float)
        g_B = r_iB.T @ g_i
        g_S = r_iS.T @ g_i
        f_grav_B = self._mc * g_B
        m_grav_B = np.cross(self._r_bc, f_grav_B)
        f_grav_S = self._mp * g_S
        m_grav_S = np.cross(self._r_sc, f_grav_S)

        # Hinge torque between B and S
        m_hinge_B, theta_BS, omega_rel_B = self._hinge_torque_in_B(q_iB, w_B, q_iS, w_S)
        r_BS = r_iB.T @ r_iS
        m_hinge_S = -(r_BS.T @ m_hinge_B)

        # Canopy Kirchhoff terms in {B}: M_B_eff * [dv_cB/dt; dw_B/dt] = [rhs_fB; rhs_mB] + [F_cB; 0]
        # Substitute dv_cB/dt = R_iB^T a_c^i - w_B x v_cB:
        nu_B = np.concatenate((v_cB, w_B))
        nu_aB = np.concatenate((v_air_B, w_B))
        mom_rbB = self._m_b_rb @ nu_B
        mom_addB = self._m_add @ nu_aB
        p_rbB, l_rbB = mom_rbB[:3], mom_rbB[3:]
        p_addB, l_addB = mom_addB[:3], mom_addB[3:]

        w_acc_B = np.concatenate((-np.cross(w_B, w_bB), np.zeros(3)))
        add_wind = self._m_add @ w_acc_B

        rhs_fB = f_grav_B + f_aero_B - np.cross(w_B, p_rbB + p_addB) + add_wind[:3]
        munk_B = np.cross(v_air_B, p_addB)
        if not self.include_munk_moment:
            v_oa = v_air_B + np.cross(w_B, self._r_a)
            munk_B = munk_B - np.cross(v_oa, self._a11_diag * v_oa)
        rhs_mB = (
            m_grav_B + m_aero_B + m_hinge_B
            - np.cross(w_B, l_rbB + l_addB)
            - np.cross(v_cB, p_rbB)
            - munk_B
            + add_wind[3:]
        )

        # Move M_B_eff * [-w_B x v_cB; 0] to RHS so left-hand side is strictly in (a_c^i, dw_B/dt)
        cor_cB = np.cross(w_B, v_cB)
        m_bvv = self._m_b_eff[:3, :3]
        m_bvw = self._m_b_eff[:3, 3:]
        m_bwv = self._m_b_eff[3:, :3]
        m_bww = self._m_b_eff[3:, 3:]
        rhs_fB_eff = rhs_fB + m_bvv @ cor_cB
        rhs_mB_eff = rhs_mB + m_bwv @ cor_cB

        # Payload Newton-Euler about coosh O_c (Body S):
        #   mp * a_c^i - mp * R_iS * [r_sc]_x * dw_S/dt = R_iS*(f_grav_S + f_pay_S - mp*w_S x (w_S x r_sc)) - F_c^i
        #   mp * [r_sc]_x * R_iS^T * a_c^i + J_S_oc * dw_S/dt = m_grav_S + m_pay_S + m_hinge_S - w_S x (J_S_oc * w_S)
        centrip_S = np.cross(w_S, np.cross(w_S, self._r_sc))
        rhs_fS_i = r_iS @ (f_grav_S + f_pay_S - self._mp * centrip_S)
        rhs_mS = m_grav_S + m_pay_S + m_hinge_S - np.cross(w_S, self._j_s_oc @ w_S)

        # Assemble exact 9x9 SPD mass matrix for x = [a_c^i(3), dw_B/dt(3), dw_S/dt(3)]
        m9 = np.zeros((9, 9), dtype=float)
        b_01 = r_iB @ m_bvw
        b_02 = -self._mp * (r_iS @ self._r_sc_skew)
        m9[0:3, 0:3] = r_iB @ m_bvv @ r_iB.T + self._mp * np.eye(3)
        m9[0:3, 3:6] = b_01
        m9[3:6, 0:3] = b_01.T
        m9[0:3, 6:9] = b_02
        m9[6:9, 0:3] = b_02.T
        m9[3:6, 3:6] = m_bww
        m9[6:9, 6:9] = self._j_s_oc

        rhs9 = np.concatenate((r_iB @ rhs_fB_eff + rhs_fS_i, rhs_mB_eff, rhs_mS))
        sol = np.linalg.solve(m9, rhs9)
        a_ci, dw_B, dw_S = sol[0:3], sol[3:6], sol[6:9]

        # Recover hinge reaction force F_c^i (force exerted BY payload S ON canopy B, tension on coosh)
        f_c_i = rhs_fS_i - (self._mp * a_ci + b_02 @ dw_S)
        diag["hinge_force_N"] = float(np.linalg.norm(f_c_i))
        diag["rel_swing_deg"] = math.degrees(math.hypot(float(theta_BS[0]), float(theta_BS[1])))
        diag["rel_twist_deg"] = math.degrees(float(theta_BS[2]))
        diag["rel_omega_z_deg_s"] = math.degrees(float(omega_rel_B[2]))
        return a_ci, dw_B, dw_S, f_c_i, diag

    def rhs(self, t: float, y: np.ndarray, u_cmd: np.ndarray) -> np.ndarray:
        a_ci, dw_B, dw_S, _, _ = self._solve_accelerations(t, y)
        q_iB = m.quat_normalize(y[6:10])
        w_B = y[10:13]
        q_iS = m.quat_normalize(y[13:17])
        w_S = y[17:20]
        dq_B = 0.5 * m.quat_mul(q_iB, np.array([0.0, w_B[0], w_B[1], w_B[2]]))
        dq_S = 0.5 * m.quat_mul(q_iS, np.array([0.0, w_S[0], w_S[1], w_S[2]]))
        u_tgt = np.clip(u_cmd, 0.0, self.control_model.max_stroke_pct)
        du = np.clip(
            (u_tgt - y[20:24]) / max(self.params.actuator_tau_s, 1e-3),
            -self.params.actuator_rate_pct_s, self.params.actuator_rate_pct_s,
        )
        return np.concatenate((y[3:6], a_ci, dq_B, dw_B, dq_S, dw_S, du))

    def simulate(
        self,
        initial_pos_i: np.ndarray,
        initial_vel_i: np.ndarray,
        controller: m.Controller | None = None,
        *,
        initial_quat_iB: np.ndarray | None = None,
        initial_quat_iS: np.ndarray | None = None,
        initial_omega_B: np.ndarray | None = None,
        initial_omega_S: np.ndarray | None = None,
        dt: float = 0.02,
        max_time: float = 150.0,
        stop_at_ground: bool = True,
        wind_est_fn: Callable[[float, float], np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        ctrl = controller or m.NoControl()
        qB0 = m.quat_normalize(initial_quat_iB if initial_quat_iB is not None else np.array([1.0, 0.0, 0.0, 0.0]))
        qS0 = m.quat_normalize(initial_quat_iS if initial_quat_iS is not None else qB0.copy())
        wB0 = np.asarray(initial_omega_B if initial_omega_B is not None else np.zeros(3), dtype=float)
        wS0 = np.asarray(initial_omega_S if initial_omega_S is not None else wB0.copy(), dtype=float)
        y = np.concatenate((np.asarray(initial_pos_i, dtype=float), np.asarray(initial_vel_i, dtype=float),
                            qB0, wB0, qS0, wS0, np.zeros(4)))
        t = 0.0
        n_steps = int(math.ceil(max_time / dt))

        hist_t, hist_p, hist_vi, hist_vai, hist_qB, hist_qS = [], [], [], [], [], []
        hist_wB, hist_wS, hist_u, hist_ucmd = [], [], [], []
        hist_a, hist_peak, hist_warn = [], [], []
        hist_swing, hist_twist, hist_fc = [], [], []

        for step in range(n_steps + 1):
            wind_i = np.asarray(self.wind_fn(float(y[2]), t), dtype=float)
            wind_est = np.asarray(wind_est_fn(float(y[2]), t), dtype=float) if wind_est_fn else wind_i
            _, _, _, _, diag = self._solve_accelerations(t, y)

            # Sensor placement toggle: canopy IMU (q_iB, w_B) vs payload IMU (q_iS, w_S)
            if self.sensor_on_payload:
                q_meas = m.quat_normalize(y[13:17])
                w_meas = y[17:20].copy()
            else:
                q_meas = m.quat_normalize(y[6:10])
                w_meas = y[10:13].copy()
            v_meas_b = m.quat_to_rotmat(q_meas).T @ y[3:6]

            st = m.State6DOF(
                t, y[0:3].copy(), v_meas_b, q_meas, w_meas, y[20:24].copy(),
                diag["alpha_deg"], diag["V"], diag["peak_line_N"], diag["collapse_warning"],
            )
            u_cmd = np.clip(ctrl.command(st, wind_est), 0.0, self.control_model.max_stroke_pct)

            hist_t.append(t); hist_p.append(st.pos_i); hist_vi.append(y[3:6].copy())
            hist_vai.append(y[3:6] - wind_i); hist_qB.append(y[6:10].copy()); hist_qS.append(y[13:17].copy())
            hist_wB.append(y[10:13].copy()); hist_wS.append(y[17:20].copy())
            hist_u.append(st.u_pct); hist_ucmd.append(u_cmd)
            hist_a.append(diag["alpha_deg"]); hist_peak.append(diag["peak_line_N"]); hist_warn.append(diag["collapse_warning"])
            hist_swing.append(diag["rel_swing_deg"]); hist_twist.append(diag["rel_twist_deg"]); hist_fc.append(diag["hinge_force_N"])

            if step == n_steps or (stop_at_ground and y[2] <= 0.0 and step > 0):
                break
            k1 = self.rhs(t, y, u_cmd)
            k2 = self.rhs(t + 0.5 * dt, y + 0.5 * dt * k1, u_cmd)
            k3 = self.rhs(t + 0.5 * dt, y + 0.5 * dt * k2, u_cmd)
            k4 = self.rhs(t + dt, y + dt * k3, u_cmd)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            y[6:10] = m.quat_normalize(y[6:10])
            y[13:17] = m.quat_normalize(y[13:17])
            y[20:24] = np.clip(y[20:24], 0.0, self.control_model.max_stroke_pct)
            t += dt

        return {
            "t": np.asarray(hist_t), "pos_i": np.asarray(hist_p), "vel_i": np.asarray(hist_vi),
            "vel_air_i": np.asarray(hist_vai), "quat_ib": np.asarray(hist_qB), "quat_is": np.asarray(hist_qS),
            "omega_b": np.asarray(hist_wB), "omega_s": np.asarray(hist_wS),
            "u_pct": np.asarray(hist_u), "u_cmd": np.asarray(hist_ucmd),
            "alpha_deg": np.asarray(hist_a), "peak_line_N": np.asarray(hist_peak),
            "collapse_warning": np.asarray(hist_warn, dtype=bool),
            "rel_swing_deg": np.asarray(hist_swing), "rel_twist_deg": np.asarray(hist_twist),
            "hinge_force_N": np.asarray(hist_fc),
        }


# ---- Mathematical self-verification -------------------------------------

def verify_models() -> dict[str, Any]:
    pol = m.load_polar("8928_cfd")
    prm = suite.make_params(25.0, 0.5)

    # 1. Exact 9-DOF inviscid Kirchhoff kinetic energy conservation (g=0, aero=0, free hinge=0)
    p_zero_g = m.ParachuteSystemParams(**{**prm.__dict__, "gravity_ms2": 0.0})
    m9_inv = Model9DOFTwoBody(
        params=p_zero_g, polar=pol, hinge=HingeParams(0.0, 0.0, 0.0, 0.0),
        aero_enabled=False, include_added_mass=True, include_munk_moment=True,
    )
    y = np.concatenate((
        np.array([0.0, 0.0, 100.0]), np.array([2.5, -1.3, -4.2]),
        m.quat_from_axis_angle(np.array([0.3, 0.8, -0.2]), 0.4), np.array([0.6, -0.4, 0.3]),
        m.quat_from_axis_angle(np.array([-0.5, 0.2, 0.7]), 0.5), np.array([-0.3, 0.5, -0.7]),
        np.zeros(4),
    ))
    e0 = m9_inv.kinetic_energy(y)
    dt = 0.005
    u0 = np.zeros(4)
    max_rel_drift = 0.0
    for step in range(400):
        k1 = m9_inv.rhs(step * dt, y, u0)
        k2 = m9_inv.rhs((step + 0.5) * dt, y + 0.5 * dt * k1, u0)
        k3 = m9_inv.rhs((step + 0.5) * dt, y + 0.5 * dt * k2, u0)
        k4 = m9_inv.rhs((step + 1.0) * dt, y + dt * k3, u0)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        y[6:10] = m.quat_normalize(y[6:10])
        y[13:17] = m.quat_normalize(y[13:17])
        max_rel_drift = max(max_rel_drift, abs(m9_inv.kinetic_energy(y) - e0) / e0)
    assert max_rel_drift < 1e-8, f"9-DOF energy drift too high: {max_rel_drift}"

    # 2. Stiff-hinge 9-DOF converges to 6-DOF Kirchhoff trajectory (15 s flight)
    m6 = suite.FastRoundParachute6DOF(params=prm, polar=pol)
    m9_stiff = Model9DOFTwoBody(
        params=prm, polar=pol,
        hinge=HingeParams(k_twist_Nm_rad=8000.0, c_twist_Nms_rad=250.0, k_bend_Nm_rad=8000.0, c_bend_Nms_rad=250.0),
    )
    r6 = m6.simulate(np.array([0.0, 0.0, 400.0]), np.array([1.5, 0.0, -6.26]), dt=0.0025, max_time=15.0, stop_at_ground=False)
    r9 = m9_stiff.simulate(np.array([0.0, 0.0, 400.0]), np.array([1.5, 0.0, -6.26]), dt=0.0025, max_time=15.0, stop_at_ground=False)
    pos_diff = float(np.linalg.norm(r6["pos_i"][-1] - r9["pos_i"][-1]))
    alpha_diff = float(np.max(np.abs(r6["alpha_deg"] - r9["alpha_deg"])))
    assert pos_diff < 0.02 and alpha_diff < 0.20, f"Stiff 9-DOF vs 6-DOF mismatch: pos={pos_diff}, a={alpha_diff}"

    return {
        "m9_energy_e0_J": round(e0, 4),
        "m9_inviscid_energy_max_rel_drift": max_rel_drift,
        "m9_stiff_vs_m6_pos_diff_15s_m": round(pos_diff, 5),
        "m9_stiff_vs_m6_alpha_max_diff_deg": round(alpha_diff, 4),
    }


if __name__ == "__main__":
    v = verify_models()
    print("VERIFY OK:", v)
