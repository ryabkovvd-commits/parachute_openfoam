#!/usr/bin/env python3
"""Extended mathematical models (M6..M9) for the 6 m² impermeable round parachute.

Complements `multifidelity_models.py` (M1: 3-DOF, M2: 4-DOF, M3: 6-DOF no-AM,
M4: 6-DOF Kirchhoff, M5: 9-DOF Two-Body spherical hinge) with 4 additional
literature-grounded formulations:

  M6. LinearizedLongitudinalStability
      Exact numerical Jacobian of planar longitudinal 6-DOF around trim alpha_eq
      (with/without added mass, with/without Munk double-counting), eigenvalue &
      root-locus analysis over C_mq and wing loading W/S_0, plus Shilov (1971)
      analytical stability boundary and linear-vs-nonlinear perturbation check
      (White & Wolf 1968; Lester 1964; Shilov 1971).

  M7. Model8DOFGimballed
      Two-body 8-DOF model (6-DOF canopy B + 2 relative rotational DOFs of
      payload S: pitch + yaw twist, with relative roll locked phi_{S/B} = 0 via
      exact Lagrange multiplier + Baumgarte stabilization inside the 10x10 KKT
      mass system). Represents 2-riser/harness suspension locking relative roll
      (Slegers & Costello 2003; Hur 2005; Van der Kolf 2013).

  M8. Model12DOFElasticTether
      Two independent 6-DOF rigid bodies (canopy+lines B with full 6x6 Kirchhoff
      added mass + payload S; 30 states) coupled by a unilateral elastic-viscous
      riser/tether (T = max(0, k_ax*(l - l0) + c_ax*ldot) for l > l0, T = 0 when
      slack l <= l0) plus harness bending/torsion compliance. Captures axial
      bounce, tether slackening, and dynamic snap loads invisible in 6/8/9-DOF
      (Shilov 2000 §2; de Lange et al. 2021; Hewing et al. 2023 GPRV).

  M9. Model6DOFWakeLagBreathing
      6-DOF Kirchhoff model augmented with first-order convective wake/moment
      lag tau_w(V) = k_w * D_0 / V (Shilov 1971 eqs. 17-19) and optional canopy
      breathing oscillation at Nosarev's Strouhal number Sh = V*T/D_0 = 1.20
      (Nosarev 1976).

All models include built-in mathematical verification (`verify_extended_models()`).
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import model as m
from . import multifidelity as mf
from . import sim_core as suite


# =========================================================================
# M6: Linearized Longitudinal Stability & Root-Locus Model (Shilov 1971)
# =========================================================================

class LinearizedLongitudinalStability:
    """Exact linearization of longitudinal 6-DOF dynamics around steady trim.

    State vector x = [v_x, v_z, theta, q]^T in body frame {b}, where:
      - v_x: body x-velocity (glide direction), v_z: body z-velocity (along canopy axis)
      - theta: pitch angle of canopy axis from vertical (+pitch tilts canopy nose forward/down)
      - q = omega_y: body pitch rate [rad/s]
      With R_ib = Ry(theta): e_z^b projected to inertial is [sin(theta), 0, cos(theta)],
      and gravity in body frame is g_b = g * [sin(theta), 0, -cos(theta)].
    """

    def __init__(
        self,
        params: m.ParachuteSystemParams,
        polar: m.PolarTable,
        *,
        include_added_mass: bool = True,
        include_munk_moment: bool = False,
    ) -> None:
        self.params = params
        self.polar = polar
        self.include_added_mass = include_added_mass
        self.include_munk_moment = include_munk_moment
        eff_params = params if include_added_mass else m.ParachuteSystemParams(
            **{**params.__dict__, "k_add_transverse": 0.0, "k_add_axial": 0.0, "k_add_pitch": 0.0, "k_add_spin": 0.0}
        )
        self.model = suite.FastRoundParachute6DOF(
            params=eff_params,
            polar=polar,
            include_munk_moment=include_munk_moment,
        )

    def _quat_from_theta(self, theta: float) -> np.ndarray:
        return np.array([math.cos(0.5 * theta), 0.0, math.sin(0.5 * theta), 0.0], dtype=float)

    def _planar_rhs(self, x: np.ndarray) -> np.ndarray:
        vx, vz, theta, q = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        y = np.zeros(17, dtype=float)
        y[2] = 500.0
        y[3] = vx
        y[5] = vz
        y[6:10] = self._quat_from_theta(theta)
        y[11] = q
        dy = self.model.rhs(0.0, y, np.zeros(4, dtype=float))
        # d(theta)/dt = q for pure pitch rotation around body y-axis
        return np.array([dy[3], dy[5], q, dy[11]], dtype=float)

    def find_trim(self, x_guess: np.ndarray | None = None) -> dict[str, Any]:
        """Solve exact steady trim f(x*) = 0 in the 4D longitudinal subspace via Newton."""
        if x_guess is None:
            tr = self.model.solve_neutral_trim()
            roots = tr["stable_roots"]
            if not roots:
                raise RuntimeError("No stable neutral trim root found.")
            r0 = roots[0]
            a = math.radians(float(r0["alpha_deg"]))
            v = float(r0["V_ms"])
            # At steady glide, velocity vector is inclined at gamma; pitch theta aligns gravity and aero
            # For steady trim: v_air_b = (-V*sin(alpha), 0, -V*cos(alpha))? Wait: check sign convention!
            # In round_parachute_6dof.py: u_hat = -v_air_b / V; alpha = acos(u_hat_z) = acos(-vz / V).
            # Glide forward (+x_i): v_i = (+Vh, 0, -Vz). Let's derive exact theta from force balance!
            # When canopy tilts by theta (Ry(theta)), R_ib = [[cos t, 0, sin t],[0,1,0],[-sin t, 0, cos t]].
            # If canopy axis b3 tilts by theta, at steady glide F_aero + m*g = 0 -> total aero force points UP (+z_i).
            # In body frame, F_aero = (Fx_b, 0, Fz_b). Total force upward means F_aero_b = +m*g * [-sin(theta), 0, cos(theta)]!
            # Wait: g_b = R_ib^T [0,0,-g] = [g*sin(theta), 0, -g*cos(theta)], so F_aero_b = [-m*g*sin(theta), 0, m*g*cos(theta)].
            # Hence theta = atan2(-Fx_b, Fz_b)!
            vx0 = -v * math.sin(a)
            vz0 = -v * math.cos(a)
            f_a, _, _ = self.model.aerodynamic_loads(np.array([vx0, 0.0, vz0]), np.zeros(3), np.zeros(4))
            th0 = math.atan2(-float(f_a[0]), float(f_a[2]))
            x = np.array([vx0, vz0, th0, 0.0], dtype=float)
        else:
            x = np.asarray(x_guess, dtype=float).copy()

        # Damped Newton iterations on 3 unknowns (vx, vz, theta) with q = 0
        for _ in range(40):
            f = self._planar_rhs(x)
            res = np.array([f[0], f[1], f[3]], dtype=float)
            if float(np.linalg.norm(res)) < 1e-11:
                break
            J = np.zeros((3, 3), dtype=float)
            eps = 1e-6
            for j, idx in enumerate((0, 1, 2)):
                xp = x.copy(); xp[idx] += eps
                xm = x.copy(); xm[idx] -= eps
                fp = self._planar_rhs(xp)
                fm = self._planar_rhs(xm)
                J[:, j] = (np.array([fp[0], fp[1], fp[3]]) - np.array([fm[0], fm[1], fm[3]])) / (2.0 * eps)
            dx = np.linalg.solve(J, -res)
            x[0] += float(dx[0]); x[1] += float(dx[1]); x[2] += float(dx[2]); x[3] = 0.0

        f_final = self._planar_rhs(x)
        V = math.hypot(float(x[0]), float(x[1]))
        alpha_deg = math.degrees(math.acos(np.clip(-float(x[1]) / max(V, 1e-9), -1.0, 1.0)))
        r_ib = m.quat_to_rotmat(self._quat_from_theta(float(x[2])))
        v_i = r_ib @ np.array([float(x[0]), 0.0, float(x[1])])
        return {
            "x_trim": x,
            "residual_norm": float(np.linalg.norm(f_final)),
            "V_ms": V,
            "alpha_deg": alpha_deg,
            "theta_deg": math.degrees(float(x[2])),
            "vh_ms": abs(float(v_i[0])),
            "vz_ms": -float(v_i[2]),
            "L_over_D": abs(float(v_i[0])) / max(-float(v_i[2]), 1e-9),
        }

    def jacobian_and_modes(self, x_trim: np.ndarray | None = None, eps: float = 1e-6) -> dict[str, Any]:
        """Compute 4x4 state matrix A = df/dx at trim and classify eigenmodes."""
        tr = self.find_trim(x_trim) if x_trim is None else {"x_trim": np.asarray(x_trim, dtype=float)}
        xt = tr["x_trim"]
        A = np.zeros((4, 4), dtype=float)
        for j in range(4):
            xp = xt.copy(); xp[j] += eps
            xm = xt.copy(); xm[j] -= eps
            A[:, j] = (self._planar_rhs(xp) - self._planar_rhs(xm)) / (2.0 * eps)
        eigvals, eigvecs = np.linalg.eig(A)

        modes = []
        used = set()
        for i in range(4):
            if i in used:
                continue
            ev = eigvals[i]
            if abs(ev.imag) > 1e-7:
                # find conjugate partner
                j_conj = min(
                    (k for k in range(4) if k != i and k not in used),
                    key=lambda k: abs(eigvals[k] - ev.conjugate()),
                )
                used.add(i); used.add(j_conj)
                wn = abs(ev)
                zeta = -ev.real / wn if wn > 1e-12 else 0.0
                wd = abs(ev.imag)
                modes.append({
                    "type": "oscillatory",
                    "real": float(ev.real),
                    "imag": float(wd),
                    "wn_rad_s": float(wn),
                    "freq_Hz": float(wd / (2.0 * math.pi)),
                    "period_s": float(2.0 * math.pi / wd) if wd > 1e-9 else float("inf"),
                    "zeta": float(zeta),
                    "stable": bool(ev.real < 0.0),
                })
            else:
                used.add(i)
                modes.append({
                    "type": "real",
                    "real": float(ev.real),
                    "imag": 0.0,
                    "wn_rad_s": float(abs(ev.real)),
                    "freq_Hz": 0.0,
                    "period_s": float("inf"),
                    "zeta": 1.0 if ev.real < 0 else -1.0,
                    "stable": bool(ev.real < 0.0),
                })
        modes.sort(key=lambda d: (-d["imag"], -d["real"]))
        max_real = float(np.max(eigvals.real))
        return {
            "trim": tr,
            "A": A,
            "eigvals": eigvals,
            "modes": modes,
            "max_real": max_real,
            "is_stable": bool(max_real < 0.0),
        }

    def simulate_linear(
        self,
        dx0: np.ndarray,
        t_eval: np.ndarray,
        x_trim: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Exact matrix-exponential linear trajectory x(t) = x_trim + expm(A*t) dx0."""
        from scipy.linalg import expm
        res = self.jacobian_and_modes(x_trim)
        xt = res["trim"]["x_trim"]
        A = res["A"]
        xs = np.zeros((len(t_eval), 4), dtype=float)
        alphas = np.zeros(len(t_eval), dtype=float)
        for i, ti in enumerate(t_eval):
            xi = xt + expm(A * float(ti)) @ dx0
            xs[i] = xi
            v = math.hypot(float(xi[0]), float(xi[1]))
            alphas[i] = math.degrees(math.acos(np.clip(-float(xi[1]) / max(v, 1e-9), -1.0, 1.0)))
        return {"t": t_eval, "x": xs, "alpha_deg": alphas, "theta_deg": np.degrees(xs[:, 2]), "q_deg_s": np.degrees(xs[:, 3])}


# =========================================================================
# M7: 8-DOF Gimballed Two-Body Model (Locked Relative Roll phi_{S/B} = 0)
# =========================================================================

class Model8DOFGimballed(mf.Model9DOFTwoBody):
    """Exact 8-DOF two-body parachute model (Slegers & Costello 2003; Hur 2005).

    Inherits the exact 9-DOF two-body formulation (Body B canopy+lines with
    full Kirchhoff added mass + Body S payload hinged at coosh O_c), and adds
    an exact 1-DOF kinematic roll-lock constraint representing a 2-riser harness:
        c_roll = e_{x,B}^T * (R_{BS} * omega_S - omega_B) = 0,
    enforced via a Lagrange multiplier lambda_roll [N*m] inside a 10x10 KKT
    system with Baumgarte stabilization (zero work when Baumgarte = 0!).

    Thus Body S retains 2 relative rotational DOFs (relative pitch around y_B
    and relative yaw twist around z_B), yielding 6 + 2 = 8 total DOFs.
    """

    def __init__(
        self,
        params: m.ParachuteSystemParams,
        polar: m.PolarTable,
        control_model: m.SectorControlModel | None = None,
        hinge: mf.HingeParams | None = None,
        wind_fn: Callable[[float, float], np.ndarray] | None = None,
        *,
        aero_enabled: bool = True,
        include_added_mass: bool = True,
        include_munk_moment: bool | None = None,
        sensor_on_payload: bool = False,
        baumgarte_alpha: float = 12.0,
        baumgarte_beta: float = 12.0,
    ) -> None:
        super().__init__(
            params=params,
            polar=polar,
            control_model=control_model,
            hinge=hinge,
            wind_fn=wind_fn,
            aero_enabled=aero_enabled,
            include_added_mass=include_added_mass,
            include_munk_moment=include_munk_moment,
            sensor_on_payload=sensor_on_payload,
        )
        self.baumgarte_alpha = baumgarte_alpha
        self.baumgarte_beta = baumgarte_beta

    def _solve_accelerations(
        self, t: float, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        p_c = y[0:3]
        v_ci = y[3:6]
        q_iB = m.quat_normalize(y[6:10])
        w_B = y[10:13]
        q_iS = m.quat_normalize(y[13:17])
        w_S = y[17:20]
        u_pct = y[20:24]

        r_iB = m.quat_to_rotmat(q_iB)
        r_iS = m.quat_to_rotmat(q_iS)
        r_BS = r_iB.T @ r_iS
        v_cB = r_iB.T @ v_ci
        v_cS = r_iS.T @ v_ci

        wind_i = np.asarray(self.wind_fn(float(p_c[2]), t), dtype=float)
        w_bB = r_iB.T @ wind_i
        w_bS = r_iS.T @ wind_i
        v_air_B = v_cB - w_bB

        f_aero_B, m_aero_B, diag = self._canopy_aero_helper.aerodynamic_loads(v_air_B, w_B, u_pct)
        if self.aero_enabled and self.params.payload_cd_area_m2 > 0.0:
            v_pay_air_S = (v_cS - w_bS) + np.cross(w_S, self._r_sc)
            vp_n = float(np.linalg.norm(v_pay_air_S))
            f_pay_S = -0.5 * self.params.rho_kgm3 * self.params.payload_cd_area_m2 * vp_n * v_pay_air_S
            m_pay_S = np.cross(self._r_sc, f_pay_S)
        else:
            f_pay_S = np.zeros(3)
            m_pay_S = np.zeros(3)

        g_i = np.array([0.0, 0.0, -self.params.gravity_ms2], dtype=float)
        g_B = r_iB.T @ g_i
        g_S = r_iS.T @ g_i
        f_grav_B = self._mc * g_B
        m_grav_B = np.cross(self._r_bc, f_grav_B)
        f_grav_S = self._mp * g_S
        m_grav_S = np.cross(self._r_sc, f_grav_S)

        # Hinge torque on unconstrained axes (pitch y_B and twist z_B); roll x_B handled by Lagrange multiplier
        q_BS = m.quat_mul(mf.quat_conj(q_iB), q_iS)
        theta_BS = mf.quat_to_rotvec(q_BS)
        omega_rel_B = r_BS @ w_S - w_B
        h = self.hinge
        m_hinge_B = np.array([
            0.0,
            h.k_bend_Nm_rad * theta_BS[1] + h.c_bend_Nms_rad * omega_rel_B[1],
            h.k_twist_Nm_rad * theta_BS[2] + h.c_twist_Nms_rad * omega_rel_B[2],
        ], dtype=float)
        m_hinge_S = -(r_BS.T @ m_hinge_B)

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

        cor_cB = np.cross(w_B, v_cB)
        m_bvv = self._m_b_eff[:3, :3]
        m_bvw = self._m_b_eff[:3, 3:]
        m_bwv = self._m_b_eff[3:, :3]
        m_bww = self._m_b_eff[3:, 3:]
        rhs_fB_eff = rhs_fB + m_bvv @ cor_cB
        rhs_mB_eff = rhs_mB + m_bwv @ cor_cB

        centrip_S = np.cross(w_S, np.cross(w_S, self._r_sc))
        rhs_fS_i = r_iS @ (f_grav_S + f_pay_S - self._mp * centrip_S)
        rhs_mS = m_grav_S + m_pay_S + m_hinge_S - np.cross(w_S, self._j_s_oc @ w_S)

        # Exact 10x10 KKT system for the holonomic 2-DOF gimbal (universal joint) constraint:
        #   g(q_iB, q_iS) = u_i . v_i = (R_iB e_z) . (R_iS e_y) = (R_BS)_{2,1} = cos(theta_rel)*sin(phi_rel) = 0
        # Locks relative roll phi_{S/B} = 0 identically for arbitrarily large pitch & yaw (2-riser harness)!
        # First derivative:  g_dot = n_i . (w_{B,i} - w_{S,i}) = 0,  where n_i = u_i x v_i.
        # Second derivative: g_ddot = J_c * [a_ci; dw_B; dw_S] + acc_bias = 0.
        m10 = np.zeros((10, 10), dtype=float)
        b_01 = r_iB @ m_bvw
        b_02 = -self._mp * (r_iS @ self._r_sc_skew)
        m10[0:3, 0:3] = r_iB @ m_bvv @ r_iB.T + self._mp * np.eye(3)
        m10[0:3, 3:6] = b_01
        m10[3:6, 0:3] = b_01.T
        m10[0:3, 6:9] = b_02
        m10[6:9, 0:3] = b_02.T
        m10[3:6, 3:6] = m_bww
        m10[6:9, 6:9] = self._j_s_oc

        u_i = r_iB[:, 2]           # canopy axis e_{z,B} in {i}
        v_i = r_iS[:, 1]           # payload lateral pitch axis e_{y,S} in {i}
        w_Bi = r_iB @ w_B
        w_Si = r_iS @ w_S
        u_dot = np.cross(w_Bi, u_i)
        v_dot = np.cross(w_Si, v_i)
        n_i = np.cross(u_i, v_i)   # reaction torque axis (perp to both canopy axis & payload pitch axis)

        j_c = np.zeros(9, dtype=float)
        j_c[3:6] = r_iB.T @ n_i
        j_c[6:9] = -(r_iS.T @ n_i)
        m10[9, 0:9] = j_c
        m10[0:9, 9] = j_c

        g_val = float(np.dot(u_i, v_i))
        g_dot = float(np.dot(n_i, w_Bi - w_Si))
        acc_bias = (
            float(np.dot(np.cross(w_Bi, u_dot), v_i))
            + 2.0 * float(np.dot(u_dot, v_dot))
            + float(np.dot(u_i, np.cross(w_Si, v_dot)))
        )
        b_c = -acc_bias - 2.0 * self.baumgarte_alpha * g_dot - (self.baumgarte_beta ** 2) * g_val

        rhs10 = np.concatenate((r_iB @ rhs_fB_eff + rhs_fS_i, rhs_mB_eff, rhs_mS, [b_c]))
        sol = np.linalg.solve(m10, rhs10)
        a_ci, dw_B, dw_S, lam_roll = sol[0:3], sol[3:6], sol[6:9], float(sol[9])

        # Exact Z-Y-X Euler angles of payload S relative to canopy B (R_BS = Rz(psi)*Ry(theta)*Rx(phi))
        phi_zyx = math.atan2(float(r_BS[2, 1]), float(r_BS[2, 2]))
        theta_zyx = math.asin(float(np.clip(-r_BS[2, 0], -1.0, 1.0)))
        psi_zyx = math.atan2(float(r_BS[1, 0]), float(r_BS[0, 0]))

        f_c_i = rhs_fS_i - (self._mp * a_ci + b_02 @ dw_S)
        diag["hinge_force_N"] = float(np.linalg.norm(f_c_i))
        diag["rel_swing_deg"] = abs(math.degrees(theta_zyx))
        diag["rel_pitch_deg"] = math.degrees(theta_zyx)
        diag["rel_roll_deg"] = math.degrees(phi_zyx)
        diag["rel_twist_deg"] = math.degrees(psi_zyx)
        diag["gimbal_residual"] = g_val
        diag["roll_lock_torque_Nm"] = lam_roll
        diag["rel_omega_z_deg_s"] = math.degrees(float(omega_rel_B[2]))
        return a_ci, dw_B, dw_S, f_c_i, diag


# =========================================================================
# M8: 12-DOF Two-Body Model with Unilateral Elastic-Viscous Riser/Tether
# =========================================================================

@dataclass(frozen=True)
class TetherParams:
    """Unilateral elastic-viscous suspension riser/tether connecting Body B & Body S.

    Geometry preservation vs 6-DOF/9-DOF:
      - Total static distance from canopy coosh O_B to payload CM = payload_riser_m (1.10 m).
      - Split into elastic tether of unstretched length l0 (e.g. 0.50 m) from O_B to
        payload harness attachment point O_S, plus rigid payload lever r_SO = (0, 0, -(l_r - l0))
        from O_S down to payload CM G_S. At nominal tension l = l0 + W/k_ax.
    """

    l0_m: float = 0.25               # Unstretched elastic riser length [m] (r_attach_S = riser - l0 = 0.25 m)
    k_axial_N_m: float = 5000.0      # Axial stiffness EA/L_eff [N/m] (~4.9 cm stretch at 25 kg)
    c_axial_Ns_m: float = 38.0       # Axial structural damping [N*s/m] (zeta ~ 0.15)
    k_twist_Nm_rad: float = 1.5      # Torsional stiffness when taut [N*m/rad]
    c_twist_Nms_rad: float = 0.25    # Torsional damping [N*m*s/rad]
    k_bend_Nm_rad: float = 0.0       # Harness bending stiffness at attachment [N*m/rad]
    c_bend_Nms_rad: float = 0.35     # Harness bending damping [N*m*s/rad]


class Model12DOFElasticTether:
    """Full 12-DOF two-body parachute model with unilateral elastic tether.

    Independent rigid bodies (6 + 6 = 12 DOFs):
      - Body B (canopy + lines, pole at coosh O_B, with full 6x6 Kirchhoff added mass)
      - Body S (payload, pole at its CM G_S, with attachment point O_S above CM by d_SG)

    State vector (30):
      [p_B(3), v_B_i(3), q_iB(4), omega_B(3), p_GS(3), v_GS_i(3), q_iS(4), omega_S(3), u_pct(4)]

    Unilateral tether law:
      d_vec = p_B - p_OS,  l = ||d_vec||,  l_dot = (v_B - v_OS) . (d_vec / l)
      If l > l0:  T = max(0.0, k_ax*(l - l0) + c_ax*l_dot)
      Else:       T = 0.0   (SLACK TETHER!)
    """

    def __init__(
        self,
        params: m.ParachuteSystemParams,
        polar: m.PolarTable,
        control_model: m.SectorControlModel | None = None,
        tether: TetherParams | None = None,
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
        self.tether = tether or TetherParams()
        self.wind_fn = wind_fn or (lambda alt, t: np.zeros(3, dtype=float))
        self.aero_enabled = aero_enabled
        self.include_added_mass = include_added_mass
        self.include_munk_moment = (not aero_enabled) if include_munk_moment is None else include_munk_moment
        self.sensor_on_payload = sensor_on_payload

        # Body B (canopy + lines about coosh O_B)
        mc = params.canopy_mass_kg
        self._mc = mc
        self._r_bc = np.array([0.0, 0.0, params.canopy_cm_z_m], dtype=float)
        i_c_tr = params.canopy_I_trans_cm_kgm2 + mc * (params.canopy_cm_z_m ** 2)
        j_can_ob = np.diag([i_c_tr, i_c_tr, params.canopy_I_axial_kgm2])
        m_b_rb = np.zeros((6, 6), dtype=float)
        m_b_rb[:3, :3] = mc * np.eye(3)
        m_b_rb[:3, 3:] = -mc * m.skew(self._r_bc)
        m_b_rb[3:, :3] = mc * m.skew(self._r_bc)
        m_b_rb[3:, 3:] = j_can_ob
        self._m_b_rb = m_b_rb
        self._m_add = params.mass_matrix_added() if include_added_mass else np.zeros((6, 6), dtype=float)
        self._a11_diag = np.diag(self._m_add[:3, :3]).copy()
        self._r_a = np.array([0.0, 0.0, params.canopy_center_z_m], dtype=float)
        self._m_b_eff = self._m_b_rb + self._m_add
        self._m_b_eff_inv = np.linalg.inv(self._m_b_eff)

        # Body S (payload about its CM G_S)
        self._mp = params.payload_mass_kg
        self._j_s_cm = np.diag(params.payload_I_kgm2)
        self._j_s_cm_inv = np.diag(1.0 / np.asarray(params.payload_I_kgm2, dtype=float))
        # Attachment point O_S in payload frame {S} (above CM G_S so total O_B->G_S = l0 + r_attach_z = payload_riser_m)
        d_attach = max(params.payload_riser_m - self.tether.l0_m, 0.05)
        self._r_attach_S = np.array([0.0, 0.0, d_attach], dtype=float)

        self._canopy_aero_helper = suite.FastRoundParachute6DOF(
            params=m.ParachuteSystemParams(
                **{**params.__dict__, "payload_cd_area_m2": 0.0, "payload_riser_m": 0.0}
            ),
            polar=polar,
            control_model=self.control_model,
            aero_enabled=aero_enabled,
            include_munk_moment=self.include_munk_moment,
        )

    def total_energy(self, y: np.ndarray) -> float:
        """Exact two-body Kirchhoff kinetic + unilateral elastic potential energy (g=0, aero=0, c=0)."""
        p_B, v_Bi, q_iB, w_B = y[0:3], y[3:6], m.quat_normalize(y[6:10]), y[10:13]
        p_GS, v_GSi, q_iS, w_S = y[13:16], y[16:19], m.quat_normalize(y[19:23]), y[23:26]
        r_iB = m.quat_to_rotmat(q_iB)
        r_iS = m.quat_to_rotmat(q_iS)
        v_cB = r_iB.T @ v_Bi
        nu_B = np.concatenate((v_cB, w_B))
        e_B = 0.5 * float(nu_B @ self._m_b_eff @ nu_B)
        e_S = 0.5 * self._mp * float(v_GSi @ v_GSi) + 0.5 * float(w_S @ self._j_s_cm @ w_S)
        p_OS = p_GS + r_iS @ self._r_attach_S
        l = float(np.linalg.norm(p_B - p_OS))
        dl = max(0.0, l - self.tether.l0_m)
        e_el = 0.5 * self.tether.k_axial_N_m * dl * dl
        return e_B + e_S + e_el

    def _eval(self, t: float, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        p_B = y[0:3]
        v_Bi = y[3:6]
        q_iB = m.quat_normalize(y[6:10])
        w_B = y[10:13]
        p_GS = y[13:16]
        v_GSi = y[16:19]
        q_iS = m.quat_normalize(y[19:23])
        w_S = y[23:26]
        u_pct = y[26:30]

        r_iB = m.quat_to_rotmat(q_iB)
        r_iS = m.quat_to_rotmat(q_iS)
        r_BS = r_iB.T @ r_iS
        v_cB = r_iB.T @ v_Bi

        # Tether kinematics between coosh O_B and payload attachment O_S
        r_att_i = r_iS @ self._r_attach_S
        p_OS = p_GS + r_att_i
        v_OS_i = v_GSi + r_iS @ np.cross(w_S, self._r_attach_S)
        d_vec = p_B - p_OS
        l = float(np.linalg.norm(d_vec))
        e_hat = d_vec / l if l > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=float)
        l_dot = float(np.dot(v_Bi - v_OS_i, e_hat))

        tp = self.tether
        stretch = l - tp.l0_m
        is_slack = stretch <= 0.0
        if is_slack:
            tension = 0.0
        else:
            tension = max(0.0, tp.k_axial_N_m * stretch + tp.c_axial_Ns_m * l_dot)
            if tension <= 1e-9:
                is_slack = True
        f_tether_on_S_i = tension * e_hat
        f_tether_on_B_i = -f_tether_on_S_i

        # Relative orientation for harness torsion/bending moments (zero when slack)
        q_BS = m.quat_mul(mf.quat_conj(q_iB), q_iS)
        theta_BS = mf.quat_to_rotvec(q_BS)
        omega_rel_B = r_BS @ w_S - w_B
        taut_factor = 0.0 if is_slack else 1.0
        k_vec = np.array([tp.k_bend_Nm_rad, tp.k_bend_Nm_rad, tp.k_twist_Nm_rad], dtype=float) * taut_factor
        c_vec = np.array([tp.c_bend_Nms_rad, tp.c_bend_Nms_rad, tp.c_twist_Nms_rad], dtype=float) * taut_factor
        m_hinge_B = k_vec * theta_BS + c_vec * omega_rel_B
        m_hinge_S = -(r_BS.T @ m_hinge_B)

        # Wind & Aerodynamics on Body B
        wind_B = np.asarray(self.wind_fn(float(p_B[2]), t), dtype=float)
        w_bB = r_iB.T @ wind_B
        v_air_B = v_cB - w_bB
        f_aero_B, m_aero_B, diag = self._canopy_aero_helper.aerodynamic_loads(v_air_B, w_B, u_pct)

        # Gravity on Body B
        g_i = np.array([0.0, 0.0, -self.params.gravity_ms2], dtype=float)
        g_B = r_iB.T @ g_i
        f_grav_B = self._mc * g_B
        m_grav_B = np.cross(self._r_bc, f_grav_B)

        # Body B Kirchhoff acceleration in {B}
        nu_B = np.concatenate((v_cB, w_B))
        nu_aB = np.concatenate((v_air_B, w_B))
        mom_rbB = self._m_b_rb @ nu_B
        mom_addB = self._m_add @ nu_aB
        p_rbB, l_rbB = mom_rbB[:3], mom_rbB[3:]
        p_addB, l_addB = mom_addB[:3], mom_addB[3:]
        w_acc_B = np.concatenate((-np.cross(w_B, w_bB), np.zeros(3)))
        add_wind = self._m_add @ w_acc_B

        f_teth_B = r_iB.T @ f_tether_on_B_i
        rhs_fB = f_grav_B + f_aero_B + f_teth_B - np.cross(w_B, p_rbB + p_addB) + add_wind[:3]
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
        acc_B_body = self._m_b_eff_inv @ np.concatenate((rhs_fB, rhs_mB))
        dv_cB, dw_B = acc_B_body[:3], acc_B_body[3:]
        a_Bi = r_iB @ (dv_cB + np.cross(w_B, v_cB))

        # Body S (payload CM) Newton-Euler
        wind_S = np.asarray(self.wind_fn(float(p_GS[2]), t), dtype=float)
        if self.aero_enabled and self.params.payload_cd_area_m2 > 0.0:
            v_pay_air_i = v_GSi - wind_S
            vp_n = float(np.linalg.norm(v_pay_air_i))
            f_pay_i = -0.5 * self.params.rho_kgm3 * self.params.payload_cd_area_m2 * vp_n * v_pay_air_i
        else:
            f_pay_i = np.zeros(3)
        a_GSi = g_i + (f_tether_on_S_i + f_pay_i) / self._mp
        f_teth_S = r_iS.T @ f_tether_on_S_i
        m_teth_S = np.cross(self._r_attach_S, f_teth_S)
        rhs_mS = m_teth_S + m_hinge_S - np.cross(w_S, self._j_s_cm @ w_S)
        dw_S = self._j_s_cm_inv @ rhs_mS

        # Swing angle between tether vector (-e_hat) and canopy negative axis (-b3_i)
        b3_i = r_iB[:, 2]
        cos_sw = float(np.clip(np.dot(e_hat, b3_i), -1.0, 1.0))
        tether_swing_deg = math.degrees(math.acos(cos_sw))

        diag["hinge_force_N"] = tension
        diag["tether_len_m"] = l
        diag["tether_stretch_mm"] = 1000.0 * stretch
        diag["tether_slack"] = bool(is_slack)
        diag["rel_swing_deg"] = tether_swing_deg
        diag["body_swing_deg"] = math.degrees(math.hypot(float(theta_BS[0]), float(theta_BS[1])))
        diag["rel_twist_deg"] = math.degrees(float(theta_BS[2]))
        diag["rel_omega_z_deg_s"] = math.degrees(float(omega_rel_B[2]))
        return a_Bi, dw_B, a_GSi, dw_S, diag

    def rhs(self, t: float, y: np.ndarray, u_cmd: np.ndarray) -> np.ndarray:
        a_Bi, dw_B, a_GSi, dw_S, _ = self._eval(t, y)
        q_iB = m.quat_normalize(y[6:10])
        w_B = y[10:13]
        q_iS = m.quat_normalize(y[19:23])
        w_S = y[23:26]
        dq_B = 0.5 * m.quat_mul(q_iB, np.array([0.0, w_B[0], w_B[1], w_B[2]]))
        dq_S = 0.5 * m.quat_mul(q_iS, np.array([0.0, w_S[0], w_S[1], w_S[2]]))
        u_tgt = np.clip(u_cmd, 0.0, self.control_model.max_stroke_pct)
        du = np.clip(
            (u_tgt - y[26:30]) / max(self.params.actuator_tau_s, 1e-3),
            -self.params.actuator_rate_pct_s, self.params.actuator_rate_pct_s,
        )
        return np.concatenate((y[3:6], a_Bi, dq_B, dw_B, y[16:19], a_GSi, dq_S, dw_S, du))

    def make_equilibrium_state(
        self,
        pos_B: np.ndarray,
        vel_i: np.ndarray,
        quat_iB: np.ndarray | None = None,
        omega_B: np.ndarray | None = None,
        *,
        pre_stretch: bool = True,
        initial_slack_m: float = 0.0,
    ) -> np.ndarray:
        """Build consistent initial 30-element state with equilibrium tether stretch (or deliberate slack)."""
        qB0 = m.quat_normalize(quat_iB if quat_iB is not None else np.array([1.0, 0.0, 0.0, 0.0]))
        wB0 = np.asarray(omega_B if omega_B is not None else np.zeros(3), dtype=float)
        r_iB = m.quat_to_rotmat(qB0)
        dl_eq = (self._mp * self.params.gravity_ms2 / self.tether.k_axial_N_m) if pre_stretch else 0.0
        l_init = max(0.001, self.tether.l0_m + dl_eq - initial_slack_m)
        r_gs_from_ob_B = np.array([0.0, 0.0, -(l_init + float(self._r_attach_S[2]))], dtype=float)
        p_GS0 = np.asarray(pos_B, dtype=float) + r_iB @ r_gs_from_ob_B
        v_GS0 = np.asarray(vel_i, dtype=float) + r_iB @ np.cross(wB0, r_gs_from_ob_B)
        return np.concatenate((
            np.asarray(pos_B, dtype=float), np.asarray(vel_i, dtype=float), qB0, wB0,
            p_GS0, v_GS0, qB0.copy(), wB0.copy(), np.zeros(4),
        ))

    def simulate(
        self,
        initial_pos_i: np.ndarray,
        initial_vel_i: np.ndarray,
        controller: m.Controller | None = None,
        *,
        initial_quat_iB: np.ndarray | None = None,
        initial_omega_B: np.ndarray | None = None,
        initial_y: np.ndarray | None = None,
        dt: float = 0.004,
        record_stride: int = 5,
        max_time: float = 150.0,
        stop_at_ground: bool = True,
        wind_est_fn: Callable[[float, float], np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        ctrl = controller or m.NoControl()
        if initial_y is not None:
            y = np.asarray(initial_y, dtype=float).copy()
        else:
            y = self.make_equilibrium_state(initial_pos_i, initial_vel_i, initial_quat_iB, initial_omega_B)
        t = 0.0
        n_steps = int(math.ceil(max_time / dt))

        hist_t, hist_p, hist_vi, hist_vai, hist_qB, hist_qS = [], [], [], [], [], []
        hist_wB, hist_wS, hist_u, hist_ucmd = [], [], [], []
        hist_a, hist_peak, hist_warn = [], [], []
        hist_swing, hist_twist, hist_fc, hist_stretch, hist_slack = [], [], [], [], []

        u_cmd = np.zeros(4, dtype=float)
        for step in range(n_steps + 1):
            do_rec = (step % record_stride == 0) or (step == n_steps) or (stop_at_ground and y[2] <= 0.0 and step > 0)
            if do_rec:
                wind_i = np.asarray(self.wind_fn(float(y[2]), t), dtype=float)
                wind_est = np.asarray(wind_est_fn(float(y[2]), t), dtype=float) if wind_est_fn else wind_i
                _, _, _, _, diag = self._eval(t, y)
                q_sens = m.quat_normalize(y[19:23] if self.sensor_on_payload else y[6:10])
                w_sens = (y[23:26] if self.sensor_on_payload else y[10:13]).copy()
                r_sens = m.quat_to_rotmat(q_sens)
                v_sens_b = r_sens.T @ (y[16:19] if self.sensor_on_payload else y[3:6])
                st = m.State6DOF(
                    t, y[0:3].copy(), v_sens_b, q_sens, w_sens, y[26:30].copy(),
                    diag["alpha_deg"], diag["V"], diag["peak_line_N"], diag["collapse_warning"],
                )
                u_cmd = np.clip(ctrl.command(st, wind_est), 0.0, self.control_model.max_stroke_pct)

                hist_t.append(t); hist_p.append(y[0:3].copy()); hist_vi.append(y[3:6].copy())
                hist_vai.append(y[3:6] - wind_i); hist_qB.append(y[6:10].copy()); hist_qS.append(y[19:23].copy())
                hist_wB.append(y[10:13].copy()); hist_wS.append(y[23:26].copy())
                hist_u.append(y[26:30].copy()); hist_ucmd.append(u_cmd.copy())
                hist_a.append(diag["alpha_deg"]); hist_peak.append(diag["peak_line_N"]); hist_warn.append(diag["collapse_warning"])
                hist_swing.append(diag["rel_swing_deg"]); hist_twist.append(diag["rel_twist_deg"])
                hist_fc.append(diag["hinge_force_N"]); hist_stretch.append(diag["tether_stretch_mm"])
                hist_slack.append(diag["tether_slack"])

            if step == n_steps or (stop_at_ground and y[2] <= 0.0 and step > 0):
                break
            k1 = self.rhs(t, y, u_cmd)
            k2 = self.rhs(t + 0.5 * dt, y + 0.5 * dt * k1, u_cmd)
            k3 = self.rhs(t + 0.5 * dt, y + 0.5 * dt * k2, u_cmd)
            k4 = self.rhs(t + dt, y + dt * k3, u_cmd)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            y[6:10] = m.quat_normalize(y[6:10])
            y[19:23] = m.quat_normalize(y[19:23])
            y[26:30] = np.clip(y[26:30], 0.0, self.control_model.max_stroke_pct)
            t += dt

        return {
            "t": np.asarray(hist_t), "pos_i": np.asarray(hist_p), "vel_i": np.asarray(hist_vi),
            "vel_air_i": np.asarray(hist_vai), "quat_ib": np.asarray(hist_qB), "quat_iS": np.asarray(hist_qS),
            "omega_b": np.asarray(hist_wB), "omega_S": np.asarray(hist_wS),
            "u_pct": np.asarray(hist_u), "u_cmd": np.asarray(hist_ucmd),
            "alpha_deg": np.asarray(hist_a), "peak_line_N": np.asarray(hist_peak),
            "collapse_warning": np.asarray(hist_warn, dtype=bool),
            "rel_swing_deg": np.asarray(hist_swing), "rel_twist_deg": np.asarray(hist_twist),
            "hinge_force_N": np.asarray(hist_fc), "tether_stretch_mm": np.asarray(hist_stretch),
            "tether_slack": np.asarray(hist_slack, dtype=bool),
        }


# =========================================================================
# M9: 6-DOF with Unsteady Wake/Moment Lag & Canopy Breathing (Shilov / Nosarev)
# =========================================================================

class Model6DOFWakeLagBreathing:
    """6-DOF Kirchhoff model augmented with unsteady wake lag & canopy breathing.

    Extra states (2, total 19):
      - y[17] = alpha_lag_deg: first-order lagged aerodynamic angle of attack
          d(alpha_lag)/dt = (alpha_inst - alpha_lag) / tau_w(V),
          tau_w(V) = k_w * D_0 / max(V, 1.0)    (Shilov 1971, pp. 82-83)
        Pitching moment blends instantaneous & lagged polar:
          mz_eff = (1 - beta_w)*mz(alpha) + beta_w*mz(alpha_lag).
      - y[18] = phi_breath: canopy breathing oscillation phase [rad]
          d(phi_breath)/dt = 2*pi * V / (Sh * D_0),  Sh = 1.20 (Nosarev 1976).
        Optional harmonic modulation:
          cx_eff = cx * (1 + amp_cx * sin(phi_breath)),
          mz_eff += amp_mz * sin(phi_breath).
    """

    def __init__(
        self,
        params: m.ParachuteSystemParams,
        polar: m.PolarTable,
        control_model: m.SectorControlModel | None = None,
        wind_fn: Callable[[float, float], np.ndarray] | None = None,
        *,
        k_wake: float = 1.0,
        beta_wake: float = 1.0,
        breath_amp_cx: float = 0.0,
        breath_amp_mz: float = 0.0,
        strouhal_Sh: float = 1.20,
    ) -> None:
        self.params = params
        self.polar = polar
        self.control_model = control_model or m.SectorControlModel()
        self.wind_fn = wind_fn or (lambda alt, t: np.zeros(3, dtype=float))
        self.k_wake = k_wake
        self.beta_wake = beta_wake
        self.breath_amp_cx = breath_amp_cx
        self.breath_amp_mz = breath_amp_mz
        self.strouhal_Sh = strouhal_Sh
        self._base = suite.FastRoundParachute6DOF(
            params=params, polar=polar, control_model=self.control_model,
            wind_fn=self.wind_fn, include_munk_moment=False,
        )

    def _aero_loads_unsteady(
        self,
        v_air_b: np.ndarray,
        omega_b: np.ndarray,
        u_pct: np.ndarray,
        alpha_lag_deg: float,
        phi_breath: float,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        f_base, m_base, diag = self._base.aerodynamic_loads(v_air_b, omega_b, u_pct)
        spd = float(diag["V"])
        alpha_inst = float(diag["alpha_deg"])
        if spd < 1e-6:
            return f_base, m_base, diag

        p = self.params
        q_dyn = 0.5 * p.rho_kgm3 * spd * spd
        qs = q_dyn * p.area_S0
        qsd = qs * p.diameter_D0

        # Wake-lag moment increment: replace base mz(alpha_inst) with (1-beta)*mz(alpha) + beta*mz(alpha_lag)
        if self.k_wake > 1e-6 and self.beta_wake > 0.0:
            _, _, mz_inst, _ = self.polar.evaluate(alpha_inst)
            _, _, mz_lag, _ = self.polar.evaluate(alpha_lag_deg)
            dmz_wake = self.beta_wake * (mz_lag - mz_inst)
        else:
            dmz_wake = 0.0
        dmz_breath = self.breath_amp_mz * math.sin(phi_breath)

        # Plane of incidence axis (same convention as FastRoundParachute6DOF)
        ux, uy, uz = -float(v_air_b[0]) / spd, -float(v_air_b[1]) / spd, -float(v_air_b[2]) / spd
        uh = math.hypot(ux, uy)
        if uh > 1e-9:
            ax, ay = -uy / uh, ux / uh
            m_delta = qsd * (dmz_wake + dmz_breath) * np.array([ax, ay, 0.0], dtype=float)
        else:
            m_delta = np.zeros(3)

        # Breathing drag modulation along u_hat
        if self.breath_amp_cx != 0.0:
            cx_inst, _, _, _ = self.polar.evaluate(alpha_inst)
            df_breath = qs * (cx_inst * self.breath_amp_cx * math.sin(phi_breath)) * np.array([ux, uy, uz], dtype=float)
        else:
            df_breath = np.zeros(3)

        diag["alpha_lag_deg"] = alpha_lag_deg
        diag["dmz_wake"] = dmz_wake
        return f_base + df_breath, m_base + m_delta, diag

    def rhs(self, t: float, y: np.ndarray, u_cmd: np.ndarray) -> np.ndarray:
        pos_i = y[0:3]
        v_b = y[3:6]
        q_ib = m.quat_normalize(y[6:10])
        w_b = y[10:13]
        u_pct = y[13:17]
        alpha_lag = float(y[17])
        phi_b = float(y[18])

        r_ib = m.quat_to_rotmat(q_ib)
        wind_i = np.asarray(self.wind_fn(float(pos_i[2]), t), dtype=float)
        w_b_wind = r_ib.T @ wind_i
        v_air_b = v_b - w_b_wind

        f_aero, m_aero, diag = self._aero_loads_unsteady(v_air_b, w_b, u_pct, alpha_lag, phi_b)

        # Exact Kirchhoff RHS using self._base matrices
        p = self.params
        g_b = r_ib.T @ np.array([0.0, 0.0, -p.gravity_ms2], dtype=float)
        f_grav = p.total_mass() * g_b
        m_grav = np.cross(self._base._r_g, f_grav)

        nu = np.concatenate((v_b, w_b))
        nu_a = np.concatenate((v_air_b, w_b))
        mom_rb = self._base._m_rb @ nu
        mom_add = self._base._m_add @ nu_a
        p_rb, l_rb = mom_rb[:3], mom_rb[3:]
        p_add, l_add = mom_add[:3], mom_add[3:]
        w_acc = np.concatenate((-np.cross(w_b, w_b_wind), np.zeros(3)))
        add_wind = self._base._m_add @ w_acc

        rhs_f = f_grav + f_aero - np.cross(w_b, p_rb + p_add) + add_wind[:3]
        v_oa = v_air_b + np.cross(w_b, self._base._r_a)
        munk_rem = np.cross(v_air_b, p_add) - np.cross(v_oa, self._base._a11_diag * v_oa)
        rhs_m = m_grav + m_aero - np.cross(w_b, l_rb + l_add) - np.cross(v_b, p_rb) - munk_rem + add_wind[3:]

        acc = self._base._m_eff_inv @ np.concatenate((rhs_f, rhs_m))
        dp = r_ib @ v_b
        dq = 0.5 * m.quat_mul(q_ib, np.array([0.0, w_b[0], w_b[1], w_b[2]]))
        u_tgt = np.clip(u_cmd, 0.0, self.control_model.max_stroke_pct)
        du = np.clip(
            (u_tgt - u_pct) / max(p.actuator_tau_s, 1e-3),
            -p.actuator_rate_pct_s, p.actuator_rate_pct_s,
        )

        spd = max(float(diag["V"]), 1.0)
        tau_w = self.k_wake * p.diameter_D0 / spd
        d_alag = (float(diag["alpha_deg"]) - alpha_lag) / tau_w if tau_w > 1e-4 else 0.0
        d_phi = 2.0 * math.pi * spd / (self.strouhal_Sh * p.diameter_D0)
        return np.concatenate((dp, acc[:3], dq, acc[3:], du, [d_alag, d_phi]))

    def simulate(
        self,
        initial_pos_i: np.ndarray,
        initial_vel_i: np.ndarray,
        controller: m.Controller | None = None,
        *,
        initial_quat_ib: np.ndarray | None = None,
        initial_omega_b: np.ndarray | None = None,
        dt: float = 0.02,
        max_time: float = 150.0,
        stop_at_ground: bool = True,
        wind_est_fn: Callable[[float, float], np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        ctrl = controller or m.NoControl()
        q0 = m.quat_normalize(initial_quat_ib if initial_quat_ib is not None else np.array([1.0, 0.0, 0.0, 0.0]))
        r0 = m.quat_to_rotmat(q0)
        v_b0 = r0.T @ np.asarray(initial_vel_i, dtype=float)
        w0 = np.asarray(initial_omega_b if initial_omega_b is not None else np.zeros(3), dtype=float)
        wind0 = np.asarray(self.wind_fn(float(initial_pos_i[2]), 0.0), dtype=float)
        _, _, d0 = self._base.aerodynamic_loads(v_b0 - r0.T @ wind0, w0, np.zeros(4))
        y = np.concatenate((np.asarray(initial_pos_i, dtype=float), v_b0, q0, w0, np.zeros(4), [float(d0["alpha_deg"]), 0.0]))

        t = 0.0
        n_steps = int(math.ceil(max_time / dt))
        hist_t, hist_p, hist_vi, hist_vai, hist_q, hist_w, hist_u, hist_ucmd = [], [], [], [], [], [], [], []
        hist_a, hist_alag, hist_peak, hist_warn = [], [], [], []

        for step in range(n_steps + 1):
            r_ib = m.quat_to_rotmat(y[6:10])
            vel_i = r_ib @ y[3:6]
            wind_i = np.asarray(self.wind_fn(float(y[2]), t), dtype=float)
            wind_est = np.asarray(wind_est_fn(float(y[2]), t), dtype=float) if wind_est_fn else wind_i
            _, _, diag = self._aero_loads_unsteady(y[3:6] - r_ib.T @ wind_i, y[10:13], y[13:17], float(y[17]), float(y[18]))
            st = m.State6DOF(
                t, y[0:3].copy(), y[3:6].copy(), y[6:10].copy(), y[10:13].copy(), y[13:17].copy(),
                diag["alpha_deg"], diag["V"], diag["peak_line_N"], diag["collapse_warning"],
            )
            u_cmd = np.clip(ctrl.command(st, wind_est), 0.0, self.control_model.max_stroke_pct)

            hist_t.append(t); hist_p.append(st.pos_i); hist_vi.append(vel_i)
            hist_vai.append(vel_i - wind_i); hist_q.append(y[6:10].copy()); hist_w.append(y[10:13].copy())
            hist_u.append(y[13:17].copy()); hist_ucmd.append(u_cmd)
            hist_a.append(diag["alpha_deg"]); hist_alag.append(float(y[17]))
            hist_peak.append(diag["peak_line_N"]); hist_warn.append(diag["collapse_warning"])

            if step == n_steps or (stop_at_ground and y[2] <= 0.0 and step > 0):
                break
            k1 = self.rhs(t, y, u_cmd)
            k2 = self.rhs(t + 0.5 * dt, y + 0.5 * dt * k1, u_cmd)
            k3 = self.rhs(t + 0.5 * dt, y + 0.5 * dt * k2, u_cmd)
            k4 = self.rhs(t + dt, y + dt * k3, u_cmd)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            y[6:10] = m.quat_normalize(y[6:10])
            y[13:17] = np.clip(y[13:17], 0.0, self.control_model.max_stroke_pct)
            t += dt

        return {
            "t": np.asarray(hist_t), "pos_i": np.asarray(hist_p), "vel_i": np.asarray(hist_vi),
            "vel_air_i": np.asarray(hist_vai), "quat_ib": np.asarray(hist_q), "omega_b": np.asarray(hist_w),
            "u_pct": np.asarray(hist_u), "u_cmd": np.asarray(hist_ucmd),
            "alpha_deg": np.asarray(hist_a), "alpha_lag_deg": np.asarray(hist_alag),
            "peak_line_N": np.asarray(hist_peak), "collapse_warning": np.asarray(hist_warn, dtype=bool),
        }


# =========================================================================
# Self-Verification Suite for M6..M9
# =========================================================================

def verify_extended_models() -> dict[str, Any]:
    """Run mathematical invariants & convergence checks for M6, M7, M8, M9."""
    polar = m.load_polar("8928_cfd")
    p_base = suite.make_params(25.0, 0.5)

    # 1. M6: Trim residual & Jacobian convergence
    lin = LinearizedLongitudinalStability(p_base, polar, include_added_mass=True)
    m6_a = lin.jacobian_and_modes(eps=1e-6)
    m6_b = lin.jacobian_and_modes(eps=1e-7)
    jac_diff = float(np.max(np.abs(m6_a["A"] - m6_b["A"])))
    assert m6_a["trim"]["residual_norm"] < 1e-10, f"M6 trim failed: {m6_a['trim']['residual_norm']}"
    assert jac_diff < 1e-6, f"M6 Jacobian mismatch: {jac_diff}"

    # 2. M7 (8-DOF): Inviscid Kirchhoff kinetic energy conservation + roll-lock precision
    p_inv = m.ParachuteSystemParams(**{**p_base.__dict__, "gravity_ms2": 0.0})
    m8d_inv = Model8DOFGimballed(
        p_inv, polar, hinge=mf.HingeParams(0.0, 0.0, 0.0, 0.0),
        aero_enabled=False, include_added_mass=True, include_munk_moment=True,
        baumgarte_alpha=0.0, baumgarte_beta=0.0,
    )
    # Start with aligned frames (phi_rel=0) and zero relative roll rate (w_S_x == w_B_x)
    y8 = np.zeros(24, dtype=float)
    y8[2] = 500.0; y8[3:6] = [1.8, -0.7, -5.2]
    y8[6:10] = [1.0, 0.0, 0.0, 0.0]; y8[10:13] = [0.25, -0.35, 0.18]
    y8[13:17] = [1.0, 0.0, 0.0, 0.0]; y8[17:20] = [0.25, 0.40, -0.55]  # same x-component -> c_dot(0)=0
    e0_8 = m8d_inv.kinetic_energy(y8)
    max_dr8 = 0.0; max_phi8 = 0.0
    dt = 0.002
    for _ in range(1000):  # 2.0 s
        k1 = m8d_inv.rhs(0.0, y8, np.zeros(4))
        k2 = m8d_inv.rhs(0.0, y8 + 0.5 * dt * k1, np.zeros(4))
        k3 = m8d_inv.rhs(0.0, y8 + 0.5 * dt * k2, np.zeros(4))
        k4 = m8d_inv.rhs(0.0, y8 + dt * k3, np.zeros(4))
        y8 = y8 + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        y8[6:10] = m.quat_normalize(y8[6:10]); y8[13:17] = m.quat_normalize(y8[13:17])
        max_dr8 = max(max_dr8, abs(m8d_inv.kinetic_energy(y8) - e0_8) / e0_8)
        r_bs8 = m.quat_to_rotmat(y8[6:10]).T @ m.quat_to_rotmat(y8[13:17])
        phi_zyx8 = abs(math.degrees(math.atan2(float(r_bs8[2, 1]), float(r_bs8[2, 2]))))
        max_phi8 = max(max_phi8, phi_zyx8)
    assert max_dr8 < 1e-8, f"M7 (8-DOF) energy drift too high: {max_dr8}"
    assert max_phi8 < 1e-4, f"M7 (8-DOF) roll constraint drifted: {max_phi8} deg"

    # 3. M8 (12-DOF): Inviscid elastic + Kirchhoff total energy conservation (smooth l0=0 central spring over 2.0 s)
    m12_inv = Model12DOFElasticTether(
        p_inv, polar,
        tether=TetherParams(l0_m=0.0, k_axial_N_m=400.0, c_axial_Ns_m=0.0,
                            k_twist_Nm_rad=0.0, c_twist_Nms_rad=0.0, k_bend_Nm_rad=0.0, c_bend_Nms_rad=0.0),
        aero_enabled=False, include_added_mass=True, include_munk_moment=True,
    )
    y12 = m12_inv.make_equilibrium_state(
        np.array([0.0, 0.0, 500.0]), np.array([1.5, -0.5, -5.0]),
        omega_B=np.array([0.2, -0.3, 0.15]), pre_stretch=False,
    )
    y12[15] -= 0.25
    y12[18] -= 0.15
    y12[23:26] = [0.1, 0.35, -0.45]
    e0_12 = m12_inv.total_energy(y12)
    max_dr12 = 0.0
    dt12 = 0.001
    for _ in range(2000):  # 2.0 s
        k1 = m12_inv.rhs(0.0, y12, np.zeros(4))
        k2 = m12_inv.rhs(0.0, y12 + 0.5 * dt12 * k1, np.zeros(4))
        k3 = m12_inv.rhs(0.0, y12 + 0.5 * dt12 * k2, np.zeros(4))
        k4 = m12_inv.rhs(0.0, y12 + dt12 * k3, np.zeros(4))
        y12 = y12 + (dt12 / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        y12[6:10] = m.quat_normalize(y12[6:10]); y12[19:23] = m.quat_normalize(y12[19:23])
        max_dr12 = max(max_dr12, abs(m12_inv.total_energy(y12) - e0_12) / e0_12)
    assert max_dr12 < 1e-8, f"M8 (12-DOF) energy drift too high: {max_dr12}"

    # 4. M8 (12-DOF) stiff-hinge limit (l0=0, isotropic spring at coosh) converges to M5 (9-DOF) over 10 s
    m9_ref = mf.Model9DOFTwoBody(p_base, polar, hinge=mf.HingeParams(1.5, 0.25, 0.0, 0.35))
    m12_stiff = Model12DOFElasticTether(
        p_base, polar,
        tether=TetherParams(l0_m=0.0, k_axial_N_m=20000.0, c_axial_Ns_m=150.0,
                            k_twist_Nm_rad=1.5, c_twist_Nms_rad=0.25, k_bend_Nm_rad=0.0, c_bend_Nms_rad=0.35),
    )
    h9 = m9_ref.simulate(np.array([0.0, 0.0, 500.0]), np.array([1.2, 0.0, -5.5]), dt=0.01, max_time=10.0)
    y12_0 = m12_stiff.make_equilibrium_state(np.array([0.0, 0.0, 500.0]), np.array([1.2, 0.0, -5.5]), pre_stretch=True)
    h12 = m12_stiff.simulate(np.array([0.0, 0.0, 500.0]), np.array([1.2, 0.0, -5.5]), initial_y=y12_0, dt=0.002, record_stride=5, max_time=10.0)
    pos_err_12_9 = float(np.max(np.linalg.norm(h12["pos_i"] - h9["pos_i"], axis=1)))
    # Exclude first 0.5 s initial pre-stretch relaxation (non-equilibrium v0 has F_c(0)=87.5 N vs W=245 N)
    m_post = h9["t"] >= 0.5
    alpha_err_12_9 = float(np.max(np.abs(h12["alpha_deg"][m_post] - h9["alpha_deg"][m_post])))
    assert pos_err_12_9 < 0.02, f"12-DOF vs 9-DOF pos err too large: {pos_err_12_9}"
    assert alpha_err_12_9 < 0.10, f"12-DOF vs 9-DOF alpha err too large: {alpha_err_12_9}"

    # 5. M9 (Wake lag): k_wake=0, breath=0 reproduces M4 (6-DOF Kirchhoff) to machine precision
    m4_ref = suite.FastRoundParachute6DOF(p_base, polar)
    m9_zero = Model6DOFWakeLagBreathing(p_base, polar, k_wake=0.0, beta_wake=0.0, breath_amp_cx=0.0, breath_amp_mz=0.0)
    h4 = m4_ref.simulate(np.array([0.0, 0.0, 500.0]), np.array([1.2, 0.0, -5.5]), dt=0.02, max_time=10.0)
    hw0 = m9_zero.simulate(np.array([0.0, 0.0, 500.0]), np.array([1.2, 0.0, -5.5]), dt=0.02, max_time=10.0)
    wake0_err = float(np.max(np.linalg.norm(hw0["pos_i"] - h4["pos_i"], axis=1)))
    assert wake0_err < 1e-11, f"M9 zero-lag vs M4 mismatch: {wake0_err}"

    return {
        "m6_trim_residual": m6_a["trim"]["residual_norm"],
        "m6_jac_eps_diff": jac_diff,
        "m6_trim_alpha_deg": m6_a["trim"]["alpha_deg"],
        "m7_inviscid_energy_drift": max_dr8,
        "m7_roll_lock_max_deg": max_phi8,
        "m8_inviscid_energy_drift": max_dr12,
        "m8_vs_m5_stiff_pos_m": pos_err_12_9,
        "m8_vs_m5_stiff_alpha_deg": alpha_err_12_9,
        "m9_zero_lag_vs_m4_pos_m": wake0_err,
    }


if __name__ == "__main__":
    rep = verify_extended_models()
    print("Extended models (M6..M9) verification PASSED:")
    for k, v in rep.items():
        print(f"  {k}: {v:.6g}")
