"""Core fast 6-DOF flight-dynamics solver, controllers, and wind profiles.

Self-contained cluster-ready module matching the verified reference model in
`coupled/round_flight_6dof/model.py` (machine-precision equivalence < 1e-13).
Provides:
  - `FastRoundParachute6DOF`: scalar-accelerated Kirchhoff-Newton-Euler 6-DOF RHS
  - `make_params`: baseline S0 = 6.0 m^2 impermeable round parachute parameters
  - `PredictiveEnergyController`: baseline 2-phase energy-managed velocity controller
  - `AzimuthPDController`: independent heading-PD + cone-energy controller for
    cross-controller robustness checks
  - `wind_w0`, `wind_w1`, `wind_w2`, `wind_w2_forecast`, and `MonteCarloWind`
  - `summarize_run`: landing miss, alpha_max, collapse-margin & load metrics
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from . import model as m


def _linterp(x: float, xs: tuple[float, ...], ys: tuple[float, ...]) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect.bisect_right(xs, x) - 1
    x0, x1 = xs[i], xs[i + 1]
    return ys[i] + (ys[i + 1] - ys[i]) * ((x - x0) / (x1 - x0))


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class FastRoundParachute6DOF(m.RoundParachute6DOF):
    """Exact scalar-accelerated Kirchhoff-Newton-Euler RHS (diff < 1e-13 vs parent)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._p_ang = tuple(float(v) for v in self.polar.angles_deg)
        self._p_cx = tuple(float(v) for v in self.polar.cx)
        self._p_cy = tuple(float(v) for v in self.polar.cy_nat)
        self._p_mz = tuple(float(v) for v in self.polar.mz)
        self._s_dirs = [(float(d[0]), float(d[1])) for d in self.control_model.sector_directions()]
        self._m_rb_l = self._m_rb.tolist()
        self._m_add_l = self._m_add.tolist()
        self._m_inv_l = self._m_eff_inv.tolist()
        self._a11_0 = float(self._a11_diag[0])
        self._a11_1 = float(self._a11_diag[1])
        self._a11_2 = float(self._a11_diag[2])
        self._ra_z = float(self._r_a[2])
        self._rg_z = float(self._r_g[2])
        self._tot_m = float(self.params.total_mass())

    def rhs(self, t: float, y: np.ndarray, u_cmd: np.ndarray) -> np.ndarray:
        pz = float(y[2])
        vx, vy, vz = float(y[3]), float(y[4]), float(y[5])
        qw, qx, qy, qz = float(y[6]), float(y[7]), float(y[8]), float(y[9])
        qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        qw /= qn; qx /= qn; qy /= qn; qz /= qn
        ox, oy, oz = float(y[10]), float(y[11]), float(y[12])
        u0, u1, u2, u3 = float(y[13]), float(y[14]), float(y[15]), float(y[16])

        r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r01 = 2.0 * (qx * qy - qz * qw)
        r02 = 2.0 * (qx * qz + qy * qw)
        r10 = 2.0 * (qx * qy + qz * qw)
        r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
        r12 = 2.0 * (qy * qz - qx * qw)
        r20 = 2.0 * (qx * qz - qy * qw)
        r21 = 2.0 * (qy * qz + qx * qw)
        r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

        w_i = self.wind_fn(pz, t)
        wix, wiy, wiz = float(w_i[0]), float(w_i[1]), float(w_i[2])
        wbx = r00 * wix + r10 * wiy + r20 * wiz
        wby = r01 * wix + r11 * wiy + r21 * wiz
        wbz = r02 * wix + r12 * wiy + r22 * wiz
        vax, vay, vaz = vx - wbx, vy - wby, vz - wbz

        prm = self.params
        cm = self.control_model
        fax = fay = faz = max_ = may = maz = 0.0
        if self.aero_enabled:
            uix, uiy, uiz = -vax, -vay, -vaz
            spd = math.sqrt(uix * uix + uiy * uiy + uiz * uiz)
            if spd >= 1e-6:
                uhx, uhy, uhz = uix / spd, uiy / spd, uiz / spd
                alpha_deg = math.degrees(math.acos(min(1.0, max(-1.0, uhz))))
                uperp = math.hypot(uix, uiy)
                cx = _linterp(alpha_deg, self._p_ang, self._p_cx)
                cy = _linterp(alpha_deg, self._p_ang, self._p_cy)
                mz = _linterp(alpha_deg, self._p_ang, self._p_mz)

                has_e = uperp > 1e-8 * spd
                if has_e:
                    ewx, ewy = -uix / uperp, -uiy / uperp
                    emx, emy = -ewy, ewx
                    esx = emy * uhz
                    esy = -emx * uhz
                    esz = emx * uhy - emy * uhx
                    cfx = cx * uhx + cy * esx
                    cfy = cx * uhy + cy * esy
                    cfz = cx * uhz + cy * esz
                    cmx, cmy, cmz = mz * emx, mz * emy, 0.0
                else:
                    cfx, cfy, cfz = cx * uhx, cx * uhy, cx * uhz
                    cmx = cmy = cmz = 0.0

                ms = cm.max_stroke_pct
                c0 = min(max(u0, 0.0), ms); c1 = min(max(u1, 0.0), ms)
                c2 = min(max(u2, 0.0), ms); c3 = min(max(u3, 0.0), ms)
                sd = self._s_dirs
                uvx = c0 * sd[0][0] + c1 * sd[1][0] + c2 * sd[2][0] + c3 * sd[3][0]
                uvy = c0 * sd[0][1] + c1 * sd[1][1] + c2 * sd[2][1] + c3 * sd[3][1]
                umag = math.hypot(uvx, uvy)
                if umag >= 1e-12:
                    ab = min(max(alpha_deg * 0.5, 0.0), 1.0)
                    udx, udy = uvx / umag, uvy / umag
                    cy0 = _linterp(umag, cm.a0_strokes, cm.a0_cy_mag)
                    mz0 = _linterp(umag, cm.a0_strokes, cm.a0_mz_mag)
                    d0fx, d0fy = cy0 * udx, cy0 * udy
                    d0mx, d0my = -mz0 * udy, mz0 * udx
                    if not has_e or ab == 0.0:
                        cfx += d0fx; cfy += d0fy
                        cmx += d0mx; cmy += d0my
                    else:
                        upar = uvx * ewx + uvy * ewy
                        uperp_u = uvx * emx + uvy * emy
                        sat = (mz0 / (0.01020 * umag)) if umag > 2.0 else 1.0
                        sa = cm.slope_angles_deg
                        if upar >= 0.0:
                            dcx = _linterp(alpha_deg, sa, cm.d_cx_front) * upar * sat
                            dcy = _linterp(alpha_deg, sa, cm.d_cy_front) * upar * sat
                            dmz = _linterp(alpha_deg, sa, cm.d_mz_front) * upar * sat
                        else:
                            mg = -upar
                            dcx = _linterp(alpha_deg, sa, cm.d_cx_rear) * mg * sat
                            dcy = _linterp(alpha_deg, sa, cm.d_cy_rear) * mg * sat
                            dmz = _linterp(alpha_deg, sa, cm.d_mz_rear) * mg * sat
                        ky_avg = 0.5 * (_linterp(alpha_deg, sa, cm.d_cy_front) - _linterp(alpha_deg, sa, cm.d_cy_rear))
                        km_avg = 0.5 * (_linterp(alpha_deg, sa, cm.d_mz_front) - _linterp(alpha_deg, sa, cm.d_mz_rear))
                        lat_f = cm.lateral_gain * ky_avg * uperp_u * sat
                        lat_m = cm.lateral_gain * km_avg * uperp_u * sat
                        obfx = dcx * uhx + dcy * esx + lat_f * emx
                        obfy = dcx * uhy + dcy * esy + lat_f * emy
                        obfz = dcx * uhz + dcy * esz
                        obmx = dmz * emx - lat_m * ewx
                        obmy = dmz * emy - lat_m * ewy
                        obmz = cm.spin_moment_gain * uperp_u
                        om = 1.0 - ab
                        cfx += om * d0fx + ab * obfx
                        cfy += om * d0fy + ab * obfy
                        cfz += ab * obfz
                        cmx += om * d0mx + ab * obmx
                        cmy += om * d0my + ab * obmy
                        cmz += ab * obmz

                q_dyn = 0.5 * prm.rho_kgm3 * spd * spd
                qs = q_dyn * prm.area_S0
                qsd = qs * prm.diameter_D0
                ds = 0.5 * prm.rho_kgm3 * spd * prm.area_S0 * (prm.diameter_D0 * prm.diameter_D0)

                rpz = -prm.payload_riser_m
                vpx = vax + oy * rpz
                vpy = vay - ox * rpz
                vpz = vaz
                vpn = math.sqrt(vpx * vpx + vpy * vpy + vpz * vpz)
                fp_k = -0.5 * prm.rho_kgm3 * prm.payload_cd_area_m2 * vpn
                fpx, fpy, fpz = fp_k * vpx, fp_k * vpy, fp_k * vpz

                fax = qs * cfx + fpx
                fay = qs * cfy + fpy
                faz = qs * cfz + fpz
                max_ = qsd * cmx - ds * prm.cm_q * ox - rpz * fpy
                may = qsd * cmy - ds * prm.cm_q * oy + rpz * fpx
                maz = qsd * cmz - ds * prm.cn_r * oz

        wt = -self._tot_m * prm.gravity_ms2
        fgx, fgy, fgz = r20 * wt, r21 * wt, r22 * wt
        mgx, mgy = -self._rg_z * fgy, self._rg_z * fgx

        mrb = self._m_rb_l; madd = self._m_add_l
        prx = mrb[0][0]*vx + mrb[0][1]*vy + mrb[0][2]*vz + mrb[0][3]*ox + mrb[0][4]*oy + mrb[0][5]*oz
        pry = mrb[1][0]*vx + mrb[1][1]*vy + mrb[1][2]*vz + mrb[1][3]*ox + mrb[1][4]*oy + mrb[1][5]*oz
        prz = mrb[2][0]*vx + mrb[2][1]*vy + mrb[2][2]*vz + mrb[2][3]*ox + mrb[2][4]*oy + mrb[2][5]*oz
        lrx = mrb[3][0]*vx + mrb[3][1]*vy + mrb[3][2]*vz + mrb[3][3]*ox + mrb[3][4]*oy + mrb[3][5]*oz
        lry = mrb[4][0]*vx + mrb[4][1]*vy + mrb[4][2]*vz + mrb[4][3]*ox + mrb[4][4]*oy + mrb[4][5]*oz
        lrz = mrb[5][0]*vx + mrb[5][1]*vy + mrb[5][2]*vz + mrb[5][3]*ox + mrb[5][4]*oy + mrb[5][5]*oz

        pax = madd[0][0]*vax + madd[0][1]*vay + madd[0][2]*vaz + madd[0][3]*ox + madd[0][4]*oy + madd[0][5]*oz
        pay = madd[1][0]*vax + madd[1][1]*vay + madd[1][2]*vaz + madd[1][3]*ox + madd[1][4]*oy + madd[1][5]*oz
        paz = madd[2][0]*vax + madd[2][1]*vay + madd[2][2]*vaz + madd[2][3]*ox + madd[2][4]*oy + madd[2][5]*oz
        lax = madd[3][0]*vax + madd[3][1]*vay + madd[3][2]*vaz + madd[3][3]*ox + madd[3][4]*oy + madd[3][5]*oz
        lay = madd[4][0]*vax + madd[4][1]*vay + madd[4][2]*vaz + madd[4][3]*ox + madd[4][4]*oy + madd[4][5]*oz
        laz = madd[5][0]*vax + madd[5][1]*vay + madd[5][2]*vaz + madd[5][3]*ox + madd[5][4]*oy + madd[5][5]*oz

        ptx, pty, ptz = prx + pax, pry + pay, prz + paz
        ltx, lty, ltz = lrx + lax, lry + lay, lrz + laz

        wax = -(oy * wbz - oz * wby)
        way = -(oz * wbx - ox * wbz)
        waz = -(ox * wby - oy * wbx)

        rf0 = fgx + fax - (oy * ptz - oz * pty) + (madd[0][0] * wax + madd[0][1] * way + madd[0][2] * waz)
        rf1 = fgy + fay - (oz * ptx - ox * ptz) + (madd[1][0] * wax + madd[1][1] * way + madd[1][2] * waz)
        rf2 = fgz + faz - (ox * pty - oy * ptx) + (madd[2][0] * wax + madd[2][1] * way + madd[2][2] * waz)

        mkx = vay * paz - vaz * pay
        mky = vaz * pax - vax * paz
        mkz = vax * pay - vay * pax
        if not self.include_munk_moment:
            voax = vax + oy * self._ra_z
            voay = vay - ox * self._ra_z
            voaz = vaz
            apx, apy, apz = self._a11_0 * voax, self._a11_1 * voay, self._a11_2 * voaz
            mkx -= (voay * apz - voaz * apy)
            mky -= (voaz * apx - voax * apz)
            mkz -= (voax * apy - voay * apx)

        rm0 = mgx + max_ - (oy * ltz - oz * lty) - (vy * prz - vz * pry) - mkx + (madd[3][0] * wax + madd[3][1] * way + madd[3][2] * waz)
        rm1 = mgy + may - (oz * ltx - ox * ltz) - (vz * prx - vx * prz) - mky + (madd[4][0] * wax + madd[4][1] * way + madd[4][2] * waz)
        rm2 = maz - (ox * lty - oy * ltx) - (vx * pry - vy * prx) - mkz + (madd[5][0] * wax + madd[5][1] * way + madd[5][2] * waz)

        mi = self._m_inv_l
        a0 = mi[0][0]*rf0 + mi[0][1]*rf1 + mi[0][2]*rf2 + mi[0][3]*rm0 + mi[0][4]*rm1 + mi[0][5]*rm2
        a1 = mi[1][0]*rf0 + mi[1][1]*rf1 + mi[1][2]*rf2 + mi[1][3]*rm0 + mi[1][4]*rm1 + mi[1][5]*rm2
        a2 = mi[2][0]*rf0 + mi[2][1]*rf1 + mi[2][2]*rf2 + mi[2][3]*rm0 + mi[2][4]*rm1 + mi[2][5]*rm2
        a3 = mi[3][0]*rf0 + mi[3][1]*rf1 + mi[3][2]*rf2 + mi[3][3]*rm0 + mi[3][4]*rm1 + mi[3][5]*rm2
        a4 = mi[4][0]*rf0 + mi[4][1]*rf1 + mi[4][2]*rf2 + mi[4][3]*rm0 + mi[4][4]*rm1 + mi[4][5]*rm2
        a5 = mi[5][0]*rf0 + mi[5][1]*rf1 + mi[5][2]*rf2 + mi[5][3]*rm0 + mi[5][4]*rm1 + mi[5][5]*rm2

        dpx = r00 * vx + r01 * vy + r02 * vz
        dpy = r10 * vx + r11 * vy + r12 * vz
        dpz = r20 * vx + r21 * vy + r22 * vz
        dqw = 0.5 * (-qx * ox - qy * oy - qz * oz)
        dqx = 0.5 * (qw * ox + qy * oz - qz * oy)
        dqy = 0.5 * (qw * oy - qx * oz + qz * ox)
        dqz = 0.5 * (qw * oz + qx * oy - qy * ox)

        tau = max(prm.actuator_tau_s, 1e-3); rlim = prm.actuator_rate_pct_s; ms = cm.max_stroke_pct
        du0 = min(max((min(max(float(u_cmd[0]), 0.0), ms) - u0) / tau, -rlim), rlim)
        du1 = min(max((min(max(float(u_cmd[1]), 0.0), ms) - u1) / tau, -rlim), rlim)
        du2 = min(max((min(max(float(u_cmd[2]), 0.0), ms) - u2) / tau, -rlim), rlim)
        du3 = min(max((min(max(float(u_cmd[3]), 0.0), ms) - u3) / tau, -rlim), rlim)
        return np.array([dpx, dpy, dpz, a0, a1, a2, dqw, dqx, dqy, dqz, a3, a4, a5, du0, du1, du2, du3], dtype=float)

    def simulate(
        self,
        initial_pos_i: np.ndarray,
        initial_vel_i: np.ndarray,
        controller: m.Controller | None = None,
        *,
        initial_quat_ib: np.ndarray | None = None,
        initial_omega_b: np.ndarray | None = None,
        dt: float = 0.04,
        max_time: float = 140.0,
        stop_at_ground: bool = True,
        wind_est_fn: Callable[[float, float], np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        ctrl = controller or m.NoControl()
        q0 = m.quat_normalize(initial_quat_ib if initial_quat_ib is not None else np.array([1.0, 0.0, 0.0, 0.0]))
        v_b0 = m.quat_to_rotmat(q0).T @ np.asarray(initial_vel_i, dtype=float)
        w0 = np.asarray(initial_omega_b if initial_omega_b is not None else np.zeros(3), dtype=float)
        y = np.concatenate((np.asarray(initial_pos_i, dtype=float), v_b0, q0, w0, np.zeros(4)))
        t = 0.0
        n_steps = int(math.ceil(max_time / dt))

        hist_t, hist_p, hist_vi, hist_vai, hist_q, hist_w, hist_u, hist_ucmd = [], [], [], [], [], [], [], []
        hist_a, hist_peak, hist_warn = [], [], []
        cm = self.control_model
        sd = self._s_dirs
        rho = self.params.rho_kgm3
        a_max_tbl = self._p_ang[-1]

        for step in range(n_steps + 1):
            r_ib = m.quat_to_rotmat(y[6:10])
            wind_i = np.asarray(self.wind_fn(float(y[2]), t), dtype=float)
            wind_est = np.asarray(wind_est_fn(float(y[2]), t), dtype=float) if wind_est_fn else wind_i
            vel_air_b = y[3:6] - r_ib.T @ wind_i
            spd = float(np.linalg.norm(vel_air_b))
            if spd >= 1e-6:
                alpha_deg = math.degrees(math.acos(min(1.0, max(-1.0, -float(vel_air_b[2]) / spd))))
            else:
                alpha_deg = 0.0
            u_cur = y[13:17]
            uvx = float(u_cur[0])*sd[0][0] + float(u_cur[1])*sd[1][0] + float(u_cur[2])*sd[2][0] + float(u_cur[3])*sd[3][0]
            uvy = float(u_cur[0])*sd[0][1] + float(u_cur[1])*sd[1][1] + float(u_cur[2])*sd[2][1] + float(u_cur[3])*sd[3][1]
            umag = math.hypot(uvx, uvy)
            q_dyn = 0.5 * rho * spd * spd
            t0 = _linterp(alpha_deg, cm.t_angles_deg, cm.t_neutral_N)
            st_t = _linterp(alpha_deg, cm.t_angles_deg, cm.t_slope_front_N_per_pct)
            peak_line = (q_dyn / m.Q_REF_NOS6) * (t0 + st_t * umag)
            warn = (alpha_deg > a_max_tbl) or (alpha_deg > 51.0)

            st = m.State6DOF(t, y[0:3].copy(), y[3:6].copy(), y[6:10].copy(), y[10:13].copy(), u_cur.copy(),
                             alpha_deg, spd, peak_line, warn)
            u_cmd = np.clip(ctrl.command(st, wind_est), 0.0, cm.max_stroke_pct)

            hist_t.append(t)
            hist_p.append(st.pos_i)
            vi = r_ib @ st.vel_b
            hist_vi.append(vi)
            hist_vai.append(vi - wind_i)
            hist_q.append(st.quat_ib)
            hist_w.append(st.omega_b)
            hist_u.append(st.u_pct)
            hist_ucmd.append(u_cmd)
            hist_a.append(alpha_deg)
            hist_peak.append(peak_line)
            hist_warn.append(warn)

            if step == n_steps or (stop_at_ground and y[2] <= 0.0 and step > 0):
                break

            k1 = self.rhs(t, y, u_cmd)
            k2 = self.rhs(t + 0.5 * dt, y + 0.5 * dt * k1, u_cmd)
            k3 = self.rhs(t + 0.5 * dt, y + 0.5 * dt * k2, u_cmd)
            k4 = self.rhs(t + dt, y + dt * k3, u_cmd)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            y[6:10] = m.quat_normalize(y[6:10])
            y[13:17] = np.clip(y[13:17], 0.0, cm.max_stroke_pct)
            t += dt

        return {
            "t": np.asarray(hist_t),
            "pos_i": np.asarray(hist_p),
            "vel_i": np.asarray(hist_vi),
            "vel_air_i": np.asarray(hist_vai),
            "quat_ib": np.asarray(hist_q),
            "omega_b": np.asarray(hist_w),
            "u_pct": np.asarray(hist_u),
            "u_cmd": np.asarray(hist_ucmd),
            "alpha_deg": np.asarray(hist_a),
            "peak_line_N": np.asarray(hist_peak),
            "collapse_warning": np.asarray(hist_warn, dtype=bool),
        }


def make_params(
    payload_mass_kg: float = 25.0,
    riser_m: float = 0.5,
    *,
    k_add_scale: float = 1.0,
    cm_q: float = 0.35,
    cn_r: float = 0.08,
    actuator_tau_s: float = 0.35,
    actuator_rate_pct_s: float = 8.0,
    payload_cd_area_m2: float | None = None,
) -> m.ParachuteSystemParams:
    sc_i = (payload_mass_kg / 60.0) ** (5.0 / 3.0)
    sc_a = (payload_mass_kg / 60.0) ** (2.0 / 3.0)
    cd_area = (0.15 * sc_a) if payload_cd_area_m2 is None else float(payload_cd_area_m2)
    return m.ParachuteSystemParams(
        payload_mass_kg=payload_mass_kg,
        payload_riser_m=riser_m,
        payload_I_kgm2=(2.5 * sc_i, 2.5 * sc_i, 2.0 * sc_i),
        payload_cd_area_m2=cd_area,
        k_add_transverse=0.50 * k_add_scale,
        k_add_axial=1.00 * k_add_scale,
        k_add_pitch=0.25 * k_add_scale,
        k_add_spin=0.05 * k_add_scale,
        cm_q=cm_q,
        cn_r=cn_r,
        actuator_tau_s=actuator_tau_s,
        actuator_rate_pct_s=actuator_rate_pct_s,
    )


def wind_w0(alt: float, t: float) -> np.ndarray:
    return np.zeros(3, dtype=float)


def wind_w1(alt: float, t: float) -> np.ndarray:
    return np.array([3.5 * math.cos(math.radians(20.0)), 3.5 * math.sin(math.radians(20.0)), 0.0], dtype=float)


def wind_w2(alt: float, t: float) -> np.ndarray:
    frac = min(max(alt / 600.0, 0.0), 1.0)
    spd = 2.0 + 2.8 * (frac ** 0.7)
    ang = math.radians(5.0 + 40.0 * frac)
    gust_n = 2.5 * math.sin(math.pi * (t - 35.0) / 8.0) ** 2 if 35.0 <= t <= 43.0 else 0.0
    return np.array([spd * math.cos(ang), spd * math.sin(ang) + gust_n, 0.0], dtype=float)


def wind_w2_forecast(alt: float, t: float) -> np.ndarray:
    frac = min(max(alt / 600.0, 0.0), 1.0)
    spd = 2.0 + 2.8 * (frac ** 0.7)
    ang = math.radians(5.0 + 40.0 * frac)
    return np.array([spd * math.cos(ang) - 0.8, spd * math.sin(ang) + 0.6, 0.0], dtype=float)


def mean_wind_over_altitude(wind_fn: Callable[[float, float], np.ndarray], h0: float) -> np.ndarray:
    alts = np.linspace(0.0, h0, 61)
    return np.mean(np.array([wind_fn(float(a), 0.0) for a in alts]), axis=0)


@dataclass(frozen=True)
class MonteCarloScenario:
    """Reproducible single Monte Carlo atmospheric & release realization."""

    seed_index: int
    h0_m: float
    pos_e0_m: float
    pos_n0_m: float
    alpha0_deg: float
    psi0_deg: float
    w_base_ms: float
    w_shear_ms: float
    w_dir0_deg: float
    w_veer_deg: float
    bias_e_ms: float
    bias_n_ms: float
    gust_t0_s: float
    gust_dur_s: float
    gust_e_ms: float
    gust_n_ms: float

    def wind_true(self, alt: float, t: float) -> np.ndarray:
        frac = min(max(alt / max(self.h0_m, 1.0), 0.0), 1.0)
        spd = self.w_base_ms + self.w_shear_ms * (frac ** 0.7)
        ang = math.radians(self.w_dir0_deg + self.w_veer_deg * frac)
        ge = gn = 0.0
        if self.gust_t0_s <= t <= self.gust_t0_s + self.gust_dur_s:
            s = math.sin(math.pi * (t - self.gust_t0_s) / max(self.gust_dur_s, 1e-3)) ** 2
            ge = self.gust_e_ms * s
            gn = self.gust_n_ms * s
        return np.array([spd * math.cos(ang) + ge, spd * math.sin(ang) + gn, 0.0], dtype=float)

    def wind_forecast(self, alt: float, t: float) -> np.ndarray:
        frac = min(max(alt / max(self.h0_m, 1.0), 0.0), 1.0)
        spd = self.w_base_ms + self.w_shear_ms * (frac ** 0.7)
        ang = math.radians(self.w_dir0_deg + self.w_veer_deg * frac)
        return np.array([
            spd * math.cos(ang) + self.bias_e_ms,
            spd * math.sin(ang) + self.bias_n_ms,
            0.0,
        ], dtype=float)

    def initial_conditions(self, vz0: float = 6.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos0 = np.array([self.pos_e0_m, self.pos_n0_m, self.h0_m], dtype=float)
        a_rad = math.radians(self.alpha0_deg)
        p_rad = math.radians(self.psi0_deg)
        vh = vz0 * math.tan(a_rad)
        vel0 = np.array([vh * math.cos(p_rad), vh * math.sin(p_rad), -vz0], dtype=float)
        q_yaw = m.quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), p_rad)
        q_tilt = m.quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), a_rad)
        q0 = m.quat_mul(q_yaw, q_tilt)
        return pos0, vel0, q0


def generate_mc_scenarios(n: int, seed: int = 20261214, h0_m: float = 600.0) -> list[MonteCarloScenario]:
    """Generate deterministic wind-shear, gust, forecast-bias and release-offset ensemble."""
    rng = np.random.default_rng(seed)
    out: list[MonteCarloScenario] = []
    for i in range(n):
        w_base = float(rng.uniform(1.0, 4.0))
        w_shear = float(rng.uniform(0.5, 4.0))
        w_dir0 = float(rng.uniform(0.0, 360.0))
        w_veer = float(rng.uniform(-50.0, 50.0))
        # Place release point upwind of target (0,0) with realistic radial scatter
        # so the target lies comfortably within the reachability footprint.
        fracs = np.linspace(0.0, 1.0, 21)
        spds = w_base + w_shear * (fracs ** 0.7)
        angs = np.radians(w_dir0 + w_veer * fracs)
        mean_we = float(np.mean(spds * np.cos(angs)))
        mean_wn = float(np.mean(spds * np.sin(angs)))
        t_est = h0_m / 6.5
        scat_r = float(rng.uniform(40.0, 260.0))
        scat_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        pos_e0 = -mean_we * t_est + scat_r * math.cos(scat_ang)
        pos_n0 = -mean_wn * t_est + scat_r * math.sin(scat_ang)

        bias_e = float(rng.normal(0.0, 0.75))
        bias_n = float(rng.normal(0.0, 0.75))
        gust_mag = float(rng.uniform(0.5, 3.2))
        gust_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        out.append(MonteCarloScenario(
            seed_index=i,
            h0_m=h0_m,
            pos_e0_m=pos_e0,
            pos_n0_m=pos_n0,
            alpha0_deg=float(rng.uniform(5.0, 22.0)),
            psi0_deg=float(rng.uniform(0.0, 360.0)),
            w_base_ms=w_base,
            w_shear_ms=w_shear,
            w_dir0_deg=w_dir0,
            w_veer_deg=w_veer,
            bias_e_ms=bias_e,
            bias_n_ms=bias_n,
            gust_t0_s=float(rng.uniform(15.0, 60.0)),
            gust_dur_s=float(rng.uniform(5.0, 12.0)),
            gust_e_ms=gust_mag * math.cos(gust_ang),
            gust_n_ms=gust_mag * math.sin(gust_ang),
        ))
    return out


# ---- Controllers --------------------------------------------------------

@dataclass
class PredictiveEnergyController:
    """2-phase wind-compensated velocity-vector controller with predictive collapse guard."""

    target_en: tuple[float, float] = (0.0, 0.0)
    control_model: m.SectorControlModel = field(default_factory=m.SectorControlModel)
    vh_nom_ms: float = 6.66
    vz_nom_ms: float = 6.26
    kv_pct_per_ms: float = 0.55
    max_stroke_pct: float = 3.0
    alpha_guard_deg: float = 46.0
    alpha_hard_deg: float = 48.5
    tau_alpha_s: float = 0.65
    terminal_alt_m: float = 35.0
    settle_time_s: float = 1.5
    _prev_alpha: float = field(default=0.0, init=False)
    _prev_t: float = field(default=-1.0, init=False)
    _alpha_rate_filt: float = field(default=0.0, init=False)
    _orbit_sign: float = field(default=0.0, init=False)

    def command(self, state: m.State6DOF, wind_est_i: np.ndarray) -> np.ndarray:
        if self._prev_t >= 0.0 and state.t > self._prev_t:
            dt = state.t - self._prev_t
            raw_rate = (state.alpha_deg - self._prev_alpha) / dt
            beta = min(1.0, dt / 0.15)
            self._alpha_rate_filt = (1.0 - beta) * self._alpha_rate_filt + beta * raw_rate
        self._prev_alpha = state.alpha_deg
        self._prev_t = state.t

        r_ib = m.quat_to_rotmat(state.quat_ib)
        v_air_i = r_ib @ state.vel_b - wind_est_i
        v_air_b = state.vel_b - r_ib.T @ wind_est_i
        s_dirs = self.control_model.sector_directions()

        u = np.zeros(4, dtype=float)
        if state.t >= self.settle_time_s:
            h = max(float(state.pos_i[2]), 0.0)
            vz_eff = max(0.5 * self.vz_nom_ms + 0.5 * max(-float(v_air_i[2]), 1.0), 1.5)
            t_go = h / vz_eff
            err_air = np.array([
                self.target_en[0] - (state.pos_i[0] + wind_est_i[0] * t_go),
                self.target_en[1] - (state.pos_i[1] + wind_est_i[1] * t_go),
            ], dtype=float)
            dist_air = float(np.linalg.norm(err_air))

            if t_go > 1.5:
                v_req = err_air / t_go
            else:
                v_req = (err_air / max(dist_air, 1.0)) * min(self.vh_nom_ms, 0.4 * dist_air)
            v_req_mag = float(np.linalg.norm(v_req))

            if v_req_mag >= 0.96 * self.vh_nom_ms:
                v_des_h = v_req * (self.vh_nom_ms / max(v_req_mag, 1e-6))
            elif h > self.terminal_alt_m:
                if dist_air > 3.0:
                    r_hat = err_air / dist_air
                    t_ccw = np.array([-r_hat[1], r_hat[0]])
                    if self._orbit_sign == 0.0:
                        self._orbit_sign = 1.0 if float(np.dot(v_air_i[:2], t_ccw)) >= 0.0 else -1.0
                    t_hat = self._orbit_sign * t_ccw
                else:
                    vh_cur = v_air_i[:2]
                    nh = float(np.linalg.norm(vh_cur))
                    t_hat = (vh_cur / nh) if nh > 0.3 else np.array([1.0, 0.0])
                v_tan = math.sqrt(max(self.vh_nom_ms ** 2 - v_req_mag ** 2, 0.0))
                v_des_h = v_req + v_tan * t_hat
            else:
                v_des_h = v_req

            dv_i = np.array([v_des_h[0] - v_air_i[0], v_des_h[1] - v_air_i[1], 0.0])
            dv_b = r_ib.T @ dv_i
            dv_b[2] = 0.0
            dv_mag = float(np.linalg.norm(dv_b))
            if dv_mag > 0.25:
                dir_b = dv_b / dv_mag
                mag = min(self.max_stroke_pct, self.kv_pct_per_ms * dv_mag)
                u = np.maximum(0.0, s_dirs @ dir_b) * mag

        alpha_pred = state.alpha_deg + self.tau_alpha_s * max(self._alpha_rate_filt, 0.0)
        u_perp_h = math.hypot(float(v_air_b[0]), float(v_air_b[1]))
        if u_perp_h > 0.3 and alpha_pred > self.alpha_guard_deg:
            e_w = np.array([v_air_b[0], v_air_b[1], 0.0]) / u_perp_h
            for k in range(4):
                if float(np.dot(s_dirs[k], e_w)) > 0.15:
                    u[k] = 0.0
            excess = alpha_pred - self.alpha_guard_deg
            brake_gain = 0.75 if alpha_pred < self.alpha_hard_deg else 1.10
            brake = min(self.max_stroke_pct, brake_gain * excess)
            u = np.maximum(u, np.maximum(0.0, -(s_dirs @ e_w)) * brake)

        return np.clip(u, 0.0, self.max_stroke_pct)


@dataclass
class AzimuthPDController:
    """Independent heading-PD + energy-cone controller (AGAS/T-approach style).

    Unlike `PredictiveEnergyController` (which tracks a 2D velocity vector),
    this controller steers purely via heading error (`kp_psi * dpsi - kd_psi * r`)
    around an altitude-gated energy-dissipation cone and applies symmetric
    rear-sector braking only when overshooting on final approach or guarding
    against high angle of attack.
    """

    target_en: tuple[float, float] = (0.0, 0.0)
    control_model: m.SectorControlModel = field(default_factory=m.SectorControlModel)
    vh_nom_ms: float = 6.66
    vz_nom_ms: float = 6.26
    kp_psi_pct_per_rad: float = 2.6
    kd_psi_pct_s_per_rad: float = 1.4
    max_stroke_pct: float = 3.0
    alpha_guard_deg: float = 47.0
    terminal_alt_m: float = 40.0
    settle_time_s: float = 1.5
    _prev_psi: float = field(default=0.0, init=False)
    _prev_t: float = field(default=-1.0, init=False)
    _psi_rate_filt: float = field(default=0.0, init=False)
    _loiter_dir: float = field(default=0.0, init=False)

    def command(self, state: m.State6DOF, wind_est_i: np.ndarray) -> np.ndarray:
        r_ib = m.quat_to_rotmat(state.quat_ib)
        v_air_i = r_ib @ state.vel_b - wind_est_i
        v_air_b = state.vel_b - r_ib.T @ wind_est_i
        s_dirs = self.control_model.sector_directions()

        vh_i = math.hypot(float(v_air_i[0]), float(v_air_i[1]))
        psi_cur = math.atan2(float(v_air_i[1]), float(v_air_i[0])) if vh_i > 0.3 else 0.0
        if self._prev_t >= 0.0 and state.t > self._prev_t:
            dt = state.t - self._prev_t
            dpsi = _wrap_pi(psi_cur - self._prev_psi) / dt
            beta = min(1.0, dt / 0.20)
            self._psi_rate_filt = (1.0 - beta) * self._psi_rate_filt + beta * dpsi
        self._prev_psi = psi_cur
        self._prev_t = state.t

        u = np.zeros(4, dtype=float)
        u_perp_h = math.hypot(float(v_air_b[0]), float(v_air_b[1]))
        if state.t < self.settle_time_s or u_perp_h <= 0.3:
            return u

        e_w = np.array([v_air_b[0], v_air_b[1], 0.0]) / u_perp_h
        e_m = np.array([-e_w[1], e_w[0], 0.0])

        h = max(float(state.pos_i[2]), 0.0)
        vz_eff = max(0.5 * self.vz_nom_ms + 0.5 * max(-float(v_air_i[2]), 1.0), 1.5)
        t_go = h / vz_eff
        err_air = np.array([
            self.target_en[0] - (state.pos_i[0] + wind_est_i[0] * t_go),
            self.target_en[1] - (state.pos_i[1] + wind_est_i[1] * t_go),
        ], dtype=float)
        dist_air = float(np.linalg.norm(err_air))
        range_nom = self.vh_nom_ms * t_go
        psi_to_target = math.atan2(float(err_air[1]), float(err_air[0])) if dist_air > 1.0 else psi_cur

        # Energy-cone loiter vs direct terminal homing
        if h > self.terminal_alt_m and dist_air < 0.85 * range_nom:
            if self._loiter_dir == 0.0:
                self._loiter_dir = 1.0 if _wrap_pi(psi_cur - psi_to_target) >= 0.0 else -1.0
            ratio = min(max(dist_air / max(range_nom, 1.0), 0.0), 1.0)
            offset = math.acos(ratio)  # smoothly transitions from pi/2 (overhead) to 0 (cone edge)
            psi_des = _wrap_pi(psi_to_target + self._loiter_dir * offset)
            brake_long = 0.0
        else:
            psi_des = psi_to_target
            # On final approach, bleed slight excess glide using rear sector
            v_req = dist_air / max(t_go, 1.0)
            brake_long = min(self.max_stroke_pct, max(0.0, 0.45 * (self.vh_nom_ms - v_req)))

        psi_err = _wrap_pi(psi_des - psi_cur)
        u_lat_cmd = float(np.clip(
            self.kp_psi_pct_per_rad * psi_err - self.kd_psi_pct_s_per_rad * self._psi_rate_filt,
            -self.max_stroke_pct,
            self.max_stroke_pct,
        ))

        dir_b = u_lat_cmd * e_m - brake_long * e_w
        d_mag = float(np.linalg.norm(dir_b))
        if d_mag > 0.05:
            u = np.maximum(0.0, s_dirs @ (dir_b / d_mag)) * min(self.max_stroke_pct, d_mag)

        if state.alpha_deg > self.alpha_guard_deg:
            for k in range(4):
                if float(np.dot(s_dirs[k], e_w)) > 0.15:
                    u[k] = 0.0
            brake = min(self.max_stroke_pct, 0.90 * (state.alpha_deg - self.alpha_guard_deg))
            u = np.maximum(u, np.maximum(0.0, -(s_dirs @ e_w)) * brake)

        return np.clip(u, 0.0, self.max_stroke_pct)


def summarize_run(res: dict[str, np.ndarray], target_en: tuple[float, float] = (0.0, 0.0)) -> dict[str, Any]:
    t = res["t"]
    dt = float(t[1] - t[0]) if len(t) > 1 else 0.02
    pos = res["pos_i"]
    if len(pos) >= 2 and pos[-1, 2] < 0.0 < pos[-2, 2]:
        frac = float(pos[-2, 2] / (pos[-2, 2] - pos[-1, 2]))
        end_pos = pos[-2] + frac * (pos[-1] - pos[-2])
        t_land = float(t[-2] + frac * (t[-1] - t[-2]))
    else:
        end_pos = pos[-1]
        t_land = float(t[-1])
    miss_e = float(end_pos[0] - target_en[0])
    miss_n = float(end_pos[1] - target_en[1])
    miss_m = math.hypot(miss_e, miss_n)
    alpha = res["alpha_deg"]
    return {
        "t_land_s": round(t_land, 3),
        "land_e_m": round(float(end_pos[0]), 3),
        "land_n_m": round(float(end_pos[1]), 3),
        "miss_e_m": round(miss_e, 3),
        "miss_n_m": round(miss_n, 3),
        "miss_m": round(miss_m, 3),
        "alpha_max_deg": round(float(np.max(alpha)), 3),
        "alpha_end_deg": round(float(alpha[-1]), 3),
        "collapse_warn_s": round(float(np.sum(res["collapse_warning"]) * dt), 3),
        "exceed_51_deg": bool(float(np.max(alpha)) > 51.0),
        "peak_line_max_N": round(float(np.max(res["peak_line_N"])), 2),
    }
