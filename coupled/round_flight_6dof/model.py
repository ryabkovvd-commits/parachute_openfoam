"""6-DOF controlled flight-dynamics model for the impermeable 6 m² round parachute.

Verified conventions (see 02_math_model_6dof.md):
  - Inertial frame {i}: ENU (x = East, y = North, z = Up), g_i = (0, 0, -g).
  - Body frame {b}: origin at the coosh O_c (line confluence);
      b3 = mean canopy axis (coosh -> pole, nominally Up);
      b1 = material line-1 direction (+X_native in nos6_held, unless shifted);
      b2 = b3 x b1 (+Y_native = +z_nosarev, right-handed, det(R_ib) = +1).
  - Quaternion q_ib = (qw, qx, qy, qz) maps body vectors to inertial: v_i = R(q_ib) @ v_b.
  - Four disjoint 6-line control sectors (shortening u_k in [0, 4] % of D0):
      sector 0 (front6): lines (23, 24, 1, 2, 3, 4), mean azimuth phi0 = +7.5 deg
      sector 1 (left6):  lines (5, 6, 7, 8, 9, 10),  mean azimuth phi0 + 90 deg
      sector 2 (rear6):  lines (11, 12, 13, 14, 15, 16), mean azimuth phi0 + 180 deg
      sector 3 (right6): lines (17, 18, 19, 20, 21, 22), mean azimuth phi0 + 270 deg

Provenance tags in docstrings and flags:
  [FACT]       - verified measurement (Nosarev 1976) or accepted OpenFOAM case
  [ESTIMATE]   - unconverged/provisional CFD estimate (e.g. mz at 40-50 deg)
  [HYPOTHESIS] - unverified modeling assumption requiring cluster/test data
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

G_STD = 9.80665
RHO_STD = 1.225
S0_NOS6 = 6.0
D0_NOS6 = math.sqrt(4.0 * S0_NOS6 / math.pi)
Q_REF_NOS6 = 0.5 * RHO_STD * 30.0**2  # 551.25 Pa
DEFAULT_CSV = Path(__file__).resolve().parent / "aero_dataset_merged.csv"


# ---- Quaternion & rigid-body kinematics ---------------------------------

def skew(v: np.ndarray) -> np.ndarray:
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array([
        [0.0, -vz, vy],
        [vz, 0.0, -vx],
        [-vy, vx, 0.0],
    ], dtype=float)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n <= 0.0:
        raise ValueError("Zero quaternion norm")
    return q / n


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)


def quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(a))
    if n == 0.0 or angle_rad == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    u = a / n
    half = 0.5 * angle_rad
    return np.array([math.cos(half), *(math.sin(half) * u)], dtype=float)


# ---- Aerodynamic database -----------------------------------------------

@dataclass(frozen=True)
class PolarTable:
    """Axisymmetric baseline polar in native positive-side sign convention."""

    name: str
    angles_deg: np.ndarray   # increasing [deg]
    cx: np.ndarray           # drag > 0
    cy_nat: np.ndarray       # side/lift > 0 for alpha > 0 (= -Cy_nosarev)
    mz: np.ndarray           # pitching moment about coosh (> 0 increases alpha)
    provenance: str

    def evaluate(self, alpha_deg: float) -> tuple[float, float, float, bool]:
        """Return (Cx, Cy_nat, mz, extrapolated_collapse_warning)."""
        warn = alpha_deg > float(self.angles_deg[-1])
        a = min(max(alpha_deg, float(self.angles_deg[0])), float(self.angles_deg[-1]))
        cx = float(np.interp(a, self.angles_deg, self.cx))
        cy = float(np.interp(a, self.angles_deg, self.cy_nat))
        mz = float(np.interp(a, self.angles_deg, self.mz))
        return cx, cy, mz, warn


def load_polar(dataset: str = "8928_cfd", csv_path: Path = DEFAULT_CSV) -> PolarTable:
    """Load a verified baseline neutral polar directly from aero_dataset_merged.csv."""
    rows = []
    with csv_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    if dataset == "8928_cfd":
        pts = sorted(
            [r for r in rows if r["source"] == "8928_article"],
            key=lambda r: float(r["angle_deg"]),
        )
        # Symmetrize tiny numerical offset at alpha=0 (Cy_nat=-5.5e-4, mz=-4.7e-4)
        ang = np.array([float(r["angle_deg"]) for r in pts])
        cx = np.array([float(r["Cx"]) for r in pts])
        cy = np.array([0.0 if float(r["angle_deg"]) == 0.0 else float(r["Cy_native"]) for r in pts])
        mz = np.array([0.0 if float(r["angle_deg"]) == 0.0 else float(r["mz"]) for r in pts])
        return PolarTable("8928_cfd", ang, cx, cy, mz,
                          "[FACT] Cx,Cy m1.0 506k cells; [ESTIMATE] mz at 40-50 deg (unsettled 9-11%)")

    if dataset == "nosarev_exp":
        pts = sorted(
            [r for r in rows if r["source"] == "nosarev_1976_fig32"],
            key=lambda r: float(r["angle_deg"]),
        )
        ang = np.array([float(r["angle_deg"]) for r in pts])
        cx = np.array([float(r["Cx"]) for r in pts])
        cy = np.array([float(r["Cy_native"]) for r in pts])
        mzs = []
        for r in pts:
            if r["mz"] != "":
                mzs.append(float(r["mz"]))
            else:
                # Linear extrapolation from 40 & 45 deg because fig. 32 omits mz(50 deg)
                slope = (mzs[-1] - mzs[-2]) / (ang[len(mzs) - 1] - ang[len(mzs) - 2])
                mzs.append(mzs[-1] + slope * (float(r["angle_deg"]) - ang[len(mzs) - 1]))
        return PolarTable("nosarev_exp", ang, cx, cy, np.array(mzs),
                          "[FACT] Nosarev 1976 fig. 32 digitized (+-0.01); mz(50 deg) linearly extrapolated")

    if dataset == "9138_m125":
        # Combine 8928 for intermediate 5..25 deg with m1.25 neutral at 0, 30, 35, 40, (45, 50 prov mz)
        base = load_polar("8928_cfd", csv_path)
        cx = base.cx.copy()
        cy = base.cy_nat.copy()
        mz = base.mz.copy()
        idx = {float(a): i for i, a in enumerate(base.angles_deg)}
        for r in rows:
            if r["command_id"] != "f0_0000_r0_0000":
                continue
            a = float(r["angle_deg"])
            if r["source"] == "9136_pilot_m125" and a == 30.0 and r["status"] == "accepted":
                cx[idx[a]] = float(r["Cx"])
                cy[idx[a]] = float(r["Cy_native"])
                mz[idx[a]] = float(r["mz"])
            elif r["source"] == "9138_sector_trim" and a in (0.0, 35.0, 40.0) and r["status"] == "accepted":
                if r["Cx"] != "":
                    cx[idx[a]] = float(r["Cx"])
                if a > 0.0 and r["Cy_native"] != "":
                    cy[idx[a]] = float(r["Cy_native"])
                if a > 0.0 and r["mz"] != "":
                    mz[idx[a]] = float(r["mz"])
            elif r["source"] == "9138_sector_trim" and a in (45.0, 50.0) and r["status"] == "pass_limit_unresolved":
                if r["mz"] != "":
                    mz[idx[a]] = float(r["mz"])
        return PolarTable("9138_m125", base.angles_deg.copy(), cx, cy, mz,
                          "[FACT] m1.25 at 0,30,35,40 deg; [ESTIMATE] prov. mz at 45,50 deg; m1.0 fill on 5-25 deg")

    raise ValueError(f"Unknown dataset: {dataset!r}")


@dataclass(frozen=True)
class SectorControlModel:
    """Aerodynamic increments from four disjoint 6-line shortening sectors (% of D0).

    - Alpha = 0 deg nonlinear curve fitted exactly to accepted 9138 m1.25 points (1-4%).
    - Alpha = 30, 35, 40 deg asymmetric slopes (per +1% shortening) strictly from
      accepted same-mesh m1.25 pairs (9136 at 30 deg, 9138 at 35 and 40 deg).
    - Cross-plane (u_perp) effectiveness factor `lateral_gain` is a [HYPOTHESIS]
      until Wave 2B (left6 sector CFD) completes.
    """

    sector_offset_deg: float = 7.5  # [FACT] sector_pilot.py:8-16 (+7.5 deg offset)
    max_stroke_pct: float = 4.0     # max tested in 9138
    lateral_gain: float = 1.0       # [HYPOTHESIS] assumed 1.0 until Wave 2B
    spin_moment_gain: float = 0.0   # [HYPOTHESIS] assumed 0.0 until Wave 2B

    # [FACT] 9138 m1.25 average |f6|, |r6| at alpha = 0 deg (strokes 0, 1, 2, 3, 4 %)
    a0_strokes: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 4.0)
    a0_cy_mag: tuple[float, ...] = (0.0, 0.01151, 0.01925, 0.02511, 0.02982)  # F_X/(q*S0): 4% = 98.63 N
    a0_mz_mag: tuple[float, ...] = (0.0, 0.01202, 0.02039, 0.02732, 0.03329)  # M_Y/(q*S0*D0): 4% = 304.3 N*m

    # [FACT] m1.25 longitudinal slopes per 1% shortening (front: u_par > 0; rear: u_par < 0)
    # Note: gap on (0, 30) deg filled by linear interpolation [HYPOTHESIS -> Wave 2A]
    # Note: >40 deg held constant at 40 deg value [HYPOTHESIS -> Wave 1B]
    slope_angles_deg: tuple[float, ...] = (0.0, 30.0, 35.0, 40.0, 50.0)
    # Front 6-line slopes per +1% shortening (u_par > 0):
    d_cx_front: tuple[float, ...] = (0.0, -0.00276, -0.00270, -0.00382, -0.00382)
    d_cy_front: tuple[float, ...] = (0.00963, +0.00752, +0.00652, +0.00035, +0.00035)
    d_mz_front: tuple[float, ...] = (0.01020, +0.00886, +0.00801, +0.00487, +0.00487)
    # Rear 6-line slopes per +1% shortening (applied to |u_par| when u_par < 0):
    d_cx_rear: tuple[float, ...] = (0.0, +0.00118, +0.00118, -0.00061, -0.00061)
    d_cy_rear: tuple[float, ...] = (-0.00963, -0.00830, -0.00830, -0.01018, -0.01018)
    d_mz_rear: tuple[float, ...] = (-0.01020, -0.00916, -0.00916, -0.00859, -0.00859)

    # [FACT] Peak line tension surrogate at q_ref = 551.25 Pa (N)
    t_angles_deg: tuple[float, ...] = (0.0, 30.0, 35.0, 40.0, 50.0)
    t_neutral_N: tuple[float, ...] = (99.6, 117.9, 124.7, 138.5, 143.0)
    t_slope_front_N_per_pct: tuple[float, ...] = (5.4, 3.9, 4.4, 3.9, 4.4)

    def sector_directions(self) -> np.ndarray:
        """Unit vectors in {b} (shape 4x3) pointing toward each 6-line sector center."""
        angs = np.radians(self.sector_offset_deg + np.array([0.0, 90.0, 180.0, 270.0]))
        return np.column_stack((np.cos(angs), np.sin(angs), np.zeros(4)))

    def net_vector(self, u_pct: np.ndarray) -> np.ndarray:
        """Net differential actuation vector u_vec in {b} (units: % of D0)."""
        u = np.clip(np.asarray(u_pct, dtype=float), 0.0, self.max_stroke_pct)
        return u @ self.sector_directions()

    def peak_tension_N(self, alpha_deg: float, u_pct: np.ndarray, q_dyn: float) -> float:
        u_mag = float(np.linalg.norm(self.net_vector(u_pct)))
        t0 = float(np.interp(alpha_deg, self.t_angles_deg, self.t_neutral_N))
        st = float(np.interp(alpha_deg, self.t_angles_deg, self.t_slope_front_N_per_pct))
        return (q_dyn / Q_REF_NOS6) * (t0 + st * u_mag)

    def increments_body(
        self,
        alpha_deg: float,
        u_hat: np.ndarray,
        e_w: np.ndarray | None,
        e_m: np.ndarray | None,
        e_s: np.ndarray | None,
        u_pct: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return dimensionless (dC_F_body, dC_M_body) relative to q*S0 and q*S0*D0."""
        u_vec = self.net_vector(u_pct)
        u_mag = float(np.linalg.norm(u_vec))
        if u_mag < 1e-12:
            return np.zeros(3), np.zeros(3)

        # Smooth transition near alpha = 0 (below 2 deg blend to exact 0-deg radial law)
        a_blend = min(max(alpha_deg / 2.0, 0.0), 1.0)
        u_dir = u_vec / u_mag
        cy0 = float(np.interp(u_mag, self.a0_strokes, self.a0_cy_mag))
        mz0 = float(np.interp(u_mag, self.a0_strokes, self.a0_mz_mag))
        dcf_0 = cy0 * u_dir
        dcm_0 = mz0 * np.cross(np.array([0.0, 0.0, 1.0]), u_dir)

        if e_w is None or e_m is None or e_s is None or a_blend == 0.0:
            return dcf_0, dcm_0

        u_par = float(np.dot(u_vec, e_w))
        u_perp = float(np.dot(u_vec, e_m))
        # Apply saturation ratio from alpha=0 curve for |u_par| > 2%
        sat = (float(np.interp(u_mag, self.a0_strokes, self.a0_mz_mag)) / (0.01020 * u_mag)) if u_mag > 2.0 else 1.0

        if u_par >= 0.0:
            dcx = float(np.interp(alpha_deg, self.slope_angles_deg, self.d_cx_front)) * u_par * sat
            dcy = float(np.interp(alpha_deg, self.slope_angles_deg, self.d_cy_front)) * u_par * sat
            dmz = float(np.interp(alpha_deg, self.slope_angles_deg, self.d_mz_front)) * u_par * sat
        else:
            mag = -u_par
            dcx = float(np.interp(alpha_deg, self.slope_angles_deg, self.d_cx_rear)) * mag * sat
            dcy = float(np.interp(alpha_deg, self.slope_angles_deg, self.d_cy_rear)) * mag * sat
            dmz = float(np.interp(alpha_deg, self.slope_angles_deg, self.d_mz_rear)) * mag * sat

        # Transverse control [HYPOTHESIS]
        ky_avg = 0.5 * (
            float(np.interp(alpha_deg, self.slope_angles_deg, self.d_cy_front))
            - float(np.interp(alpha_deg, self.slope_angles_deg, self.d_cy_rear))
        )
        km_avg = 0.5 * (
            float(np.interp(alpha_deg, self.slope_angles_deg, self.d_mz_front))
            - float(np.interp(alpha_deg, self.slope_angles_deg, self.d_mz_rear))
        )
        dcf_obl = dcx * u_hat + dcy * e_s + (self.lateral_gain * ky_avg * u_perp * sat) * e_m
        dcm_obl = (
            dmz * e_m
            + (self.lateral_gain * km_avg * u_perp * sat) * (-e_w)
            + (self.spin_moment_gain * u_perp) * np.array([0.0, 0.0, 1.0])
        )

        return (1.0 - a_blend) * dcf_0 + a_blend * dcf_obl, (1.0 - a_blend) * dcm_0 + a_blend * dcm_obl


# ---- Physical system parameters -----------------------------------------

@dataclass(frozen=True)
class ParachuteSystemParams:
    """Physical, inertial, added-mass, damping, and actuator parameters."""

    # Geometry & baseline mass [FACT] from audit_summary.json (physical, no artificial rod mass)
    area_S0: float = S0_NOS6
    diameter_D0: float = D0_NOS6
    canopy_mass_kg: float = 0.8208          # fabric 0.2238 + bands 0.3317 + lines 0.2653
    canopy_cm_z_m: float = 2.5344           # above coosh along +b3
    canopy_I_axial_kgm2: float = 0.3736     # about b3
    canopy_I_trans_cm_kgm2: float = 1.2625  # about b1, b2 through canopy CM
    canopy_center_z_m: float = 3.0324       # O_a geometric center of inflated canopy
    skirt_radius_m: float = 0.9206          # Dp/2 on 9136 a30 neutral
    enclosed_air_vol_m3: float = 1.5362     # V_enc on 9136 a30 neutral

    # Payload parameters [CONFIGURABLE - user to specify actual hardware]
    # Default: 80 kg payload hanging 0.5 m below coosh (or 0.0 m at coosh)
    payload_mass_kg: float = 80.0
    payload_riser_m: float = 0.5            # payload at r_p = (0, 0, -payload_riser_m)
    payload_I_kgm2: tuple[float, float, float] = (1.5, 1.5, 1.2)
    payload_cd_area_m2: float = 0.12        # C_Dp * S_p

    # Added-mass multipliers relative to m_air = rho * V_enc [HYPOTHESIS / Kowaleczko 2025 §4]
    k_add_transverse: float = 0.50          # alpha_11 = alpha_22 = k1 * m_air
    k_add_axial: float = 1.00               # alpha_33 = k3 * m_air (includes trapped air)
    k_add_pitch: float = 0.25               # alpha_44 = alpha_55 = k4 * m_air * R_p^2
    k_add_spin: float = 0.05                # alpha_66 = k6 * m_air * R_p^2

    # Rotational aerodynamic damping [HYPOTHESIS - not computed by steady CFD]
    cm_q: float = 0.35                      # pitch/roll rate damping coeff
    cn_r: float = 0.08                      # spin rate damping coeff

    # Actuator first-order dynamics [CONFIGURABLE]
    actuator_tau_s: float = 0.35            # time constant [s]
    actuator_rate_pct_s: float = 8.0        # max shortening rate [% of D0 / s]
    max_line_tension_N: float = 250.0       # safety guard [N]
    alpha_guard_deg: float = 47.0           # start suppressing front pull above this angle

    # Environment
    rho_kgm3: float = RHO_STD
    gravity_ms2: float = G_STD

    def total_mass(self) -> float:
        return self.canopy_mass_kg + self.payload_mass_kg

    def center_of_mass_body(self) -> np.ndarray:
        z_g = (self.canopy_mass_kg * self.canopy_cm_z_m - self.payload_mass_kg * self.payload_riser_m) / self.total_mass()
        return np.array([0.0, 0.0, z_g], dtype=float)

    def mass_matrix_rigid(self) -> np.ndarray:
        """6x6 rigid-body inertia matrix referenced to coosh O_c."""
        m = self.total_mass()
        r_g = self.center_of_mass_body()
        # Canopy inertia about coosh via parallel axis theorem
        i_c_tr = self.canopy_I_trans_cm_kgm2 + self.canopy_mass_kg * self.canopy_cm_z_m**2
        j_can = np.diag([i_c_tr, i_c_tr, self.canopy_I_axial_kgm2])
        # Payload inertia about coosh
        rp = np.array([0.0, 0.0, -self.payload_riser_m])
        j_pay = np.diag(self.payload_I_kgm2) - self.payload_mass_kg * (skew(rp) @ skew(rp))
        j_tot = j_can + j_pay
        m_rb = np.zeros((6, 6), dtype=float)
        m_rb[:3, :3] = m * np.eye(3)
        m_rb[:3, 3:] = -m * skew(r_g)
        m_rb[3:, :3] = m * skew(r_g)
        m_rb[3:, 3:] = j_tot
        return m_rb

    def mass_matrix_added(self) -> np.ndarray:
        """6x6 added-mass matrix (4 independent elements at O_a, shifted to coosh O_c)."""
        m_air = self.rho_kgm3 * self.enclosed_air_vol_m3
        rp2 = self.skirt_radius_m**2
        a0 = np.diag([
            self.k_add_transverse * m_air,
            self.k_add_transverse * m_air,
            self.k_add_axial * m_air,
            self.k_add_pitch * m_air * rp2,
            self.k_add_pitch * m_air * rp2,
            self.k_add_spin * m_air * rp2,
        ])
        ra = np.array([0.0, 0.0, self.canopy_center_z_m])
        h_a = np.eye(6)
        h_a[:3, 3:] = -skew(ra)
        return h_a.T @ a0 @ h_a


# ---- State, controllers, and filters ------------------------------------

@dataclass(frozen=True)
class State6DOF:
    t: float
    pos_i: np.ndarray       # (3,) ENU [m]
    vel_b: np.ndarray       # (3,) coosh ground velocity in {b} [m/s]
    quat_ib: np.ndarray     # (4,) (w, x, y, z)
    omega_b: np.ndarray     # (3,) rad/s
    u_pct: np.ndarray       # (4,) actual sector shortenings [% of D0]
    alpha_deg: float = 0.0
    airspeed_ms: float = 0.0
    peak_line_N: float = 0.0
    collapse_warning: bool = False

    def vel_i(self) -> np.ndarray:
        return quat_to_rotmat(self.quat_ib) @ self.vel_b


class Controller(Protocol):
    def command(self, state: State6DOF, wind_est_i: np.ndarray) -> np.ndarray:
        """Return commanded 4-sector shortenings u_cmd in [0, 4] % of D0."""
        ...


class NoControl:
    def command(self, state: State6DOF, wind_est_i: np.ndarray) -> np.ndarray:
        return np.zeros(4, dtype=float)


@dataclass
class ConstantSectorControl:
    u_cmd: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    def command(self, state: State6DOF, wind_est_i: np.ndarray) -> np.ndarray:
        return np.asarray(self.u_cmd, dtype=float)


@dataclass
class ProportionalTargetController:
    """Continuous 4-sector proportional guidance toward a horizontal target or reference point.

    Sign convention (verified opposite to AGAS lengthening):
      Shortening sector k drives the canopy and tilts b3 *toward* sector k.
    Safety:
      Above alpha_guard_deg, replaces forward pull with opposite (rear) pull to prevent collapse.
    """

    target_en: tuple[float, float] = (0.0, 0.0)
    control_model: SectorControlModel = field(default_factory=SectorControlModel)
    gain_pct_per_m: float = 0.05
    max_stroke_pct: float = 2.5
    deadband_m: float = 3.0
    settle_time_s: float = 1.0
    alpha_limit_deg: float = 47.0
    use_rear_only_brake: bool = False

    def command(self, state: State6DOF, wind_est_i: np.ndarray) -> np.ndarray:
        if state.t < self.settle_time_s:
            return np.zeros(4, dtype=float)
        err_i = np.array([self.target_en[0] - state.pos_i[0], self.target_en[1] - state.pos_i[1], 0.0])
        dist = float(np.linalg.norm(err_i))
        if dist < self.deadband_m:
            return np.zeros(4, dtype=float)
        dir_i = err_i / dist
        # Express desired horizontal drive direction in body frame {b}
        r_ib = quat_to_rotmat(state.quat_ib)
        dir_b = r_ib.T @ dir_i
        dir_b[2] = 0.0
        n_b = float(np.linalg.norm(dir_b))
        if n_b < 1e-6:
            return np.zeros(4, dtype=float)
        dir_b /= n_b
        mag = min(self.max_stroke_pct, self.gain_pct_per_m * (dist - self.deadband_m))
        # Map desired vector into non-negative 4-sector shortenings
        s_dirs = self.control_model.sector_directions()
        proj = s_dirs @ dir_b
        u = np.maximum(0.0, proj) * mag
        if self.use_rear_only_brake or state.alpha_deg > self.alpha_limit_deg:
            # Suppress pulling into windward side; pull leeward side to reduce alpha safely
            v_air_b = state.vel_b - r_ib.T @ wind_est_i
            u_perp_h = math.hypot(float(v_air_b[0]), float(v_air_b[1]))
            if u_perp_h > 0.2:
                e_w = np.array([v_air_b[0], v_air_b[1], 0.0]) / u_perp_h
                for k in range(4):
                    if float(np.dot(s_dirs[k], e_w)) > 0.25:
                        u[k] = 0.0
                if state.alpha_deg > self.alpha_limit_deg:
                    brake = min(2.0, 0.5 * (state.alpha_deg - self.alpha_limit_deg))
                    u += np.maximum(0.0, -(s_dirs @ e_w)) * brake
        return np.clip(u, 0.0, self.max_stroke_pct)


@dataclass
class ConeHysteresisController:
    """Discrete bang-bang cone tracker adapted from AGAS/Yakimenko (2004) with shortening sign."""

    ref_fn: Callable[[float], tuple[float, float]]
    release_alt_m: float
    control_model: SectorControlModel = field(default_factory=SectorControlModel)
    cone_top_m: float = 60.0
    cone_bottom_m: float = 8.0
    release_ratio: float = 0.5
    stroke_pct: float = 2.0
    activation_threshold: float = 0.35
    settle_time_s: float = 2.0
    _engaged: bool = field(default=False, init=False)

    def command(self, state: State6DOF, wind_est_i: np.ndarray) -> np.ndarray:
        if state.t < self.settle_time_s:
            self._engaged = False
            return np.zeros(4, dtype=float)
        ref_e, ref_n = self.ref_fn(float(state.pos_i[2]))
        err_i = np.array([ref_e - state.pos_i[0], ref_n - state.pos_i[1], 0.0])
        dist = float(np.linalg.norm(err_i))
        frac = min(max(float(state.pos_i[2]) / max(self.release_alt_m, 1.0), 0.0), 1.0)
        tol = self.cone_bottom_m + frac * (self.cone_top_m - self.cone_bottom_m)
        if dist > tol:
            self._engaged = True
        elif dist < self.release_ratio * tol:
            self._engaged = False
        if not self._engaged or dist < 1e-6:
            return np.zeros(4, dtype=float)
        r_ib = quat_to_rotmat(state.quat_ib)
        dir_b = r_ib.T @ (err_i / dist)
        dir_b[2] = 0.0
        n_b = float(np.linalg.norm(dir_b))
        if n_b < 1e-6:
            return np.zeros(4, dtype=float)
        proj = self.control_model.sector_directions() @ (dir_b / n_b)
        return np.where(proj > self.activation_threshold, self.stroke_pct, 0.0)


def filter_glide_ratio_components(
    vel_air_i: np.ndarray,
    dt: float,
    window_s: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Component-wise moving-average glide ratio (Porter / Dellicker 2003).

    Returns (ld_filtered, ld_unfiltered) to expose apparent glide induced by
    pendulum/coning oscillations when speed magnitude is averaged without filtering.
    """
    n_win = max(1, int(round(window_s / dt)))
    kernel = np.ones(n_win, dtype=float) / n_win
    ve = np.convolve(vel_air_i[:, 0], kernel, mode="same")
    vn = np.convolve(vel_air_i[:, 1], kernel, mode="same")
    vz = np.convolve(-vel_air_i[:, 2], kernel, mode="same")
    ld_filt = np.hypot(ve, vn) / np.maximum(vz, 1e-6)
    ld_raw = np.hypot(vel_air_i[:, 0], vel_air_i[:, 1]) / np.maximum(-vel_air_i[:, 2], 1e-6)
    return ld_filt, ld_raw


# ---- Main 6-DOF vehicle model -------------------------------------------

class RoundParachute6DOF:
    """Kirchhoff-Newton-Euler 6-DOF model with 4-sector line-shortening control."""

    def __init__(
        self,
        params: ParachuteSystemParams | None = None,
        polar: PolarTable | None = None,
        control_model: SectorControlModel | None = None,
        wind_fn: Callable[[float, float], np.ndarray] | None = None,
        *,
        aero_enabled: bool = True,
        include_munk_moment: bool | None = None,
    ) -> None:
        self.params = params or ParachuteSystemParams()
        self.polar = polar or load_polar("8928_cfd")
        self.control_model = control_model or SectorControlModel()
        self.wind_fn = wind_fn or (lambda alt, t: np.zeros(3, dtype=float))
        self.aero_enabled = aero_enabled
        # When steady CFD / wind-tunnel mz(alpha) is active, the steady quadratic Munk
        # torque (-v_a x (A_11 v_a)) is already embedded in mz(alpha); exclude it by
        # default to avoid double-counting. Keep it enabled for inviscid Kirchhoff mode.
        self.include_munk_moment = (not aero_enabled) if include_munk_moment is None else include_munk_moment
        self._m_rb = self.params.mass_matrix_rigid()
        self._m_add = self.params.mass_matrix_added()
        self._a11_diag = np.diag(self._m_add[:3, :3]).copy()
        self._r_a = np.array([0.0, 0.0, self.params.canopy_center_z_m], dtype=float)
        self._m_eff = self._m_rb + self._m_add
        self._m_eff_inv = np.linalg.inv(self._m_eff)
        self._r_g = self.params.center_of_mass_body()

    def aerodynamic_loads(
        self,
        vel_air_b: np.ndarray,
        omega_b: np.ndarray,
        u_pct: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Compute (F_aero_b, M_aero_b + M_damp_b, diagnostics) about coosh O_c."""
        if not self.aero_enabled:
            return np.zeros(3), np.zeros(3), {"alpha_deg": 0.0, "V": float(np.linalg.norm(vel_air_b)),
                                              "peak_line_N": 0.0, "collapse_warning": False}
        u_inf = -vel_air_b
        speed = float(np.linalg.norm(u_inf))
        if speed < 1e-6:
            return np.zeros(3), np.zeros(3), {"alpha_deg": 0.0, "V": 0.0,
                                              "peak_line_N": 0.0, "collapse_warning": False}
        u_hat = u_inf / speed
        alpha_rad = math.acos(min(1.0, max(-1.0, float(u_hat[2]))))
        alpha_deg = math.degrees(alpha_rad)
        u_perp = math.hypot(float(u_inf[0]), float(u_inf[1]))

        if u_perp > 1e-8 * speed:
            # Verified signs: for u_inf = V(-sin a, 0, cos a), e_w = +b1, e_m = +b2, e_s = (+cos a, 0, +sin a)
            e_w = np.array([-u_inf[0] / u_perp, -u_inf[1] / u_perp, 0.0])
            e_m = np.array([-e_w[1], e_w[0], 0.0])  # b3 x e_w = (u_inf x b3) / u_perp
            e_s = np.cross(e_m, u_hat)
        else:
            e_w = e_m = e_s = None

        cx, cy_nat, mz, warn = self.polar.evaluate(alpha_deg)
        dcf_ctrl, dcm_ctrl = self.control_model.increments_body(alpha_deg, u_hat, e_w, e_m, e_s, u_pct)

        q_dyn = 0.5 * self.params.rho_kgm3 * speed * speed
        qs = q_dyn * self.params.area_S0
        qsd = qs * self.params.diameter_D0

        cf_base = cx * u_hat + (cy_nat * e_s if e_s is not None else 0.0)
        cm_base = mz * e_m if e_m is not None else np.zeros(3)

        f_aero = qs * (cf_base + dcf_ctrl)
        m_aero = qsd * (cm_base + dcm_ctrl)

        # Rotational aerodynamic damping [HYPOTHESIS]
        damp_scale = 0.5 * self.params.rho_kgm3 * speed * self.params.area_S0 * (self.params.diameter_D0**2)
        m_damp = -damp_scale * np.array([
            self.params.cm_q * omega_b[0],
            self.params.cm_q * omega_b[1],
            self.params.cn_r * omega_b[2],
        ])

        # Payload aerodynamic drag about coosh
        rp = np.array([0.0, 0.0, -self.params.payload_riser_m])
        vp = vel_air_b + np.cross(omega_b, rp)
        vp_norm = float(np.linalg.norm(vp))
        f_pay = -0.5 * self.params.rho_kgm3 * self.params.payload_cd_area_m2 * vp_norm * vp
        m_pay = np.cross(rp, f_pay)

        peak_line = self.control_model.peak_tension_N(alpha_deg, u_pct, q_dyn)
        return f_aero + f_pay, m_aero + m_damp + m_pay, {
            "alpha_deg": alpha_deg,
            "V": speed,
            "peak_line_N": peak_line,
            "collapse_warning": warn or alpha_deg > 51.0,
        }

    def rhs(self, t: float, y: np.ndarray, u_cmd: np.ndarray) -> np.ndarray:
        pos_i = y[0:3]
        vel_b = y[3:6]
        quat = quat_normalize(y[6:10])
        omega_b = y[10:13]
        u_pct = y[13:17]

        r_ib = quat_to_rotmat(quat)
        wind_i = np.asarray(self.wind_fn(float(pos_i[2]), t), dtype=float)
        wind_b = r_ib.T @ wind_i
        vel_air_b = vel_b - wind_b

        f_aero, m_aero, _ = self.aerodynamic_loads(vel_air_b, omega_b, u_pct)

        # Gravity acts strictly on physical mass (never on added mass)
        g_b = r_ib.T @ np.array([0.0, 0.0, -self.params.gravity_ms2])
        f_grav = self.params.total_mass() * g_b
        m_grav = np.cross(self._r_g, f_grav)

        nu = np.concatenate((vel_b, omega_b))
        nu_a = np.concatenate((vel_air_b, omega_b))
        mom_rb = self._m_rb @ nu
        mom_add = self._m_add @ nu_a
        p_rb, l_rb = mom_rb[:3], mom_rb[3:]
        p_add, l_add = mom_add[:3], mom_add[3:]

        rhs_f = f_grav + f_aero - np.cross(omega_b, p_rb + p_add)
        munk_term = np.cross(vel_air_b, p_add)
        if not self.include_munk_moment:
            # Remove only the steady quadratic Munk torque at O_a (already in mz(alpha)),
            # retaining exact parallel-axis Coriolis coupling for angular velocity.
            v_oa = vel_air_b + np.cross(omega_b, self._r_a)
            munk_term = munk_term - np.cross(v_oa, self._a11_diag * v_oa)
        rhs_m = (
            m_grav + m_aero
            - np.cross(omega_b, l_rb + l_add)
            - np.cross(vel_b, p_rb)
            - munk_term
        )
        # Approximate wind derivative in body frame due to rotation (steady wind layer)
        w_acc = np.concatenate((-np.cross(omega_b, wind_b), np.zeros(3)))
        acc = self._m_eff_inv @ (np.concatenate((rhs_f, rhs_m)) + self._m_add @ w_acc)

        # Kinematics
        dp = r_ib @ vel_b
        dq = 0.5 * quat_mul(quat, np.array([0.0, omega_b[0], omega_b[1], omega_b[2]]))

        # First-order rate-limited actuator dynamics
        u_target = np.clip(u_cmd, 0.0, self.control_model.max_stroke_pct)
        du = np.clip(
            (u_target - u_pct) / max(self.params.actuator_tau_s, 1e-3),
            -self.params.actuator_rate_pct_s,
            self.params.actuator_rate_pct_s,
        )
        return np.concatenate((dp, acc[:3], dq, acc[3:], du))

    def kinetic_energy(self, vel_b: np.ndarray, omega_b: np.ndarray) -> float:
        """Total Kirchhoff kinetic energy in still air (conserved when g=0, aero=0)."""
        nu = np.concatenate((vel_b, omega_b))
        return 0.5 * float(nu @ self._m_eff @ nu)

    def solve_neutral_trim(self) -> dict:
        """Find static neutral trim (alpha_trim, V_trim, K_trim) including payload pendulum torque."""
        # Sweep alpha on [1, 50] deg: at equilibrium total F_aero+F_pay opposes weight (straight up).
        # With small payload drag, approximate v_air direction = vertical - gamma, check total M_y about coosh.
        alphas = np.linspace(1.0, 50.0, 491)
        m_net = []
        v_list = []
        k_list = []
        r_g_z = float(self._r_g[2])
        wt = self.params.total_mass() * self.params.gravity_ms2
        for a_deg in alphas:
            cx, cy_nat, mz, _ = self.polar.evaluate(float(a_deg))
            cx_tot = cx + self.params.payload_cd_area_m2 / self.params.area_S0
            cr = math.hypot(cx_tot, cy_nat)
            q = wt / (self.params.area_S0 * cr)
            v = math.sqrt(2.0 * q / self.params.rho_kgm3)
            # In steady glide, g_b points opposite to total aero force vector:
            a_rad = math.radians(a_deg)
            u_hat = np.array([-math.sin(a_rad), 0.0, math.cos(a_rad)])
            e_s = np.array([math.cos(a_rad), 0.0, math.sin(a_rad)])
            f_hat = (cx_tot * u_hat + cy_nat * e_s) / cr
            g_b_x = -wt * float(f_hat[0])
            # M_grav_y = r_g_z * F_grav_x
            m_grav_y = r_g_z * g_b_x
            m_pay_y = 0.5 * self.params.rho_kgm3 * v * v * self.params.payload_cd_area_m2 * (-self.params.payload_riser_m) * float(u_hat[0])
            m_aero_y = q * self.params.area_S0 * self.params.diameter_D0 * mz
            m_net.append(m_aero_y + m_grav_y + m_pay_y)
            v_list.append(v)
            k_list.append(cy_nat / cx_tot)
        m_arr = np.array(m_net)
        roots = []
        for i in range(len(alphas) - 1):
            if m_arr[i] > 0.0 and m_arr[i + 1] <= 0.0:
                frac = m_arr[i] / (m_arr[i] - m_arr[i + 1])
                a_t = float(alphas[i] + frac * (alphas[i + 1] - alphas[i]))
                v_t = float(v_list[i] + frac * (v_list[i + 1] - v_list[i]))
                k_t = float(k_list[i] + frac * (k_list[i + 1] - k_list[i]))
                roots.append({"alpha_deg": a_t, "V_ms": v_t, "K": k_t,
                              "V_vert_ms": v_t / math.sqrt(1.0 + k_t * k_t),
                              "V_horiz_ms": v_t * k_t / math.sqrt(1.0 + k_t * k_t)})
        return {"dataset": self.polar.name, "stable_roots": roots, "m_net_at_50_Nm": float(m_arr[-1])}

    def simulate(
        self,
        initial_pos_i: np.ndarray,
        initial_vel_i: np.ndarray,
        controller: Controller | None = None,
        *,
        initial_quat_ib: np.ndarray | None = None,
        initial_omega_b: np.ndarray | None = None,
        dt: float = 0.02,
        max_time: float = 120.0,
        stop_at_ground: bool = True,
        wind_est_fn: Callable[[float, float], np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """Integrate 6-DOF motion with classic RK4."""
        ctrl = controller or NoControl()
        q0 = quat_normalize(initial_quat_ib if initial_quat_ib is not None else np.array([1.0, 0.0, 0.0, 0.0]))
        v_b0 = quat_to_rotmat(q0).T @ np.asarray(initial_vel_i, dtype=float)
        w0 = np.asarray(initial_omega_b if initial_omega_b is not None else np.zeros(3), dtype=float)
        y = np.concatenate((np.asarray(initial_pos_i, dtype=float), v_b0, q0, w0, np.zeros(4)))
        t = 0.0
        n_steps = int(math.ceil(max_time / dt))

        hist_t, hist_p, hist_vi, hist_vai, hist_q, hist_w, hist_u, hist_ucmd = [], [], [], [], [], [], [], []
        hist_a, hist_peak, hist_warn = [], [], []

        for step in range(n_steps + 1):
            r_ib = quat_to_rotmat(y[6:10])
            wind_i = np.asarray(self.wind_fn(float(y[2]), t), dtype=float)
            wind_est = np.asarray(wind_est_fn(float(y[2]), t), dtype=float) if wind_est_fn else wind_i
            vel_air_b = y[3:6] - r_ib.T @ wind_i
            _, _, diag = self.aerodynamic_loads(vel_air_b, y[10:13], y[13:17])
            st = State6DOF(t, y[0:3].copy(), y[3:6].copy(), y[6:10].copy(), y[10:13].copy(), y[13:17].copy(),
                           diag["alpha_deg"], diag["V"], diag["peak_line_N"], diag["collapse_warning"])
            u_cmd = np.clip(ctrl.command(st, wind_est), 0.0, self.control_model.max_stroke_pct)

            hist_t.append(t)
            hist_p.append(st.pos_i)
            vi = r_ib @ st.vel_b
            hist_vi.append(vi)
            hist_vai.append(vi - wind_i)
            hist_q.append(st.quat_ib)
            hist_w.append(st.omega_b)
            hist_u.append(st.u_pct)
            hist_ucmd.append(u_cmd)
            hist_a.append(st.alpha_deg)
            hist_peak.append(st.peak_line_N)
            hist_warn.append(st.collapse_warning)

            if step == n_steps or (stop_at_ground and y[2] <= 0.0 and step > 0):
                break

            k1 = self.rhs(t, y, u_cmd)
            k2 = self.rhs(t + 0.5 * dt, y + 0.5 * dt * k1, u_cmd)
            k3 = self.rhs(t + 0.5 * dt, y + 0.5 * dt * k2, u_cmd)
            k4 = self.rhs(t + dt, y + dt * k3, u_cmd)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            y[6:10] = quat_normalize(y[6:10])
            y[13:17] = np.clip(y[13:17], 0.0, self.control_model.max_stroke_pct)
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
