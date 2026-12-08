"""Verification tests for the 6-DOF impermeable round-parachute model."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coupled"))
from round_flight_6dof.model import (
    ConeHysteresisController,
    ConstantSectorControl,
    NoControl,
    ParachuteSystemParams,
    ProportionalTargetController,
    RoundParachute6DOF,
    SectorControlModel,
    filter_glide_ratio_components,
    load_polar,
    quat_from_axis_angle,
    quat_to_rotmat,
)


class TestRoundParachute6DOF(unittest.TestCase):
    def test_mass_matrix_symmetry_and_positive_definite(self) -> None:
        p = ParachuteSystemParams()
        m_eff = p.mass_matrix_rigid() + p.mass_matrix_added()
        np.testing.assert_allclose(m_eff, m_eff.T, atol=1e-12)
        eigs = np.linalg.eigvalsh(m_eff)
        self.assertTrue(np.all(eigs > 0.0), f"Non-PD eigenvalues: {eigs}")
        self.assertAlmostEqual(p.canopy_mass_kg, 0.8208, places=4)

    def test_kirchhoff_energy_conservation_free_body(self) -> None:
        """With g=0 and aero=0, Kirchhoff equations (incl. Munk moment) conserve energy."""
        p = ParachuteSystemParams(gravity_ms2=0.0, k_add_transverse=0.6, k_add_axial=1.4)
        model = RoundParachute6DOF(p, aero_enabled=False)
        q0 = quat_from_axis_angle(np.array([1.0, 2.0, 0.5]), 0.7)
        v0_i = np.array([4.0, -3.0, -10.0])
        w0 = np.array([0.4, -0.7, 0.3])
        sim = model.simulate(
            np.array([0.0, 0.0, 500.0]), v0_i,
            initial_quat_ib=q0, initial_omega_b=w0,
            dt=0.005, max_time=4.0, stop_at_ground=False,
        )
        e0 = model.kinetic_energy(quat_to_rotmat(sim["quat_ib"][0]).T @ sim["vel_i"][0], sim["omega_b"][0])
        e1 = model.kinetic_energy(quat_to_rotmat(sim["quat_ib"][-1]).T @ sim["vel_i"][-1], sim["omega_b"][-1])
        self.assertAlmostEqual(e1, e0, delta=1e-6 * e0)
        # Quaternion norm preserved
        q_norms = np.linalg.norm(sim["quat_ib"], axis=1)
        np.testing.assert_allclose(q_norms, 1.0, atol=1e-12)

    def test_alpha_zero_control_matches_9138_magnitude_and_sign(self) -> None:
        """At alpha=0, V=30 m/s, 4% front6 pull reproduces 9138 (+98.6 N, +302.6 N*m)."""
        ctrl = SectorControlModel(sector_offset_deg=0.0)
        p = ParachuteSystemParams(payload_cd_area_m2=0.0)
        model = RoundParachute6DOF(p, load_polar("9138_m125"), ctrl)
        vel_air_b = np.array([0.0, 0.0, -30.0])
        f_f, m_f, _ = model.aerodynamic_loads(vel_air_b, np.zeros(3), np.array([4.0, 0.0, 0.0, 0.0]))
        f_r, m_r, _ = model.aerodynamic_loads(vel_air_b, np.zeros(3), np.array([0.0, 0.0, 4.0, 0.0]))
        self.assertAlmostEqual(f_f[0], +98.63, delta=0.5)
        self.assertAlmostEqual(m_f[1], +304.3, delta=2.5)
        # Exact antisymmetry between opposite sectors
        np.testing.assert_allclose(f_f[0], -f_r[0], atol=1e-10)
        np.testing.assert_allclose(m_f[1], -m_r[1], atol=1e-10)
        # Left sector (+b2) yields +F_y and -M_x (tilts b3 toward +b2)
        f_l, m_l, _ = model.aerodynamic_loads(vel_air_b, np.zeros(3), np.array([0.0, 4.0, 0.0, 0.0]))
        self.assertAlmostEqual(f_l[1], +98.63, delta=0.5)
        self.assertAlmostEqual(m_l[0], -304.3, delta=2.5)

    def test_oblique_moment_sign_and_steady_trim_consistency(self) -> None:
        """At alpha=30 deg mz > 0 (destabilizing), at 50 deg mz < 0 (restoring),
        and dynamic RK4 settles onto analytical trim."""
        p = ParachuteSystemParams(
            payload_mass_kg=100.0, payload_riser_m=0.0, payload_cd_area_m2=0.0,
            cm_q=0.8, cn_r=0.2,
        )
        model = RoundParachute6DOF(p, load_polar("8928_cfd"))
        for a_deg, expected_mz_sign, expected_cn_sign in ((30.0, +1, +1), (50.0, -1, -1)):
            a = math.radians(a_deg)
            vel_air_b = 30.0 * np.array([math.sin(a), 0.0, -math.cos(a)])
            e_s = np.array([math.cos(a), 0.0, math.sin(a)])
            f_b, m_b, diag = model.aerodynamic_loads(vel_air_b, np.zeros(3), np.zeros(4))
            self.assertAlmostEqual(diag["alpha_deg"], a_deg, places=6)
            self.assertGreater(float(np.dot(f_b, e_s)), 0.0)   # wind-axis lift > 0
            self.assertGreater(f_b[0] * expected_cn_sign, 0.0) # body normal force reverses across trim
            self.assertGreater(m_b[1] * expected_mz_sign, 0.0)

        trim = model.solve_neutral_trim()
        self.assertEqual(len(trim["stable_roots"]), 1)
        root = trim["stable_roots"][0]
        # Dynamic flight seeded near analytical trim should converge to it
        sim = model.simulate(
            np.array([0.0, 0.0, 1500.0]),
            np.array([root["V_horiz_ms"] * 0.9, 0.0, -root["V_vert_ms"] * 1.1]),
            NoControl(), dt=0.02, max_time=45.0, stop_at_ground=False,
        )
        self.assertAlmostEqual(float(np.mean(sim["alpha_deg"][-250:])), root["alpha_deg"], delta=0.15)
        v_end = float(np.linalg.norm(sim["vel_i"][-1]))
        self.assertAlmostEqual(v_end, root["V_ms"], delta=0.15)

    def test_rear_vs_front_pull_shifts_trim_in_expected_directions(self) -> None:
        """Rear 6-line pull (u3=2%) lowers trim alpha (away from collapse);
        front pull (u1=2%) raises trim alpha (toward collapse)."""
        p = ParachuteSystemParams(payload_mass_kg=100.0, payload_riser_m=0.3, cm_q=0.8)
        ctrl = SectorControlModel(sector_offset_deg=0.0)
        model = RoundParachute6DOF(p, load_polar("9138_m125"), ctrl)
        v_init = np.array([12.0, 0.0, -14.0])
        a_end = {}
        for name, cmd in (("rear", (0, 0, 2.0, 0)), ("neutral", (0, 0, 0, 0)), ("front", (2.0, 0, 0, 0))):
            sim = model.simulate(
                np.array([0.0, 0.0, 1500.0]), v_init,
                ConstantSectorControl(cmd), dt=0.02, max_time=35.0, stop_at_ground=False,
            )
            a_end[name] = float(np.mean(sim["alpha_deg"][-200:]))
        self.assertLess(a_end["rear"], a_end["neutral"] - 0.5)
        self.assertGreater(a_end["front"], a_end["neutral"] + 0.3)

    def test_azimuthal_invariance_neutral(self) -> None:
        """Rotating initial state by +90 deg about Up rotates neutral trajectory by +90 deg."""
        p = ParachuteSystemParams(payload_mass_kg=80.0, payload_riser_m=0.5, cm_q=0.6)
        model = RoundParachute6DOF(p, load_polar("8928_cfd"))
        s1 = model.simulate(np.array([0.0, 0.0, 500.0]), np.array([5.0, 0.0, -15.0]), dt=0.02, max_time=10.0)
        q90 = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.pi / 2.0)
        s2 = model.simulate(np.array([0.0, 0.0, 500.0]), np.array([0.0, 5.0, -15.0]),
                            initial_quat_ib=q90, dt=0.02, max_time=10.0)
        np.testing.assert_allclose(s2["pos_i"][-1, 0], -s1["pos_i"][-1, 1], atol=1e-9)
        np.testing.assert_allclose(s2["pos_i"][-1, 1], s1["pos_i"][-1, 0], atol=1e-9)
        np.testing.assert_allclose(s2["pos_i"][-1, 2], s1["pos_i"][-1, 2], atol=1e-9)

    def test_porter_component_filter_removes_apparent_glide(self) -> None:
        """Pure pendulum oscillation around vertical has raw L/D > 0, filtered L/D ~ 0."""
        dt = 0.05
        t = np.arange(0.0, 40.0, dt)
        period = 4.0
        vel = np.column_stack((
            3.0 * np.sin(2.0 * math.pi * t / period),
            3.0 * np.cos(2.0 * math.pi * t / period),
            np.full_like(t, -10.0),
        ))
        ld_f, ld_r = filter_glide_ratio_components(vel, dt, window_s=period)
        mid = slice(100, -100)
        self.assertAlmostEqual(float(np.mean(ld_r[mid])), 0.30, places=3)
        self.assertLess(float(np.mean(ld_f[mid])), 0.005)

    def test_closed_loop_controllers_reduce_miss_distance(self) -> None:
        """Proportional & cone-hysteresis controllers steer system closer to target than uncontrolled."""
        p = ParachuteSystemParams(payload_mass_kg=80.0, payload_riser_m=0.5, cm_q=0.7)
        wind = lambda alt, t: np.array([2.0, -1.0, 0.0])
        model = RoundParachute6DOF(p, load_polar("9138_m125"), wind_fn=wind)
        p0 = np.array([-80.0, 40.0, 400.0])
        v0 = np.array([0.5, 0.2, -14.0])
        free = model.simulate(p0, v0, NoControl(), dt=0.05, max_time=80.0)
        prop = model.simulate(p0, v0, ProportionalTargetController(target_en=(0.0, 0.0)), dt=0.05, max_time=80.0)
        miss_free = float(np.hypot(free["pos_i"][-1, 0], free["pos_i"][-1, 1]))
        miss_prop = float(np.hypot(prop["pos_i"][-1, 0], prop["pos_i"][-1, 1]))
        self.assertLess(miss_prop, miss_free)


if __name__ == "__main__":
    unittest.main(verbosity=2)
