"""Unit and integration tests for the 40-task deep-analysis campaign and 34 MB mail archiver."""
from __future__ import annotations

import hashlib
import json
import re
import sys
import tarfile
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parent.parent
COUPLED = REPO / "coupled"
if str(COUPLED) not in sys.path:
    sys.path.insert(0, str(COUPLED))

from nos6_geometry import closed_circular  # noqa: E402
import deep_analysis_study as das  # noqa: E402
import porosity_moment_study as pms  # noqa: E402
import porous_baffle_driver as pbd  # noqa: E402
import porous_baffle_fsi as pbf  # noqa: E402
import unsteady_morph_fsi as umf  # noqa: E402


def _make_sample_canopy() -> tuple[object, np.ndarray]:
    mesh = closed_circular(pms.D0, pms.D0, gores=96, rings=12, line_stride=4, shear_ratio=0.02)
    pos = mesh.position.copy()
    pos[mesh.confluence[0]] = [0.0, 0.0, 0.0]
    for r_idx in range(13):
        phi = ((r_idx + 1) / 13.0) * (0.48 * np.pi)
        z = 2.0 + 0.9 * np.cos(phi)
        rad = 0.9 * np.sin(phi)
        for g_idx in range(96):
            th = 2.0 * np.pi * g_idx / 96.0
            pos[r_idx * 96 + g_idx] = [rad * np.cos(th), rad * np.sin(th), z]
    pos[-1] = [0.0, 0.0, 2.92]
    mesh.position = pos
    return mesh, pos


class DeepDriversStagingTests(unittest.TestCase):
    def test_porous_baffle_realizable_ke_and_speed10_staging(self) -> None:
        _mesh, pos = _make_sample_canopy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seed_p = root / "seed_a30.npy"
            np.save(seed_p, pos)

            # 1) realizableKE writes 0.orig/epsilon (not omega) and realizableKE turbulenceProperties
            work_rke = root / "pb_rke"
            args_rke = pbd.parse_args([
                "--work-dir", str(work_rke),
                "--seed", str(seed_p),
                "--angle", "30",
                "--fabric", "33.2,28.65",
                "--ras-model", "realizableKE",
                "--cores", "72",
                "--dry-run",
            ])
            s_rke = pbd.run_porous_baffle(args_rke)
            self.assertEqual(s_rke["status"], "dry_run")
            self.assertEqual(s_rke["ras_model"], "realizableKE")
            case_rke = work_rke / "case"
            self.assertTrue((case_rke / "0.orig" / "epsilon").is_file())
            self.assertFalse((case_rke / "0.orig" / "omega").exists())
            turb_rke = (case_rke / "constant" / "turbulenceProperties").read_text(encoding="utf-8")
            self.assertIn("RASModel realizableKE;", turb_rke)
            fvs = (case_rke / "system" / "fvSolution").read_text(encoding="utf-8")
            self.assertIn('"(U|k|omega|epsilon)"', fvs)
            fvsch = (case_rke / "system" / "fvSchemes").read_text(encoding="utf-8")
            self.assertIn("div(phi,epsilon)", fvsch)
            rsh = pbd.build_rans_script(72, 2400)
            self.assertIn("(test -f 0/omega || test -f 0/epsilon)", rsh)

            # 2) V = 10 m/s scales freestream U, k, and omega consistently
            work_v10 = root / "pb_v10"
            args_v10 = pbd.parse_args([
                "--work-dir", str(work_v10),
                "--seed", str(seed_p),
                "--angle", "30",
                "--fabric", "33.2,28.65",
                "--speed", "10",
                "--cores", "72",
                "--dry-run",
            ])
            s_v10 = pbd.run_porous_baffle(args_v10)
            self.assertAlmostEqual(s_v10["speed_ms"], 10.0)
            u_v10 = (work_v10 / "case" / "0.orig" / "U").read_text(encoding="utf-8")
            self.assertIn("(0 0 10.000000)", u_v10)
            fs10 = pbd.flow_scales(10.0)
            self.assertAlmostEqual(fs10["q"], 0.5 * pms.RHO * 100.0, places=9)
            k_v10 = (work_v10 / "case" / "0.orig" / "k").read_text(encoding="utf-8")
            self.assertIn(f"uniform {fs10['k_in']:.6g};", k_v10)

            # 3) Function1 table log-ramp on stiff low-CFM fabric (20 CFM)
            _, d20, cw20 = pms.scale_fabric_law(20.0)
            work_ramp = root / "pb_ramp"
            args_ramp = pbd.parse_args([
                "--work-dir", str(work_ramp),
                "--seed", str(seed_p),
                "--angle", "30",
                "--fabric", f"{d20:.6g},{cw20:.6g}",
                "--iters", "3600",
                "--ramp-iters", "600",
                "--jump-relax", "0.0012",
                "--cores", "72",
                "--dry-run",
            ])
            s_ramp = pbd.run_porous_baffle(args_ramp)
            self.assertEqual(s_ramp["ramp_iters"], 600)
            p_ramp = (work_ramp / "case" / "0.orig" / "p").read_text(encoding="utf-8")
            self.assertIn("table (", p_ramp)
            self.assertIn("(600 ", p_ramp)
            self.assertIn("(1000000 ", p_ramp)

            # 4) DDES requires kOmegaSST warm-up and forbids --ramp-iters > 0
            with self.assertRaises(ValueError):
                pbd.run_porous_baffle(pbd.parse_args([
                    "--work-dir", str(root / "bad_ddes"),
                    "--seed", str(seed_p),
                    "--angle", "30",
                    "--fabric", "33.2,28.65",
                    "--mode", "ddes",
                    "--ras-model", "realizableKE",
                    "--dry-run",
                ]))
            with self.assertRaises(ValueError):
                pbd.run_porous_baffle(pbd.parse_args([
                    "--work-dir", str(root / "bad_ddes_ramp"),
                    "--seed", str(seed_p),
                    "--angle", "30",
                    "--fabric", f"{d20:.6g},{cw20:.6g}",
                    "--mode", "ddes",
                    "--ramp-iters", "100",
                    "--dry-run",
                ]))

            # 5) Zonal permeability (crown-only and rim-only) creates multi-region STL + cyclic & wall baffles
            for zone in ("crown", "rim"):
                work_z = root / f"pb_zone_{zone}"
                s_z = pbd.run_porous_baffle(pbd.parse_args([
                    "--work-dir", str(work_z),
                    "--seed", str(seed_p),
                    "--angle", "30",
                    "--fabric", "33.2,28.65",
                    "--porosity-zone", zone,
                    "--cores", "72",
                    "--dry-run",
                ]))
                self.assertEqual(s_z["canopy_mode"], "zonal")
                self.assertEqual(s_z["porosity_zone"], zone)
                self.assertTrue(s_z["multi_region"])
                self.assertGreater(s_z["porous_stl_area_m2"], 0.5)
                self.assertGreater(s_z["wall_stl_area_m2"], 0.5)
                porous_stl = (work_z / "case" / "constant" / "triSurface" / "canopy_porous.stl").read_text(encoding="ascii")
                wall_stl = (work_z / "case" / "constant" / "triSurface" / "canopy_wall.stl").read_text(encoding="ascii")
                self.assertIn("solid canopy_porous", porous_stl)
                self.assertIn("solid canopy_wall", wall_stl)
                shm_z = (work_z / "case" / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
                self.assertIn("canopyWallFaces", shm_z)
                cb_z = (work_z / "case" / "system" / "createBafflesDict").read_text(encoding="utf-8")
                self.assertIn("canopy_wall_slave", cb_z)
                cd_z = (work_z / "case" / "system" / "controlDict").read_text(encoding="utf-8")
                self.assertIn("master_wall", cd_z)
                p_z = (work_z / "case" / "0.orig" / "p").read_text(encoding="utf-8")
                self.assertIn("porousBafflePressure", p_z)
                self.assertIn("canopy_wall { type zeroGradient; }", p_z)
                u_z = (work_z / "case" / "0.orig" / "U").read_text(encoding="utf-8")
                self.assertIn("canopy_wall { type noSlip; }", u_z)

            # 6) Impermeable wall baffle + open apex vent (d_v/D0 = 0.14) and --no-cords ablation
            work_v = root / "pb_vent"
            s_v = pbd.run_porous_baffle(pbd.parse_args([
                "--work-dir", str(work_v),
                "--seed", str(seed_p),
                "--angle", "30",
                "--fabric", "0,0",
                "--vent-ratio", "0.14",
                "--no-cords",
                "--cores", "72",
                "--dry-run",
            ]))
            self.assertEqual(s_v["canopy_mode"], "impermeable")
            self.assertFalse(s_v["cords_enabled"])
            self.assertGreater(s_v["vent_ratio_actual"], 0.05)
            self.assertGreater(s_v["vent_area_fraction"], 0.005)
            self.assertFalse((work_v / "case" / "constant" / "fvOptions").exists())
            cb_v = (work_v / "case" / "system" / "createBafflesDict").read_text(encoding="utf-8")
            self.assertIn("type            wall;", cb_v)
            self.assertNotIn("type            cyclic;", cb_v)
            p_v = (work_v / "case" / "0.orig" / "p").read_text(encoding="utf-8")
            self.assertIn("canopy { type zeroGradient; }", p_v)
            self.assertNotIn("porousBafflePressure", p_v)
            dp_v = (work_v / "case" / "system" / "decomposeParDict").read_text(encoding="utf-8")
            self.assertIn("preserveBaffles", dp_v)

    def test_porous_baffle_fsi_dry_run_staging(self) -> None:
        _mesh, pos = _make_sample_canopy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seed_p = root / "seed_a30.npy"
            np.save(seed_p, pos)
            work = root / "pbfsi_case"
            _, d60, cw60 = pms.scale_fabric_law(60.0)
            args = pbf.parse_args([
                "--work-dir", str(work),
                "--seed", str(seed_p),
                "--angle", "30",
                "--fabric", f"{d60:.6g},{cw60:.6g}",
                "--mesh", "1.0",
                "--iters", "1400",
                "--passes", "14",
                "--accel", "iqn_ils",
                "--jump-relax", "0.006",
                "--ramp-iters", "300",
                "--max-step-disp", "0.08",
                "--cores", "72",
                "--dry-run",
            ])
            summary = pbf.run_porous_baffle_fsi(args)
            self.assertEqual(summary["status"], "dry_run")
            self.assertEqual(summary["mode"], "pbfsi")
            self.assertEqual(summary["passes_requested"], 14)
            self.assertEqual(summary["ramp_iters"], 300)
            self.assertTrue((work / "out" / "frames" / "pass00.npy").is_file())
            self.assertTrue((work / "out" / "fsi_summary.json").is_file())
            p0 = (work / "case" / "0.orig" / "p").read_text(encoding="utf-8")
            self.assertIn("porousBafflePressure", p0)
            self.assertIn("relax           0.006;", p0)
            self.assertIn("table (", p0)
            self.assertIn("(300 ", p0)
            self.assertTrue((work / "case" / "system" / "createBafflesDict").is_file())

    def test_unsteady_morph_fsi_ddes_staging(self) -> None:
        _mesh, pos = _make_sample_canopy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seed_p = root / "seed_a00.npy"
            np.save(seed_p, pos)
            work = root / "ufsi_ddes"
            args = umf.parse_args([
                "--work-dir", str(work),
                "--seed", str(seed_p),
                "--angle", "0",
                "--mesh", "1.0",
                "--wake", "2.0",
                "--morph-mode", "movemesh",
                "--turb", "ddes",
                "--cores", "72",
                "--dry-run",
            ])
            summary = umf.run_unsteady_morph_fsi(args)
            self.assertEqual(summary["status"], "dry_run")
            self.assertEqual(summary["turb_model"], "ddes")
            self.assertAlmostEqual(summary["wake_d0"], 2.0)
            shm = (work / "case" / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
            self.assertIn("wakeTube", shm)
            dp = (work / "case" / "system" / "decomposeParDict").read_text(encoding="utf-8")
            self.assertIn("preserveBaffles", dp)

            umf.switch_case_to_unsteady_movemesh(
                work / "case",
                seg_s=0.05, max_co=0.35, max_dt=0.001, outer=2, non_ortho=1,
                surface_stride=20, fabric=None, unsteady_fabric_relax=0.001,
                turb_model="ddes",
            )
            turb = (work / "case" / "constant" / "turbulenceProperties").read_text(encoding="utf-8")
            self.assertIn("simulationType LES;", turb)
            self.assertIn("LESModel        kOmegaSSTDDES;", turb)
            self.assertIn("delta           maxDeltaxyz;", turb)
            self.assertFalse((work / "case" / "constant" / "dynamicMeshDict").exists())


class DeepAnalysisMatrixAndArchiveTests(unittest.TestCase):
    def test_40_task_matrix_blocks_scaling_and_commands(self) -> None:
        tasks = das.build_deep_tasks()
        self.assertEqual(len(tasks), 40)
        self.assertEqual([t.index for t in tasks], list(range(40)))
        self.assertEqual(len({t.task_id for t in tasks}), 40)
        self.assertEqual(das.DEEP_ANGLES, (0, 10, 20, 30, 45, 50, 60))

        by_group = {}
        for t in tasks:
            by_group[t.group] = by_group.get(t.group, 0) + 1
        self.assertEqual(
            by_group,
            {
                "cfm": 6,
                "polar": 6,
                "verif": 4,
                "ddes": 3,
                "pbfsi": 3,
                "ufsi_ddes": 2,
                "ext_env": 9,
                "pbfsi_ext": 2,
                "geom_zone": 5,
            },
        )

        # Verify exact Rysev permeability scaling across all fabric tasks
        cfm_block = [t.target_cfm for t in tasks if t.group == "cfm"]
        self.assertEqual(cfm_block, [20.0, 30.0, 60.0, 90.0, 180.0, 400.0])
        for t in tasks:
            self.assertIn(t.angle_deg, das.DEEP_ANGLES)
            if t.canopy_model == "fabric":
                self.assertIsNotNone(t.D)
                self.assertIsNotNone(t.Cw)
                self.assertAlmostEqual(pms.cfm_of(t.D, t.Cw), t.target_cfm, places=4)
            else:
                self.assertEqual(t.target_cfm, 0.0)
                self.assertIsNone(t.D)
                self.assertIsNone(t.Cw)

        # Verify CLI commands for every task
        for t in tasks:
            cmd = das.build_deep_command(REPO, "python", t, Path("seed.npy"), Path("case_dir"), cores=72)
            if t.driver == "pb":
                self.assertTrue(any("porous_baffle_driver.py" in c for c in cmd))
                self.assertIn("--speed", cmd)
                self.assertIn("--ras-model", cmd)
                if t.task_id == "pb_cfm_p020_a30":
                    self.assertIn("--ramp-iters", cmd)
                    self.assertIn("600", cmd)
                    self.assertIn("3600", cmd)
                if t.mode == "ddes":
                    self.assertNotIn("--ramp-iters", cmd)
                if t.task_id == "pb_rke_p274_a30":
                    self.assertIn("realizableKE", cmd)
                    self.assertIn("0.45", cmd)
                if t.task_id == "pb_vel_v10_p274_a30":
                    self.assertIn("10", cmd)
                if t.task_id == "pb_vel_v06_p274_a30":
                    self.assertIn("6", cmd)
                if t.task_id == "pb_vel_v50_p274_a30":
                    self.assertIn("50", cmd)
                if t.task_id == "pb_gci_m150_a30":
                    self.assertIn("1.5", cmd)
                if t.task_id == "pb_nocords_p274_a30":
                    self.assertIn("--no-cords", cmd)
                else:
                    self.assertNotIn("--no-cords", cmd)
                if t.task_id == "ddes_imp_a00":
                    self.assertIn("0,0", cmd)
                    self.assertIn("ddes", cmd)
                if t.task_id == "pb_zone_crown_p274_a30":
                    self.assertIn("--porosity-zone", cmd)
                    self.assertIn("crown", cmd)
                if t.task_id == "pb_zone_rim_p274_a30":
                    self.assertIn("--porosity-zone", cmd)
                    self.assertIn("rim", cmd)
                if t.task_id == "pb_vent_014_a30":
                    self.assertIn("--vent-ratio", cmd)
                    self.assertIn("0.14", cmd)
                    self.assertIn("0,0", cmd)
            elif t.driver == "pbfsi":
                self.assertTrue(any("porous_baffle_fsi.py" in c for c in cmd))
                self.assertIn("--passes", cmd)
                self.assertIn("--max-step-disp", cmd)
                if t.task_id == "pbfsi_p060_a30":
                    self.assertIn("--ramp-iters", cmd)
                    self.assertIn("300", cmd)
            else:
                self.assertTrue(any("unsteady_morph_fsi.py" in c for c in cmd))
                self.assertIn("--morph-mode", cmd)
                self.assertIn("movemesh", cmd)
                self.assertIn("--turb", cmd)
                self.assertIn("ddes", cmd)

    def _populate_dummy_deep(self, repo: Path, job_id: str, extra_bytes: int = 0) -> Path:
        study_root = repo / "run" / das.STUDY_DIR_NAME / job_id
        for tid, grp, drv in (
            ("pb_cfm_p030_a30", "cfm", "pb"),
            ("pb_cfm_p020_a30", "cfm", "pb"),
            ("pb_zone_crown_p274_a30", "geom_zone", "pb"),
            ("pbfsi_p274_a30", "pbfsi", "pbfsi"),
            ("ufsi_ddes_imp_a00", "ufsi_ddes", "ufsi2"),
        ):
            cdir = study_root / "cases" / tid
            (cdir / "out").mkdir(parents=True)
            (cdir / "case" / "processor0").mkdir(parents=True)
            (cdir / "case" / "constant" / "polyMesh").mkdir(parents=True)
            (cdir / "case" / "dynamicCode").mkdir(parents=True)
            (cdir / "case" / "0.orig").mkdir(parents=True)
            (cdir / "case" / "system").mkdir(parents=True)
            sp = cdir / "case" / "postProcessing" / "surfacePressure" / "2400"
            sp.mkdir(parents=True)
            (sp / "master.vtp").write_text("<VTKFile/>", encoding="utf-8")
            (sp / "slave.vtp").write_text("<VTKFile/>", encoding="utf-8")
            if tid == "pb_zone_crown_p274_a30":
                (sp / "master_wall.vtp").write_text("<VTKFile/>", encoding="utf-8")
                (sp / "slave_wall.vtp").write_text("<VTKFile/>", encoding="utf-8")
            (cdir / "task_meta.json").write_text(
                json.dumps({"status": "ok", "rc": 0, "group": grp, "driver": drv}), encoding="utf-8"
            )
            (cdir / "case" / "system" / "fvSchemes").write_text("gradSchemes {}\n", encoding="utf-8")
            (cdir / "case" / "processor0" / "big.dat").write_bytes(b"X" * 4096)
            (cdir / "case" / "constant" / "polyMesh" / "points").write_bytes(b"Y" * 4096)
            (cdir / "case" / "0.orig" / "p").write_text("p0", encoding="utf-8")
            (cdir / "canopy.stl").write_text("solid canopy\nendsolid canopy\n", encoding="utf-8")

        # Populate representative outputs for all 3 drivers
        (study_root / "cases" / "pb_cfm_p030_a30" / "out" / "porous_baffle_summary.json").write_text(
            json.dumps({"status": "ok", "cells": 980000, "cx_total": 0.62, "cy_total": 0.25, "mz_total": 0.04, "mean_Un_ms": 0.6, "flux_m3s": 3.1}),
            encoding="utf-8",
        )
        (study_root / "cases" / "pb_cfm_p030_a30" / "out" / "porosity_zones.json").write_text(
            json.dumps({"summary": {"mz_windward_rim": 0.05}, "bands": [{"side": "windward", "tau_min": 0.0, "tau_max": 0.2, "dmz": 0.01}]}),
            encoding="utf-8",
        )
        fvtp = study_root / "cases" / "pbfsi_p274_a30" / "out" / "final_vtp"
        fvtp.mkdir(parents=True)
        (fvtp / "master.vtp").write_text("<VTKFile/>", encoding="utf-8")
        (fvtp / "slave.vtp").write_text("<VTKFile/>", encoding="utf-8")
        (study_root / "cases" / "pbfsi_p274_a30" / "out" / "fsi_summary.json").write_text(
            json.dumps({"status": "ok", "cells": 506000, "passes_completed": 10, "converged": True, "cx_total": 0.55, "cy_total": 0.20, "mz_total": -0.06, "mean_Un_ms": 3.9, "final_dp_d0": 0.64, "final_gap_mean_mm": 1.1, "max_cum_disp_mm": 185.0}),
            encoding="utf-8",
        )
        (study_root / "cases" / "pbfsi_p274_a30" / "out" / "fsi_history.json").write_text(
            json.dumps([{"pass": 1, "cx_total": 0.56, "mz_total": -0.08, "dp_d0": 0.67, "gap_mean_mm": 12.0, "step_max_disp_mm": 55.0, "cum_max_disp_mm": 55.0, "omega_eff": 0.5, "checkmesh_ok": True}]),
            encoding="utf-8",
        )
        (study_root / "cases" / "ufsi_ddes_imp_a00" / "out" / "ufsi_summary.json").write_text(
            json.dumps({"status": "ok", "segments_completed": 40, "last_time_s": 2.0, "max_cum_disp_mm": 18.5, "max_observed_skewness": 4.4, "second_half_cx_mean": 0.66, "second_half_mz_mean": 0.0, "second_half_dp_d0_mean": 0.67, "second_half_dp_d0_std": 0.004, "second_half_dp_freq_hz": 2.5, "second_half_dp_strouhal": 0.23}),
            encoding="utf-8",
        )
        (study_root / "cases" / "ufsi_ddes_imp_a00" / "out" / "ufsi_history.json").write_text(
            json.dumps([{"seg": 1, "t_end": 0.05, "cx_total": 0.66, "mz_total": 0.0, "dp_d0": 0.67, "cum_max_disp_mm": 3.1, "max_non_ortho": 64.0, "max_skewness": 4.2, "checkmesh_ok": True}]),
            encoding="utf-8",
        )
        (repo / f"por_deep-{job_id}_0.out").write_text("ok log\n", encoding="utf-8")
        if extra_bytes > 0:
            rng = np.random.default_rng(123)
            (study_root / "cases" / "pb_cfm_p030_a30" / "out" / "blob.dat").write_bytes(
                rng.integers(0, 256, size=extra_bytes, dtype=np.uint8).tobytes()
            )
        return study_root

    def test_34mb_limits_pruning_locking_and_multipart_sha256(self) -> None:
        # Verify empirically confirmed 35 MB mail ceiling (34.5 MB single / 34.0 MB parts)
        self.assertEqual(das.DEFAULT_LIMIT_BYTES, 34_500_000)
        self.assertEqual(das.DEFAULT_PART_BYTES, 34_000_000)
        self.assertLess(das.DEFAULT_LIMIT_BYTES, 35_000_000)
        self.assertLessEqual(das.DEFAULT_PART_BYTES, das.DEFAULT_LIMIT_BYTES)

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            job_id = "99301"
            study_root = self._populate_dummy_deep(repo, job_id)
            zips = das.build_deep_archive(repo, study_root, job_id, f"deep_analysis_{job_id}")
            self.assertEqual(len(zips), 1)
            with zipfile.ZipFile(zips[0], "r") as zf:
                inner_name = f"deep_analysis_{job_id}_data.tar.gz"
                self.assertEqual(set(zf.namelist()), {inner_name, "SHA256SUMS.txt"})
                inner_bytes = zf.read(inner_name)
                self.assertEqual(zf.read("SHA256SUMS.txt").decode("utf-8").split()[0], hashlib.sha256(inner_bytes).hexdigest())
                inner_p = Path(td) / inner_name
                inner_p.write_bytes(inner_bytes)
                with tarfile.open(inner_p, "r:gz") as tf:
                    members = set(tf.getnames())
            # Whitelisted VTPs kept (pb_cfm_p030_a30, pb_zone_crown_p274_a30 master+wall, pbfsi_p274_a30 final_vtp)
            self.assertTrue(any("pb_cfm_p030_a30" in m and m.endswith("master.vtp") for m in members))
            self.assertTrue(any("pb_zone_crown_p274_a30" in m and m.endswith("master_wall.vtp") for m in members))
            self.assertTrue(any("pbfsi_p274_a30" in m and "final_vtp/master.vtp" in m for m in members))
            self.assertFalse(any("pb_cfm_p020_a30" in m and m.endswith("master.vtp") for m in members))
            self.assertFalse(any("ufsi_ddes_imp_a00" in m and m.endswith("master.vtp") for m in members))
            # Heavy artifacts excluded
            self.assertFalse(any("processor0" in m for m in members))
            self.assertFalse(any("polyMesh" in m for m in members))
            self.assertFalse(any("0.orig" in m for m in members))
            self.assertFalse(any(m.endswith(".stl") for m in members))
            # All 4 aggregated CSVs present
            self.assertTrue(any(m.endswith("deep_analysis_summary.csv") for m in members))
            self.assertTrue(any(m.endswith("deep_analysis_zones_summary.csv") for m in members))
            self.assertTrue(any(m.endswith("deep_analysis_pbfsi_passes.csv") for m in members))
            self.assertTrue(any(m.endswith("deep_analysis_ufsi_segments.csv") for m in members))

        # Concurrent locking test: exactly 1 archive build across 4 simultaneous finishers
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            job_id = "99302"
            study_root = self._populate_dummy_deep(repo, job_id)
            results: list[list[Path] | None] = []
            lock = threading.Lock()

            def worker(tid: int) -> None:
                res = das.finalize_deep_and_maybe_pack(
                    repo, study_root, job_id, tid, 4,
                    {"task_id": tid, "label": f"t{tid}", "group": "cfm", "mode": "rans", "status": "ok", "rc": 0},
                )
                with lock:
                    results.append(res)

            with mock.patch.object(pms, "other_active_array_tasks", return_value=None):
                threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join()
            self.assertEqual(len([r for r in results if r is not None]), 1)

        # Multipart SHA-256 split & exact reassembly
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            job_id = "99303"
            study_root = self._populate_dummy_deep(repo, job_id, extra_bytes=210_000)
            zips = das.build_deep_archive(
                repo, study_root, job_id, f"deep_analysis_{job_id}",
                limit_bytes=80_000, part_bytes=70_000,
            )
            self.assertGreaterEqual(len(zips), 3)
            reassembled = bytearray()
            full_sha = None
            for idx, zp in enumerate(zips, start=1):
                with zipfile.ZipFile(zp, "r") as zf:
                    pname = f"deep_analysis_{job_id}_data.tar.gz.part{idx:03d}"
                    sname = f"SHA256SUMS_deep_analysis_{job_id}_part{idx:03d}.txt"
                    self.assertEqual(set(zf.namelist()), {pname, sname})
                    pbytes = zf.read(pname)
                    stxt = zf.read(sname).decode("utf-8").splitlines()
                    self.assertEqual(stxt[0].split()[0], hashlib.sha256(pbytes).hexdigest())
                    m = re.search(r":\s+([0-9a-f]{64})\s+", stxt[1])
                    self.assertIsNotNone(m)
                    full_sha = m.group(1)
                    reassembled.extend(pbytes)
            self.assertEqual(hashlib.sha256(bytes(reassembled)).hexdigest(), full_sha)

    def test_slurm_script_governance(self) -> None:
        slurm_path = REPO / "cluster" / "deep_analysis_study.slurm"
        raw = slurm_path.read_bytes()
        self.assertNotIn(b"\r\n", raw, "Slurm script must use UNIX LF")
        txt = raw.decode("utf-8")
        self.assertIn("#SBATCH -p compute1", txt)
        self.assertIn("#SBATCH -N 1", txt)
        self.assertIn("#SBATCH -n 72", txt)
        self.assertIn("#SBATCH --array=0-39%3", txt)
        self.assertIn("#SBATCH -t 2-00:00:00", txt)
        self.assertIn("#SBATCH --signal=B:TERM@300", txt)
        code_only = "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith("#"))
        self.assertNotIn("--mem", txt)
        self.assertNotIn("git pull", code_only)
        self.assertNotIn("chmod +x", code_only)
        self.assertNotIn("sbatch", code_only)
        for req in (
            "coupled/porous_baffle_driver.py",
            "coupled/porous_baffle_fsi.py",
            "coupled/unsteady_morph_fsi.py",
            "coupled/deep_analysis_study.py",
        ):
            self.assertIn(req, txt)


if __name__ == "__main__":
    unittest.main()
