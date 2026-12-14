from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
COUPLED = REPO / "coupled"
if str(COUPLED) not in sys.path:
    sys.path.insert(0, str(COUPLED))

import canopy_features as cf  # noqa: E402
import nosarev_diagnostics_study as nds  # noqa: E402
import porosity_moment_study as pms  # noqa: E402


def _make_dummy_canopy_positions(angle_deg: float = 30.0) -> np.ndarray:
    """Create a realistic 1250-node inflated-like closed canopy at angle_deg."""
    from nos6_geometry import closed_circular
    from parafoil.inflation.constraints import MeanAxisConstraint

    D0 = (24.0 / np.pi) ** 0.5
    mesh = closed_circular(D0, D0, gores=96, rings=12, line_stride=4, shear_ratio=0.02)
    # Build simple axisymmetric dome positions along +z
    pos = np.zeros_like(mesh.position)
    for ring in range(13):
        frac = (ring + 1) / 13.0
        r = 0.90 * np.sin(0.5 * np.pi * frac)
        s = 3.38 - 0.73 * (1.0 - np.cos(0.5 * np.pi * frac))
        for g in range(96):
            phi = 2.0 * np.pi * g / 96.0
            r_g = r * (0.94 if (ring == 12 and g % 4 == 0) else 1.0)
            s_g = s - (0.03 if (ring == 12 and g % 4 == 0) else 0.0)
            pos[ring * 96 + g] = [r_g * np.cos(phi), r_g * np.sin(phi), s_g]
    pos[1248] = [0.0, 0.0, 0.0]
    pos[1249] = [0.0, 0.0, 3.39]
    mesh.position = pos
    rot = MeanAxisConstraint(mesh, angle_deg).align_initial(pos)
    return rot - rot[mesh.confluence[0]]


class TestNosarevDiagnosticsStudy(unittest.TestCase):
    def test_matrix_structure_and_8_tasks(self) -> None:
        tasks = nds.build_diag_tasks()
        self.assertEqual(len(tasks), 8)
        self.assertEqual([t.index for t in tasks], list(range(8)))
        ids = [t.task_id for t in tasks]
        self.assertEqual(ids[0], "base_p274_a30")
        self.assertEqual(ids[-1], "combined_rig")
        self.assertTrue(all(t.angle_deg == 30 for t in tasks))
        self.assertTrue(all(t.D == 33.2 and t.Cw == 28.65 for t in tasks))
        # Combined rig turns on ribs, rim, pole ring, sting, and fabric_tan
        comb = tasks[-1]
        self.assertGreater(comb.ribs_mm, 0.0)
        self.assertGreater(comb.rim_band_mm, 0.0)
        self.assertGreater(comb.pole_ring_mm, 0.0)
        self.assertGreater(comb.sting_mm, 0.0)
        self.assertGreater(comb.fabric_tan, 0.0)

    def test_canopy_frame_and_sting_stl_clearance(self) -> None:
        pos = _make_dummy_canopy_positions(30.0)
        frame = cf.compute_canopy_frame(pos)
        ea = np.asarray(frame["e_axis"])
        tilt = float(np.degrees(np.arctan2(ea[0], ea[2])))
        self.assertAlmostEqual(tilt, 30.0, places=3)
        self.assertEqual(frame["n_ribs"], 24)
        self.assertGreater(frame["s_pole"], frame["s_rim_mean"])

        with tempfile.TemporaryDirectory() as td:
            stl_path = Path(td) / "sting.stl"
            info = cf.write_sting_stl(stl_path, frame, diameter_m=0.055)
            txt = stl_path.read_text(encoding="utf-8")
            self.assertTrue(txt.startswith("solid sting\n"))
            self.assertTrue(txt.strip().endswith("endsolid sting"))
            self.assertEqual(info["triangles"], 2 * 4 * cf.STING_SEGMENTS)
            self.assertAlmostEqual(info["diameter_mm"], 55.0, places=2)
            # Front tube starts at 0.25 m and leaves pole gap around s_pole
            self.assertAlmostEqual(info["s_front"][0], cf.STING_S_START_M, places=4)
            self.assertLess(info["s_front"][1], frame["s_pole"] - 0.03)
            self.assertGreater(info["s_rear"][0], frame["s_pole"] + 0.03)

            # Verify every cord midpoint stays well outside the Ø55 mm sting cylinder
            from nos6_geometry import closed_circular
            D0 = (24.0 / np.pi) ** 0.5
            mesh = closed_circular(D0, D0, gores=96, rings=12, line_stride=4, shear_ratio=0.02)
            conf = pos[mesh.confluence[0]]
            for a, b in mesh.rods[mesh.line_rods]:
                p_a, p_b = pos[int(a)], pos[int(b)]
                for i in range(64):
                    pt = p_a + ((i + 0.5) / 64.0) * (p_b - p_a)
                    rel = pt - conf
                    s = float(rel @ ea)
                    if cf.STING_S_START_M - 0.01 <= s <= info["s_front"][1] + 0.01:
                        r = float(np.linalg.norm(rel - s * ea))
                        self.assertGreater(r, 0.055, msg=f"Cord sample too close to sting: s={s:.3f}, r={r:.4f}")

    def test_inject_mask_into_fabric_u(self) -> None:
        pos = _make_dummy_canopy_positions(30.0)
        frame = cf.compute_canopy_frame(pos)
        base_code = (COUPLED / "fabricU.txt").read_text(encoding="utf-8")
        fake_fu = (
            "canopy\n{\n" + base_code + "\n}\n"
            "canopy_slave\n{\n" + base_code + "\n}\n"
        )
        patched = cf.inject_mask_into_fabric_u(
            fake_fu, frame=frame, ribs_m=0.025, rim_band_m=0.050, rim_tau_min=None, pole_ring_m=0.120
        )
        self.assertEqual(patched.count("static scalarField openFrac;"), 2)
        self.assertEqual(patched.count("target *= openFrac[i];"), 2)
        self.assertNotIn("std::fmod", patched)
        self.assertNotIn("Foam::hypot", patched)
        self.assertNotIn("Foam::floor", patched)
        self.assertIn("openFracLogged", patched)
        self.assertIn("returnReduce(localBlockedArea", patched)
        self.assertIn("canopyFeatures: blockedArea", patched)

    def test_cs_py_compiles_all_8_tasks_cleanly(self) -> None:
        """Verify cs.py executes patch chain, generates fabric_u, and compiles coupled.py AST for every task."""
        cs_text = (COUPLED / "cs.py").read_text(encoding="utf-8")
        marker = 'sys.argv[0] = str(HERE / "coupled.py")'
        prefix = cs_text[: cs_text.index(marker)]

        pos = _make_dummy_canopy_positions(30.0)
        with tempfile.TemporaryDirectory() as td:
            seed = Path(td) / "seed_a30.npy"
            np.save(seed, pos)
            for task in nds.build_diag_tasks():
                cmd = nds.build_diag_cs_command(REPO, sys.executable, task, seed, iters=2400)
                cs_argv = cmd[cmd.index(str(COUPLED / "cs.py")) :]
                ns: dict[str, object] = {"__name__": "__main__", "__file__": str(COUPLED / "cs.py")}
                old_argv = sys.argv
                try:
                    sys.argv = cs_argv
                    exec(compile(prefix, str(COUPLED / "cs.py"), "exec"), ns)
                finally:
                    sys.argv = old_argv
                src = str(ns["src"])
                compile(src, f"patched_coupled_{task.task_id}.py", "exec")
                fu = ns["fabric_u"]()  # type: ignore[operator]
                self.assertIn("codedFixedValue", fu)
                if task.ribs_mm > 0 or task.rim_band_mm > 0 or task.pole_ring_mm > 0:
                    self.assertIn("static scalarField openFrac;", fu)
                else:
                    self.assertNotIn("static scalarField openFrac;", fu)
                if task.sting_mm > 0:
                    self.assertIn("sting.stl", src)
                    self.assertIn("_cf_write_sting_stl", src)
                    self.assertIn("sting {{ type noSlip; }}", src)
                else:
                    self.assertNotIn("sting.stl", src)

    def test_canopy_features_rejects_mask_without_fabric(self) -> None:
        pos = _make_dummy_canopy_positions(30.0)
        with tempfile.TemporaryDirectory() as td:
            seed = Path(td) / "seed_a30.npy"
            np.save(seed, pos)
            res = subprocess.run(
                [
                    sys.executable, str(COUPLED / "cs.py"),
                    pms.NAME, "0", "0", "2400", "1", str(seed),
                    "--patch=nos6,cords,validation_flags,canopy_features",
                    "--угол=30", "--cord-mm=3.2", "--fixed-shape", "--ribs-mm=25",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("require --fabric", res.stderr + res.stdout)

    def test_parse_features_log_and_collect_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sroot = Path(td) / "run" / "nosarev_diagnostics" / "9999"
            log_p = Path(td) / "log.simpleFoam"
            log_p.write_text(
                "canopyFeatures: blockedArea 0.7421 / totalArea 5.7410 (12.9263%) fullyBlockedFaces 1120\n",
                encoding="utf-8",
            )
            parsed = nds.parse_features_log(log_p)
            self.assertAlmostEqual(parsed["blocked_area_m2"], 0.7421, places=4)
            self.assertAlmostEqual(parsed["blocked_area_pct"], 12.9263, places=4)
            self.assertEqual(parsed["fully_blocked_faces"], 1120)

            for tid, cx, cy, mz, pct in (
                ("base_p274_a30", 0.5594, 0.2134, -0.0885, 0.0),
                ("ribs_25mm", 0.5680, 0.2300, -0.0700, 11.2),
            ):
                cdir = sroot / "cases" / tid
                (cdir / "out").mkdir(parents=True, exist_ok=True)
                (cdir / "task_meta.json").write_text(
                    json.dumps({"status": "ok", "rc": 0, "blocked_area_pct": pct, "fabric_mean_Un_ms": 3.4}),
                    encoding="utf-8",
                )
                (cdir / "out" / f"{pms.NAME}.json").write_text(
                    json.dumps([{"pass": 1, "cells": 981095, "cx": cx, "cy": cy, "mz": mz}]),
                    encoding="utf-8",
                )
                (cdir / "out" / "porosity_zones.json").write_text(
                    json.dumps({"summary": {"mz_windward_rim": 0.04, "cp_out_windward_rim": 0.1}, "bands": []}),
                    encoding="utf-8",
                )

            summary = nds.collect_diag_study(sroot)
            self.assertEqual(summary["n_ok"], 2)
            ribs_row = next(r for r in summary["cases"] if r["task_id"] == "ribs_25mm")
            self.assertAlmostEqual(ribs_row["delta_cx_vs_base"], 0.0086, places=4)
            self.assertAlmostEqual(ribs_row["delta_mz_vs_base"], 0.0185, places=4)
            self.assertTrue((sroot / "nosarev_diagnostics_summary.md").is_file())

    def test_archive_build_and_multipart_reassembly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo_t = Path(td)
            sroot = repo_t / "run" / "nosarev_diagnostics" / "8888"
            cdir = sroot / "cases" / "base_p274_a30"
            (cdir / "out").mkdir(parents=True, exist_ok=True)
            (cdir / "case" / "system").mkdir(parents=True, exist_ok=True)
            (cdir / "case" / "log.simpleFoam").write_bytes(os.urandom(120_000))
            (cdir / "case" / "system" / "controlDict").write_text("endTime 2400;\n", encoding="utf-8")
            (cdir / "task_meta.json").write_text(json.dumps({"status": "ok", "rc": 0}), encoding="utf-8")
            (cdir / "out" / f"{pms.NAME}.json").write_text(
                json.dumps([{"pass": 1, "cells": 981095, "cx": 0.56, "cy": 0.21, "mz": -0.088}]),
                encoding="utf-8",
            )
            (sroot / ".state").mkdir(parents=True, exist_ok=True)
            (sroot / ".state" / "task_000.done").write_text(
                json.dumps({"task_id": 0, "label": "base_p274_a30", "status": "ok", "rc": 0}),
                encoding="utf-8",
            )

            zips = nds.build_diag_archive(repo_t, sroot, "8888", "nosarev_diag_8888", limit_bytes=50_000, part_bytes=40_000)
            self.assertGreaterEqual(len(zips), 2)
            reassembled = bytearray()
            for zp in zips:
                with zipfile.ZipFile(zp, "r") as zf:
                    names = zf.namelist()
                    part_n = next(n for n in names if ".part" in n)
                    sum_n = next(n for n in names if n.startswith("SHA256SUMS"))
                    data = zf.read(part_n)
                    sums = zf.read(sum_n).decode("utf-8").splitlines()[0].split()[0]
                    self.assertEqual(hashlib.sha256(data).hexdigest(), sums)
                    reassembled.extend(data)
            tar_p = repo_t / "check.tar.gz"
            tar_p.write_bytes(bytes(reassembled))
            with tarfile.open(tar_p, "r:gz") as tf:
                mnames = tf.getnames()
                self.assertIn("CHAIN_STATUS_nosarev_diag_8888.txt", mnames)

    def test_slurm_script_governance(self) -> None:
        sl = (REPO / "cluster" / "nosarev_diagnostics_study.slurm").read_text(encoding="utf-8")
        self.assertNotIn("\r\n", sl)
        self.assertIn("#SBATCH -p compute1", sl)
        self.assertIn("#SBATCH -N 1", sl)
        self.assertIn("#SBATCH -n 72", sl)
        self.assertIn("#SBATCH --array=0-7%3", sl)
        self.assertIn("#SBATCH --signal=B:TERM@300", sl)
        sbatch_lines = "\n".join(ln for ln in sl.splitlines() if ln.lstrip().startswith("#SBATCH"))
        self.assertNotIn("--mem=", sbatch_lines)
        active_lines = "\n".join(ln for ln in sl.splitlines() if not ln.lstrip().startswith("#"))
        self.assertNotIn("git pull", active_lines)
        self.assertNotIn("chmod +x", active_lines)


if __name__ == "__main__":
    unittest.main()
