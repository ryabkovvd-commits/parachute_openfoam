"""Unit checks for the 3-wave 6-DOF aerodynamic cluster campaign scripts."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster"))
import patch_fixed_urans_nonorth as pfn  # noqa: E402
import round_aero_matrix as ram  # noqa: E402
import round_aero_runner as rar  # noqa: E402


class TestRoundAeroMatrix(unittest.TestCase):
    def test_unique_cases_and_valid_patches(self) -> None:
        waves = ram.build_all_cases()
        self.assertEqual(len(waves["wave1b"]), 6)
        self.assertEqual(len(waves["wave2"]), 20)
        self.assertEqual(len(waves["wave3"]), 10)
        self.assertEqual(len(waves["wave3c"]), 2)
        seen = set()
        for w in ("wave1b", "wave2a", "wave2b", "wave3a", "wave3b", "wave3c"):
            for c in waves[w]:
                self.assertNotIn(c.case_id, seen)
                seen.add(c.case_id)
                argv = c.build_argv(sys.executable, ROOT, enable_mesh_gate=True)
                p_arg = next(a for a in argv if a.startswith("--patch=")).split("=", 1)[1]
                for pname in p_arg.split(","):
                    self.assertTrue((ROOT / "coupled" / f"{pname}.py").is_file(), pname)
                ids = c.line_ids()
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(all(1 <= i <= 24 for i in ids))
        self.assertEqual(len(seen), 38)

    def test_patch_nonorth(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            (tp / "system").mkdir()
            (tp / "system" / "fvSolution").write_text(
                "PIMPLE { nOuterCorrectors 2; nCorrectors 2; nNonOrthogonalCorrectors 0; }\n",
                encoding="utf-8",
            )
            pfn.patch_nonorth(tp, 1)
            self.assertIn("nNonOrthogonalCorrectors 1;", (tp / "system" / "fvSolution").read_text(encoding="utf-8"))

    def test_single_sbatch_suites_and_autopack(self) -> None:
        import hashlib, tarfile, zipfile
        s6 = rar.build_suite("6dof")
        sf = rar.build_suite("full")
        self.assertEqual(len(s6), 42)
        self.assertEqual(len(sf), 54)
        self.assertEqual(len({s.label for s in s6}), 42)
        self.assertEqual(len({s.label for s in sf}), 54)
        # Neutral 45 & 50 must not duplicate wall_refine_m15 inside full suite
        full_labels = {s.label for s in sf}
        self.assertNotIn("w1b_a45_neutral_000", full_labels)
        self.assertNotIn("w1b_a50_neutral_000", full_labels)
        self.assertIn("w1b_a45_front6_200", full_labels)
        self.assertIn("w3a_a30_v15_neutral", full_labels)
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            cdir = repo / "run/round_aero/6dof_7777/wave2a/w2a_a10_neutral_000"
            (cdir / "out").mkdir(parents=True)
            (cdir / "processor0/100").mkdir(parents=True)
            (cdir / "constant/polyMesh").mkdir(parents=True)
            (cdir / "out/nos6_held.json").write_text('[{"Cx":1.1}]', encoding="utf-8")
            (cdir / "out/nos6_held.НЕСОШЁЛСЯ").write_text("x", encoding="utf-8")
            (cdir / "driver.log").write_text("ok\n", encoding="utf-8")
            (cdir / "processor0/100/U").write_text("heavy", encoding="utf-8")
            (cdir / "constant/polyMesh/points").write_text("heavy", encoding="utf-8")
            (cdir / "canopy.stl").write_text("heavy", encoding="utf-8")
            (repo / "raero_all-7777_0.out").write_text("stdout", encoding="utf-8")
            # Task 0 of 2 -> must NOT pack yet
            p0 = rar.maybe_finalize_and_pack(
                repo=repo, suite="6dof", job_id="7777", tag="t7777",
                task_record={"task_id": 0, "label": "a", "status": "ok", "rc": 0, "elapsed_s": 1.0, "host": "h", "cores": 72},
                expected_tasks=2, grid_angle="a30", python_exe=sys.executable,
                limit_bytes=32_000_000, part_bytes=31_000_000, include_vtp=False, pack_every_task=False,
            )
            self.assertFalse(p0)
            # Task 1 of 2 -> MUST pack automatically
            p1 = rar.maybe_finalize_and_pack(
                repo=repo, suite="6dof", job_id="7777", tag="t7777",
                task_record={"task_id": 1, "label": "b", "status": "ok", "rc": 0, "elapsed_s": 2.0, "host": "h", "cores": 72},
                expected_tasks=2, grid_angle="a30", python_exe=sys.executable,
                limit_bytes=32_000_000, part_bytes=31_000_000, include_vtp=False, pack_every_task=False,
            )
            self.assertTrue(p1)
            zp = repo / "transfer_t7777/t7777_mail.zip"
            self.assertTrue(zp.is_file())
            with zipfile.ZipFile(zp) as zf:
                self.assertEqual(sorted(zf.namelist()), ["SHA256SUMS.txt", "t7777_data.tar.gz"])
                exp, fn = zf.read("SHA256SUMS.txt").decode("utf-8").strip().split()
                data = zf.read(fn)
                self.assertEqual(hashlib.sha256(data).hexdigest(), exp)
                tpath = repo / fn
                tpath.write_bytes(data)
            with tarfile.open(tpath, "r:gz") as tf:
                names = set(tf.getnames())
            self.assertIn("run/round_aero/6dof_7777/wave2a/w2a_a10_neutral_000/out/nos6_held.json", names)
            self.assertIn("run/round_aero/6dof_7777/wave2a/w2a_a10_neutral_000/out/nos6_held.НЕСОШЁЛСЯ", names)
            self.assertIn("raero_all-7777_0.out", names)
            self.assertIn("CHAIN_STATUS_t7777.txt", names)
            for bad in ("processor0", "polyMesh", "canopy.stl"):
                self.assertFalse(any(bad in n for n in names), bad)


if __name__ == "__main__":
    unittest.main()
