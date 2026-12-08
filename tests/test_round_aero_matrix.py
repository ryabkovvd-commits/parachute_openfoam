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


if __name__ == "__main__":
    unittest.main()
