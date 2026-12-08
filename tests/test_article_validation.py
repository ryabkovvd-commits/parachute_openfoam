"""Unit tests for additive article validation modules, Slurm scripts, and packager."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
COUPLED = REPO / "coupled"
if str(COUPLED) not in sys.path:
    sys.path.insert(0, str(COUPLED))

import article_validation as av
from nos6_geometry import closed_circular
import validation_flags as vf


def _compile_cs_source(argv: list[str]) -> tuple[str, list[str]]:
    """Run cs.py's source-patching stage up to exec(coupled.py) without executing OpenFOAM."""
    cs_text = (COUPLED / "cs.py").read_text(encoding="utf-8")
    cut = 'sys.argv[0] = str(HERE / "coupled.py")'
    assert cut in cs_text, "Anchor missing in cs.py"
    prefix = cs_text.split(cut, 1)[0]
    ns = {"__name__": "__main__", "__file__": str(COUPLED / "cs.py")}
    old_argv = sys.argv[:]
    try:
        sys.argv = [str(COUPLED / "cs.py"), *argv]
        exec(compile(prefix, str(COUPLED / "cs.py"), "exec"), ns)
    finally:
        sys.argv = old_argv
    # Ensure patched coupled.py source is syntactically valid Python
    compile(ns["src"], "coupled_patched.py", "exec")
    return ns["src"], ns["MODE"]


def _make_synthetic_case(root: Path, angle: float = 30.0) -> Path:
    d0 = math.sqrt(24.0 / math.pi)
    mesh = closed_circular(d0, d0, gores=96, rings=12, line_stride=4, shear_ratio=0.02)
    pos = mesh.position.copy()
    # Slight dome lift along +Z so mean axis is well-defined and confluence stays at origin
    r_xy = np.linalg.norm(pos[:, :2], axis=1)
    canopy = int(mesh.confluence[0])
    pos[:canopy, 2] = d0 + 0.35 * np.maximum(0.0, 1.0 - (r_xy[:canopy] / (0.5 * d0)) ** 2)
    pos[canopy] = np.array([0.0, 0.0, 0.0])
    pos[-1] = np.array([0.0, 0.0, d0 + 0.36])

    case_dir = root / f"a{int(angle):02d}"
    (case_dir / "out").mkdir(parents=True)
    pass_dir = case_dir / "fields/nos6_held/pass06"
    pass_dir.mkdir(parents=True)
    np.save(pass_dir / "input_shape.npy", pos)
    row = {
        "pass": 6,
        "hold": angle,
        "D0": d0,
        "S0": 6.0,
        "lines": d0,
        "gores": 96,
        "rings": 12,
        "stride": 4,
        "shear": 0.02,
        "V": 30.0,
        "rho": 1.225,
        "nu": 1.46e-5,
        "cx": 0.61,
        "cy": 0.39,
        "mz": 0.0318,
        "canopy_model": "wall",
        "coordinate_frame": "native",
    }
    (case_dir / "out/nos6_held.json").write_text(json.dumps([row]), encoding="utf-8")
    return case_dir


class ValidationFlagsTests(unittest.TestCase):
    def test_turbulence_viscosity_ratio_matches_article(self):
        k, w, _, r_base = vf.turbulence_viscosity_ratio(30.0, 0.01, 1.24, 1.46e-5)
        self.assertAlmostEqual(k, 0.135, places=6)
        self.assertAlmostEqual(w, 0.540986, places=4)
        self.assertAlmostEqual(r_base, 17092.1, delta=5.0)

        _, _, _, r100 = vf.turbulence_viscosity_ratio(30.0, 0.01, 0.0073, 1.46e-5)
        self.assertTrue(95.0 < r100 < 105.0, r100)

        _, _, _, r10 = vf.turbulence_viscosity_ratio(30.0, 0.01, 0.00073, 1.46e-5)
        self.assertTrue(9.5 < r10 < 10.6, r10)

    def test_cs_patch_steady_all_flags(self):
        patched, mode = _compile_cs_source([
            "nos6_held", "0", "0", "4000", "12",
            "--patch=nos6,cords,validation_flags",
            "--cord-mm=3.2", "--cord-cd=1.2",
            "--угол=45", "--полотнищ=96", "--колец=12", "--шаг=4", "--сдвиг=0.02",
            "--mesh=1.5", "--relax=0.5", "--non-ortho=2", "--tight-linear",
            "--mz-tol=0.001", "--mz-rel-tol=0.02",
            "--turbulence-length=0.0073", "--write-yplus", "--write-checkmesh",
            "--V=30", "--nu=1.46e-5",
        ])
        self.assertIn('relaxationFactors { equations { ".*" 0.5; } }', patched)
        self.assertIn("SIMPLE { nNonOrthogonalCorrectors 2; consistent yes; }", patched)
        self.assertIn("p { solver GAMG; tolerance 1e-6; relTol 0; smoother GaussSeidel; }", patched)
        self.assertIn("tolerance 1e-8; relTol 0; }", patched)
        self.assertIn("type yPlus;  libs (fieldFunctionObjects);", patched)
        self.assertIn("checkMesh -allTopology -allGeometry", patched)
        self.assertIn('row["mz_change"]', patched)
        self.assertIn('row["turbulence_viscosity_ratio_in"]', patched)
        self.assertIn("row['mz_change'] < 0.001", patched)
        self.assertIn("row['mz_rel_change'] < 0.02", patched)
        self.assertTrue(any("nu_t,in/nu" in m for m in mode))

    def test_cs_patch_urans_non_ortho(self):
        patched, _ = _compile_cs_source([
            "nos6_held", "0", "0", "100", "1",
            "--patch=nos6,cords,validation_flags",
            "--cord-mm=3.2", "--cord-cd=1.2",
            "--угол=30", "--urans=1.0", "--non-ortho=2", "--write-yplus",
            "--V=30", "--nu=1.46e-5",
        ])
        self.assertIn("PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 2; }", patched)
        self.assertIn("type yPlus;", patched)

    def test_cs_patch_rejects_invalid_and_conflicting_flags(self):
        with self.assertRaises(ValueError):
            vf.parse_positive_float("0", "--relax", max_val=1.0)
        with self.assertRaises(ValueError):
            vf.parse_positive_float("1.5", "--relax", max_val=1.0)
        with self.assertRaises(ValueError):
            vf.parse_non_ortho("-1")
        with self.assertRaises(ValueError):
            vf.parse_non_ortho("2.5")
        with self.assertRaises(SystemExit):
            _compile_cs_source([
                "nos6_held", "0", "0", "200", "1",
                "--patch=nos6,cords,validation_flags",
                "--cord-mm=3.2", "--urans=1.0", "--relax=0.5",
            ])
        with self.assertRaises(SystemExit):
            _compile_cs_source([
                "nos6_held", "0", "0", "200", "1",
                "--patch=nos6,cords,validation_flags",
                "--cord-mm=3.2", "--unknown-typo=1",
            ])


class ArticleValidationWorkflowTests(unittest.TestCase):
    def test_grid_lt_matrix_and_collect_with_gci(self):
        self.assertEqual(len(av.GRID_LT_MATRIX), 8)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = _make_synthetic_case(root / "src", angle=30.0)
            cfg6 = av.grid_lt_config(src, 6, iterations=4000)
            self.assertEqual(cfg6["task"]["name"], "m1.50_r05_no2_lt100")
            self.assertEqual(cfg6["background_cells"], [60, 60, 96])
            self.assertTrue(95 < cfg6["physics"]["nu_t_ratio_in"] < 105)

            # Synthetic 4-mesh monotone convergence f(h) = 0.60 + 0.5 * h^2
            run_root = root / "run_grid"
            for idx, cells in ((0, 500_000), (1, 980_000), (2, 1_700_000), (3, 2_700_000)):
                h = cells ** (-1.0 / 3.0)
                c = av.grid_lt_config(src, idx, iterations=4000)
                c.update({
                    "returncode": 0,
                    "seed_preserved": True,
                    "checkmesh": {"present": True, "cells": cells, "max_non_orthogonality_deg": 62.0,
                                  "max_skewness": 7.5, "failed_checks": 2},
                    "solver_log": {"present": True, "bounding": {"k": {"messages": 10}},
                                   "yplus": {"canopy": {"min": 100.0, "max": 2500.0, "average": 850.0}},
                                   "wall_seconds": 600.0},
                    "tail_1000": {"Cx_canopy": {"mean": 0.60 + 50 * h * h, "range": 1e-4},
                                  "mz_canopy": {"mean": 0.03 + 2 * h * h, "range": 2e-4}},
                    "result": {"cells": cells, "cx": 0.60 + 50.0 * h * h,
                               "cy": 0.39 - 10.0 * h * h, "mz": 0.030 + 2.0 * h * h,
                               "cord_cx": 0.01, "cord_mz": -0.002},
                })
                av.save_json(run_root / f"{idx}_{c['task']['name']}/case_summary.json", c)

            rep = av.collect_grid_lt(run_root)
            self.assertEqual(rep["ok_count"], 4)
            self.assertTrue((run_root / "grid_lt_table.csv").is_file())
            self.assertTrue((run_root / "summary.md").is_file())
            gci_cx = rep["gci_diagnostic"]["1.25_1.50_1.75"]["cx"]
            self.assertTrue(gci_cx["valid"], gci_cx)
            self.assertAlmostEqual(gci_cx["apparent_order_p"], 2.0, delta=0.05)
            self.assertAlmostEqual(gci_cx["extrapolated_value"], 0.60, delta=1e-4)

    def test_urans_prepare_activate_and_audit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = _make_synthetic_case(root / "src", angle=45.0)
            src_shape_sha = av.sha256_file(src / "fields/nos6_held/pass06/input_shape.npy")
            work = root / "urans_a45"

            meta = av.urans_prepare(
                src, work, mesh_factor=1.5, duration=0.4, average_start=0.2,
                max_dt=0.01, max_co=0.5, outer=2, non_ortho=2, warmup_iters=200,
                lt=0.0073, cores=36, subdivide=2,
            )
            self.assertEqual(meta["angle_deg"], 45.0)
            self.assertEqual(meta["background_cells"], [60, 60, 96])
            self.assertTrue((work / "constant/triSurface/canopy.stl").is_file())
            self.assertTrue((work / "constant/cords").is_file())
            self.assertIn("cordDrag", (work / "system/fvOptions").read_text(encoding="utf-8"))
            self.assertIn("nNonOrthogonalCorrectors 2;", (work / "system/fvSolution.urans").read_text(encoding="utf-8"))
            self.assertIn("nNonOrthogonalCorrectors 2;", (work / "system/fvSolution.warmup").read_text(encoding="utf-8"))
            self.assertIn("type yPlus;", (work / "system/controlDict.urans").read_text(encoding="utf-8"))

            # Simulate warmup completion with uniform/time that must be stripped
            wtime = work / "200"
            (wtime / "uniform").mkdir(parents=True)
            (wtime / "uniform/time").write_text("stale", encoding="utf-8")
            for f in ("U", "p", "phi", "k", "omega", "nut"):
                (wtime / f).write_text(f"warm_{f}", encoding="utf-8")
            av.urans_activate_pimple(work, warmup_time="200")
            self.assertFalse((work / "0/uniform").exists())
            self.assertFalse(wtime.exists())
            self.assertEqual((work / "0/U").read_text(encoding="utf-8"), "warm_U")
            self.assertIn("application pimpleFoam;", (work / "system/controlDict").read_text(encoding="utf-8"))

            # Simulate completed pimpleFoam outputs
            (work / "constant/polyMesh").mkdir(parents=True)
            (work / "constant/polyMesh/boundary").write_text(
                "3 ( farfield { type patch; nFaces 100; } "
                "canopy { type wall; nFaces 500; } "
                "canopy_slave { type wall; nFaces 500; } )\n",
                encoding="utf-8",
            )
            (work / "0.4").mkdir()
            (work / "0.4/pMean").write_text("ok", encoding="utf-8")
            (work / "0.4/UMean").write_text("ok", encoding="utf-8")
            sp = work / "postProcessing/surfacePressure/0.4"
            sp.mkdir(parents=True)
            for side in ("master", "slave"):
                (sp / f"{side}.vtp").write_text(
                    '<VTKFile><DataArray Name="p"/><DataArray Name="pMean"/></VTKFile>',
                    encoding="utf-8",
                )
            fdir = work / "postProcessing/forces/0"
            fdir.mkdir(parents=True)
            q_s0 = meta["qS0"]
            d0 = meta["D0"]
            times = [0.1, 0.2, 0.3, 0.4]
            flines, mlines, log_lines = [], [], []
            for t in times:
                fx, fz = 0.50 * q_s0, 0.60 * q_s0
                my = 0.02 * q_s0 * d0
                flines.append(f"{t} ({fx} 0 {fz}) ({fx} 0 {fz}) (0 0 0)")
                mlines.append(f"{t} (0 {my} 0) (0 {my} 0) (0 0 0)")
                log_lines.extend([
                    f"Time = {t}",
                    "Courant Number mean: 0.05 max: 0.42",
                ])
            log_lines.extend([
                "patch canopy y+: min = 50, max = 1800, average = 720",
                "ExecutionTime = 120.5 s  ClockTime = 130.0 s",
                "End",
            ])
            (fdir / "force.dat").write_text("\n".join(flines) + "\n", encoding="utf-8")
            (fdir / "moment.dat").write_text("\n".join(mlines) + "\n", encoding="utf-8")
            (work / "log.pimpleFoam").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

            rc = av.urans_audit(work, status=0)
            self.assertEqual(rc, 0)
            rep = json.loads((work / "urans_report.json").read_text(encoding="utf-8"))
            self.assertTrue(rep["run_checks_passed"])
            self.assertAlmostEqual(rep["averages"]["Cx_canopy"]["mean"], 0.60, places=6)
            self.assertAlmostEqual(rep["averages"]["Cy_canopy_nosarev"]["mean"], -0.50, places=6)
            self.assertAlmostEqual(rep["averages"]["mz_canopy"]["mean"], 0.02, places=6)
            self.assertEqual(rep["yplus"]["canopy"]["average"], 720.0)
            # Source untouched
            self.assertEqual(av.sha256_file(src / "fields/nos6_held/pass06/input_shape.npy"), src_shape_sha)

    def test_self_intersection_and_cord_slack_audit(self):
        # Exact analytical Möller-Trumbore check: known segment [0.2, 0.6] -> length 0.4 m
        t1 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        t2 = np.array([[0.2, 0.2, -0.5], [0.2, 0.2, 0.5], [0.6, 0.2, 0.0]])
        self.assertAlmostEqual(av._tri_tri_intersection_length(t1, t2), 0.4, places=9)
        # Disjoint coplanar triangles must return 0
        t3 = np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]])
        self.assertEqual(av._tri_tri_intersection_length(t1, t3), 0.0)
        # Overlapping coplanar triangles must return > 0
        t4 = np.array([[0.2, 0.1, 0.0], [0.8, 0.1, 0.0], [0.2, 0.7, 0.0]])
        self.assertGreater(av._tri_tri_intersection_length(t1, t4), 0.05)

        d0 = math.sqrt(24.0 / math.pi)
        mesh = closed_circular(d0, d0, gores=16, rings=4, line_stride=2, shear_ratio=0.02)
        pos = mesh.position.copy()
        canopy = int(mesh.confluence[0])
        r_xy = np.linalg.norm(pos[:canopy, :2], axis=1)
        pos[:canopy, 2] = d0 + 0.4 * (1.0 - r_xy[:canopy] / (0.6 * d0))
        pos[canopy] = np.array([0.0, 0.0, 0.0])
        pos[-1] = np.array([0.0, 0.0, d0 + 0.42])

        clean = av.inspect_shape_geometry(pos, mesh)
        self.assertEqual(clean["intersecting_pairs"], 0)
        self.assertEqual(clean["cords"]["slack_count"], 0)

        # Pull rim nodes strictly THROUGH the dome apex (z = d0 + 0.70 > d0 + 0.42) and slacken one cord
        folded = pos.copy()
        rim_start = 4 * 16
        folded[rim_start] = np.array([-0.15, 0.0, d0 + 0.70])
        folded[rim_start + 1] = np.array([0.15, 0.0, d0 + 0.70])
        folded[rim_start + 2] = np.array([0.0, 0.0, 0.5 * d0])  # slack cord
        dirty = av.inspect_shape_geometry(folded, mesh)
        self.assertGreater(dirty["intersecting_pairs"], 0)
        self.assertGreater(dirty["max_segment_mm"], 10.0)
        self.assertGreater(dirty["cords"]["slack_count"], 0)

    def test_cluster_scripts_lf_and_no_sbatch_mem(self):
        scripts = [
            "cluster/article_grid_lt_study.slurm",
            "cluster/submit_article_grid_lt.sh",
            "cluster/article_urans_angles.slurm",
            "cluster/submit_fixed_shape_m15.sh",
            "cluster/nos6_wall_refine_m15.slurm",
            "cluster/nos6_collapse_boundary.slurm",
            "cluster/pack_article_validation.sh",
            "cluster/submit_validation_chain.sh",
            "cluster/run_all_validation.slurm",
        ]
        for rel in scripts:
            p = REPO / rel
            self.assertTrue(p.is_file(), rel)
            raw = p.read_bytes()
            self.assertNotIn(b"\r", raw, f"CRLF found in {rel}")
            text = raw.decode("utf-8")
            self.assertNotRegex(text, r"^#SBATCH\s+--mem", f"Forbidden --mem in {rel}")


if __name__ == "__main__":
    unittest.main()
