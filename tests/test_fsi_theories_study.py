"""Unit and integration tests for the OpenFOAM FSI theories & unsteady campaign."""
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

import fsi_theories_study as fts  # noqa: E402
import fsi_theory_patches as ftp  # noqa: E402
from iqn_ils import IQNILSAccelerator, clipped_aitken_omega  # noqa: E402
import meshmorph_closed as mmc  # noqa: E402
from nos6_geometry import closed_circular  # noqa: E402
import porosity_moment_study as pms  # noqa: E402
import unsteady_morph_fsi as umf  # noqa: E402


class IQNILSAcceleratorTests(unittest.TestCase):
    def test_iqn_ils_outperforms_aitken_on_coupled_anisotropic_system(self) -> None:
        """Anisotropic added-mass FSI operator: IQN-ILS resolves coupled modes in far fewer passes."""
        # Fixed-point map H(x) = b + A x where eigenvalues of A span [-1.8, -0.2, 0.35, -1.1]
        # (strong negative added-mass modes that make scalar Aitken slow).
        rng = np.random.default_rng(42)
        n = 6
        q_orth, _ = np.linalg.qr(rng.normal(size=(n, n)))
        eigs = np.array([-1.8, -1.1, -0.6, -0.2, 0.25, 0.45])
        a_mat = q_orth @ np.diag(eigs) @ q_orth.T
        x_star = np.linspace(0.5, -0.5, n)
        b_vec = x_star - a_mat @ x_star

        def op(x: np.ndarray) -> np.ndarray:
            return b_vec + a_mat @ x

        # Run IQN-ILS
        iqn = IQNILSAccelerator(omega_init=0.4, max_cols=8, qr_tol=1e-6, max_step_ratio=2.0)
        x_iqn = np.zeros(n)
        iqn_iters = 0
        for k in range(1, 25):
            xt = op(x_iqn)
            if np.linalg.norm(xt - x_iqn) < 1e-10:
                iqn_iters = k
                break
            dx, diag = iqn.update(x_iqn, xt)
            x_iqn = x_iqn + dx
            if k >= 2:
                self.assertEqual(diag["method"], "iqn_ils")
        self.assertGreater(iqn_iters, 0, "IQN-ILS failed to converge")
        self.assertLessEqual(iqn_iters, 10)
        self.assertLess(np.linalg.norm(x_iqn - x_star), 1e-9)

        # Run scalar Aitken on the exact same operator
        x_ait = np.zeros(n)
        last_r = None
        omega = 0.4
        ait_iters = 25
        for k in range(1, 25):
            xt = op(x_ait)
            r = xt - x_ait
            if np.linalg.norm(r) < 1e-10:
                ait_iters = k
                break
            omega = clipped_aitken_omega(r, last_r, omega, omega_init=0.4)
            x_ait = x_ait + omega * r
            last_r = r
        self.assertLess(iqn_iters, ait_iters)

    def test_qr2_collinearity_filter_and_aitken_fallback(self) -> None:
        iqn = IQNILSAccelerator(omega_init=0.5, max_cols=4, qr_tol=1e-2, max_step_ratio=1.5)
        x0 = np.zeros((3, 3))
        xt0 = np.ones((3, 3)) * 0.1
        dx0, d0 = iqn.update(x0, xt0)
        self.assertEqual(d0["method"], "init_relax")
        self.assertTrue(np.allclose(dx0, 0.5 * (xt0 - x0)))

        # Identical residual -> zero delta column -> must safely fall back to Aitken
        dx1, d1 = iqn.update(x0, xt0)
        self.assertEqual(d1["method"], "aitken_fallback")
        self.assertTrue(d1["fallback"])
        self.assertTrue(np.isfinite(dx1).all())

    def test_step_ratio_clamping_and_window_bound(self) -> None:
        iqn = IQNILSAccelerator(omega_init=0.5, max_cols=3, qr_tol=1e-6, max_step_ratio=1.2)
        rng = np.random.default_rng(7)
        x = np.zeros((4, 3))
        for _ in range(8):
            xt = x + rng.normal(scale=0.05, size=(4, 3))
            dx, diag = iqn.update(x, xt)
            r_norm = float(np.linalg.norm(xt - x))
            if r_norm > 0:
                self.assertLessEqual(float(np.linalg.norm(dx)) / r_norm, 1.2 + 1e-9)
            self.assertLessEqual(diag["cols_raw"], 4)
            x = x + dx
        iqn.reset()
        _, d_reset = iqn.update(np.zeros((4, 3)), np.ones((4, 3)) * 0.01)
        self.assertEqual(d_reset["method"], "init_relax")


class ClosedPoleMeshMorphTests(unittest.TestCase):
    def test_closed_pole_projection_and_baffle_displacement_symmetry(self) -> None:
        mesh = closed_circular(pms.D0, pms.D0, gores=16, rings=4, line_stride=4, shear_ratio=0.02)
        shape_a = mesh.position.copy()
        shape_a[mesh.confluence[0]] = [0.0, 0.0, 0.0]
        for r_idx in range(5):
            phi = (r_idx / 4.0) * (0.48 * np.pi)
            z = 2.0 + 0.9 * np.cos(phi)
            rad = 0.9 * np.sin(phi)
            for g_idx in range(16):
                th = 2.0 * np.pi * g_idx / 16.0
                shape_a[r_idx * 16 + g_idx] = [rad * np.cos(th), rad * np.sin(th), z]
        shape_a[-1] = [0.0, 0.0, 2.95]  # closed pole vertex

        # Pure shift + breathing expansion to shape_b
        shape_b = shape_a.copy()
        shape_b[: (mesh.rings + 1) * mesh.gores, 2] += 0.05
        shape_b[-1] = shape_a[-1] + np.array([0.01, -0.02, 0.08])

        # Build test points: one point directly on pole cap, one midway on pole fan, one on annulus
        crown0 = shape_a[0]
        pole_mid = 0.5 * shape_a[-1] + 0.25 * crown0 + 0.25 * shape_a[1]
        ann_pt = shape_a[2 * 16 + 3]
        test_pts = np.vstack([shape_a[-1], pole_mid, ann_pt])

        tri, w, dist = mmc.locate_closed(test_pts, mesh, shape_a, subdivide=4)
        self.assertLess(float(dist.max()), 1e-4, "Closed-pole points must project onto surface cleanly")

        flat_a, _, _, _ = mmc.closed_surface_vertices(mesh, shape_a, subdivide=4)
        flat_b, _, _, _ = mmc.closed_surface_vertices(mesh, shape_b, subdivide=4)
        disp = (w[..., None] * (flat_b[tri] - flat_a[tri])).sum(1)
        # Pole vertex displacement must match exact pole shift [0.01, -0.02, 0.08]
        self.assertTrue(np.allclose(disp[0], [0.01, -0.02, 0.08], atol=1e-6))
        # Annulus vertex displacement must match exact z shift [0, 0, 0.05]
        self.assertTrue(np.allclose(disp[2], [0.0, 0.0, 0.05], atol=1e-5))

        # Write minimal ASCII polyMesh with canopy & canopy_slave sharing exact points
        with tempfile.TemporaryDirectory() as td:
            case = Path(td)
            pm = case / "constant" / "polyMesh"
            pm.mkdir(parents=True)
            pts_txt = "\n".join(f"({p[0]:.9g} {p[1]:.9g} {p[2]:.9g})" for p in test_pts)
            (pm / "points").write_text(
                f"FoamFile {{ version 2.0; format ascii; class vectorField; object points; }}\n3\n(\n{pts_txt}\n)\n",
                encoding="ascii",
            )
            (pm / "faces").write_text(
                "FoamFile { version 2.0; format ascii; class faceList; object faces; }\n"
                "2\n(\n3(0 1 2)\n3(0 2 1)\n)\n",
                encoding="ascii",
            )
            (pm / "boundary").write_text(
                "FoamFile { version 2.0; format ascii; class polyBoundaryMesh; object boundary; }\n"
                "2\n(\n"
                "    canopy\n    {\n        type wall;\n        nFaces 1;\n        startFace 0;\n    }\n"
                "    canopy_slave\n    {\n        type wall;\n        nFaces 1;\n        startFace 1;\n    }\n)\n",
                encoding="ascii",
            )
            info = mmc.write_displacement(case, mesh, shape_a, shape_b, subdivide=4, say=lambda _s: None, time_dir="0.05")
            pd_path = case / "0.05" / "pointDisplacement"
            self.assertTrue(pd_path.is_file())
            txt = pd_path.read_text(encoding="ascii")
            self.assertIn("object pointDisplacement;", txt)
            self.assertIn("canopy", txt)
            self.assertIn("canopy_slave", txt)
            self.assertAlmostEqual(info["patches"]["canopy"]["max_disp_mm"], info["patches"]["canopy_slave"]["max_disp_mm"], places=6)


class TheoryMatrixAndCsPatchTests(unittest.TestCase):
    def _compile_cs_source(self, argv: list[str]) -> str:
        cs_text = (COUPLED / "cs.py").read_text(encoding="utf-8")
        marker = 'sys.argv[0] = str(HERE / "coupled.py")'
        idx = cs_text.index(marker)
        prefix = cs_text[:idx]
        ns: dict[str, object] = {"__name__": "__main__", "__file__": str(COUPLED / "cs.py")}
        old_argv = sys.argv
        try:
            sys.argv = argv
            exec(compile(prefix, str(COUPLED / "cs.py"), "exec"), ns)
        finally:
            sys.argv = old_argv
        src = str(ns["src"])
        compile(src, "patched_coupled_theories.py", "exec")
        return src

    def test_14_task_matrix_structure(self) -> None:
        tasks = fts.build_theory_tasks()
        self.assertEqual(len(tasks), 14)
        self.assertEqual([t.index for t in tasks], list(range(14)))
        self.assertEqual(len({t.task_id for t in tasks}), 14)
        self.assertEqual([t.group for t in tasks[:4]], ["grad"] * 4)
        self.assertEqual([t.group for t in tasks[4:8]], ["iqn"] * 4)
        self.assertEqual([t.group for t in tasks[8:11]], ["ddes"] * 3)
        self.assertEqual([t.group for t in tasks[11:14]], ["ufsi"] * 3)

        # Group B has Aitken control + 3 IQN-ILS deformable 10-pass runs
        self.assertEqual(tasks[4].fsi_accel, "aitken")
        for t in tasks[5:8]:
            self.assertEqual(t.fsi_accel, "iqn_ils")
            self.assertFalse(t.fixed_shape)
            self.assertEqual(t.passes, 10)

        # Group C is DDES + LUST + wake=2.5 + no steady relax
        for t in tasks[8:11]:
            self.assertTrue(t.is_urans)
            self.assertEqual(t.turb_model, "kOmegaSSTDDES")
            self.assertEqual(t.div_u, "LUST")
            self.assertEqual(t.wake_d0, 2.5)
            self.assertIsNone(t.default_relax)

        # Group D is uFSI moving-mesh
        for t in tasks[11:14]:
            self.assertTrue(t.is_ufsi)
            self.assertIsNone(t.default_relax)

    def test_all_cs_groups_compile_cleanly(self) -> None:
        tasks = fts.build_theory_tasks()
        for task in tasks[:11]:
            cmd = fts.build_theory_command(
                REPO, sys.executable, task, Path("dummy_seed.npy"), Path("dummy_case"),
            )
            cs_argv = cmd[cmd.index(str(COUPLED / "cs.py")) :]
            src = self._compile_cs_source(cs_argv)
            if task.task_id == "grad_lsq_imp_a30":
                self.assertIn("gradSchemes { default cellLimited leastSquares 1; }", src)
            elif task.task_id == "grad_pcls_imp_a30":
                self.assertIn("gradSchemes { default cellLimited pointCellsLeastSquares 1; }", src)
            elif task.task_id == "fsi_aitken_imp_a49":
                self.assertIn("aitken_factor(residual, last_residual, omega)", src)
                self.assertNotIn("IQNILSAccelerator", src)
            elif task.group == "iqn" and task.fsi_accel == "iqn_ils":
                self.assertIn("from iqn_ils import IQNILSAccelerator", src)
                self.assertIn("_iqn_accel.update(previous, settled)", src)
            elif task.group == "ddes":
                self.assertIn("kOmegaSSTDDES", src)
                self.assertIn("maxDeltaxyz", src)
                self.assertIn("div(phi,U) Gauss LUST grad(U);", src)
                self.assertIn("application pimpleFoam;", src)
                self.assertIn("maxCo 0.25;", src)
                self.assertIn("maxDeltaT 0.001;", src)
                self.assertIn("nOuterCorrectors 2;", src)
                self.assertIn("wakeTube", src)

    def test_patch_validation_rejects_invalid_combinations(self) -> None:
        base = [
            str(COUPLED / "cs.py"), pms.NAME, "0", "0", "2400", "1", "seed.npy",
            "--patch=nos6,cords,validation_flags,fsi_theory_patches",
            "--cord-mm=3.2", "--fixed-shape",
        ]
        # DDES without --urans must fail
        with self.assertRaises(SystemExit):
            self._compile_cs_source([*base, "--turb-model=kOmegaSSTDDES"])
        # LUST without --urans must fail
        with self.assertRaises(SystemExit):
            self._compile_cs_source([*base, "--div-u=LUST"])
        # Combining --grad-scheme with --pressure-gradient=gauss must fail
        with self.assertRaises(SystemExit):
            self._compile_cs_source([*base, "--grad-scheme=lsq_cl", "--pressure-gradient=gauss"])
        # Invalid grad scheme name must fail
        with self.assertRaises(ValueError):
            ftp.parse_grad_scheme("extendedLeastSquares")


class UnsteadyMorphFSITests(unittest.TestCase):
    def test_dry_run_staging_and_unsteady_dynamic_switch_with_binary_u(self) -> None:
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

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seed_p = root / "seed_a30.npy"
            np.save(seed_p, pos)
            work = root / "ufsi_case"
            args = umf.parse_args([
                "--work-dir", str(work),
                "--seed", str(seed_p),
                "--angle", "30",
                "--fabric", "33.2,28.65",
                "--warmup-fabric-relax", "0.05",
                "--unsteady-fabric-relax", "0.001",
                "--cores", "72",
                "--dry-run",
            ])
            summary = umf.run_unsteady_morph_fsi(args)
            self.assertEqual(summary["status"], "dry_run")
            case = work / "case"
            self.assertTrue((case / "constant" / "triSurface" / "canopy.stl").is_file())
            self.assertTrue((case / "constant" / "cords").is_file())
            self.assertIn("preserveBaffles", (case / "system" / "decomposeParDict").read_text(encoding="utf-8"))

            # Simulate binary internalField inside 0/U while keeping codedFixedValue ASCII
            u_orig = (case / "0" / "U").read_bytes()
            u_with_bin = u_orig.replace(b"internalField uniform (0 0 30.000000);", b"internalField nonuniform List<vector>\n2(\x00\x01\x02\xff\xfe\xfd);")
            (case / "0" / "U").write_bytes(u_with_bin)

            umf.switch_case_to_unsteady_dynamic(
                case,
                seg_s=0.05, max_co=0.5, max_dt=0.001, outer=2, non_ortho=1,
                surface_stride=5, fabric=(33.2, 28.65), unsteady_fabric_relax=0.001,
            )
            self.assertIn("displacementLaplacian", (case / "constant" / "dynamicMeshDict").read_text(encoding="utf-8"))
            self.assertIn("application pimpleFoam;", (case / "system" / "controlDict").read_text(encoding="utf-8"))
            u_after = (case / "0" / "U").read_bytes()
            self.assertIn(b"\x00\x01\x02\xff\xfe\xfd", u_after)
            self.assertEqual(u_after.count(b"lambda = 0.001;"), 2)

    def test_checkmesh_quality_parser(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "good.log"
            good.write_text(
                "    cells:            548200\n"
                "    Mesh non-orthogonality Max: 64.412 average: 5.12\n"
                "    Max skewness = 7.85 OK.\n"
                "    Min volume = 1.23e-07.\n"
                "Mesh OK.\n",
                encoding="utf-8",
            )
            q1 = umf.parse_checkmesh_quality(good)
            self.assertTrue(q1["mesh_ok"])
            self.assertEqual(q1["cells"], 548200)
            self.assertAlmostEqual(q1["max_non_ortho"], 64.412, places=3)
            self.assertAlmostEqual(q1["max_skewness"], 7.85, places=3)
            self.assertEqual(q1["failed_checks"], 0)

            bad = Path(td) / "bad.log"
            bad.write_text(
                "    Mesh non-orthogonality Max: 84.9 average: 6.2\n"
                "    Max skewness = 14.2 ***Error\n"
                "    Negative volume cells found: 3\n"
                "Failed 2 mesh checks.\n",
                encoding="utf-8",
            )
            q2 = umf.parse_checkmesh_quality(bad)
            self.assertFalse(q2["mesh_ok"])
            self.assertTrue(q2["has_negative_or_inverted"])
            self.assertEqual(q2["failed_checks"], 2)


class ArchiverLockingAndSlurmGovernanceTests(unittest.TestCase):
    def _populate_dummy_study(self, repo: Path, job_id: str, extra_bytes: int = 0) -> Path:
        study_root = repo / "run" / fts.STUDY_DIR_NAME / job_id
        for tid in ("grad_lsq_imp_a30", "fsi_iqn_imp_a49", "ufsi_imp_a00_breath"):
            cdir = study_root / "cases" / tid
            (cdir / "out").mkdir(parents=True)
            (cdir / "case" / "processor0").mkdir(parents=True)
            (cdir / "case" / "constant" / "polyMesh").mkdir(parents=True)
            (cdir / "case" / "dynamicCode").mkdir(parents=True)
            (cdir / "case" / "system").mkdir(parents=True)
            sp = cdir / "fields" / pms.NAME / "pass01" / "postProcessing" / "surfacePressure" / "2400"
            sp.mkdir(parents=True)
            (sp / "master.vtp").write_text("<VTKFile/>", encoding="utf-8")
            (sp / "slave.vtp").write_text("<VTKFile/>", encoding="utf-8")
            cut = cdir / "fields" / pms.NAME / "pass01" / "postProcessing" / "cut" / "2400"
            cut.mkdir(parents=True)
            (cut / "plane.vtp").write_text("BIG CUT", encoding="utf-8")

            (cdir / "task_meta.json").write_text(json.dumps({"status": "ok", "rc": 0}), encoding="utf-8")
            (cdir / "case" / "system" / "fvSchemes").write_text("gradSchemes {}\n", encoding="utf-8")
            (cdir / "case" / "processor0" / "big.dat").write_bytes(b"X" * 4096)
            (cdir / "case" / "constant" / "polyMesh" / "points").write_bytes(b"Y" * 4096)
            (cdir / "case" / "dynamicCode" / "lib.so").write_bytes(b"Z" * 4096)
            (cdir / "canopy.stl").write_text("solid canopy\nendsolid canopy\n", encoding="utf-8")

        (study_root / "cases" / "fsi_iqn_imp_a49" / "out" / f"{pms.NAME}.json").write_text(
            json.dumps([{"pass": 1, "cx": 0.55, "mz": -0.02, "gap": 0.01, "iqn_diagnostics": {"method": "init_relax", "cols_kept": 0}}]),
            encoding="utf-8",
        )
        (study_root / "cases" / "ufsi_imp_a00_breath" / "out" / "ufsi_summary.json").write_text(
            json.dumps({"status": "ok", "segments_completed": 30, "last_time_s": 1.5, "max_cum_disp_mm": 18.4, "max_observed_skewness": 6.1, "second_half_cx_mean": 0.65, "second_half_mz_mean": 0.0}),
            encoding="utf-8",
        )
        (study_root / "cases" / "ufsi_imp_a00_breath" / "out" / "ufsi_history.json").write_text(
            json.dumps([{"seg": 1, "t_end": 0.05, "cx_total": 0.65, "mz_total": 0.0, "dp_d0": 0.68, "cum_max_disp_mm": 4.2, "max_non_ortho": 64.0, "max_skewness": 6.1, "checkmesh_ok": True}]),
            encoding="utf-8",
        )
        (repo / f"fsi_theo-{job_id}_0.out").write_text("ok log\n", encoding="utf-8")
        if extra_bytes > 0:
            rng = np.random.default_rng(99)
            blob = rng.integers(0, 256, size=extra_bytes, dtype=np.uint8).tobytes()
            (study_root / "cases" / "grad_lsq_imp_a30" / "out" / "payload.dat").write_bytes(blob)
        return study_root

    def test_archive_pruning_and_sha256_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            job_id = "99101"
            study_root = self._populate_dummy_study(repo, job_id)
            zips = fts.build_theory_archive(repo, study_root, job_id, f"fsi_theories_{job_id}")
            self.assertEqual(len(zips), 1)
            zpath = zips[0]
            self.assertEqual(zpath.parent.name, f"transfer_fsi_theories_{job_id}")
            with zipfile.ZipFile(zpath, "r") as zf:
                inner_name = f"fsi_theories_{job_id}_data.tar.gz"
                self.assertEqual(set(zf.namelist()), {inner_name, "SHA256SUMS.txt"})
                inner_bytes = zf.read(inner_name)
                self.assertEqual(zf.read("SHA256SUMS.txt").decode("utf-8").split()[0], hashlib.sha256(inner_bytes).hexdigest())
                inner_p = Path(td) / inner_name
                inner_p.write_bytes(inner_bytes)
                with tarfile.open(inner_p, "r:gz") as tf:
                    members = set(tf.getnames())
            self.assertTrue(any("grad_lsq_imp_a30" in m and m.endswith("master.vtp") for m in members))
            self.assertFalse(any("fsi_iqn_imp_a49" in m and m.endswith("master.vtp") for m in members))
            self.assertFalse(any("processor0" in m for m in members))
            self.assertFalse(any("polyMesh" in m for m in members))
            self.assertFalse(any("plane.vtp" in m for m in members))
            self.assertFalse(any(m.endswith(".stl") for m in members))
            self.assertTrue(any(m.endswith("fsi_theories_summary.csv") for m in members))
            self.assertTrue(any(m.endswith("fsi_theories_fsi_passes.csv") for m in members))
            self.assertTrue(any(m.endswith("fsi_theories_ufsi_segments.csv") for m in members))

    def test_concurrent_finalize_packs_exactly_once(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            job_id = "99102"
            study_root = self._populate_dummy_study(repo, job_id)
            results: list[list[Path] | None] = []
            lock = threading.Lock()

            def worker(tid: int) -> None:
                res = fts.finalize_theory_and_maybe_pack(
                    repo, study_root, job_id, tid, 4,
                    {"task_id": tid, "label": f"t{tid}", "group": "grad", "status": "ok", "rc": 0},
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
            self.assertTrue((study_root / ".state" / ".packed").is_file())

    def test_multipart_split_and_reassembly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            job_id = "99103"
            study_root = self._populate_dummy_study(repo, job_id, extra_bytes=220_000)
            zips = fts.build_theory_archive(
                repo, study_root, job_id, f"fsi_theories_{job_id}",
                limit_bytes=80_000, part_bytes=70_000,
            )
            self.assertGreaterEqual(len(zips), 3)
            reassembled = bytearray()
            full_sha = None
            for idx, zp in enumerate(zips, start=1):
                with zipfile.ZipFile(zp, "r") as zf:
                    pname = f"fsi_theories_{job_id}_data.tar.gz.part{idx:03d}"
                    sname = f"SHA256SUMS_fsi_theories_{job_id}_part{idx:03d}.txt"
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
        slurm_path = REPO / "cluster" / "fsi_theories_study.slurm"
        raw = slurm_path.read_bytes()
        self.assertNotIn(b"\r\n", raw, "Slurm script must use UNIX LF")
        txt = raw.decode("utf-8")
        self.assertIn("#SBATCH -p compute1", txt)
        self.assertIn("#SBATCH -N 1", txt)
        self.assertIn("#SBATCH -n 72", txt)
        self.assertIn("#SBATCH --array=0-13%3", txt)
        self.assertIn("#SBATCH -t 2-00:00:00", txt)
        self.assertIn("#SBATCH --signal=B:TERM@300", txt)
        code_only = "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith("#"))
        self.assertNotIn("--mem", txt)
        self.assertNotIn("git pull", code_only)
        self.assertNotIn("chmod +x", code_only)
        self.assertIn("coupled/fsi_theories_study.py", txt)
        self.assertIn("coupled/unsteady_morph_fsi.py", txt)


if __name__ == "__main__":
    unittest.main()
