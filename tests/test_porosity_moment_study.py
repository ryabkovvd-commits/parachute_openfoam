"""Unit and integration tests for coupled/porosity_moment_study.py and its Slurm wrapper."""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parent.parent
COUPLED = REPO / "coupled"
if str(COUPLED) not in sys.path:
    sys.path.insert(0, str(COUPLED))

import porosity_moment_study as pms  # noqa: E402


def _write_minimal_vtp(path: Path, points: np.ndarray, quads: np.ndarray, pressure: np.ndarray) -> None:
    pts_s = " ".join(f"{v:.12g}" for v in points.ravel())
    conn_s = " ".join(str(int(i)) for i in quads.ravel())
    offs_s = " ".join(str(4 * (i + 1)) for i in range(len(quads)))
    p_s = " ".join(f"{v:.12g}" for v in pressure.ravel())
    xml = f'''<?xml version="1.0"?>
<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">
  <PolyData>
    <Piece NumberOfPoints="{len(points)}" NumberOfPolys="{len(quads)}">
      <CellData Scalars="p">
        <DataArray type="Float64" Name="p" format="ascii">{p_s}</DataArray>
      </CellData>
      <Points>
        <DataArray type="Float64" Name="Points" NumberOfComponents="3" format="ascii">{pts_s}</DataArray>
      </Points>
      <Polys>
        <DataArray type="Int64" Name="connectivity" format="ascii">{conn_s}</DataArray>
        <DataArray type="Int64" Name="offsets" format="ascii">{offs_s}</DataArray>
      </Polys>
    </Piece>
  </PolyData>
</VTKFile>
'''
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml, encoding="utf-8")


class PorosityPhysicsTests(unittest.TestCase):
    def test_base_56011p_calibration(self) -> None:
        cfm = pms.cfm_of(pms.BASE_D, pms.BASE_CW)
        self.assertAlmostEqual(cfm, 273.85, delta=0.5)
        w50 = pms.fabric_speed(pms.GOST_DP_PA, pms.BASE_D, pms.BASE_CW) * 1000.0
        self.assertAlmostEqual(w50, 736.7, delta=1.0)
        q30 = 0.5 * pms.RHO * pms.SPEED ** 2
        ceff = pms.fabric_speed(q30, pms.BASE_D, pms.BASE_CW) / pms.SPEED
        self.assertAlmostEqual(ceff, 0.1140, delta=0.001)
        self.assertEqual(pms.fabric_speed(0.0, pms.BASE_D, pms.BASE_CW), 0.0)
        self.assertAlmostEqual(
            pms.fabric_speed(-124.5, pms.BASE_D, pms.BASE_CW),
            -pms.fabric_speed(124.5, pms.BASE_D, pms.BASE_CW),
            places=12,
        )

    def test_exact_similarity_scaling_across_all_pressures(self) -> None:
        for target in (30.0, 80.0, 120.0, 180.0):
            f, D, Cw = pms.scale_fabric_law(target)
            self.assertAlmostEqual(pms.cfm_of(D, Cw), target, places=9)
            for dp in (10.0, 49.03325, 124.5, 551.25, 1500.0):
                u_base = pms.fabric_speed(dp, pms.BASE_D, pms.BASE_CW)
                u_scaled = pms.fabric_speed(dp, D, Cw)
                self.assertAlmostEqual(u_scaled, f * u_base, places=11)

    def test_task_matrix_shape_and_priority_order(self) -> None:
        tasks = pms.build_tasks()
        self.assertEqual(len(tasks), 36)
        self.assertEqual([t.index for t in tasks], list(range(36)))
        self.assertEqual(len({t.task_id for t in tasks}), 36)
        # Priority order: wall first, 56011P second, 120 CFM third
        self.assertEqual(tasks[0].porosity_key, "p000_wall")
        self.assertEqual(tasks[6].porosity_key, "p274_56011p")
        self.assertEqual(tasks[12].porosity_key, "p120_cfm")
        self.assertIsNone(tasks[0].D)
        self.assertIsNotNone(tasks[6].D)
        self.assertAlmostEqual(tasks[6].D, pms.BASE_D, places=6)
        self.assertAlmostEqual(tasks[6].Cw, pms.BASE_CW, places=6)


class CsPatchCompatibilityTests(unittest.TestCase):
    def _compile_cs_source(self, argv: list[str]) -> str:
        """Run cs.py patch pipeline up to exec(compile(src,...)) without starting OpenFOAM."""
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
        # Must compile to valid Python AST/bytecode
        compile(src, "patched_coupled.py", "exec")
        return src

    def test_cs_patch_compatibility_wall_and_porous(self) -> None:
        tasks = pms.build_tasks()
        for task in (tasks[0], tasks[9]):  # p000_wall a00, p274_56011p a30
            cmd = pms.build_cs_command(
                REPO,
                sys.executable,
                task,
                Path("dummy_seed.npy"),
                mesh_factor=1.25,
                iters=2400,
                relax=0.5,
                non_ortho=2,
                fabric_relax=0.1,
                fabric_tan=0.0,
                pressure_gradient="default",
            )
            cs_argv = cmd[cmd.index(str(COUPLED / "cs.py")) :]
            src = self._compile_cs_source(cs_argv)
            self.assertIn('relaxationFactors { equations { ".*" 0.5; } }', src)
            self.assertIn("SIMPLE { nNonOrthogonalCorrectors 2; consistent yes; }", src)
            self.assertIn("type yPlus;", src)
            self.assertIn("checkMesh -allTopology -allGeometry", src)
            if task.canopy_model == "fabric":
                self.assertIn("{FABRIC_U}", src)
                self.assertIn("EXTRA(write, head, CORES)", src)
            else:
                self.assertIn('".*canopy.*" {{ type noSlip; }}', src)

    def test_validate_iters_enforces_multiple_of_200(self) -> None:
        for ok in (200, 2400, 3000, 3200):
            self.assertEqual(pms.validate_iters(ok), ok)
        for bad in (0, 8, 16, 100, 2500, 2408, -200):
            with self.assertRaises(ValueError):
                pms.validate_iters(bad)

    def test_simplefoam_ended_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "log.simpleFoam"
            self.assertFalse(pms.simplefoam_ended_cleanly(p))
            p.write_text("Time = 2400\nEnd\n", encoding="utf-8")
            self.assertTrue(pms.simplefoam_ended_cleanly(p))
            p.write_text("Time = 2400\nFOAM FATAL ERROR\nEnd\n", encoding="utf-8")
            self.assertFalse(pms.simplefoam_ended_cleanly(p))
            p.write_text("Time = 2400\nNaN detected\nEnd\n", encoding="utf-8")
            self.assertFalse(pms.simplefoam_ended_cleanly(p))


class DiagnosticsAndMetricsTests(unittest.TestCase):
    def test_parse_fabric_and_checkmesh_logs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sf = root / "log.simpleFoam"
            sf.write_text(
                "Time = 50\n"
                "fabricWall: time 50 mean dp 410.2 mean Un 3.10 max|Un| 4.50 flux 18.2 pairGap 1.2e-07\n"
                "Time = 2500\n"
                "fabricWall: time 2500 mean dp 452.5 mean Un 3.42 max|Un| 4.88 flux 20.51 pairGap 1.1e-07\n"
                "yPlus yPlus write:\n"
                "    patch canopy y+ : min = 12.5, max = 380.2, average = 95.4\n"
                "    patch canopy_slave y+ : min = 10.1, max = 410.0, average = 104.6\n",
                encoding="utf-8",
            )
            got = pms.parse_fabric_log(sf)
            self.assertAlmostEqual(got["fabric_mean_Un_ms"], 3.42, places=6)
            self.assertAlmostEqual(got["fabric_flux_m3s"], 20.51, places=6)
            self.assertAlmostEqual(got["yplus_min"], 10.1, places=6)
            self.assertAlmostEqual(got["yplus_max"], 410.0, places=6)
            self.assertAlmostEqual(got["yplus_mean"], 100.0, places=6)

            cm = root / "log.checkMesh"
            cm.write_text(
                "    cells:            981234\n"
                "    Mesh non-orthogonality Max: 63.2 average: 4.12\n"
                "    Max skewness = 1.85 OK.\n"
                "Mesh OK.\n",
                encoding="utf-8",
            )
            cg = pms.parse_checkmesh_log(cm)
            self.assertEqual(cg["checkmesh_cells"], 981234)
            self.assertAlmostEqual(cg["checkmesh_max_nonortho_deg"], 63.2, places=4)
            self.assertAlmostEqual(cg["checkmesh_max_skewness"], 1.85, places=4)
            self.assertEqual(cg["checkmesh_status"], "OK")

    def test_analyze_canopy_zones_detects_windward_rim_unloading(self) -> None:
        from nos6_geometry import closed_circular

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            mesh = closed_circular(pms.D0, pms.D0, gores=16, rings=4, line_stride=4, shear_ratio=0.02)
            # Construct a clean hemispherical inflated shape with pole at z=3.2, rim at z=2.2, anchor at (0,0,0)
            pos = mesh.position.copy()
            pos[mesh.confluence[0]] = [0.0, 0.0, 0.0]
            for r_idx in range(5):
                phi = (r_idx / 4.0) * (0.5 * np.pi)
                z = 2.2 + 1.0 * np.cos(phi)
                rad = 1.0 * np.sin(phi)
                for g_idx in range(16):
                    th = 2.0 * np.pi * g_idx / 16.0
                    pos[r_idx * 16 + g_idx] = [rad * np.cos(th), rad * np.sin(th), z]

            pass_dir = work / "fields" / pms.NAME / "pass01"
            pass_dir.mkdir(parents=True)
            np.save(pass_dir / "input_shape.npy", pos)

            # Build matching master/slave quads from canopy panels with outward master normal
            quads = mesh.quads
            rim_pt = pos[mesh.skirt].mean(axis=0)
            pts = pos.copy()
            # Ensure outward winding for master
            master_q = []
            slave_q = []
            for q_idx in quads:
                poly = pts[q_idx]
                mid = poly.mean(axis=0)
                n_vec = np.cross(poly[1] - poly[0], poly[2] - poly[0])
                if float(n_vec @ (mid - rim_pt)) < 0:
                    q_out = q_idx[::-1]
                else:
                    q_out = q_idx
                master_q.append(q_out)
                slave_q.append(q_out[::-1])
            master_q = np.asarray(master_q, dtype=np.int64)
            slave_q = np.asarray(slave_q, dtype=np.int64)

            kin = 0.5 * pms.SPEED ** 2
            centers = pts[master_q].mean(axis=1)
            # Wall-like vs unloaded windward rim: give windward rim lower dCp (positive Cp_out)
            p_m = np.full(len(master_q), 0.90 * kin)
            p_s = np.where((centers[:, 0] >= 0.0) & (centers[:, 2] < 2.6), +0.15 * kin, -0.60 * kin)

            sp_dir = pass_dir / "postProcessing" / "surfacePressure" / "2500"
            _write_minimal_vtp(sp_dir / "master.vtp", pts, master_q, p_m)
            _write_minimal_vtp(sp_dir / "slave.vtp", pts, slave_q, p_s)

            row = {"pass": 1, "gores": 16, "rings": 4, "stride": 4, "lines": pms.D0, "D0": pms.D0, "hold": 0.0}
            zsum, zbands = pms.analyze_canopy_zones(work, row)
            self.assertAlmostEqual(zsum["paired_area_fraction"], 1.0, places=6)
            self.assertTrue(zsum["master_is_inside"])
            self.assertEqual(len(zbands), 10)
            self.assertGreater(zsum["cp_out_windward_rim"], 0.1)
            self.assertLess(zsum["cp_out_leeward_rim"], -0.5)
            self.assertLess(zsum["dcp_windward_rim"], zsum["dcp_leeward_rim"])

    def test_curve_metrics_bifurcation_detection(self) -> None:
        rows = [
            # Wall-like curve: positive slope at 0, trim at 45 deg
            {"porosity_key": "p000_wall", "target_cfm": 0.0, "c_eff_30ms": 0.0, "angle_deg": 0, "mz": 0.0, "cx": 0.62},
            {"porosity_key": "p000_wall", "target_cfm": 0.0, "c_eff_30ms": 0.0, "angle_deg": 10, "mz": 0.020, "cx": 0.61},
            {"porosity_key": "p000_wall", "target_cfm": 0.0, "c_eff_30ms": 0.0, "angle_deg": 30, "mz": 0.035, "cx": 0.60},
            {"porosity_key": "p000_wall", "target_cfm": 0.0, "c_eff_30ms": 0.0, "angle_deg": 40, "mz": 0.010, "cx": 0.59},
            {"porosity_key": "p000_wall", "target_cfm": 0.0, "c_eff_30ms": 0.0, "angle_deg": 45, "mz": -0.010, "cx": 0.58},
            # High-porosity curve: immediate negative slope, trim at 0 deg
            {"porosity_key": "p274_56011p", "target_cfm": 273.85, "c_eff_30ms": 0.114, "angle_deg": 0, "mz": 0.0, "cx": 0.55},
            {"porosity_key": "p274_56011p", "target_cfm": 273.85, "c_eff_30ms": 0.114, "angle_deg": 10, "mz": -0.025, "cx": 0.54},
            {"porosity_key": "p274_56011p", "target_cfm": 273.85, "c_eff_30ms": 0.114, "angle_deg": 30, "mz": -0.080, "cx": 0.53},
        ]
        curves = pms.compute_curve_metrics(rows)
        self.assertEqual([c["porosity_key"] for c in curves], ["p000_wall", "p274_56011p"])
        self.assertGreater(curves[0]["dmz_dalpha_0_10_per_deg"], 0.0)
        self.assertAlmostEqual(curves[0]["trim_angle_deg"], 42.5, places=6)
        self.assertLess(curves[1]["dmz_dalpha_0_10_per_deg"], 0.0)
        self.assertAlmostEqual(curves[1]["trim_angle_deg"], 0.0, places=6)


class LockingArchiverAndSlurmTests(unittest.TestCase):
    def _populate_dummy_study(self, repo: Path, job_id: str, extra_bytes: int = 0) -> Path:
        study_root = repo / "run" / "porosity_study" / job_id
        cdir = study_root / "cases" / "p000_wall_a00"
        (cdir / "out").mkdir(parents=True)
        (cdir / "case" / "processor0").mkdir(parents=True)
        (cdir / "case" / "constant" / "polyMesh").mkdir(parents=True)
        (cdir / "case" / "dynamicCode").mkdir(parents=True)
        (cdir / "case" / "system").mkdir(parents=True)

        (cdir / "task_meta.json").write_text(json.dumps({"status": "ok", "rc": 0}), encoding="utf-8")
        (cdir / "out" / f"{pms.NAME}.json").write_text(
            json.dumps([{"pass": 1, "cx": 0.61, "cy": 0.0, "mz": 0.0, "cells": 10000}]),
            encoding="utf-8",
        )
        (cdir / "out" / "porosity_zones.json").write_text(
            json.dumps({"summary": {"mz_windward_rim": 0.0}, "bands": []}),
            encoding="utf-8",
        )
        (cdir / "case" / "system" / "fvSolution").write_text("SIMPLE {}\n", encoding="utf-8")
        # Junk that MUST be pruned
        (cdir / "case" / "processor0" / "big.dat").write_bytes(b"X" * 4096)
        (cdir / "case" / "constant" / "polyMesh" / "points").write_bytes(b"Y" * 4096)
        (cdir / "case" / "dynamicCode" / "lib.so").write_bytes(b"Z" * 4096)
        (cdir / "canopy.stl").write_text("solid canopy\nendsolid canopy\n", encoding="utf-8")
        # Top-level Slurm log
        (repo / f"por_mz-{job_id}_0.out").write_text("ok log\n", encoding="utf-8")
        if extra_bytes > 0:
            # Incompressible pseudo-random payload inside an allowed .dat file to force multi-part split
            rng = np.random.default_rng(42)
            blob = rng.integers(0, 256, size=extra_bytes, dtype=np.uint8).tobytes()
            (cdir / "out" / "noise_payload.dat").write_bytes(blob)
        return study_root

    def test_concurrent_finalize_packs_exactly_once(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            job_id = "77701"
            study_root = self._populate_dummy_study(repo, job_id)
            pack_results: list[list[Path] | None] = []
            lock = threading.Lock()

            def worker(tid: int) -> None:
                res = pms.finalize_and_maybe_pack(
                    repo,
                    study_root,
                    job_id,
                    tid,
                    expected_tasks=3,
                    done_record={"task_id": tid, "label": f"t{tid}", "status": "ok", "rc": 0},
                )
                with lock:
                    pack_results.append(res)

            with mock.patch.object(pms, "other_active_array_tasks", return_value=1):
                threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join()

            non_none = [r for r in pack_results if r is not None]
            self.assertEqual(len(non_none), 1)
            zpath = non_none[0][0]
            self.assertTrue(zpath.is_file())
            with zipfile.ZipFile(zpath, "r") as zf:
                names = set(zf.namelist())
                self.assertEqual(names, {f"porosity_{job_id}_data.tar.gz", "SHA256SUMS.txt"})
                inner_bytes = zf.read(f"porosity_{job_id}_data.tar.gz")
                sums_txt = zf.read("SHA256SUMS.txt").decode("utf-8").strip()
                self.assertEqual(sums_txt.split()[0], hashlib.sha256(inner_bytes).hexdigest())
                inner_p = repo / "extracted.tar.gz"
                inner_p.write_bytes(inner_bytes)
                with tarfile.open(inner_p, "r:gz") as tf:
                    members = set(tf.getnames())
                self.assertTrue(any("porosity_moment_summary.csv" in m for m in members))
                self.assertTrue(any("CHAIN_STATUS_porosity_77701.txt" == m for m in members))
                self.assertTrue(any("por_mz-77701_0.out" == m for m in members))
                self.assertFalse(any("processor0" in m or "polyMesh" in m or "dynamicCode" in m or m.endswith(".stl") for m in members))

    def test_squeue_fallback_and_multipart_split(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            job_id = "77702"
            study_root = self._populate_dummy_study(repo, job_id, extra_bytes=120_000)
            with mock.patch.object(pms, "other_active_array_tasks", return_value=0):
                zpaths = pms.finalize_and_maybe_pack(
                    repo,
                    study_root,
                    job_id,
                    task_id=5,
                    expected_tasks=36,  # Simulate earlier tasks OOM-killed
                    done_record={"task_id": 5, "label": "p000_wall_a45", "status": "ok", "rc": 0},
                    limit_bytes=50_000,
                    part_bytes=45_000,
                )
            self.assertIsNotNone(zpaths)
            assert zpaths is not None
            self.assertGreaterEqual(len(zpaths), 3)
            reassembled = bytearray()
            full_sha_comment = None
            for idx, zp in enumerate(zpaths, start=1):
                with zipfile.ZipFile(zp, "r") as zf:
                    self.assertIsNone(zf.testzip())
                    pname = f"porosity_{job_id}_data.tar.gz.part{idx:03d}"
                    sname = f"SHA256SUMS_porosity_{job_id}_part{idx:03d}.txt"
                    self.assertEqual(set(zf.namelist()), {pname, sname})
                    pbytes = zf.read(pname)
                    stxt = zf.read(sname).decode("utf-8").splitlines()
                    self.assertEqual(stxt[0].split()[0], hashlib.sha256(pbytes).hexdigest())
                    full_sha_comment = stxt[1].split()[-2]
                    reassembled.extend(pbytes)
            self.assertEqual(hashlib.sha256(bytes(reassembled)).hexdigest(), full_sha_comment)

    @unittest.skipIf(os.name == "nt", "POSIX process group SIGTERM check runs on Linux/WSL")
    def test_sigterm_stops_child_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "child.log"
            term_flag = {"triggered": False}

            def trigger() -> None:
                time.sleep(0.6)
                term_flag["triggered"] = True

            th = threading.Thread(target=trigger)
            th.start()
            rc = pms.run_child_with_sigterm(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                cwd=Path(td),
                env=dict(os.environ),
                log_path=log_p,
                term_flag=term_flag,
            )
            th.join()
            self.assertEqual(rc, 143)

    def test_slurm_wrapper_governance_rules(self) -> None:
        slurm_p = REPO / "cluster" / "porosity_moment_study.slurm"
        raw = slurm_p.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM not allowed")
        self.assertNotIn(b"\r\n", raw, "CRLF not allowed in Slurm script")
        text = raw.decode("utf-8")
        self.assertNotIn("--mem", text, "Do not set #SBATCH --mem= on compute1")
        self.assertIn("#SBATCH -p compute1", text)
        self.assertIn("#SBATCH -N 1", text)
        self.assertIn("#SBATCH -n 72", text)
        self.assertIn("#SBATCH --array=0-35%3", text)
        self.assertIn("#SBATCH -t 2-00:00:00", text)
        self.assertIn("#SBATCH --signal=B:TERM@300", text)
        self.assertIn("exec \"$P\" -B -u \"$B/coupled/porosity_moment_study.py\"", text)
        self.assertNotIn("file:" + "///", text)

    def test_discover_reference_accepts_direct_npy_and_validation_setup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            direct = repo / "custom_a00.npy"
            np.save(direct, np.zeros((10, 3)))
            self.assertEqual(pms.discover_reference_8928(repo, str(direct)), direct.resolve())

            val_a00 = repo / "run" / "validation_all" / "9393" / "05_fixed_shape_m15" / "setup" / "reference_a00.npy"
            val_a00.parent.mkdir(parents=True)
            np.save(val_a00, np.zeros((10, 3)))
            self.assertEqual(pms.discover_reference_8928(repo, None), val_a00.resolve())


if __name__ == "__main__":
    unittest.main()
