"""Unit and integration tests for coupled/porosity_v2_study.py, coupled/urans_controls.py, and Slurm wrapper."""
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
import porosity_v2_study as pv2  # noqa: E402
import urans_controls as uc  # noqa: E402


def _write_minimal_vtp(
    path: Path,
    points: np.ndarray,
    quads: np.ndarray,
    pressure: np.ndarray,
    field_name: str = "p",
) -> None:
    pts_s = " ".join(f"{v:.12g}" for v in points.ravel())
    conn_s = " ".join(str(int(i)) for i in quads.ravel())
    offs_s = " ".join(str(4 * (i + 1)) for i in range(len(quads)))
    p_s = " ".join(f"{v:.12g}" for v in pressure.ravel())
    xml = f'''<?xml version="1.0"?>
<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">
  <PolyData>
    <Piece NumberOfPoints="{len(points)}" NumberOfPolys="{len(quads)}">
      <CellData Scalars="{field_name}">
        <DataArray type="Float64" Name="{field_name}" format="ascii">{p_s}</DataArray>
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


class PorosityV2MatrixTests(unittest.TestCase):
    def test_11_task_matrix_structure(self) -> None:
        tasks = pv2.build_v2_tasks()
        self.assertEqual(len(tasks), 11)
        self.assertEqual([t.index for t in tasks], list(range(11)))
        self.assertEqual(len({t.task_id for t in tasks}), 11)

        groups = [t.group for t in tasks]
        self.assertEqual(groups[:4], ["zonal", "zonal", "zonal", "zonal"])
        self.assertEqual(groups[4], "retry")
        self.assertEqual(groups[5:9], ["fsi", "fsi", "fsi", "fsi"])
        self.assertEqual(groups[9:11], ["urans", "urans"])

        # Zonal cases keep VTP by default; others do not
        self.assertEqual([t.pack_vtp_default for t in tasks[:4]], [True, True, True, True])
        self.assertFalse(any(t.pack_vtp_default for t in tasks[4:]))

        # FSI cases are deformable (fixed_shape=False, 8 passes) on 30 & 120 CFM
        for t in tasks[5:9]:
            self.assertFalse(t.fixed_shape)
            self.assertEqual(t.passes, 8)
            self.assertIn(t.porosity_key, {"p030_cfm", "p120_cfm"})

        # URANS cases have no steady --relax and are fixed shape
        for t in tasks[9:11]:
            self.assertTrue(t.is_urans)
            self.assertTrue(t.fixed_shape)
            self.assertIsNone(t.default_relax)

    def test_urans_forbids_steady_relax_and_steady_enforces_mod8(self) -> None:
        tasks = pv2.build_v2_tasks()
        with self.assertRaises(ValueError):
            pv2.build_v2_cs_command(REPO, sys.executable, tasks[9], Path("seed.npy"), relax_override=0.5)
        with self.assertRaises(ValueError):
            pv2.build_v2_cs_command(REPO, sys.executable, tasks[0], Path("seed.npy"), iters=2500)
        with self.assertRaises(ValueError):
            uc.parse_bounded_float("1.5", "--urans-max-co", hi=1.0)
        with self.assertRaises(ValueError):
            uc.parse_bounded_int("0", "--urans-outer", lo=1, hi=6)


class CsPatchCompatibilityV2Tests(unittest.TestCase):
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
        compile(src, "patched_coupled_v2.py", "exec")
        return src

    def test_all_three_groups_compile_through_cs_py(self) -> None:
        tasks = pv2.build_v2_tasks()
        # Test representative tasks across all 4 kinds: zonal wall, retry porous, FSI porous, URANS porous
        for task in (tasks[0], tasks[3], tasks[4], tasks[5], tasks[8], tasks[9], tasks[10]):
            cmd = pv2.build_v2_cs_command(
                REPO,
                sys.executable,
                task,
                Path("dummy_seed.npy"),
                mesh_factor=1.25,
                iters=2400,
            )
            cs_argv = cmd[cmd.index(str(COUPLED / "cs.py")) :]
            if task.is_urans:
                self.assertFalse(any(a.startswith("--relax=") for a in cs_argv))
            src = self._compile_cs_source(cs_argv)
            self.assertIn("type yPlus;", src)
            self.assertIn("checkMesh -allTopology -allGeometry", src)
            if task.is_urans:
                self.assertIn("application pimpleFoam;", src)
                self.assertIn("maxCo 0.25;", src)
                self.assertIn("maxDeltaT 0.001;", src)
                self.assertIn("deltaT 0.0001;", src)
                self.assertIn("PIMPLE { nOuterCorrectors 2; nCorrectors 2; nNonOrthogonalCorrectors 1; }", src)
                self.assertIn("UMean" if "UMean" in src else "U {{ mean on;", src)
                self.assertIn("{FABRIC_U}", src)
            elif task.group == "fsi":
                self.assertIn("if steady >= 2 and step >= PASSES:", src)
                self.assertIn('relaxationFactors { equations { ".*" 0.5; } }', src)
                self.assertIn("{FABRIC_U}", src)
            elif task.group == "retry":
                self.assertIn('relaxationFactors { equations { ".*" 0.35; } }', src)
                self.assertIn("{FABRIC_U}", src)
            elif task.canopy_model == "wall":
                self.assertIn('".*canopy.*" {{ type noSlip; }}', src)

    def test_urans_controls_rejects_steady_mode(self) -> None:
        argv = [
            str(COUPLED / "cs.py"),
            pms.NAME, "0", "0", "2400", "1", "seed.npy",
            "--patch=nos6,cords,validation_flags,urans_controls",
            "--cord-mm=3.2", "--fixed-shape", "--urans-max-co=0.25",
        ]
        with self.assertRaises(SystemExit):
            self._compile_cs_source(argv)


class UransAndZonalDiagnosticsTests(unittest.TestCase):
    def test_weighted_stats_adaptive_steps(self) -> None:
        # Constant signal y(t) = 2.0 on [0, 2] with non-uniform dt
        pts = [(0.0, 2.0), (0.3, 2.0), (0.9, 2.0), (1.0, 2.0), (1.15, 2.0), (1.7, 2.0), (2.0, 2.0)]
        st = pv2.weighted_stats(pts, 1.0, 2.0)
        self.assertAlmostEqual(st["mean"], 2.0, places=12)
        self.assertAlmostEqual(st["std"], 0.0, places=12)

        # Linear ramp y(t) = t on [0, 2]: mean on [1, 2] is 1.5, std = 1/sqrt(12)
        pts_lin = [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (1.2, 1.2), (1.85, 1.85), (2.0, 2.0)]
        st2 = pv2.weighted_stats(pts_lin, 1.0, 2.0)
        self.assertAlmostEqual(st2["mean"], 1.5, places=12)
        self.assertAlmostEqual(st2["std"], 1.0 / (12.0 ** 0.5), places=12)

    def test_analyze_canopy_zones_reads_pmean_from_urans_vtp(self) -> None:
        from nos6_geometry import closed_circular

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            mesh = closed_circular(pms.D0, pms.D0, gores=16, rings=4, line_stride=4, shear_ratio=0.02)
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

            rim_pt = pos[mesh.skirt].mean(axis=0)
            master_q, slave_q = [], []
            for q_idx in mesh.quads:
                poly = pos[q_idx]
                mid = poly.mean(axis=0)
                n_vec = np.cross(poly[1] - poly[0], poly[2] - poly[0])
                q_out = q_idx[::-1] if float(n_vec @ (mid - rim_pt)) < 0 else q_idx
                master_q.append(q_out)
                slave_q.append(q_out[::-1])
            master_q = np.asarray(master_q, dtype=np.int64)
            slave_q = np.asarray(slave_q, dtype=np.int64)

            kin = 0.5 * pms.SPEED ** 2
            p_m = np.full(len(master_q), 0.75 * kin)
            p_s = np.full(len(master_q), -0.45 * kin)
            sp_dir = pass_dir / "postProcessing" / "surfacePressure" / "2"
            _write_minimal_vtp(sp_dir / "master.vtp", pos, master_q, p_m, field_name="pMean")
            _write_minimal_vtp(sp_dir / "slave.vtp", pos, slave_q, p_s, field_name="pMean")

            row = {"pass": 1, "gores": 16, "rings": 4, "stride": 4, "lines": pms.D0, "D0": pms.D0, "hold": 30.0}
            zsum, zbands = pms.analyze_canopy_zones(work, row)
            self.assertAlmostEqual(zsum["paired_area_fraction"], 1.0, places=6)
            self.assertAlmostEqual(zsum["dcp_mean"], 1.20, places=6)
            self.assertEqual(len(zbands), 10)

    def test_analyze_urans_case_with_forces_and_log(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            fdir = cdir / "fields" / pms.NAME / "pass01" / "postProcessing" / "forces" / "0"
            fdir.mkdir(parents=True)
            (cdir / "case").mkdir(parents=True)

            q = 0.5 * pms.RHO * pms.SPEED ** 2
            qs = q * pms.S0
            qsd = qs * pms.D0
            # Constant Cx=0.56, Cy_native=0.22, mz=-0.09
            fz = 0.56 * qs
            fx = 0.22 * qs
            my = -0.09 * qsd
            f_lines = ["# Time total pressure viscous"]
            m_lines = ["# Time total pressure viscous"]
            log_lines = []
            for i in range(1, 21):
                t = 0.1 * i
                f_lines.append(f"{t:.4f} ({fx:.6f} 0 {fz:.6f}) ({fx:.6f} 0 {fz:.6f}) (0 0 0)")
                m_lines.append(f"{t:.4f} (0 {my:.6f} 0) (0 {my:.6f} 0) (0 0 0)")
                log_lines.append(f"Time = {t:.4f}\nCourant Number mean: 0.02 max: 0.24")
            (fdir / "force.dat").write_text("\n".join(f_lines) + "\n", encoding="utf-8")
            (fdir / "moment.dat").write_text("\n".join(m_lines) + "\n", encoding="utf-8")
            (cdir / "case" / "log.simpleFoam").write_text("\n".join(log_lines) + "\nEnd\n", encoding="utf-8")

            row = {"pass": 1, "cord_cx": 0.010, "cord_cy": 0.005, "cord_mz": -0.004}
            rep = pv2.analyze_urans_case(cdir, row, duration=2.0)
            self.assertEqual(rep["steps"], 20)
            self.assertAlmostEqual(rep["max_logged_Courant"], 0.24, places=6)
            self.assertAlmostEqual(rep["totals"]["urans_cx_canopy"], 0.56, places=6)
            self.assertAlmostEqual(rep["totals"]["urans_cx_total"], 0.57, places=6)
            self.assertAlmostEqual(rep["totals"]["urans_mz_canopy"], -0.09, places=6)
            self.assertAlmostEqual(rep["totals"]["urans_mz_total"], -0.094, places=6)

    def test_audit_fsi_passes_reads_ratio_seen_and_detects_self_intersection(self) -> None:
        from nos6_geometry import closed_circular

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            mesh = closed_circular(pms.D0, pms.D0, gores=16, rings=4, line_stride=4, shear_ratio=0.02)
            # Clean convex hemisphere: zero intersections
            clean = mesh.position.copy()
            clean[mesh.confluence[0]] = [0.0, 0.0, 0.0]
            for r_idx in range(5):
                phi = (r_idx / 4.0) * (0.48 * np.pi)
                z = 2.5 + 1.0 * np.cos(phi)
                rad = 1.0 * np.sin(phi)
                for g_idx in range(16):
                    th = 2.0 * np.pi * g_idx / 16.0
                    clean[r_idx * 16 + g_idx] = [rad * np.cos(th), rad * np.sin(th), z]
            # Folded shape: invert one rim node across opposite side -> guaranteed self-intersection
            folded = clean.copy()
            folded[mesh.skirt[0]] = [-1.2, 0.0, 2.8]

            for pno, arr in ((1, clean), (2, folded)):
                pdir = cdir / "fields" / pms.NAME / f"pass{pno:02d}"
                pdir.mkdir(parents=True)
                np.save(pdir / "input_shape.npy", arr)
            (cdir / "out").mkdir(parents=True)
            np.save(cdir / "out" / f"{pms.NAME}.npy", folded)

            hrows = [
                {"pass": 1, "gores": 16, "rings": 4, "stride": 4, "lines": pms.D0, "D0": pms.D0,
                 "ratio_seen": 0.66, "cx": 0.62, "cy": 0.25, "mz": 0.020},
                {"pass": 2, "gores": 16, "rings": 4, "stride": 4, "lines": pms.D0, "D0": pms.D0,
                 "ratio_seen": 0.64, "cx": 0.60, "cy": 0.24, "mz": 0.015},
            ]
            aud = pv2.audit_fsi_passes(cdir, hrows)
            self.assertEqual(aud["passes_audited"], 2)
            self.assertFalse(aud["passes"][0]["has_self_intersection"])
            self.assertTrue(aud["passes"][1]["has_self_intersection"])
            self.assertGreater(aud["max_intersection_length_mm"], 10.0)
            self.assertAlmostEqual(aud["second_half_dp_d0_mean"], 0.64, places=6)
            self.assertAlmostEqual(aud["second_half_mz_mean"], 0.015, places=6)


class LockingArchiverAndSlurmV2Tests(unittest.TestCase):
    def _populate_dummy_v2(self, repo: Path, job_id: str, extra_bytes: int = 0) -> Path:
        study_root = repo / "run" / pv2.STUDY_DIR_NAME / job_id
        for tid in ("zonal_p000_a30", "fsi_p030_a30"):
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
            (cut / "plane.vtp").write_text("BIG CUT SHOULD BE PRUNED", encoding="utf-8")

            (cdir / "task_meta.json").write_text(json.dumps({"status": "ok", "rc": 0}), encoding="utf-8")
            (cdir / "out" / f"{pms.NAME}.json").write_text(
                json.dumps([{"pass": 1, "cx": 0.61, "cy": 0.39, "mz": 0.035, "cells": 980000}]),
                encoding="utf-8",
            )
            (cdir / "out" / "porosity_zones.json").write_text(
                json.dumps({"summary": {"mz_windward_rim": 0.01}, "bands": []}),
                encoding="utf-8",
            )
            (cdir / "case" / "system" / "fvSolution").write_text("SIMPLE {}\n", encoding="utf-8")
            (cdir / "case" / "processor0" / "big.dat").write_bytes(b"X" * 4096)
            (cdir / "case" / "constant" / "polyMesh" / "points").write_bytes(b"Y" * 4096)
            (cdir / "case" / "dynamicCode" / "lib.so").write_bytes(b"Z" * 4096)
            (cdir / "canopy.stl").write_text("solid canopy\nendsolid canopy\n", encoding="utf-8")

        (repo / f"por_v2-{job_id}_0.out").write_text("ok log\n", encoding="utf-8")
        if extra_bytes > 0:
            rng = np.random.default_rng(123)
            blob = rng.integers(0, 256, size=extra_bytes, dtype=np.uint8).tobytes()
            (study_root / "cases" / "zonal_p000_a30" / "out" / "payload.dat").write_bytes(blob)
        return study_root

    def test_zonal_vtp_kept_non_zonal_vtp_and_junk_pruned(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            job_id = "88801"
            study_root = self._populate_dummy_v2(repo, job_id)
            zips = pv2.build_v2_archive(repo, study_root, job_id, f"porosity_v2_{job_id}")
            self.assertEqual(len(zips), 1)
            zpath = zips[0]
            self.assertTrue(zpath.is_file())
            self.assertEqual(zpath.parent.name, f"transfer_porosity_v2_{job_id}")

            with zipfile.ZipFile(zpath, "r") as zf:
                names = set(zf.namelist())
                inner_name = f"porosity_v2_{job_id}_data.tar.gz"
                self.assertEqual(names, {inner_name, "SHA256SUMS.txt"})
                inner_bytes = zf.read(inner_name)
                sha_got = hashlib.sha256(inner_bytes).hexdigest()
                self.assertEqual(zf.read("SHA256SUMS.txt").decode("utf-8").split()[0], sha_got)

                inner_path = Path(td) / inner_name
                inner_path.write_bytes(inner_bytes)
                with tarfile.open(inner_path, "r:gz") as tf:
                    members = set(tf.getnames())
            # Zonal VTP kept; non-zonal VTP excluded; cut/processor/polyMesh/stl excluded
            self.assertTrue(any("zonal_p000_a30" in m and m.endswith("master.vtp") for m in members))
            self.assertFalse(any("fsi_p030_a30" in m and m.endswith("master.vtp") for m in members))
            self.assertFalse(any("plane.vtp" in m for m in members))
            self.assertFalse(any("processor0" in m for m in members))
            self.assertFalse(any("polyMesh" in m for m in members))
            self.assertFalse(any(m.endswith(".stl") for m in members))
            self.assertTrue(any(m.endswith("porosity_v2_summary.csv") for m in members))

    def test_concurrent_finalize_and_squeue_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            job_id = "88802"
            study_root = self._populate_dummy_v2(repo, job_id)
            results: list[list[Path] | None] = []
            lock = threading.Lock()

            def worker(tid: int) -> None:
                res = pv2.finalize_v2_and_maybe_pack(
                    repo, study_root, job_id, tid, 4,
                    {"task_id": tid, "label": f"t{tid}", "group": "zonal", "status": "ok", "rc": 0},
                )
                with lock:
                    results.append(res)

            with mock.patch.object(pms, "other_active_array_tasks", return_value=None):
                threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join()

            packed = [r for r in results if r is not None]
            self.assertEqual(len(packed), 1)
            self.assertTrue((study_root / ".state" / ".packed").is_file())

    def test_multipart_split_and_reassembly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            job_id = "88803"
            study_root = self._populate_dummy_v2(repo, job_id, extra_bytes=220_000)
            zips = pv2.build_v2_archive(
                repo, study_root, job_id, f"porosity_v2_{job_id}",
                limit_bytes=80_000, part_bytes=70_000,
            )
            self.assertGreaterEqual(len(zips), 3)
            reassembled = bytearray()
            full_sha_expected = None
            for idx, zp in enumerate(zips, start=1):
                with zipfile.ZipFile(zp, "r") as zf:
                    pname = f"porosity_v2_{job_id}_data.tar.gz.part{idx:03d}"
                    sname = f"SHA256SUMS_porosity_v2_{job_id}_part{idx:03d}.txt"
                    self.assertEqual(set(zf.namelist()), {pname, sname})
                    pbytes = zf.read(pname)
                    stxt = zf.read(sname).decode("utf-8").splitlines()
                    self.assertEqual(stxt[0].split()[0], hashlib.sha256(pbytes).hexdigest())
                    m = re.search(r":\s+([0-9a-f]{64})\s+", stxt[1])
                    self.assertIsNotNone(m)
                    full_sha_expected = m.group(1)
                    reassembled.extend(pbytes)
            self.assertEqual(hashlib.sha256(bytes(reassembled)).hexdigest(), full_sha_expected)

    def test_slurm_script_governance(self) -> None:
        slurm_path = REPO / "cluster" / "porosity_v2_study.slurm"
        raw = slurm_path.read_bytes()
        self.assertNotIn(b"\r\n", raw, "Slurm script must use UNIX LF")
        txt = raw.decode("utf-8")
        self.assertIn("#SBATCH -p compute1", txt)
        self.assertIn("#SBATCH -N 1", txt)
        self.assertIn("#SBATCH -n 72", txt)
        self.assertIn("#SBATCH --array=0-10%3", txt)
        self.assertIn("#SBATCH -t 2-00:00:00", txt)
        self.assertIn("#SBATCH --signal=B:TERM@300", txt)
        code_only = "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith("#"))
        self.assertNotIn("--mem", txt)
        self.assertNotIn("git pull", code_only)
        self.assertNotIn("chmod +x", code_only)
        self.assertIn("coupled/porosity_v2_study.py", txt)
        self.assertIn("coupled/urans_controls.py", txt)


if __name__ == "__main__":
    unittest.main()
