"""Unit tests for the article follow-up cluster suite (CFD topology gate + M1..M9 studies)."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "coupled"))
sys.path.insert(0, str(ROOT / "cluster"))

import article_followup_runner as afr  # noqa: E402
import mesh_preflight as mp  # noqa: E402
from round_flight_6dof import followup_studies as fs  # noqa: E402


def _make_paired_poly_mesh(case_dir: Path, *, break_parity: bool = False) -> None:
    pm = case_dir / "constant" / "polyMesh"
    pm.mkdir(parents=True, exist_ok=True)
    # 4 points -> 2 triangular faces on canopy and 2 reversed twins on canopy_slave
    (pm / "points").write_text(
        "FoamFile { version 2.0; format ascii; class vectorField; object points; }\n"
        "4\n(\n(0 0 0)\n(1 0 0)\n(0 1 0)\n(1 1 0)\n)\n",
        encoding="ascii",
    )
    slave_second = "3(3 1 2)" if not break_parity else "3(0 1 3)"
    (pm / "faces").write_text(
        "FoamFile { version 2.0; format ascii; class faceList; object faces; }\n"
        f"4\n(\n3(0 1 2)\n3(1 3 2)\n3(2 1 0)\n{slave_second}\n)\n",
        encoding="ascii",
    )
    n_slave = 2
    (pm / "boundary").write_text(
        "FoamFile { version 2.0; format ascii; class polyBoundaryMesh; object boundary; }\n"
        "2\n(\n"
        "  canopy { type wall; nFaces 2; startFace 0; }\n"
        f"  canopy_slave {{ type wall; nFaces {n_slave}; startFace 2; }}\n"
        ")\n",
        encoding="ascii",
    )


class TestMeshPreflightGateModes(unittest.TestCase):
    def _run_audit(self, check_mesh_stdout: str, *, gate_mode: str, break_parity: bool = False) -> tuple[int, dict]:
        with tempfile.TemporaryDirectory() as td:
            case = Path(td) / "case"
            arch = Path(td) / "arch"
            _make_paired_poly_mesh(case, break_parity=break_parity)
            fake = subprocess.CompletedProcess(
                args=["checkMesh"], returncode=0, stdout=check_mesh_stdout.encode("utf-8"),
            )
            with mock.patch.object(mp.subprocess, "run", return_value=fake):
                rc = mp.audit(case, arch, gate_mode=gate_mode)
            data = json.loads((arch / "mesh_gate.json").read_text(encoding="utf-8"))
            return rc, data

    def test_strict_vs_topology_on_snappy_baffle_warnings(self) -> None:
        snappy_out = (
            "Checking topology...\n"
            "    Number of regions: 1 (OK).\n"
            "Checking geometry...\n"
            "    Min volume = 1.304e-06. Max volume = 0.08.\n"
            "    Mesh non-orthogonality Max: 64.65 average: 8.1\n"
            " ***Max skewness = 6.51, 7 highly skew faces detected\n"
            " ***Concave cells (using face planes) found, number of cells: 14315\n"
            "Failed 2 mesh checks.\n"
        )
        rc_s, d_s = self._run_audit(snappy_out, gate_mode="strict")
        self.assertEqual(rc_s, 1)
        self.assertFalse(d_s["passed"])
        self.assertEqual(d_s["gate_mode"], "strict")

        rc_t, d_t = self._run_audit(snappy_out, gate_mode="topology")
        self.assertEqual(rc_t, 0)
        self.assertTrue(d_t["passed"])
        self.assertEqual(d_t["exact_pairs"], 2)
        self.assertEqual(d_t["gate_mode"], "topology")
        self.assertAlmostEqual(d_t["max_nonorth_deg"], 64.65, places=2)
        self.assertAlmostEqual(d_t["max_skewness"], 6.51, places=2)

    def test_topology_still_rejects_broken_parity_regions_and_severe_quality(self) -> None:
        good_topo = (
            "    Number of regions: 1 (OK).\n"
            "    Min volume = 2.0e-06.\n"
            "    Mesh non-orthogonality Max: 60.0 average: 7.0\n"
            "    Max skewness = 5.0\n"
            "Failed 1 mesh checks.\n"
        )
        # Unpaired faces must fail
        rc_p, d_p = self._run_audit(good_topo, gate_mode="topology", break_parity=True)
        self.assertEqual(rc_p, 1)
        self.assertFalse(d_p["passed"])

        # Disconnected region must fail
        rc_r, _ = self._run_audit(good_topo.replace("regions: 1", "regions: 2"), gate_mode="topology")
        self.assertEqual(rc_r, 1)

        # Excessive non-orthogonality >= 75 must fail
        rc_n, _ = self._run_audit(good_topo.replace("Max: 60.0", "Max: 76.2"), gate_mode="topology")
        self.assertEqual(rc_n, 1)

        # Excessive skewness >= 15 must fail
        rc_k, _ = self._run_audit(good_topo.replace("skewness = 5.0", "skewness = 16.4"), gate_mode="topology")
        self.assertEqual(rc_k, 1)

        # Clean Mesh OK passes both strict and topology
        clean_ok = (
            "    Number of regions: 1 (OK).\n"
            "    Min volume = 2.0e-06.\n"
            "Mesh OK.\n"
        )
        self.assertEqual(self._run_audit(clean_ok, gate_mode="strict")[0], 0)
        self.assertEqual(self._run_audit(clean_ok, gate_mode="topology")[0], 0)

    def test_cs_py_exposes_mesh_gate_option(self) -> None:
        cs_text = (ROOT / "coupled" / "cs.py").read_text(encoding="utf-8")
        known = set(re.findall(r"""["'](--[\w-]+)["']""", cs_text))
        self.assertIn("--mesh-gate", known)
        self.assertIn("--gate-mode=", cs_text)


class TestFollowupDispatcherAndArchiver(unittest.TestCase):
    def test_task_matrix_34_unique_and_zero_duplicates(self) -> None:
        tasks = afr.build_tasks()
        self.assertEqual(len(tasks), 34)
        labels = [t.label for t in tasks]
        self.assertEqual(len(labels), len(set(labels)))
        # First 4 tasks are dynamics blocks
        self.assertEqual([t.label for t in tasks[:4]], list(fs.TASK_NAMES))
        self.assertTrue(all(t.kind == "dynamics" for t in tasks[:4]))
        self.assertTrue(all(t.kind == "cfd" for t in tasks[4:]))

        # Must NOT re-run already completed cases from 9296/9393/9394
        for done_case in ("w1b_a50_neutral_000", "w3a_a30_v15_neutral", "w3a_a40_v15_neutral", "w3c_a00_urans_2s"):
            self.assertNotIn(done_case, labels)

        # All 29 sector-pull CFD tasks must carry --mesh-gate=topology
        topo_count = 0
        for t in tasks[4:]:
            argv = afr.build_task_argv(t, sys.executable, ROOT, Path("/tmp/w"), 72)
            patch_arg = next(a for a in argv if a.startswith("--patch="))
            patches = set(patch_arg.split("=", 1)[1].split(","))
            if {"nos6", "sector_pull"}.issubset(patches):
                self.assertIn("--mesh-gate=topology", argv, t.label)
                topo_count += 1
        self.assertEqual(topo_count, 29)

    def test_autopack_single_and_multivolume_with_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            cdir = repo / "run/article_followup/8888/wave2b/w2b_a30_left6_200"
            (cdir / "out").mkdir(parents=True)
            (cdir / "processor0/100").mkdir(parents=True)
            (cdir / "constant/polyMesh").mkdir(parents=True)
            (cdir / "out/nos6_held.json").write_text('[{"Cx":0.61}]\n', encoding="utf-8")
            (cdir / "out/nos6_held.НЕСОШЁЛСЯ").write_text("check\n", encoding="utf-8")
            (cdir / "driver.log").write_text("ok\n", encoding="utf-8")
            (cdir / "processor0/100/U").write_text("heavy" * 200, encoding="utf-8")
            (cdir / "constant/polyMesh/points").write_text("heavy" * 200, encoding="utf-8")
            (cdir / "canopy.stl").write_text("solid\n", encoding="utf-8")
            ddir = repo / "run/article_followup/8888/dynamics/dyn_mc_guidance"
            ddir.mkdir(parents=True)
            (ddir / "mc_summary_table.csv").write_text("cfg,cep50_m\nM4,15.2\n", encoding="utf-8")
            (repo / "art_fup-8888_0.out").write_text("slurm log\n", encoding="utf-8")

            # Task 0 of 2 does NOT pack yet
            p0 = afr.maybe_finalize_and_pack(
                repo=repo, job_id="8888", tag="t8888",
                task_record={"task_id": 0, "label": "dyn_mc_guidance", "status": "ok", "rc": 0, "elapsed_s": 1.2, "host": "h", "cores": 72},
                expected_tasks=2, limit_bytes=32_000_000, part_bytes=31_000_000, include_vtp=False, pack_every_task=False,
            )
            self.assertFalse(p0)

            # Task 1 of 2 triggers single-zip mail archive
            p1 = afr.maybe_finalize_and_pack(
                repo=repo, job_id="8888", tag="t8888",
                task_record={"task_id": 1, "label": "w2b_a30_left6_200", "status": "ok", "rc": 0, "elapsed_s": 2.3, "host": "h", "cores": 72},
                expected_tasks=2, limit_bytes=32_000_000, part_bytes=31_000_000, include_vtp=False, pack_every_task=False,
            )
            self.assertTrue(p1)
            zp = repo / "transfer_t8888/t8888_mail.zip"
            self.assertTrue(zp.is_file())
            with zipfile.ZipFile(zp) as zf:
                self.assertEqual(sorted(zf.namelist()), ["SHA256SUMS.txt", "t8888_data.tar.gz"])
                exp_sha, fn = zf.read("SHA256SUMS.txt").decode("utf-8").strip().split()
                raw = zf.read(fn)
                self.assertEqual(hashlib.sha256(raw).hexdigest(), exp_sha)
                tp = repo / fn
                tp.write_bytes(raw)
            with tarfile.open(tp, "r:gz") as tf:
                names = set(tf.getnames())
            self.assertIn("run/article_followup/8888/wave2b/w2b_a30_left6_200/out/nos6_held.json", names)
            self.assertIn("run/article_followup/8888/wave2b/w2b_a30_left6_200/out/nos6_held.НЕСОШЁЛСЯ", names)
            self.assertIn("run/article_followup/8888/dynamics/dyn_mc_guidance/mc_summary_table.csv", names)
            self.assertIn("art_fup-8888_0.out", names)
            self.assertIn("CHAIN_STATUS_t8888.txt", names)
            for forbidden in ("processor0", "polyMesh", "canopy.stl"):
                self.assertFalse(any(forbidden in n for n in names), forbidden)

            # Multi-volume split verification (reassemble & check SHA-256)
            (ddir / "payload_blob.csv").write_text("\n".join(f"row_{i},{i*3.14159:.5f}" for i in range(600)) + "\n", encoding="utf-8")
            zips = afr.build_archive(repo=repo, job_id="8888", tag="mv8888", limit_bytes=2000, part_bytes=1200, include_vtp=False)
            self.assertGreaterEqual(len(zips), 2)
            assembled = bytearray()
            full_sha_expected = ""
            for idx, zpart in enumerate(zips, start=1):
                with zipfile.ZipFile(zpart) as zf:
                    sname = f"SHA256SUMS_mv8888_part{idx:03d}.txt"
                    pname = f"mv8888_data.tar.gz.part{idx:03d}"
                    self.assertEqual(sorted(zf.namelist()), sorted([sname, pname]))
                    slines = zf.read(sname).decode("utf-8").splitlines()
                    if not full_sha_expected:
                        full_sha_expected = slines[0].split()[3]
                    part_sha_exp, _ = slines[1].split()
                    chunk = zf.read(pname)
                    self.assertEqual(hashlib.sha256(chunk).hexdigest(), part_sha_exp)
                    assembled.extend(chunk)
            self.assertEqual(hashlib.sha256(bytes(assembled)).hexdigest(), full_sha_expected)


class TestDynamicsSmokeStudies(unittest.TestCase):
    def test_all_four_smoke_studies(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            r0 = fs.run_dyn_mc_guidance(out / "mc", workers=2, smoke=True)
            self.assertIn("pe_cfd_M4_kirch", r0["summary"])
            self.assertIn("pd_cfd_M4_kirch", r0["summary"])
            self.assertTrue((out / "mc/mc_summary_table.csv").is_file())

            r1 = fs.run_dyn_sensitivity_validation(out / "sens", workers=2, smoke=True)
            self.assertGreaterEqual(len(r1["lateral_spin"]), 3)
            self.assertGreaterEqual(len(r1["added_mass_uncertainty"]), 6)
            self.assertGreaterEqual(len(r1["physical_validation"]["dimensionless_benchmarks"]), 3)

            r2 = fs.run_dyn_m9_stability_map(out / "m9", workers=2, smoke=True)
            self.assertGreater(r2["total_runs"], 0)
            self.assertTrue((out / "m9/m9_shilov_analytical.csv").is_file())

            r3 = fs.run_dyn_12dof_snap_map(out / "snap", workers=2, smoke=True)
            self.assertGreater(r3["max_snap_load_g"], 1.0)
            self.assertTrue((out / "snap/snap_slack_stiffness_map.csv").is_file())


if __name__ == "__main__":
    unittest.main()
