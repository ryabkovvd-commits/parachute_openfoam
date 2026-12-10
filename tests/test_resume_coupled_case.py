"""Unit and E2E tests for cluster/resume_coupled_case.py and .slurm."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
import zipfile

REPO = Path(__file__).resolve().parents[1]
CLUSTER = REPO / "cluster"
if str(CLUSTER) not in sys.path:
    sys.path.insert(0, str(CLUSTER))

import resume_coupled_case as rcc  # noqa: E402


def _make_interrupted_case(repo: Path, *, passes_done: int = 5, angle: float = 49.0) -> Path:
    case = repo / "run/validation_all/9296/06_refine_45_50/a49"
    (case / "out").mkdir(parents=True)
    (case / "code").mkdir(parents=True)
    (case / "case/constant/polyMesh").mkdir(parents=True)
    (case / "case/constant/triSurface").mkdir(parents=True)
    (case / "case/processor0/3000").mkdir(parents=True)
    (case / "case/system").mkdir(parents=True)
    (case / "case/postProcessing/surfacePressure/3000").mkdir(parents=True)

    cs_stub = case / "code/cs.py"
    cs_stub.write_text("# frozen cs.py stub\n", encoding="utf-8")
    cs_sha = rcc.sha256_file(cs_stub)

    cfg = {
        "physics": {
            "D0": 2.763953195770684,
            "lines": 2.763953195770684,
            "V": 30.0,
            "rho": 1.225,
            "nu": 1.46e-5,
            "gores": 96,
            "rings": 12,
            "stride": 4,
            "shear": 0.02,
            "hold": angle,
            "attitude": "legacy",
            "stroke": 0.0,
            "pulled": 0,
            "turbulence_length": 1.24,
            "turbulence_intensity": 0.01,
            "flags": {
                "--patch": "nos6,cords,validation_flags",
                "--cord-mm": "3.2",
                "--cord-cd": "1.2",
                "--угол": str(int(angle)),
                "--полотнищ": "96",
                "--шаг": "4",
                "--сдвиг": "0.02",
                "--attitude": "legacy",
                "--mz-tol": "0.001",
                "--mz-rel-tol": "0.02",
                "--mesh": "1.5",
                "--relax": "0.5",
                "--non-ortho": "2",
                "--turbulence-length": "1.24",
                "--pressure-gradient": "default",
                "--write-yplus": "",
                "--write-checkmesh": "",
                "--V": "30",
                "--nu": "1.46e-5",
            },
        },
        "source_sha256": {"cs.py": cs_sha},
    }
    (case / "out/nos6_held_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    rows = [
        {
            "pass": i,
            "iters": 3000,
            "cx": 0.55,
            "cy": 0.60,
            "mz": 0.004,
            "shape_tolerance": 0.03,
            "cx_tol": 0.003,
        }
        for i in range(1, passes_done + 1)
    ]
    (case / "out/nos6_held.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (case / "out/nos6_held_shape.npy").write_bytes(b"FAKE_NPY_SHAPE")
    (case / "out/nos6_held.НЕСОШЁЛСЯ").write_text('{"pass": 5}\n', encoding="utf-8")
    (case / "solve.log").write_text("previous solve log\n", encoding="utf-8")
    (case / "case/system/fvSolution").write_text("SIMPLE {}\n", encoding="utf-8")
    (case / "case/postProcessing/surfacePressure/3000/master.vtp").write_text("<VTK/>", encoding="utf-8")
    # Heavy artifacts that MUST be pruned from mail archive
    (case / "case/constant/polyMesh/points").write_text("PRUNE_POLYMESH", encoding="utf-8")
    (case / "case/constant/triSurface/canopy.stl").write_text("PRUNE_STL", encoding="utf-8")
    (case / "case/processor0/3000/U").write_text("PRUNE_PROC", encoding="utf-8")
    (repo / "val_all-9296_47.out").write_text("original slurm log\n", encoding="utf-8")
    return case


class ResumeCoupledCaseTests(unittest.TestCase):
    def test_plan_reconstructs_exact_flags_and_verifies_source_hash(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            case = _make_interrupted_case(repo, passes_done=5, angle=49.0)
            plan = rcc.build_resume_plan(case, repo, sys.executable, target_passes=12)
            self.assertEqual(plan["completed_passes_before"], 5)
            self.assertEqual(plan["next_pass"], 6)
            self.assertEqual(plan["iters"], 3000)
            self.assertFalse(plan["already_complete"])
            cmd = plan["command"]
            self.assertIn("--mesh=1.5", cmd)
            self.assertIn("--relax=0.5", cmd)
            self.assertIn("--non-ortho=2", cmd)
            self.assertIn("--write-yplus", cmd)
            self.assertIn("--all-passes", cmd)
            self.assertIn("--shape-tol=0.03", cmd)
            self.assertIn("--cx-tol=0.003", cmd)
            self.assertIn("nos6_held", cmd)
            self.assertIn("12", cmd)

            # Mutating frozen code/ must be caught before CFD starts
            (case / "code/cs.py").write_text("# tampered\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rcc.build_resume_plan(case, repo, sys.executable, target_passes=12)

    def test_rejects_fixed_shape_and_partial_run_without_history(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            case = _make_interrupted_case(repo, passes_done=0)
            # Empty history + leftover shape.npy must be rejected (matches run_guard.begin_run)
            with self.assertRaises(ValueError):
                rcc.build_resume_plan(case, repo, sys.executable, target_passes=12)

            (case / "out/nos6_held_shape.npy").unlink()
            cfg_p = case / "out/nos6_held_config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg["physics"]["flags"]["--fixed-shape"] = ""
            cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                rcc.build_resume_plan(case, repo, sys.executable, target_passes=12)

    def test_cleans_unrecorded_partial_pass_dirs_and_respects_no_vtp(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            case = _make_interrupted_case(repo, passes_done=5)
            (case / "fields/nos6_held/pass05").mkdir(parents=True)
            (case / "fields/nos6_held/pass06").mkdir(parents=True)
            (case / "fields/nos6_held/pass06/stale.tmp").write_text("partial", encoding="utf-8")
            (case / "resume_postprocess.log").write_text("post ok\n", encoding="utf-8")

            removed = rcc.clean_unrecorded_pass_dirs(case, "nos6_held", 5)
            self.assertEqual(removed, ["pass06"])
            self.assertTrue((case / "fields/nos6_held/pass05").is_dir())
            self.assertFalse((case / "fields/nos6_held/pass06").exists())

            rc = rcc.main([
                "--repo", str(repo),
                "--case", str(case),
                "--pack-only",
                "--no-vtp",
                "--tag", "novtp_a49",
            ])
            self.assertEqual(rc, 0)
            zpath = repo / "transfer_novtp_a49/novtp_a49_mail.zip"
            with zipfile.ZipFile(zpath) as zf:
                raw = zf.read("novtp_a49_data.tar.gz")
            tgz = repo / "_novtp.tar.gz"
            tgz.write_bytes(raw)
            with tarfile.open(tgz, "r:gz") as tf:
                names = tf.getnames()
            self.assertTrue(any("resume_postprocess.log" in n for n in names))
            self.assertFalse(any("master.vtp" in n for n in names))

    def test_sibling_repo_auto_discovery_lock_and_source_job_inference(self):
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td)
            old_repo = parent / "parachute_openfoam-round-aero-20261209"
            new_repo = parent / "parachute_openfoam-updated"
            new_repo.mkdir()
            case = _make_interrupted_case(old_repo, passes_done=12)

            self.assertEqual(rcc.infer_source_slurm_job(case), "9296_47")
            self.assertEqual(
                rcc.infer_source_slurm_job(old_repo / "run/validation_all/9296/07_collapse_51_53/a52"),
                "9296_50",
            )

            # Running from new_repo (no run/ inside) must auto-locate old_repo's a49 and pack its Slurm log
            rc = rcc.main([
                "--repo", str(new_repo),
                "--passes", "12",
                "--tag", "sib_a49",
                "--skip-post",
            ])
            self.assertEqual(rc, 0)
            zpath = new_repo / "transfer_sib_a49/sib_a49_mail.zip"
            self.assertTrue(zpath.is_file())
            with zipfile.ZipFile(zpath) as zf:
                raw = zf.read("sib_a49_data.tar.gz")
            tgz = parent / "_sib.tar.gz"
            tgz.write_bytes(raw)
            with tarfile.open(tgz, "r:gz") as tf:
                names = tf.getnames()
            self.assertTrue(any("run/validation_all/9296/06_refine_45_50/a49/out/nos6_held.json" == n for n in names))
            self.assertTrue(any("val_all-9296_47.out" == n for n in names))

            # Holding .resume.lock must block a second concurrent resume run
            lock = case / ".resume.lock"
            lock.mkdir()
            (lock / "owner.txt").write_text("job_id=9999\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                rcc.main(["--repo", str(new_repo), "--passes", "12", "--skip-post"])
            (lock / "owner.txt").unlink()
            lock.rmdir()

    def test_already_complete_skips_solver_and_packs_single_mail_zip(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            case = _make_interrupted_case(repo, passes_done=12)
            rc = rcc.main([
                "--repo", str(repo),
                "--case", str(case),
                "--passes", "12",
                "--tag", "done12",
                "--skip-post",
            ])
            self.assertEqual(rc, 0)
            st = json.loads((case / "resume_status.json").read_text(encoding="utf-8"))
            self.assertEqual(st["status"], "already_complete")
            zpath = repo / "transfer_done12/done12_mail.zip"
            self.assertTrue(zpath.is_file())
            with zipfile.ZipFile(zpath) as zf:
                self.assertEqual(sorted(zf.namelist()), ["SHA256SUMS.txt", "done12_data.tar.gz"])
                exp_sha, exp_nm = zf.read("SHA256SUMS.txt").decode("utf-8").strip().split()
                raw = zf.read(exp_nm)
                self.assertEqual(hashlib.sha256(raw).hexdigest(), exp_sha)
                tgz = repo / "_check.tar.gz"
                tgz.write_bytes(raw)
            with tarfile.open(tgz, "r:gz") as tf:
                names = tf.getnames()
            self.assertTrue(any("nos6_held.json" in n for n in names))
            self.assertTrue(any("nos6_held.НЕСОШЁЛСЯ" in n for n in names))
            self.assertTrue(any("CHAIN_STATUS_done12.txt" in n for n in names))
            self.assertTrue(any("val_all-9296_47.out" in n for n in names))
            self.assertFalse(any("polyMesh" in n for n in names))
            self.assertFalse(any("processor0" in n for n in names))
            self.assertFalse(any("canopy.stl" in n for n in names))
            self.assertFalse(any("/code/" in n for n in names))

    def test_mock_solver_resume_and_multipart_mail_zip(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            case = _make_interrupted_case(repo, passes_done=5)
            # Add incompressible payload so small limit forces multi-part outer zips
            (case / "out/payload.dat").write_text(
                "".join(f"{hashlib.sha256(str(i).encode()).hexdigest()}\n" for i in range(400)),
                encoding="utf-8",
            )
            mock = repo / "mock_solver.py"
            mock.write_text(
                "import json, pathlib, sys\n"
                "case = pathlib.Path(sys.argv[1]); target = int(sys.argv[2])\n"
                "hp = case / 'out/nos6_held.json'\n"
                "rows = json.loads(hp.read_text(encoding='utf-8'))\n"
                "for p in range(len(rows) + 1, target + 1):\n"
                "    rows.append({'pass': p, 'iters': 3000, 'cx': 0.55, 'cy': 0.6, 'mz': -0.002})\n"
                "hp.write_text(json.dumps(rows), encoding='utf-8')\n"
                "print('MOCK_RESUMED_OK', len(rows))\n",
                encoding="utf-8",
            )
            rc = rcc.main([
                "--repo", str(repo),
                "--case", str(case),
                "--passes", "12",
                "--tag", "multi_a49",
                "--limit-bytes", "3500",
                "--part-bytes", "3000",
                "--skip-post",
                "--mock-solver", str(mock),
            ])
            self.assertEqual(rc, 0)
            st = json.loads((case / "resume_status.json").read_text(encoding="utf-8"))
            self.assertEqual(st["status"], "ok")
            self.assertEqual(st["completed_passes_after"], 12)
            self.assertIn("MOCK_RESUMED_OK 12", (case / "solve.log").read_text(encoding="utf-8"))

            zips = sorted((repo / "transfer_multi_a49").glob("multi_a49_mail_part*_of_*.zip"))
            self.assertGreaterEqual(len(zips), 2)
            self.assertFalse((repo / "transfer_multi_a49/SHA256SUMS.txt").exists())
            buf = bytearray()
            full_sha = None
            seen_sums: set[str] = set()
            for zp in zips:
                with zipfile.ZipFile(zp) as zf:
                    members = sorted(zf.namelist())
                    self.assertEqual(len(members), 2)
                    sname = [m for m in members if m.startswith("SHA256SUMS_")][0]
                    pname = [m for m in members if ".part" in m][0]
                    self.assertNotIn(sname, seen_sums)
                    seen_sums.add(sname)
                    lines = zf.read(sname).decode("utf-8").splitlines()
                    psha, pexp = lines[0].split()
                    self.assertEqual(pexp, pname)
                    pdata = zf.read(pname)
                    self.assertEqual(hashlib.sha256(pdata).hexdigest(), psha)
                    full_sha = lines[1].split()[2]
                    buf.extend(pdata)
            self.assertEqual(hashlib.sha256(buf).hexdigest(), full_sha)

    @unittest.skipUnless(os.name == "posix", "POSIX SIGTERM process-group test")
    def test_sigterm_stops_solver_and_still_builds_archive(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            case = _make_interrupted_case(repo, passes_done=5)
            sleeper = repo / "slow_solver.py"
            sleeper.write_text("import time; time.sleep(60)\n", encoding="utf-8")
            proc = subprocess.Popen(
                [
                    sys.executable, "-B", str(CLUSTER / "resume_coupled_case.py"),
                    "--repo", str(repo), "--case", str(case),
                    "--passes", "12", "--tag", "sig_a49",
                    "--skip-post", "--mock-solver", str(sleeper),
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            # Wait until resume_status.json indicates running
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and not (case / "resume_status.json").is_file():
                time.sleep(0.1)
            time.sleep(0.3)
            proc.send_signal(signal.SIGTERM)
            proc.communicate(timeout=20)
            self.assertEqual(proc.returncode, 143)
            st = json.loads((case / "resume_status.json").read_text(encoding="utf-8"))
            self.assertEqual(st["status"], "timeout_sigterm")
            self.assertTrue((repo / "transfer_sig_a49/sig_a49_mail.zip").is_file())

    def test_slurm_wrapper_lf_and_cluster_rules(self):
        slurm = CLUSTER / "resume_coupled_case.slurm"
        raw = slurm.read_bytes()
        self.assertNotIn(b"\r", raw)
        text = raw.decode("utf-8")
        self.assertNotRegex(text, r"(?m)^#SBATCH\s+--mem")
        self.assertRegex(text, r"(?m)^#SBATCH\s+-p\s+compute1$")
        self.assertRegex(text, r"(?m)^#SBATCH\s+-N\s+1$")
        self.assertRegex(text, r"(?m)^#SBATCH\s+-n\s+72$")
        self.assertRegex(text, r"(?m)^#SBATCH\s+-t\s+4-00:00:00$")
        self.assertRegex(text, r"(?m)^#SBATCH\s+--signal=B:TERM@300$")
        self.assertIn('exec "$P" -B -u', text)


if __name__ == "__main__":
    unittest.main()
