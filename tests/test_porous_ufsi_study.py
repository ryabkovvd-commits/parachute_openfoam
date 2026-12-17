"""Unit and integration tests for Combo A + B (porousBafflePressure + fixed uFSI v2)."""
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
import porosity_moment_study as pms  # noqa: E402
import porous_baffle_driver as pbd  # noqa: E402
import porous_ufsi_study as pus  # noqa: E402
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


class PorousBaffleDriverTests(unittest.TestCase):
    def test_rysev_to_porous_baffle_exact_identity(self) -> None:
        # 56011P: D_fab = 33.2 m/s, Cw = 28.65, nu = 1.46e-5 m2/s, L = 1.0 m
        D_of, I_of, L = pbd.rysev_to_porous_baffle_coeffs(33.2, 28.65, nu=pms.NU, length=1.0)
        self.assertAlmostEqual(D_of * pms.NU * L, 33.2, places=9)
        self.assertAlmostEqual(0.5 * I_of * L, 28.65, places=9)
        self.assertAlmostEqual(I_of, 57.3, places=9)  # Exact Rysev cw0

        # Arbitrary positive L must preserve dp_kin identically at any Un
        D2, I2, L2 = pbd.rysev_to_porous_baffle_coeffs(33.2, 28.65, nu=pms.NU, length=0.05)
        for un in (0.1, 1.5, 3.64, 6.2):
            dp_fab = 33.2 * un + 28.65 * un * un
            dp_of = (D2 * pms.NU + 0.5 * I2 * un) * un * L2
            self.assertAlmostEqual(dp_of, dp_fab, places=9)

        with self.assertRaises(ValueError):
            pbd.rysev_to_porous_baffle_coeffs(0.0, 0.0)
        with self.assertRaises(ValueError):
            pbd.rysev_to_porous_baffle_coeffs(-1.0, 10.0)

    def test_dry_run_rans_and_ddes_staging(self) -> None:
        _mesh, pos = _make_sample_canopy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seed_p = root / "seed_a30.npy"
            np.save(seed_p, pos)
            for mode in ("rans", "ddes"):
                work = root / f"pb_{mode}"
                args = pbd.parse_args([
                    "--work-dir", str(work),
                    "--seed", str(seed_p),
                    "--angle", "30",
                    "--fabric", "33.2,28.65",
                    "--mode", mode,
                    "--wake", "2.5" if mode == "ddes" else "0",
                    "--jump-relax", "0.02",
                    "--cores", "72",
                    "--dry-run",
                ])
                summary = pbd.run_porous_baffle(args)
                self.assertEqual(summary["status"], "dry_run")
                case = work / "case"
                # Critical invariants verified in WSL:
                # 1) snappyHexMesh uses faceType internal + empty writeFlags ()
                shm = (case / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
                self.assertIn("faceType internal;", shm)
                self.assertIn("writeFlags ();", shm)
                # 2) createBafflesDict splits canopyFaces into cyclic canopy / canopy_slave
                cbd = (case / "system" / "createBafflesDict").read_text(encoding="utf-8")
                self.assertIn("zoneName    canopyFaces;", cbd)
                self.assertIn("neighbourPatch  canopy_slave;", cbd)
                # 3) 0.orig/p has porousBafflePressure + explicit relax + exact D/I
                p0 = (case / "0.orig" / "p").read_text(encoding="utf-8")
                self.assertIn("type            porousBafflePressure;", p0)
                self.assertIn("patchType       cyclic;", p0)
                self.assertIn("relax           0.02;", p0)
                self.assertIn("57.3;", p0)
                # 4) U, k, omega, nut use cyclic on canopy/canopy_slave
                for fname in ("U", "k", "omega", "nut"):
                    ftxt = (case / "0.orig" / fname).read_text(encoding="utf-8")
                    self.assertIn("canopy { type cyclic; }", ftxt)
                    self.assertIn("canopy_slave { type cyclic; }", ftxt)
                # 5) PBiCGStab + DILU prevents symGaussSeidel 1000-iter stall on cyclic baffles
                fvs = (case / "system" / "fvSolution").read_text(encoding="utf-8")
                self.assertIn("PBiCGStab", fvs)
                # 6) RANS script wipes 0/ (e.g. 0/cellToRegion) before AND after createBaffles
                #    so cp -r 0.orig 0 never nests into 0/0.orig/ (fixes job 9739 Group A bug!)
                rsh = pbd.build_rans_script(72, 2400, prepare_ddes_start=(mode == "ddes"))
                self.assertLess(rsh.index("createBaffles -overwrite"), rsh.index("cp -r 0.orig 0"))
                self.assertIn("createBaffles -overwrite                 > log.createBaffles 2>&1  || exit 16\nrm -rf 0\ncp -r 0.orig 0", rsh)
                self.assertIn("test -f 0/p && test -f 0/U", rsh)

            # Verify switch_case_to_ddes writes kOmegaSSTDDES + linearUpwind + fieldAverage
            ddes_case = root / "pb_ddes" / "case"
            pbd.switch_case_to_ddes(
                ddes_case, duration=2.0, avg_start=1.0, sample_interval=0.01,
                max_co=0.25, max_dt=0.001, outer=2, non_ortho=1,
            )
            turb = (ddes_case / "constant" / "turbulenceProperties").read_text(encoding="utf-8")
            self.assertIn("LESModel        kOmegaSSTDDES;", turb)
            ctrl = (ddes_case / "system" / "controlDict").read_text(encoding="utf-8")
            self.assertIn("surfacePressureMean", ctrl)
            self.assertIn("pMean UMean", ctrl)


class UnsteadyMorphFSIv2FixesTests(unittest.TestCase):
    def test_preserve_baffles_always_enabled_for_impermeable_and_persistent_un_for_porous(self) -> None:
        _mesh, pos = _make_sample_canopy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seed_p = root / "seed_a00.npy"
            np.save(seed_p, pos)

            # Impermeable case MUST include preserveBaffles (fixes 9678/11 & 9678/12)
            imp_work = root / "imp"
            args_imp = umf.parse_args([
                "--work-dir", str(imp_work),
                "--seed", str(seed_p),
                "--angle", "0",
                "--cores", "72",
                "--dry-run",
            ])
            umf.run_unsteady_morph_fsi(args_imp)
            dp_imp = (imp_work / "case" / "system" / "decomposeParDict").read_text(encoding="utf-8")
            self.assertIn("preserveBaffles", dp_imp)

            # Porous case MUST initialize Un from prevUb (*this) instead of 0.0 (fixes 9678/13)
            por_work = root / "por"
            args_por = umf.parse_args([
                "--work-dir", str(por_work),
                "--seed", str(seed_p),
                "--angle", "30",
                "--fabric", "33.2,28.65",
                "--cores", "72",
                "--dry-run",
            ])
            umf.run_unsteady_morph_fsi(args_por)
            u_txt = (por_work / "case" / "0" / "U").read_text(encoding="utf-8")
            self.assertIn("const vectorField& prevUb = *this;", u_txt)
            self.assertIn("(master ? 1.0 : -1.0)*(prevUb[i] & nf0[i])", u_txt)
            self.assertIn("now == 1 || now % 50 == 0", u_txt)

            # movemesh mode must NOT leave constant/dynamicMeshDict active during pimpleFoam,
            # and apply_movemesh uses time 99999 so it never collides with physical t=1.0!
            umf.switch_case_to_unsteady_movemesh(
                por_work / "case",
                seg_s=0.05, max_co=0.5, max_dt=0.001, outer=2, non_ortho=1,
                surface_stride=20, fabric=(33.2, 28.65), unsteady_fabric_relax=0.001,
            )
            self.assertFalse((por_work / "case" / "constant" / "dynamicMeshDict").exists())
            self.assertTrue((por_work / "case" / "system" / "controlDict.pimple").is_file())
            self.assertEqual((por_work / "case" / "0" / "U").read_bytes().count(b"lambda = 0.001;"), 2)

            p0_sh = umf.build_phase0_script(72, 600)
            self.assertIn("points.orig", p0_sh)
            self.assertNotIn("rm -rf \"600\" 0/phi 0/phi.gz 0/uniform processor* postProcessing dynamicCode", p0_sh)

            mm_sh = umf.build_apply_movemesh_script(72, 20, "1")
            self.assertIn("endTime 99999;", mm_sh)
            self.assertIn("checkMesh -time 99999", mm_sh)
            self.assertIn('rm -f "1/phi"', mm_sh)
            self.assertIn('if [ "$d" != "0" ] && [ "$d" != "1" ];', mm_sh)

    def test_checkmesh_parser_ignores_face_tets_but_catches_real_inversion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "log.checkMesh"
            # Exact job 9739 ufsi2_p274_a30 seg001 output: healthy volumes & pyramids, only face tets warning
            p.write_text(
                "cells:            505936\n"
                "    Min volume = 1.6849845e-06. Max volume = 0.18259538.  Total volume = 18633.746.  Cell volumes OK.\n"
                "    Mesh non-orthogonality Max: 64.907073 average: 5.5340629\n"
                "    Face pyramids OK.\n"
                "    Max skewness = 3.9997636 OK.\n"
                " ***Error in face tets: 11 faces with low quality or negative volume decomposition tets.\n"
                "Failed 3 mesh checks.\n",
                encoding="utf-8",
            )
            qm = umf.parse_checkmesh_quality(p)
            self.assertFalse(qm["has_negative_or_inverted"])
            self.assertAlmostEqual(qm["min_volume"], 1.6849845e-06)
            self.assertAlmostEqual(qm["max_skewness"], 3.9997636)

            # Real negative cell volume MUST trigger has_negative_or_inverted=True
            p.write_text(
                "cells:            505936\n"
                " ***Zero or negative cell volume detected.  Minimum negative volume: -1.2e-08\n"
                "    Min volume = -1.2e-08. Max volume = 0.18.\n"
                "Failed 1 mesh checks.\n",
                encoding="utf-8",
            )
            self.assertTrue(umf.parse_checkmesh_quality(p)["has_negative_or_inverted"])

            # Real inverted face pyramids MUST trigger has_negative_or_inverted=True
            p.write_text(
                "cells:            505936\n"
                "    Min volume = 1.0e-06.\n"
                " ***Error in face pyramids: 4 faces are incorrectly oriented.\n"
                "Failed 1 mesh checks.\n",
                encoding="utf-8",
            )
            self.assertTrue(umf.parse_checkmesh_quality(p)["has_negative_or_inverted"])


class ComboStudyMatrixAndGovernanceTests(unittest.TestCase):
    def test_eight_task_matrix_and_commands(self) -> None:
        tasks = pus.build_combo_tasks()
        self.assertEqual(len(tasks), 8)
        self.assertEqual([t.index for t in tasks], list(range(8)))
        self.assertEqual(len({t.task_id for t in tasks}), 8)
        self.assertEqual(sum(1 for t in tasks if t.group == "pb"), 4)
        self.assertEqual(sum(1 for t in tasks if t.group == "ufsi2"), 4)

        for t in tasks:
            cmd = pus.build_combo_command(REPO, "python", t, Path("seed.npy"), Path("case_dir"), cores=72)
            if t.group == "pb":
                self.assertTrue(any("porous_baffle_driver.py" in c for c in cmd))
                self.assertIn("--jump-relax", cmd)
            else:
                self.assertTrue(any("unsteady_morph_fsi.py" in c for c in cmd))
                self.assertIn("--morph-mode", cmd)
                self.assertIn("movemesh", cmd)

    def _populate_dummy_combo(self, repo: Path, job_id: str, extra_bytes: int = 0) -> Path:
        study_root = repo / "run" / pus.STUDY_DIR_NAME / job_id
        for tid, grp in (("pb_rans_p274_a30", "pb"), ("ufsi2_imp_a00", "ufsi2")):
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
            (cdir / "task_meta.json").write_text(json.dumps({"status": "ok", "rc": 0, "group": grp}), encoding="utf-8")
            (cdir / "case" / "system" / "fvSchemes").write_text("gradSchemes {}\n", encoding="utf-8")
            (cdir / "case" / "processor0" / "big.dat").write_bytes(b"X" * 4096)
            (cdir / "case" / "constant" / "polyMesh" / "points").write_bytes(b"Y" * 4096)
            (cdir / "case" / "0.orig" / "p").write_text("p0", encoding="utf-8")
            (cdir / "canopy.stl").write_text("solid canopy\nendsolid canopy\n", encoding="utf-8")

        (study_root / "cases" / "pb_rans_p274_a30" / "out" / "porous_baffle_summary.json").write_text(
            json.dumps({"status": "ok", "cx_total": 0.56, "cy_total": 0.22, "mz_total": -0.07, "mean_Un_ms": 3.6, "flux_m3s": 20.8}),
            encoding="utf-8",
        )
        (study_root / "cases" / "pb_rans_p274_a30" / "out" / "porosity_zones.json").write_text(
            json.dumps({"summary": {"mz_windward_rim": 0.05}, "bands": [{"side": "windward", "tau_min": 0.0, "tau_max": 0.2, "dmz": 0.01}]}),
            encoding="utf-8",
        )
        (study_root / "cases" / "ufsi2_imp_a00" / "out" / "ufsi_summary.json").write_text(
            json.dumps({"status": "ok", "segments_completed": 40, "last_time_s": 2.0, "max_cum_disp_mm": 12.5, "max_observed_skewness": 4.2, "second_half_cx_mean": 0.66, "second_half_mz_mean": 0.0}),
            encoding="utf-8",
        )
        (study_root / "cases" / "ufsi2_imp_a00" / "out" / "ufsi_history.json").write_text(
            json.dumps([{"seg": 1, "t_end": 0.05, "cx_total": 0.66, "mz_total": 0.0, "dp_d0": 0.67, "cum_max_disp_mm": 3.1, "max_non_ortho": 64.0, "max_skewness": 4.2, "checkmesh_ok": True}]),
            encoding="utf-8",
        )
        (repo / f"por_ufsi-{job_id}_0.out").write_text("ok log\n", encoding="utf-8")
        if extra_bytes > 0:
            rng = np.random.default_rng(77)
            (study_root / "cases" / "pb_rans_p274_a30" / "out" / "blob.dat").write_bytes(
                rng.integers(0, 256, size=extra_bytes, dtype=np.uint8).tobytes()
            )
        return study_root

    def test_archive_pruning_locking_and_multipart_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            job_id = "99201"
            study_root = self._populate_dummy_combo(repo, job_id)
            zips = pus.build_combo_archive(repo, study_root, job_id, f"porous_ufsi_{job_id}")
            self.assertEqual(len(zips), 1)
            with zipfile.ZipFile(zips[0], "r") as zf:
                inner_name = f"porous_ufsi_{job_id}_data.tar.gz"
                self.assertEqual(set(zf.namelist()), {inner_name, "SHA256SUMS.txt"})
                inner_bytes = zf.read(inner_name)
                self.assertEqual(zf.read("SHA256SUMS.txt").decode("utf-8").split()[0], hashlib.sha256(inner_bytes).hexdigest())
                inner_p = Path(td) / inner_name
                inner_p.write_bytes(inner_bytes)
                with tarfile.open(inner_p, "r:gz") as tf:
                    members = set(tf.getnames())
            self.assertTrue(any("pb_rans_p274_a30" in m and m.endswith("master.vtp") for m in members))
            self.assertFalse(any("ufsi2_imp_a00" in m and m.endswith("master.vtp") for m in members))
            self.assertFalse(any("processor0" in m for m in members))
            self.assertFalse(any("polyMesh" in m for m in members))
            self.assertFalse(any("0.orig" in m for m in members))
            self.assertFalse(any(m.endswith(".stl") for m in members))
            self.assertTrue(any(m.endswith("porous_ufsi_summary.csv") for m in members))
            self.assertTrue(any(m.endswith("porous_ufsi_zones_summary.csv") for m in members))
            self.assertTrue(any(m.endswith("porous_ufsi_ufsi_segments.csv") for m in members))

        # Concurrent locking test: exactly 1 archive build across 4 simultaneous finishers
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            job_id = "99202"
            study_root = self._populate_dummy_combo(repo, job_id)
            results: list[list[Path] | None] = []
            lock = threading.Lock()

            def worker(tid: int) -> None:
                res = pus.finalize_combo_and_maybe_pack(
                    repo, study_root, job_id, tid, 4,
                    {"task_id": tid, "label": f"t{tid}", "group": "pb", "mode": "rans", "status": "ok", "rc": 0},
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
            job_id = "99203"
            study_root = self._populate_dummy_combo(repo, job_id, extra_bytes=210_000)
            zips = pus.build_combo_archive(
                repo, study_root, job_id, f"porous_ufsi_{job_id}",
                limit_bytes=80_000, part_bytes=70_000,
            )
            self.assertGreaterEqual(len(zips), 3)
            reassembled = bytearray()
            full_sha = None
            for idx, zp in enumerate(zips, start=1):
                with zipfile.ZipFile(zp, "r") as zf:
                    pname = f"porous_ufsi_{job_id}_data.tar.gz.part{idx:03d}"
                    sname = f"SHA256SUMS_porous_ufsi_{job_id}_part{idx:03d}.txt"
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
        slurm_path = REPO / "cluster" / "porous_ufsi_study.slurm"
        raw = slurm_path.read_bytes()
        self.assertNotIn(b"\r\n", raw, "Slurm script must use UNIX LF")
        txt = raw.decode("utf-8")
        self.assertIn("#SBATCH -p compute1", txt)
        self.assertIn("#SBATCH -N 1", txt)
        self.assertIn("#SBATCH -n 72", txt)
        self.assertIn("#SBATCH --array=0-7%3", txt)
        self.assertIn("#SBATCH -t 2-00:00:00", txt)
        self.assertIn("#SBATCH --signal=B:TERM@300", txt)
        code_only = "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith("#"))
        self.assertNotIn("--mem", txt)
        self.assertNotIn("git pull", code_only)
        self.assertNotIn("chmod +x", code_only)
        self.assertNotIn("sbatch", code_only)
        self.assertIn("coupled/porous_baffle_driver.py", txt)
        self.assertIn("coupled/unsteady_morph_fsi.py", txt)
        self.assertIn("coupled/porous_ufsi_study.py", txt)


if __name__ == "__main__":
    unittest.main()
