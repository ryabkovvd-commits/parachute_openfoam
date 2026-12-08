"""Independent overnight batches for the fixed-angle line-control study."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from sector_campaign import BACKGROUND_FACTOR, FRONT, REAR, SEARCH_ANGLE, digest, stage_rules
from sector_optimize import (
    Actuation, CASE_RANKS, Cases, NEUTRAL, ROOT, SLURM_WORKERS, WIDTHS, case_name,
    command_record, fixed_angle_command, measure, read_json, single_sector_commands, write_json,
)

NIGHT_ROOT = ROOT / "run/sector_overnight"
REAR_FACTOR = 1.5
MAIL_BYTES = 35_000_000


def matrix():
    singles = [a for stroke in (100, 400) for a in single_sector_commands(stroke)]
    return singles + [Actuation(front, rear, 200, 200) for front, rear in product(WIDTHS, repeat=2)]


class NightCases(Cases):
    def __init__(self, root, options, count, seed, factor):
        self.factor = factor
        rules = stage_rules(options, SEARCH_ANGLE, count)
        rules.seed = seed
        rules.overnight = {"mesh_factor": factor, "controller_sha256": digest(Path(__file__))}
        root.mkdir(exist_ok=True)
        super().__init__(root, rules)

    def command_for(self, actuation, passes):
        solver = fixed_angle_command(self.args.angle, actuation, self.args.seed, passes)
        return [*solver, f"--mesh={self.factor:g}"]


def references(source, rules):
    base = source / "a30/cases"
    result = {}
    for a in (NEUTRAL, FRONT):
        work = base / case_name(a, SEARCH_ANGLE)
        sample = measure(work, SEARCH_ANGLE, a, rules)
        if sample is None:
            raise ValueError(f"Missing accepted reference result: {work}")
        result[a] = sample
    seed = base / case_name(NEUTRAL, SEARCH_ANGLE) / "out/nos6_held_shape.npy"
    rear = base / case_name(REAR, SEARCH_ANGLE)
    return seed, rear, result


def probe_command(rear, job):
    return ["srun", "--nodes=1", "--ntasks=1", f"--cpus-per-task={CASE_RANKS}",
            "--threads-per-core=1", "--cpu-bind=threads", "--exact", "--exclusive",
            "--mpi=none", "--mem=0", "--input=none", "--export=ALL",
            "env", f"SLURM_SUBMIT_DIR={ROOT}", "SLURM_ARRAY_TASK_ID=2",
            f"SLURM_ARRAY_JOB_ID={job}", "NOS6_PROBE_BASE_COUNTS=40,40,64",
            f"NOS6_PROBE_PYTHON={sys.executable}", "bash", "-l",
            str(ROOT / "cluster/wall_pair_mesh_probe.slurm"), str(rear)]


def rear_recovery(root, options, rear, job):
    failure = read_json(rear / "out/nos6_held.failed")
    source_pass = failure["last_completed_pass"] + 1
    if source_pass != 2 or "Unpaired fabric faces" not in failure["error"]:
        raise ValueError(f"Expected the rear-six pressure-transfer failure on pass 2: {rear}")
    seed = rear / "fields/nos6_held/pass02/input_shape.npy"
    seed_sha = digest(seed)
    probe = ROOT / "run/wall_pair_mesh_probe" / job / "m1.5"
    with (root / "mesh_probe_driver.log").open("w", encoding="utf-8") as log:
        ret = subprocess.run(probe_command(rear, job), cwd=ROOT, check=False,
                             stdout=log, stderr=subprocess.STDOUT).returncode
    if not (probe / "mesh_probe.json").is_file():
        raise RuntimeError(f"Mesh probe failed with code {ret}; see mesh_probe_driver.log")
    meta = read_json(probe / "mesh_probe.json")
    if (meta["probe_block_counts"] != [60, 60, 96] or meta["failed_pass"] != source_pass
            or meta["source_shape_sha256"] != seed_sha):
        raise ValueError("Mesh probe does not match the prescribed background or the failed input shape")
    accepted = ret == 0 and meta["equal_count_quality_candidate"]
    write_json(root / "rear_mesh.json", dict(probe=str(probe.relative_to(ROOT)),
               same_input_sha256=seed_sha, probe_exit_code=ret, cfd_allowed=accepted))
    if not accepted:
        return {"status": "mesh_probe_rejected", "sample": None}
    evaluate = NightCases(root / "a30_m15", options, 1, seed, REAR_FACTOR)
    return outcome(evaluate, REAR)


def outcome(evaluate, actuation):
    sample = evaluate(actuation)
    return {"status": "accepted" if sample is not None else "pass_limit_unresolved", "sample": sample}


def run(root, options, job):
    path = root / "overnight.json"
    commands = matrix()
    report = {"status": "running", "angle_deg": SEARCH_ANGLE,
              "background_factor": BACKGROUND_FACTOR, "rear_mesh_factor": REAR_FACTOR,
              "reference": str(options.reference_root), "cases": {}}
    write_json(path, report)
    try:
        seed, rear, baseline = references(options.reference_root,
                                          stage_rules(options, SEARCH_ANGLE, len(commands)))
        report["controls"] = [command_record(a, {"sample": baseline[a]}) for a in (NEUTRAL, FRONT)]
        evaluate = NightCases(root / "a30", options, len(commands), seed, BACKGROUND_FACTOR)
        with ThreadPoolExecutor(max_workers=SLURM_WORKERS) as pool:
            tasks = {pool.submit(rear_recovery, root, options, rear, job): (REAR, REAR_FACTOR)}
            tasks.update({pool.submit(outcome, evaluate, a): (a, BACKGROUND_FACTOR) for a in commands})
            for future in as_completed(tasks):
                actuation, factor = tasks[future]
                try:
                    row = future.result()
                except Exception as error:
                    row = {"status": "failed", "sample": None, "error": str(error)}
                if row["status"] == "accepted" and factor == BACKGROUND_FACTOR:
                    row["quality_gain_to_neutral"] = row["sample"]["quality"] - baseline[NEUTRAL]["quality"]
                key = f"{case_name(actuation, SEARCH_ANGLE)}_mesh{factor:g}"
                report["cases"][key] = command_record(actuation, dict(mesh_factor=factor, **row))
                write_json(path, report)
        report["status"] = ("complete" if all(row["status"] == "accepted"
                            for row in report["cases"].values()) else "complete_with_unresolved_cases")
    except Exception as error:
        report.update(status="failed_setup", error=str(error))
        raise
    finally:
        write_json(path, report)


RAW_DATA_ON_CLUSTER = (
    "Volume CFD fields and mesh",
    "VTK flow sections and pressure surfaces",
    "Per-iteration force and moment histories",
    "Full OpenFOAM solver logs and structural frame sequences",
)


def summary_files(root, job):
    files = set(root.glob("*.json")) | set(root.glob("*.log"))
    files.update(ROOT.glob(f"sectornight-{job}.out"))
    failures = {}
    for stage in root.glob("a*"):
        files.update(stage.glob("*.json"))
        for case in (stage / "cases").glob("*"):
            if not case.is_dir():
                continue
            out = case / "out"
            files.update(out.glob("nos6_held*"))
            files.update(case.glob("sample.json"))
            files.update(case.glob("driver.log"))
            passes = [p for p in (case / "fields/nos6_held").glob("pass*")
                      if p.is_dir() and p.name[4:].isdigit()]
            if passes:
                files.update(max(passes, key=lambda p: int(p.name[4:])).glob("input_shape.npy"))
            if not (out / "nos6_held.done").is_file():
                files.update((case / "case").glob("log.split"))
                files.update((case / "case").glob("log.checkMesh*"))
                files.update((case / "case/constant/polyMesh").glob("boundary"))
                failures[case.relative_to(ROOT).as_posix()] = failure_details(case)
    probe = ROOT / "run/wall_pair_mesh_probe" / job / "m1.5"
    for pattern in ("*.json", "*.npy", "log.*", "boundary.*", "system/*Dict"):
        files.update(probe.glob(pattern))
    return sorted(p for p in files if p.is_file()), failures


def failure_details(case):
    result = {"status": "no_done_marker", "log_tails": {}}
    for filename, count in (("log.snappyHexMesh", 140), ("log.simpleFoam", 35),
                            ("log.reconstruct", 25), ("log.decomposePar", 25)):
        path = case / "case" / filename
        if path.is_file():
            with path.open(encoding="utf-8", errors="replace") as stream:
                result["log_tails"][filename] = list(line.rstrip() for line in deque(stream, maxlen=count))
    terminal = case / "out/nos6_held.failed"
    if not terminal.is_file():
        return result
    try:
        marker = read_json(terminal)
        result.update(status="solver_failed", marker=marker)
        error = marker["error"]
        if "Unpaired fabric faces" in error or "Fabric pair areas/normals disagree" in error:
            sys.path.insert(0, str(ROOT / "coupled"))
            from check_surface_pairs import diagnose, pressure_folder
            from vtp import faces_of
            number = marker["last_completed_pass"] + 1
            snapshot = pressure_folder(case, number, "nos6_held")
            result["pressure_snapshot"] = snapshot.relative_to(case).as_posix()
            result["pressure_pairs"] = diagnose(faces_of(snapshot / "master.vtp"),
                                               faces_of(snapshot / "slave.vtp"))
    except (ImportError, OSError, ValueError, KeyError, TypeError) as error:
        result["diagnostic_error"] = str(error)
    return result


def pack(root, job):
    files, failures = summary_files(root, job)
    if not files:
        raise ValueError(f"No results at {root}")
    destination = ROOT / f"sector_overnight_summary_{job}"
    destination.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".overnight-", dir=destination) as temporary:
        tmp = Path(temporary)
        archive = tmp / f"sector_overnight_{job}_summary.tar.gz"
        diagnostics = tmp / "transfer_diagnostics.json"
        write_json(diagnostics, failures)
        diagnostics_name = (root / diagnostics.name).relative_to(ROOT).as_posix()
        filenames = [p.relative_to(ROOT).as_posix() for p in files]
        with tarfile.open(archive, "w:gz", compresslevel=6) as tar:
            for path, name in zip(files, filenames):
                tar.add(path, arcname=name, recursive=False)
            tar.add(diagnostics, arcname=diagnostics_name, recursive=False)
        index = tmp / "transfer_index.json"
        write_json(index, {"job": job, "scope": "results and failure diagnostics",
                           "files": [*filenames, diagnostics_name],
                           "retained_only_on_cluster": RAW_DATA_ON_CLUSTER})
        manifest = "".join(f"{digest(p)}  {p.name}\n" for p in (archive, index))
        full = tmp / "article_all.zip"
        with ZipFile(full, "w", compression=ZIP_STORED) as zipfile:
            zipfile.write(archive, archive.name)
            zipfile.write(index, index.name)
            zipfile.writestr("SHA256SUMS.txt", manifest)
        with ZipFile(full, "r") as zipfile:
            damaged = zipfile.testzip()
            if damaged:
                raise OSError(f"Corrupted ZIP member: {damaged}")
        size = full.stat().st_size
        full.replace(destination / full.name)
    print(f"{destination.relative_to(ROOT)}/article_all.zip: {size} bytes", flush=True)
    if size > MAIL_BYTES:
        print("Above the 35 MB planning limit. Keep the summary ZIP and agree on the transfer method.",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=ROOT / "run/sector_campaign/9136")
    parser.add_argument("--max-passes", type=int, default=8)
    parser.add_argument("--pack-only", metavar="JOB_ID|latest")
    parser.add_argument("--list", action="store_true")
    options = parser.parse_args()
    options.reference_root = options.reference_root.resolve()
    options.max_tension = None
    if options.list:
        for a in matrix():
            print(case_name(a, SEARCH_ANGLE))
        print("rear-six 2%, independent m1.5 mesh probe and conditional FSI")
        return
    job = options.pack_only or os.environ.get("SLURM_JOB_ID", "")
    if job == "latest":
        candidates = [p.name for p in NIGHT_ROOT.glob("*") if p.name.isdigit()
                      and p.is_dir() and (p / "overnight.json").is_file()]
        if not candidates:
            parser.error("No previous overnight job was found")
        job = max(candidates, key=int)
    if not job.isdigit() or options.max_passes < 6:
        parser.error("Expected a numeric Slurm job ID and at least six permitted passes")
    root = NIGHT_ROOT / job
    if options.pack_only:
        pack(root, job)
        return
    allocation = tuple(os.environ.get(key) for key in
                       ("SLURM_JOB_NUM_NODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK"))
    if allocation != ("2", "4", "36"):
        parser.error("Submit with cluster/sector_overnight.slurm")
    root.mkdir(parents=True)
    try:
        run(root, options, job)
    finally:
        pack(root, job)


if __name__ == "__main__":
    main()
