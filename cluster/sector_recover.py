"""Repeat the archived sector failures on m1.5 and diagnose a repeated GAMG FPE."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZIP_STORED, ZipFile

import sector_trim as trim
from sector_campaign import FRONT, REAR, digest, stage_rules
from sector_optimize import Cases, NEUTRAL, ROOT, case_name, command_record
from sector_optimize import fixed_angle_command, read_json, slurm_case_command, write_json

RUNS = ROOT / "run/sector_recover"
BASE_CAMPAIGNS = ROOT / "run/sector_trim"
MESH_FACTOR = 1.5
BACKGROUND = [60, 60, 96]
SOLVER = trim.SOLVER_NAME
PATCH = "sector_recovery_mesh"
FPE = "simpleFoam_failed"
PAIR = "pairing_failed"
TARGET_RUN = "9138"
SHAPE_FRAME = "кадры/nos6_held_проход"


def source_failure(work):
    marker = work / "out" / f"{SOLVER}.failed"
    return read_json(marker) if marker.is_file() else {}


def source_reason(marker):
    error = marker.get("error", "")
    if "Unpaired fabric faces" in error or "Fabric pair areas/normals disagree" in error:
        return PAIR
    if "(code 14)" in error:
        return FPE
    return None


def pass_path(work, pass_number):
    return work / "fields" / SOLVER / f"pass{pass_number:02d}"


def failed_shape(work, marker):
    previous = marker["last_completed_pass"]
    saved = pass_path(work, previous + 1) / "input_shape.npy"
    if saved.is_file():
        return saved, "archived_input_of_failed_pass"
    if source_reason(marker) == FPE and previous > 0:
        return work / "out" / f"{SHAPE_FRAME}{previous:02d}.npy", "last_committed_relaxed_frame"
    raise FileNotFoundError(f"Missing archived input shape of failed pressure-transfer pass: {saved}")


def prepare(root, source_job):
    path = root / "plan.json"
    if path.is_file():
        plan = read_json(path)
        if plan["source_job"] != source_job:
            raise ValueError("Source job differs from the persisted recovery plan.")
        return plan
    source = BASE_CAMPAIGNS / source_job
    state = read_json(source / "campaign.json")
    if state["status"] != "complete_with_unresolved_points":
        raise ValueError("The source campaign must have finished with unresolved points.")
    targets = []
    for angle, command in trim.MATRIX:
        work = trim.work_dir(source, "main", angle, command)
        marker = source_failure(work)
        reason = source_reason(marker)
        if reason is None:
            continue
        shape, provenance = failed_shape(work, marker)
        if not shape.is_file():
            raise FileNotFoundError(shape)
        targets.append((angle, command, work, marker, reason, shape, provenance))
    if (len(targets) != 36 or sum(t[4] == PAIR for t in targets) != 35 or
            [(t[0], t[1]) for t in targets if t[4] == FPE] != [(50.0, REAR)]):
        raise ValueError("Expected 35 mesh-transfer failures and the rear-six 2% simpleFoam failure at 50°.")
    targets.sort(key=lambda t: 0 if t[4] == FPE else 1 if t[1] == FRONT and t[0] in (45, 50) else 2)
    seeds = root / "seeds"
    seeds.mkdir(exist_ok=True)
    records = []
    for angle, command, work, marker, reason, source_shape, provenance in targets:
        name = case_name(command, angle)
        seed = seeds / f"{name}.npy"
        temporary = seed.with_suffix(".tmp")
        shutil.copyfile(source_shape, temporary)
        temporary.replace(seed)
        records.append({
            "case": name, "angle_deg": angle, "initial_error": reason,
            "original_path": work.relative_to(ROOT).as_posix(), "original_failure": marker,
            "seed_provenance": provenance, "original_shape": source_shape.relative_to(ROOT).as_posix(),
            "seed_sha256": digest(seed),
        })
    plan = {"source_job": source_job, "recovery_job": root.name, "background": BACKGROUND,
            "mesh_factor": MESH_FACTOR, "allocations": [], "status": "ready", "targets": records}
    write_json(path, plan)
    return plan


def configured_command(angle, actuation, seed, passes, *, robust=False, fixed_mesh=None):
    command = fixed_angle_command(angle, actuation, seed, passes)
    command = [item + f",{PATCH}" if item.startswith("--patch=") else item for item in command]
    if fixed_mesh is None:
        command.append(f"--mesh={MESH_FACTOR:g}")
    else:
        command.extend(("--fixed-shape", f"--mesh-from={fixed_mesh}"))
    if robust:
        command.append("--robust")
    return command


class RecoveryCases(Cases):
    def command_for(self, actuation, passes):
        return configured_command(self.args.angle, actuation, self.args.seed, passes,
                                  robust=self.args.recovery["robust"])


def case_folder(root, stage, target):
    return root / stage / target["case"] / "cases" / target["case"]


def point(root, stage, target, command):
    work = case_folder(root, stage, target)
    record = work / "sample.json"
    failure = source_failure(work)
    if record.is_file():
        result = read_json(record)
    elif failure:
        error = failure.get("error", "")
        result = {"status": "mesh_gate_failed" if "(code 21)" in error else "solver_failed",
                  "sample": None, "error": error}
    elif (work / "controller_error.json").is_file():
        result = read_json(work / "controller_error.json")
    else:
        result = {"status": "interrupted" if work.exists() else "not_started", "sample": None}
    return command_record(command, {
        **result, "angle_deg": target["angle_deg"], "stage": stage, "command_id": trim.command_id(command),
        "path": work.relative_to(ROOT).as_posix(), "mesh_factor": MESH_FACTOR,
        "initial_error": target["initial_error"], "source_path": target["original_path"],
    })


def recover(root, stage, target, command, seed):
    directory = root / stage / target["case"]
    directory.mkdir(parents=True, exist_ok=True)
    rules = stage_rules(SimpleNamespace(max_passes=trim.MAX_PASSES, max_tension=None),
                        target["angle_deg"], 1)
    rules.seed = seed
    rules.recovery = {"mesh_factor": MESH_FACTOR, "robust": stage == "robust",
                      "driver_sha256": digest(Path(__file__)),
                      "mesh_gate_sha256": digest(ROOT / "coupled" / f"{PATCH}.py")}
    evaluator = RecoveryCases(directory, rules)
    work = case_folder(root, stage, target)
    if not source_failure(work):
        try:
            evaluator(command)
        except (OSError, RuntimeError, ValueError) as error:
            work.mkdir(parents=True, exist_ok=True)
            write_json(work / "controller_error.json", {
                "status": "interrupted", "sample": None, "error": str(error),
            })
    result = point(root, stage, target, command)
    print(f"{stage} {target['case']}: {result['status']}", flush=True)
    return result


def robust_probe(root, target, case):
    work = root / "fixed_probe" / target["case"]
    work.mkdir(parents=True, exist_ok=True)
    record = work / "probe.json"
    if record.is_file():
        return read_json(record)
    previous = source_failure(case)["last_completed_pass"]
    original = pass_path(case, previous + 1) / "input_shape.npy"
    mesh = case / "case/constant/polyMesh"
    if not original.is_file() or not (mesh / "boundary").is_file():
        raise FileNotFoundError("The repeated simpleFoam failure did not preserve the mesh and input shape.")
    params = configured_command(target["angle_deg"], NEUTRAL, original, 1, robust=True, fixed_mesh=mesh)
    marker = work / "out" / f"{SOLVER}.fixed"
    if not marker.is_file() and not source_failure(work):
        with (work / "driver.log").open("a", encoding="utf-8") as log:
            completed = subprocess.run(slurm_case_command(params), cwd=work, stdout=log,
                                       stderr=subprocess.STDOUT, check=False)
        if completed.returncode and not source_failure(work):
            return {"status": "interrupted", "returncode": completed.returncode}
    history = work / "out" / f"{SOLVER}.json"
    finished = read_json(history)[-1] if marker.is_file() and history.is_file() else None
    quality = bool(finished and finished["force_window_samples"] >= 10 and
                   max(finished["force_last_window_range"]) <= .003)
    result = {"status": "accepted_fixed_probe" if quality else "fixed_probe_not_accepted",
              "source_mesh": mesh.relative_to(ROOT).as_posix(), "source_boundary_sha256": digest(mesh / "boundary"),
              "source_shape": original.relative_to(ROOT).as_posix(), "source_shape_sha256": digest(original),
              "failure": source_failure(work), "forces_last_window_range":
                  finished["force_last_window_range"] if finished else None}
    write_json(record, result)
    return result


def execute(root, plan, allocation):
    if allocation not in plan["allocations"]:
        plan["allocations"].append(allocation)
    plan["status"] = "running"
    write_json(root / "plan.json", plan)
    commands = {case_name(command, angle): command for angle, command in trim.MATRIX}
    os.environ["NOS6_RECOVERY_PYTHON"] = sys.executable
    os.environ["NOS6_RECOVERY_DRIVER"] = str(Path(__file__).resolve())
    with ThreadPoolExecutor(max_workers=trim.WORKERS) as pool:
        futures = []
        for target in plan["targets"]:
            seed = root / "seeds" / f"{target['case']}.npy"
            if digest(seed) != target["seed_sha256"]:
                raise ValueError(f"Recovery seed changed: {seed}")
            futures.append(pool.submit(recover, root, "m1.5", target, commands[target["case"]], seed))
        outcomes = [future.result() for future in as_completed(futures)]

    target = next(row for row in plan["targets"] if row["initial_error"] == FPE)
    case = case_folder(root, "m1.5", target)
    marker = source_failure(case)
    if source_reason(marker) == FPE:
        log = (case / "case/log.simpleFoam").read_text(encoding="utf-8", errors="replace")
        if "gamg" in log.lower() and "floating point exception" in log.lower():
            result = robust_probe(root, target, case)
            plan["fixed_probe"] = result
            if result["status"] == "accepted_fixed_probe":
                plan["robust_case"] = target["case"]
                write_json(root / "plan.json", plan)
                seed = ROOT / result["source_shape"]
                outcomes.append(recover(root, "robust", target, commands[target["case"]], seed))

    statuses = set({(row["angle_deg"], row["command_id"]): row["status"] for row in outcomes}.values())
    plan["status"] = ("interrupted" if "interrupted" in statuses or
                      plan.get("fixed_probe", {}).get("status") == "interrupted" else
                      "complete" if statuses == {"accepted"} else "complete_with_unresolved_points")
    write_json(root / "plan.json", plan)


def check_mesh(archive, exit_code=0):
    """Gate the topology and record numerical warnings for the current pass."""
    case = Path.cwd()
    log = (case / "log.checkMesh.recovery").read_text(encoding="utf-8", errors="replace")
    records = {}
    for stage, name in (("before", "boundary.recovery.before"), ("after", "constant/polyMesh/boundary")):
        boundary = (case / name).read_text(encoding="utf-8", errors="replace")
        records[stage] = {}
        for patch in ("canopy", "canopy_slave"):
            block = re.search(r"\b" + patch + r"\s*\{([^{}]*)\}", boundary)
            count = re.search(r"\bnFaces\s+(\d+)\s*;", block[1]) if block else None
            records[stage][patch] = int(count[1]) if count else 0
    fields = {
        "regions": (r"Number of regions:\s*(\d+)", int),
        "min_volume_m3": (r"Min volume\s*=\s*([+\d.eE-]+)", float),
        "max_nonorth_deg": (r"non-orthogonality Max:\s*([+\d.eE-]+)", float),
        "max_skewness": (r"Max skewness\s*=\s*([+\d.eE-]+)", float),
        "failed_check_count": (r"Failed\s+(\d+)\s+mesh checks", int),
    }
    for key, (pattern, cast) in fields.items():
        match = re.search(pattern, log, re.I)
        records[key] = cast(match[1].rstrip(".")) if match else None
    counts = records["after"]
    passed = (exit_code == 0 and records["regions"] == 1 and (records["min_volume_m3"] or 0) > 0 and
              "Error in face pyramids" not in log and
              counts["canopy"] > 0 and counts["canopy"] == counts["canopy_slave"])
    records.update(passed=passed, check_mesh_exit_code=exit_code,
                   scope="topology and face counts; strict geometry check follows CFD")
    archive.mkdir(parents=True, exist_ok=True)
    write_json(archive / "mesh_gate.json", records)
    for name in ("log.split", "log.checkMesh.recovery"):
        path = case / name
        if not passed and path.is_file():
            shutil.copyfile(path, archive / name)
    print(json.dumps(records), flush=True)
    return 0 if passed else 1


def pack(root, plan):
    commands = {case_name(command, angle): command for angle, command in trim.MATRIX}
    points = [point(root, "m1.5", item, commands[item["case"]]) for item in plan["targets"]]
    if "robust_case" in plan:
        item = next(row for row in plan["targets"] if row["case"] == plan["robust_case"])
        points.append(point(root, "robust", item, commands[item["case"]]))
    files, failures = trim.summarize_files(points)
    files.add(root / "plan.json")
    for glob in ("*/*/settings.json", "*/*/cases/*/fields/*/pass*/mesh_gate.json",
                 "*/*/cases/*/fields/*/pass*/log.checkMesh.recovery",
                 "*/*/cases/*/fields/*/pass*/log.split",
                 "fixed_probe/*/probe.json", "fixed_probe/*/out/nos6_held.json",
                 "fixed_probe/*/out/nos6_held.failed", "fixed_probe/*/fields/*/pass*/mesh_gate.json"):
        files.update(path for path in root.glob(glob) if path.is_file())
    target = ROOT / f"sector_recover_summary_{root.name}"
    target.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".recovery-", dir=target) as temp:
        staging = Path(temp)
        rows, columns = trim.case_table(points)
        trim.csv_file(staging / "cases.csv", rows, [*columns, "mesh_factor", "initial_error", "source_path"])
        write_json(staging / "diagnostics.json", failures)
        local = [(path, path.relative_to(ROOT).as_posix()) for path in sorted(files)]
        local += [(path, (root / path.name).relative_to(ROOT).as_posix()) for path in sorted(staging.iterdir())]
        inner = staging / f"sector_recover_{root.name}.tar.gz"
        with tarfile.open(inner, "w:gz", compresslevel=6) as out:
            for path, name in local:
                out.add(path, arcname=name, recursive=False)
        index = staging / "transfer_index.json"
        write_json(index, {"source_job": plan["source_job"], "job": root.name,
                           "status": plan["status"], "mesh_factor": MESH_FACTOR, "background": BACKGROUND,
                           "files": [name for _, name in local],
                           "retained_only_on_cluster": list(trim.RAW_DATA_ON_CLUSTER)})
        bundle = staging / "article_all.zip"
        with ZipFile(bundle, "w", compression=ZIP_STORED) as zipped:
            for path in (inner, index):
                zipped.write(path, path.name)
            zipped.writestr("SHA256SUMS.txt", "".join(f"{digest(p)}  {p.name}\n" for p in (inner, index)))
        with ZipFile(bundle) as zipped:
            if damaged := zipped.testzip():
                raise OSError(f"Invalid ZIP member: {damaged}")
        size = bundle.stat().st_size
        bundle.replace(target / bundle.name)
    print(f"{(target / bundle.name).relative_to(ROOT)}: {size} bytes", flush=True)
    if size > trim.MAIL_LIMIT:
        print("Above 35 MB. The complete archive was kept; agree on the transfer method.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resume", metavar="JOB_ID")
    action.add_argument("--pack-only", metavar="JOB_ID")
    action.add_argument("--check-mesh", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mesh-exit-code", type=int, default=0, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.check_mesh is not None:
        return check_mesh(options.check_mesh, options.mesh_exit_code)
    allocation = os.environ.get("SLURM_JOB_ID", "")
    job = options.resume or options.pack_only or allocation
    if not re.fullmatch(r"[0-9]+", job):
        parser.error("Expected a numeric job ID.")
    root = RUNS / job
    if (options.pack_only or options.resume) and not (root / "plan.json").is_file():
        parser.error(f"Missing recovery plan at {root}")
    if not options.pack_only:
        layout = tuple(os.environ.get(key) for key in
                       ("SLURM_JOB_NUM_NODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK"))
        if layout != (str(trim.NODES), str(trim.WORKERS), str(trim.CASE_RANKS)) or not allocation.isdecimal():
            parser.error("Run through sector_recover.slurm on three nodes.")
        root.mkdir(parents=True, exist_ok=True)
    with trim.campaign_lock(root):
        plan = prepare(root, TARGET_RUN)
        if not options.pack_only:
            execute(root, plan, allocation)
        pack(root, plan)
    return 0


if __name__ == "__main__":
    sys.exit(main())
