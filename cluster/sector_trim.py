"""Run the fixed-angle line-control matrix and refine up to four moment zeros."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import deque
from contextlib import contextmanager
import csv
import itertools
import os
from pathlib import Path
import re
import shutil
from statistics import median
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZIP_STORED, ZipFile

from sector_campaign import BACKGROUND_FACTOR, FRONT, digest, stage_rules
from sector_optimize import (
    Actuation, CASE_RANKS, Cases, NEUTRAL, ROOT, case_name,
    command_record, fixed_angle_command, read_json, write_json,
)
from sector_overnight import RAW_DATA_ON_CLUSTER, failure_details


ANGLES = (0.0, 35.0, 40.0, 45.0, 50.0)
COMMANDS = (
    NEUTRAL,
    *(Actuation(front_width=6, front_bp=stroke) for stroke in (100, 200, 300, 400)),
    *(Actuation(rear_width=6, rear_bp=stroke) for stroke in (100, 200, 300, 400)),
    *(Actuation(front_width=3, front_bp=stroke) for stroke in (200, 400)),
    *(Actuation(rear_width=3, rear_bp=stroke) for stroke in (200, 400)),
    *(Actuation(6, 6, front, rear) for front, rear in ((200, 100), (100, 200), (200, 200))),
)
PRIORITY = tuple(itertools.product((45.0, 50.0), (NEUTRAL, FRONT)))
MATRIX = PRIORITY + tuple(
    point for point in itertools.product((45.0, 50.0, 40.0, 35.0, 0.0), COMMANDS)
    if point not in PRIORITY
)
MAX_PASSES = 16
NODES = 3
SLOTS_PER_NODE = 2
WORKERS = NODES * SLOTS_PER_NODE
# The published two-node driver differs only in scheduling and its documentation.
# Keep its existing per-angle settings valid when resuming with six slots.
TWO_NODE_DRIVER_SHA256 = "9c2324575665a87065347e0e456a841d76eca39d43421ff6b7bec83ec5076332"
RUNS = ROOT / "run/sector_trim"
MAIL_LIMIT = 35_000_000
SOLVER_NAME = "nos6_held"
REFERENCE = ROOT / "run/sector_campaign/9136/a30/cases" / case_name(NEUTRAL, 30.0)


def command_id(command):
    return case_name(command, 0.0).rsplit("_a", 1)[0]


def work_dir(root, stage, angle, command):
    return root / stage / f"a{angle:.6f}" / "cases" / case_name(command, angle)


def point_record(root, stage, angle, command):
    work = work_dir(root, stage, angle, command)
    record = work / "sample.json"
    failure = work / "controller_error.json"
    marker = work / "out" / f"{SOLVER_NAME}.failed"
    if record.is_file():
        result = read_json(record)
    elif marker.is_file():
        result = {"status": "solver_failed", "sample": None, "error": read_json(marker)["error"]}
    elif failure.is_file():
        result = read_json(failure)
    else:
        result = {"status": "interrupted" if work.exists() else "not_started", "sample": None}
    return command_record(command, {
        **result, "angle_deg": angle, "stage": stage,
        "command_id": command_id(command), "path": work.relative_to(ROOT).as_posix(),
    })


def moment_sign(sample):
    moment = sample["moment_coefficients"][1]
    spread = sample["moment_iteration_spread"][1]
    if abs(moment) <= spread:
        return 0
    return 1 if moment > 0 else -1


def trim_estimate(samples):
    """Find returning crossings of the held-canopy moment curve."""
    samples = sorted(samples, key=lambda row: row["angle_deg"])
    signed = [sample for sample in samples if moment_sign(sample)]
    brackets = []
    for lower, upper in zip(signed, signed[1:]):
        if moment_sign(lower) != 1 or moment_sign(upper) != -1:
            continue
        a, b = lower["angle_deg"], upper["angle_deg"]
        ml, mu = lower["moment_coefficients"][1], upper["moment_coefficients"][1]
        fraction = ml / (ml - mu)
        alpha = a + fraction * (b - a)
        drag = lower["drag_coefficient"] + fraction * (
            upper["drag_coefficient"] - lower["drag_coefficient"]
        )
        lift = lower["lift_coefficient"] + fraction * (
            upper["lift_coefficient"] - lower["lift_coefficient"]
        )
        brackets.append({
            "angle_deg": alpha, "interval_deg": [a, b], "quality": abs(lift / drag),
            "quality_basis": "linear_interpolation",
            "signed_quality": lift / drag, "moment_slope_per_deg": (mu - ml) / (b - a),
            "endpoint_moment_coefficients": [ml, mu],
            "endpoint_moment_spreads": [row["moment_iteration_spread"][1] for row in (lower, upper)],
        })
    estimate = max(brackets, key=lambda row: row["quality"], default=None)
    return {
        "status": "returning_crossing_estimated" if estimate else "no_resolved_returning_crossing",
        "estimate": estimate, "returning_crossings": brackets,
        "unresolved_sign_angles_deg": [row["angle_deg"] for row in samples if not moment_sign(row)],
        "accepted_angles_deg": [row["angle_deg"] for row in samples],
    }


def accepted_samples(points, command):
    return [point["sample"] for point in points
            if point["command_id"] == command_id(command) and point["sample"] is not None]


def trim_table(points):
    table = [command_record(command, {
        "command_id": command_id(command), **trim_estimate(accepted_samples(points, command)),
    }) for command in COMMANDS]
    refinements = {point["command_id"]: point for point in points if point["stage"] == "refinement"}
    for row in table:
        estimate = row["estimate"]
        refinement = refinements.get(row["command_id"])
        row["refinement"] = refinement
        sample = refinement["sample"] if refinement else None
        if estimate and sample:
            lower, upper = estimate["interval_deg"]
            if lower < sample["angle_deg"] < upper and not moment_sign(sample):
                row["estimate"] = {
                    **estimate, "interpolated_angle_deg": estimate["angle_deg"],
                    "angle_deg": sample["angle_deg"], "quality": sample["quality"],
                    "signed_quality": sample["signed_quality"],
                    "quality_basis": "measured_at_moment_within_iteration_spread",
                }
    neutral_quality = table[0]["estimate"]["quality"] if table[0]["estimate"] else None
    for row in table:
        estimate = row["estimate"]
        row["gain_over_neutral"] = (estimate["quality"] - neutral_quality
                                    if estimate and neutral_quality is not None else None)
    return table


def leaders(table):
    controlled = [row for row in table[1:] if row["estimate"] is not None]
    return sorted(controlled, key=lambda row: (-row["estimate"]["quality"], row["command_id"]))


def refinement_plan(table, main_points):
    selected = [table[0], *leaders(table)[:3]]
    commands = {command_id(command): command for command in COMMANDS}
    locations = {(point["command_id"], point["angle_deg"]) for point in main_points}
    plan = []
    for row in selected:
        estimate = row["estimate"]
        if not estimate:
            continue
        angle = round(estimate["angle_deg"], 6)
        lower, upper = estimate["interval_deg"]
        if (row["command_id"], angle) in locations:
            # A grid point with unresolved sign may already coincide with the secant estimate.
            # Bisect the largest remaining interval within the bracket in that case.
            nodes = sorted({a for name, a in locations
                            if name == row["command_id"] and lower <= a <= upper})
            a, b = max(zip(nodes, nodes[1:]), key=lambda pair: pair[1] - pair[0])
            angle = round((a + b) / 2, 6)
        if lower < angle < upper:
            plan.append((angle, commands[row["command_id"]]))
    return plan


class TrimCases(Cases):
    def command_for(self, actuation, passes):
        command = fixed_angle_command(self.args.angle, actuation, self.args.seed, passes)
        return [*command, f"--mesh={BACKGROUND_FACTOR:g}"]


def run_batch(root, stage, work, seed):
    evaluators = {}
    driver_hash = digest(Path(__file__))
    for angle in dict.fromkeys(angle for angle, _ in work):
        directory = root / stage / f"a{angle:.6f}"
        directory.mkdir(parents=True, exist_ok=True)
        rules = stage_rules(SimpleNamespace(max_passes=MAX_PASSES, max_tension=None), angle, len(COMMANDS))
        rules.seed = seed
        settings = directory / "settings.json"
        recorded_hash = read_json(settings)["options"].get("trim_driver_sha256") if settings.is_file() else None
        rules.trim_driver_sha256 = (
            TWO_NODE_DRIVER_SHA256 if recorded_hash == TWO_NODE_DRIVER_SHA256 else driver_hash
        )
        rules.mesh_factor = BACKGROUND_FACTOR
        evaluators[angle] = TrimCases(directory, rules)

    def evaluate(angle, command):
        folder = work_dir(root, stage, angle, command)
        terminal = folder / "out" / f"{SOLVER_NAME}.failed"
        if terminal.is_file():
            return
        try:
            evaluators[angle](command)
        except (OSError, RuntimeError, ValueError) as error:
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / "controller_error.json", {
                "status": "solver_failed" if terminal.exists() else "interrupted",
                "sample": None, "error": str(error),
            })
        result = point_record(root, stage, angle, command)
        print(f"{stage} {folder.name}: {result['status']}", flush=True)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(evaluate, angle, command) for angle, command in work]
        for future in as_completed(futures):
            future.result()


def planned_refinements(info):
    commands = {command_id(command): command for command in COMMANDS}
    return [(point["angle_deg"], commands[point["command_id"]])
            for point in info.get("refinements", [])]


def initialize(root, requested_seed):
    root.mkdir(parents=True, exist_ok=True)
    state = root / "campaign.json"
    stored_seed = root / "seed.npy"
    if state.exists():
        info = read_json(state)
        expected = info["seed_sha256"]
        if (digest(stored_seed) if stored_seed.exists() else None) != expected:
            raise ValueError("Stored seed differs from campaign metadata.")
        if requested_seed is not None and digest(requested_seed) != expected:
            raise ValueError("Use a new job for a different seed.")
        return info, stored_seed if expected else None
    source = requested_seed
    if source is None:
        record = REFERENCE / "sample.json"
        candidate = REFERENCE / "out" / f"{SOLVER_NAME}_shape.npy"
        done = REFERENCE / "out" / f"{SOLVER_NAME}.done"
        if record.is_file() and candidate.is_file() and done.is_file():
            if read_json(record)["status"] == "accepted":
                source = candidate
    if source is not None:
        temporary = stored_seed.with_suffix(".tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(stored_seed)
    info = {
        "job": root.name, "allocations": [], "status": "ready",
        "main_points": len(MATRIX), "max_refinements": 4,
        "seed_origin": str(source) if source is not None else "symmetric pressure preload",
        "seed_sha256": digest(stored_seed) if source is not None else None,
        "angles_deg": list(ANGLES), "max_coupling_passes": MAX_PASSES,
        "background_cells": [50, 50, 80], "ranks_per_case": CASE_RANKS,
        "pilot_commands": [command_id(NEUTRAL), command_id(FRONT)],
    }
    write_json(state, info)
    return info, stored_seed if source is not None else None


def run(root, job, seed):
    state = root / "campaign.json"
    info, seed = initialize(root, seed)
    if job not in info["allocations"]:
        info["allocations"].append(job)
    if "refinements" not in info:
        info["status"] = "main_running"
        write_json(state, info)
        run_batch(root, "main", MATRIX, seed)
        points = [point_record(root, "main", angle, command) for angle, command in MATRIX]
        if any(point["status"] == "interrupted" for point in points):
            info["status"] = "main_interrupted"
            write_json(state, info)
            return
        plan = refinement_plan(trim_table(points), points)
        info["refinements"] = [{"angle_deg": angle, "command_id": command_id(command)}
                               for angle, command in plan]
    info["status"] = "refinement_running"
    write_json(state, info)
    plan = planned_refinements(info)
    if plan:
        run_batch(root, "refinement", plan, seed)
    points = [point_record(root, "refinement", angle, command) for angle, command in plan]
    if any(point["status"] == "interrupted" for point in points):
        info["status"] = "refinement_interrupted"
    else:
        outcomes = [point_record(root, "main", angle, command) for angle, command in MATRIX] + points
        info["status"] = ("complete" if all(point["status"] == "accepted" for point in outcomes)
                          else "complete_with_unresolved_points")
    write_json(state, info)


def csv_file(path, rows, keys):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def case_table(points):
    columns = ["stage", "command_id", "angle_deg", "status", "passes", "front_percent", "rear_percent",
               "front_line_ids", "rear_line_ids", "drag_coefficient", "lift_coefficient",
               "side_force_coefficient", "quality", "signed_quality", "quality_spread",
               "last_completed_pass", "cells_last_pass",
               "force_x_N", "force_y_N", "force_z_N", "moment_x_Nm", "moment_y_Nm", "moment_z_Nm",
               "pitch_coefficient", "pitch_iteration_spread", "peak_line_N", "error"]
    tension_columns = [f"line_{line:02d}_N" for line in range(1, 25)]
    rows = []
    for point in points:
        sample = point["sample"] or {}
        history_file = ROOT / point["path"] / "out" / f"{SOLVER_NAME}.json"
        recent = read_json(history_file)[-3:] if history_file.is_file() else []
        last = recent[-1] if recent else {}
        if sample and len(recent) == 3:
            force = [median(values) for values in zip(*(row["aero_force_xyz_N"] for row in recent))]
            torque = [median(values) for values in zip(*(row["aero_moment_xyz_Nm"] for row in recent))]
        else:
            force, torque = [None] * 3, [None] * 3
        rows.append({
            **point, **sample, "front_percent": point["front"]["shortening_percent"],
            "rear_percent": point["rear"]["shortening_percent"],
            "front_line_ids": " ".join(map(str, point["front"]["line_ids"])),
            "rear_line_ids": " ".join(map(str, point["rear"]["line_ids"])),
            "last_completed_pass": last.get("pass"), "cells_last_pass": last.get("cells"),
            **{f"force_{axis}_N": value for axis, value in zip("xyz", force)},
            **{f"moment_{axis}_Nm": value for axis, value in zip("xyz", torque)},
            "pitch_coefficient": sample.get("moment_coefficients", [None] * 3)[1],
            "pitch_iteration_spread": sample.get("moment_iteration_spread", [None] * 3)[1],
            **dict(zip(tension_columns, sample.get("line_tensions_N", []))),
        })
    return rows, [*columns, *tension_columns]


def trim_csv(path, table):
    rows = []
    for row in table:
        estimate = row["estimate"] or {}
        lower, upper = estimate.get("interval_deg", [None, None])
        refinement = row.get("refinement") or {}
        measured = refinement.get("sample") or {}
        rows.append({
            **row, **estimate, "interval_min_deg": lower, "interval_max_deg": upper,
            "refinement_angle_deg": refinement.get("angle_deg"),
            "refinement_status": refinement.get("status"),
            "refinement_pitch": measured.get("moment_coefficients", [None] * 3)[1],
            "refinement_pitch_spread": measured.get("moment_iteration_spread", [None] * 3)[1],
            "refinement_quality": measured.get("quality"),
        })
    csv_file(path, rows, [
        "command_id", "status", "interval_min_deg", "interval_max_deg", "angle_deg",
        "moment_slope_per_deg", "quality", "signed_quality", "quality_basis", "gain_over_neutral",
        "refinement_angle_deg", "refinement_status", "refinement_pitch",
        "refinement_pitch_spread", "refinement_quality",
    ])


def export_figures(points, table):
    files, exported = [], []
    for row in (table[0], *leaders(table)[:3]):
        candidates = [point for point in points if point["command_id"] == row["command_id"]
                      and point["sample"] is not None]
        estimate = row["estimate"]
        if not candidates:
            exported.append({"command_id": row["command_id"], "status": "no_accepted_case"})
            continue
        angle = estimate["angle_deg"] if estimate else 45.0
        point = min(candidates, key=lambda p: abs(p["angle_deg"] - angle))
        case = ROOT / point["path"]
        run_pass = point["sample"]["passes"]
        folder = case / "fields" / SOLVER_NAME / f"pass{run_pass:02d}"
        history = read_json(case / "out" / f"{SOLVER_NAME}.json")
        step = next(item for item in history if item["pass"] == run_pass)
        time = str(step["iters"])
        post = folder / "postProcessing"
        expected = [
            post / "surfacePressure" / time / "master.vtp",
            post / "surfacePressure" / time / "slave.vtp",
            post / "cut" / time / "plane.vtp",
            folder / "polyMesh" / "boundary",
        ]
        present = [path for path in expected if path.is_file()]
        files.extend(present)
        exported.append({
            "command_id": row["command_id"], "case": point["path"],
            "angle_deg": point["angle_deg"], "pass": run_pass, "cells": step["cells"],
            "snapshot_scope": "CFD input shape and pressure from the same completed pass",
            "missing": [path.relative_to(folder).as_posix() for path in expected if path not in present],
        })
    return files, exported


def summarize_files(points):
    files, failures = set(), {}
    out_names = (".json", "_config.json", ".done", ".failed", ".НЕСОШЁЛСЯ", "_shape.npy")
    for point in points:
        case = ROOT / point["path"]
        out = case / "out"
        files.update(path for path in (case / "sample.json", case / "controller_error.json",
                     *(out / f"{SOLVER_NAME}{suffix}" for suffix in out_names)) if path.is_file())
        history = out / f"{SOLVER_NAME}.json"
        if history.is_file():
            rows = read_json(history)
            if rows:
                used = case / "fields" / SOLVER_NAME / f"pass{rows[-1]['pass']:02d}" / "input_shape.npy"
                if used.is_file():
                    files.add(used)
        for report in (case/"fields"/SOLVER_NAME).glob("pass*/mesh_repair.json"):
            if read_json(report).get("accepted") not in (None,"initial"):
                files.add(report)
        if case.is_dir() and point["status"] != "accepted":
            passes = (case / "fields" / SOLVER_NAME).glob("pass[0-9]*")
            failed = max((folder for folder in passes if folder.name[4:].isdigit()
                          and (folder / "input_shape.npy").is_file()),
                         key=lambda folder: int(folder.name[4:]), default=None)
            if failed is not None:
                for name in ("input_shape.npy", "surface_gate.json", "mesh_gate.json",
                             "mesh_repair.json","log.checkMesh.recovery", "log.snappyHexMesh", "log.blockMesh"):
                    path = failed / name
                    if path.is_file():
                        files.add(path)
                files.update(path for pattern in ("*/mesh_gate.json","*/generation.json")
                             for path in (failed/"mesh_repair").glob(pattern) if path.is_file())
            diagnostics = failure_details(case)
            log = case / "driver.log"
            if log.is_file():
                with log.open(encoding="utf-8", errors="replace") as stream:
                    diagnostics["driver_tail"] = list(deque(stream, maxlen=40))
            failures[point["path"]] = {"case_status": point["status"], **diagnostics}
    return files, failures


def pack(root):
    info = read_json(root / "campaign.json")
    main = [point_record(root, "main", angle, command) for angle, command in MATRIX]
    refine = [point_record(root, "refinement", angle, command)
              for angle, command in planned_refinements(info)]
    points = main + refine
    table = trim_table(points)
    files, failures = summarize_files(points)
    figures, exports = export_figures(points, table)
    files.update(figures)
    files.update(path for path in root.glob("*/*/settings.json") if path.is_file())
    files.add(root / "campaign.json")
    if (root / "seed.npy").is_file():
        files.add(root / "seed.npy")
    destination = ROOT / f"sector_trim_summary_{root.name}"
    destination.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".trim-", dir=destination) as directory:
        tmp = Path(directory)
        rows, columns = case_table(points)
        csv_file(tmp / "cases.csv", rows, columns)
        trim_csv(tmp / "trim.csv", table)
        write_json(tmp / "trim.json", {
            "moment_reference": "canopy and cords, about common line confluence",
            "ranking": [row["command_id"] for row in leaders(table)],
            "commands": table,
        })
        write_json(tmp / "diagnostics.json", failures)
        write_json(tmp / "figure_exports.json", exports)
        mappings = [(path, path.relative_to(ROOT).as_posix()) for path in sorted(files)]
        mappings += [(path, (root / path.name).relative_to(ROOT).as_posix())
                     for path in sorted(tmp.iterdir())]
        archive = tmp / f"sector_trim_{root.name}_summary.tar.gz"
        with tarfile.open(archive, "w:gz", compresslevel=6) as tar:
            for path, name in mappings:
                tar.add(path, arcname=name, recursive=False)
        index = tmp / "transfer_index.json"
        write_json(index, {
            "job": root.name, "status": info["status"], "scheduled_main_points": len(main),
            "scheduled_refinements": len(refine),
            "point_status_counts": {status: sum(p["status"] == status for p in points)
                                    for status in sorted({p["status"] for p in points})},
            "files": [name for _, name in mappings],
            "retained_only_on_cluster": list(RAW_DATA_ON_CLUSTER),
        })
        manifest = "".join(f"{digest(path)}  {path.name}\n" for path in (archive, index))
        full = tmp / "article_all.zip"
        with ZipFile(full, "w", compression=ZIP_STORED) as output:
            for path in (archive, index):
                output.write(path, path.name)
            output.writestr("SHA256SUMS.txt", manifest)
        with ZipFile(full) as output:
            if (damaged := output.testzip()) is not None:
                raise OSError(f"Corrupt ZIP member: {damaged}")
        size = full.stat().st_size
        full.replace(destination / full.name)
    print(f"{(destination / full.name).relative_to(ROOT)}: {size} bytes", flush=True)
    if size > MAIL_LIMIT:
        print("Above 35 MB. The complete archive was kept; agree on the transfer method.", flush=True)


@contextmanager
def campaign_lock(root):
    import fcntl

    with (root / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"An allocation or packer is already using {root}.")
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list", action="store_true", help="show the planned 80 points without CFD")
    action.add_argument("--resume", metavar="JOB_ID", help="continue the campaign from its first job ID")
    action.add_argument("--pack-only", metavar="JOB_ID", help="package a stopped or completed campaign")
    parser.add_argument("--seed", type=Path, help="optional initial neutral shape for a new campaign")
    opts = parser.parse_args()
    if opts.list:
        for angle, command in MATRIX:
            print(case_name(command, angle))
        print(f"{len(MATRIX)} main points and up to 4 refinements")
        return
    if opts.seed is not None and (opts.resume or opts.pack_only):
        parser.error("--seed is only used when starting a new campaign")
    job = os.environ.get("SLURM_JOB_ID", "")
    campaign = opts.resume or opts.pack_only or job
    if not re.fullmatch(r"[0-9]+", campaign):
        parser.error("Expected a numeric Slurm job ID")
    root = RUNS / campaign
    if (opts.resume or opts.pack_only) and not (root / "campaign.json").is_file():
        parser.error(f"No existing campaign at {root}")
    if not opts.pack_only:
        allocation = tuple(os.environ.get(name) for name in
                           ("SLURM_JOB_NUM_NODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK"))
        expected = (str(NODES), str(WORKERS), str(CASE_RANKS))
        if not re.fullmatch(r"[0-9]+", job) or allocation != expected:
            parser.error(f"Requires {NODES} Slurm nodes, {WORKERS} slots and {CASE_RANKS} ranks per slot")
        root.mkdir(parents=True, exist_ok=True)
    with campaign_lock(root):
        if not opts.pack_only:
            run(root, job, opts.seed.resolve(strict=True) if opts.seed else None)
        pack(root)


if __name__ == "__main__":
    main()
