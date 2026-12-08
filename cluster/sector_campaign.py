"""Run and package the staged fixed-angle suspension-line campaign."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import time

from sector_optimize import (
    Actuation, Cases, NEUTRAL, ROOT, SLURM_WORKERS, case_name, command_record,
    fixed_angle_command, measure, optimize, quality_rank, read_json, summary, write_json,
)

FRONT = Actuation(front_width=6, front_bp=200)
REAR = Actuation(rear_width=6, rear_bp=200)
INITIAL = (REAR, NEUTRAL, FRONT)
VALIDATION_ANGLES = (45.0, 50.0)
BACKGROUND_FACTOR = 1.25
TRANSFER_BYTES = 32_000_000
SEARCH_ANGLE = 30.0
CAMPAIGN_ROOT = ROOT / "run/sector_campaign"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


class RefinedCases(Cases):
    def __init__(self, root, rules, seeds):
        self.seeds = seeds
        rules.campaign = {
            "background_factor": BACKGROUND_FACTOR,
            "controller_sha256": digest(Path(__file__)),
            "seeds": {case_name(actuation, rules.angle): digest(seed)
                      for actuation, seed in seeds.items()},
        }
        root.mkdir(exist_ok=True)
        super().__init__(root, rules)

    def command_for(self, actuation, passes):
        command = fixed_angle_command(self.args.angle, actuation, self.seeds.get(actuation), passes)
        return [*command, f"--mesh={BACKGROUND_FACTOR:g}"]


def stage_rules(args, angle, max_cases):
    return argparse.Namespace(angle=angle, max_cases=max_cases, max_passes=args.max_passes,
                              shape_tol=.003, k_drift=.006, cfd_drift=.003,
                              stroke_step_bp=50, max_tension=args.max_tension,
                              seed=None, slurm_steps=True)


def pilot_inputs(source, rules):
    seeds = {}
    original = {}
    for actuation in (NEUTRAL, FRONT):
        work = source / "cases" / case_name(actuation, SEARCH_ANGLE)
        sample = measure(work, SEARCH_ANGLE, actuation, rules)
        if sample is None:
            raise ValueError(f"Missing accepted original-grid reference: {work}")
        seeds[actuation] = work / "out/nos6_held_shape.npy"
        original[actuation] = sample
    rear = source / "cases" / case_name(REAR, SEARCH_ANGLE)
    failure = read_json(rear / "out/nos6_held.failed")
    if failure["last_completed_pass"] != 3 or "Unpaired fabric faces" not in failure["error"]:
        raise ValueError(f"Expected the pressure-transfer failure before pass 4: {rear}")
    seeds[REAR] = rear / "fields/nos6_held/pass04/input_shape.npy"
    return seeds, original


def required_sample(evaluate, actuation):
    sample = evaluate(actuation)
    if sample is None:
        raise RuntimeError(f"No accepted FSI result for {case_name(actuation, evaluate.args.angle)}")
    return sample


def paired_result(base, candidate):
    if base["angle_deg"] != candidate["angle_deg"]:
        raise ValueError("Paired samples must use the same angle")
    gain = candidate["quality"] - base["quality"]
    spread = candidate["quality_spread"] + base["quality_spread"]
    return dict(quality_gain=gain, quality_gain_percent=100 * gain / base["quality"]
                if base["quality"] > 0 else None, pair_iteration_spread=spread,
                gain_exceeds_iteration_spread=gain > spread)


def run_campaign(root, args):
    status_path = root / "campaign.json"
    progress = dict(status="running", stage="pilot_m1.25", mesh=BACKGROUND_FACTOR,
                    source_pilot=str(args.pilot_root), line_load_limit_N=args.max_tension)
    write_json(status_path, progress)
    try:
        rules = stage_rules(args, SEARCH_ANGLE, args.max_cases)
        seeds, original = pilot_inputs(args.pilot_root, rules)
        evaluate = RefinedCases(root / "a30", rules, seeds)
        with ThreadPoolExecutor(max_workers=SLURM_WORKERS) as pool:
            pilot = dict(zip(INITIAL, pool.map(lambda a: required_sample(evaluate, a), INITIAL)))
        coarse = paired_result(original[NEUTRAL], original[FRONT])
        fine = paired_result(pilot[NEUTRAL], pilot[FRONT])
        record = dict(original_grid=coarse, refined_grid=fine,
                      refined_points=[command_record(a, {"sample": pilot[a]}) for a in INITIAL],
                      gate_passed=fine["gain_exceeds_iteration_spread"])
        write_json(root / "mesh_gate.json", record)
        if not record["gate_passed"]:
            raise RuntimeError("Front-six gain on m1.25 does not exceed paired iteration spread")

        progress["stage"] = "search_a30"
        write_json(status_path, progress)
        search = {}

        def update(results, status):
            search.update(results=results, status=status)
            write_json(evaluate.root / "summary.json", summary(results, status, rules, evaluate.count))

        optimize(lambda a: required_sample(evaluate, a), rules, update, workers=SLURM_WORKERS)
        if search["status"] == "case_budget_reached":
            progress.update(status="case_budget_reached")
            write_json(status_path, progress)
            return
        if search["status"] != "search_complete":
            raise RuntimeError(f"Search stopped with status {search['status']}")
        results = search["results"]
        accepted = [a for a, item in results.items() if item["status"] == "accepted"]
        if NEUTRAL not in accepted:
            raise RuntimeError("The neutral case is outside the specified acceptance limits")
        best = max(accepted, key=lambda a: quality_rank(a, results))
        best_gain = paired_result(results[NEUTRAL]["sample"], results[best]["sample"])
        progress.update(best=command_record(best, results[best]), a30_comparison=best_gain)
        if best == NEUTRAL or not best_gain["gain_exceeds_iteration_spread"]:
            progress.update(status="no_resolved_gain_at_30_deg")
            write_json(status_path, progress)
            return

        progress["stage"] = "validation_a45_a50"
        write_json(status_path, progress)
        validation_seeds = {a: evaluate.directory / case_name(a, SEARCH_ANGLE)
                            / "out/nos6_held_shape.npy" for a in (NEUTRAL, best)}
        checks = {angle: RefinedCases(root / f"a{angle:g}", stage_rules(args, angle, 2), validation_seeds)
                  for angle in VALIDATION_ANGLES}
        with ThreadPoolExecutor(max_workers=SLURM_WORKERS) as pool:
            jobs = {(angle, a): pool.submit(required_sample, checks[angle], a)
                    for angle in VALIDATION_ANGLES for a in (NEUTRAL, best)}
            comparisons = []
            for angle in VALIDATION_ANGLES:
                base, candidate = (jobs[angle, a].result() for a in (NEUTRAL, best))
                load_ok = (args.max_tension is None or
                           max(base["peak_line_N"], candidate["peak_line_N"]) <= args.max_tension)
                comparison = dict(angle_deg=angle, neutral=command_record(NEUTRAL, {"sample": base}),
                                  selected=command_record(best, {"sample": candidate}),
                                  line_load_limit_met=load_ok, **paired_result(base, candidate))
                comparisons.append(comparison)
                write_json(root / "angle_checks.json", comparisons)
        progress.update(status="complete", angle_checks=comparisons)
        write_json(status_path, progress)
    except Exception as error:
        progress.update(status="needs_review", error=str(error))
        write_json(status_path, progress)
        raise


def result_files(root):
    files = set(root.glob("*.json"))
    for stage in root.glob("a*"):
        files.update(stage.glob("*.json"))
        for case in (stage / "cases").glob("*"):
            files.update((case / "out").glob("nos6_held*"))
            files.update(case.glob("sample.json"))
            files.update(case.glob("driver.log"))
            histories = sorted((p for p in (case / "fields/nos6_held").glob("pass*")
                                if p.is_dir() and p.name[4:].isdigit()),
                               key=lambda p: int(p.name[4:]))
            if histories:
                last = histories[-1]
                files.update(last.glob("input_shape.npy"))
                for kind in ("forces", "surfacePressure", "cut"):
                    files.update((last / "postProcessing" / kind).rglob("*"))
            if not (case / "out/nos6_held.done").is_file():
                files.update((case / "case").glob("log.*"))
    return sorted(p for p in files if p.is_file())


def pack(root, transfer_id):
    destination = ROOT / f"sector_campaign_transfer_{transfer_id}"
    if destination.exists():
        destination = destination.with_name(f"{destination.name}_{time.time_ns()}")
    files = result_files(root)
    if not files:
        raise ValueError(f"No campaign results to package at {root}")
    with TemporaryDirectory(prefix=".sector-transfer-", dir=ROOT) as temporary:
        scratch = Path(temporary)
        ready = scratch / "attachments"
        ready.mkdir()
        archive = scratch / f"sector_campaign_{root.name}.tar.gz"
        with tarfile.open(archive, "w:gz", compresslevel=3) as inner:
            for path in files:
                inner.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
        prefix = destination.name

        def attachment(payload, manifest, name):
            checksum = scratch / manifest
            checksum.write_text(f"{digest(payload)}  {payload.name}\n", encoding="ascii")
            with tarfile.open(ready / name, "w") as bundle:
                bundle.add(payload, arcname=payload.name)
                bundle.add(checksum, arcname=checksum.name)

        if archive.stat().st_size <= TRANSFER_BYTES:
            attachment(archive, "SHA256SUMS.txt", f"{prefix}.tar")
        else:
            with archive.open("rb") as source:
                for index in range(math.ceil(archive.stat().st_size / TRANSFER_BYTES)):
                    suffix = f"part{index:03d}"
                    payload = scratch / f"{archive.name}.{suffix}"
                    size = min(TRANSFER_BYTES, archive.stat().st_size - index * TRANSFER_BYTES)
                    with payload.open("wb") as output:
                        remaining = size
                        while remaining:
                            chunk = source.read(min(remaining, 1 << 20))
                            if not chunk:
                                raise OSError("Unexpected end of campaign archive")
                            output.write(chunk)
                            remaining -= len(chunk)
                    attachment(payload, f"SHA256SUMS.{suffix}.txt", f"{prefix}.{suffix}.tar")
                    payload.unlink()
        ready.rename(destination)
    print(f"Ready to transfer each .tar in {destination.relative_to(ROOT)}/", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--pilot-root", type=Path, default=ROOT / "run/sector_optimize/9126")
    parser.add_argument("--max-cases", type=int, default=60, help="case budget at 30 degrees")
    parser.add_argument("--max-passes", type=int, default=16)
    parser.add_argument("--max-tension", type=float, help="optional per-line limit in newtons")
    parser.add_argument("--pack-only", action="store_true")
    args = parser.parse_args()
    root, args.pilot_root = args.work_root.resolve(), args.pilot_root.resolve()
    if root == CAMPAIGN_ROOT or not root.is_relative_to(CAMPAIGN_ROOT):
        parser.error("--work-root must be a subdirectory of run/sector_campaign")
    if args.max_cases < 5 or args.max_passes < 12:
        parser.error("Use at least five cases and twelve passes")
    if args.max_tension is not None and (not math.isfinite(args.max_tension) or args.max_tension <= 0):
        parser.error("--max-tension must be positive and finite")
    job = os.environ.get("SLURM_JOB_ID")
    allocation = tuple(os.environ.get(key) for key in
                       ("SLURM_JOB_NUM_NODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK"))
    if not args.pack_only and (not job or allocation != ("2", "4", "36")):
        parser.error("Submit the campaign with cluster/sector_campaign.slurm")

    import fcntl
    if args.pack_only and not root.is_dir():
        parser.error(f"Campaign directory does not exist: {root}")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.pack_only:
            pack(root, job or root.name)
        else:
            try:
                run_campaign(root, args)
            finally:
                pack(root, job)


if __name__ == "__main__":
    main()
