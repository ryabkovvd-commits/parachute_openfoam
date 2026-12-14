#!/usr/bin/env python3
"""Single-sbatch array dispatcher and automatic mail-ready archiver for all
follow-up article calculations (`article_followup_all.slurm`).

Launches ALL 34 follow-up tasks with ONE `sbatch` command:
  sbatch cluster/article_followup_all.slurm

Resource cap: `-N 1 -n 72 --array=0-33%3 -t 2-00:00:00 --signal=B:TERM@300`
(strictly <= 3 nodes x 72 cores = 216 cores simultaneously, no `--mem=`,
zero `sbatch` calls from compute nodes).

Task breakdown (zero overlap with already completed jobs 9296/9393/9394):
  0..3   : 4 flight-dynamics & control blocks (72-core multiprocessing each):
           dyn_mc_guidance (N=200 MC, 2 controllers, M2..M7 & A2/A3b/A5/A6),
           dyn_sensitivity_validation (lateral/spin, AM +-30%, riser, benchmarks),
           dyn_m9_stability_map (2D C_mq x k_w pure delay vs 1st-order filter),
           dyn_12dof_snap_map (slack x stiffness & vertical gust snap loads).
  4..13  : wave2b (10 P0 lateral-sector `left6` CFD/FSI cases, m1.25)
  14..18 : wave1b (5 P0 trim-zone 45 & 50 deg CFD/FSI cases, m1.5, --robust)
  19..28 : wave2a (10 P0 intermediate 10 & 20 deg CFD/FSI cases, m1.25)
  29..32 : wave3b (4 P1 collapse-boundary 52 & 55 deg with self-contact, m1.5)
  33     : wave3c (1 P1 unsteady URANS breathing check at alpha=15 deg, 2.0 s)

All sector CFD cases pass `--mesh-gate=topology`, which enforces exact 100%
canopy/canopy_slave face pairing, single connected region, positive cell
volumes, and max non-orthogonality < 75 deg / skewness < 15 (with automatic
`delayed_baffle` fallback) without rejecting valid snappyHexMesh baffle meshes
on benign concave-cell warnings.

Automatic mail-ready archiving: the last task to finish acquires an atomic
POSIX `mkdir` lock (with `squeue` fallback for OOM/cancelled tasks and
`SIGTERM` trap), writes `CHAIN_STATUS_<TAG>.txt` + `sacct_<JOBID>.txt`, and
builds outer `.zip` archive(s) <= 32 MB containing `<TAG>_data.tar.gz` (or
numbered `.partXXX`) + `SHA256SUMS*.txt`.
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import round_aero_matrix as ram  # noqa: E402

PRUNE_DIRS = {
    "polyMesh",
    "dynamicCode",
    "0_uniform_backup",
    "__pycache__",
    "code",
}
SKIP_EXTS = {
    ".stl", ".obj", ".png", ".svg", ".pdf", ".gif",
    ".zip", ".gz", ".tar", ".o", ".dep", ".pyc",
}
KEEP_EXTS = {
    ".json", ".csv", ".md", ".txt", ".dat", ".npy",
    ".done", ".failed", ".fixed",
}
KEEP_NAMES = {
    "driver.log", "solve.log", "cords",
    "transportProperties", "turbulenceProperties",
}

DEFAULT_LIMIT_BYTES = 32_000_000
DEFAULT_PART_BYTES = 31_000_000
STALE_LOCK_SECONDS = 1800.0


@dataclass(frozen=True)
class FollowupTask:
    index: int
    kind: str  # "dynamics" | "cfd"
    wave: str
    priority: str
    gap_id: str
    label: str
    needs_scipy: bool = False
    case: ram.AeroCase | None = None
    note: str = ""


def build_tasks() -> list[FollowupTask]:
    """Build the ordered 34-task campaign (0..3 dynamics, 4..33 missing CFD)."""
    waves = ram.build_all_cases()
    tasks: list[FollowupTask] = []

    def add_dyn(label: str, priority: str, gap_id: str, note: str) -> None:
        tasks.append(FollowupTask(
            index=len(tasks), kind="dynamics", wave="dynamics",
            priority=priority, gap_id=gap_id, label=label,
            needs_scipy=False, case=None, note=note,
        ))

    def add_cfd(c: ram.AeroCase) -> None:
        tasks.append(FollowupTask(
            index=len(tasks), kind="cfd", wave=c.wave,
            priority=c.priority, gap_id=c.gap_id, label=c.case_id,
            needs_scipy=(c.self_contact_gap is not None), case=c, note=c.note,
        ))

    # 0..3: Flight-dynamics & control blocks (finish in minutes on 72 cores)
    add_dyn(
        "dyn_mc_guidance", "P0", "D1",
        "N=200 Monte Carlo sheared-wind+gust guidance across M2..M7 & A2/A3b/A5/A6 on 2 controllers",
    )
    add_dyn(
        "dyn_sensitivity_validation", "P0", "D2",
        "Sensitivity (lateral_gain, spin_moment_gain, AM +-30%, riser l_r) + physical benchmarks",
    )
    add_dyn(
        "dyn_m9_stability_map", "P1", "D3",
        "2D (C_mq, k_w) Hopf/LCO stability map: Shilov pure delay vs 1st-order filter (2 polars)",
    )
    add_dyn(
        "dyn_12dof_snap_map", "P1", "D4",
        "12-DOF (M8) slack x stiffness snap-load map + vertical gust comparison vs M5",
    )

    # 4..13: Wave 2B (P0, G4) — 10 lateral-sector left6 points (all failed in 9394 on strict gate)
    for c in waves["wave2b"]:
        add_cfd(c)

    # 14..18: Wave 1B (P0, G1) — 5 trim-zone 45 & 50 deg points
    # (Skip w1b_a50_neutral_000 already completed in 9296/06_refine_45_50;
    #  keep w1b_a45_neutral_000 because 9296/a45 failed on unpaired faces at pass 5.)
    for c in waves["wave1b"]:
        if c.case_id == "w1b_a50_neutral_000":
            continue
        add_cfd(c)

    # 19..28: Wave 2A (P0, G3) — 10 intermediate 10 & 20 deg points
    for c in waves["wave2a"]:
        add_cfd(c)

    # 29..32: Wave 3B (P1, G7) — 4 collapse-boundary 52 & 55 deg points with self-contact
    for c in waves["wave3b"]:
        add_cfd(c)

    # 33: Wave 3C (P1, G8) — alpha=15 deg URANS breathing (0 deg already completed in 9394)
    for c in waves["wave3c"]:
        if c.case_id == "w3c_a00_urans_2s":
            continue
        add_cfd(c)

    return tasks


def build_task_argv(
    spec: FollowupTask,
    python_exe: str,
    repo: Path,
    work_dir: Path,
    cores: int,
    *,
    smoke: bool = False,
) -> list[str]:
    if spec.kind == "dynamics":
        script = repo / "coupled" / "round_flight_6dof" / "followup_studies.py"
        argv = [
            python_exe, "-B", "-u", str(script),
            "--task", spec.label,
            "--output", str(work_dir),
            "--workers", str(max(1, cores)),
        ]
        if smoke:
            argv.append("--smoke")
        return argv

    assert spec.case is not None
    has_gate = (repo / "coupled" / "sector_recovery_mesh.py").is_file() and (repo / "cluster" / "sector_recover.py").is_file()
    argv = spec.case.build_argv(python_exe, repo, enable_mesh_gate=has_gate)
    # Apply topology mesh gate whenever sector_pull triggers mesh_preflight in cs.py
    patch_arg = next((a for a in argv if a.startswith("--patch=")), "")
    patches = set(patch_arg.split("=", 1)[1].split(",")) if patch_arg else set()
    if {"nos6", "sector_pull"}.issubset(patches):
        argv.append("--mesh-gate=topology")
    return argv


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def has_scipy() -> bool:
    return importlib.util.find_spec("scipy") is not None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def acquire_mkdir_lock(lock_dir: Path, timeout_s: float = 900.0) -> bool:
    deadline = time.monotonic() + timeout_s
    owner = f"{socket.gethostname()}:{os.getpid()}:{time.time():.1f}\n"
    while True:
        try:
            lock_dir.mkdir(parents=False, exist_ok=False)
            try:
                (lock_dir / "owner.txt").write_text(owner, encoding="utf-8")
            except OSError:
                pass
            return True
        except FileExistsError:
            try:
                age = time.time() - lock_dir.stat().st_mtime
                if age > STALE_LOCK_SECONDS:
                    shutil.rmtree(lock_dir, ignore_errors=True)
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.25)


def release_mkdir_lock(lock_dir: Path) -> None:
    shutil.rmtree(lock_dir, ignore_errors=True)


def other_active_array_tasks(job_id: str, self_task_id: int) -> int | None:
    """Return number of other PD/R array tasks for job_id, or None if squeue unavailable."""
    if not shutil.which("squeue"):
        return None
    try:
        proc = subprocess.run(
            ["squeue", "-h", "-j", str(job_id), "-t", "PD,R", "-o", "%i"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    self_tok = f"{job_id}_{self_task_id}"
    others = 0
    for raw in proc.stdout.splitlines():
        tok = raw.strip()
        if not tok or tok == self_tok:
            continue
        if tok.startswith(f"{job_id}_") or tok == str(job_id):
            others += 1
    return others


def want_file(rel_posix: str, name: str, include_vtp: bool) -> bool:
    low = name.lower()
    if any(low.endswith(ext) for ext in SKIP_EXTS):
        return False
    if name.endswith(".НЕСОШЁЛСЯ"):
        return True
    _, ext = os.path.splitext(name)
    if ext.lower() in KEEP_EXTS:
        return True
    if name in KEEP_NAMES or name.startswith("log.") or (name.startswith("boundary.") and name.endswith("Split")):
        return True
    if "/system/" in rel_posix or "/out/." in rel_posix:
        return True
    if "/postProcessing/forces" in rel_posix or "/postProcessing/force" in rel_posix or "/postProcessing/yPlus" in rel_posix:
        return True
    if include_vtp and "/postProcessing/surfacePressure/" in rel_posix and name in {"master.vtp", "slave.vtp"}:
        return True
    return False


def build_archive(
    repo: Path,
    job_id: str,
    tag: str,
    limit_bytes: int,
    part_bytes: int,
    include_vtp: bool,
) -> list[Path]:
    run_root = repo / "run" / "article_followup" / job_id
    state_dir = run_root / ".state"

    if shutil.which("sacct") and run_root.is_dir():
        try:
            sp = subprocess.run(
                [
                    "sacct", "-j", str(job_id),
                    "--format=JobIDRaw,JobName%18,State%16,ExitCode,Elapsed,NNodes,NCPUS,NodeList%24",
                ],
                capture_output=True, text=True, timeout=15, check=False,
            )
            if sp.stdout.strip():
                (run_root / f"sacct_{job_id}.txt").write_text(sp.stdout, encoding="utf-8")
        except Exception:
            pass

    selected: set[str] = set()
    dir_summary: list[str] = []
    if run_root.is_dir():
        cnt = 0
        for root, dirs, files in os.walk(run_root):
            dirs[:] = sorted(d for d in dirs if d not in PRUNE_DIRS and not d.startswith("processor"))
            rp = Path(root)
            for fname in sorted(files):
                fpath = rp / fname
                rel = fpath.relative_to(repo).as_posix()
                if want_file(rel, fname, include_vtp):
                    selected.add(rel)
                    cnt += 1
        dir_summary.append(f"[DIR] {run_root.relative_to(repo).as_posix()}  (packed_files={cnt})")
    else:
        dir_summary.append(f"[MISSING] {run_root.relative_to(repo).as_posix()}")

    # Capture matching Slurm stdout logs in repo root
    for p in sorted(repo.glob(f"*-{job_id}*.out")):
        if p.is_file():
            selected.add(p.relative_to(repo).as_posix())

    # Collect per-task records for CHAIN_STATUS
    done_records: list[dict[str, Any]] = []
    if state_dir.is_dir():
        for fp in sorted(state_dir.glob("task_*.done")):
            try:
                done_records.append(json.loads(fp.read_text(encoding="utf-8")))
            except Exception:
                pass
    done_records.sort(key=lambda r: int(r.get("task_id", -1)))
    status_counts: dict[str, int] = {}
    for rec in done_records:
        st = str(rec.get("status", "unknown"))
        status_counts[st] = status_counts.get(st, 0) + 1

    status_lines = [
        f"tag={tag}",
        f"job_id={job_id}",
        f"created_utc={utc_now()}",
        f"repo_root={repo}",
        f"recorded_done_tasks={len(done_records)}",
        f"status_counts={json.dumps(status_counts, ensure_ascii=False, sort_keys=True)}",
        f"packed_files={len(selected)}",
        "",
        "--- DIRECTORIES ---",
        *dir_summary,
        "",
        "--- TASKS ---",
    ]
    for rec in done_records:
        status_lines.append(
            f"  [{int(rec.get('task_id', -1)):02d}] {rec.get('label', '?'):<30} "
            f"status={rec.get('status', '?'):<18} rc={rec.get('rc', '?')} "
            f"elapsed={rec.get('elapsed_s', 0):.1f}s host={rec.get('host', '?')} "
            f"cores={rec.get('cores', '?')}"
        )

    out_dir = repo / f"transfer_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_zip in out_dir.glob(f"{tag}_mail*.zip"):
        old_zip.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory(prefix=f".pack_{tag}_", dir=str(out_dir)) as td:
        tmp = Path(td)
        status_file = tmp / f"CHAIN_STATUS_{tag}.txt"
        status_file.write_text("\n".join(status_lines) + "\n", encoding="utf-8")

        manifest_lines = [
            f"tag={tag}",
            f"job_id={job_id}",
            f"created_utc={utc_now()}",
            f"file_count={len(selected)}",
            "",
            *sorted(selected),
        ]
        manifest_file = tmp / f"TRANSFER_MANIFEST_{tag}.txt"
        manifest_file.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

        inner_name = f"{tag}_data.tar.gz"
        inner_path = tmp / inner_name
        with tarfile.open(inner_path, "w:gz", compresslevel=6) as tf:
            tf.add(manifest_file, arcname=manifest_file.name)
            tf.add(status_file, arcname=status_file.name)
            for rel in sorted(selected):
                tf.add(repo / rel, arcname=rel)

        # Verify gzip integrity to EOF
        with gzip.open(inner_path, "rb") as gz:
            while gz.read(1 << 20):
                pass

        inner_size = inner_path.stat().st_size
        inner_sha = sha256_file(inner_path)
        built_zips: list[Path] = []

        if inner_size <= limit_bytes:
            sums_path = tmp / "SHA256SUMS.txt"
            sums_path.write_text(f"{inner_sha}  {inner_name}\n", encoding="utf-8")
            zpath = out_dir / f"{tag}_mail.zip"
            z_tmp = tmp / zpath.name
            with zipfile.ZipFile(z_tmp, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.write(inner_path, arcname=inner_name)
                zf.write(sums_path, arcname="SHA256SUMS.txt")
            with zipfile.ZipFile(z_tmp, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    raise RuntimeError(f"Corrupt zip member: {bad}")
            z_tmp.replace(zpath)
            built_zips.append(zpath)
        else:
            part_paths: list[Path] = []
            with inner_path.open("rb") as src:
                idx = 1
                while True:
                    chunk = src.read(part_bytes)
                    if not chunk:
                        break
                    pfile = tmp / f"{inner_name}.part{idx:03d}"
                    pfile.write_bytes(chunk)
                    part_paths.append(pfile)
                    idx += 1
            total = len(part_paths)
            for idx, pfile in enumerate(part_paths, start=1):
                psha = sha256_file(pfile)
                sfile = tmp / f"SHA256SUMS_{tag}_part{idx:03d}.txt"
                sfile.write_text(
                    f"# Full archive: {inner_sha}  {inner_name} ({inner_size} bytes)\n"
                    f"{psha}  {pfile.name}\n",
                    encoding="utf-8",
                )
                zpath = out_dir / f"{tag}_mail_part{idx:03d}_of_{total:03d}.zip"
                z_tmp = tmp / zpath.name
                with zipfile.ZipFile(z_tmp, "w", compression=zipfile.ZIP_STORED) as zf:
                    zf.write(pfile, arcname=pfile.name)
                    zf.write(sfile, arcname=sfile.name)
                with zipfile.ZipFile(z_tmp, "r") as zf:
                    bad = zf.testzip()
                    if bad is not None:
                        raise RuntimeError(f"Corrupt zip member: {bad}")
                z_tmp.replace(zpath)
                built_zips.append(zpath)

    print(f"\n[PACK] Mail-ready archive(s) in {out_dir}:", flush=True)
    for zp in built_zips:
        print(f"       {zp.name}  size={zp.stat().st_size} B  sha256={sha256_file(zp)}", flush=True)
    return built_zips


def maybe_finalize_and_pack(
    *,
    repo: Path,
    job_id: str,
    tag: str,
    task_record: dict[str, Any],
    expected_tasks: int,
    limit_bytes: int,
    part_bytes: int,
    include_vtp: bool,
    pack_every_task: bool,
) -> bool:
    run_root = repo / "run" / "article_followup" / job_id
    state_dir = run_root / ".state"
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_dir = state_dir / ".pack.lock"
    marker = state_dir / "PACKED.json"

    if not acquire_mkdir_lock(lock_dir):
        print("[WARN] Could not acquire archive lock in time; run --pack-only manually.", flush=True)
        return False

    try:
        tid = int(task_record["task_id"])
        rec_path = state_dir / f"task_{tid:03d}.done"
        tmp_rec = state_dir / f".task_{tid:03d}.done.tmp"
        tmp_rec.write_text(json.dumps(task_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp_rec.replace(rec_path)

        done_count = len(list(state_dir.glob("task_*.done")))
        others = other_active_array_tasks(job_id, tid)
        is_last = (done_count >= expected_tasks) or (others == 0)

        if pack_every_task or (is_last and not marker.is_file()):
            sys.stdout.flush()
            sys.stderr.flush()
            zips = build_archive(
                repo=repo, job_id=job_id, tag=tag,
                limit_bytes=limit_bytes, part_bytes=part_bytes, include_vtp=include_vtp,
            )
            marker.write_text(
                json.dumps(
                    {
                        "packed_utc": utc_now(),
                        "by_task_id": tid,
                        "done_count": done_count,
                        "expected_tasks": expected_tasks,
                        "other_active_tasks": others,
                        "zips": [str(z.relative_to(repo).as_posix()) for z in zips],
                    },
                    ensure_ascii=False,
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            return True

        print(
            f"[DONE] task {tid:02d} finished ({done_count}/{expected_tasks} recorded; "
            f"other_active={others}); waiting for remaining array tasks before archiving.",
            flush=True,
        )
        return False
    finally:
        release_mkdir_lock(lock_dir)


def _run_subprocess_with_sigterm(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
) -> tuple[int, bool]:
    """Run child in its own process group so SIGTERM stops the solver cleanly."""
    term_hit = {"flag": False}
    child_holder: dict[str, subprocess.Popen[Any] | None] = {"proc": None}

    def _on_term(signum: int, _frame: Any) -> None:
        term_hit["flag"] = True
        proc = child_holder["proc"]
        if proc is not None and proc.poll() is None:
            try:
                if hasattr(os, "killpg"):
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
            except OSError:
                pass

    prev = signal.signal(signal.SIGTERM, _on_term)
    try:
        with log_path.open("w", encoding="utf-8") as log_fh:
            popen_kw: dict[str, Any] = {
                "cwd": str(cwd),
                "env": env,
                "stdout": log_fh,
                "stderr": subprocess.STDOUT,
            }
            if hasattr(os, "setsid"):
                popen_kw["start_new_session"] = True
            proc = subprocess.Popen(cmd, **popen_kw)
            child_holder["proc"] = proc
            rc = proc.wait()
            if term_hit["flag"]:
                return 143, True
            return int(rc), False
    finally:
        signal.signal(signal.SIGTERM, prev)


def run_single_task(args: argparse.Namespace) -> int:
    repo = args.repo.resolve()
    tasks = build_tasks()
    tid = int(args.task)
    if not 0 <= tid < len(tasks):
        print(f"ERROR: task index {tid} out of range 0..{len(tasks) - 1}", file=sys.stderr)
        return 2

    spec = tasks[tid]
    job_id = str(args.job_id)
    tag = args.tag or f"article_followup_{job_id}"
    cores = int(args.cores)
    expected = int(args.expected_tasks) if args.expected_tasks else len(tasks)

    run_root = repo / "run" / "article_followup" / job_id
    work_dir = (run_root / spec.wave / spec.label).resolve()
    argv = build_task_argv(spec, args.python, repo, work_dir, cores, smoke=args.smoke)

    if args.dry_run:
        print(json.dumps({
            "task": asdict(spec) if spec.case is None else {**asdict(spec), "case": asdict(spec.case)},
            "work_dir": str(work_dir),
            "argv": argv,
        }, ensure_ascii=False, indent=2))
        return 0

    work_dir.mkdir(parents=True, exist_ok=True)
    if spec.kind == "cfd":
        (work_dir / "pics").mkdir(parents=True, exist_ok=True)
    (work_dir / "task_manifest.json").write_text(
        json.dumps({
            "job_id": job_id,
            "task_id": tid,
            "label": spec.label,
            "kind": spec.kind,
            "wave": spec.wave,
            "priority": spec.priority,
            "gap_id": spec.gap_id,
            "cores": cores,
            "argv": argv,
            "started_utc": utc_now(),
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    t0 = time.monotonic()
    status = "ok"
    rc = 0
    if spec.needs_scipy and not has_scipy():
        status = "skipped_no_scipy"
        rc = 0
        (work_dir / "skipped_no_scipy.json").write_text(
            json.dumps({"task_id": tid, "label": spec.label, "reason": "scipy not installed"}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[SKIP] task {tid:02d} ({spec.label}): scipy missing — skipping cleanly.", flush=True)
    else:
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["SLURM_NTASKS"] = str(cores)
        if spec.kind == "cfd" and spec.case is not None and spec.case.use_mesh_gate:
            env["NOS6_RECOVERY_PYTHON"] = args.python
            env["NOS6_RECOVERY_DRIVER"] = str(repo / "cluster" / "sector_recover.py")
        print(f"[RUN ] task {tid:02d} ({spec.label}) [{spec.kind}/{spec.wave}] on {cores} cores -> {work_dir}", flush=True)
        rc, timed_out = _run_subprocess_with_sigterm(
            argv, cwd=work_dir, env=env, log_path=work_dir / "driver.log",
        )
        if timed_out:
            status = "timeout_sigterm"
        elif rc != 0:
            status = "failed"
        else:
            status = "ok"

    elapsed = round(time.monotonic() - t0, 2)
    record = {
        "task_id": tid,
        "label": spec.label,
        "kind": spec.kind,
        "wave": spec.wave,
        "priority": spec.priority,
        "gap_id": spec.gap_id,
        "status": status,
        "rc": rc,
        "elapsed_s": elapsed,
        "host": socket.gethostname(),
        "cores": cores,
        "work_dir": str(work_dir.relative_to(repo).as_posix()),
        "finished_utc": utc_now(),
    }
    maybe_finalize_and_pack(
        repo=repo, job_id=job_id, tag=tag, task_record=record,
        expected_tasks=expected,
        limit_bytes=int(args.limit_bytes),
        part_bytes=int(args.part_bytes),
        include_vtp=bool(args.include_vtp),
        pack_every_task=bool(args.pack_every_task),
    )
    return 0 if status in ("ok", "skipped_no_scipy") else rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Print all 34 tasks and exit")
    parser.add_argument("--json", action="store_true", help="JSON output with --list")
    parser.add_argument("--pack-only", action="store_true", help="Build mail-ready archive without running a task")
    parser.add_argument("--task", type=int, help="Zero-based Slurm array task ID (0..33)")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1], help="Repository root")
    parser.add_argument("--job-id", default=os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID", "local")))
    parser.add_argument("--tag", default="", help="Archive tag (default: article_followup_<JOBID>)")
    parser.add_argument("--cores", type=int, default=int(os.environ.get("SLURM_NTASKS", "72")))
    parser.add_argument("--expected-tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", "0")))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Pass --smoke to dynamics tasks")
    parser.add_argument("--limit-bytes", type=int, default=DEFAULT_LIMIT_BYTES)
    parser.add_argument("--part-bytes", type=int, default=DEFAULT_PART_BYTES)
    parser.add_argument("--include-vtp", action="store_true", default=(os.environ.get("PACK_INCLUDE_VTP", "0") == "1"))
    parser.add_argument("--pack-every-task", action="store_true")
    args = parser.parse_args(argv)

    tasks = build_tasks()
    if args.list:
        if args.json:
            print(json.dumps([asdict(t) for t in tasks], ensure_ascii=False, indent=2))
        else:
            print(f"{'id':>2} {'kind':<8} {'wave':<8} {'pri':<3} {'gap':<3} {'label':<30} note")
            for t in tasks:
                print(f"{t.index:2d} {t.kind:<8} {t.wave:<8} {t.priority:<3} {t.gap_id:<3} {t.label:<30} {t.note}")
            print(f"Total tasks: {len(tasks)} (4 dynamics + {sum(1 for t in tasks if t.kind == 'cfd')} CFD)")
        return 0

    if args.pack_only:
        repo = args.repo.resolve()
        tag = args.tag or f"article_followup_{args.job_id}"
        build_archive(
            repo=repo, job_id=str(args.job_id), tag=tag,
            limit_bytes=int(args.limit_bytes), part_bytes=int(args.part_bytes),
            include_vtp=bool(args.include_vtp),
        )
        return 0

    if args.task is None:
        env_tid = os.environ.get("SLURM_ARRAY_TASK_ID")
        if env_tid is None:
            parser.error("Specify --list, --pack-only, or --task (or SLURM_ARRAY_TASK_ID)")
        args.task = int(env_tid)

    return run_single_task(args)


if __name__ == "__main__":
    raise SystemExit(main())
