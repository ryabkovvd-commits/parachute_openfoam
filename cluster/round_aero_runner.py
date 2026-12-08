#!/usr/bin/env python3
"""Single-sbatch array dispatcher and automatic mail-ready archiver.

Designed so the entire campaign starts with ONE `sbatch` command:
  - `sbatch cluster/round_aero_all.slurm [REF_9121]`            (42 tasks, 0..41%3)
  - `sbatch cluster/round_aero_full_article.slurm [REF_9121] [REF_8928]` (54 tasks, 0..53%3)

Resource cap: each Slurm array element allocates 1 node x 72 cores (`-N 1 -n 72`),
and `%3` keeps concurrency strictly <= 3 nodes x 72 cores (216 cores max).
Each task keeps its own full Slurm wall-time (`-t 2-00:00:00`), preventing a
48-hour single-job timeout across multi-day campaigns.

Automatic archiving: when the last task finishes (either `done_count >= expected`
or `squeue` confirms zero other PD/R tasks remain in the array — even if an earlier
task was OOM-killed or cancelled), it acquires an atomic POSIX `mkdir` lock, runs
`collect-grid-lt` if applicable, saves `sacct` + `CHAIN_STATUS_<TAG>.txt`, and builds
mail-ready outer `.zip` archive(s) <= 32 MB (`<TAG>_data.tar.gz` + `SHA256SUMS.txt`,
or numbered `part001_of_NNN.zip` with unique `SHA256SUMS_<TAG>_partXXX.txt`).
Handles `SIGTERM` (`#SBATCH --signal=B:TERM@300`) so even a timeout on the very last
task cleanly stops the solver and still writes the final archive.
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import importlib.util
import json
import os
import re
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
class TaskSpec:
    index: int
    kind: str  # matrix | wave1a | article_grid_lt | article_urans | wall_refine_m15 | collapse_51_53
    label: str
    wave: str
    sub_id: int
    needs_scipy: bool = False
    needs_ref: str = ""  # "" | "9121" | "8928_a30" | "8928_angle"
    extra: str = ""


def build_suite(suite: str) -> list[TaskSpec]:
    waves = ram.build_all_cases()
    specs: list[TaskSpec] = []

    def add(kind: str, label: str, wave: str, sub_id: int,
            needs_scipy: bool = False, needs_ref: str = "", extra: str = "") -> None:
        specs.append(TaskSpec(len(specs), kind, label, wave, sub_id, needs_scipy, needs_ref, extra))

    w1a_names = ("dt_coarse", "dt_fine", "dt_fine_outer4", "dt_fine_nonorth1")
    for i, nm in enumerate(w1a_names):
        add("wave1a", f"w1a_a49_{nm}", "wave1a", i, needs_ref="9121")

    if suite == "6dof":
        for wname in ("wave1b", "wave2a", "wave2b", "wave3a", "wave3b", "wave3c"):
            for c in waves[wname]:
                add("matrix", c.case_id, wname, c.task_id,
                    needs_scipy=(c.self_contact_gap is not None))
        return specs

    if suite == "full":
        grid_names = (
            "m1.00_base", "m1.25_base", "m1.50_base", "m1.75_base",
            "m1.50_r05", "m1.50_r05_no2", "m1.50_r05_no2_lt100", "m1.50_r05_no2_lt10",
        )
        for i, nm in enumerate(grid_names):
            add("article_grid_lt", f"art_grid_{i}_{nm}", "article_grid_lt", i, needs_ref="8928_a30")

        for i, ang in enumerate((0, 15, 45, 50)):
            add("article_urans", f"art_urans_a{ang:02d}_m1.5", "article_urans", i,
                needs_ref="8928_angle", extra=str(ang))

        for ang in range(45, 51):
            add("wall_refine_m15", f"art_refine_a{ang:02d}_m1.5", "wall_refine_m15", ang)

        # Controlled 45/50 deg points only (neutral 45 & 50 already covered by wall_refine_m15)
        for idx in (1, 2, 4, 5):
            c = waves["wave1b"][idx]
            add("matrix", c.case_id, "wave1b", c.task_id,
                needs_scipy=(c.self_contact_gap is not None))

        for wname in ("wave2a", "wave2b"):
            for c in waves[wname]:
                add("matrix", c.case_id, wname, c.task_id,
                    needs_scipy=(c.self_contact_gap is not None))

        # Unique V = 15 m/s deformation check (30 & 40 deg)
        for idx in (4, 5):
            c = waves["wave3a"][idx]
            add("matrix", c.case_id, "wave3a", c.task_id)

        # Neutral collapse boundary 51..53 deg (uses --self-contact automatically if SciPy present)
        for ang in (51, 52, 53):
            add("collapse_51_53", f"art_collapse_a{ang:02d}_m1.5", "collapse_51_53", ang)

        # Unique controlled 52 deg rear6 2% and 55 deg neutral/rear6 2%
        for idx in (1, 2, 3):
            c = waves["wave3b"][idx]
            add("matrix", c.case_id, "wave3b", c.task_id,
                needs_scipy=(c.self_contact_gap is not None))
        return specs

    raise ValueError(f"Unknown suite: {suite!r} (expected '6dof' or 'full')")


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


def run_dirs_for_job(suite: str, job_id: str, grid_angle: str) -> list[str]:
    dirs = [
        f"run/fixed_urans/{job_id}",
        f"run/round_aero/{suite}_{job_id}",
    ]
    if suite == "full":
        dirs.extend([
            f"run/article_grid_lt/{job_id}_{grid_angle}",
            f"run/article_urans/{job_id}",
            f"run/nos6wall_refine_m15/{job_id}",
            f"run/nos6_collapse_boundary/{job_id}",
        ])
    return dirs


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
        # Pending folded arrays like 12345_[10-41%3] count as active remaining work
        if tok.startswith(f"{job_id}_"):
            others += 1
        elif tok == str(job_id):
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
    suite: str,
    job_id: str,
    tag: str,
    grid_angle: str,
    python_exe: str,
    limit_bytes: int,
    part_bytes: int,
    include_vtp: bool,
) -> list[Path]:
    state_root = repo / "run" / "round_aero" / f"{suite}_{job_id}"
    state_dir = state_root / ".state"

    # 1. Auto-run collect-grid-lt if grid-lt directory exists
    if suite == "full":
        gdir = repo / "run" / "article_grid_lt" / f"{job_id}_{grid_angle}"
        av = repo / "coupled" / "article_validation.py"
        if gdir.is_dir() and av.is_file():
            subprocess.run(
                [python_exe, "-B", str(av), "collect-grid-lt", str(gdir)],
                cwd=str(repo), check=False,
            )

    # 2. Save sacct snapshot if available
    if shutil.which("sacct") and state_root.is_dir():
        try:
            sp = subprocess.run(
                [
                    "sacct", "-j", str(job_id),
                    "--format=JobIDRaw,JobName%18,State%16,ExitCode,Elapsed,NNodes,NCPUS,NodeList%24",
                ],
                capture_output=True, text=True, timeout=15, check=False,
            )
            if sp.stdout.strip():
                (state_root / f"sacct_{job_id}.txt").write_text(sp.stdout, encoding="utf-8")
        except Exception:
            pass

    req_dirs = run_dirs_for_job(suite, job_id, grid_angle)
    selected: set[str] = set()
    missing_dirs: list[str] = []
    dir_summary: list[str] = []

    for rel_dir in req_dirs:
        base = (repo / rel_dir).resolve()
        if not base.exists():
            missing_dirs.append(rel_dir)
            dir_summary.append(f"[MISSING] {rel_dir}")
            continue
        try:
            base.relative_to(repo)
        except ValueError:
            continue
        n_files = 0
        for cur, dnames, fnames in os.walk(base, followlinks=False):
            dnames[:] = sorted(
                d for d in dnames
                if d not in PRUNE_DIRS and not d.startswith("processor") and d != ".pack.lock"
            )
            cur_p = Path(cur)
            for fn in sorted(fnames):
                fp = cur_p / fn
                if fp.is_symlink() or not fp.is_file():
                    continue
                rel = fp.relative_to(repo).as_posix()
                if want_file(rel, fn, include_vtp):
                    selected.add(rel)
                    n_files += 1
        dir_summary.append(f"[DIR] {rel_dir}  (packed_files={n_files})")

    # Flush own stdout before grabbing top-level Slurm *.out logs
    sys.stdout.flush()
    sys.stderr.flush()
    out_pat = re.compile(rf"-{re.escape(str(job_id))}(?:_\d+)?\.out$")
    for p in sorted(repo.iterdir()):
        if p.is_file() and out_pat.search(p.name):
            selected.add(p.name)

    # Collect per-task JSON status rows
    task_rows: list[dict[str, Any]] = []
    if state_dir.is_dir():
        for dp in sorted(state_dir.glob("task_*.done")):
            try:
                task_rows.append(json.loads(dp.read_text(encoding="utf-8")))
            except Exception:
                task_rows.append({"file": dp.name, "status": "unreadable"})

    if not selected and not task_rows:
        raise RuntimeError(f"No compact result files found to archive for job {job_id}.")

    sorted_files = sorted(selected)
    stage = Path(tempfile.mkdtemp(prefix=f"pack_{tag}_"))
    try:
        now = utc_now()
        status_name = f"CHAIN_STATUS_{tag}.txt"
        status_lines = [
            f"tag={tag}",
            f"suite={suite}",
            f"job_id={job_id}",
            f"created_utc={now}",
            f"repo_root={repo}",
            f"recorded_done_tasks={len(task_rows)}",
            f"packed_files={len(sorted_files)}",
            "",
            "--- DIRECTORIES ---",
            *dir_summary,
            "",
            "--- TASKS ---",
        ]
        counts: dict[str, int] = {}
        for row in sorted(task_rows, key=lambda r: int(r.get("task_id", -1))):
            st = str(row.get("status", "unknown"))
            counts[st] = counts.get(st, 0) + 1
            status_lines.append(
                f"  [{int(row.get('task_id', -1)):02d}] {row.get('label', '?'):<28} "
                f"status={st:<20} rc={row.get('rc', '?')} elapsed={row.get('elapsed_s', '?')}s "
                f"host={row.get('host', '?')} cores={row.get('cores', '?')}"
            )
        if counts:
            status_lines.insert(6, "status_counts=" + json.dumps(counts, ensure_ascii=False, sort_keys=True))
        status_path = stage / status_name
        status_path.write_text("\n".join(status_lines) + "\n", encoding="utf-8")

        manifest_name = f"TRANSFER_MANIFEST_{tag}.txt"
        manifest_path = stage / manifest_name
        manifest_path.write_text(
            f"tag={tag}\nsuite={suite}\njob_id={job_id}\ncreated_utc={now}\n"
            f"repo_root={repo}\nfile_count={len(sorted_files)}\n"
            f"include_vtp={int(include_vtp)}\nlimit_bytes={limit_bytes}\n"
            f"part_bytes={part_bytes}\n"
            f"missing_dirs={' '.join(missing_dirs) if missing_dirs else '(none)'}\n"
            f"--- FILES ---\n" + "\n".join(sorted_files) + "\n",
            encoding="utf-8",
        )

        inner_name = f"{tag}_data.tar.gz"
        inner_path = stage / inner_name
        with tarfile.open(inner_path, mode="w:gz", compresslevel=6, format=tarfile.PAX_FORMAT) as tf:
            tf.add(manifest_path, arcname=manifest_name)
            tf.add(status_path, arcname=status_name)
            for rel in sorted_files:
                fp = repo / rel
                if fp.is_file():
                    tf.add(fp, arcname=rel, recursive=False)

        # Verify gzip integrity
        with gzip.open(inner_path, "rb") as gf:
            while gf.read(1 << 20):
                pass

        inner_size = inner_path.stat().st_size
        inner_sha = sha256_file(inner_path)

        tmp_out = stage / "out_zips"
        tmp_out.mkdir()
        built_names: list[str] = []

        if inner_size <= limit_bytes:
            sums_path = stage / "SHA256SUMS.txt"
            sums_path.write_text(f"{inner_sha}  {inner_name}\n", encoding="utf-8")
            zname = f"{tag}_mail.zip"
            with zipfile.ZipFile(tmp_out / zname, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.write(inner_path, inner_name)
                zf.write(sums_path, "SHA256SUMS.txt")
            built_names.append(zname)
        else:
            n_parts = (inner_size + part_bytes - 1) // part_bytes
            with inner_path.open("rb") as src:
                for idx in range(1, n_parts + 1):
                    pname = f"{inner_name}.part{idx:03d}"
                    ppath = stage / pname
                    rem = part_bytes
                    with ppath.open("wb") as dst:
                        while rem > 0:
                            buf = src.read(min(1 << 20, rem))
                            if not buf:
                                break
                            dst.write(buf)
                            rem -= len(buf)
                    psha = sha256_file(ppath)
                    sname = f"SHA256SUMS_{tag}_part{idx:03d}.txt"
                    spath = stage / sname
                    spath.write_text(
                        f"{psha}  {pname}\n"
                        f"# Full archive ({inner_size} bytes, {n_parts} parts): {inner_sha}  {inner_name}\n",
                        encoding="utf-8",
                    )
                    zname = f"{tag}_mail_part{idx:03d}_of_{n_parts:03d}.zip"
                    with zipfile.ZipFile(tmp_out / zname, "w", compression=zipfile.ZIP_STORED) as zf:
                        zf.write(ppath, pname)
                        zf.write(spath, sname)
                    ppath.unlink()
                    built_names.append(zname)

        # Verify every outer zip before moving into final directory
        for zname in built_names:
            with zipfile.ZipFile(tmp_out / zname, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    raise RuntimeError(f"Corrupt entry {bad} in {zname}")

        out_dir = repo / f"transfer_{tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        # Remove older zips from an earlier refresh if any
        for old in out_dir.glob(f"{tag}_mail*.zip"):
            old.unlink()
        final_paths: list[Path] = []
        for zname in built_names:
            dst = out_dir / zname
            shutil.move(str(tmp_out / zname), str(dst))
            final_paths.append(dst)

        print(f"\n=== AUTO-ARCHIVE READY ({tag}) ===", flush=True)
        print(f"Packed files : {len(sorted_files)} (inner {inner_name}: {inner_size:,} B, sha256={inner_sha})", flush=True)
        print(f"Output dir   : {out_dir}", flush=True)
        print("Do NOT unpack outer .zip on the work PC; email each .zip as a single attachment.", flush=True)
        for zp in final_paths:
            print(f"  {zp.relative_to(repo)}  ({zp.stat().st_size:,} B = {zp.stat().st_size/1e6:.2f} MB)  sha256={sha256_file(zp)}", flush=True)
        return final_paths
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def run_child_with_sigterm(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path | None,
    term_flag: dict[str, bool],
) -> int:
    """Launch child in its own process group so SIGTERM stops solver cleanly."""
    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "env": env,
        "start_new_session": True,
    }
    fh = log_path.open("w", encoding="utf-8") if log_path is not None else None
    try:
        if fh is not None:
            popen_kwargs["stdout"] = fh
            popen_kwargs["stderr"] = subprocess.STDOUT
        proc = subprocess.Popen(cmd, **popen_kwargs)
        while True:
            rc = proc.poll()
            if rc is not None:
                return rc
            if term_flag["hit"]:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=10)
                return 143
            time.sleep(0.5)
    finally:
        if fh is not None:
            fh.close()


def bash_slurm_cmd(slurm_path: Path, *extra_args: str) -> list[str]:
    """Run an existing .slurm script without failing if `module` function wasn't exported."""
    shim = (
        'if ! type module >/dev/null 2>&1; then '
        '  if command -v simpleFoam >/dev/null 2>&1; then '
        '    module() { :; }; export -f module; '
        '  elif [ -f /etc/profile.d/modules.sh ]; then '
        '    source /etc/profile.d/modules.sh; '
        '  fi; '
        'fi; '
        'exec bash "$@"'
    )
    return ["bash", "-c", shim, "_", str(slurm_path), *extra_args]


def write_skip_marker(work: Path, spec: TaskSpec, reason: str) -> None:
    work.mkdir(parents=True, exist_ok=True)
    (work / f"skipped_{spec.label}.json").write_text(
        json.dumps(
            {"task_id": spec.index, "label": spec.label, "wave": spec.wave,
             "status": "skipped", "reason": reason, "utc": utc_now()},
            ensure_ascii=False, indent=2,
        ) + "\n",
        encoding="utf-8",
    )


def execute_task(
    spec: TaskSpec,
    *,
    repo: Path,
    suite: str,
    job_id: str,
    python_exe: str,
    cores: int,
    ref_9121: Path,
    ref_8928: Path,
    grid_angle: str,
    grid_iters: int,
    pgrad: str,
    scipy_ok: bool,
    term_flag: dict[str, bool],
) -> tuple[str, int, str]:
    suite_root = repo / "run" / "round_aero" / f"{suite}_{job_id}"
    suite_root.mkdir(parents=True, exist_ok=True)

    if spec.needs_scipy and not scipy_ok:
        msg = f"scipy not installed in {python_exe}; skipped --self-contact task {spec.label}"
        print(f"[SKIP] {msg}", flush=True)
        w = suite_root / spec.wave / spec.label
        write_skip_marker(w, spec, msg)
        return ("skipped_no_scipy", 0, w.relative_to(repo).as_posix())

    base_env = os.environ.copy()
    base_env["OMP_NUM_THREADS"] = "1"
    base_env["NOS6_PYTHON"] = python_exe
    base_env["NOS6_DIAG_PYTHON"] = python_exe
    base_env["SLURM_SUBMIT_DIR"] = str(repo)
    base_env["SLURM_ARRAY_JOB_ID"] = str(job_id)
    base_env["SLURM_NTASKS"] = str(cores)

    if spec.kind == "matrix":
        wave_root = suite_root / spec.wave
        case = ram.build_all_cases()[spec.wave][spec.sub_id]
        work = (wave_root / case.case_id).resolve()
        (work / "pics").mkdir(parents=True, exist_ok=True)
        has_gate = (repo / "coupled" / "sector_recovery_mesh.py").is_file() and (repo / "cluster" / "sector_recover.py").is_file()
        argv = case.build_argv(python_exe, repo, enable_mesh_gate=has_gate)
        (work / "case_manifest.json").write_text(
            json.dumps(
                {"suite": suite, "job_id": job_id, "array_task_id": spec.index,
                 "cores": cores, "case": asdict(case), "mesh_gate_available": has_gate, "argv": argv},
                ensure_ascii=False, indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        if case.use_mesh_gate and has_gate:
            base_env["NOS6_RECOVERY_PYTHON"] = python_exe
            base_env["NOS6_RECOVERY_DRIVER"] = str(repo / "cluster" / "sector_recover.py")
        print(f"[RUN ] task {spec.index:02d} ({spec.label}) on {cores} cores -> {work.relative_to(repo)}", flush=True)
        rc = run_child_with_sigterm(argv, cwd=work, env=base_env, log_path=work / "driver.log", term_flag=term_flag)
        st = "timeout_sigterm" if term_flag["hit"] else ("ok" if rc == 0 else "failed")
        return (st, rc, work.relative_to(repo).as_posix())

    if spec.kind == "wave1a":
        if not ref_9121.is_dir():
            msg = f"Reference dir 9121 not found: {ref_9121}"
            print(f"[SKIP] {msg}", flush=True)
            w = suite_root / "wave1a" / spec.label
            write_skip_marker(w, spec, msg)
            return ("skipped_missing_ref", 0, w.relative_to(repo).as_posix())
        base_env["SLURM_ARRAY_TASK_ID"] = str(spec.sub_id)
        cmd = bash_slurm_cmd(repo / "cluster" / "wave1_urans_nonorth.slurm", str(ref_9121.resolve()))
        print(f"[RUN ] task {spec.index:02d} ({spec.label}) on {cores} cores | ref={ref_9121}", flush=True)
        rc = run_child_with_sigterm(cmd, cwd=repo, env=base_env, log_path=None, term_flag=term_flag)
        st = "timeout_sigterm" if term_flag["hit"] else ("ok" if rc == 0 else "failed")
        return (st, rc, f"run/fixed_urans/{job_id}")

    if spec.kind == "article_grid_lt":
        src = ref_8928 / grid_angle
        if not (src / "out" / "nos6_held.json").is_file():
            msg = f"Missing {src}/out/nos6_held.json"
            print(f"[SKIP] {msg}", flush=True)
            w = suite_root / "article_grid_lt" / spec.label
            write_skip_marker(w, spec, msg)
            return ("skipped_missing_ref", 0, w.relative_to(repo).as_posix())
        base_env["SLURM_ARRAY_TASK_ID"] = str(spec.sub_id)
        cmd = bash_slurm_cmd(
            repo / "cluster" / "article_grid_lt_study.slurm",
            str(src.resolve()), str(grid_iters), pgrad,
        )
        print(f"[RUN ] task {spec.index:02d} ({spec.label}) on {cores} cores | src={src}", flush=True)
        rc = run_child_with_sigterm(cmd, cwd=repo, env=base_env, log_path=None, term_flag=term_flag)
        st = "timeout_sigterm" if term_flag["hit"] else ("ok" if rc == 0 else "failed")
        return (st, rc, f"run/article_grid_lt/{job_id}_{grid_angle}")

    if spec.kind == "article_urans":
        ang = int(spec.extra)
        atag = f"a{ang:02d}"
        if not (ref_8928 / atag / "out" / "nos6_held.json").is_file():
            msg = f"Missing {ref_8928}/{atag}/out/nos6_held.json"
            print(f"[SKIP] {msg}", flush=True)
            w = suite_root / "article_urans" / spec.label
            write_skip_marker(w, spec, msg)
            return ("skipped_missing_ref", 0, w.relative_to(repo).as_posix())
        base_env["NOS6_URANS_ANGLES"] = "0 15 45 50"
        base_env["SLURM_ARRAY_TASK_ID"] = str(spec.sub_id)
        cmd = bash_slurm_cmd(repo / "cluster" / "article_urans_angles.slurm", str(ref_8928.resolve()))
        print(f"[RUN ] task {spec.index:02d} ({spec.label}) on {cores} cores | ref={ref_8928}/{atag}", flush=True)
        rc = run_child_with_sigterm(cmd, cwd=repo, env=base_env, log_path=None, term_flag=term_flag)
        st = "timeout_sigterm" if term_flag["hit"] else ("ok" if rc == 0 else "failed")
        return (st, rc, f"run/article_urans/{job_id}/{atag}_m{base_env.get('NOS6_URANS_MESH', '1.5')}")

    if spec.kind == "wall_refine_m15":
        base_env["SLURM_ARRAY_TASK_ID"] = str(spec.sub_id)
        cmd = bash_slurm_cmd(repo / "cluster" / "nos6_wall_refine_m15.slurm")
        print(f"[RUN ] task {spec.index:02d} ({spec.label}) on {cores} cores", flush=True)
        rc = run_child_with_sigterm(cmd, cwd=repo, env=base_env, log_path=None, term_flag=term_flag)
        st = "timeout_sigterm" if term_flag["hit"] else ("ok" if rc == 0 else "failed")
        return (st, rc, f"run/nos6wall_refine_m15/{job_id}/a{spec.sub_id:02d}")

    if spec.kind == "collapse_51_53":
        base_env["SLURM_ARRAY_TASK_ID"] = str(spec.sub_id)
        if scipy_ok and "NOS6_SELF_CONTACT_GAP" not in base_env:
            base_env["NOS6_SELF_CONTACT_GAP"] = "0.0001"
        elif not scipy_ok:
            base_env.pop("NOS6_SELF_CONTACT_GAP", None)
        cmd = bash_slurm_cmd(repo / "cluster" / "nos6_collapse_boundary.slurm")
        print(f"[RUN ] task {spec.index:02d} ({spec.label}) on {cores} cores | scipy={scipy_ok}", flush=True)
        rc = run_child_with_sigterm(cmd, cwd=repo, env=base_env, log_path=None, term_flag=term_flag)
        st = "timeout_sigterm" if term_flag["hit"] else ("ok" if rc == 0 else "failed")
        return (st, rc, f"run/nos6_collapse_boundary/{job_id}/a{spec.sub_id:02d}")

    raise RuntimeError(f"Unsupported task kind: {spec.kind}")


def maybe_finalize_and_pack(
    *,
    repo: Path,
    suite: str,
    job_id: str,
    tag: str,
    task_record: dict[str, Any],
    expected_tasks: int,
    grid_angle: str,
    python_exe: str,
    limit_bytes: int,
    part_bytes: int,
    include_vtp: bool,
    pack_every_task: bool,
) -> bool:
    suite_root = repo / "run" / "round_aero" / f"{suite}_{job_id}"
    state_dir = suite_root / ".state"
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_dir = suite_root / ".pack.lock"

    locked = acquire_mkdir_lock(lock_dir)
    if not locked:
        print(f"[WARN] Could not acquire lock {lock_dir}; writing .done marker without packing.", file=sys.stderr, flush=True)
        (state_dir / f"task_{int(task_record['task_id']):03d}.done").write_text(
            json.dumps(task_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return False

    try:
        done_path = state_dir / f"task_{int(task_record['task_id']):03d}.done"
        done_path.write_text(json.dumps(task_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        done_count = len(list(state_dir.glob("task_*.done")))

        reason = ""
        if pack_every_task:
            reason = f"pack_every_task ({done_count}/{expected_tasks})"
        elif done_count >= expected_tasks:
            reason = f"all_tasks_done ({done_count}/{expected_tasks})"
        else:
            others = other_active_array_tasks(job_id, int(task_record["task_id"]))
            if others == 0:
                time.sleep(1.0)
                if other_active_array_tasks(job_id, int(task_record["task_id"])) == 0:
                    done_count = len(list(state_dir.glob("task_*.done")))
                    reason = f"last_active_task_in_squeue ({done_count}/{expected_tasks})"

        if not reason:
            print(f"[DONE] task {int(task_record['task_id']):02d} finished ({done_count}/{expected_tasks} recorded); waiting for remaining array tasks before archiving.", flush=True)
            return False

        marker = state_dir / "last_packed_count.txt"
        prev_cnt = int(marker.read_text(encoding="utf-8").strip()) if marker.is_file() else -1
        out_dir = repo / f"transfer_{tag}"
        if prev_cnt == done_count and any(out_dir.glob(f"{tag}_mail*.zip")):
            print(f"[PACK] Archive already up to date ({done_count} tasks).", flush=True)
            return False

        print(f"[PACK] Triggering final archive: {reason}", flush=True)
        build_archive(
            repo=repo,
            suite=suite,
            job_id=job_id,
            tag=tag,
            grid_angle=grid_angle,
            python_exe=python_exe,
            limit_bytes=limit_bytes,
            part_bytes=part_bytes,
            include_vtp=include_vtp,
        )
        marker.write_text(f"{done_count}\n", encoding="utf-8")
        return True
    finally:
        release_mkdir_lock(lock_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("6dof", "full"), default="6dof")
    parser.add_argument("--list", action="store_true", help="Print task table and exit")
    parser.add_argument("--pack-only", action="store_true", help="Manually build archive for an existing --job-id")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved task plan without running")
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--job-id", default=os.environ.get("SLURM_ARRAY_JOB_ID", "local"))
    parser.add_argument("--task", type=int, default=None)
    parser.add_argument("--expected-tasks", type=int, default=None)
    parser.add_argument("--cores", type=int, default=int(os.environ.get("SLURM_NTASKS", "72")))
    parser.add_argument("--python", default=os.environ.get("NOS6_PYTHON") or sys.executable)
    parser.add_argument("--ref-9121", type=Path, default=Path(os.environ.get("NOS6_REF_9121", "run/fixed_cfd_continue/9121")))
    parser.add_argument("--ref-8928", type=Path, default=Path(os.environ.get("NOS6_REF_8928", "run/nos6wall/8928")))
    parser.add_argument("--grid-angle", default=os.environ.get("NOS6_GRID_LT_ANGLE", "a30"))
    parser.add_argument("--grid-iters", type=int, default=int(os.environ.get("NOS6_GRID_LT_ITERS", "4000")))
    parser.add_argument("--pgrad", default=os.environ.get("NOS6_PGRAD", "default"))
    parser.add_argument("--tag", default=os.environ.get("NOS6_ARCHIVE_TAG", ""))
    parser.add_argument("--limit-bytes", type=int, default=int(os.environ.get("PACK_LIMIT_BYTES", str(DEFAULT_LIMIT_BYTES))))
    parser.add_argument("--part-bytes", type=int, default=int(os.environ.get("PACK_PART_BYTES", str(DEFAULT_PART_BYTES))))
    parser.add_argument("--include-vtp", action="store_true", default=(os.environ.get("PACK_INCLUDE_VTP", "0") == "1"))
    parser.add_argument("--pack-every-task", action="store_true", default=(os.environ.get("NOS6_PACK_EVERY_TASK", "0") == "1"))
    args = parser.parse_args(argv)

    specs = build_suite(args.suite)
    if args.list:
        print(f"Suite: {args.suite} ({len(specs)} tasks, array=0-{len(specs)-1}%3)")
        print(f"{'id':>2}  {'wave':<16} {'label':<28} {'scipy':<5} {'ref'}")
        for s in specs:
            print(f"{s.index:2d}  {s.wave:<16} {s.label:<28} {'yes' if s.needs_scipy else '-':<5} {s.needs_ref or '-'}")
        return 0

    repo = args.repo.resolve()
    tag = args.tag or f"round_aero_{args.suite}_{args.job_id}"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", tag):
        parser.error(f"Invalid archive tag: {tag!r}")

    if args.pack_only:
        build_archive(
            repo=repo,
            suite=args.suite,
            job_id=str(args.job_id),
            tag=tag,
            grid_angle=args.grid_angle,
            python_exe=args.python,
            limit_bytes=args.limit_bytes,
            part_bytes=args.part_bytes,
            include_vtp=args.include_vtp,
        )
        return 0

    task_id = args.task
    if task_id is None:
        env_tid = os.environ.get("SLURM_ARRAY_TASK_ID")
        if env_tid is None:
            parser.error("Provide --task or run inside a Slurm array (SLURM_ARRAY_TASK_ID).")
        task_id = int(env_tid)

    if not 0 <= task_id < len(specs):
        parser.error(f"Task {task_id} out of range 0..{len(specs)-1} for suite {args.suite}.")

    expected = args.expected_tasks
    if expected is None:
        expected = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", str(len(specs))))

    ref_9121 = args.ref_9121 if args.ref_9121.is_absolute() else (repo / args.ref_9121)
    ref_8928 = args.ref_8928 if args.ref_8928.is_absolute() else (repo / args.ref_8928)
    spec = specs[task_id]
    scipy_ok = has_scipy()

    if args.dry_run:
        print(json.dumps({
            "suite": args.suite,
            "job_id": str(args.job_id),
            "tag": tag,
            "expected_tasks": expected,
            "cores": args.cores,
            "scipy_available": scipy_ok,
            "ref_9121": str(ref_9121),
            "ref_9121_exists": ref_9121.is_dir(),
            "ref_8928": str(ref_8928),
            "ref_8928_exists": ref_8928.is_dir(),
            "task": asdict(spec),
        }, ensure_ascii=False, indent=2))
        return 0

    term_flag = {"hit": False}

    def _on_term(signum: int, _frame: Any) -> None:
        term_flag["hit"] = True
        print(f"[SIGNAL] Received signal {signum}; stopping solver cleanly and checking final archive...", flush=True)

    signal.signal(signal.SIGTERM, _on_term)

    t0 = time.monotonic()
    started = utc_now()
    status = "error"
    rc = 1
    out_rel = ""
    try:
        status, rc, out_rel = execute_task(
            spec,
            repo=repo,
            suite=args.suite,
            job_id=str(args.job_id),
            python_exe=args.python,
            cores=args.cores,
            ref_9121=ref_9121,
            ref_8928=ref_8928,
            grid_angle=args.grid_angle,
            grid_iters=args.grid_iters,
            pgrad=args.pgrad,
            scipy_ok=scipy_ok,
            term_flag=term_flag,
        )
    except Exception as exc:
        status = "runner_exception"
        rc = 1
        print(f"[ERROR] task {task_id} raised {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    finally:
        rec = {
            "task_id": task_id,
            "label": spec.label,
            "wave": spec.wave,
            "kind": spec.kind,
            "status": status,
            "rc": rc,
            "out_dir": out_rel,
            "started_utc": started,
            "finished_utc": utc_now(),
            "elapsed_s": round(time.monotonic() - t0, 1),
            "host": socket.gethostname(),
            "cores": args.cores,
        }
        try:
            maybe_finalize_and_pack(
                repo=repo,
                suite=args.suite,
                job_id=str(args.job_id),
                tag=tag,
                task_record=rec,
                expected_tasks=expected,
                grid_angle=args.grid_angle,
                python_exe=args.python,
                limit_bytes=args.limit_bytes,
                part_bytes=args.part_bytes,
                include_vtp=args.include_vtp,
                pack_every_task=args.pack_every_task,
            )
        except Exception as pack_exc:
            print(f"[ERROR] Auto-archive failed: {type(pack_exc).__name__}: {pack_exc}", file=sys.stderr, flush=True)
            print(f"        Re-run manually: {args.python} cluster/round_aero_runner.py --suite {args.suite} --pack-only --job-id {args.job_id}", file=sys.stderr, flush=True)

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
