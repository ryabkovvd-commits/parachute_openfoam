#!/usr/bin/env python3
"""Config-driven resumable runner and mail-ready archiver for an interrupted coupled case.

Default target: ``run/validation_all/9296/06_refine_45_50/a49`` (can resume any
interrupted ``nos6_held`` coupled case directory).

Key properties:
- Reads ``out/<name>_config.json`` and ``out/<name>.json`` to reconstruct the exact
  CLI flags required by ``run_guard.begin_run`` (zero manual flag drift).
- Verifies frozen ``code/`` SHA-256 against ``source_sha256`` before launching CFD.
- Runs ``cs.py`` in its own POSIX process group and catches ``SIGTERM``
  (``#SBATCH --signal=B:TERM@300``) to stop the solver cleanly and still build the
  mail-ready archive (<= 32 MB outer .zip + SHA256SUMS inside).
- Supports ``--dry-run`` and ``--pack-only`` (no solver execution).
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile

DEFAULT_CASE_REL = "run/validation_all/9296/06_refine_45_50/a49"
DEFAULT_NAME = "nos6_held"
DEFAULT_PASSES = 12
DEFAULT_ITERS = 3000
DEFAULT_LIMIT_BYTES = 32_000_000
DEFAULT_PART_BYTES = 31_000_000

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
    ".done", ".failed", ".fixed", ".НЕСОШЁЛСЯ",
}
KEEP_NAMES = {
    "driver.log",
    "solve.log",
    "resume_postprocess.log",
    "cords",
    "transportProperties",
    "turbulenceProperties",
}


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def resolve_case_dir(repo_dir: Path, raw_case: str | Path, name: str = DEFAULT_NAME) -> tuple[Path, Path]:
    """Locate ``case_dir`` and its owning ``case_repo_root``.

    Supports both in-place updates (unpacked over the existing cluster directory)
    and fresh unpacked GitHub archives placed next to ``~/parachute_openfoam-round-aero-20261209``.
    """
    repo_dir = repo_dir.resolve()
    raw = Path(raw_case)

    def _find_repo_root(cdir: Path) -> Path:
        parts = cdir.parts
        for idx in range(len(parts) - 1, -1, -1):
            if parts[idx] == "run" and idx > 0:
                return Path(*parts[:idx]).resolve()
        return repo_dir

    if raw.is_absolute():
        cdir = raw.resolve()
        return cdir, _find_repo_root(cdir)

    direct = (repo_dir / raw).resolve()
    if direct.is_dir():
        return direct, _find_repo_root(direct)

    # Search sibling/home directories when the updated GitHub archive was unpacked separately.
    search_bases: list[Path] = []
    extra_root = os.environ.get("RESUME_SEARCH_ROOT", "").strip()
    if extra_root:
        search_bases.append(Path(extra_root))
    search_bases.extend([repo_dir.parent, Path.home()])

    candidates: list[Path] = []
    seen_roots: set[Path] = set()
    for base in search_bases:
        if not base.is_dir():
            continue
        preferred = base / "parachute_openfoam-round-aero-20261209"
        roots = [preferred] if preferred.is_dir() else []
        roots.extend(sorted(p for p in base.glob("parachute_openfoam*") if p.is_dir()))
        for root in roots:
            rres = root.resolve()
            if rres in seen_roots:
                continue
            seen_roots.add(rres)
            cand = (rres / raw).resolve()
            if (cand / "out" / f"{name}_config.json").is_file():
                candidates.append(cand)

    if len(candidates) == 1:
        found = candidates[0]
        print(f"[AUTO-LOCATED] Case found in sibling repo: {found}", flush=True)
        return found, _find_repo_root(found)
    if len(candidates) > 1:
        listed = ", ".join(str(c) for c in candidates)
        raise ValueError(
            f"Multiple matching case directories found for {raw_case}: {listed}. "
            "Pass the explicit case path to cluster/resume_coupled_case.slurm."
        )
    return direct, _find_repo_root(direct)


def infer_source_slurm_job(case_dir: Path) -> str | None:
    """Infer exact Slurm array task ID (e.g. ``9296_47``) from validation_all path if possible."""
    parts = case_dir.parts
    for i, part in enumerate(parts):
        if part == "validation_all" and i + 3 < len(parts):
            jid = parts[i + 1]
            stage = parts[i + 2]
            leaf = parts[i + 3]
            if not jid.isdigit():
                continue
            if stage == "06_refine_45_50" and leaf.startswith("a") and leaf[1:].isdigit():
                ang = int(leaf[1:])
                if 45 <= ang <= 50:
                    return f"{jid}_{43 + (ang - 45)}"
            if stage == "07_collapse_51_53" and leaf.startswith("a") and leaf[1:].isdigit():
                ang = int(leaf[1:])
                if 51 <= ang <= 53:
                    return f"{jid}_{49 + (ang - 51)}"
    return None


def check_source_job_not_active(case_dir: Path, current_job_id: str) -> None:
    """Refuse to run concurrently if the original Slurm task for ``case_dir`` is still active."""
    src_job = infer_source_slurm_job(case_dir)
    if not src_job or src_job == current_job_id or not shutil.which("squeue"):
        return
    try:
        r = subprocess.run(
            ["squeue", "-h", "-j", src_job, "-o", "%i %T"],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return
    if r.returncode != 0:
        return
    for line in r.stdout.splitlines():
        cols = line.strip().split()
        if len(cols) >= 2 and cols[1] in {"RUNNING", "COMPLETING", "CONFIGURING"}:
            raise RuntimeError(
                f"Source Slurm task {cols[0]} is still {cols[1]}; refusing concurrent access to {case_dir}. "
                f"Submit with: sbatch --dependency=afterany:{src_job} cluster/resume_coupled_case.slurm"
            )


def verify_frozen_sources(code_dir: Path, expected_hashes: dict[str, str]) -> list[str]:
    """Compare files in ``code_dir`` against ``source_sha256`` recorded in config."""
    mismatches: list[str] = []
    for rel, expected_sha in sorted(expected_hashes.items()):
        target = code_dir / rel
        if not target.is_file():
            mismatches.append(f"missing:{rel}")
            continue
        actual = sha256_file(target)
        if actual != expected_sha:
            mismatches.append(f"sha_mismatch:{rel}")
    return mismatches


def build_resume_plan(
    case_dir: Path,
    repo_dir: Path,
    python_exe: str,
    *,
    name: str = DEFAULT_NAME,
    target_passes: int = DEFAULT_PASSES,
    iters_override: int | None = None,
    allow_early_stop: bool = False,
) -> dict:
    """Inspect saved case config/history and build the exact resumable cs.py command."""
    case_dir = case_dir.resolve()
    repo_dir = repo_dir.resolve()
    out_dir = case_dir / "out"
    cfg_path = out_dir / f"{name}_config.json"
    hist_path = out_dir / f"{name}.json"
    shape_path = out_dir / f"{name}_shape.npy"

    if not case_dir.is_dir():
        raise FileNotFoundError(f"Case directory not found: {case_dir}")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing configuration fingerprint: {cfg_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    physics = cfg.get("physics") or {}
    recorded_sources = cfg.get("source_sha256") or {}

    history: list[dict] = []
    if hist_path.is_file():
        history = json.loads(hist_path.read_text(encoding="utf-8"))
        if not isinstance(history, list):
            raise ValueError(f"Expected JSON list in {hist_path}")

    if history:
        pass_nums = [int(r["pass"]) for r in history]
        if pass_nums != list(range(1, len(history) + 1)):
            raise ValueError(f"Non-contiguous pass history in {hist_path}: {pass_nums}")
        if not shape_path.is_file():
            raise FileNotFoundError(f"History has {len(history)} passes, but {shape_path} is missing")
    elif shape_path.is_file():
        raise ValueError(
            f"Partial previous run without history ({shape_path} exists while {hist_path} is empty)"
        )

    # Prefer the case's frozen code/ snapshot so source_sha256 matches begin_run() exactly.
    code_dir = case_dir / "code"
    if not (code_dir / "cs.py").is_file():
        code_dir = repo_dir / "coupled"
    if not (code_dir / "cs.py").is_file():
        raise FileNotFoundError(f"Cannot locate cs.py in {case_dir / 'code'} or {repo_dir / 'coupled'}")

    if recorded_sources:
        bad = verify_frozen_sources(code_dir, recorded_sources)
        if bad:
            raise ValueError(f"Frozen solver source mismatch in {code_dir}: {', '.join(bad[:5])}")

    last_row = history[-1] if history else {}
    completed_passes = len(history)
    if target_passes < 1:
        raise ValueError(f"target_passes must be >= 1, got {target_passes}")

    iters = int(iters_override if iters_override is not None else last_row.get("iters", DEFAULT_ITERS))
    if iters < 1:
        raise ValueError(f"Invalid CFD iteration count: {iters}")

    stroke = physics.get("stroke", 0)
    pulled = int(physics.get("pulled", 0))
    flags = dict(physics.get("flags") or {})
    if "--fixed-shape" in flags:
        raise ValueError("Cannot resume a --fixed-shape single-pass run")

    # Re-attach tolerances that coupled.py deliberately omits from physics.flags.
    shape_tol = last_row.get("shape_tolerance", 0.03)
    cx_tol = last_row.get("cx_tol", 0.003)
    if shape_tol is not None and "--shape-tol" not in flags:
        flags["--shape-tol"] = f"{float(shape_tol):g}"
    if cx_tol is not None and "--cx-tol" not in flags:
        flags["--cx-tol"] = f"{float(cx_tol):g}"
    if not allow_early_stop:
        flags["--all-passes"] = ""

    flag_args: list[str] = []
    for key in sorted(flags):
        val = flags[key]
        if val is False or val is None:
            continue
        if val is True or val == "":
            flag_args.append(key)
        else:
            flag_args.append(f"{key}={val}")

    cmd = [
        python_exe,
        "-B",
        str(code_dir / "cs.py"),
        name,
        f"{float(stroke):g}",
        str(pulled),
        str(iters),
        str(target_passes),
        *flag_args,
    ]
    return {
        "case_dir": str(case_dir),
        "repo_dir": str(repo_dir),
        "code_dir": str(code_dir),
        "name": name,
        "completed_passes_before": completed_passes,
        "next_pass": completed_passes + 1,
        "target_passes": target_passes,
        "already_complete": completed_passes >= target_passes,
        "iters": iters,
        "angle_deg": physics.get("hold"),
        "speed_m_s": float(physics.get("V", 30.0)),
        "command": cmd,
    }


def _should_keep_file(path: Path, rel_posix: str, include_vtp: bool) -> bool:
    name = path.name
    low_ext = path.suffix.lower()
    if low_ext in SKIP_EXTS:
        return False
    if name in KEEP_NAMES or name.startswith("log."):
        return True
    if name.startswith("boundary.") and name.endswith("Split"):
        return True
    if path.suffix in KEEP_EXTS or low_ext in KEEP_EXTS:
        return True
    if "/out/." in ("/" + rel_posix):
        return True
    if "/system/" in ("/" + rel_posix):
        return True
    if "/postProcessing/forces" in ("/" + rel_posix) or "/postProcessing/yPlus" in ("/" + rel_posix):
        return True
    if include_vtp and "/postProcessing/surfacePressure/" in ("/" + rel_posix) and name in ("master.vtp", "slave.vtp"):
        return True
    return False


def collect_pack_files(
    repo_dir: Path,
    case_dir: Path,
    *,
    job_id: str,
    case_repo_root: Path | None = None,
    include_vtp: bool = True,
    extra_files: list[Path] | None = None,
) -> list[tuple[Path, str]]:
    """Collect whitelisted compact artifacts under ``case_dir`` and matching Slurm logs."""
    repo_dir = repo_dir.resolve()
    case_root = (case_repo_root or repo_dir).resolve()
    case_dir = case_dir.resolve()
    collected: dict[str, Path] = {}

    def add(p: Path, *, prefer_root: Path | None = None) -> None:
        if not p.is_file() or p.is_symlink():
            return
        rp = p.resolve()
        roots = [prefer_root] if prefer_root is not None else []
        roots.extend([case_root, repo_dir])
        arc = None
        for rt in roots:
            if rt is None:
                continue
            try:
                arc = rp.relative_to(rt).as_posix()
                break
            except ValueError:
                continue
        if arc is None:
            arc = f"external/{rp.name}"
        collected[arc] = rp

    for dirpath, dirnames, filenames in os.walk(case_dir):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in PRUNE_DIRS and not d.startswith("processor")
        )
        dp = Path(dirpath)
        for fn in sorted(filenames):
            fp = dp / fn
            try:
                rel = fp.resolve().relative_to(case_root).as_posix()
            except ValueError:
                rel = fp.name
            if _should_keep_file(fp, rel, include_vtp=include_vtp):
                add(fp, prefer_root=case_root)

    # Include matching Slurm stdout logs from both submit dir and original case repo root.
    job_ids = {j for j in (job_id,) if j and j.isdigit()}
    for part in case_dir.parts:
        if part.isdigit() and len(part) >= 3:
            job_ids.add(part)
    log_dirs = [repo_dir]
    if case_root != repo_dir:
        log_dirs.append(case_root)
    submit_dir_env = os.environ.get("SLURM_SUBMIT_DIR", "").strip()
    if submit_dir_env:
        sd = Path(submit_dir_env).resolve()
        if sd.is_dir() and sd not in log_dirs:
            log_dirs.append(sd)
    for ldir in log_dirs:
        for jid in sorted(job_ids):
            for pat in (f"*-{jid}.out", f"*-{jid}_*.out"):
                for logp in sorted(ldir.glob(pat)):
                    add(logp, prefer_root=ldir)

    for ef in extra_files or []:
        add(ef)

    return sorted(((p, arc) for arc, p in collected.items()), key=lambda x: x[1])


def _write_verified_zip(zip_path: Path, members: list[tuple[Path, str]]) -> tuple[int, str]:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for src, arcname in members:
            zf.write(src, arcname=arcname)
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt ZIP member in {zip_path}: {bad}")
    return zip_path.stat().st_size, sha256_file(zip_path)


def build_mail_archive(
    repo_dir: Path,
    case_dir: Path,
    tag: str,
    status_data: dict,
    *,
    job_id: str = "",
    case_repo_root: Path | None = None,
    include_vtp: bool = True,
    limit_bytes: int = DEFAULT_LIMIT_BYTES,
    part_bytes: int = DEFAULT_PART_BYTES,
) -> dict:
    """Create ready-to-email outer .zip archive(s) <= limit_bytes with SHA256SUMS inside."""
    repo_dir = repo_dir.resolve()
    out_dir = repo_dir / f"transfer_{tag}"
    if out_dir.exists():
        backup = repo_dir / f"transfer_{tag}.prev_{int(time.time())}"
        out_dir.rename(backup)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"pack_{tag}_") as td:
        stage = Path(td)
        meta_extras: list[tuple[Path, str]] = []

        # Optional sacct snapshot
        if job_id and job_id.isdigit() and shutil.which("sacct"):
            try:
                r = subprocess.run(
                    ["sacct", "-j", job_id,
                     "--format=JobID,JobName%18,State%12,ExitCode,Elapsed,AllocNodes,AllocCPUS", "-P"],
                    capture_output=True, text=True, timeout=20,
                )
                if r.returncode == 0 and r.stdout.strip():
                    sp = stage / f"sacct_{job_id}.txt"
                    sp.write_text(r.stdout, encoding="utf-8")
                    meta_extras.append((sp, sp.name))
            except (OSError, subprocess.SubprocessError):
                pass

        files = collect_pack_files(
            repo_dir, case_dir, job_id=job_id, case_repo_root=case_repo_root, include_vtp=include_vtp
        )

        status_txt = stage / f"CHAIN_STATUS_{tag}.txt"
        status_lines = [
            f"tag={tag}",
            f"created_utc={utc_now()}",
            f"host={socket.gethostname()}",
            f"job_id={job_id or 'local'}",
            f"case_dir={status_data.get('case_dir')}",
            f"status={status_data.get('status')}",
            f"returncode={status_data.get('returncode')}",
            f"passes_before={status_data.get('completed_passes_before')}",
            f"passes_after={status_data.get('completed_passes_after')}",
            f"target_passes={status_data.get('target_passes')}",
            f"file_count={len(files)}",
        ]
        status_txt.write_text("\n".join(status_lines) + "\n", encoding="utf-8")
        meta_extras.append((status_txt, status_txt.name))

        manifest_txt = stage / f"TRANSFER_MANIFEST_{tag}.txt"
        manifest_lines = [
            f"tag={tag}",
            f"created_utc={utc_now()}",
            f"include_vtp={int(include_vtp)}",
            f"limit_bytes={limit_bytes}",
            f"file_count={len(files)}",
            "--- FILES ---",
            *(arc for _, arc in files),
        ]
        manifest_txt.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
        meta_extras.append((manifest_txt, manifest_txt.name))

        inner_name = f"{tag}_data.tar.gz"
        inner_path = stage / inner_name
        with tarfile.open(inner_path, mode="w:gz", compresslevel=6) as tf:
            for src, arc in files:
                tf.add(src, arcname=arc, recursive=False)
            for src, arc in meta_extras:
                tf.add(src, arcname=arc, recursive=False)

        # Verify gzip integrity by reading to EOF
        with gzip.open(inner_path, "rb") as gz:
            while gz.read(1048576):
                pass

        inner_size = inner_path.stat().st_size
        inner_sha = sha256_file(inner_path)
        archives: list[dict] = []

        if inner_size <= limit_bytes:
            sums = stage / "SHA256SUMS.txt"
            sums.write_text(f"{inner_sha}  {inner_name}\n", encoding="utf-8")
            outer = out_dir / f"{tag}_mail.zip"
            zsize, zsha = _write_verified_zip(outer, [(inner_path, inner_name), (sums, "SHA256SUMS.txt")])
            archives.append({"file": str(outer), "bytes": zsize, "sha256": zsha})
            print(f"SINGLE_MAIL_ZIP: {outer} ({zsize} B, sha256={zsha})", flush=True)
        else:
            raw_parts: list[tuple[Path, str, str, int]] = []
            with inner_path.open("rb") as src:
                idx = 1
                while True:
                    chunk = src.read(part_bytes)
                    if not chunk:
                        break
                    pname = f"{inner_name}.part{idx:03d}"
                    ppath = stage / pname
                    ppath.write_bytes(chunk)
                    raw_parts.append((ppath, pname, hashlib.sha256(chunk).hexdigest(), len(chunk)))
                    idx += 1
            total = len(raw_parts)
            for i, (ppath, pname, psha, _) in enumerate(raw_parts, 1):
                sum_name = f"SHA256SUMS_{tag}_part{i:03d}.txt"
                sum_path = stage / sum_name
                sum_path.write_text(
                    f"{psha}  {pname}\n"
                    f"# full_archive_sha256 {inner_sha}  {inner_name} ({total} parts, {inner_size} bytes)\n",
                    encoding="utf-8",
                )
                outer = out_dir / f"{tag}_mail_part{i:03d}_of_{total:03d}.zip"
                zsize, zsha = _write_verified_zip(outer, [(ppath, pname), (sum_path, sum_name)])
                archives.append({"file": str(outer), "bytes": zsize, "sha256": zsha})
                print(f"PART_MAIL_ZIP [{i:03d}/{total:03d}]: {outer} ({zsize} B, sha256={zsha})", flush=True)

        return {
            "tag": tag,
            "output_dir": str(out_dir),
            "file_count": len(files),
            "inner_name": inner_name,
            "inner_bytes": inner_size,
            "inner_sha256": inner_sha,
            "archives": archives,
        }


def clean_unrecorded_pass_dirs(case_dir: Path, name: str, completed_passes: int) -> list[str]:
    """Remove partial ``fields/<name>/passNN`` directories left by an interrupted pass."""
    fields_root = case_dir / "fields" / name
    removed: list[str] = []
    if not fields_root.is_dir():
        return removed
    for entry in sorted(fields_root.iterdir()):
        if not entry.is_dir() or not entry.name.startswith("pass"):
            continue
        suffix = entry.name[4:]
        if suffix.isdigit() and int(suffix) > completed_passes:
            shutil.rmtree(entry)
            removed.append(entry.name)
    return removed


def run_post_diagnostics(case_dir: Path, code_dir: Path, python_exe: str, speed: float, *,
                         name: str = DEFAULT_NAME, run_plots: bool = True) -> dict:
    """Run non-fatal post-run pair, self-intersection, and nos6_results diagnostics."""
    results: dict[str, int | str] = {}
    pair_script = code_dir / "check_surface_pairs.py"
    if pair_script.is_file():
        r = subprocess.run([python_exe, "-B", str(pair_script), str(case_dir)],
                           cwd=case_dir, capture_output=True, text=True)
        (case_dir / "surface_pairs_audit.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
        results["check_surface_pairs_rc"] = r.returncode

    val_script = code_dir / "article_validation.py"
    if val_script.is_file():
        r = subprocess.run([python_exe, "-B", str(val_script), "check-intersections", str(case_dir)],
                           cwd=case_dir, capture_output=True, text=True)
        (case_dir / "self_intersection_stdout.json").write_text(r.stdout + r.stderr, encoding="utf-8")
        results["check_intersections_rc"] = r.returncode

    if run_plots:
        res_script = code_dir / "nos6_results.py"
        hist_file = case_dir / "out" / f"{name}.json"
        if res_script.is_file() and hist_file.is_file() and hist_file.stat().st_size > 2:
            r = subprocess.run(
                [python_exe, "-B", str(res_script), "case", str(case_dir),
                 f"--speed={speed:g}", "--wake=1", "--gif=off"],
                cwd=case_dir, capture_output=True, text=True,
            )
            (case_dir / "resume_postprocess.log").write_text(r.stdout + r.stderr, encoding="utf-8")
            results["nos6_results_rc"] = r.returncode
    return results


def _count_passes(case_dir: Path, name: str) -> int:
    hp = case_dir / "out" / f"{name}.json"
    if not hp.is_file():
        return 0
    try:
        rows = json.loads(hp.read_text(encoding="utf-8"))
        return len(rows) if isinstance(rows, list) else 0
    except (OSError, ValueError):
        return 0


def execute_resume(args: argparse.Namespace) -> int:
    repo_dir = Path(args.repo).resolve()
    case_dir, case_repo_root = resolve_case_dir(repo_dir, args.case, name=args.name)
    job_id = os.environ.get("SLURM_JOB_ID", "") or args.job_id or ""
    tag = args.tag
    if not tag:
        case_slug = f"{case_dir.parent.parent.name}_{case_dir.name}" if len(case_dir.parts) >= 3 else case_dir.name
        suffix = f"_{job_id}" if job_id else ""
        tag = f"resume_{case_slug}{suffix}"
    tag = "".join(ch if (ch.isalnum() or ch in "_.-") else "_" for ch in tag)

    include_vtp = os.environ.get("PACK_INCLUDE_VTP", "1" if args.include_vtp else "0") == "1"
    limit_bytes = int(os.environ.get("PACK_LIMIT_BYTES", str(args.limit_bytes)))
    part_bytes = int(os.environ.get("PACK_PART_BYTES", str(args.part_bytes)))

    if args.pack_only:
        passes_now = _count_passes(case_dir, args.name)
        status_data = {
            "case_dir": str(case_dir),
            "status": "pack_only",
            "returncode": 0,
            "completed_passes_before": passes_now,
            "completed_passes_after": passes_now,
            "target_passes": args.passes,
        }
        pack_info = build_mail_archive(
            repo_dir, case_dir, tag, status_data,
            job_id=job_id, case_repo_root=case_repo_root, include_vtp=include_vtp,
            limit_bytes=limit_bytes, part_bytes=part_bytes,
        )
        write_json_atomic(case_dir / "resume_status.json", {**status_data, "archive": pack_info})
        return 0

    plan = build_resume_plan(
        case_dir, repo_dir, args.python,
        name=args.name, target_passes=args.passes,
        iters_override=args.iters, allow_early_stop=args.allow_early_stop,
    )
    if args.dry_run:
        print(json.dumps({"tag": tag, "case_repo_root": str(case_repo_root), "plan": plan}, ensure_ascii=False, indent=2))
        return 0

    if not plan["already_complete"] and not args.mock_solver:
        check_source_job_not_active(case_dir, job_id)

    lock_dir = case_dir / ".resume.lock"
    try:
        lock_dir.mkdir(exist_ok=False)
    except FileExistsError as exc:
        owner_file = lock_dir / "owner.txt"
        owner_info = owner_file.read_text(encoding="utf-8", errors="replace").strip() if owner_file.is_file() else "unknown"
        raise RuntimeError(
            f"Case {case_dir} is already locked by another resume job ({lock_dir}, owner: {owner_info})"
        ) from exc
    (lock_dir / "owner.txt").write_text(
        f"job_id={job_id or 'local'} pid={os.getpid()} host={socket.gethostname()} utc={utc_now()}\n",
        encoding="utf-8",
    )

    try:
        status_data: dict = {
            **plan,
            "case_repo_root": str(case_repo_root),
            "job_id": job_id or "local",
            "host": socket.gethostname(),
            "started_utc": utc_now(),
            "status": "running",
            "returncode": 0,
        }
        write_json_atomic(case_dir / "resume_status.json", status_data)

        terminated_by_signal = False
        active_proc: subprocess.Popen | None = None

        def _handle_signal(signum: int, _frame: object) -> None:
            nonlocal terminated_by_signal
            terminated_by_signal = True
            print(f"[SIGNAL] Received signal {signum}; stopping solver group cleanly...", flush=True)
            if active_proc is not None and active_proc.poll() is None:
                try:
                    if hasattr(os, "killpg"):
                        os.killpg(active_proc.pid, signal.SIGTERM)
                    else:
                        active_proc.terminate()
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + 10.0
                while active_proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.25)
                if active_proc.poll() is None:
                    try:
                        if hasattr(os, "killpg"):
                            os.killpg(active_proc.pid, signal.SIGKILL)
                        else:
                            active_proc.kill()
                    except ProcessLookupError:
                        pass

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        rc = 0
        if plan["already_complete"]:
            print(
                f"[SKIP SOLVER] {case_dir} already has {plan['completed_passes_before']} "
                f">= {plan['target_passes']} passes.",
                flush=True,
            )
            status_data["status"] = "already_complete"
        else:
            cleaned = clean_unrecorded_pass_dirs(case_dir, args.name, plan["completed_passes_before"])
            if cleaned:
                print(f"[CLEANUP] Removed partial unrecorded pass dir(s): {', '.join(cleaned)}", flush=True)
                status_data["cleaned_partial_passes"] = cleaned
            cmd = plan["command"]
            if args.mock_solver:
                cmd = [args.python, "-B", args.mock_solver, str(case_dir), str(plan["target_passes"])]
            solve_log = case_dir / "solve.log"
            print(
                f"=== RESUME {case_dir} | pass {plan['next_pass']}..{plan['target_passes']} "
                f"| iters={plan['iters']} | job={job_id or 'local'} ===",
                flush=True,
            )
            with solve_log.open("a", encoding="utf-8") as log_stream:
                log_stream.write(
                    f"\n=== RESUME ({utc_now()}, job={job_id or 'local'}) "
                    f"pass {plan['next_pass']}..{plan['target_passes']} ===\n"
                )
                log_stream.flush()
                popen_kwargs: dict = {
                    "cwd": str(case_dir),
                    "stdout": log_stream,
                    "stderr": subprocess.STDOUT,
                }
                if os.name == "posix":
                    popen_kwargs["start_new_session"] = True
                active_proc = subprocess.Popen(cmd, **popen_kwargs)
                rc = active_proc.wait()
                active_proc = None

            if terminated_by_signal:
                rc = 143
                status_data["status"] = "timeout_sigterm"
            elif rc == 0:
                status_data["status"] = "ok"
            else:
                status_data["status"] = f"failed_rc_{rc}"

        status_data["returncode"] = int(rc)
        status_data["completed_passes_after"] = _count_passes(case_dir, args.name)
        status_data["finished_utc"] = utc_now()

        code_dir = Path(plan["code_dir"])
        if not args.skip_post:
            status_data["post_diagnostics"] = run_post_diagnostics(
                case_dir, code_dir, args.python, float(plan["speed_m_s"]),
                name=args.name, run_plots=(not terminated_by_signal),
            )
        write_json_atomic(case_dir / "resume_status.json", status_data)

        sys.stdout.flush()
        sys.stderr.flush()
        if not args.no_pack:
            pack_info = build_mail_archive(
                repo_dir, case_dir, tag, status_data,
                job_id=job_id, case_repo_root=case_repo_root, include_vtp=include_vtp,
                limit_bytes=limit_bytes, part_bytes=part_bytes,
            )
            status_data["archive"] = pack_info
            write_json_atomic(case_dir / "resume_status.json", status_data)

        return int(rc)
    finally:
        shutil.rmtree(lock_dir, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=".", help="Repository root directory")
    parser.add_argument("--case", default=DEFAULT_CASE_REL, help="Case directory to resume")
    parser.add_argument("--name", default=DEFAULT_NAME, help="Run prefix (default: nos6_held)")
    parser.add_argument("--passes", type=int, default=DEFAULT_PASSES, help="Target total outer passes (default: 12)")
    parser.add_argument("--iters", type=int, default=None, help="Override CFD iterations per pass (default: from history)")
    parser.add_argument("--python", default=sys.executable, help="Python executable for cs.py")
    parser.add_argument("--tag", default="", help="Transfer archive tag")
    parser.add_argument("--job-id", default="", help="Job ID override for --pack-only")
    parser.add_argument("--allow-early-stop", action="store_true", help="Do not pass --all-passes")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and print reconstructed command")
    parser.add_argument("--pack-only", action="store_true", help="Skip solver and only build mail archive")
    parser.add_argument("--no-pack", action="store_true", help="Skip final mail archive")
    parser.add_argument("--skip-post", action="store_true", help="Skip post-run diagnostics")
    parser.add_argument("--include-vtp", action="store_true", default=True, help="Include final surfacePressure/*.vtp")
    parser.add_argument("--no-vtp", dest="include_vtp", action="store_false", help="Omit surfacePressure/*.vtp from mail archive")
    parser.add_argument("--limit-bytes", type=int, default=DEFAULT_LIMIT_BYTES)
    parser.add_argument("--part-bytes", type=int, default=DEFAULT_PART_BYTES)
    parser.add_argument("--mock-solver", default="", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return execute_resume(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
