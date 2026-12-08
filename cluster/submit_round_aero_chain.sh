#!/usr/bin/env bash
# Sequential Slurm campaign launcher capped at <= MAX_NODES nodes x CORES_PER_NODE cores
# (defaults: 3 nodes x 72 cores = 216 cores max on compute1), with an automatic final
# mail-ready archiving job (<= 32 MB per outer .zip; inner .tar.gz + SHA256SUMS*.txt).
#
# Run from the repository root on the cluster (works with both -n 36 and -n 72 .slurm
# headers because sbatch CLI flags -N 1 -n 72 --array=...%3 override #SBATCH headers).
#
# Examples:
#   bash cluster/submit_round_aero_chain.sh --dry-run
#   bash cluster/submit_round_aero_chain.sh --ref-9121 run/fixed_cfd_continue/9121
#   bash cluster/submit_round_aero_chain.sh --skip-missing-ref
#   bash cluster/submit_round_aero_chain.sh --mode all --ref-9121 /path/9121 --ref-8928 /path/8928
#   bash cluster/submit_round_aero_chain.sh --mode article --ref-9121 /path/9121 --ref-8928 /path/8928
set -euo pipefail

MODE="6dof"
MAX_NODES="${NOS6_MAX_NODES:-3}"
CORES_PER_NODE="${NOS6_CORES_PER_NODE:-72}"
PARTITION="${NOS6_PARTITION:-compute1}"
REF_9121="${NOS6_REF_9121:-run/fixed_cfd_continue/9121}"
REF_8928="${NOS6_REF_8928:-run/nos6wall/8928}"
GRID_LT_ANGLE="${NOS6_GRID_LT_ANGLE:-a30}"
GRID_LT_ITERS="${NOS6_GRID_LT_ITERS:-4000}"
PGRAD="${NOS6_PGRAD:-default}"
URANS_ANGLES="${NOS6_URANS_ANGLES:-0 15 45 50}"
PACK_LIMIT_BYTES="${PACK_LIMIT_BYTES:-32000000}"
PACK_PART_BYTES="${PACK_PART_BYTES:-31000000}"
TAG=""
SKIP_MISSING_REF=0
INCLUDE_FSI_TURB=0
INCLUDE_VTP=0
PACK_EACH_WAVE=0
REQUIRE_SCIPY=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: bash cluster/submit_round_aero_chain.sh [options]

Options:
  --mode 6dof|all|article   Which campaign to chain (default: 6dof)
                              6dof    : wave1a -> wave1b -> wave2 -> wave3 -> wave3c -> pack (42 tasks)
                              all     : article validation (aed8c78) + unique 6DOF waves, no duplicates -> pack
                              article : wave1a -> grid_lt -> urans_angles -> refine_m15 -> collapse -> pack
  --max-nodes N             Max concurrent nodes across whole chain (default: 3)
  --cores N                 MPI ranks per node (-N 1 -n N, default: 72)
  --partition NAME          Slurm partition (default: compute1)
  --ref-9121 PATH           Completed fixed_cfd_continue/9121 dir for wave1a URANS 49 deg
  --ref-8928 PATH           Completed nos6wall/8928 dir (a00/a15/a30/a45/a50) for article modes
  --skip-missing-ref        Skip waves whose reference dir is missing (default: exit 2)
  --include-fsi-turb        In --mode all, also run wave3a 0..3 coupled FSI turbulence checks
  --include-vtp             Include postProcessing/surfacePressure/{master,slave}.vtp in archive
  --pack-each-wave          Also queue a lightweight 1-core archive after each wave
  --require-scipy           Fail instead of skipping --self-contact tasks when SciPy is absent
  --tag NAME                Archive/chain tag (default: chain_<mode>_YYYYMMDD_HHMMSS)
  --dry-run                 Print planned sbatch commands without submitting
  -h, --help                Show this help
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --mode) MODE="${2:?Missing value for --mode}"; shift 2 ;;
        --max-nodes) MAX_NODES="${2:?Missing value for --max-nodes}"; shift 2 ;;
        --cores) CORES_PER_NODE="${2:?Missing value for --cores}"; shift 2 ;;
        --partition) PARTITION="${2:?Missing value for --partition}"; shift 2 ;;
        --ref-9121) REF_9121="${2:?Missing value for --ref-9121}"; shift 2 ;;
        --ref-8928) REF_8928="${2:?Missing value for --ref-8928}"; shift 2 ;;
        --tag) TAG="${2:?Missing value for --tag}"; shift 2 ;;
        --skip-missing-ref) SKIP_MISSING_REF=1; shift ;;
        --include-fsi-turb) INCLUDE_FSI_TURB=1; shift ;;
        --include-vtp) INCLUDE_VTP=1; shift ;;
        --pack-each-wave) PACK_EACH_WAVE=1; shift ;;
        --require-scipy) REQUIRE_SCIPY=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$MODE" in
    6dof|all|article) ;;
    *) printf 'Invalid --mode: %s (expected 6dof, all, or article)\n' "$MODE" >&2; exit 2 ;;
esac

[[ "$MAX_NODES" =~ ^[1-9][0-9]*$ ]] || { printf 'Invalid --max-nodes: %s\n' "$MAX_NODES" >&2; exit 2; }
[[ "$CORES_PER_NODE" =~ ^[1-9][0-9]*$ ]] || { printf 'Invalid --cores: %s\n' "$CORES_PER_NODE" >&2; exit 2; }
[[ "$PACK_LIMIT_BYTES" =~ ^[1-9][0-9]*$ ]] || { printf 'Invalid PACK_LIMIT_BYTES: %s\n' "$PACK_LIMIT_BYTES" >&2; exit 2; }
[[ "$PACK_PART_BYTES" =~ ^[1-9][0-9]*$ ]] || { printf 'Invalid PACK_PART_BYTES: %s\n' "$PACK_PART_BYTES" >&2; exit 2; }

ROOT="$(pwd -P)"
if [[ ! -f "$ROOT/coupled/cs.py" || ! -d "$ROOT/cluster" ]]; then
    printf 'ERROR: run this script from the repository root (containing coupled/cs.py and cluster/).\n' >&2
    exit 2
fi

if [[ -z "$TAG" ]]; then
    TAG="chain_${MODE}_$(date +%Y%m%d_%H%M%S)"
fi
if [[ ! "$TAG" =~ ^[A-Za-z0-9_.-]+$ ]]; then
    printf 'Invalid --tag (allowed: A-Z a-z 0-9 _ . -): %s\n' "$TAG" >&2
    exit 2
fi

PY="${NOS6_PYTHON:-}"
if [[ -z "$PY" || ! -x "$PY" ]]; then
    if [[ -x /home/016/apps/dashboard/anaconda3/bin/python ]]; then
        PY=/home/016/apps/dashboard/anaconda3/bin/python
    elif command -v python3 >/dev/null 2>&1; then
        PY="$(command -v python3)"
    else
        printf 'ERROR: Python 3 not found. Set NOS6_PYTHON=/path/to/python.\n' >&2
        exit 2
    fi
fi
export NOS6_PYTHON="$PY"
export NOS6_DIAG_PYTHON="$PY"

if ! "$PY" -c "import numpy" 2>/dev/null; then
    printf 'ERROR: numpy is not importable in %s\n' "$PY" >&2
    exit 2
fi

HAS_SCIPY=0
if "$PY" -c "import scipy" 2>/dev/null; then
    HAS_SCIPY=1
elif (( REQUIRE_SCIPY == 1 )); then
    printf 'ERROR: scipy is required (--require-scipy) but missing in %s\n' "$PY" >&2
    exit 2
else
    printf '[WARN] scipy not found in %s -> --self-contact tasks will be skipped.\n' "$PY"
fi

if (( DRY_RUN == 0 )) && ! command -v sbatch >/dev/null 2>&1; then
    printf 'ERROR: sbatch command not found in PATH.\n' >&2
    exit 2
fi

check_file() {
    local rel="$1"
    if [[ ! -f "$ROOT/$rel" ]]; then
        printf 'ERROR: missing required file: %s\n' "$ROOT/$rel" >&2
        exit 2
    fi
}

# Validate required scripts up front
check_file "cluster/wave1_urans_nonorth.slurm"
check_file "cluster/patch_fixed_urans_nonorth.py"
check_file "coupled/fixed_urans.py"
if [[ "$MODE" == "6dof" || "$MODE" == "all" ]]; then
    check_file "cluster/round_aero_matrix.py"
    check_file "cluster/wave1_trim_points.slurm"
    check_file "cluster/wave2_6dof_aero_matrix.slurm"
    check_file "cluster/wave3_sensitivity_and_collapse.slurm"
    check_file "cluster/wave3c_urans_breathing.slurm"
fi
if [[ "$MODE" == "all" || "$MODE" == "article" ]]; then
    check_file "cluster/article_grid_lt_study.slurm"
    check_file "cluster/article_urans_angles.slurm"
    check_file "cluster/nos6_wall_refine_m15.slurm"
    check_file "cluster/nos6_collapse_boundary.slurm"
    check_file "coupled/article_validation.py"
    check_file "coupled/validation_flags.py"
fi

# Check reference directories
HAVE_9121=0
REF_9121_ABS=""
if [[ -d "$REF_9121" ]]; then
    REF_9121_ABS="$(realpath "$REF_9121")"
    HAVE_9121=1
elif (( SKIP_MISSING_REF == 1 )); then
    printf '[WARN] REF_9121 not found (%s) -> skipping wave1a (URANS 49 deg).\n' "$REF_9121"
else
    printf 'ERROR: reference dir 9121 not found: %s\n' "$REF_9121" >&2
    printf '       Pass --ref-9121 /path/to/fixed_cfd_continue/9121 or --skip-missing-ref.\n' >&2
    exit 2
fi

HAVE_8928_GRID=0
HAVE_8928_URANS=0
REF_8928_ABS=""
REF_8928_GRID_ABS=""
URANS_ANGLES_VALID=()
if [[ "$MODE" == "all" || "$MODE" == "article" ]]; then
    if [[ -d "$REF_8928" ]]; then
        REF_8928_ABS="$(realpath "$REF_8928")"
        if [[ -f "$REF_8928_ABS/$GRID_LT_ANGLE/out/nos6_held.json" ]]; then
            REF_8928_GRID_ABS="$REF_8928_ABS/$GRID_LT_ANGLE"
            HAVE_8928_GRID=1
        elif (( SKIP_MISSING_REF == 1 )); then
            printf '[WARN] Missing %s/%s/out/nos6_held.json -> skipping article_grid_lt.\n' "$REF_8928_ABS" "$GRID_LT_ANGLE"
        else
            printf 'ERROR: missing %s/%s/out/nos6_held.json (pass --ref-8928 PATH or --skip-missing-ref).\n' "$REF_8928_ABS" "$GRID_LT_ANGLE" >&2
            exit 2
        fi
        read -r -a _req_angles <<< "$URANS_ANGLES"
        for _a in "${_req_angles[@]}"; do
            _atag="$(printf 'a%02d' "$_a")"
            if [[ -f "$REF_8928_ABS/$_atag/out/nos6_held.json" ]]; then
                URANS_ANGLES_VALID+=("$_a")
            else
                printf '[WARN] Missing %s/%s/out/nos6_held.json -> omitting %s deg from article_urans.\n' "$REF_8928_ABS" "$_atag" "$_a"
            fi
        done
        if (( ${#URANS_ANGLES_VALID[@]} > 0 )); then
            HAVE_8928_URANS=1
        elif (( SKIP_MISSING_REF == 0 )); then
            printf 'ERROR: no valid angle dirs found under %s for URANS (%s).\n' "$REF_8928_ABS" "$URANS_ANGLES" >&2
            exit 2
        fi
    elif (( SKIP_MISSING_REF == 1 )); then
        printf '[WARN] REF_8928 not found (%s) -> skipping article_grid_lt and article_urans.\n' "$REF_8928"
    else
        printf 'ERROR: reference dir 8928 not found: %s\n' "$REF_8928" >&2
        printf '       Pass --ref-8928 /path/to/nos6wall/8928 or --skip-missing-ref.\n' >&2
        exit 2
    fi
fi

CHAIN_DIR="$ROOT/run/round_aero/${TAG}"
if (( DRY_RUN == 0 )); then
    if [[ -e "$ROOT/transfer_${TAG}" ]]; then
        printf 'ERROR: output archive dir already exists: %s (choose another --tag)\n' "$ROOT/transfer_${TAG}" >&2
        exit 2
    fi
    mkdir -p "$CHAIN_DIR"
fi

PREV_JOB=""
FAKE_COUNTER=90000
ALL_JOB_IDS=()
STAGE_LINES=()
PACK_DIRS=()
GRID_LT_DIRS=()

write_pack_script() {
    local script_path="$1"
    local out_tag="$2"
    shift 2
    local dirs_file="${script_path}.dirs"
    local jobs_file="${script_path}.jobs"
    local grid_file="${script_path}.grid"
    : > "$dirs_file"
    : > "$jobs_file"
    : > "$grid_file"
    local item
    for item in "$@"; do
        case "$item" in
            DIR:*)  printf '%s\n' "${item#DIR:}" >> "$dirs_file" ;;
            JOB:*)  printf '%s\n' "${item#JOB:}" >> "$jobs_file" ;;
            GRID:*) printf '%s\n' "${item#GRID:}" >> "$grid_file" ;;
        esac
    done

    cat > "$script_path" <<EOF
#!/usr/bin/env bash
set -euo pipefail
ROOT="$ROOT"
PY="$PY"
TAG="$out_tag"
LIMIT_BYTES="$PACK_LIMIT_BYTES"
PART_BYTES="$PACK_PART_BYTES"
INCLUDE_VTP="$INCLUDE_VTP"
DIRS_FILE="$dirs_file"
JOBS_FILE="$jobs_file"
GRID_FILE="$grid_file"
CHAIN_DIR="$CHAIN_DIR"

cd "\$ROOT"

# Run grid-lt collector automatically if any grid-lt run completed in this chain
if [[ -s "\$GRID_FILE" && -f "\$ROOT/coupled/article_validation.py" ]]; then
    while IFS= read -r gdir; do
        [[ -d "\$ROOT/\$gdir" ]] || continue
        echo "[collect-grid-lt] \$gdir"
        "\$PY" -B "\$ROOT/coupled/article_validation.py" collect-grid-lt "\$ROOT/\$gdir" || echo "[WARN] collect-grid-lt returned non-zero for \$gdir"
    done < "\$GRID_FILE"
fi

# Capture Slurm accounting snapshot if sacct is available
SACCT_FILE="\$CHAIN_DIR/sacct_\${TAG}.txt"
if command -v sacct >/dev/null 2>&1 && [[ -s "\$JOBS_FILE" ]]; then
    JCSV="\$(paste -sd, "\$JOBS_FILE")"
    sacct -j "\$JCSV" --format=JobIDRaw,JobName%20,State%16,ExitCode,Elapsed,NNodes,NCPUS,NodeList%24 > "\$SACCT_FILE" 2>&1 || true
fi

"\$PY" -B - "\$ROOT" "\$TAG" "\$LIMIT_BYTES" "\$PART_BYTES" "\$INCLUDE_VTP" "\$DIRS_FILE" "\$JOBS_FILE" "\$CHAIN_DIR" <<'PYEOF'
import datetime
import gzip
import hashlib
import os
import re
import shutil
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

root = Path(sys.argv[1]).resolve()
tag = sys.argv[2]
limit_bytes = int(sys.argv[3])
part_bytes = int(sys.argv[4])
include_vtp = sys.argv[5] == "1"
dirs_file = Path(sys.argv[6])
jobs_file = Path(sys.argv[7])
chain_dir = Path(sys.argv[8]).resolve()

req_dirs = [ln.strip() for ln in dirs_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
job_ids = [ln.strip() for ln in jobs_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
if os.environ.get("SLURM_JOB_ID"):
    pack_jid = os.environ["SLURM_JOB_ID"].split("_")[0]
    if pack_jid not in job_ids:
        job_ids.append(pack_jid)

PRUNE_DIRS = {
    "processor",  # matched by prefix below
    "polyMesh",
    "dynamicCode",
    "0_uniform_backup",
    "__pycache__",
    "code",
}
SKIP_EXTS = {".stl", ".obj", ".png", ".svg", ".pdf", ".gif", ".zip", ".gz", ".tar", ".o", ".dep", ".pyc"}
KEEP_EXTS = {".json", ".csv", ".md", ".txt", ".dat", ".npy", ".done", ".failed", ".fixed", ".НЕСОШЁЛСЯ"}
KEEP_NAMES = {"driver.log", "solve.log", "cords", "transportProperties", "turbulenceProperties"}

def want_file(rel_posix: str, name: str) -> bool:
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
    if "/system/" in rel_posix:
        return True
    if "/out/." in rel_posix:
        return True
    if "/postProcessing/forces" in rel_posix or "/postProcessing/force" in rel_posix or "/postProcessing/yPlus" in rel_posix:
        return True
    if include_vtp and "/postProcessing/surfacePressure/" in rel_posix and name in {"master.vtp", "slave.vtp"}:
        return True
    return False

selected: set[str] = set()
missing_dirs: list[str] = []
status_lines: list[str] = []

# Always include chain metadata files
if chain_dir.is_dir():
    for p in sorted(chain_dir.iterdir()):
        if p.is_file() and p.suffix in {".json", ".txt", ".sh", ".dirs", ".jobs", ".grid"}:
            selected.add(p.relative_to(root).as_posix())

for rel_dir in req_dirs:
    base = (root / rel_dir).resolve()
    if not base.exists():
        missing_dirs.append(rel_dir)
        status_lines.append(f"[MISSING] {rel_dir}")
        continue
    try:
        base.relative_to(root)
    except ValueError:
        print(f"[WARN] Skipping outside path: {rel_dir}", file=sys.stderr)
        continue

    dir_files = 0
    case_dirs: dict[str, set[str]] = {}
    for cur, dnames, fnames in os.walk(base, followlinks=False):
        dnames[:] = sorted(
            d for d in dnames
            if d not in PRUNE_DIRS and not d.startswith("processor")
        )
        cur_p = Path(cur)
        for fn in sorted(fnames):
            fp = cur_p / fn
            if fp.is_symlink() or not fp.is_file():
                continue
            rel = fp.relative_to(root).as_posix()
            if want_file(rel, fn):
                selected.add(rel)
                dir_files += 1
            # Compact per-case marker summary
            rel_sub = fp.relative_to(base).parts
            if rel_sub:
                ckey = rel_sub[0]
                if fn in {"nos6_held.json", "audit.json", "urans_audit.json", "grid_lt_summary.json", "driver.log", "solve.log"} or fn.endswith((".failed", ".fixed", ".done", ".НЕСОШЁЛСЯ")):
                    case_dirs.setdefault(ckey, set()).add(fn)
    status_lines.append(f"[DIR] {rel_dir}  (packed_files={dir_files}, subdirs={len(case_dirs)})")
    for ck in sorted(case_dirs):
        markers = ", ".join(sorted(case_dirs[ck]))
        status_lines.append(f"  - {ck}: {markers}")

# Attach matching top-level Slurm *.out logs
jid_set = set(job_ids)
out_pat = re.compile(r"-(\d+)(?:_\d+)?\.out$")
for p in sorted(root.iterdir()):
    if p.is_file() and p.name.endswith(".out"):
        m = out_pat.search(p.name)
        if m and m.group(1) in jid_set:
            selected.add(p.name)

if not selected:
    print("ERROR: no compact result files found to archive.", file=sys.stderr)
    sys.exit(1)

sorted_files = sorted(selected)
out_dir = root / f"transfer_{tag}"
if out_dir.exists():
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%H%M%S")
    out_dir = root / f"transfer_{tag}_{stamp}"
out_dir.mkdir(parents=True, exist_ok=False)

stage = Path(tempfile.mkdtemp(prefix=f"pack_{tag}_"))
try:
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    status_name = f"CHAIN_STATUS_{tag}.txt"
    status_path = stage / status_name
    status_path.write_text(
        f"tag={tag}\ncreated_utc={now_utc}\nrepo_root={root}\n"
        f"job_ids={' '.join(sorted(jid_set))}\n"
        f"requested_dirs={len(req_dirs)}  missing_dirs={len(missing_dirs)}\n"
        f"packed_files={len(sorted_files)}\n\n"
        + "\n".join(status_lines) + "\n",
        encoding="utf-8",
    )

    manifest_name = f"TRANSFER_MANIFEST_{tag}.txt"
    manifest_path = stage / manifest_name
    manifest_path.write_text(
        f"tag={tag}\ncreated_utc={now_utc}\nrepo_root={root}\n"
        f"file_count={len(sorted_files)}\ninclude_vtp={int(include_vtp)}\n"
        f"limit_bytes={limit_bytes}\npart_bytes={part_bytes}\n"
        f"job_ids={' '.join(sorted(jid_set))}\n"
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
            tf.add(root / rel, arcname=rel, recursive=False)

    # Verify gzip + tar readability
    with gzip.open(inner_path, "rb") as gf:
        while gf.read(1 << 20):
            pass

    def sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    inner_size = inner_path.stat().st_size
    inner_sha = sha256_file(inner_path)
    created: list[Path] = []

    if inner_size <= limit_bytes:
        sums_path = stage / "SHA256SUMS.txt"
        sums_path.write_text(f"{inner_sha}  {inner_name}\n", encoding="utf-8")
        outer = out_dir / f"{tag}_mail.zip"
        with zipfile.ZipFile(outer, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.write(inner_path, inner_name)
            zf.write(sums_path, "SHA256SUMS.txt")
        created.append(outer)
    else:
        n_parts = (inner_size + part_bytes - 1) // part_bytes
        with inner_path.open("rb") as src:
            for idx in range(1, n_parts + 1):
                part_name = f"{inner_name}.part{idx:03d}"
                part_path = stage / part_name
                rem = part_bytes
                with part_path.open("wb") as dst:
                    while rem > 0:
                        buf = src.read(min(1 << 20, rem))
                        if not buf:
                            break
                        dst.write(buf)
                        rem -= len(buf)
                psha = sha256_file(part_path)
                sum_name = f"SHA256SUMS_{tag}_part{idx:03d}.txt"
                sum_path = stage / sum_name
                sum_path.write_text(
                    f"{psha}  {part_name}\n"
                    f"# Full archive ({inner_size} bytes, {n_parts} parts): {inner_sha}  {inner_name}\n",
                    encoding="utf-8",
                )
                outer = out_dir / f"{tag}_mail_part{idx:03d}_of_{n_parts:03d}.zip"
                with zipfile.ZipFile(outer, "w", compression=zipfile.ZIP_STORED) as zf:
                    zf.write(part_path, part_name)
                    zf.write(sum_path, sum_name)
                part_path.unlink()
                created.append(outer)

    print(f"=== ARCHIVE READY ({tag}) ===")
    print(f"Packed files : {len(sorted_files)} (inner {inner_name}: {inner_size:,} B, sha256={inner_sha})")
    print(f"Output dir   : {out_dir}")
    print("Do NOT unpack outer .zip on the work PC; send each .zip as an email attachment.")
    for zp in created:
        with zipfile.ZipFile(zp, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise RuntimeError(f"Corrupt entry {bad} in {zp}")
        print(f"  {zp.relative_to(root)}  ({zp.stat().st_size:,} B = {zp.stat().st_size/1e6:.2f} MB)  sha256={sha256_file(zp)}")
finally:
    shutil.rmtree(stage, ignore_errors=True)
PYEOF
EOF
    chmod +x "$script_path"
}

submit_stage() {
    local stage_name="$1"
    local array_spec="$2"
    local slurm_rel="$3"
    local out_pattern="$4"
    local extra_env="$5"
    shift 5
    local extra_args=("$@")

    local full_array="${array_spec}%${MAX_NODES}"
    local cmd=(sbatch --parsable -p "$PARTITION" -N 1 -n "$CORES_PER_NODE" --array="$full_array")
    if [[ -n "$PREV_JOB" ]]; then
        cmd+=(--dependency="afterany:${PREV_JOB}")
    fi
    cmd+=("$ROOT/$slurm_rel")
    if (( ${#extra_args[@]} > 0 )); then
        cmd+=("${extra_args[@]}")
    fi

    local env_prefix=()
    if [[ -n "$extra_env" ]]; then
        env_prefix=(env "$extra_env")
    fi

    local jid=""
    if (( DRY_RUN == 1 )); then
        FAKE_COUNTER=$((FAKE_COUNTER + 1))
        jid="$FAKE_COUNTER"
        printf '[DRY] %-18s job=%s  dep=%-8s  ' "$stage_name" "$jid" "${PREV_JOB:--}"
        if (( ${#env_prefix[@]} > 0 )); then
            printf '%q ' "${env_prefix[@]}"
        fi
        printf '%q ' "${cmd[@]}"
        printf '\n'
    else
        local raw=""
        if (( ${#env_prefix[@]} > 0 )); then
            raw="$("${env_prefix[@]}" "${cmd[@]}")"
        else
            raw="$("${cmd[@]}")"
        fi
        jid="${raw%%;*}"
        if [[ ! "$jid" =~ ^[0-9]+$ ]]; then
            printf 'ERROR: unexpected sbatch output for %s: %s\n' "$stage_name" "$raw" >&2
            exit 1
        fi
        printf '[OK ] %-18s job=%s  array=%-12s  dep=%-8s  (%s)\n' \
            "$stage_name" "$jid" "$full_array" "${PREV_JOB:--}" "$slurm_rel"
    fi

    local resolved_out="${out_pattern//__JOB__/$jid}"
    PREV_JOB="$jid"
    ALL_JOB_IDS+=("$jid")
    PACK_DIRS+=("$resolved_out")
    STAGE_LINES+=("${stage_name}|${jid}|${full_array}|${slurm_rel}|${resolved_out}")
    if [[ "$stage_name" == "article_grid_lt" ]]; then
        GRID_LT_DIRS+=("$resolved_out")
    fi

    if (( PACK_EACH_WAVE == 1 )); then
        local wtag="${TAG}_${stage_name}_j${jid}"
        local wpack="$CHAIN_DIR/pack_${stage_name}_${jid}.sh"
        local pcmd=(sbatch --parsable --dependency="afterany:${jid}" -J "pk_${stage_name}" -p "$PARTITION" -N 1 -n 1 -t 01:00:00 -o "%x-%j.out" "$wpack")
        if (( DRY_RUN == 1 )); then
            FAKE_COUNTER=$((FAKE_COUNTER + 1))
            printf '[DRY]   pack %-11s job=%s  dep=%-8s  -> transfer_%s/\n' "$stage_name" "$FAKE_COUNTER" "$jid" "$wtag"
            PREV_JOB="$FAKE_COUNTER"
        else
            local items=("DIR:${resolved_out}" "JOB:${jid}")
            if [[ "$stage_name" == "article_grid_lt" ]]; then
                items+=("GRID:${resolved_out}")
            fi
            write_pack_script "$wpack" "$wtag" "${items[@]}"
            local praw pjid
            praw="$("${pcmd[@]}")"
            pjid="${praw%%;*}"
            PREV_JOB="$pjid"
            ALL_JOB_IDS+=("$pjid")
            printf '[OK ]   pack %-11s job=%s  dep=%-8s  -> transfer_%s/\n' "$stage_name" "$pjid" "$jid" "$wtag"
        fi
    fi
}

printf '=================================================================\n'
printf 'Sequential Slurm Chain | mode=%s | cap=%s nodes x %s cores (%s max)\n' \
    "$MODE" "$MAX_NODES" "$CORES_PER_NODE" "$((MAX_NODES * CORES_PER_NODE))"
printf 'Partition: %s | Python: %s | SciPy: %s | Tag: %s\n' \
    "$PARTITION" "$PY" "$( ((HAS_SCIPY==1)) && echo yes || echo no )" "$TAG"
printf '=================================================================\n'

# 1. Wave 1A: URANS 49 deg on 9121 (includes nonOrth=1 at task 3)
if (( HAVE_9121 == 1 )); then
    submit_stage "wave1a_urans49" "0-3" "cluster/wave1_urans_nonorth.slurm" \
        "run/fixed_urans/__JOB__" "" "$REF_9121_ABS"
fi

# 2. Article validation stages (in --mode all or --mode article)
if [[ "$MODE" == "all" || "$MODE" == "article" ]]; then
    if (( HAVE_8928_GRID == 1 )); then
        submit_stage "article_grid_lt" "0-7" "cluster/article_grid_lt_study.slurm" \
            "run/article_grid_lt/__JOB___${GRID_LT_ANGLE}" "" \
            "$REF_8928_GRID_ABS" "$GRID_LT_ITERS" "$PGRAD"
    fi
    if (( HAVE_8928_URANS == 1 )); then
        _u_last=$(( ${#URANS_ANGLES_VALID[@]} - 1 ))
        _u_str="${URANS_ANGLES_VALID[*]}"
        submit_stage "article_urans" "0-${_u_last}" "cluster/article_urans_angles.slurm" \
            "run/article_urans/__JOB__" "NOS6_URANS_ANGLES=${_u_str}" "$REF_8928_ABS"
    fi
    submit_stage "wall_refine_m15" "45-50" "cluster/nos6_wall_refine_m15.slurm" \
        "run/nos6wall_refine_m15/__JOB__" ""
fi

# 3. 6DOF campaign stages (in --mode 6dof or --mode all)
if [[ "$MODE" == "6dof" ]]; then
    if (( HAS_SCIPY == 1 )); then
        submit_stage "wave1b_trim" "0-5" "cluster/wave1_trim_points.slurm" \
            "run/round_aero/wave1b___JOB__" ""
    else
        submit_stage "wave1b_trim" "0,1,2,3,5" "cluster/wave1_trim_points.slurm" \
            "run/round_aero/wave1b___JOB__" ""
    fi
    submit_stage "wave2_10_20_lat" "0-19" "cluster/wave2_6dof_aero_matrix.slurm" \
        "run/round_aero/wave2___JOB__" ""
    if (( HAS_SCIPY == 1 )); then
        submit_stage "wave3_sens_col" "0-9" "cluster/wave3_sensitivity_and_collapse.slurm" \
            "run/round_aero/wave3___JOB__" ""
    else
        submit_stage "wave3a_sens" "0-5" "cluster/wave3_sensitivity_and_collapse.slurm" \
            "run/round_aero/wave3___JOB__" ""
    fi
    submit_stage "wave3c_urans" "0-1" "cluster/wave3c_urans_breathing.slurm" \
        "run/round_aero/wave3c___JOB__" ""
elif [[ "$MODE" == "all" ]]; then
    # Deduplicated vs article validation above
    if (( HAS_SCIPY == 1 )); then
        submit_stage "wave1b_ctrl" "1,2,4,5" "cluster/wave1_trim_points.slurm" \
            "run/round_aero/wave1b___JOB__" ""
    else
        submit_stage "wave1b_ctrl" "1,2,5" "cluster/wave1_trim_points.slurm" \
            "run/round_aero/wave1b___JOB__" ""
    fi
    submit_stage "wave2_10_20_lat" "0-19" "cluster/wave2_6dof_aero_matrix.slurm" \
        "run/round_aero/wave2___JOB__" ""

    _w3_spec="4-5"
    if (( INCLUDE_FSI_TURB == 1 )); then
        _w3_spec="0-5"
    fi
    if (( HAS_SCIPY == 1 )); then
        _w3_spec="${_w3_spec},7-9"
    fi
    submit_stage "wave3_unique" "$_w3_spec" "cluster/wave3_sensitivity_and_collapse.slurm" \
        "run/round_aero/wave3___JOB__" ""

    # Run wave3c only if article_urans did NOT cover 0 & 15 deg
    _has0=0; _has15=0
    if (( HAVE_8928_URANS == 1 )); then
        for _a in "${URANS_ANGLES_VALID[@]}"; do
            [[ "$_a" == "0" ]] && _has0=1
            [[ "$_a" == "15" ]] && _has15=1
        done
    fi
    if (( _has0 == 0 && _has15 == 0 )); then
        submit_stage "wave3c_urans" "0-1" "cluster/wave3c_urans_breathing.slurm" \
            "run/round_aero/wave3c___JOB__" ""
    elif (( _has0 == 0 )); then
        submit_stage "wave3c_urans0" "0" "cluster/wave3c_urans_breathing.slurm" \
            "run/round_aero/wave3c___JOB__" ""
    elif (( _has15 == 0 )); then
        submit_stage "wave3c_urans15" "1" "cluster/wave3c_urans_breathing.slurm" \
            "run/round_aero/wave3c___JOB__" ""
    fi
fi

# 4. Article collapse boundary 51..53 deg (at the end of heavy sweeps in all/article)
if [[ "$MODE" == "all" || "$MODE" == "article" ]]; then
    if (( HAS_SCIPY == 1 )); then
        submit_stage "collapse_51_53" "51-53" "cluster/nos6_collapse_boundary.slurm" \
            "run/nos6_collapse_boundary/__JOB__" "NOS6_SELF_CONTACT_GAP=0.0001"
    else
        submit_stage "collapse_51_53" "51-53" "cluster/nos6_collapse_boundary.slurm" \
            "run/nos6_collapse_boundary/__JOB__" ""
    fi
fi

if (( ${#STAGE_LINES[@]} == 0 )); then
    printf 'ERROR: no stages were scheduled.\n' >&2
    exit 2
fi

# 5. Final automatic mail-ready archive job (runs afterany last wave finishes)
FINAL_PACK_SCRIPT="$CHAIN_DIR/pack_final_${TAG}.sh"
if (( DRY_RUN == 1 )); then
    FAKE_COUNTER=$((FAKE_COUNTER + 1))
    printf '[DRY] %-18s job=%s  dep=%-8s  sbatch -p %s -N 1 -n 1 -t 01:00:00 -> transfer_%s/\n' \
        "pack_final" "$FAKE_COUNTER" "$PREV_JOB" "$PARTITION" "$TAG"
    printf '=================================================================\n'
    printf 'Dry-run complete: %d compute stages + 1 final archive job. Nothing submitted.\n' "${#STAGE_LINES[@]}"
    exit 0
fi

# Persist chain manifest and cancel helper before submitting final pack
MANIFEST_TXT="$CHAIN_DIR/chain_manifest.txt"
{
    printf 'tag=%s\nmode=%s\nmax_nodes=%s\ncores_per_node=%s\npartition=%s\n' \
        "$TAG" "$MODE" "$MAX_NODES" "$CORES_PER_NODE" "$PARTITION"
    printf 'created_utc=%s\npython=%s\nhas_scipy=%s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$PY" "$HAS_SCIPY"
    printf 'stage|job_id|array|script|output_dir\n'
    printf '%s\n' "${STAGE_LINES[@]}"
} > "$MANIFEST_TXT"

PACK_ITEMS=()
for d in "${PACK_DIRS[@]}"; do PACK_ITEMS+=("DIR:$d"); done
for j in "${ALL_JOB_IDS[@]}"; do PACK_ITEMS+=("JOB:$j"); done
if (( ${#GRID_LT_DIRS[@]} > 0 )); then
    for g in "${GRID_LT_DIRS[@]}"; do PACK_ITEMS+=("GRID:$g"); done
fi
write_pack_script "$FINAL_PACK_SCRIPT" "$TAG" "${PACK_ITEMS[@]}"

PACK_RAW="$(sbatch --parsable --dependency="afterany:${PREV_JOB}" \
    -J "pack_${TAG:0:14}" -p "$PARTITION" -N 1 -n 1 -t 01:00:00 \
    -o "pack_${TAG}-%j.out" "$FINAL_PACK_SCRIPT")"
PACK_JOB="${PACK_RAW%%;*}"
ALL_JOB_IDS+=("$PACK_JOB")
printf 'pack_final|%s|1|%s|transfer_%s\n' "$PACK_JOB" "${FINAL_PACK_SCRIPT#"$ROOT"/}" "$TAG" >> "$MANIFEST_TXT"

CANCEL_SH="$CHAIN_DIR/cancel_chain.sh"
{
    printf '#!/usr/bin/env bash\nset -euo pipefail\nscancel'
    for j in "${ALL_JOB_IDS[@]}"; do printf ' %s' "$j"; done
    printf '\n'
} > "$CANCEL_SH"
chmod +x "$CANCEL_SH"

printf '[OK ] %-18s job=%s  dep=%-8s  -> transfer_%s/\n' "pack_final" "$PACK_JOB" "$PREV_JOB" "$TAG"
printf '=================================================================\n'
printf 'Submitted %d compute stages + final pack job %s.\n' "${#STAGE_LINES[@]}" "$PACK_JOB"
printf 'Peak allocation  : <= %d nodes x %d cores (%d cores total)\n' \
    "$MAX_NODES" "$CORES_PER_NODE" "$((MAX_NODES * CORES_PER_NODE))"
printf 'Manifest         : %s\n' "${MANIFEST_TXT#"$ROOT"/}"
printf 'Final archive    : transfer_%s/%s_mail*.zip (<= %d MB each)\n' \
    "$TAG" "$TAG" "$((PACK_LIMIT_BYTES / 1000000))"
printf 'Pack log         : pack_%s-%s.out\n' "$TAG" "$PACK_JOB"
printf 'Cancel all       : bash %s\n' "${CANCEL_SH#"$ROOT"/}"
printf 'Manual re-pack   : bash %s\n' "${FINAL_PACK_SCRIPT#"$ROOT"/}"
printf 'Monitor queue    : squeue -u "$USER"\n'
