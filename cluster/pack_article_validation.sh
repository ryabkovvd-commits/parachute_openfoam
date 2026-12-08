#!/usr/bin/env bash
# Unified mail-ready packager for cluster validation runs (limit ~32 MB per outer archive).
#
# Transfer rule (do NOT unpack outer archive on work PC — email it as a single attachment):
#   - If inner <TAG>_data.tar.gz <= LIMIT (default 32,000,000 B):
#       creates ONE outer archive: transfer_<TAG>/<TAG>_mail.zip
#       containing: <TAG>_data.tar.gz + SHA256SUMS.txt
#   - If inner <TAG>_data.tar.gz > LIMIT:
#       splits into <TAG>_data.tar.gz.part001, .part002, ...
#       creates numbered outer archives: transfer_<TAG>/<TAG>_mail_part001_of_NNN.zip
#       each containing ONLY its own .partXXX and a unique SHA256SUMS_<TAG>_partXXX.txt
#       (never send a separate standalone checksum file).
#
# Usage from repository root:
#   bash cluster/pack_article_validation.sh <TAG> <RUN_DIR_1> [RUN_DIR_2 ...]
# Example:
#   bash cluster/pack_article_validation.sh urans49 run/fixed_urans/9305
#   bash cluster/pack_article_validation.sh wave1 run/article_grid_lt/9301_a30 run/article_urans/9302
# Optional env:
#   PACK_LIMIT_BYTES=32000000
#   PACK_INCLUDE_VTP=1   (set 0 to omit surfacePressure/*.vtp if archive is huge)
#   NOS6_PYTHON=/home/016/apps/dashboard/anaconda3/bin/python
set -euo pipefail

if (( $# < 2 )); then
    printf 'Usage: bash %s <TAG> <RUN_DIR_1> [RUN_DIR_2 ...]\n' "${0##*/}" >&2
    exit 2
fi

TAG=$1
shift
if [[ ! "$TAG" =~ ^[A-Za-z0-9_.-]+$ ]]; then
    printf 'Invalid TAG (use letters, digits, _, ., -): %s\n' "$TAG" >&2
    exit 2
fi

LIMIT=${PACK_LIMIT_BYTES:-32000000}
INCLUDE_VTP=${PACK_INCLUDE_VTP:-1}
if [[ ! "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Invalid PACK_LIMIT_BYTES: %s\n' "$LIMIT" >&2
    exit 2
fi

PY=${NOS6_PYTHON:-}
if [[ -z "$PY" || ! -x "$PY" ]]; then
    if [[ -x /home/016/apps/dashboard/anaconda3/bin/python ]]; then
        PY=/home/016/apps/dashboard/anaconda3/bin/python
    elif command -v python3 >/dev/null 2>&1; then
        PY=$(command -v python3)
    else
        printf 'Python 3 is required to build outer .zip wrappers.\n' >&2
        exit 2
    fi
fi

ROOT=$(pwd -P)
OUT_DIR="$ROOT/transfer_${TAG}"
if [[ -e "$OUT_DIR" ]]; then
    printf 'Refusing to overwrite existing output folder: %s\n' "$OUT_DIR" >&2
    exit 2
fi

STAGE=$(mktemp -d "${TMPDIR:-/tmp}/pack_${TAG}.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT

LIST_NUL="$STAGE/files.nul"
: > "$LIST_NUL"

JOB_IDS=()
for raw_path in "$@"; do
    abs_path=$(realpath "$raw_path" 2>/dev/null || true)
    if [[ -z "$abs_path" || ! -e "$abs_path" ]]; then
        printf 'Missing path: %s\n' "$raw_path" >&2
        exit 2
    fi
    case "$abs_path" in
        "$ROOT"/*) rel_path=${abs_path#"$ROOT"/} ;;
        *)
            printf 'Path must be inside repository root (%s): %s\n' "$ROOT" "$raw_path" >&2
            exit 2
            ;;
    esac

    # Extract numeric Slurm job ID from path components if present (to attach matching *.out logs).
    while IFS= read -r tok; do
        if [[ "$tok" =~ ^([0-9]{3,})(_.*)?$ ]]; then
            JOB_IDS+=("${BASH_REMATCH[1]}")
        fi
    done < <(tr '/' '\n' <<< "$rel_path")

    # Whitelist compact numeric/log/config artifacts; NEVER archive volume fields, polyMesh, processor*, or STL.
    find "$rel_path" \
        \( -type d \( -name 'processor*' -o -name 'polyMesh' -o -name 'dynamicCode' -o -name '0_uniform_backup' -o -name '__pycache__' \) -prune \) \
        -o \( -type f \( \
            -name '*.json' -o -name '*.csv' -o -name '*.md' -o -name '*.txt' \
            -o -name '*.dat' -o -name '*.npy' -o -name '*.done' -o -name '*.failed' \
            -o -path '*/out/.*' -o -name 'solve.log' -o -name 'log.*' -o -name 'boundary.*Split' \
            -o -path '*/system/*' \
            -o -path '*/constant/cords' \
            -o -path '*/constant/transportProperties' \
            -o -path '*/constant/turbulenceProperties' \
        \) ! -name '*.stl' ! -name '*.obj' ! -name '*.png' ! -name '*.svg' ! -name '*.pdf' ! -name '*.gif' -print0 \) >> "$LIST_NUL"

    if [[ "$INCLUDE_VTP" == "1" ]]; then
        find "$rel_path" \
            \( -type d \( -name 'processor*' -o -name 'polyMesh' -o -name 'dynamicCode' \) -prune \) \
            -o \( -type f -path '*/postProcessing/surfacePressure/*' \( -name 'master.vtp' -o -name 'slave.vtp' \) -print0 \) >> "$LIST_NUL"
    fi
done

# Attach matching top-level Slurm *.out logs for detected job IDs.
if (( ${#JOB_IDS[@]} > 0 )); then
    while IFS= read -r jid; do
        find . -maxdepth 1 -type f \( -name "*-${jid}.out" -o -name "*-${jid}_*.out" \) -printf '%P\0' >> "$LIST_NUL"
    done < <(printf '%s\n' "${JOB_IDS[@]}" | sort -u)
fi

SORTED_NUL="$STAGE/sorted.nul"
sort -zu "$LIST_NUL" > "$SORTED_NUL"
if [[ ! -s "$SORTED_NUL" ]]; then
    printf 'No matching numeric/diagnostic files found in requested paths.\n' >&2
    exit 1
fi

FILE_COUNT=$(tr -cd '\0' < "$SORTED_NUL" | wc -c | tr -d ' ')
INNER_NAME="${TAG}_data.tar.gz"
INNER_PATH="$STAGE/$INNER_NAME"

# Build metadata manifest inside a staging prefix? Keep exact repo relative paths + add manifest at top.
MANIFEST_NAME="TRANSFER_MANIFEST_${TAG}.txt"
{
    printf 'tag=%s\n' "$TAG"
    printf 'created_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf 'repo_root=%s\n' "$ROOT"
    printf 'file_count=%s\n' "$FILE_COUNT"
    printf 'include_vtp=%s\n' "$INCLUDE_VTP"
    printf 'limit_bytes=%s\n' "$LIMIT"
    printf 'inputs='
    printf '%s ' "$@"
    printf '\n'
    printf 'job_ids='
    if (( ${#JOB_IDS[@]} > 0 )); then
        printf '%s ' $(printf '%s\n' "${JOB_IDS[@]}" | sort -u)
    fi
    printf '\n--- FILES ---\n'
    tr '\0' '\n' < "$SORTED_NUL"
} > "$STAGE/$MANIFEST_NAME"

tar -cf "$STAGE/${TAG}_data.tar" -C "$ROOT" --null -T "$SORTED_NUL"
tar -rf "$STAGE/${TAG}_data.tar" -C "$STAGE" "$MANIFEST_NAME"
gzip -6 -c "$STAGE/${TAG}_data.tar" > "$INNER_PATH"
rm -f "$STAGE/${TAG}_data.tar"
gzip -t "$INNER_PATH"

INNER_SIZE=$(wc -c < "$INNER_PATH" | tr -d ' ')
mkdir -p "$OUT_DIR"

"$PY" - "$STAGE" "$OUT_DIR" "$TAG" "$INNER_NAME" "$LIMIT" <<'PY'
import hashlib, pathlib, sys, zipfile

stage = pathlib.Path(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])
tag = sys.argv[3]
inner_name = sys.argv[4]
limit = int(sys.argv[5])
inner_path = stage / inner_name

def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def write_store_zip(zip_path: pathlib.Path, members: list[tuple[pathlib.Path, str]]) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for src, arcname in members:
            zf.write(src, arcname=arcname)
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt member in {zip_path}: {bad}")

size = inner_path.stat().st_size
full_sha = sha256_file(inner_path)

if size <= limit:
    sums = stage / "SHA256SUMS.txt"
    sums.write_text(f"{full_sha}  {inner_name}\n", encoding="utf-8", newline="\n")
    outer = out_dir / f"{tag}_mail.zip"
    write_store_zip(outer, [(inner_path, inner_name), (sums, "SHA256SUMS.txt")])
    print(f"SINGLE_OUTER_ARCHIVE: {outer} ({outer.stat().st_size} B)")
    print(f"  contains: {inner_name} ({size} B, sha256={full_sha})")
    print(f"  contains: SHA256SUMS.txt")
    print("Send this ONE .zip by email WITHOUT unpacking on the work PC.")
else:
    parts: list[tuple[pathlib.Path, str, str, int]] = []
    with inner_path.open("rb") as src:
        idx = 1
        while True:
            chunk = src.read(limit)
            if not chunk:
                break
            pname = f"{inner_name}.part{idx:03d}"
            ppath = stage / pname
            ppath.write_bytes(chunk)
            psha = hashlib.sha256(chunk).hexdigest()
            parts.append((ppath, pname, psha, len(chunk)))
            idx += 1
    total = len(parts)
    print(f"MULTI_PART_ARCHIVES: {total} parts (inner total {size} B, full sha256={full_sha})")
    for i, (ppath, pname, psha, plen) in enumerate(parts, 1):
        sum_name = f"SHA256SUMS_{tag}_part{i:03d}.txt"
        sum_path = stage / sum_name
        sum_path.write_text(
            f"{psha}  {pname}\n"
            f"# full_archive_sha256 {full_sha}  {inner_name} ({total} parts, {size} bytes)\n",
            encoding="utf-8",
            newline="\n",
        )
        outer = out_dir / f"{tag}_mail_part{i:03d}_of_{total:03d}.zip"
        write_store_zip(outer, [(ppath, pname), (sum_path, sum_name)])
        print(f"  [{i:03d}/{total:03d}] {outer} ({outer.stat().st_size} B) -> {pname} + {sum_name}")
    print("Email each numbered .zip separately (do NOT send a standalone checksum file).")
PY

printf 'Packed %s files (inner tar.gz: %s bytes). Ready in: %s/\n' "$FILE_COUNT" "$INNER_SIZE" "transfer_${TAG}"
