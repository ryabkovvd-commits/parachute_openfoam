#!/bin/bash
# Pack completed round_aero / fixed_urans results into mail-ready outer ZIP file(s)
# per project transfer rules (<= 32 MB per outer ZIP; each ZIP holds inner archive/part
# plus its own SHA256SUMS file; do NOT unpack on the work PC, email as single attachment).
# Usage (from cluster repo root):
#   bash cluster/pack_round_aero_results.sh run/round_aero/wave2_9301 [tag]
#   bash cluster/pack_round_aero_results.sh run/fixed_urans/9300 urans_9300
set -euo pipefail

SRC_DIR=${1:?Usage: bash pack_round_aero_results.sh RUN_DIR [TAG]}
[[ -d "$SRC_DIR" ]] || { echo "Directory not found: $SRC_DIR" >&2; exit 2; }
SRC_DIR=${SRC_DIR%/}
TAG=${2:-$(basename "$SRC_DIR")}
LIMIT_BYTES=32000000
PART_BYTES=31000000
P=${NOS6_PYTHON:-python3}

OUT_DIR="transfer_${TAG}"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR/stage"
INNER_TAR="$OUT_DIR/stage/round_aero_${TAG}.tar.gz"

# Collect compact diagnostics, histories, logs, force series, shapes, and Slurm stdout (no heavy 3D fields)
{
    find "$SRC_DIR" -type f \( \
        -name '*.json' -o -name '*.csv' -o -name '*.txt' -o -name '*.НЕСОШЁЛСЯ' \
        -o -name '*.failed' -o -name '*.fixed' -o -name 'driver.log' \
        -o -name 'log.*' -o -name 'input_shape.npy' -o -name 'nos6_held_shape.npy' \
        -o -path '*/postProcessing/forces/*' -o -path '*/postProcessing/force*/*' \
        -o -path '*/system/fvSolution' -o -path '*/system/fvSchemes' -o -path '*/system/controlDict' \
    \) -print0
    JOB_NUM=$(printf '%s' "$TAG" | grep -oE '[0-9]{4,}$' || true)
    if [[ -n "$JOB_NUM" ]]; then
        find . -maxdepth 1 -type f -name "*-${JOB_NUM}*.out" -print0
    fi
} | sort -zu > "$OUT_DIR/stage/files.nul"

[[ -s "$OUT_DIR/stage/files.nul" ]] || { echo "No compact result files found under $SRC_DIR" >&2; exit 1; }

tar -czf "$INNER_TAR" --null -T "$OUT_DIR/stage/files.nul"
gzip -t "$INNER_TAR"
SIZE=$(wc -c < "$INNER_TAR")

"$P" - "$INNER_TAR" "$OUT_DIR" "$TAG" "$LIMIT_BYTES" "$PART_BYTES" "$SIZE" <<'PY'
import hashlib, os, sys, zipfile
from pathlib import Path

inner = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
tag = sys.argv[3]
limit = int(sys.argv[4])
part_size = int(sys.argv[5])
size = int(sys.argv[6])

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

if size <= limit:
    sums = out_dir / "stage" / "SHA256SUMS.txt"
    sums.write_text(f"{sha256(inner)}  {inner.name}\n", encoding="utf-8")
    outer = out_dir / f"round_aero_{tag}_mail.zip"
    with zipfile.ZipFile(outer, "w", compression=zipfile.ZIP_STORED) as z:
        z.write(inner, inner.name)
        z.write(sums, sums.name)
    print(f"READY (single email attachment, do NOT unpack on work PC): {outer} ({outer.stat().st_size/1e6:.2f} MB)")
else:
    data_f = inner.open("rb")
    idx = 0
    while True:
        chunk = data_f.read(part_size)
        if not chunk:
            break
        part_name = f"{inner.name}.part{idx:03d}"
        part_path = out_dir / "stage" / part_name
        part_path.write_bytes(chunk)
        sum_name = f"SHA256SUMS_part{idx:03d}.txt"
        sum_path = out_dir / "stage" / sum_name
        sum_path.write_text(f"{sha256(part_path)}  {part_name}\n", encoding="utf-8")
        outer = out_dir / f"round_aero_{tag}_mail_part{idx:03d}.zip"
        with zipfile.ZipFile(outer, "w", compression=zipfile.ZIP_STORED) as z:
            z.write(part_path, part_name)
            z.write(sum_path, sum_name)
        print(f"READY part {idx:03d}: {outer} ({outer.stat().st_size/1e6:.2f} MB)")
        idx += 1
    data_f.close()
PY

rm -rf "$OUT_DIR/stage"
ls -lh "$OUT_DIR"/*.zip
