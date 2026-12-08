#!/usr/bin/env bash
# Submit the 8-variant fixed-shape grid / non-ortho / L_t array and schedule summary collection.
# Usage from repository root:
#   bash cluster/submit_article_grid_lt.sh run/nos6wall/8928/a30 [4000] [default|gauss]
set -euo pipefail

B=$(pwd -P)
SOURCE_ARG=${1:?Usage: bash cluster/submit_article_grid_lt.sh <CASE_DIR> [ITERS=4000] [default|gauss]}
SOURCE=$(realpath "$SOURCE_ARG")
ITERS=${2:-${NOS6_CFD_ITERS:-4000}}
PGRAD=${3:-${NOS6_PGRAD:-default}}
P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
ARRAY_SPEC=${NOS6_ARRAY_SPEC:-0-7}

test -x "$P" || { echo "Python not executable: $P (override with NOS6_PYTHON)" >&2; exit 2; }
test -f "$B/coupled/article_validation.py" || { echo "Run from repository root" >&2; exit 2; }
test -f "$SOURCE/out/nos6_held.json" || { echo "Missing source history: $SOURCE/out/nos6_held.json" >&2; exit 2; }

# Dry-run plan check on task 0 before touching the queue.
"$P" "$B/coupled/article_validation.py" grid-lt "$SOURCE" 0 "$B/tmp_plan_unused" \
    --iterations "$ITERS" --pressure-gradient "$PGRAD" --plan-only > /dev/null

J=$(sbatch --parsable --array="$ARRAY_SPEC" \
    "$B/cluster/article_grid_lt_study.slurm" "$SOURCE" "$ITERS" "$PGRAD")
J=${J%%;*}
[[ "$J" =~ ^[0-9]+$ ]] || { echo "Unexpected job ID: $J" >&2; exit 2; }

TAG=$(basename "$SOURCE")
ROOT="$B/run/article_grid_lt/${J}_${TAG}"
C=$(sbatch --parsable --dependency="afterany:$J" \
    -J "collect_grid_${TAG}" -p compute1 -N 1 -n 1 -t 00:30:00 -o "%x-%j.out" \
    --wrap="\"$P\" \"$B/coupled/article_validation.py\" collect-grid-lt \"$ROOT\"")
C=${C%%;*}

printf 'Grid/L_t array job : %s (array=%s)\n' "$J" "$ARRAY_SPEC"
printf 'Collect job        : %s (afterany:%s)\n' "$C" "$J"
printf 'Output root        : %s\n' "$ROOT"
printf 'Pack after finish  : bash cluster/pack_article_validation.sh grid_%s_%s "%s"\n' "$TAG" "$J" "run/article_grid_lt/${J}_${TAG}"
