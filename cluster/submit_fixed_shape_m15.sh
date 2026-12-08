#!/usr/bin/env bash
# Wrapper to launch the existing 21-state frozen-vs-deformed study at mesh factor 1.5
# (factors 1.5 and 1.75 passed the unpaired-face retest in job 9115, whereas 1.25 dropped faces on a47/a50).
# Does NOT modify fixed_shape_study.py or submit_fixed_shape_study.sh.
#
# Usage from repository root:
#   bash cluster/submit_fixed_shape_m15.sh [run/nos6wall/8928] [TAG]
set -euo pipefail

B=$(pwd -P)
SOURCE=${1:-run/nos6wall/8928}
TAG=${2:-8928_m15_$(date +%Y%m%d_%H%M%S)}

export NOS6_PYTHON=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
export NOS6_MESH=${NOS6_MESH:-1.5}
export NOS6_CFD_ITERS=${NOS6_CFD_ITERS:-2000}
export NOS6_MAX_PARALLEL=${NOS6_MAX_PARALLEL:-4}

test -x "$NOS6_PYTHON" || { echo "Python not executable: $NOS6_PYTHON" >&2; exit 2; }
test -f "$B/cluster/submit_fixed_shape_study.sh" || { echo "Run from repository root" >&2; exit 2; }

missing=0
for a in 00 05 10 15 20 25 30 35 40 45 50; do
    if [[ ! -f "$SOURCE/a${a}/out/nos6_held.json" ]]; then
        echo "Missing required source case: $SOURCE/a${a}/out/nos6_held.json" >&2
        missing=1
    fi
done
(( missing == 0 )) || exit 2

printf 'Submitting 21-state fixed_shape_study: source=%s mesh=%s iters=%s max_parallel=%s tag=%s\n' \
    "$SOURCE" "$NOS6_MESH" "$NOS6_CFD_ITERS" "$NOS6_MAX_PARALLEL" "$TAG"
exec bash "$B/cluster/submit_fixed_shape_study.sh" "$SOURCE" "$TAG"
