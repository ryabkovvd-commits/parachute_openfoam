#!/bin/bash
#SBATCH -J art_grid_lt
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 36
#SBATCH -t 2-00:00:00
#SBATCH --array=0-7
#SBATCH -o %x-%A_%a.out
# Fixed-shape 8-variant control matrix:
#   0: m1.00_base   1: m1.25_base   2: m1.50_base   3: m1.75_base
#   4: m1.50_r05    5: m1.50_r05_no2
#   6: m1.50_r05_no2_lt100 (L_t=0.0073 m, nu_t/nu~100)
#   7: m1.50_r05_no2_lt10  (L_t=0.00073 m, nu_t/nu~10)
# Usage from repository root:
#   sbatch cluster/article_grid_lt_study.slurm run/nos6wall/8928/a30 [4000] [default|gauss]
# Or with automatic summary collection:
#   bash cluster/submit_article_grid_lt.sh run/nos6wall/8928/a30 [4000]
set -euo pipefail

B=${SLURM_SUBMIT_DIR:?Submit from repository root}
SOURCE=$(realpath "${1:?Supply a saved angle case dir, e.g. run/nos6wall/8928/a30}")
ITERS=${2:-${NOS6_CFD_ITERS:-4000}}
PGRAD=${3:-${NOS6_PGRAD:-default}}
P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
TASK=${SLURM_ARRAY_TASK_ID:?Submit as Slurm array 0-7}

[[ "$TASK" =~ ^[0-7]$ ]] || { echo "Expected SLURM_ARRAY_TASK_ID in 0..7, got $TASK" >&2; exit 2; }
NAMES=(
    m1.00_base
    m1.25_base
    m1.50_base
    m1.75_base
    m1.50_r05
    m1.50_r05_no2
    m1.50_r05_no2_lt100
    m1.50_r05_no2_lt10
)
TAG=$(basename "$SOURCE")
ROOT="$B/run/article_grid_lt/${SLURM_ARRAY_JOB_ID:?}_${TAG}"
W="$ROOT/${TASK}_${NAMES[$TASK]}"

test -x "$P"
test -f "$B/coupled/article_validation.py"
test -f "$B/coupled/validation_flags.py"
test -d "$SOURCE/out"

module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
export OMP_NUM_THREADS=1

mkdir -p "$ROOT"
echo "Task $TASK (${NAMES[$TASK]}) | source=$SOURCE | iters=$ITERS | grad(p)=$PGRAD | out=$W"
"$P" "$B/coupled/article_validation.py" grid-lt "$SOURCE" "$TASK" "$W" \
    --iterations "$ITERS" --pressure-gradient "$PGRAD"
