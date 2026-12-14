#!/bin/bash
#SBATCH -J art_fup
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 72
#SBATCH --array=0-33%3
#SBATCH -t 2-00:00:00
#SBATCH --signal=B:TERM@300
#SBATCH -o %x-%A_%a.out

# Single-sbatch launch for ALL 34 article follow-up tasks:
#   Tasks  0..3  : 4 flight-dynamics & control blocks (72-core Python each)
#   Tasks  4..33 : 30 remaining OpenFOAM 2212 CFD/FSI cases (--mesh-gate=topology)
# Strictly <= 3 nodes x 72 cores = 216 cores simultaneously.
# Automatic mail-ready archiving (<= 32 MB .zip + SHA256SUMS*.txt) runs on the
# last task to complete (with POSIX mkdir lock, squeue fallback & SIGTERM trap).
#
# Usage:
#   sbatch cluster/article_followup_all.slurm

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"

if ! command -v simpleFoam >/dev/null 2>&1; then
    if ! type module >/dev/null 2>&1; then
        [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
    fi
    if type module >/dev/null 2>&1; then
        module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
    fi
fi

P="${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}"
[ -x "$P" ] || P="$(command -v python3)"
export NOS6_PYTHON="$P"
export NOS6_DIAG_PYTHON="$P"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

exec "$P" -B -u "$REPO/cluster/article_followup_runner.py" \
    --repo "$REPO" \
    --task "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}" \
    --job-id "${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}" \
    --cores "${SLURM_NTASKS:-72}" \
    --expected-tasks "${SLURM_ARRAY_TASK_COUNT:-34}" \
    --python "$P"
