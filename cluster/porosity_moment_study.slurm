#!/bin/bash
#SBATCH -J por_mz
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 72
#SBATCH --array=0-35%3
#SBATCH -t 2-00:00:00
#SBATCH --signal=B:TERM@300
#SBATCH -o %x-%A_%a.out
#
# Launch the ENTIRE 36-task porosity x angle-of-attack sweep with ONE `sbatch` command.
# Strictly capped at <= 3 nodes x 72 cores (216 cores max); each task gets up to 48 h.
# The final finishing task automatically aggregates porosity_moment_summary.{csv,json,md}
# and builds mail-ready archive(s) (<= 32 MB each) in transfer_porosity_<JOBID>/.
#
# Works WITHOUT `chmod +x` and WITHOUT `git pull` (after unpacking branch ZIP on cluster).
#
# Usage from repository root:
#   sbatch cluster/porosity_moment_study.slurm
#   sbatch cluster/porosity_moment_study.slurm /path/to/run/nos6wall/8928
#
# Optional env overrides:
#   NOS6_PYTHON=/home/016/apps/dashboard/anaconda3/bin/python
#   NOS6_OPENFOAM_MODULE=openfoam/2212
#   NOS6_REF_8928=/path/to/run/nos6wall/8928
#   POROSITY_MESH_FACTOR=1.25
#   POROSITY_ITERS=2400   (must be a positive multiple of 200 = lcm(8,25) for run_guard)
#   POROSITY_RELAX=0.5
#   POROSITY_NON_ORTHO=2
#   POROSITY_FABRIC_RELAX=0.1
#   PACK_INCLUDE_VTP=0   (set 1 to also pack surfacePressure/{master,slave}.vtp)
set -euo pipefail
B=${NOS6_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}
test -f "$B/coupled/cs.py"
test -f "$B/coupled/porosity_moment_study.py"

if ! command -v simpleFoam >/dev/null 2>&1; then
    if ! declare -F module >/dev/null 2>&1 && [[ -r /etc/profile.d/modules.sh ]]; then
        # shellcheck disable=SC1091
        source /etc/profile.d/modules.sh
    fi
    if declare -F module >/dev/null 2>&1; then
        module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
    fi
fi

P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
[[ -x "$P" ]] || P=python3
export OMP_NUM_THREADS=1
export NOS6_PYTHON="$P"
export NOS6_DIAG_PYTHON="$P"

EXTRA=()
if [[ -n "${1:-}" ]]; then
    EXTRA+=(--ref-8928 "$1")
fi

exec "$P" -B -u "$B/coupled/porosity_moment_study.py" \
    --repo "$B" \
    --python "$P" \
    --iters "${POROSITY_ITERS:-2400}" \
    ${EXTRA[@]+"${EXTRA[@]}"}
