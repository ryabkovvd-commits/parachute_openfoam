#!/bin/bash
#SBATCH -J raero_full
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 72
#SBATCH --array=0-53%3
#SBATCH -t 2-00:00:00
#SBATCH --signal=B:TERM@300
#SBATCH -o %x-%A_%a.out
#
# Launch the ENTIRE deduplicated campaign (article validation aed8c78 + unique 6-DOF
# waves, 54 tasks total) with ONE `sbatch` command.
# Strictly capped at <= 3 nodes x 72 cores (216 cores max); each task gets up to 48 h.
# The final finishing task automatically runs `collect-grid-lt` and builds mail-ready
# archive(s) (<= 32 MB each) in transfer_round_aero_full_<JOBID>/.
#
# Usage from repository root:
#   sbatch cluster/round_aero_full_article.slurm
#   sbatch cluster/round_aero_full_article.slurm /path/to/9121 /path/to/8928
#
# Optional env:
#   NOS6_PYTHON=/home/016/apps/dashboard/anaconda3/bin/python
#   NOS6_OPENFOAM_MODULE=openfoam/2212
#   NOS6_REF_9121=run/fixed_cfd_continue/9121
#   NOS6_REF_8928=run/nos6wall/8928
#   PACK_INCLUDE_VTP=0   (set 1 to include surfacePressure/{master,slave}.vtp)
set -euo pipefail
B=${SLURM_SUBMIT_DIR:?Submit from repository root}
test -f "$B/coupled/cs.py"
test -f "$B/cluster/round_aero_runner.py"
module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
[[ -x "$P" ]] || P=python3
export OMP_NUM_THREADS=1
export NOS6_PYTHON="$P"
export NOS6_DIAG_PYTHON="$P"

EXTRA=()
if [[ -n "${1:-}" ]]; then
    EXTRA+=(--ref-9121 "$1")
fi
if [[ -n "${2:-}" ]]; then
    EXTRA+=(--ref-8928 "$2")
fi
exec "$P" -B -u "$B/cluster/round_aero_runner.py" --suite full --repo "$B" --python "$P" ${EXTRA[@]+"${EXTRA[@]}"}
