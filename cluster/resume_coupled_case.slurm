#!/bin/bash
#SBATCH -J resume_a49
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 72
#SBATCH -t 4-00:00:00
#SBATCH --signal=B:TERM@300
#SBATCH -o %x-%j.out
#
# Resume an interrupted coupled case (default: run/validation_all/9296/06_refine_45_50/a49)
# using exact flags read from out/nos6_held_config.json, then build a mail-ready <= 32 MB
# outer .zip archive (+ SHA256SUMS inside).
#
# Usage from repository root:
#   sbatch --dependency=afterany:9296_47 cluster/resume_coupled_case.slurm
#   sbatch cluster/resume_coupled_case.slurm [CASE_DIR] [TARGET_PASSES=12] [TAG]
#
# Optional env:
#   NOS6_PYTHON=/home/016/apps/dashboard/anaconda3/bin/python
#   NOS6_OPENFOAM_MODULE=openfoam/2212
#   PACK_INCLUDE_VTP=1   (set 0 to omit surfacePressure/*.vtp)
set -euo pipefail

B=${SLURM_SUBMIT_DIR:-$(pwd -P)}
if [[ ! -f "$B/cluster/resume_coupled_case.py" ]]; then
    for cand in \
        "$B/parachute_openfoam-round-aero-20261209" \
        "$B"/parachute_openfoam* \
        "${HOME:-}/parachute_openfoam-round-aero-20261209" \
        "${HOME:-}"/parachute_openfoam*; do
        if [[ -f "$cand/cluster/resume_coupled_case.py" ]]; then
            B="$cand"
            break
        fi
    done
fi
test -f "$B/cluster/resume_coupled_case.py" || {
    echo "Cannot locate cluster/resume_coupled_case.py from $B" >&2
    exit 2
}

if command -v simpleFoam >/dev/null 2>&1; then
    module() { :; }
elif ! command -v module >/dev/null 2>&1 && [[ -f /etc/profile.d/modules.sh ]]; then
    # shellcheck disable=SC1091
    source /etc/profile.d/modules.sh
fi
module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"

P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
[[ -x "$P" ]] || P=python3
export OMP_NUM_THREADS=1
export NOS6_PYTHON="$P"
export NOS6_DIAG_PYTHON="$P"

CASE_DIR=${1:-run/validation_all/9296/06_refine_45_50/a49}
PASSES=${2:-12}
TAG=${3:-}

EXTRA=(--repo "$B" --case "$CASE_DIR" --passes "$PASSES" --python "$P")
if [[ -n "$TAG" ]]; then
    EXTRA+=(--tag "$TAG")
fi

exec "$P" -B -u "$B/cluster/resume_coupled_case.py" ${EXTRA[@]+"${EXTRA[@]}"}
