#!/bin/bash
#SBATCH -J w3breath
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 72
#SBATCH -t 2-00:00:00
#SBATCH --array=0-1%3
#SBATCH -o %x-%A_%a.out
# Wave 3C (P1, Gap G8): Unsteady URANS breathing check (2.0 s ~ 18 periods of T~0.11 s)
# at alpha = 0 & 15 deg (Nosarev 1976 Sh = VT/D0 ~ 1.17-1.22).
# Submit from cluster repo root:
#   sbatch cluster/wave3c_urans_breathing.slurm
set -euo pipefail
B=${SLURM_SUBMIT_DIR:?Submit from project root}
test -f "$B/coupled/cs.py"
test -f "$B/cluster/round_aero_matrix.py"
module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
[[ -x "$P" ]] || P=python3
export OMP_NUM_THREADS=1
RUN_ROOT="$B/run/round_aero/wave3c_${SLURM_ARRAY_JOB_ID:?}"
mkdir -p "$RUN_ROOT"
exec "$P" -B -u "$B/cluster/round_aero_matrix.py" \
    --wave wave3c --task "${SLURM_ARRAY_TASK_ID:?}" \
    --repo "$B" --run-root "$RUN_ROOT" --python "$P"
