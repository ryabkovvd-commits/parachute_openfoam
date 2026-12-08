#!/bin/bash
#SBATCH -J w2aero
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 36
#SBATCH -t 2-00:00:00
#SBATCH --array=0-19%4
#SBATCH -o %x-%A_%a.out
# Wave 2 (P0, Gaps G3 & G4): 20 coupled cases on m1.25 (~981k cells, 12 passes):
#   0..9  : Wave 2A — intermediate angles 10 & 20 deg (neutral, front6 2/4%, rear6 2/4%)
#   10..19: Wave 2B — lateral sector left6 (lines 5..10, phi~+97.5 deg) at 0,15,30,35,40 deg (2/4%)
# Tip: run 2A first with `sbatch --array=0-9%4 cluster/wave2_6dof_aero_matrix.slurm`
#      or 2B with       `sbatch --array=10-19%4 cluster/wave2_6dof_aero_matrix.slurm`
set -euo pipefail
B=${SLURM_SUBMIT_DIR:?Submit from project root}
test -f "$B/coupled/cs.py"
test -f "$B/cluster/round_aero_matrix.py"
module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
[[ -x "$P" ]] || P=python3
export OMP_NUM_THREADS=1
RUN_ROOT="$B/run/round_aero/wave2_${SLURM_ARRAY_JOB_ID:?}"
mkdir -p "$RUN_ROOT"
exec "$P" -B -u "$B/cluster/round_aero_matrix.py" \
    --wave wave2 --task "${SLURM_ARRAY_TASK_ID:?}" \
    --repo "$B" --run-root "$RUN_ROOT" --python "$P"
