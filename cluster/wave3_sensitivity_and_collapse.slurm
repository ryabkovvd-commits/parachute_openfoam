#!/bin/bash
#SBATCH -J w3sens
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 72
#SBATCH -t 2-00:00:00
#SBATCH --array=0-9%3
#SBATCH -o %x-%A_%a.out
# Wave 3 (P1, Gaps G5, G6, G7):
#   0..3: inlet turbulence nu_t/nu ~ 100 at 30 & 40 deg (m1.25)
#   4..5: low-speed V=15 m/s deformation check at 30 & 40 deg (m1.25)
#   6..9: collapse boundary 52 & 55 deg (neutral, rear6 2%) with self-contact (m1.5, SciPy req.)
# Submit from cluster repo root:
#   sbatch cluster/wave3_sensitivity_and_collapse.slurm
set -euo pipefail
B=${SLURM_SUBMIT_DIR:?Submit from project root}
test -f "$B/coupled/cs.py"
test -f "$B/cluster/round_aero_matrix.py"
module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
[[ -x "$P" ]] || P=python3
export OMP_NUM_THREADS=1
RUN_ROOT="$B/run/round_aero/wave3_${SLURM_ARRAY_JOB_ID:?}"
mkdir -p "$RUN_ROOT"
exec "$P" -B -u "$B/cluster/round_aero_matrix.py" \
    --wave wave3 --task "${SLURM_ARRAY_TASK_ID:?}" \
    --repo "$B" --run-root "$RUN_ROOT" --python "$P"
