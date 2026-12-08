#!/bin/bash
#SBATCH -J w1trim
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 72
#SBATCH -t 2-00:00:00
#SBATCH --array=0-5%3
#SBATCH -o %x-%A_%a.out
# Wave 1B (P0, Gap G1): 6 trim-bracket points at 45 & 50 deg (neutral, front6 2%, rear6 2%)
# on m1.5 (~1.69M cells) with --robust (nNonOrthogonalCorrectors=1) and pre-CFD mesh gate.
# Task 4 (50 deg front6 2%) enables --self-contact=0.0001 --attitude=inner (requires SciPy).
# Submit from cluster repo root:
#   sbatch cluster/wave1_trim_points.slurm
set -euo pipefail
B=${SLURM_SUBMIT_DIR:?Submit from project root}
test -f "$B/coupled/cs.py"
test -f "$B/cluster/round_aero_matrix.py"
module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
[[ -x "$P" ]] || P=python3
export OMP_NUM_THREADS=1
RUN_ROOT="$B/run/round_aero/wave1b_${SLURM_ARRAY_JOB_ID:?}"
mkdir -p "$RUN_ROOT"
exec "$P" -B -u "$B/cluster/round_aero_matrix.py" \
    --wave wave1b --task "${SLURM_ARRAY_TASK_ID:?}" \
    --repo "$B" --run-root "$RUN_ROOT" --python "$P"
