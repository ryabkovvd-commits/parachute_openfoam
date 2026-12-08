#!/bin/bash
#SBATCH -J w1urans
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 72
#SBATCH -t 1-00:00:00
#SBATCH --array=0-3%3
#SBATCH -o %x-%A_%a.out
# Wave 1A (P0, Gap G2): Fixed-mesh URANS control on 9121 (alpha = 49 deg),
# adding task 3 with nNonOrthogonalCorrectors=1 (mesh max non-orth ~64.4-64.9 deg).
# Submit from cluster repo root:
#   sbatch cluster/wave1_urans_nonorth.slurm run/fixed_cfd_continue/9121
set -euo pipefail
B=${SLURM_SUBMIT_DIR:?Submit from project root}
REFERENCE=$(realpath "${1:?Supply completed fixed-CFD reference directory (e.g. run/fixed_cfd_continue/9121)}")
P=${NOS6_DIAG_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
[[ -x "$P" ]] || P=python3
TASK=${SLURM_ARRAY_TASK_ID:?Submit as array}
[[ "$TASK" =~ ^[0-3]$ ]] || { echo 'Expected task 0..3' >&2; exit 2; }

NAMES=(dt_coarse dt_fine dt_fine_outer4 dt_fine_nonorth1)
DT=(0.002 0.001 0.001 0.001)
CO=(0.5 0.25 0.25 0.25)
OUTER=(2 2 4 2)
NONORTH=(0 0 0 1)

W="$B/run/fixed_urans/${SLURM_ARRAY_JOB_ID:?}/${NAMES[$TASK]}"
HELPER="$B/coupled/fixed_urans.py"
PATCHER="$B/cluster/patch_fixed_urans_nonorth.py"
test -f "$HELPER"
module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
export OMP_NUM_THREADS=1

"$P" "$HELPER" prepare "$REFERENCE" "$W" \
    --duration 2 --average-start 1 \
    --max-dt "${DT[$TASK]}" --max-co "${CO[$TASK]}" \
    --outer "${OUTER[$TASK]}" --cores "$SLURM_NTASKS"

if (( NONORTH[TASK] > 0 )); then
    test -f "$PATCHER"
    "$P" "$PATCHER" "$W" "${NONORTH[$TASK]}"
fi

cd "$W"
ret=0
decomposePar -force > log.decomposePar 2>&1 || ret=$?
if (( ret == 0 )); then mpirun -np "$SLURM_NTASKS" pimpleFoam -parallel > log.pimpleFoam 2>&1 || ret=$?; fi
if (( ret == 0 )); then reconstructPar -latestTime > log.reconstructPar 2>&1 || ret=$?; fi
"$P" "$HELPER" audit "$W" --status "$ret"
