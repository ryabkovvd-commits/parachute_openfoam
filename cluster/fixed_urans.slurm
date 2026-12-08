#!/bin/bash
#SBATCH -J fixedurans
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 36
#SBATCH -t 1-00:00:00
#SBATCH --array=0-2
#SBATCH -o %x-%A_%a.out
# Run from the project root:
# sbatch cluster/fixed_urans.slurm run/fixed_cfd_continue/9121
# Fixed source mesh/form, no structural motion; physical time is reset to zero.
set -euo pipefail
B=${SLURM_SUBMIT_DIR:?Submit from project root}
REFERENCE=$(realpath "${1:?Supply the completed fixed-CFD reference directory}")
P=${NOS6_DIAG_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
TASK=${SLURM_ARRAY_TASK_ID:?Submit as array}
[[ "$TASK" =~ ^[0-2]$ ]] || { echo 'Expected task 0, 1 or 2' >&2; exit 2; }
NAMES=(dt_coarse dt_fine dt_fine_outer4)
DT=(0.002 0.001 0.001)
CO=(0.5 0.25 0.25)
OUTER=(2 2 4)
W="$B/run/fixed_urans/${SLURM_ARRAY_JOB_ID:?}/${NAMES[$TASK]}"
HELPER="$B/coupled/fixed_urans.py"
test -x "$P"
test -f "$HELPER"
module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
export OMP_NUM_THREADS=1
"$P" "$HELPER" prepare "$REFERENCE" "$W" --duration 2 --average-start 1 --max-dt "${DT[$TASK]}" --max-co "${CO[$TASK]}" --outer "${OUTER[$TASK]}" --cores "$SLURM_NTASKS"
cd "$W"
ret=0
decomposePar -force > log.decomposePar 2>&1 || ret=$?
if (( ret == 0 )); then mpirun -np "$SLURM_NTASKS" pimpleFoam -parallel > log.pimpleFoam 2>&1 || ret=$?; fi
if (( ret == 0 )); then reconstructPar -latestTime > log.reconstructPar 2>&1 || ret=$?; fi
"$P" "$HELPER" audit "$W" --status "$ret"
