#!/bin/bash
#SBATCH -J figmesh
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:30:00
#SBATCH -o %x-%j.out
# Usage: sbatch cluster/figure_mesh_export.slurm RELATIVE_RUN_DIRECTORY [TIME]
# Existing geometry only: no CFD, no meshing, no writes to the source case.
set -euo pipefail
B=${SLURM_SUBMIT_DIR:?Submit from project root}
SOURCE=${1:?Supply the run directory containing case/ and fields/}
P=${NOS6_DIAG_PYTHON:-python3}
module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
export OMP_NUM_THREADS=1
"$P" -u "$B/coupled/figure_mesh_export.py" "$SOURCE" \
    --time "${2:-2000}" \
    --output "$B/run/figure_mesh/${SLURM_JOB_ID:?}" --mail-mib 35
