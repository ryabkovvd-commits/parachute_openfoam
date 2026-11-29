#!/bin/bash
#SBATCH -J articledata
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 1:00:00
#SBATCH -o %x-%j.out
# sbatch cluster/article_collect.slurm run/nos6wall/8928 [run/fixed_urans/JOBID]
set -euo pipefail
B=${SLURM_SUBMIT_DIR:?Submit from project root}
P=${NOS6_DIAG_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
test "$#" -gt 0
module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
export OMP_NUM_THREADS=1
BUILD="$B/run/article_tools/${SLURM_JOB_ID:?}"
mkdir -p "$BUILD/Make" "$BUILD/bin"
cp "$B/tools/articleMeshStats/articleMeshStats.C" "$BUILD/"
cp "$B/tools/articleMeshStats/Make/files" "$B/tools/articleMeshStats/Make/options" "$BUILD/Make/"
export FOAM_USER_APPBIN="$BUILD/bin"
export TMPDIR="$BUILD/tmp"
mkdir -p "$TMPDIR"
wmake "$BUILD" > "$BUILD/build_articleMeshStats.log" 2>&1
"$P" "$B/coupled/article_data.py" collect "$@" --output "$B/run/article_transfer/${SLURM_JOB_ID:?}" --part-mib 30 --cuts --stats-exe "$FOAM_USER_APPBIN/nos6ArticleMeshStats"
"$P" "$B/coupled/article_data.py" mail "$B/run/article_transfer/${SLURM_JOB_ID:?}"
