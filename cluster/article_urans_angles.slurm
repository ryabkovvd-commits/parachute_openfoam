#!/bin/bash
#SBATCH -J art_urans
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 36
#SBATCH -t 2-00:00:00
#SBATCH --array=0-2
#SBATCH -o %x-%A_%a.out
# Fixed-shape URANS (pimpleFoam) for saved angle cases (e.g. run/nos6wall/8928).
# Default angles: "15 45 50" (override with NOS6_URANS_ANGLES="0 15 45 50" and --array=0-3).
# Note: for 49 deg restart from 9121/2000, use the existing cluster/fixed_urans.slurm.
#
# Usage from repository root:
#   sbatch cluster/article_urans_angles.slurm run/nos6wall/8928
# Optional environment overrides:
#   NOS6_URANS_ANGLES="15 45 50"   NOS6_URANS_MESH=1.5       NOS6_URANS_NON_ORTHO=2
#   NOS6_URANS_LT=1.24             NOS6_URANS_WARMUP=1000    NOS6_URANS_WARMUP_RELAX=0.5
#   NOS6_URANS_DURATION=2.0        NOS6_URANS_AVG_START=1.0  NOS6_URANS_MAX_DT=0.002
#   NOS6_URANS_MAX_CO=0.5          NOS6_URANS_OUTER=2        NOS6_PGRAD=default
set -euo pipefail

B=${SLURM_SUBMIT_DIR:?Submit from repository root}
SERIES=$(realpath "${1:?Supply series directory containing aXX folders, e.g. run/nos6wall/8928}")
P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
TASK=${SLURM_ARRAY_TASK_ID:?Submit as Slurm array}

read -r -a ANGLES <<< "${NOS6_URANS_ANGLES:-15 45 50}"
if (( TASK < 0 || TASK >= ${#ANGLES[@]} )); then
    echo "SLURM_ARRAY_TASK_ID=$TASK out of range for ANGLES=(${ANGLES[*]})" >&2
    exit 2
fi

A=${ANGLES[$TASK]}
ATAG=$(printf 'a%02d' "$A")
SOURCE="$SERIES/$ATAG"
MESH_F=${NOS6_URANS_MESH:-1.5}
NON_ORTHO=${NOS6_URANS_NON_ORTHO:-2}
LT=${NOS6_URANS_LT:-1.24}
WARMUP=${NOS6_URANS_WARMUP:-1000}
WARMUP_RELAX=${NOS6_URANS_WARMUP_RELAX:-0.5}
DURATION=${NOS6_URANS_DURATION:-2.0}
AVG_START=${NOS6_URANS_AVG_START:-1.0}
MAX_DT=${NOS6_URANS_MAX_DT:-0.002}
MAX_CO=${NOS6_URANS_MAX_CO:-0.5}
OUTER=${NOS6_URANS_OUTER:-2}
PGRAD=${NOS6_PGRAD:-default}

W="$B/run/article_urans/${SLURM_ARRAY_JOB_ID:?}/${ATAG}_m${MESH_F}"
HELPER="$B/coupled/article_validation.py"

test -x "$P"
test -f "$HELPER"
test -f "$SOURCE/out/nos6_held.json"

module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
export OMP_NUM_THREADS=1

"$P" "$HELPER" urans-prepare "$SOURCE" "$W" \
    --mesh "$MESH_F" --duration "$DURATION" --average-start "$AVG_START" \
    --max-dt "$MAX_DT" --max-co "$MAX_CO" --outer "$OUTER" \
    --non-ortho "$NON_ORTHO" --warmup "$WARMUP" --warmup-relax "$WARMUP_RELAX" \
    --turbulence-length "$LT" --cores "$SLURM_NTASKS" --pressure-gradient "$PGRAD"

cd "$W"
ret=0
blockMesh > log.blockMesh 2>&1 || ret=$?
if (( ret == 0 )); then
    snappyHexMesh -overwrite > log.snappyHexMesh 2>&1 || ret=$?
fi
if (( ret == 0 )); then
    cp constant/polyMesh/boundary boundary.beforeSplit
    splitMeshRegions -largestOnly -overwrite > log.split 2>&1 || ret=$?
fi
if (( ret == 0 )); then
    cp constant/polyMesh/boundary boundary.afterSplit
    checkMesh -allTopology -allGeometry > log.checkMesh 2>&1 || true
    "$P" "$HELPER" urans-check-mesh constant/polyMesh/boundary > log.baffleCheck 2>&1 || ret=$?
fi

if (( ret == 0 && WARMUP > 0 )); then
    decomposePar -force > log.decomposeWarmup 2>&1 || ret=$?
    if (( ret == 0 )); then
        mpirun -np "$SLURM_NTASKS" simpleFoam -parallel > log.simpleFoam.warmup 2>&1 || ret=$?
    fi
    if (( ret == 0 )); then
        reconstructPar -latestTime > log.reconstructWarmup 2>&1 || ret=$?
    fi
    rm -rf processor*
    if (( ret == 0 )); then
        "$P" "$HELPER" urans-activate "$W" --warmup-time "$WARMUP" || ret=$?
    fi
elif (( ret == 0 )); then
    "$P" "$HELPER" urans-activate "$W" || ret=$?
fi

if (( ret == 0 )); then
    decomposePar -force > log.decomposePar 2>&1 || ret=$?
fi
if (( ret == 0 )); then
    mpirun -np "$SLURM_NTASKS" pimpleFoam -parallel > log.pimpleFoam 2>&1 || ret=$?
fi
if (( ret == 0 )); then
    reconstructPar -latestTime > log.reconstructPar 2>&1 || ret=$?
fi
rm -rf processor*

"$P" "$HELPER" urans-audit "$W" --status "$ret"
