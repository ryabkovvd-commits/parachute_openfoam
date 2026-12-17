#!/bin/bash
#SBATCH -J por_ufsi
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 72
#SBATCH --array=0-7%3
#SBATCH -t 2-00:00:00
#SBATCH --signal=B:TERM@300
#SBATCH -o %x-%A_%a.out
#
# Launch the ENTIRE 8-task Combo A + B campaign with ONE `sbatch`:
#   Group A (0..3, pb)   : Native OpenFOAM coupled cyclic porousBafflePressure
#                          (120 CFM 30 deg RANS, 274 CFM 30 deg RANS, 274 CFM 30 deg DDES
#                          + wake=2.5 D0, 274 CFM 0 deg RANS)
#   Group B (4..7, ufsi2): Fixed unsteady moving-mesh FSI (one-shot moveMesh between
#                          segments + staticFvMesh pimpleFoam + always-on preserveBaffles
#                          + persistent Un across restarts):
#                          0 CFM 0 deg (2.0 s), 0 CFM 30 deg (1.5 s),
#                          0 CFM 49 deg (1.5 s), true 274 CFM 30 deg (1.5 s)
#
# Strictly capped at <= 3 nodes x 72 cores (216 cores max); each task gets up to 48 h.
# The final finishing task automatically aggregates porous_ufsi_summary.{csv,json,md},
# porous_ufsi_zones_summary.csv, porous_ufsi_ufsi_segments.csv and builds mail-ready
# outer .zip archive(s) (<= 32 MB each, SHA256SUMS*.txt inside) in transfer_porous_ufsi_<JOBID>/.
#
# Works WITHOUT `chmod +x` and WITHOUT `git pull` (after unpacking branch ZIP on cluster).
#
# Usage from repository root:
#   sbatch cluster/porous_ufsi_study.slurm
#   sbatch cluster/porous_ufsi_study.slurm /path/to/run/nos6wall/8928
#
# Optional env overrides:
#   NOS6_PYTHON=/home/016/apps/dashboard/anaconda3/bin/python
#   NOS6_OPENFOAM_MODULE=openfoam/2212
#   NOS6_REF_8928=/path/to/run/nos6wall/8928
#   PB_MESH_FACTOR=1.25
#   PB_RANS_ITERS=2400
#   PB_DDES_WARMUP_ITERS=600
#   PB_DDES_DURATION=2.0
#   PB_DDES_AVG_START=1.0
#   PB_DDES_SAMPLE_INTERVAL=0.01
#   PB_DDES_MAX_CO=0.25
#   PB_DDES_MAX_DT=0.001
#   PB_DDES_OUTER=2
#   PB_DDES_NON_ORTHO=1
#   PB_DDES_WAKE=2.5
#   UFSI_MESH_FACTOR=1.0
#   UFSI_WARMUP_ITERS=600
#   UFSI_DURATION_A00=2.0
#   UFSI_DURATION_TILT=1.5
#   UFSI_SEG=0.05
#   UFSI_MAX_CO=0.5
#   UFSI_MAX_DT=0.001
#   UFSI_OUTER=2
#   UFSI_NON_ORTHO=1
#   UFSI_SURFACE_STRIDE=20
#   UFSI_FABRIC_RELAX=0.001
#   UFSI_IQN_MAX_RATIO=1.0
#   PACK_INCLUDE_PB_VTP=1
#   PACK_INCLUDE_UFSI_VTP=0
set -euo pipefail
B=${NOS6_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}
test -f "$B/coupled/porous_baffle_driver.py"
test -f "$B/coupled/unsteady_morph_fsi.py"
test -f "$B/coupled/meshmorph_closed.py"
test -f "$B/coupled/iqn_ils.py"
test -f "$B/coupled/porous_ufsi_study.py"

if ! command -v simpleFoam >/dev/null 2>&1 || ! command -v pimpleFoam >/dev/null 2>&1; then
    if ! declare -F module >/dev/null 2>&1 && [[ -r /etc/profile.d/modules.sh ]]; then
        # shellcheck disable=SC1091
        source /etc/profile.d/modules.sh
    fi
    if declare -F module >/dev/null 2>&1; then
        module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
    fi
fi

P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
[[ -x "$P" ]] || P=python3
export OMP_NUM_THREADS=1
export NOS6_PYTHON="$P"
export NOS6_DIAG_PYTHON="$P"

EXTRA=()
if [[ -n "${1:-}" ]]; then
    EXTRA+=(--ref-8928 "$1")
fi

exec "$P" -B -u "$B/coupled/porous_ufsi_study.py" \
    --repo "$B" \
    --python "$P" \
    ${EXTRA[@]+"${EXTRA[@]}"}
