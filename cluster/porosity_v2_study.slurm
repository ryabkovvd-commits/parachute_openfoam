#!/bin/bash
#SBATCH -J por_v2
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 72
#SBATCH --array=0-10%3
#SBATCH -t 2-00:00:00
#SBATCH --signal=B:TERM@300
#SBATCH -o %x-%A_%a.out
#
# Launch the ENTIRE 11-task Porosity v2 campaign with ONE `sbatch` command:
#   Group A (0..4): Zonal meridian pressure/moment mechanism (0/30/120/274 CFM at 30 deg)
#                   + gentle-start closure of 274 CFM at 40 deg (the single 9533 blowup)
#   Group B (5..8): Coupled deformable FSI (8 passes, 2400 iters/pass) at realistic
#                   permeabilities 30 CFM (20, 30 deg) and 120 CFM (15, 30 deg)
#   Group C (9..10): Verified fixed-shape unsteady URANS (pimpleFoam, T=2.0 s, avg 1..2 s,
#                   Co<=0.25, dt<=0.001 s, outer=2, nonOrtho=1) at 120 & 274 CFM (30 deg)
#
# Strictly capped at <= 3 nodes x 72 cores (216 cores max); each task gets up to 48 h.
# The final finishing task automatically aggregates porosity_v2_summary.{csv,json,md},
# porosity_v2_zones_summary.csv, porosity_v2_fsi_passes.csv and builds mail-ready
# archive(s) (<= 32 MB each, with SHA256SUMS*.txt inside) in transfer_porosity_v2_<JOBID>/.
#
# Works WITHOUT `chmod +x` and WITHOUT `git pull` (after unpacking branch ZIP on cluster).
#
# Usage from repository root:
#   sbatch cluster/porosity_v2_study.slurm
#   sbatch cluster/porosity_v2_study.slurm /path/to/run/nos6wall/8928
#
# Optional env overrides:
#   NOS6_PYTHON=/home/016/apps/dashboard/anaconda3/bin/python
#   NOS6_OPENFOAM_MODULE=openfoam/2212
#   NOS6_REF_8928=/path/to/run/nos6wall/8928
#   PORV2_MESH_FACTOR=1.25
#   PORV2_ITERS=2400            (must be a positive multiple of 200 = lcm(8,25))
#   PORV2_FSI_PASSES=8
#   PORV2_URANS_DURATION=2.0
#   PORV2_URANS_MAX_CO=0.25
#   PORV2_URANS_MAX_DT=0.001
#   PORV2_URANS_OUTER=2
#   PORV2_URANS_NON_ORTHO=1
#   PORV2_URANS_FABRIC_RELAX=0.001
#   PACK_INCLUDE_ZONAL_VTP=1    (default 1: keep surfacePressure VTP for 0..3 zonal cases)
#   PACK_INCLUDE_ALL_VTP=0      (set 1 to include VTP for all 11 tasks)
set -euo pipefail
B=${NOS6_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}
test -f "$B/coupled/cs.py"
test -f "$B/coupled/urans_controls.py"
test -f "$B/coupled/porosity_moment_study.py"
test -f "$B/coupled/porosity_v2_study.py"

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

exec "$P" -B -u "$B/coupled/porosity_v2_study.py" \
    --repo "$B" \
    --python "$P" \
    ${EXTRA[@]+"${EXTRA[@]}"}
