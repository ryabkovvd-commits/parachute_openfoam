#!/bin/bash
#SBATCH -J fsi_theo
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 72
#SBATCH --array=0-13%3
#SBATCH -t 2-00:00:00
#SBATCH --signal=B:TERM@300
#SBATCH -o %x-%A_%a.out
#
# Launch the ENTIRE 14-task OpenFOAM FSI Theories & Unsteady campaign with ONE `sbatch`:
#   Group A (0..3, grad) : Gradient schemes on skewed baffles (cellLimited leastSquares 1 &
#                          cellLimited pointCellsLeastSquares 1 at 0/274 CFM, 30/50 deg)
#   Group B (4..7, iqn)  : Quasi-Newton IQN-ILS vs scalar Aitken FSI head-to-head
#                          (10 passes: impermeable 49 deg control/IQN, 120 & 274 CFM 30 deg)
#   Group C (8..10, ddes): Unsteady scale-resolving kOmegaSSTDDES + LUST + wake=2.5 D0
#                          (T=2.0 s, Co<=0.25, dt<=0.001 s: 0 CFM 30 deg, 274 CFM 30 & 40 deg)
#   Group D (11..13,ufsi): Unsteady moving-mesh quasi-static FSI (pimpleFoam +
#                          displacementLaplacian + closed-pole morph + checkMesh quality audit,
#                          T=1.5 s in 30 x 0.05 s segments: 0 CFM 0/49 deg, 274 CFM 30 deg)
#
# Strictly capped at <= 3 nodes x 72 cores (216 cores max); each task gets up to 48 h.
# The final finishing task automatically aggregates fsi_theories_summary.{csv,json,md},
# fsi_theories_fsi_passes.csv, fsi_theories_ufsi_segments.csv and builds mail-ready
# outer .zip archive(s) (<= 32 MB each, SHA256SUMS*.txt inside) in transfer_fsi_theories_<JOBID>/.
#
# Works WITHOUT `chmod +x` and WITHOUT `git pull` (after unpacking branch ZIP on cluster).
#
# Usage from repository root:
#   sbatch cluster/fsi_theories_study.slurm
#   sbatch cluster/fsi_theories_study.slurm /path/to/run/nos6wall/8928
#
# Optional env overrides:
#   NOS6_PYTHON=/home/016/apps/dashboard/anaconda3/bin/python
#   NOS6_OPENFOAM_MODULE=openfoam/2212
#   NOS6_REF_8928=/path/to/run/nos6wall/8928
#   THEORY_MESH_FACTOR=1.25
#   THEORY_ITERS=2400             (must be a positive multiple of 200 = lcm(8,25))
#   THEORY_FSI_PASSES=10
#   THEORY_DDES_DURATION=2.0
#   THEORY_DDES_MAX_CO=0.25
#   THEORY_DDES_MAX_DT=0.001
#   THEORY_DDES_OUTER=2
#   THEORY_DDES_NON_ORTHO=1
#   THEORY_DDES_WAKE=2.5
#   THEORY_DDES_FABRIC_RELAX=0.001
#   THEORY_UFSI_MESH_FACTOR=1.0
#   THEORY_UFSI_WARMUP_ITERS=600
#   THEORY_UFSI_DURATION=1.5
#   THEORY_UFSI_SEG=0.05
#   THEORY_UFSI_MAX_CO=0.5
#   THEORY_UFSI_MAX_DT=0.001
#   THEORY_UFSI_OUTER=2
#   THEORY_UFSI_NON_ORTHO=1
#   THEORY_UFSI_FABRIC_RELAX=0.001
#   PACK_INCLUDE_GRAD_VTP=1
#   PACK_INCLUDE_ALL_VTP=0
set -euo pipefail
B=${NOS6_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}
test -f "$B/coupled/cs.py"
test -f "$B/coupled/iqn_ils.py"
test -f "$B/coupled/meshmorph_closed.py"
test -f "$B/coupled/fsi_theory_patches.py"
test -f "$B/coupled/unsteady_morph_fsi.py"
test -f "$B/coupled/fsi_theories_study.py"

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

exec "$P" -B -u "$B/coupled/fsi_theories_study.py" \
    --repo "$B" \
    --python "$P" \
    ${EXTRA[@]+"${EXTRA[@]}"}
