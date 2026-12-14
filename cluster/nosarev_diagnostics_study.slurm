#!/bin/bash
#SBATCH -J nos_diag
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 72
#SBATCH --array=0-7%3
#SBATCH -t 2-00:00:00
#SBATCH --signal=B:TERM@300
#SBATCH -o %x-%A_%a.out
#
# Launch the ENTIRE 8-task Nosarev (1976, Fig. 12) structural & rig diagnostic campaign
# with ONE `sbatch` command (~25 min total wall time on 3 nodes):
#   0. base_p274_a30  : Homogeneous 274 CFM (56011P) control at 30 deg
#   1. ribs_25mm      : 24 impermeable radial reinforcement tapes (25 mm wide)
#   2. ribs_rim_ring  : 24 ribs (25 mm) + impermeable skirt hem (50 mm) + pole ring (120 mm)
#   3. rim_wide_150mm : Wide impermeable skirt band (150 mm) only (Scher & Gale bound)
#   4. fab_tan_015    : Blowing-side tangential carry-over 15% (Taylor-Batchelor)
#   5. fab_tan_050    : Blowing-side tangential carry-over 50% (sensitivity bound)
#   6. sting_55mm     : TsAGI longitudinal support tube (55 mm) + metal pole ring (120 mm)
#   7. combined_rig   : Full TsAGI model (ribs + rim + ring + 55 mm sting + fab_tan=0.15)
#
# Strictly capped at <= 3 nodes x 72 cores (216 cores max); no --mem=.
# The final finishing task automatically aggregates nosarev_diagnostics_summary.{csv,json,md}
# and builds mail-ready archive(s) (<= 32 MB each with SHA256SUMS*.txt) in
# transfer_nosarev_diag_<JOBID>/.
#
# Works WITHOUT `chmod +x` and WITHOUT `git pull`.
#
# Usage from repository root:
#   sbatch cluster/nosarev_diagnostics_study.slurm
#   sbatch cluster/nosarev_diagnostics_study.slurm /path/to/run/nos6wall/8928
#   sbatch -x srv-000-436 cluster/nosarev_diagnostics_study.slurm
set -euo pipefail
B=${NOS6_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}
test -f "$B/coupled/cs.py"
test -f "$B/coupled/canopy_features.py"
test -f "$B/coupled/porosity_moment_study.py"
test -f "$B/coupled/nosarev_diagnostics_study.py"

if ! command -v simpleFoam >/dev/null 2>&1; then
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

exec "$P" -B -u "$B/coupled/nosarev_diagnostics_study.py" \
    --repo "$B" \
    --python "$P" \
    ${EXTRA[@]+"${EXTRA[@]}"}
