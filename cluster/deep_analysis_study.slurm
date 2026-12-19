#!/bin/bash
#SBATCH -J por_deep
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 72
#SBATCH --array=0-39%3
#SBATCH -t 2-00:00:00
#SBATCH --signal=B:TERM@300
#SBATCH -o %x-%A_%a.out
#
# Launch the ENTIRE 40-task deep-analysis campaign with ONE `sbatch`:
#   Block 1 (0..5,   cfm)       : Full permeability bifurcation curve on porousBafflePressure
#                                 RANS (30 deg, m=1.25): 20, 30, 60, 90, 180, 400 CFM
#   Block 2 (6..11,  polar)     : Angular polars on porousBafflePressure RANS:
#                                 120 CFM (10, 20, 45 deg) and 274 CFM 56011P (10, 20, 45 deg)
#   Block 3 (12..15, verif)     : 3-grid Roache GCI (m=1.00, m=1.50), realizableKE closure,
#                                 and V=10 m/s Darcy-Forchheimer nonlinearity test (274 CFM, 30 deg)
#   Block 4 (16..18, ddes)      : kOmegaSSTDDES + wake=2.5 D0 on porousBafflePressure
#                                 (120 CFM 30 deg, 274 CFM 0 deg, 274 CFM 45 deg; T=2.0 s)
#   Block 5 (19..21, pbfsi)     : Coupled static FSI with full per-pass remeshing on native
#                                 porousBafflePressure (120 CFM 30 deg, 274 CFM 0 & 30 deg; 14 passes)
#   Block 6 (22..23, ufsi_ddes) : Moving-mesh unsteady FSI with kOmegaSSTDDES wake=2.0 D0
#                                 (impermeable 0 deg T=2.0 s, 30 deg T=1.5 s)
#   Block 7 (24..32, ext_env)   : Extended flight envelope & controls: 120 CFM 0/50/60 deg,
#                                 274 CFM 50/60 deg, V=6 & 50 m/s, no-cords ablation (274 CFM 30 deg),
#                                 and impermeable 0 deg kOmegaSSTDDES reference
#   Block 8 (33..34, pbfsi_ext) : Extended remeshing FSI: 60 CFM 30 deg (ramp=300) and 274 CFM 45 deg
#   Block 9 (35..39, geom_zone) : Causal zonal permeability (crown-only vs rim-only 274 CFM 30 deg)
#                                 and impermeable open apex vent d_v/D0=0.08 (30 deg), 0.14 (30 & 0 deg)
#
# Strictly capped at <= 3 nodes x 72 cores (216 cores max); each task gets up to 48 h.
# The final finishing task automatically aggregates deep_analysis_summary.{csv,json,md},
# deep_analysis_zones_summary.csv, deep_analysis_pbfsi_passes.csv, deep_analysis_ufsi_segments.csv
# and builds mail-ready outer .zip archive(s) (<= 35 MB each, 34.0 MB parts, SHA256SUMS*.txt inside)
# in transfer_deep_analysis_<JOBID>/.
#
# Works WITHOUT `chmod +x` and WITHOUT `git pull` (after unpacking branch ZIP on cluster).
#
# Usage from repository root:
#   sbatch cluster/deep_analysis_study.slurm
#   sbatch cluster/deep_analysis_study.slurm /path/to/run/nos6wall/8928
#
# Optional env overrides:
#   NOS6_PYTHON=/home/016/apps/dashboard/anaconda3/bin/python
#   NOS6_OPENFOAM_MODULE=openfoam/2212
#   NOS6_REF_8928=/path/to/run/nos6wall/8928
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
#   PBFSI_MESH_FACTOR=1.0
#   PBFSI_ITERS=1400
#   PBFSI_PASSES=14
#   PBFSI_MIN_PASSES=8
#   PBFSI_CONV_TOL_MM=1.5
#   PBFSI_MZ_TOL=0.002
#   PBFSI_MAX_STEP_DISP=0.08
#   PBFSI_IQN_MAX_RATIO=1.0
#   UFSI_MESH_FACTOR=1.0
#   UFSI_WAKE=2.0
#   UFSI_WARMUP_ITERS=600
#   UFSI_DURATION_A00=2.0
#   UFSI_DURATION_TILT=1.5
#   UFSI_SEG=0.05
#   UFSI_MAX_CO=0.35
#   UFSI_MAX_DT=0.001
#   UFSI_OUTER=2
#   UFSI_NON_ORTHO=1
#   UFSI_SURFACE_STRIDE=20
#   UFSI_IQN_MAX_RATIO=1.0
#   PACK_INCLUDE_VTP=1
#   PACK_INCLUDE_ALL_VTP=0
#   MAIL_LIMIT_BYTES=34500000
#   MAIL_PART_BYTES=34000000
set -euo pipefail
B=${NOS6_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}
test -f "$B/coupled/porous_baffle_driver.py"
test -f "$B/coupled/porous_baffle_fsi.py"
test -f "$B/coupled/unsteady_morph_fsi.py"
test -f "$B/coupled/meshmorph_closed.py"
test -f "$B/coupled/iqn_ils.py"
test -f "$B/coupled/deep_analysis_study.py"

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

exec "$P" -B -u "$B/coupled/deep_analysis_study.py" \
    --repo "$B" \
    --python "$P" \
    ${EXTRA[@]+"${EXTRA[@]}"}
