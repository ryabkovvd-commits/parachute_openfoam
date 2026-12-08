#!/bin/bash
#SBATCH -J wall45to50_m15
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 36
#SBATCH -t 2-00:00:00
#SBATCH --array=45-50
#SBATCH -o %x-%A_%a.out
# Coupled angle refinement 45..50 deg (step 1 deg; 45 and 50 are controls) on mesh factor 1.5
# with SIMPLEC relaxation 0.5 (avoids k/omega bounding seen in 9121/9122),
# non-orthogonal correctors (default 2), explicit moment tolerance logging/check,
# yPlus + checkMesh, and post-run triangle self-intersection audit.
#
# Run AFTER reviewing URANS (fixed_urans / article_urans_angles) and grid/L_t controls!
# Usage from repository root:
#   sbatch cluster/nos6_wall_refine_m15.slurm
#   sbatch --array=46-49 cluster/nos6_wall_refine_m15.slurm
# Optional env overrides:
#   NOS6_MESH=1.5  NOS6_RELAX=0.5  NOS6_NON_ORTHO=2  NOS6_LT=1.24
#   NOS6_CFD_ITERS=3000  NOS6_PASSES=12  NOS6_MZ_TOL=0.001  NOS6_MZ_REL_TOL=0.02
#   NOS6_ALL_PASSES=1 (set 0 to allow early stop when shape + Cx + mz all hold 2 passes)
set -euo pipefail

B=${SLURM_SUBMIT_DIR:?Submit from repository root}
P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
A=${SLURM_ARRAY_TASK_ID:?Submit as Slurm array 45-50}

if (( A < 45 || A > 50 )); then
    echo "Expected angle 45..50, got $A" >&2
    exit 2
fi

MESH_F=${NOS6_MESH:-1.5}
RELAX=${NOS6_RELAX:-0.5}
NON_ORTHO=${NOS6_NON_ORTHO:-2}
LT=${NOS6_LT:-1.24}
ITERS=${NOS6_CFD_ITERS:-3000}
PASSES=${NOS6_PASSES:-12}
MZ_TOL=${NOS6_MZ_TOL:-0.001}
MZ_REL_TOL=${NOS6_MZ_REL_TOL:-0.02}
ALL_PASSES=${NOS6_ALL_PASSES:-1}
PGRAD=${NOS6_PGRAD:-default}

test -x "$P"
test -f "$B/coupled/cs.py"
test -f "$B/coupled/validation_flags.py"
test -f "$B/coupled/article_validation.py"

module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
export OMP_NUM_THREADS=1

W="$B/run/nos6wall_refine_m15/${SLURM_ARRAY_JOB_ID:?}/$(printf 'a%02d' "$A")"
mkdir -p "$(dirname "$W")"
mkdir "$W" || { echo "Refusing to overwrite existing case: $W" >&2; exit 2; }
cp -a "$B/coupled" "$W/code"
mkdir -p "$W/pics"
cd "$W"

"$P" - <<'PY'
import hashlib, json, pathlib
p = pathlib.Path("code")
files = {
    str(f.relative_to(p)): hashlib.sha256(f.read_bytes()).hexdigest()
    for f in sorted(p.rglob("*"))
    if f.is_file() and f.suffix in {".py", ".cpp", ".h", ".txt"} and "__pycache__" not in f.parts
}
pathlib.Path("source_sha256.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8")
PY

EXTRA_FLAGS=()
if [[ "$ALL_PASSES" == "1" ]]; then
    EXTRA_FLAGS+=(--all-passes)
fi

ret=0
"$P" "$W/code/cs.py" nos6_held 0 0 "$ITERS" "$PASSES" \
    --patch=nos6,cords,validation_flags \
    --cord-mm=3.2 --cord-cd=1.2 \
    --угол="$A" --полотнищ=96 --шаг=4 --сдвиг=0.02 \
    --attitude=legacy --shape-tol=0.03 --cx-tol=0.003 \
    --mz-tol="$MZ_TOL" --mz-rel-tol="$MZ_REL_TOL" \
    --mesh="$MESH_F" --relax="$RELAX" --non-ortho="$NON_ORTHO" \
    --turbulence-length="$LT" --pressure-gradient="$PGRAD" \
    --write-yplus --write-checkmesh \
    --V=30 --nu=1.46e-5 \
    "${EXTRA_FLAGS[@]}" 2>&1 | tee solve.log || ret=$?

if [[ -f "$W/code/check_surface_pairs.py" ]]; then
    "$P" "$W/code/check_surface_pairs.py" "$W" > surface_pairs_audit.txt 2>&1 || true
fi
"$P" "$W/code/article_validation.py" check-intersections "$W" > self_intersection_stdout.json 2>&1 || true

if [[ ! -s out/nos6_held.json ]]; then
    echo "No completed passes in $W (solver rc=$ret)" >&2
    exit "${ret:-1}"
fi

post_ret=0
"$P" "$W/code/nos6_results.py" case "$W" --speed=30 --wake=1 --gif=off || post_ret=$?
echo "Saved: $W | solver_rc=$ret | post_rc=$post_ret"
if (( ret != 0 )); then exit "$ret"; fi
exit "$post_ret"
