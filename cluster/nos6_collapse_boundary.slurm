#!/bin/bash
#SBATCH -J wall_collapse_probe
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 36
#SBATCH -t 2-00:00:00
#SBATCH --array=51-53
#SBATCH -o %x-%A_%a.out
# DIAGNOSTIC equilibrium-boundary probe at alpha = 51..53 deg (near Nosarev's
# experimental complete collapse alpha_c ~ 51-52 deg for W=0, L/D0=1).
#
# IMPORTANT SCIENTIFIC LIMITATION:
#   Sequential steady SIMPLEC + quasi-static membrane relaxation does NOT model
#   the physical time-accurate collapse trajectory at 55-60 deg (missing inertia,
#   added mass, air expulsion, dynamic cord slackening, and contact in main).
#   Use this job ONLY to locate loss of inflated static equilibrium, growth of
#   triangle self-intersections, and onset of slack suspension cords.
#
# Optional experimental self-contact (requires contact.py/contact_relax.py + scipy):
#   NOS6_SELF_CONTACT_GAP=0.0001 sbatch cluster/nos6_collapse_boundary.slurm
# Usage from repository root:
#   sbatch cluster/nos6_collapse_boundary.slurm
set -euo pipefail

B=${SLURM_SUBMIT_DIR:?Submit from repository root}
P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
A=${SLURM_ARRAY_TASK_ID:?Submit as Slurm array 51-53}

if (( A < 51 || A > 55 )); then
    echo "Expected diagnostic angle 51..55 (default array 51-53), got $A" >&2
    exit 2
fi

MESH_F=${NOS6_MESH:-1.5}
RELAX=${NOS6_RELAX:-0.5}
NON_ORTHO=${NOS6_NON_ORTHO:-2}
LT=${NOS6_LT:-1.24}
ITERS=${NOS6_CFD_ITERS:-2000}
PASSES=${NOS6_PASSES:-10}
CONTACT_GAP=${NOS6_SELF_CONTACT_GAP:-}
CONTACT_ITERS=${NOS6_CONTACT_ITERATIONS:-8000}
PGRAD=${NOS6_PGRAD:-default}

test -x "$P"
test -f "$B/coupled/cs.py"
test -f "$B/coupled/validation_flags.py"
test -f "$B/coupled/article_validation.py"

ATTITUDE=legacy
CONTACT_FLAGS=()
if [[ -n "$CONTACT_GAP" ]]; then
    if ! grep -q -- '--self-contact' "$B/coupled/coupled.py"; then
        echo "ERROR: NOS6_SELF_CONTACT_GAP=$CONTACT_GAP requested, but coupled/coupled.py on main does not include --self-contact." >&2
        echo "Apply the optional self-contact package (nos6-self-contact-update.zip) or unset NOS6_SELF_CONTACT_GAP." >&2
        exit 2
    fi
    "$P" -c "import scipy" 2>/dev/null || {
        echo "ERROR: --self-contact requires scipy in $P" >&2
        exit 2
    }
    ATTITUDE=inner
    CONTACT_FLAGS=(--self-contact="$CONTACT_GAP" --contact-iterations="$CONTACT_ITERS")
fi

module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
export OMP_NUM_THREADS=1

W="$B/run/nos6_collapse_boundary/${SLURM_ARRAY_JOB_ID:?}/$(printf 'a%02d' "$A")"
mkdir -p "$(dirname "$W")"
mkdir "$W" || { echo "Refusing to overwrite existing case: $W" >&2; exit 2; }
cp -a "$B/coupled" "$W/code"
mkdir -p "$W/pics"
cd "$W"

"$P" - "$A" "$MESH_F" "$RELAX" "$NON_ORTHO" "$LT" "$ATTITUDE" "$CONTACT_GAP" <<'PY'
import hashlib, json, pathlib, sys
p = pathlib.Path("code")
files = {
    str(f.relative_to(p)): hashlib.sha256(f.read_bytes()).hexdigest()
    for f in sorted(p.rglob("*"))
    if f.is_file() and f.suffix in {".py", ".cpp", ".h", ".txt"} and "__pycache__" not in f.parts
}
pathlib.Path("source_sha256.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8")
meta = {
    "study": "diagnostic_static_equilibrium_boundary",
    "angle_deg": int(sys.argv[1]),
    "mesh_factor": float(sys.argv[2]),
    "relax": float(sys.argv[3]),
    "non_ortho": int(sys.argv[4]),
    "turbulence_length_m": float(sys.argv[5]),
    "attitude": sys.argv[6],
    "self_contact_gap_m": (float(sys.argv[7]) if sys.argv[7] else None),
    "scope": (
        "Diagnostic check for loss of inflated steady equilibrium, self-intersections, "
        "and slack cords near experimental alpha_c ~ 51-52 deg. NOT a time-accurate "
        "dynamic collapse simulation."
    ),
}
pathlib.Path("probe_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
PY

ret=0
"$P" "$W/code/cs.py" nos6_held 0 0 "$ITERS" "$PASSES" \
    --patch=nos6,cords,validation_flags \
    --cord-mm=3.2 --cord-cd=1.2 \
    --угол="$A" --полотнищ=96 --шаг=4 --сдвиг=0.02 \
    --attitude="$ATTITUDE" --shape-tol=0.03 --cx-tol=0.003 \
    --mz-tol=0.001 --mz-rel-tol=0.02 \
    --mesh="$MESH_F" --relax="$RELAX" --non-ortho="$NON_ORTHO" \
    --turbulence-length="$LT" --pressure-gradient="$PGRAD" \
    --write-yplus --write-checkmesh --all-passes \
    --V=30 --nu=1.46e-5 \
    "${CONTACT_FLAGS[@]}" 2>&1 | tee solve.log || ret=$?

# Always run geometry, slack-cord, and surface-pair diagnostics even if solver stops on a later pass.
if [[ -f "$W/code/check_surface_pairs.py" ]]; then
    "$P" "$W/code/check_surface_pairs.py" "$W" > surface_pairs_audit.txt 2>&1 || true
fi
"$P" "$W/code/article_validation.py" check-intersections "$W" > self_intersection_stdout.json 2>&1 || true

echo "Diagnostic probe finished: $W | solver_rc=$ret"
echo "Inspect self_intersection_audit.json and out/nos6_held.json before drawing conclusions."
exit "$ret"
