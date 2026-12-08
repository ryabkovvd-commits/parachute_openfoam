#!/bin/bash
#SBATCH -J val_all
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 72
#SBATCH -t 2-00:00:00
#SBATCH --array=0-51%3
#SBATCH --signal=B:TERM@300
#SBATCH -o %x-%A_%a.out
#
# ONE-COMMAND LAUNCH of all article validation stages strictly <= 3 nodes x 72 cores (216 cores).
# Each task gets its own dedicated 1-node / 72-core allocation and full 48-hour walltime.
# Slurm runs tasks 0..51 in ascending order (max 3 concurrently), auto-collects summaries,
# and auto-builds mail-ready <= 32 MB outer .zip archives (+ SHA256SUMS inside) per stage
# and one combined archive when the last task finishes.
#
# Launch (from repository root ~/porousDisk_bundle):
#   sbatch cluster/run_all_validation.slurm                 # ALL 7 stages (52 tasks, <= 3 x 72)
#   sbatch --array=0-42%3 cluster/run_all_validation.slurm  # Wave 1 only (43 tasks)
#   sbatch --array=43-51%3 cluster/run_all_validation.slurm # Wave 2 only (45-53 deg, 9 tasks)
# Cancel everything:
#   scancel <JOB_ID>
#
# Task map (0..51):
#   0..2   : 01_urans49         (fixed_urans at 49 deg from 9121/2000; skipped if 9121 missing)
#   3..10  : 02_grid_a30        (8-variant grid/relax/nonOrtho/L_t matrix at 30 deg, 4000 iters)
#   11..18 : 03_grid_a45        (8-variant grid/relax/nonOrtho/L_t matrix at 45 deg, 4000 iters)
#   19..21 : 04_urans_angles    (pimpleFoam URANS at 15, 45, 50 deg from 8928, mesh=1.5, 2 s)
#   22..42 : 05_fixed_shape_m15 (21-state frozen vs deformed 0..50 deg from 8928, mesh=1.5)
#   43..48 : 06_refine_45_50    (coupled 45..50 deg, step 1, mesh=1.5, relax=0.5, nonOrtho=2)
#   49..51 : 07_collapse_51_53  (diagnostic static equilibrium probe 51..53 deg, NOT dynamic collapse)
#
# Optional env overrides before sbatch:
#   NOS6_PYTHON=/home/016/apps/dashboard/anaconda3/bin/python
#   NOS6_OPENFOAM_MODULE=openfoam/2212
#   NOS6_SERIES=run/nos6wall/8928          NOS6_REF_9121=run/fixed_cfd_continue/9121
#   GRID_ITERS=4000                        FIXED_SHAPE_ITERS=2000  FIXED_SHAPE_MESH=1.5
#   URANS_MESH=1.5   URANS_NON_ORTHO=2     URANS_LT=1.24           URANS_WARMUP=1000
#   URANS_DURATION=2.0  URANS_AVG_START=1.0  URANS_MAX_DT=0.002    URANS_MAX_CO=0.5  URANS_OUTER=2
#   REFINE_MESH=1.5  REFINE_RELAX=0.5      REFINE_NON_ORTHO=2      REFINE_LT=1.24
#   REFINE_ITERS=3000  REFINE_PASSES=12
#   COLLAPSE_MESH=1.5  COLLAPSE_RELAX=0.5  COLLAPSE_NON_ORTHO=2    COLLAPSE_LT=1.24
#   COLLAPSE_ITERS=2000  COLLAPSE_PASSES=10
#   PACK_EACH_STAGE=1   PACK_INCLUDE_VTP=1   PACK_LIMIT_BYTES=32000000
set -euo pipefail

B=${SLURM_SUBMIT_DIR:-$(pwd -P)}
B=$(cd -- "$B" && pwd -P)
JOB_ID=${SLURM_ARRAY_JOB_ID:?Submit via sbatch as a job array}
TASK=${SLURM_ARRAY_TASK_ID:?Submit via sbatch as a job array}
CORES=${SLURM_NTASKS:-72}
EXPECTED_TOTAL=${SLURM_ARRAY_TASK_COUNT:-52}

[[ "$TASK" =~ ^[0-9]+$ ]] && (( TASK >= 0 && TASK <= 51 )) || {
    echo "Expected SLURM_ARRAY_TASK_ID in 0..51, got: $TASK" >&2
    exit 2
}

P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
SERIES_REL=${NOS6_SERIES:-run/nos6wall/8928}
REF9121_REL=${NOS6_REF_9121:-run/fixed_cfd_continue/9121}
SERIES="$B/$SERIES_REL"
REF9121="$B/$REF9121_REL"

GRID_ITERS=${GRID_ITERS:-4000}
PGRAD=${NOS6_PGRAD:-default}
URANS_MESH=${URANS_MESH:-1.5}
URANS_NON_ORTHO=${URANS_NON_ORTHO:-2}
URANS_LT=${URANS_LT:-1.24}
URANS_WARMUP=${URANS_WARMUP:-1000}
URANS_WARMUP_RELAX=${URANS_WARMUP_RELAX:-0.5}
URANS_DURATION=${URANS_DURATION:-2.0}
URANS_AVG_START=${URANS_AVG_START:-1.0}
URANS_MAX_DT=${URANS_MAX_DT:-0.002}
URANS_MAX_CO=${URANS_MAX_CO:-0.5}
URANS_OUTER=${URANS_OUTER:-2}
FIXED_SHAPE_MESH=${FIXED_SHAPE_MESH:-1.5}
FIXED_SHAPE_ITERS=${FIXED_SHAPE_ITERS:-2000}
REFINE_MESH=${REFINE_MESH:-1.5}
REFINE_RELAX=${REFINE_RELAX:-0.5}
REFINE_NON_ORTHO=${REFINE_NON_ORTHO:-2}
REFINE_LT=${REFINE_LT:-1.24}
REFINE_ITERS=${REFINE_ITERS:-3000}
REFINE_PASSES=${REFINE_PASSES:-12}
COLLAPSE_MESH=${COLLAPSE_MESH:-1.5}
COLLAPSE_RELAX=${COLLAPSE_RELAX:-0.5}
COLLAPSE_NON_ORTHO=${COLLAPSE_NON_ORTHO:-2}
COLLAPSE_LT=${COLLAPSE_LT:-1.24}
COLLAPSE_ITERS=${COLLAPSE_ITERS:-2000}
COLLAPSE_PASSES=${COLLAPSE_PASSES:-10}

PACK_EACH_STAGE=${PACK_EACH_STAGE:-1}
PACK_INCLUDE_VTP=${PACK_INCLUDE_VTP:-1}
PACK_LIMIT_BYTES=${PACK_LIMIT_BYTES:-32000000}

test -x "$P" || { echo "Python not executable: $P (override NOS6_PYTHON)" >&2; exit 2; }
test -f "$B/coupled/article_validation.py" || { echo "Run from repository root: $B" >&2; exit 2; }
test -f "$B/cluster/pack_article_validation.sh" || { echo "Missing pack_article_validation.sh" >&2; exit 2; }

ROOT_REL="run/validation_all/${JOB_ID}"
ROOT="$B/$ROOT_REL"
META="$ROOT/_meta"
DONE_DIR="$META/done"
mkdir -p "$DONE_DIR"

# Determine stage metadata for TASK
STAGE=""
STAGE_START=0
STAGE_END=0
TASK_LABEL=""
if (( TASK <= 2 )); then
    STAGE="01_urans49"; STAGE_START=0; STAGE_END=2
    _names=(dt_coarse dt_fine dt_fine_outer4)
    TASK_LABEL="${_names[$TASK]}"
elif (( TASK <= 10 )); then
    STAGE="02_grid_a30"; STAGE_START=3; STAGE_END=10
    _gnames=(m1.00_base m1.25_base m1.50_base m1.75_base m1.50_r05 m1.50_r05_no2 m1.50_r05_no2_lt100 m1.50_r05_no2_lt10)
    TASK_LABEL="$((TASK - 3))_${_gnames[$((TASK - 3))]}"
elif (( TASK <= 18 )); then
    STAGE="03_grid_a45"; STAGE_START=11; STAGE_END=18
    _gnames=(m1.00_base m1.25_base m1.50_base m1.75_base m1.50_r05 m1.50_r05_no2 m1.50_r05_no2_lt100 m1.50_r05_no2_lt10)
    TASK_LABEL="$((TASK - 11))_${_gnames[$((TASK - 11))]}"
elif (( TASK <= 21 )); then
    STAGE="04_urans_angles"; STAGE_START=19; STAGE_END=21
    _angs=(15 45 50)
    TASK_LABEL="a${_angs[$((TASK - 19))]}_m${URANS_MESH}"
elif (( TASK <= 42 )); then
    STAGE="05_fixed_shape_m15"; STAGE_START=22; STAGE_END=42
    TASK_LABEL="state_$(printf '%02d' "$((TASK - 22))")"
elif (( TASK <= 48 )); then
    STAGE="06_refine_45_50"; STAGE_START=43; STAGE_END=48
    TASK_LABEL="a$((45 + TASK - 43))"
else
    STAGE="07_collapse_51_53"; STAGE_START=49; STAGE_END=51
    TASK_LABEL="a$((51 + TASK - 49))"
fi

# Atomic POSIX/BeeGFS-safe directory lock
acquire_lock() {
    local ldir=$1
    local max_wait=${2:-600}
    local waited=0
    while ! mkdir "$ldir" 2>/dev/null; do
        sleep 1
        waited=$((waited + 1))
        if (( waited >= max_wait )); then
            echo "WARNING: lock wait timeout on $ldir after ${max_wait}s" >&2
            return 1
        fi
    done
    printf '%s %s\n' "$$" "$(hostname 2>/dev/null || echo host)" > "$ldir/owner" 2>/dev/null || true
    return 0
}

release_lock() {
    rm -rf "$1" 2>/dev/null || true
}

stage_all_done() {
    local s=$1 e=$2 i
    for (( i = s; i <= e; i++ )); do
        [[ -f "$DONE_DIR/task_$(printf '%02d' "$i").json" ]] || return 1
    done
    return 0
}

run_stage_collect_if_applicable() {
    local st=$1
    case "$st" in
        02_grid_a30)
            if [[ -d "$ROOT/02_grid_a30" && ! -f "$META/collected_02_grid_a30" ]]; then
                "$P" "$B/coupled/article_validation.py" collect-grid-lt "$ROOT/02_grid_a30" \
                    > "$META/collect_02_grid_a30.log" 2>&1 || true
                touch "$META/collected_02_grid_a30"
            fi
            ;;
        03_grid_a45)
            if [[ -d "$ROOT/03_grid_a45" && ! -f "$META/collected_03_grid_a45" ]]; then
                "$P" "$B/coupled/article_validation.py" collect-grid-lt "$ROOT/03_grid_a45" \
                    > "$META/collect_03_grid_a45.log" 2>&1 || true
                touch "$META/collected_03_grid_a45"
            fi
            ;;
        05_fixed_shape_m15)
            local mf="$ROOT/05_fixed_shape_m15/setup/manifest.json"
            if [[ -f "$mf" && -d "$ROOT/05_fixed_shape_m15/cases" && ! -f "$META/collected_05_fixed_shape_m15" ]]; then
                "$P" "$B/coupled/fixed_shape_study.py" collect "$ROOT/05_fixed_shape_m15/cases" \
                    --manifest "$mf" --allow-incomplete \
                    > "$META/collect_05_fixed_shape_m15.log" 2>&1 || true
                touch "$META/collected_05_fixed_shape_m15"
            fi
            ;;
    esac
}

pack_safe() {
    local ptag=$1
    shift
    local -a paths=("$@")
    local -a existing=()
    local p
    for p in "${paths[@]}"; do
        [[ -e "$B/$p" ]] && existing+=("$p")
    done
    (( ${#existing[@]} > 0 )) || return 0
    if [[ -e "$B/transfer_${ptag}" ]]; then
        mv "$B/transfer_${ptag}" "$B/transfer_${ptag}.prev_$(date +%s)"
    fi
    local tmplog="${TMPDIR:-/tmp}/pack_${ptag}_$$.log"
    local prc=0
    (
        cd "$B"
        NOS6_PYTHON="$P" PACK_INCLUDE_VTP="$PACK_INCLUDE_VTP" PACK_LIMIT_BYTES="$PACK_LIMIT_BYTES" \
            bash "$B/cluster/pack_article_validation.sh" "$ptag" "${existing[@]}"
    ) > "$tmplog" 2>&1 || prc=$?
    mv -f "$tmplog" "$META/pack_${ptag}.log" 2>/dev/null || true
    if (( prc != 0 )); then
        echo "WARNING: pack_article_validation.sh rc=$prc for $ptag (see $META/pack_${ptag}.log)" >&2
        return 0
    fi
    echo "ARCHIVE READY (do NOT unpack on work PC): $B/transfer_${ptag}/"
}

TASK_STATUS=1
TASK_NOTE="started"
START_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FINALIZED=0
ACTIVE_PID=""

on_term() {
    echo "[SIGNAL] Received SIGTERM (approaching walltime limit) in task $TASK ($STAGE/$TASK_LABEL)" >&2
    TASK_STATUS=124
    TASK_NOTE="terminated_before_walltime"
    if [[ -n "$ACTIVE_PID" ]]; then
        kill -TERM "$ACTIVE_PID" 2>/dev/null || true
        sleep 2
        kill -KILL "$ACTIVE_PID" 2>/dev/null || true
    fi
    exit 124
}

finalize() {
    local exit_rc=$?
    if (( FINALIZED == 1 )); then
        return 0
    fi
    FINALIZED=1
    set +e
    if (( TASK_STATUS == 1 && exit_rc != 0 )); then
        TASK_STATUS=$exit_rc
    fi
    local end_utc
    end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    local mfile="$DONE_DIR/task_$(printf '%02d' "$TASK").json"
    "$P" - "$mfile" "$JOB_ID" "$TASK" "$STAGE" "$TASK_LABEL" "$TASK_STATUS" "$TASK_NOTE" "$START_UTC" "$end_utc" "$CORES" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
data = {
    "job_id": sys.argv[2],
    "task_id": int(sys.argv[3]),
    "stage": sys.argv[4],
    "label": sys.argv[5],
    "exit_code": int(sys.argv[6]),
    "note": sys.argv[7],
    "start_utc": sys.argv[8],
    "end_utc": sys.argv[9],
    "cores": int(sys.argv[10]),
}
tmp = p.with_suffix(".json.tmp")
tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
tmp.replace(p)
PY

    if acquire_lock "$META/finalize.lock" 600; then
        # 1) Per-stage collection + optional per-stage mail archive
        if stage_all_done "$STAGE_START" "$STAGE_END"; then
            run_stage_collect_if_applicable "$STAGE"
            if [[ "$PACK_EACH_STAGE" == "1" && ! -f "$META/packed_${STAGE}" ]]; then
                touch "$META/packed_${STAGE}"
                pack_safe "val_${JOB_ID}_${STAGE}" "${ROOT_REL}/${STAGE}" "${ROOT_REL}/_meta"
            fi
        fi

        # 2) Final combined campaign summary + mail archive when the very last task completes
        local done_count
        done_count=$(find "$DONE_DIR" -maxdepth 1 -type f -name 'task_*.json' | wc -l | tr -d ' ')
        if (( done_count >= EXPECTED_TOTAL )) && [[ ! -f "$META/packed_all" ]]; then
            touch "$META/packed_all"
            for st in 02_grid_a30 03_grid_a45 05_fixed_shape_m15; do
                run_stage_collect_if_applicable "$st"
            done
            "$P" - "$DONE_DIR" "$ROOT/campaign_summary.json" "$ROOT/campaign_summary.txt" "$JOB_ID" "$EXPECTED_TOTAL" <<'PY'
import datetime, json, pathlib, sys
done_dir = pathlib.Path(sys.argv[1])
rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(done_dir.glob("task_*.json"))]
rows.sort(key=lambda r: r["task_id"])
ok = sum(1 for r in rows if r["exit_code"] == 0 and r["note"] != "skipped")
skipped = sum(1 for r in rows if r["note"] == "skipped")
failed = [r for r in rows if r["exit_code"] != 0]
summary = {
    "job_id": sys.argv[4],
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "expected_tasks": int(sys.argv[5]),
    "recorded_tasks": len(rows),
    "ok_tasks": ok,
    "skipped_tasks": skipped,
    "failed_tasks": len(failed),
    "tasks": rows,
}
pathlib.Path(sys.argv[2]).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
lines = [
    f"Campaign job_id={sys.argv[4]} | recorded={len(rows)}/{sys.argv[5]} | ok={ok} | skipped={skipped} | failed={len(failed)}",
    "",
    f"{'ID':>3} {'STAGE':<20} {'LABEL':<24} {'RC':>4}  NOTE",
]
for r in rows:
    lines.append(f"{r['task_id']:>3} {r['stage']:<20} {r['label']:<24} {r['exit_code']:>4}  {r['note']}")
pathlib.Path(sys.argv[3]).write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
            pack_safe "val_${JOB_ID}_all" "${ROOT_REL}"
        fi
        release_lock "$META/finalize.lock"
    fi
}

trap on_term TERM
trap finalize EXIT

# Load OpenFOAM unless running in dry-test mock mode (NOS6_SKIP_MODULE=1)
if [[ "${NOS6_SKIP_MODULE:-0}" != "1" ]] && command -v module >/dev/null 2>&1; then
    module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
elif [[ "${NOS6_SKIP_MODULE:-0}" != "1" ]]; then
    # Source environment-modules init if non-login shell hides `module`
    if [[ -f /etc/profile.d/modules.sh ]]; then
        # shellcheck disable=SC1091
        source /etc/profile.d/modules.sh
        module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
    fi
fi
export OMP_NUM_THREADS=1
export NOS6_PYTHON="$P"

echo "=== val_all | job=${JOB_ID} | task=${TASK}/${EXPECTED_TOTAL} | stage=${STAGE} | label=${TASK_LABEL} | cores=${CORES} ==="

# Optional test hook for mock execution without OpenFOAM
if [[ -n "${NOS6_MOCK_RUNNER:-}" ]]; then
    rc=0
    "$NOS6_MOCK_RUNNER" "$ROOT" "$TASK" "$STAGE" "$TASK_LABEL" "$CORES" || rc=$?
    TASK_STATUS=$rc
    TASK_NOTE=$( (( rc == 0 )) && echo "mock_ok" || echo "mock_failed" )
    exit "$rc"
fi

run_checked() {
    "$@" &
    ACTIVE_PID=$!
    local rc=0
    wait "$ACTIVE_PID" || rc=$?
    ACTIVE_PID=""
    return "$rc"
}

ret=0

case "$STAGE" in
    01_urans49)
        if [[ ! -f "$REF9121/continuation_report.json" ]]; then
            echo "[SKIP] Missing $REF9121/continuation_report.json — skipping 01_urans49/$TASK_LABEL."
            TASK_STATUS=0
            TASK_NOTE="skipped"
            exit 0
        fi
        DT=(0.002 0.001 0.001)
        CO=(0.5 0.25 0.25)
        OUTER=(2 2 4)
        W="$ROOT/01_urans49/$TASK_LABEL"
        mkdir -p "$(dirname "$W")"
        "$P" "$B/coupled/fixed_urans.py" prepare "$REF9121" "$W" \
            --duration 2 --average-start 1 \
            --max-dt "${DT[$TASK]}" --max-co "${CO[$TASK]}" --outer "${OUTER[$TASK]}" \
            --cores "$CORES" || ret=$?
        if (( ret == 0 )); then
            cd "$W"
            run_checked decomposePar -force > log.decomposePar 2>&1 || ret=$?
            if (( ret == 0 )); then
                run_checked mpirun -np "$CORES" pimpleFoam -parallel > log.pimpleFoam 2>&1 || ret=$?
            fi
            if (( ret == 0 )); then
                run_checked reconstructPar -latestTime > log.reconstructPar 2>&1 || ret=$?
            fi
            rm -rf processor*
            "$P" "$B/coupled/fixed_urans.py" audit "$W" --status "$ret" || ret=$?
        fi
        ;;

    02_grid_a30|03_grid_a45)
        if [[ "$STAGE" == "02_grid_a30" ]]; then
            SRC="$SERIES/a30"; IDX=$((TASK - 3))
        else
            SRC="$SERIES/a45"; IDX=$((TASK - 11))
        fi
        W="$ROOT/$STAGE/$TASK_LABEL"
        mkdir -p "$ROOT/$STAGE"
        run_checked "$P" "$B/coupled/article_validation.py" grid-lt "$SRC" "$IDX" "$W" \
            --iterations "$GRID_ITERS" --pressure-gradient "$PGRAD" || ret=$?
        ;;

    04_urans_angles)
        ANGS=(15 45 50)
        A=${ANGS[$((TASK - 19))]}
        SRC="$SERIES/$(printf 'a%02d' "$A")"
        W="$ROOT/04_urans_angles/$TASK_LABEL"
        HELPER="$B/coupled/article_validation.py"
        mkdir -p "$ROOT/04_urans_angles"
        "$P" "$HELPER" urans-prepare "$SRC" "$W" \
            --mesh "$URANS_MESH" --duration "$URANS_DURATION" --average-start "$URANS_AVG_START" \
            --max-dt "$URANS_MAX_DT" --max-co "$URANS_MAX_CO" --outer "$URANS_OUTER" \
            --non-ortho "$URANS_NON_ORTHO" --warmup "$URANS_WARMUP" --warmup-relax "$URANS_WARMUP_RELAX" \
            --turbulence-length "$URANS_LT" --cores "$CORES" --pressure-gradient "$PGRAD" || ret=$?
        if (( ret == 0 )); then
            cd "$W"
            run_checked blockMesh > log.blockMesh 2>&1 || ret=$?
            if (( ret == 0 )); then run_checked snappyHexMesh -overwrite > log.snappyHexMesh 2>&1 || ret=$?; fi
            if (( ret == 0 )); then
                cp constant/polyMesh/boundary boundary.beforeSplit
                run_checked splitMeshRegions -largestOnly -overwrite > log.split 2>&1 || ret=$?
            fi
            if (( ret == 0 )); then
                cp constant/polyMesh/boundary boundary.afterSplit
                checkMesh -allTopology -allGeometry > log.checkMesh 2>&1 || true
                "$P" "$HELPER" urans-check-mesh constant/polyMesh/boundary > log.baffleCheck 2>&1 || ret=$?
            fi
            if (( ret == 0 && URANS_WARMUP > 0 )); then
                run_checked decomposePar -force > log.decomposeWarmup 2>&1 || ret=$?
                if (( ret == 0 )); then
                    run_checked mpirun -np "$CORES" simpleFoam -parallel > log.simpleFoam.warmup 2>&1 || ret=$?
                fi
                if (( ret == 0 )); then
                    run_checked reconstructPar -latestTime > log.reconstructWarmup 2>&1 || ret=$?
                fi
                rm -rf processor*
                if (( ret == 0 )); then
                    "$P" "$HELPER" urans-activate "$W" --warmup-time "$URANS_WARMUP" || ret=$?
                fi
            elif (( ret == 0 )); then
                "$P" "$HELPER" urans-activate "$W" || ret=$?
            fi
            if (( ret == 0 )); then run_checked decomposePar -force > log.decomposePar 2>&1 || ret=$?; fi
            if (( ret == 0 )); then run_checked mpirun -np "$CORES" pimpleFoam -parallel > log.pimpleFoam 2>&1 || ret=$?; fi
            if (( ret == 0 )); then run_checked reconstructPar -latestTime > log.reconstructPar 2>&1 || ret=$?; fi
            rm -rf processor*
            "$P" "$HELPER" urans-audit "$W" --status "$ret" || ret=$?
        fi
        ;;

    05_fixed_shape_m15)
        FS_IDX=$((TASK - 22))
        FS_ROOT="$ROOT/05_fixed_shape_m15"
        SETUP="$FS_ROOT/setup"
        mkdir -p "$FS_ROOT/cases"
        if [[ ! -f "$META/fs_setup.ready" ]]; then
            if acquire_lock "$META/fs_setup.lock" 600; then
                if [[ ! -f "$META/fs_setup.ready" ]]; then
                    "$P" "$B/coupled/fixed_shape_study.py" prepare "$SERIES" "$SETUP" \
                        --iterations="$FIXED_SHAPE_ITERS" --mesh-factor="$FIXED_SHAPE_MESH" || ret=$?
                    if (( ret == 0 )); then
                        touch "$META/fs_setup.ready"
                    fi
                fi
                release_lock "$META/fs_setup.lock"
            else
                ret=1
            fi
        fi
        if (( ret == 0 )); then
            test -f "$SETUP/manifest.json" || { echo "Missing $SETUP/manifest.json" >&2; ret=1; }
        fi
        if (( ret == 0 )); then
            run_checked "$P" "$B/coupled/fixed_shape_study.py" run \
                "$SETUP/manifest.json" "$FS_IDX" "$FS_ROOT/cases" || ret=$?
        fi
        ;;

    06_refine_45_50)
        A=$((45 + TASK - 43))
        W="$ROOT/06_refine_45_50/$(printf 'a%02d' "$A")"
        mkdir -p "$(dirname "$W")"
        mkdir "$W"
        cp -a "$B/coupled" "$W/code"
        mkdir -p "$W/pics"
        cd "$W"
        "$P" - <<'PY'
import hashlib, json, pathlib
p = pathlib.Path("code")
files = {str(f.relative_to(p)): hashlib.sha256(f.read_bytes()).hexdigest()
         for f in sorted(p.rglob("*"))
         if f.is_file() and f.suffix in {".py", ".cpp", ".h", ".txt"} and "__pycache__" not in f.parts}
pathlib.Path("source_sha256.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8")
PY
        run_checked "$P" "$W/code/cs.py" nos6_held 0 0 "$REFINE_ITERS" "$REFINE_PASSES" \
            --patch=nos6,cords,validation_flags \
            --cord-mm=3.2 --cord-cd=1.2 \
            --угол="$A" --полотнищ=96 --шаг=4 --сдвиг=0.02 \
            --attitude=legacy --shape-tol=0.03 --cx-tol=0.003 \
            --mz-tol=0.001 --mz-rel-tol=0.02 \
            --mesh="$REFINE_MESH" --relax="$REFINE_RELAX" --non-ortho="$REFINE_NON_ORTHO" \
            --turbulence-length="$REFINE_LT" --pressure-gradient="$PGRAD" \
            --write-yplus --write-checkmesh --all-passes \
            --V=30 --nu=1.46e-5 > solve.log 2>&1 || ret=$?
        [[ -f "$W/code/check_surface_pairs.py" ]] && "$P" "$W/code/check_surface_pairs.py" "$W" > surface_pairs_audit.txt 2>&1 || true
        "$P" "$W/code/article_validation.py" check-intersections "$W" > self_intersection_stdout.json 2>&1 || true
        if [[ -s out/nos6_held.json ]]; then
            "$P" "$W/code/nos6_results.py" case "$W" --speed=30 --wake=1 --gif=off || true
        fi
        ;;

    07_collapse_51_53)
        A=$((51 + TASK - 49))
        W="$ROOT/07_collapse_51_53/$(printf 'a%02d' "$A")"
        mkdir -p "$(dirname "$W")"
        mkdir "$W"
        cp -a "$B/coupled" "$W/code"
        mkdir -p "$W/pics"
        cd "$W"
        "$P" - "$A" "$COLLAPSE_MESH" "$COLLAPSE_RELAX" "$COLLAPSE_NON_ORTHO" "$COLLAPSE_LT" <<'PY'
import hashlib, json, pathlib, sys
p = pathlib.Path("code")
files = {str(f.relative_to(p)): hashlib.sha256(f.read_bytes()).hexdigest()
         for f in sorted(p.rglob("*"))
         if f.is_file() and f.suffix in {".py", ".cpp", ".h", ".txt"} and "__pycache__" not in f.parts}
pathlib.Path("source_sha256.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8")
pathlib.Path("probe_meta.json").write_text(json.dumps({
    "study": "diagnostic_static_equilibrium_boundary",
    "angle_deg": int(sys.argv[1]),
    "mesh_factor": float(sys.argv[2]),
    "relax": float(sys.argv[3]),
    "non_ortho": int(sys.argv[4]),
    "turbulence_length_m": float(sys.argv[5]),
    "scope": "Diagnostic loss-of-equilibrium check near alpha_c ~ 51-52 deg. NOT dynamic collapse simulation.",
}, indent=2) + "\n", encoding="utf-8")
PY
        run_checked "$P" "$W/code/cs.py" nos6_held 0 0 "$COLLAPSE_ITERS" "$COLLAPSE_PASSES" \
            --patch=nos6,cords,validation_flags \
            --cord-mm=3.2 --cord-cd=1.2 \
            --угол="$A" --полотнищ=96 --шаг=4 --сдвиг=0.02 \
            --attitude=legacy --shape-tol=0.03 --cx-tol=0.003 \
            --mz-tol=0.001 --mz-rel-tol=0.02 \
            --mesh="$COLLAPSE_MESH" --relax="$COLLAPSE_RELAX" --non-ortho="$COLLAPSE_NON_ORTHO" \
            --turbulence-length="$COLLAPSE_LT" --pressure-gradient="$PGRAD" \
            --write-yplus --write-checkmesh --all-passes \
            --V=30 --nu=1.46e-5 > solve.log 2>&1 || ret=$?
        [[ -f "$W/code/check_surface_pairs.py" ]] && "$P" "$W/code/check_surface_pairs.py" "$W" > surface_pairs_audit.txt 2>&1 || true
        "$P" "$W/code/article_validation.py" check-intersections "$W" > self_intersection_stdout.json 2>&1 || true
        ;;
esac

TASK_STATUS=$ret
if (( ret == 0 )); then
    TASK_NOTE="ok"
else
    TASK_NOTE="failed_rc_${ret}"
fi
echo "=== DONE task=${TASK} (${STAGE}/${TASK_LABEL}) | rc=${ret} ==="
exit "$ret"
