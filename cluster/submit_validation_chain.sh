#!/usr/bin/env bash
# Submit all article validation stages strictly SEQUENTIALLY (afterany chain),
# never exceeding MAX_NODES (default 3) x CORES (default 72) = 216 cores total,
# and automatically pack mail-ready <= 32 MB archives (per stage + final combined).
#
# Usage from repository root (~/porousDisk_bundle):
#   bash cluster/submit_validation_chain.sh --dry-run      # preview without submitting
#   bash cluster/submit_validation_chain.sh                # full chain (stages 1..7 + archive)
#   bash cluster/submit_validation_chain.sh --wave1        # only Wave 1 (stages 1..5 + archive)
#   bash cluster/submit_validation_chain.sh my_tag         # custom tag for folder/archive names
#
# Key environment overrides:
#   NOS6_PYTHON=/home/016/apps/dashboard/anaconda3/bin/python
#   NOS6_PARTITION=compute1     NOS6_MAX_NODES=3       NOS6_CORES=72
#   NOS6_SERIES=run/nos6wall/8928
#   NOS6_REF_9121=run/fixed_cfd_continue/9121
#   INCLUDE_URANS49=auto|1|0    INCLUDE_GRID_A30=1|0   INCLUDE_GRID_A45=1|0
#   INCLUDE_URANS_ANGLES=1|0    INCLUDE_FIXED_SHAPE=1|0
#   INCLUDE_REFINE_45_50=1|0    INCLUDE_COLLAPSE_51_53=1|0
#   GRID_ITERS=4000             FIXED_SHAPE_ITERS=2000 FIXED_SHAPE_MESH=1.5
#   REFINE_ARRAY=45-50          REFINE_ITERS=3000      REFINE_PASSES=12
#   COLLAPSE_ARRAY=51-53        COLLAPSE_ITERS=2000    COLLAPSE_PASSES=10
#   PACK_EACH_STAGE=1|0         PACK_INCLUDE_VTP=1|0   PACK_LIMIT_BYTES=32000000
set -euo pipefail

DRY_RUN=0
WAVE1_ONLY=0
CUSTOM_TAG=""
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --wave1)   WAVE1_ONLY=1 ;;
        --all)     WAVE1_ONLY=0 ;;
        -h|--help)
            sed -n '2,25p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        -*)
            printf 'Unknown option: %s\n' "$arg" >&2
            exit 2
            ;;
        *)
            if [[ -n "$CUSTOM_TAG" ]]; then
                printf 'Unexpected extra argument: %s\n' "$arg" >&2
                exit 2
            fi
            CUSTOM_TAG=$arg
            ;;
    esac
done

TAG=${CUSTOM_TAG:-val_$(date +%Y%m%d_%H%M%S)}
if [[ ! "$TAG" =~ ^[A-Za-z0-9_.-]+$ ]]; then
    printf 'Invalid TAG (use letters, digits, _, ., -): %s\n' "$TAG" >&2
    exit 2
fi

B=$(pwd -P)
PARTITION=${NOS6_PARTITION:-compute1}
MAX_NODES=${NOS6_MAX_NODES:-3}
CORES=${NOS6_CORES:-72}
SERIES=${NOS6_SERIES:-run/nos6wall/8928}
REF_9121=${NOS6_REF_9121:-run/fixed_cfd_continue/9121}
P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
SBATCH_BIN=${NOS6_SBATCH:-sbatch}

INCLUDE_URANS49=${INCLUDE_URANS49:-auto}
INCLUDE_GRID_A30=${INCLUDE_GRID_A30:-1}
INCLUDE_GRID_A45=${INCLUDE_GRID_A45:-1}
INCLUDE_URANS_ANGLES=${INCLUDE_URANS_ANGLES:-1}
INCLUDE_FIXED_SHAPE=${INCLUDE_FIXED_SHAPE:-1}
if (( WAVE1_ONLY == 1 )); then
    INCLUDE_REFINE_45_50=${INCLUDE_REFINE_45_50:-0}
    INCLUDE_COLLAPSE_51_53=${INCLUDE_COLLAPSE_51_53:-0}
else
    INCLUDE_REFINE_45_50=${INCLUDE_REFINE_45_50:-1}
    INCLUDE_COLLAPSE_51_53=${INCLUDE_COLLAPSE_51_53:-1}
fi

GRID_ITERS=${GRID_ITERS:-4000}
GRID_PGRAD=${NOS6_PGRAD:-default}
URANS_ANGLES_STR=${NOS6_URANS_ANGLES:-"15 45 50"}
URANS_MESH=${NOS6_URANS_MESH:-1.5}
URANS_NON_ORTHO=${NOS6_URANS_NON_ORTHO:-2}
URANS_LT=${NOS6_URANS_LT:-1.24}
FIXED_SHAPE_MESH=${FIXED_SHAPE_MESH:-1.5}
FIXED_SHAPE_ITERS=${FIXED_SHAPE_ITERS:-2000}
REFINE_ARRAY=${REFINE_ARRAY:-45-50}
REFINE_MESH=${REFINE_MESH:-1.5}
REFINE_RELAX=${REFINE_RELAX:-0.5}
REFINE_NON_ORTHO=${REFINE_NON_ORTHO:-2}
REFINE_LT=${REFINE_LT:-1.24}
REFINE_ITERS=${REFINE_ITERS:-3000}
REFINE_PASSES=${REFINE_PASSES:-12}
COLLAPSE_ARRAY=${COLLAPSE_ARRAY:-51-53}
COLLAPSE_MESH=${COLLAPSE_MESH:-1.5}
COLLAPSE_RELAX=${COLLAPSE_RELAX:-0.5}
COLLAPSE_NON_ORTHO=${COLLAPSE_NON_ORTHO:-2}
COLLAPSE_LT=${COLLAPSE_LT:-1.24}
COLLAPSE_ITERS=${COLLAPSE_ITERS:-2000}
COLLAPSE_PASSES=${COLLAPSE_PASSES:-10}

PACK_EACH_STAGE=${PACK_EACH_STAGE:-1}
PACK_INCLUDE_VTP=${PACK_INCLUDE_VTP:-1}
PACK_LIMIT_BYTES=${PACK_LIMIT_BYTES:-32000000}

[[ "$MAX_NODES" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid NOS6_MAX_NODES=$MAX_NODES" >&2; exit 2; }
[[ "$CORES" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid NOS6_CORES=$CORES" >&2; exit 2; }
[[ "$PACK_LIMIT_BYTES" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid PACK_LIMIT_BYTES=$PACK_LIMIT_BYTES" >&2; exit 2; }

if [[ ! -x "$P" ]]; then
    if (( DRY_RUN == 1 )) && command -v python3 >/dev/null 2>&1; then
        P=$(command -v python3)
    else
        echo "Python not executable: $P (set NOS6_PYTHON)" >&2
        exit 2
    fi
fi

# Verify required repo scripts
for req in \
    coupled/article_validation.py \
    coupled/validation_flags.py \
    cluster/pack_article_validation.sh; do
    [[ -f "$B/$req" ]] || { echo "Missing required file (run from repo root): $req" >&2; exit 2; }
done

# Auto-detect 9121 reference for Stage 1
if [[ "$INCLUDE_URANS49" == "auto" ]]; then
    if [[ -f "$B/$REF_9121/continuation_report.json" && -f "$B/cluster/fixed_urans.slurm" && -f "$B/coupled/fixed_urans.py" ]]; then
        INCLUDE_URANS49=1
    else
        echo "[INFO] Stage 1 (urans49) skipped: $REF_9121/continuation_report.json or fixed_urans not found."
        INCLUDE_URANS49=0
    fi
elif [[ "$INCLUDE_URANS49" == "1" ]]; then
    [[ -f "$B/$REF_9121/continuation_report.json" ]] || { echo "Missing: $REF_9121/continuation_report.json" >&2; exit 2; }
    [[ -f "$B/cluster/fixed_urans.slurm" && -f "$B/coupled/fixed_urans.py" ]] || { echo "Missing fixed_urans files" >&2; exit 2; }
fi

if [[ "$INCLUDE_GRID_A30" == "1" ]]; then
    [[ -f "$B/$SERIES/a30/out/nos6_held.json" ]] || { echo "Missing: $SERIES/a30/out/nos6_held.json" >&2; exit 2; }
    [[ -f "$B/cluster/article_grid_lt_study.slurm" ]] || { echo "Missing cluster/article_grid_lt_study.slurm" >&2; exit 2; }
fi
if [[ "$INCLUDE_GRID_A45" == "1" ]]; then
    [[ -f "$B/$SERIES/a45/out/nos6_held.json" ]] || { echo "Missing: $SERIES/a45/out/nos6_held.json" >&2; exit 2; }
    [[ -f "$B/cluster/article_grid_lt_study.slurm" ]] || { echo "Missing cluster/article_grid_lt_study.slurm" >&2; exit 2; }
fi
if [[ "$INCLUDE_URANS_ANGLES" == "1" ]]; then
    read -r -a URANS_ANGLES_ARR <<< "$URANS_ANGLES_STR"
    (( ${#URANS_ANGLES_ARR[@]} > 0 )) || { echo "Empty NOS6_URANS_ANGLES" >&2; exit 2; }
    for a in "${URANS_ANGLES_ARR[@]}"; do
        atag=$(printf 'a%02d' "$a")
        [[ -f "$B/$SERIES/$atag/out/nos6_held.json" ]] || { echo "Missing: $SERIES/$atag/out/nos6_held.json" >&2; exit 2; }
    done
    [[ -f "$B/cluster/article_urans_angles.slurm" ]] || { echo "Missing cluster/article_urans_angles.slurm" >&2; exit 2; }
fi
if [[ "$INCLUDE_FIXED_SHAPE" == "1" ]]; then
    for a in 00 05 10 15 20 25 30 35 40 45 50; do
        [[ -f "$B/$SERIES/a${a}/out/nos6_held.json" ]] || { echo "Missing: $SERIES/a${a}/out/nos6_held.json" >&2; exit 2; }
    done
    [[ -f "$B/cluster/fixed_shape_study.slurm" && -f "$B/cluster/collect_fixed_shape_study.slurm" ]] || {
        echo "Missing fixed_shape_study Slurm scripts" >&2; exit 2;
    }
fi
if [[ "$INCLUDE_REFINE_45_50" == "1" ]]; then
    [[ -f "$B/cluster/nos6_wall_refine_m15.slurm" ]] || { echo "Missing cluster/nos6_wall_refine_m15.slurm" >&2; exit 2; }
fi
if [[ "$INCLUDE_COLLAPSE_51_53" == "1" ]]; then
    [[ -f "$B/cluster/nos6_collapse_boundary.slurm" ]] || { echo "Missing cluster/nos6_collapse_boundary.slurm" >&2; exit 2; }
fi

if (( DRY_RUN == 0 )); then
    command -v "$SBATCH_BIN" >/dev/null 2>&1 || { echo "sbatch not found: $SBATCH_BIN" >&2; exit 2; }
fi

CHAIN_DIR="$B/run/validation_chains/$TAG"
CHAIN_REL="run/validation_chains/$TAG"
if [[ -e "$CHAIN_DIR" ]]; then
    echo "Refusing to overwrite existing chain folder: $CHAIN_DIR" >&2
    exit 2
fi
if (( DRY_RUN == 0 )); then
    mkdir -p "$CHAIN_DIR"
fi

PREV_JOB=""
FAKE_ID=99000
ALL_JOBS=()
PACK_PATHS=()
STAGE_RECORDS=()

submit_job() {
    local -a args=("--parsable" "--chdir=$B" "-p" "$PARTITION")
    if [[ -n "$PREV_JOB" ]]; then
        args+=("--dependency=afterany:${PREV_JOB}")
    fi
    args+=("$@")
    if (( DRY_RUN == 1 )); then
        FAKE_ID=$((FAKE_ID + 1))
        printf '[DRY-RUN] job=%s | %s' "$FAKE_ID" "$SBATCH_BIN" >&2
        printf ' %q' "${args[@]}" >&2
        printf '\n' >&2
        LAST_JOB="$FAKE_ID"
    else
        local raw
        raw=$("$SBATCH_BIN" "${args[@]}")
        LAST_JOB=${raw%%;*}
        if [[ ! "$LAST_JOB" =~ ^[0-9]+$ ]]; then
            echo "Unexpected sbatch output: $raw" >&2
            exit 2
        fi
    fi
    PREV_JOB="$LAST_JOB"
    ALL_JOBS+=("$LAST_JOB")
}

write_pack_script() {
    local script_path=$1
    local pack_tag=$2
    shift 2
    local -a targets=("$@")
    cat > "$script_path" <<EOF
#!/bin/bash
set -euo pipefail
cd "$B"
export NOS6_PYTHON="$P"
export PACK_INCLUDE_VTP="$PACK_INCLUDE_VTP"
export PACK_LIMIT_BYTES="$PACK_LIMIT_BYTES"

STATUS_FILE="$CHAIN_DIR/status_${pack_tag}.txt"
{
    printf 'pack_tag=%s\n' "$pack_tag"
    printf 'timestamp_utc=%s\n' "\$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "\$STATUS_FILE"

EXISTING=("$CHAIN_REL")
MISSING=()
EOF
    for t in "${targets[@]}"; do
        printf 'if [[ -e %q ]]; then EXISTING+=(%q); else MISSING+=(%q); fi\n' "$t" "$t" "$t" >> "$script_path"
    done
    cat >> "$script_path" <<EOF
{
    printf 'existing_count=%s\n' "\${#EXISTING[@]}"
    printf 'missing_count=%s\n' "\${#MISSING[@]}"
    for p in "\${EXISTING[@]}"; do printf 'EXISTING: %s\n' "\$p"; done
    for p in "\${MISSING[@]}"; do printf 'MISSING : %s\n' "\$p"; done
    if command -v sacct >/dev/null 2>&1; then
        printf '\n--- sacct snapshot ---\n'
        sacct -j "$(IFS=,; echo "${ALL_JOBS[*]}")" --format=JobID,JobName%18,State%12,ExitCode,Elapsed,AllocNodes,AllocCPUS -P 2>/dev/null || true
    fi
} >> "\$STATUS_FILE"

if (( \${#EXISTING[@]} <= 1 )); then
    echo "WARNING: no calculation output directories exist yet for ${pack_tag}; packing chain metadata only."
fi
if [[ -e "$B/transfer_${pack_tag}" ]]; then
    mv "$B/transfer_${pack_tag}" "$B/transfer_${pack_tag}.prev_\$(date +%s)"
fi
bash "$B/cluster/pack_article_validation.sh" "$pack_tag" "\${EXISTING[@]}"
echo "READY FOR EMAIL (do NOT unpack on work PC): $B/transfer_${pack_tag}/"
ls -lh "$B/transfer_${pack_tag}/"
EOF
    chmod +x "$script_path"
}

schedule_stage_pack() {
    local stage_label=$1
    local rel_path=$2
    if [[ "$PACK_EACH_STAGE" != "1" ]]; then
        return 0
    fi
    local ptag="${TAG}_${stage_label}"
    local pscript="$CHAIN_DIR/pack_${stage_label}.sh"
    if (( DRY_RUN == 0 )); then
        write_pack_script "$pscript" "$ptag" "$rel_path"
    fi
    submit_job -J "pack_${stage_label}" -N 1 -n 1 -t 01:00:00 -o "%x-%j.out" "$pscript"
    STAGE_RECORDS+=("pack_${stage_label}|${LAST_JOB}|transfer_${ptag}")
}

printf '=== Validation chain: %s ===\n' "$TAG"
printf 'Resource cap : strictly sequential (afterany), <= %s node(s) x %s core(s) = %s cores\n' \
    "$MAX_NODES" "$CORES" "$((MAX_NODES * CORES))"
printf 'Partition    : %s | Python: %s\n' "$PARTITION" "$P"
printf 'Pack limit   : %s B per outer .zip | include_vtp=%s | pack_each_stage=%s\n' \
    "$PACK_LIMIT_BYTES" "$PACK_INCLUDE_VTP" "$PACK_EACH_STAGE"

# Stage 1: URANS 49 deg (from 9121/2000)
if [[ "$INCLUDE_URANS49" == "1" ]]; then
    submit_job -N 1 -n "$CORES" --array="0-2%${MAX_NODES}" \
        --export="ALL,NOS6_DIAG_PYTHON=${P}" \
        "$B/cluster/fixed_urans.slurm" "$REF_9121"
    J_U49=$LAST_JOB
    R_U49="run/fixed_urans/${J_U49}"
    PACK_PATHS+=("$R_U49")
    STAGE_RECORDS+=("01_urans49|${J_U49}|${R_U49}")
    schedule_stage_pack "01_urans49" "$R_U49"
fi

# Stage 2: Grid convergence + relax 0.5 + nonOrtho 2 + L_t at alpha=30 deg
if [[ "$INCLUDE_GRID_A30" == "1" ]]; then
    submit_job -N 1 -n "$CORES" --array="0-7%${MAX_NODES}" \
        --export="ALL,NOS6_PYTHON=${P}" \
        "$B/cluster/article_grid_lt_study.slurm" "$SERIES/a30" "$GRID_ITERS" "$GRID_PGRAD"
    J_G30=$LAST_JOB
    R_G30="run/article_grid_lt/${J_G30}_a30"
    PACK_PATHS+=("$R_G30")
    STAGE_RECORDS+=("02_grid_a30|${J_G30}|${R_G30}")
    submit_job -J "collect_g30" -N 1 -n 1 -t 00:30:00 -o "%x-%j.out" \
        --wrap="\"$P\" \"$B/coupled/article_validation.py\" collect-grid-lt \"$B/$R_G30\""
    STAGE_RECORDS+=("02_collect_g30|${LAST_JOB}|${R_G30}/grid_lt_table.csv")
    schedule_stage_pack "02_grid_a30" "$R_G30"
fi

# Stage 3: Grid convergence + relax 0.5 + nonOrtho 2 + L_t at alpha=45 deg
if [[ "$INCLUDE_GRID_A45" == "1" ]]; then
    submit_job -N 1 -n "$CORES" --array="0-7%${MAX_NODES}" \
        --export="ALL,NOS6_PYTHON=${P}" \
        "$B/cluster/article_grid_lt_study.slurm" "$SERIES/a45" "$GRID_ITERS" "$GRID_PGRAD"
    J_G45=$LAST_JOB
    R_G45="run/article_grid_lt/${J_G45}_a45"
    PACK_PATHS+=("$R_G45")
    STAGE_RECORDS+=("03_grid_a45|${J_G45}|${R_G45}")
    submit_job -J "collect_g45" -N 1 -n 1 -t 00:30:00 -o "%x-%j.out" \
        --wrap="\"$P\" \"$B/coupled/article_validation.py\" collect-grid-lt \"$B/$R_G45\""
    STAGE_RECORDS+=("03_collect_g45|${LAST_JOB}|${R_G45}/grid_lt_table.csv")
    schedule_stage_pack "03_grid_a45" "$R_G45"
fi

# Stage 4: General URANS (pimpleFoam) on reference angles from 8928 (default 15, 45, 50 deg)
if [[ "$INCLUDE_URANS_ANGLES" == "1" ]]; then
    U_LAST=$(( ${#URANS_ANGLES_ARR[@]} - 1 ))
    submit_job -N 1 -n "$CORES" --array="0-${U_LAST}%${MAX_NODES}" \
        --export="ALL,NOS6_PYTHON=${P},NOS6_URANS_ANGLES=${URANS_ANGLES_STR},NOS6_URANS_MESH=${URANS_MESH},NOS6_URANS_NON_ORTHO=${URANS_NON_ORTHO},NOS6_URANS_LT=${URANS_LT}" \
        "$B/cluster/article_urans_angles.slurm" "$SERIES"
    J_UA=$LAST_JOB
    R_UA="run/article_urans/${J_UA}"
    PACK_PATHS+=("$R_UA")
    STAGE_RECORDS+=("04_urans_angles|${J_UA}|${R_UA}")
    schedule_stage_pack "04_urans_angles" "$R_UA"
fi

# Stage 5: 21-state frozen vs deformed shape comparison (0..50 deg, mesh=1.5)
if [[ "$INCLUDE_FIXED_SHAPE" == "1" ]]; then
    SETUP_REL="run/fixed_shape_study/setups/${TAG}_m${FIXED_SHAPE_MESH}"
    SETUP_ABS="$B/$SETUP_REL"
    if (( DRY_RUN == 1 )); then
        printf '[DRY-RUN] prepare: %q %q prepare %q %q --iterations=%s --mesh-factor=%s\n' \
            "$P" "$B/coupled/fixed_shape_study.py" "$B/$SERIES" "$SETUP_ABS" \
            "$FIXED_SHAPE_ITERS" "$FIXED_SHAPE_MESH" >&2
    else
        "$P" "$B/coupled/fixed_shape_study.py" prepare "$B/$SERIES" "$SETUP_ABS" \
            --iterations="$FIXED_SHAPE_ITERS" --mesh-factor="$FIXED_SHAPE_MESH"
    fi
    submit_job -N 1 -n "$CORES" --array="0-20%${MAX_NODES}" \
        --export="ALL,NOS6_PYTHON=${P}" \
        "$B/cluster/fixed_shape_study.slurm" "$SETUP_ABS/manifest.json"
    J_FS=$LAST_JOB
    R_FS="run/fixed_shape_study/${J_FS}"
    PACK_PATHS+=("$R_FS" "$SETUP_REL")
    STAGE_RECORDS+=("05_fixed_shape_m15|${J_FS}|${R_FS}")
    submit_job -N 1 -n 1 --cpus-per-task=2 \
        --export="ALL,NOS6_PYTHON=${P}" \
        "$B/cluster/collect_fixed_shape_study.slurm" "$B/$R_FS" "$SETUP_ABS/manifest.json"
    STAGE_RECORDS+=("05_collect_fixed_shape|${LAST_JOB}|${R_FS}/geometry_comparison.json")
    schedule_stage_pack "05_fixed_shape_m15" "$R_FS"
fi

# Stage 6: Coupled angle refinement 45..50 deg (step 1 deg, mesh=1.5, relax=0.5, nonOrtho=2)
if [[ "$INCLUDE_REFINE_45_50" == "1" ]]; then
    submit_job -N 1 -n "$CORES" --array="${REFINE_ARRAY}%${MAX_NODES}" \
        --export="ALL,NOS6_PYTHON=${P},NOS6_MESH=${REFINE_MESH},NOS6_RELAX=${REFINE_RELAX},NOS6_NON_ORTHO=${REFINE_NON_ORTHO},NOS6_LT=${REFINE_LT},NOS6_CFD_ITERS=${REFINE_ITERS},NOS6_PASSES=${REFINE_PASSES}" \
        "$B/cluster/nos6_wall_refine_m15.slurm"
    J_RF=$LAST_JOB
    R_RF="run/nos6wall_refine_m15/${J_RF}"
    PACK_PATHS+=("$R_RF")
    STAGE_RECORDS+=("06_refine_45_50|${J_RF}|${R_RF}")
    schedule_stage_pack "06_refine_45_50" "$R_RF"
fi

# Stage 7: Diagnostic equilibrium-boundary probe 51..53 deg (NOT dynamic collapse 55-60 deg)
if [[ "$INCLUDE_COLLAPSE_51_53" == "1" ]]; then
    submit_job -N 1 -n "$CORES" --array="${COLLAPSE_ARRAY}%${MAX_NODES}" \
        --export="ALL,NOS6_PYTHON=${P},NOS6_MESH=${COLLAPSE_MESH},NOS6_RELAX=${COLLAPSE_RELAX},NOS6_NON_ORTHO=${COLLAPSE_NON_ORTHO},NOS6_LT=${COLLAPSE_LT},NOS6_CFD_ITERS=${COLLAPSE_ITERS},NOS6_PASSES=${COLLAPSE_PASSES}" \
        "$B/cluster/nos6_collapse_boundary.slurm"
    J_CL=$LAST_JOB
    R_CL="run/nos6_collapse_boundary/${J_CL}"
    PACK_PATHS+=("$R_CL")
    STAGE_RECORDS+=("07_collapse_51_53|${J_CL}|${R_CL}")
    schedule_stage_pack "07_collapse_51_53" "$R_CL"
fi

if (( ${#PACK_PATHS[@]} == 0 )); then
    echo "No stages selected; nothing to submit." >&2
    exit 2
fi

# Final Stage: combined mail-ready archive (<= 32 MB outer .zip / numbered parts + SHA256SUMS)
FINAL_TAG="${TAG}_all"
FINAL_SCRIPT="$CHAIN_DIR/pack_all.sh"
if (( DRY_RUN == 0 )); then
    write_pack_script "$FINAL_SCRIPT" "$FINAL_TAG" "${PACK_PATHS[@]}"
fi
submit_job -J "pack_all_${TAG:0:12}" -N 1 -n 1 -t 02:00:00 -o "%x-%j.out" "$FINAL_SCRIPT"
J_PACK_ALL=$LAST_JOB
STAGE_RECORDS+=("99_pack_all|${J_PACK_ALL}|transfer_${FINAL_TAG}")

if (( DRY_RUN == 0 )); then
    "$P" - "$CHAIN_DIR/chain_manifest.json" "$TAG" "$PARTITION" "$MAX_NODES" "$CORES" \
        "$PACK_LIMIT_BYTES" "$PACK_INCLUDE_VTP" "${STAGE_RECORDS[@]}" <<'PY'
import datetime, json, pathlib, sys
out, tag, part = sys.argv[1:4]
max_nodes, cores, limit, inc_vtp = map(int, sys.argv[4:8])
stages = []
for item in sys.argv[8:]:
    name, jid, path = item.split("|", 2)
    stages.append({"stage": name, "job_id": jid, "output": path})
manifest = {
    "tag": tag,
    "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "partition": part,
    "max_concurrent_nodes": max_nodes,
    "cores_per_node": cores,
    "max_total_cores": max_nodes * cores,
    "dependency_mode": "strict sequential afterany",
    "pack_limit_bytes": limit,
    "pack_include_vtp": bool(inc_vtp),
    "stages": stages,
    "cancel_command": "scancel " + " ".join(s["job_id"] for s in stages),
}
pathlib.Path(out).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
    cat > "$CHAIN_DIR/cancel_chain.sh" <<EOF
#!/usr/bin/env bash
scancel ${ALL_JOBS[*]}
EOF
    chmod +x "$CHAIN_DIR/cancel_chain.sh"
fi

printf '\n--- Submitted chain summary ---\n'
printf '%-24s %-10s %s\n' "STAGE" "JOB_ID" "OUTPUT"
for rec in "${STAGE_RECORDS[@]}"; do
    IFS='|' read -r s_name s_id s_out <<< "$rec"
    printf '%-24s %-10s %s\n' "$s_name" "$s_id" "$s_out"
done
printf '\nTotal jobs queued : %s\n' "${#ALL_JOBS[@]}"
printf 'Final archive dir : transfer_%s/\n' "$FINAL_TAG"
if (( DRY_RUN == 0 )); then
    printf 'Manifest saved    : %s/chain_manifest.json\n' "$CHAIN_REL"
    printf 'Cancel all jobs   : bash %s/cancel_chain.sh\n' "$CHAIN_REL"
else
    printf '(DRY-RUN only — nothing was submitted to Slurm.)\n'
fi
