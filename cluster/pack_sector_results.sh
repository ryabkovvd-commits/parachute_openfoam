#!/bin/bash
# Run from the cluster project root. Pass the completed Slurm job ID.
set -euo pipefail

job=${1:-}
if [[ ! $job =~ ^[0-9]+$ ]]; then
    printf 'Usage: bash %s JOB_ID\n' "${0##*/}" >&2
    exit 2
fi
run="run/sector_optimize/$job"
if [[ ! -d "$run/cases" ]]; then
    printf 'Cases not found at %s. Run from the project root.\n' "$run/cases" >&2
    exit 2
fi

dest="sector_transfer_$job"
mkdir "$dest"
archive="$dest/sector_${job}_results.tar.gz"
slurm_log="nos6opt-$job.out"

{
    find "$run" -maxdepth 1 -type f \( -name summary.json -o -name settings.json \) -print0
    if [[ -f $slurm_log ]]; then printf '%s\0' "$slurm_log"; fi
    find "$run/cases" -type f \( -path '*/out/*' -o -name sample.json -o -name driver.log \
        -o -path '*/case/log.*' -o -path '*/case/system/fvSolution' \
        -o -path '*/case/system/controlDict' -o -path '*/case/system/fvSchemes' \
        -o -path '*/fields/nos6_held/pass*/input_shape.npy' \
        -o -path '*/fields/nos6_held/pass*/postProcessing/forces/*' \) -print0

    for case_dir in "$run"/cases/*; do
        fields="$case_dir/fields/nos6_held"
        [[ -d $fields ]] || continue
        shape=$(find "$fields" -mindepth 2 -maxdepth 2 -type f -name input_shape.npy |
                sort -V | tail -n 1)
        [[ -n $shape ]] || continue
        post="${shape%/*}/postProcessing"
        [[ -d "$post/surfacePressure" ]] || continue
        snapshot=$(find "$post/surfacePressure" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' |
                   grep -E '^[0-9]+([.][0-9]+)?$' | sort -g | tail -n 1) || continue
        for candidate in "$post/surfacePressure/$snapshot" "$post/cut/$snapshot" \
                         "$post/sets/streamlines/$snapshot" "$post/cords/$snapshot"; do
            if [[ -d $candidate ]]; then find "$candidate" -type f -print0; fi
        done
    done
} | sort -zu > "$dest/files.nul"

if [[ ! -s "$dest/files.nul" ]]; then
    printf 'No result files found under %s\n' "$run" >&2
    exit 1
fi
tar -czf "$archive" --null -T "$dest/files.nul"
gzip -t "$archive"
tr '\0' '\n' < "$dest/files.nul" > "$dest/files.txt"

if (( $(wc -c < "$archive") > 32000000 )); then
    split -b 32000000 -d -a 3 "$archive" "$archive.part"
    (cd "$dest" && sha256sum "${archive##*/}".part[0-9][0-9][0-9] > SHA256SUMS.txt)
    printf 'Transfer all parts and SHA256SUMS.txt from %s/\n' "$dest"
    ls -lh "$archive".part[0-9][0-9][0-9]
else
    (cd "$dest" && sha256sum "${archive##*/}" > SHA256SUMS.txt)
    printf 'Transfer %s\n' "$archive"
    ls -lh "$archive"
fi
