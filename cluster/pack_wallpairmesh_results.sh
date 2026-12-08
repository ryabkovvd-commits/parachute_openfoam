#!/usr/bin/env bash
# Package a wallpairmesh job. Run with the job ID, or omit it for the newest job.
set -euo pipefail

if (( $# > 1 )) || [[ ${1:-} && ! $1 =~ ^[0-9]+$ ]]; then
    printf 'Usage: bash %s [JOB_ID]\n' "${0##*/}" >&2
    exit 2
fi

probe_path=run/wall_pair_mesh_probe
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=
for candidate in "$PWD" "$PWD/.." "$script_dir" "$script_dir/.."; do
    if [[ -d "$candidate/$probe_path" ]]; then
        root=$candidate
        break
    fi
done
if [[ ! $root ]]; then
    printf 'Cannot find %s. Run from the project root or cluster folder.\n' "$probe_path" >&2
    exit 2
fi
cd -- "$root"

job=${1:-}
if [[ ! $job ]]; then
    job=$(find "$probe_path" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' |
          awk '/^[0-9]+$/' | sort -n | tail -n 1)
fi
run="$probe_path/$job"
if [[ ! $job || ! -d $run ]]; then
    printf 'No wallpairmesh results for job %s under %s.\n' "${job:-<none>}" "$probe_path" >&2
    exit 2
fi

dest="wallpairmesh_transfer_$job"
archive="mesh_probe_$job.tar.gz"
mkdir -- "$dest"
{
    find "$run" -type f \( -name mesh_probe.json -o -name probe_input.json \
        -o -name 'boundary.*Split' -o -name 'log.*' -o -name input_shape.npy \
        -o -name blockMeshDict -o -name snappyHexMeshDict \) -print0
    find . -maxdepth 1 -type f -name "wallpairmesh-${job}_*.out" -print0
} | sort -zu > "$dest/files.nul"

if [[ ! -s $dest/files.nul ]]; then
    printf 'No diagnostics found for job %s.\n' "$job" >&2
    exit 1
fi
tar --null -T "$dest/files.nul" -czf "$dest/$archive"
gzip -t "$dest/$archive"
tr '\0' '\n' < "$dest/files.nul" > "$dest/files.txt"
reports=$(grep -c '/mesh_probe\.json$' "$dest/files.txt" || true)
printf 'Job %s: %s mesh_probe.json files (normally 3).\n' "$job" "$reports"

cd -- "$dest"
if (( $(wc -c < "$archive") > 32000000 )); then
    split -b 32000000 -d -a 3 "$archive" "$archive.part"
    parts=("$archive".part[0-9][0-9][0-9])
    sha256sum "${parts[@]}" > SHA256SUMS.txt
    printf 'Transfer all parts and SHA256SUMS.txt from %s/\n' "$dest"
    ls -lh -- "${parts[@]}"
else
    sha256sum "$archive" > SHA256SUMS.txt
    printf 'Transfer %s/%s and SHA256SUMS.txt\n' "$dest" "$archive"
    ls -lh -- "$archive"
fi
