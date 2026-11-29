#!/bin/bash
#SBATCH -J sectorfixed
#SBATCH -p compute1
#SBATCH --nodes=1
#SBATCH --ntasks=36
#SBATCH --threads-per-core=1
#SBATCH -t 4:00:00
#SBATCH -o %x-%j.out
# From the cluster project root: sbatch cluster/sector_fixed_mesh_check.slurm
set -euo pipefail
root=${SLURM_SUBMIT_DIR:?Submit from the project root}
cd "$root"
probe=${1:-run/wall_pair_mesh_probe/9130/m1.25}
iterations=${2:-2000}
work="run/sector_fixed_mesh_check/${SLURM_JOB_ID:?}"
transfer="sector_fixed_transfer_$SLURM_JOB_ID"
python=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
if [[ ${SLURM_JOB_NUM_NODES:-} != 1 || ${SLURM_NTASKS:-} != 36 ]]; then
    echo 'This check uses one node with 36 MPI ranks.' >&2
    exit 2
fi
"$python" -B -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Set NOS6_PYTHON to Python 3.10 or newer with NumPy")'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p -- "${work%/*}"
mkdir -- "$work"
status=0
"$python" -B -u - "$root" "$probe" "$work" "$iterations" <<'PY' 2>&1 | tee "$work/driver.log" || status=$?
from pathlib import Path
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile

root, probe, work = (Path(p).resolve() for p in sys.argv[1:4])
iterations = int(sys.argv[4])
if iterations < 200 or iterations % 200:
    raise ValueError("Iterations must be a positive multiple of 200")
sys.path.insert(0, str(root / "coupled"))
import numpy as np
import vtp
from check_surface_pairs import diagnose, pressure_folder
from nos6_geometry import closed_circular, export_closed_surface


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare():
    summary = read_json(probe / "mesh_probe.json")
    counts = summary["afterSplit"]
    if (summary["mesh_utility_exit_code"] != 0 or counts["canopy"] <= 0
            or counts["canopy"] != counts["canopy_slave"] or counts["difference"] != 0):
        raise ValueError("The requested probe lacks equal final patch counts")
    source = Path(summary["source_run"]).resolve(strict=True)
    if not source.is_relative_to(root / "run/sector_optimize"):
        raise ValueError("The probe must refer to an optimization case in this project")
    failed_pass = int(summary["failed_pass"])
    failure = read_json(source / "out/nos6_held.failed")
    if (failed_pass != failure["last_completed_pass"] + 1
            or failure["error"] != "Unpaired fabric faces; reject load transfer and inspect mesh"):
        raise ValueError("The probe does not match the recorded pressure-transfer failure")
    history = read_json(source / "out/nos6_held.json")
    row = history[-1]
    if row["pass"] != failed_pass - 1 or row["canopy_model"] != "wall":
        raise ValueError("The source history does not identify the preceding impermeable pass")
    flags = read_json(source / "out/nos6_held_config.json")["physics"]["flags"]
    flags = dict(flags)
    if not {"nos6", "cords", "sector_mixed_pull"}.issubset(flags["--patch"].split(",")):
        raise ValueError("Expected a closed cup with cord drag and sector actuation")

    probe_shape = probe / "input_shape.npy"
    source_shape = source / "fields/nos6_held" / f"pass{failed_pass:02d}" / "input_shape.npy"
    seed = work / "input_shape.npy"
    shutil.copyfile(probe_shape, seed)
    shape_hash = sha256(seed)
    if shape_hash != summary["source_shape_sha256"] or sha256(source_shape) != shape_hash:
        raise ValueError("The probe shape differs from the stored input of the failed pass")
    mesh = closed_circular(row["D0"], row["lines"], gores=row["gores"], rings=row["rings"],
                           line_stride=row["stride"], shear_ratio=row["shear"])
    positions = np.load(seed, allow_pickle=False)
    if positions.shape != mesh.position.shape or not np.isfinite(positions).all():
        raise ValueError("Invalid coordinates for this structural mesh")
    mesh.position = positions
    stl_hash = summary["copied_stl_sha256"]
    probe_stl = probe / "constant/triSurface/canopy.stl"
    if sha256(probe_stl) != stl_hash or stl_hash != summary["source_stl_sha256"]:
        raise ValueError("Probe STL differs from the surface used to build the mesh")
    with tempfile.TemporaryDirectory(dir=work, prefix="verify-surface-") as directory:
        stl = Path(directory) / "canopy.stl"
        export_closed_surface(mesh, stl, subdivide=12)
        if sha256(stl) != stl_hash:
            raise ValueError("The saved shape does not reproduce the exact probe STL")

    poly_mesh = probe / "constant/polyMesh"
    mesh_files = {}
    for name in ("points", "faces", "owner", "neighbour", "boundary"):
        paths = [poly_mesh / (name + suffix) for suffix in ("", ".gz")]
        found = [f for f in paths if f.is_file()]
        if len(found) != 1:
            raise ValueError(f"Missing or ambiguous mesh file: {name}")
        mesh_files[found[0].name] = sha256(found[0])
    if mesh_files.get("boundary") != sha256(probe / "boundary.afterSplit"):
        raise ValueError("The probe boundary differs from the snapshot taken after cleanup")

    # Rest lengths affect structural relaxation. This run uses the actuated geometry as stored.
    actuation = flags.get("--line-take-up-bp")
    for key in ("--line-ids", "--take-up", "--line-take-up-bp", "--mesh", "--mesh-from",
                "--all-passes", "--attitude", "--fixed-shape", "--morph", "--подвижная"):
        flags.pop(key, None)
    flags.update({"--patch": "nos6,cords", "--fixed-shape": True, "--attitude": "legacy",
                  "--mesh-from": str(poly_mesh)})
    args = [key if value is True else f"{key}={value}" for key, value in flags.items() if value is not False]
    command = [sys.executable, "-B", "-u", str(root / "coupled/cs.py"),
               "nos6_held", "0", "0", str(iterations), "1", str(seed), *args]
    shutil.copyfile(probe / "mesh_probe.json", work / "mesh_probe.json")
    shutil.copyfile(probe / "log.checkMesh", work / "probe.log.checkMesh")
    write_json(work / "input.json", dict(source_run=str(source), probe=str(probe),
               source_failed_pass=failed_pass, shape_sha256=shape_hash, stl_sha256=stl_hash,
               background_factor=summary["factor"], patch_counts=counts, mesh_sha256=mesh_files,
               source_line_take_up_bp=actuation, iterations=iterations, command=command,
               scope="fixed-shape steady CFD and pressure transfer only"))
    return command, mesh_files, stl_hash, counts["canopy"]


command, mesh_files, stl_hash, expected_faces = prepare()
ret = subprocess.run(command, cwd=work, check=False).returncode
result = dict(solver_exit_code=ret, CFD_iterations=iterations, scope="fixed-shape pressure-transfer check")
try:
    solved_mesh = work / "case/constant/polyMesh"
    result["same_mesh"] = all(sha256(solved_mesh / name) == value for name, value in mesh_files.items())
    result["same_geometry"] = sha256(work / "case/constant/triSurface/canopy.stl") == stl_hash
    surface = pressure_folder(work, 1, "nos6_held")
    result["pressure_snapshot"] = surface.relative_to(work).as_posix()
    result["last_iteration_reached"] = math.isclose(float(surface.name), iterations, rel_tol=0, abs_tol=1e-8)
    pairs = diagnose(vtp.faces_of(surface / "master.vtp"), vtp.faces_of(surface / "slave.vtp"))
    result["pairs"] = pairs
    result["expected_faces_per_side"] = expected_faces
    result["full_surface_export"] = pairs["master_faces"] == pairs["slave_faces"] == expected_faces
    outcome = work / "out/nos6_held.fixed"
    if outcome.is_file():
        row = read_json(outcome)
        keys = ("cx", "cy", "mz", "force_last_window_range", "moment_last_window_range", "CFD_convergence")
        result["loads"] = {key: row[key] for key in keys if key in row}
    failures = (
        ret != 0, not result["same_mesh"], not result["same_geometry"], not result["last_iteration_reached"],
        not outcome.is_file(), not result["full_surface_export"], not pairs["pair_geometry_pass"],
        not pairs["paired_areas_agree"], not pairs["paired_normals_opposite"],
    )
    result["pressure_transfer_accepted"] = not any(failures)
except (OSError, ValueError, KeyError) as error:
    result.update(pressure_transfer_accepted=False, audit_error=str(error))
write_json(work / "diagnostic.json", result)
print(json.dumps(result, indent=2, ensure_ascii=False))
raise SystemExit(0 if result["pressure_transfer_accepted"] else 1)
PY

payload="$work/transfer_payload"
mkdir -- "$payload" "$transfer"
archive="sector_fixed_${SLURM_JOB_ID}.tar.gz"
find "$work" -type f \( -name input.json -o -name diagnostic.json -o -name input_shape.npy \
    -o -name driver.log -o -name mesh_probe.json -o -name probe.log.checkMesh -o -path '*/out/nos6_held.*' -o -path '*/out/nos6_held_config.json' \
    -o -path '*/case/log.*' -o -path '*/postProcessing/forces/*' \
    -o -path "*/postProcessing/surfacePressure/$iterations/*" \
    -o -path "*/postProcessing/cut/$iterations/*" \) -print0 |
    tar --null -T - -czf "$payload/$archive"

write_bundle() {
    local item=$1 checksum=$2 bundle=$3
    ( cd "$payload" && sha256sum "$item" > "$checksum" )
    tar -C "$payload" -cf "$transfer/$bundle.partial" -- "$item" "$checksum"
    mv -- "$transfer/$bundle.partial" "$transfer/$bundle"
    rm -- "$payload/$checksum"
}

gzip -t "$payload/$archive"
bundle_prefix="sector_fixed_${SLURM_JOB_ID}_transfer"
part_bytes=32000000
if (( $(wc -c < "$payload/$archive") > part_bytes )); then
    split -b "$part_bytes" -d -a 3 "$payload/$archive" "$payload/$archive.part"
    for part_path in "$payload/$archive".part[0-9][0-9][0-9]; do
        part=${part_path##*/}
        suffix=${part##*.}
        write_bundle "$part" "SHA256SUMS.$suffix.txt" "$bundle_prefix.$suffix.tar"
        rm -- "$part_path"
    done
    printf 'Transfer each .tar file from %s/\n' "$transfer"
else
    write_bundle "$archive" SHA256SUMS.txt "$bundle_prefix.tar"
    printf 'Transfer %s/%s.tar\n' "$transfer" "$bundle_prefix"
fi
rm -- "$payload/$archive"
rmdir -- "$payload"
exit "$status"
