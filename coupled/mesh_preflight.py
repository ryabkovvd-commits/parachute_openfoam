"""Preflight checks for the impermeable sector studies, before OpenFOAM solves."""
import argparse
import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from scipy.spatial import cKDTree

from parafoil.inflation.contact import intersection_pairs, triangle_indices, intersections_in_pairs
from parafoil.inflation.exchange import _smooth_grid
from run_guard import atomic_json

PATCHES = ("canopy", "canopy_slave")
LIST = re.compile(rb"(?m)^[ \t]*(\d+)\s*\(")
FACE = re.compile(rb"(\d+)\s*\(([^()]*)\)")


def leaf_pairs(points, triangles, chunk=768):
    """Bound memory when long triangles at the pole share a dense neighbourhood."""
    tolerance = 1.e-9 * max(float(np.linalg.norm(np.ptp(points,axis=0))),1.e-3)
    xyz = points[triangles]
    lower, upper = xyz.min(axis=1), xyz.max(axis=1)
    centers = (lower + upper) / 2
    radius = np.linalg.norm(upper - centers, axis=1)
    levels = np.floor(np.log2(np.maximum(radius, 1.e-30))).astype(int)
    bins = [np.flatnonzero(levels == level) for level in np.unique(levels)]
    for right in bins:
        tree = cKDTree(centers[right])
        reach = radius[right].max()
        for start in range(0, len(triangles), chunk):
            rows = np.arange(start, min(start + chunk, len(triangles)))
            neighbours = tree.query_ball_point(centers[rows], radius[rows] + reach + 1.e-12)
            counts = np.fromiter(map(len, neighbours), dtype=int, count=len(rows))
            if not counts.sum():
                continue
            left = np.repeat(rows, counts)
            other = right[np.concatenate(neighbours).astype(int)]
            keep = ((left < other) & np.all(lower[left] <= upper[other], axis=1)
                    & np.all(lower[other] <= upper[left], axis=1))
            candidates = np.column_stack((left[keep], other[keep]))
            if len(candidates):
                hits = intersections_in_pairs(points,triangles,candidates,geometric_tolerance=tolerance)
                if len(hits):
                    return hits
    return np.empty((0, 2), dtype=int)


def stl_geometry(mesh, subdivision):
    grid = _smooth_grid(mesh, subdivision)
    rings, sectors = grid.shape[:2]
    ids = np.arange(rings * sectors).reshape(rings, sectors)
    following = np.roll(ids, -1, axis=1)
    first = np.stack((ids[:-1], following[1:], following[:-1]),axis=-1).reshape(-1,3)
    second = np.stack((ids[:-1], ids[1:], following[1:]),axis=-1).reshape(-1,3)
    triangles = np.vstack((
        np.stack((first,second),axis=1).reshape(-1,3),
        np.column_stack((np.full(sectors,rings*sectors),ids[0],following[0])),
    ))
    # Validate the actual quantization used by the established ASCII STL exporter.
    raw = np.vstack((grid.reshape(-1,3),mesh.position[-1]))
    points = np.char.mod("%.6e",raw).astype(float)
    a,b,c = np.moveaxis(points[triangles],1,0)
    normals = np.cross(b-a,c-a)
    length = np.linalg.norm(normals,axis=1)
    if not np.all(np.isfinite(length)) or np.any(length <= 1.e-16 * mesh.nominal_diameter**2):
        raise ValueError("Degenerate canopy triangles")
    return points, triangles, normals / length[:,None]


def prepare_surface(mesh, path, archive, *, subdivide):
    archive.mkdir(parents=True,exist_ok=True)
    shape = archive / "input_shape.npy"
    temporary = archive / ".input_shape.npy"
    np.save(temporary,mesh.position,allow_pickle=False)
    temporary.replace(shape)
    data = {"input_shape_sha256":hashlib.sha256(shape.read_bytes()).hexdigest(),
            "requested_subdivision":subdivide,"attempts":[],"passed":False}
    try:
        if not np.all(np.isfinite(mesh.position)):
            raise ValueError("Non-finite structural coordinates")
        raw_hits = intersection_pairs(mesh.position,triangle_indices(mesh.quads))
        if len(raw_hits):
            data["structural_intersecting_panels"] = raw_hits[:20].tolist()
            raise ValueError("Structural canopy panels intersect")
        for resolution in dict.fromkeys((subdivide,1)):
            try:
                points, triangles, normals = stl_geometry(mesh,resolution)
                # This is the precision of the OpenFOAM reader for both STL encodings.
                actual = points.astype(np.float32).astype(float)
                hits = leaf_pairs(actual,triangles)
                if len(hits):
                    raise ValueError(f"Canopy STL self-intersection at triangles {hits[0].tolist()}")
            except ValueError as error:
                data["attempts"].append({"subdivision":resolution,"error":str(error)})
                continue
            temporary_stl = path.with_suffix(".stl.tmp")
            facet = ("  facet normal %.6e %.6e %.6e\n    outer loop\n" +
                     "      vertex %.6e %.6e %.6e\n"*3 + "    endloop\n  endfacet")
            with temporary_stl.open("w",encoding="ascii",newline="\n") as stream:
                stream.write("solid canopy\n")
                rows = np.column_stack((normals,points[triangles].reshape(-1,9)))
                np.savetxt(stream,rows,fmt=facet)
                stream.write("endsolid canopy")
            temporary_stl.replace(path)
            data.update(passed=True,used_subdivision=resolution,triangles=len(triangles))
            return
        raise ValueError("Neither the smoothed nor the original canopy surface passed preflight")
    except ValueError as error:
        data["error"] = str(error)
        raise ValueError(f"Mesh preflight: {error}. See {archive / 'surface_gate.json'}") from error
    finally:
        atomic_json(archive / "surface_gate.json",data)


def mesh_bytes(directory, name):
    path = directory / name
    if path.is_file():
        return path.read_bytes()
    with gzip.open(directory / (name+".gz"),"rb") as stream:
        return stream.read()


def binary_list(data, dtype, start=0):
    entry = LIST.search(data,start) if start == 0 else re.compile(rb"\s*(\d+)\s*\(").match(data,start)
    if entry is None:
        raise ValueError("Invalid binary OpenFOAM list header")
    size = int(entry[1])
    end = entry.end() + size * dtype.itemsize
    if end >= len(data) or data[end:end+1] != b")":
        raise ValueError("Invalid binary OpenFOAM list length")
    return np.frombuffer(data,dtype=dtype,count=size,offset=entry.end()),end+1


def format_of(data):
    header = data[:data.index(b"}")]
    if not re.search(rb"\bformat\s+binary\s*;",header):
        return None
    if b"MSB" in header:
        raise ValueError("Big-endian binary OpenFOAM mesh is not supported")
    scalar = 4 if b"scalar=32" in header else 8
    label = 8 if b"label=64" in header else 4
    return np.dtype(f"<f{scalar}"),np.dtype(f"<i{label}")


def patch_ranges(directory):
    body = mesh_bytes(directory,"boundary").decode("ascii")
    output = {}
    for patch in PATCHES:
        block = re.search(r"\b"+patch+r'\s*"?\s*\{([^}]+)',body)
        if block is None:
            raise ValueError(f"Missing tissue patch {patch}")
        start = re.search(r"\bstartFace\s+(\d+)",block[1])
        count = re.search(r"\bnFaces\s+(\d+)",block[1])
        if start is None or count is None or int(count[1]) <= 0:
            raise ValueError(f"Missing or empty tissue patch {patch}")
        output[patch] = (int(start[1]),int(count[1]))
    return output


def patch_faces(directory, patch):
    ranges = patch_ranges(directory)
    face_data = mesh_bytes(directory,"faces")
    point_data = mesh_bytes(directory,"points")
    point_format = format_of(point_data)
    if point_format:
        coords,_ = binary_list(point_data,np.dtype((point_format[0],(3,))))
    else:
        body = point_data[LIST.search(point_data).end():point_data.rindex(b")")]
        coords = np.fromstring(body.replace(b"(",b" ").replace(b")",b" "),sep=" ").reshape(-1,3)
    face_format = format_of(face_data)
    if face_format:
        if not re.search(rb"\bclass\s+faceCompactList\s*;",face_data[:face_data.index(b"}")]):
            raise ValueError("Unsupported binary faces class")
        offsets,end = binary_list(face_data,face_format[1])
        nodes,_ = binary_list(face_data,face_format[1],end)
        for start,count in (ranges[name] for name in patch):
            if start + count >= len(offsets):
                raise ValueError("Tissue patch range exceeds binary face list")
            yield [coords[nodes[offsets[i]:offsets[i+1]]] for i in range(start,start+count)]
    else:
        body_start = LIST.search(face_data).end()
        for start,count in (ranges[name] for name in patch):
            rows = islice(FACE.finditer(face_data,body_start),start,start+count)
            found = []
            for matched in rows:
                indices = np.fromstring(matched[2],sep=" ",dtype=np.int64)
                if len(indices) != int(matched[1]):
                    raise ValueError("Invalid ASCII OpenFOAM face")
                found.append(coords[indices])
            if len(found) != count:
                raise ValueError("Incomplete ASCII patch")
            yield found


def exact_pairs(directory):
    def canonical(polygon):
        vertices = list(map(tuple,polygon))
        if len(vertices) < 3 or len(set(vertices)) != len(vertices):
            raise ValueError("Degenerate tissue face")
        first = min(range(len(vertices)),key=vertices.__getitem__)
        return tuple(vertices[first:] + vertices[:first])

    master,slave = patch_faces(directory,PATCHES)
    names = {canonical(face) for face in master}
    other = {canonical(face[::-1]) for face in slave}
    if len(master) != len(names) or len(slave) != len(other) or names != other:
        raise ValueError(f"Unpaired fabric faces: {len(master)} / {len(slave)}, exact pairs {len(names & other)}")
    return len(names)


def audit(case, archive, *, gate_mode="strict"):
    if gate_mode not in ("strict", "topology"):
        raise ValueError(f"Unsupported gate_mode: {gate_mode!r}")
    archive.mkdir(parents=True,exist_ok=True)
    log = case / "log.checkMesh.recovery"
    data = {"passed":False,"exact_pairs":None,"gate_mode":gate_mode}
    try:
        completed = subprocess.run(["checkMesh","-constant","-time","0:0","-noZero","-allTopology","-allGeometry"],cwd=case,
                                   stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=False)
        log.write_bytes(completed.stdout)
        output = completed.stdout.decode(errors="replace")
        region = re.search(r"Number of regions:\s*(\d+)",output)
        volume = re.search(r"Min volume\s*=\s*([+\d.eE-]+)",output)
        nonorth = re.search(r"non-orthogonality Max:\s*([+\d.eE-]+)",output,re.I)
        skew = re.search(r"Max skewness\s*=\s*([+\d.eE-]+)",output,re.I)
        data["regions"] = int(region[1]) if region else None
        data["min_volume_m3"] = float(volume[1].rstrip(".")) if volume else None
        data["max_nonorth_deg"] = float(nonorth[1].rstrip(".")) if nonorth else None
        data["max_skewness"] = float(skew[1].rstrip(".")) if skew else None
        data["check_mesh_exit_code"] = completed.returncode
        data["failed_checks"] = [s.strip() for s in output.splitlines() if "***" in s]
        mesh = case / "constant/polyMesh"
        data["patch_counts"] = {name:count for name,(_,count) in patch_ranges(mesh).items()}
        data["exact_pairs"] = exact_pairs(mesh)
        base_ok = (completed.returncode == 0 and data["regions"] == 1
                   and np.isfinite(data["min_volume_m3"] or 0)
                   and (data["min_volume_m3"] or 0) > 0)
        if gate_mode == "strict":
            if (not base_ok
                    or not re.search(r"(?m)^\s*Mesh OK\.\s*$",output)
                    or re.search(r"\bFailed\s+\d+\s+mesh checks?",output)):
                raise ValueError("checkMesh did not approve the mesh")
        else:
            bad_topo = ("Error in face pyramids" in output
                        or "Zero or negative cell volume" in output
                        or "Negative face area" in output)
            too_nonorth = (data["max_nonorth_deg"] is not None and data["max_nonorth_deg"] >= 75.0)
            too_skew = (data["max_skewness"] is not None and data["max_skewness"] >= 15.0)
            if not base_ok or bad_topo or too_nonorth or too_skew:
                raise ValueError("topology mesh gate rejected the mesh")
        data["passed"] = True
    except (OSError,ValueError,TypeError,AttributeError,IndexError) as error:
        data["error"] = str(error)
    finally:
        atomic_json(archive/"mesh_gate.json",data)
        if not data["passed"]:
            for name in ("log.checkMesh.recovery","log.snappyHexMesh","log.blockMesh"):
                source = case/name
                if source.is_file():
                    shutil.copyfile(source,archive/name)
    print(json.dumps(data),flush=True)
    return 0 if data["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for option in ("audit","build-and-repair","repair-existing"):
        mode.add_argument("--"+option,type=Path,metavar="ARCHIVE")
    parser.add_argument("--apex-tolerance-m",type=float,default=.0005)
    parser.add_argument("--gate-mode",choices=("strict","topology"),default="strict")
    options = parser.parse_args()
    audit_fn = lambda c, a: audit(c, a, gate_mode=options.gate_mode)
    if options.audit is not None:
        raise SystemExit(audit_fn(Path.cwd(),options.audit))
    if not np.isfinite(options.apex_tolerance_m) or options.apex_tolerance_m<0:
        parser.error("--apex-tolerance-m must be finite and nonnegative")
    from meshrepair.runner import run_repair
    builder = "native" if options.build_and_repair is not None else "imported"
    archive = options.build_and_repair or options.repair_existing
    raise SystemExit(run_repair(Path.cwd(),archive.resolve(),builder=builder,audit=audit_fn,
                                apex_tolerance_m=options.apex_tolerance_m))
