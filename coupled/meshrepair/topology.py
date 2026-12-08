"""Read and write an ASCII OpenFOAM polyMesh with triangular faces."""
from itertools import combinations
import re
import shutil
import numpy as np


def split_list(path):
    src = path.read_text(encoding="ascii")
    header = re.search(r"(?m)^\s*(\d+)\s*\(", src)
    return int(header[1]), src[header.end():src.rindex(")")]


def labels(path):
    count, text = split_list(path)
    values = np.fromstring(text, sep=" ", dtype=np.int32)
    assert len(values) == count, str(path)
    return values


def vectors(path, dtype, face=False):
    count, text = split_list(path)
    text = text.replace("3(", " ") if face else text.replace("(", " ")
    values = np.fromstring(text.replace(")", " "), sep=" ", dtype=dtype)
    assert len(values) == 3 * count, str(path)
    return values.reshape(count, 3)


def file_header(name, cls):
    return ("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class " + cls
            + ";\n    location \"constant/polyMesh\";\n    object " + name + ";\n}\n\n")


def write_list(path, values, cls, fmt):
    with path.open("w", encoding="ascii", newline="\n") as out:
        out.write(file_header(path.name, cls) + f"{len(values)}\n(\n")
        np.savetxt(out, values, fmt=fmt)
        out.write(")\n")


class Mesh:
    def __init__(self, path, sets):
        self.path = path
        self.faces = vectors(path / "faces", np.int32, face=True)
        self.points = vectors(path / "points", np.float64)
        self.owner = labels(path / "owner")
        self.nei = labels(path / "neighbour")
        self.n_internal = len(self.nei)
        self.n_cell = int(max(self.owner.max(), self.nei.max())) + 1
        self.boundary = (path / "boundary").read_text(encoding="ascii")
        self.far = self.patch("farfield")
        self.fabric = np.r_[self.patch("canopy"), self.patch("canopy_slave")]
        self.determinant_set = self.read_set(sets / "underdeterminedCells")
        self.weight_set = self.read_set(sets / "lowWeightFaces")
        cell_ids = np.r_[self.owner, self.nei]
        face_ids = np.r_[np.arange(len(self.owner), dtype=np.int32),
                         np.arange(len(self.nei), dtype=np.int32)]
        self.order = face_ids[np.argsort(cell_ids, kind="stable")]
        self.starts = np.r_[0, np.cumsum(np.bincount(cell_ids, minlength=self.n_cell))]
        a, b, c = np.moveaxis(self.points[self.faces], 1, 0)
        self.centers_f = (a + b + c) / 3
        self.area_f = np.cross(b - a, c - a) / 2
        reference = self.points[self.faces[self.order[self.starts[:-1]], 0]]
        self.volume = np.zeros(self.n_cell)
        self.centers_c = np.zeros((self.n_cell, 3))
        for cells, face_ids, sign in ((self.owner, slice(None), 1),
                                       (self.nei, slice(0, self.n_internal), -1)):
            offsets = self.centers_f[face_ids] - reference[cells]
            volume = sign * np.einsum("ij,ij->i", self.area_f[face_ids], offsets) / 3
            self.volume += np.bincount(cells, volume, minlength=self.n_cell)
            for k in range(3):
                self.centers_c[:, k] += np.bincount(cells, volume * offsets[:, k] * .75,
                                                       minlength=self.n_cell)
        assert np.min(self.volume) > 0
        self.centers_c = reference + self.centers_c / self.volume[:, None]

    def read_set(self, path):
        return labels(path) if path.is_file() else np.empty(0, dtype=np.int32)

    def patch(self, name):
        block = re.search(r"(?m)^\s*" + name + r"\s*\{([^}]+)", self.boundary)[1]
        first, count = [int(re.search(key + r"\s+(\d+)", block)[1])
                        for key in ("startFace", "nFaces")]
        return np.arange(first, first + count, dtype=np.int32)

    def around(self, cell):
        return self.order[self.starts[cell]:self.starts[cell + 1]]

    def other(self, cell, face):
        if face >= self.n_internal:
            return -1
        return self.nei[face] if self.owner[face] == cell else self.owner[face]


def score_det(areas):
    length = np.linalg.norm(areas, axis=1)
    if len(length) < 3 or min(length) <= 0:
        return 0.
    return float(np.linalg.det(areas.T @ areas / length.mean()**2) / 8)


def build_split(mesh, targets):
    """Split marked tetrahedra without cutting any existing triangular face."""
    owners, neighbours = mesh.owner.copy(), mesh.nei.copy()
    new_faces, new_owners, new_neighbours, new_points = [], [], [], []
    next_cell = mesh.n_cell
    for cell in targets:
        sides = mesh.around(cell)
        vertices = np.unique(mesh.faces[sides])
        assert len(sides) == len(vertices) == 4
        point = len(mesh.points) + len(new_points)
        center = mesh.points[vertices].mean(axis=0)
        new_points.append(center)
        children = [cell, next_cell, next_cell + 1, next_cell + 2]
        next_cell += 3
        for face, child in zip(sides, children):
            if owners[face] == cell:
                owners[face] = child
            else:
                assert face < mesh.n_internal and neighbours[face] == cell
                neighbours[face] = child
        for i, j in combinations(range(4), 2):
            edge = np.intersect1d(mesh.faces[sides[i]], mesh.faces[sides[j]], assume_unique=True)
            assert len(edge) == 2
            left = (mesh.points[mesh.faces[sides[i]]].sum(axis=0) + center) / 4
            right = (mesh.points[mesh.faces[sides[j]]].sum(axis=0) + center) / 4
            normal = np.cross(mesh.points[edge[1]] - mesh.points[edge[0]], center - mesh.points[edge[0]])
            if normal @ (right - left) < 0:
                edge = edge[::-1]
            new_faces.append([*edge, point])
            new_owners.append(children[i])
            new_neighbours.append(children[j])
    ni = mesh.n_internal
    faces = np.vstack((mesh.faces[:ni], np.asarray(new_faces, dtype=np.int32).reshape(-1, 3),
                       mesh.faces[ni:]))
    own = np.r_[owners[:ni], np.asarray(new_owners, dtype=np.int32), owners[ni:]]
    nei = np.r_[neighbours, np.asarray(new_neighbours, dtype=np.int32)]
    return faces, own, nei, np.vstack((mesh.points, np.asarray(new_points).reshape(-1, 3))), next_cell


def write_mesh(mesh, result, destination):
    faces, own, nei, points, cells = result
    ni = len(nei)
    flip = own[:ni] > nei
    faces[:ni][flip] = faces[:ni][flip, ::-1]
    own[:ni][flip], nei[flip] = nei[flip], own[:ni][flip]
    ordering = np.lexsort((nei, own[:ni]))
    assert np.all(own[:ni] < nei)
    assert len(np.unique(np.r_[own, nei])) == cells
    assert np.array_equal(faces[ni:], mesh.faces[mesh.n_internal:])
    if len(points) < len(mesh.points):
        raise ValueError("Repair cannot remove boundary points")
    original_boundary = mesh.faces[mesh.n_internal:]
    if not np.array_equal(points[faces[ni:]], mesh.points[original_boundary]):
        raise ValueError("Repair changed the boundary geometry")
    folder = destination / "constant/polyMesh"
    folder.mkdir(parents=True, exist_ok=False)
    write_list(folder / "points", points, "vectorField", "(%.16g %.16g %.16g)")
    write_list(folder / "faces", np.vstack((faces[ordering], faces[ni:])), "faceList", "3(%d %d %d)")
    write_list(folder / "owner", np.r_[own[ordering], own[ni:]], "labelList", "%d")
    write_list(folder / "neighbour", nei[ordering], "labelList", "%d")
    offset = ni - mesh.n_internal
    (folder / "boundary").write_text(re.sub(r"(startFace\s+)(\d+)",
        lambda match: match[1] + str(int(match[2]) + offset), mesh.boundary), encoding="ascii")
    cellzone = file_header("cellZones", "regIOobject") + f"1\n(fluid\n{{\n type cellZone;\n cellLabels List<label> {cells}\n(\n"
    with (folder / "cellZones").open("w", encoding="ascii") as stream:
        stream.write(cellzone)
        np.savetxt(stream, np.arange(cells, dtype=np.int32), fmt="%d")
        stream.write(");\n}\n)\n")
    facezone = (mesh.path / "faceZones").read_text(encoding="ascii")
    zone = re.search(r"(faceLabels\s+List<label>\s+)(\d+)\s*\(\s*([\d\s]+)\)", facezone)
    assert np.array_equal(np.fromstring(zone[3], dtype=np.int32, sep=" "), mesh.fabric)
    shifted = "\n".join(map(str, mesh.fabric + offset))
    facezone = facezone[:zone.start()] + f"{zone[1]}{zone[2]}\n(\n{shifted}\n)" + facezone[zone.end():]
    (folder / "faceZones").write_text(facezone, encoding="ascii")
    shutil.copyfile(mesh.path / "pointZones", folder / "pointZones")
    shutil.copytree(mesh.path.parents[1] / "system", destination / "system")
    return {"cells": cells, "faces": len(faces), "internal_faces": ni, "points": len(points),
            "unchanged_fabric_pairs": len(mesh.fabric) // 2, "volume_baseline_m3": float(mesh.volume.sum())}

