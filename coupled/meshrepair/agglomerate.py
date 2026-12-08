"""Merge local volumes across internal faces when geometry and quality permit it."""
from dataclasses import dataclass
import numpy as np
from .topology import score_det


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def weights_from_distances(a, b):
    return np.minimum(a, b) / np.maximum(a + b, 1.e-30)


def mesh_metrics(mesh):
    internal = mesh.n_internal
    own, nei = mesh.owner[:internal], mesh.nei
    cells = np.r_[own, nei]
    areas = mesh.area_f[:internal]
    count = np.bincount(cells, minlength=mesh.n_cell)
    length = np.linalg.norm(areas, axis=1)
    mean_area = np.bincount(cells, np.tile(length, 2), minlength=mesh.n_cell) / np.maximum(1, count)
    tensors = np.empty((mesh.n_cell, 3, 3))
    for i in range(3):
        for j in range(i + 1):
            values = np.bincount(cells, np.tile(areas[:,i] * areas[:,j], 2), minlength=mesh.n_cell)
            tensors[:,i,j] = tensors[:,j,i] = values
    determinants = np.abs(np.linalg.det(tensors / np.maximum(mean_area[:,None,None]**2, 1.e-60)) / 8)
    position = mesh.centers_c
    face_center = mesh.centers_f[:internal]
    weights = weights_from_distances(np.abs(dot(face_center - position[own], areas)),
                                     np.abs(dot(position[nei] - face_center, areas)))
    return determinants, weights


@dataclass
class Cell:
    faces: frozenset
    volume: float
    center: np.ndarray
    entries: int


class Repair:
    def __init__(self, mesh):
        self.mesh = mesh
        self.parent = np.arange(mesh.n_cell, dtype=np.int32)
        self.changed = {}
        self.removed = set()

    def root(self, cell):
        current = cell
        while self.parent[current] != current:
            current = self.parent[current]
        if current != cell:
            self.parent[cell] = current
        return current

    def cell(self, root):
        if root in self.changed:
            return self.changed[root]
        return Cell(frozenset(self.mesh.around(root)), self.mesh.volume[root],
                    self.mesh.centers_c[root], 1)

    def neighbour(self, root, face):
        if face >= self.mesh.n_internal:
            return -1
        left = self.root(self.mesh.owner[face])
        right = self.root(self.mesh.nei[face])
        assert (left == root) != (right == root)
        return right if left == root else left

    def det(self, state):
        ids = np.asarray([f for f in state.faces if f < self.mesh.n_internal], dtype=np.int32)
        return score_det(self.mesh.area_f[ids])

    def weight(self, face):
        left = self.cell(self.root(self.mesh.owner[face]))
        right = self.cell(self.root(self.mesh.nei[face]))
        area = self.mesh.area_f[face]
        center = self.mesh.centers_f[face]
        return weights_from_distances(abs((center-left.center)@area), abs((right.center-center)@area))

    def consider(self, group, det_floor, w_floor, angle_limit, size_limit):
        states = [self.cell(root) for root in group]
        entries = sum(state.entries for state in states)
        if entries > size_limit:
            return None
        faces = frozenset()
        for state in states:
            faces = faces ^ state.faces
        ids = np.fromiter(faces, dtype=np.int32)
        common = frozenset.union(*(state.faces for state in states)) - faces
        if not common or max(common) >= self.mesh.n_internal:
            return None
        normal = self.mesh.area_f[ids].copy()
        normal *= np.where(np.isin([self.root(c) for c in self.mesh.owner[ids]], list(group)), 1, -1)[:,None]
        face_center = self.mesh.centers_f[ids]
        volume = sum(state.volume for state in states)
        center = sum(state.volume * state.center for state in states) / volume
        distance = dot(face_center - center, normal)
        if np.any(distance <= 0):
            return None
        # Apply the face-plane concavity check conservatively to face centres.
        relative = face_center[:,None,:] - face_center[None,:,:]
        cosine_plane = np.einsum("ijk,jk->ij",relative,normal) / np.maximum(
            np.linalg.norm(relative,axis=2) * np.linalg.norm(normal,axis=1)[None,:],1.e-30)
        np.fill_diagonal(cosine_plane, -1.)
        if np.any(cosine_plane > -3.e-6):
            return None
        internal = ids < self.mesh.n_internal
        determinant = score_det(normal[internal])
        if determinant < det_floor:
            return None
        selected = set(group)
        others = []
        for face in ids[internal]:
            left, right = self.root(self.mesh.owner[face]), self.root(self.mesh.nei[face])
            assert (left in selected) != (right in selected)
            others.append(self.cell(right if left in selected else left))
        adjacent = np.asarray([cell.center for cell in others])
        neighbour_volume = np.asarray([cell.volume for cell in others])
        side = normal[internal]
        delta = adjacent - center
        proj = dot(delta, side)
        cosine = proj / (np.linalg.norm(side,axis=1) * np.linalg.norm(delta,axis=1))
        weight = weights_from_distances(distance[internal],
                       np.abs(dot(adjacent-face_center[internal], side)))
        ratio = np.minimum(volume, neighbour_volume) / np.maximum(volume, neighbour_volume)
        if min(cosine) < angle_limit or min(weight) < w_floor or min(ratio) < .0105:
            return None
        face_pos = face_center[internal]
        skew_vector = face_pos - center - delta * (distance[internal] / proj)[:,None]
        skew_mag = np.linalg.norm(skew_vector, axis=1)
        skew_hat = skew_vector / np.maximum(skew_mag[:,None], 1.e-30)
        vertices = self.mesh.points[self.mesh.faces[ids[internal]]]
        denom = np.maximum(.2 * np.linalg.norm(delta, axis=1),
                           np.abs(np.einsum("fpk,fk->fp", vertices-face_pos[:,None],skew_hat)).max(axis=1))
        if max(skew_mag / denom) > 3.85:
            return None
        state = Cell(faces, volume, center, entries)
        score = min(determinant / .002, min(weight) / .06, min(cosine) / .15)
        return score, state, common

    def apply(self, group, item):
        _, state, common = item
        keep, *drops = sorted(group)
        for drop in drops:
            self.parent[drop] = keep
            self.changed.pop(drop, None)
        self.changed[keep] = state
        self.removed.update(common)

    def connected(self, group):
        return {self.neighbour(root,face) for root in group for face in self.cell(root).faces
                if face < self.mesh.n_internal} - set(group)

    def best(self, group, options, max_group):
        tested = set()
        queue = {tuple(sorted(group))}
        best = None
        for size in range(len(group), max_group + 1):
            follows = set()
            for item in sorted(queue):
                if size >= 2:
                    candidate = self.consider(item,*options)
                    if candidate is not None and (best is None or candidate[0] > best[0][0]):
                        best = (candidate, item)
                if size < max_group:
                    follows.update(tuple(sorted((*item,other))) for other in self.connected(item))
            if best is not None:
                return best
            tested.update(queue)
            queue = follows - tested
        return best

    def result(self):
        for cell in np.flatnonzero(self.parent != np.arange(len(self.parent))):
            self.root(cell)
        present = np.ones(self.mesh.n_cell, dtype=bool)
        present[list(np.flatnonzero(self.parent != np.arange(len(self.parent))))] = False
        rename = np.cumsum(present, dtype=np.int32) - 1
        mapping = rename[self.parent]
        old = self.mesh.n_internal
        keep = np.ones(old, dtype=bool)
        keep[list(self.removed)] = False
        assert np.all(mapping[self.mesh.owner[:old][keep]] != mapping[self.mesh.nei[keep]])
        return (np.vstack((self.mesh.faces[:old][keep], self.mesh.faces[old:])),
                mapping[np.r_[self.mesh.owner[:old][keep], self.mesh.owner[old:]]],
                mapping[self.mesh.nei[keep]], self.mesh.points.copy(), int(present.sum()))

