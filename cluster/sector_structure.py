"""Structural pilot under fixed axial dead loads distributed by cut-pattern area."""
import csv
import math
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


from sector_pilot import GROUPS, ROOT
sys.path.insert(0, str(ROOT / "coupled"))
from nos6_geometry import closed_circular
from parafoil.inflation.relax import _rod_tensions


def solve(mesh, load, start):
    moving = np.ones(len(start), dtype=bool)
    moving[mesh.confluence] = False
    left, right = mesh.rods.T
    stiffness = mesh.stiffness / mesh.rest_length
    def energy_gradient(x):
        pos = start.copy()
        pos[moving] = x.reshape(-1, 3)
        delta = pos[right] - pos[left]
        length = np.linalg.norm(delta, axis=1)
        excess = np.maximum(length - mesh.rest_length, 0.)
        traction = delta * (stiffness * excess / np.maximum(length, 1e-15))[:, None]
        grad = -load.copy()
        for dim in range(3):
            grad[:, dim] += (np.bincount(right, traction[:, dim], len(pos))
                             - np.bincount(left, traction[:, dim], len(pos)))
        energy = .5 * np.dot(stiffness, excess**2) - np.sum(load * pos)
        return energy, grad[moving].ravel()
    # Sparse tangent stiffness of tension-only rods under prescribed dead loads.
    from scipy.sparse import coo_matrix, eye
    from scipy.sparse.linalg import spsolve
    dofs = (3 * np.arange(len(start))[:, None] + np.arange(3)).astype(int)
    ii = np.concatenate([np.broadcast_to(dofs[i][:, :, None], (len(i), 3, 3)).ravel()
                         for i in (left, right, left, right)])
    jj = np.concatenate([np.broadcast_to(dofs[j][:, None, :], (len(j), 3, 3)).ravel()
                         for j in (left, right, right, left)])
    keep = np.repeat(moving, 3)
    x = start[moving].ravel().copy()
    damping = 20.
    for iteration in range(1500):
        energy, grad = energy_gradient(x)
        residual = np.linalg.norm(grad.reshape(-1, 3), axis=1).max()
        if residual <= .005:
            break
        pos = start.copy()
        pos[moving] = x.reshape(-1, 3)
        delta = pos[right] - pos[left]
        length = np.maximum(np.linalg.norm(delta, axis=1), 1e-15)
        unit = delta / length[:, None]
        factor = np.maximum(1 - mesh.rest_length / length, 0.)
        axial = unit[:, :, None] * unit[:, None, :]
        tangent = stiffness[:, None, None] * (length >= mesh.rest_length)[:, None, None] * (
            (1-factor)[:, None, None]*axial + factor[:, None, None]*np.eye(3))
        block = tangent.ravel()
        matrix = coo_matrix((np.concatenate([block, block, -block, -block]), (ii, jj)),
                            shape=(len(keep), len(keep))).tocsr()[keep][:, keep]
        step = spsolve(matrix + damping * eye(len(x), format="csr"), -grad)
        scale = 1.
        while scale >= 1/128:
            trial = x + scale*step
            new_energy, _ = energy_gradient(trial)
            if new_energy <= energy + .0001*scale*np.dot(grad, step):
                x = trial
                break
            scale *= .5
        damping = max(.005, damping*.6) if scale >= .5 else min(1e6, damping*3)
    else:
        raise RuntimeError(f"Structural residual {residual:.5g} N after iteration limit")
    pos = start.copy()
    pos[moving] = x.reshape(-1, 3)
    return pos, residual


def main():
    diameter = math.sqrt(24 / math.pi)
    mesh = closed_circular(diameter, diameter, gores=96, rings=12, line_stride=4, shear_ratio=.02)
    load = np.zeros_like(mesh.position)
    # Split into triangles so the closed pole fan gets its true nodal share.
    for corners in ([0, 1, 2], [0, 2, 3]):
        nodes = mesh.quads[:, corners]
        a, b, c = mesh.flat[nodes].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        for ids in nodes.T:
            np.add.at(load[:, 2], ids, area / 3)
    total = .5 * 1.225 * 30**2 * 6 * .6778849204528669
    load *= total / load.sum()
    # Outward components follow a prescribed paraboloid normal. Equal axial
    # nodal weights would otherwise allow collapse onto the suspension axis.
    load[:, :2] = load[:, 2:3] * mesh.flat[:, :2] / (diameter / 2)
    neutral, neutral_residual = solve(mesh, load, mesh.position)
    reference_lengths = mesh.rest_length.copy()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["group", "total_axial_load_N", "peak_line_N", "selected_tension_sum_N",
                     "pole_dx_m", "pole_dy_m", "skirt_z_range_m", "max_node_residual_N"])
    for name, ids in GROUPS.items():
        mesh.rest_length[:] = reference_lengths
        selected = np.asarray(ids, dtype=int) - 1
        mesh.rest_length[mesh.line_rods[selected]] -= (diameter * .02)
        pos, residual = solve(mesh, load, neutral) if ids else (neutral, neutral_residual)
        tensions = _rod_tensions(mesh, pos)[0][mesh.line_rods]
        shift = pos[-1] - neutral[-1]
        writer.writerow([name, total, tensions.max(), tensions[selected].sum(),
                         *shift[:2], np.ptp(pos[mesh.skirt, 2]), residual])
        sys.stdout.flush()


if __name__ == "__main__":
    main()
