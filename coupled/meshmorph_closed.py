"""Closed-pole OpenFOAM mesh morpher for the 6 m2 Nosarev circular canopy.

Upgrades the annulus-only Catmull-Rom morpher to also include the exact closed
pole fan of ``nos6_geometry.closed_circular`` / ``export_closed_surface``:
  - Annulus surface: Catmull-Rom grid ``(subdivide*rings + 1) x (subdivide*gores)``
  - Closed pole cap: ``subdivide*gores`` fan triangles ``(pole, crown[j], crown[j+1])``

Every mesh vertex on patches ``canopy`` and ``canopy_slave`` is projected onto
the closest triangle across BOTH the annulus and the pole fan of ``shape_from``
and displaced identically to ``shape_to`` via exact barycentric interpolation.
Because ``canopy`` and ``canopy_slave`` share identical coordinates before
morphing, they receive identical displacements, preserving 100% baffle pairing
for both impermeable walls and permeable ``fabricU`` boundaries.
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from parafoil.inflation.exchange import _smooth_grid

PATCHES = ("canopy", "canopy_slave")


def _body(path: Path) -> tuple[str, bytes]:
    raw = path.read_bytes()
    end = raw.index(b"}", raw.index(b"FoamFile")) + 1
    return raw[:end].decode("ascii", "replace"), raw[end:]


def _list(blob: bytes, at: int, dtype: Any, width: int) -> tuple[Any, int]:
    """Read an OpenFOAM list starting at offset ``at``: ``N ( ... )``."""
    m = re.compile(rb"(?:\s|//[^\n]*\n)*(\d+)\s*\(").match(blob, at)
    if m is None:
        raise ValueError(f"Could not parse OpenFOAM list header at byte offset {at}")
    n = int(m.group(1))
    start = m.end()
    if dtype is None:
        stop, depth = start, 1
        while depth:
            depth += {b"(": 1, b")": -1}.get(blob[stop : stop + 1], 0)
            stop += 1
        return blob[start : stop - 1], stop
    size = n * width * np.dtype(dtype).itemsize
    data = np.frombuffer(blob, dtype=dtype, count=n * width, offset=start)
    return (data.reshape(n, width) if width > 1 else data), start + size + 1


def read_points(mesh_dir: Path) -> np.ndarray:
    """Read ``constant/polyMesh/points`` (ASCII or binary)."""
    head, blob = _body(mesh_dir / "points")
    if "binary" in head:
        return _list(blob, 0, np.float64, 3)[0].copy()
    text, _ = _list(blob, 0, None, 3)
    return np.array(re.findall(rb"[-+0-9.eE]+", text), dtype=float).reshape(-1, 3)


def read_faces(mesh_dir: Path, first: int, count: int) -> list[np.ndarray]:
    """Read face vertex index lists ``[first, first + count)`` (ASCII or binary)."""
    head, blob = _body(mesh_dir / "faces")
    if "binary" in head:
        label = np.int64 if "label=64" in head else np.int32
        offsets, at = _list(blob, 0, label, 1)
        labels, _ = _list(blob, at, label, 1)
        return [labels[offsets[i] : offsets[i + 1]] for i in range(first, first + count)]
    text, _ = _list(blob, 0, None, 1)
    rows = re.findall(rb"\d+\(([\d ]+)\)", text)
    return [np.array(r.split(), dtype=np.int64) for r in rows[first : first + count]]


def read_boundary(mesh_dir: Path) -> dict[str, tuple[int, int]]:
    """Parse ``constant/polyMesh/boundary`` -> ``{patch_name: (startFace, nFaces)}``."""
    text = (mesh_dir / "boundary").read_text(encoding="utf-8", errors="replace")
    out: dict[str, tuple[int, int]] = {}
    for name, body in re.findall(r"\n\s*([A-Za-z0-9_.-]+)\s*\n\s*\{([^}]*)\}", text):
        n = re.search(r"\bnFaces\s+(\d+)", body)
        s = re.search(r"\bstartFace\s+(\d+)", body)
        if n and s:
            out[name] = (int(s.group(1)), int(n.group(1)))
    return out


def patch_points(faces: list[np.ndarray]) -> np.ndarray:
    """Vertex indices in PrimitivePatch::meshPoints first-appearance order."""
    seen: set[int] = set()
    order: list[int] = []
    for f in faces:
        for p in f.tolist():
            if p not in seen:
                seen.add(p)
                order.append(p)
    return np.array(order, dtype=np.int64)


def _closest(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized closest point on triangle (Ericson, RTCD §5.1.5) -> (barycentric, dist)."""
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        den = va + vb + vc
        v, w = vb / den, vc / den
        t_ab = d1 / (d1 - d3)
        t_ac = d2 / (d2 - d6)
        t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
    weights = np.stack([1.0 - v - w, v, w], -1)
    edge_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    edge_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    edge_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    weights = np.where(edge_bc[..., None], np.stack([0.0 * t_bc, 1.0 - t_bc, t_bc], -1), weights)
    weights = np.where(edge_ac[..., None], np.stack([1.0 - t_ac, 0.0 * t_ac, t_ac], -1), weights)
    weights = np.where(edge_ab[..., None], np.stack([1.0 - t_ab, t_ab, 0.0 * t_ab], -1), weights)
    for mask, val in (
        ((d6 >= 0) & (d5 <= d6), [0.0, 0.0, 1.0]),
        ((d3 >= 0) & (d4 <= d3), [0.0, 1.0, 0.0]),
        ((d1 <= 0) & (d2 <= 0), [1.0, 0.0, 0.0]),
    ):
        weights = np.where(mask[..., None], np.array(val, dtype=float), weights)
    weights = np.nan_to_num(weights)
    q = weights[..., :1] * a + weights[..., 1:2] * b + weights[..., 2:] * c
    return weights, np.linalg.norm(p - q, axis=-1)


def closed_surface_vertices(
    mesh: Any,
    position: np.ndarray,
    subdivide: int = 12,
) -> tuple[np.ndarray, int, int, int | None]:
    """Return ``(flat_vertices, rows, cols, pole_vertex_index)`` for closed or open canopy.

    The first ``rows * cols`` vertices match ``_smooth_grid(view, subdivide).reshape(-1, 3)``.
    If ``position`` has a closed pole node (``len(position) == (rings + 1) * gores + 2``),
    the pole vertex is appended at index ``rows * cols``.
    """
    view = SimpleNamespace(position=position, rings=mesh.rings, gores=mesh.gores)
    grid = _smooth_grid(view, subdivide)
    rows, cols = grid.shape[:2]
    flat = grid.reshape(-1, 3)
    n_annulus_nodes = (mesh.rings + 1) * mesh.gores
    if len(position) >= n_annulus_nodes + 2:
        pole_pt = np.asarray(position[-1], dtype=float).reshape(1, 3)
        return np.vstack([flat, pole_pt]), rows, cols, rows * cols
    return flat, rows, cols, None


def locate_closed(
    points: np.ndarray,
    mesh: Any,
    position: np.ndarray,
    subdivide: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D points onto the closed canopy surface (annulus + pole fan).

    Returns ``(tri_vertex_indices (M, 3), barycentric_weights (M, 3), distances (M,))``
    indexing into ``closed_surface_vertices(mesh, position, subdivide)[0]``.
    """
    flat, rows, cols, pole_idx = closed_surface_vertices(mesh, position, subdivide)
    grid = flat[: rows * cols].reshape(rows, cols, 3)

    # 1. Coarse-to-fine search on the Catmull-Rom annulus grid
    sub = subdivide
    coarse_r = np.arange(0, rows, sub)
    coarse_c = np.arange(0, cols, sub)
    coarse = grid[coarse_r][:, coarse_c].reshape(-1, 3)
    best = np.empty(len(points), dtype=np.int64)
    span = np.arange(-sub, sub + 1)
    for s in range(0, len(points), 2000):
        p = points[s : s + 2000]
        k = ((p[:, None, :] - coarse[None, :, :]) ** 2).sum(2).argmin(1)
        r0 = coarse_r[k // len(coarse_c)]
        c0 = coarse_c[k % len(coarse_c)]
        wr = np.clip(r0[:, None] + span[None, :], 0, rows - 1)
        wc = (c0[:, None] + span[None, :]) % cols
        idx = (wr[:, :, None] * cols + wc[:, None, :]).reshape(len(p), -1)
        d = ((p[:, None, :] - flat[idx]) ** 2).sum(2)
        best[s : s + 2000] = idx[np.arange(len(p)), d.argmin(1)]

    vi, vj = best // cols, best % cols
    cand = []
    for di in (-1, 0):
        for dj in (-1, 0):
            i = np.clip(vi + di, 0, rows - 2)
            j = (vj + dj) % cols
            q0, q1 = i * cols + j, i * cols + (j + 1) % cols
            q2, q3 = (i + 1) * cols + (j + 1) % cols, (i + 1) * cols + j
            cand.extend([np.stack([q0, q2, q1], 1), np.stack([q0, q3, q2], 1)])
    cand_arr = np.stack(cand, 1)
    w_ann, dist_ann = _closest(
        points[:, None, :],
        flat[cand_arr[..., 0]],
        flat[cand_arr[..., 1]],
        flat[cand_arr[..., 2]],
    )
    pick_ann = dist_ann.argmin(1)
    n_idx = np.arange(len(points))
    tri = cand_arr[n_idx, pick_ann]
    weights = w_ann[n_idx, pick_ann]
    dist = dist_ann[n_idx, pick_ann]

    # 2. Closed pole fan check for points near the crown/pole
    if pole_idx is not None:
        pole_pt = flat[pole_idx]
        crown_pts = flat[:cols]
        crown_rad = float(np.linalg.norm(crown_pts - pole_pt, axis=1).max())
        near_pole = np.flatnonzero(np.linalg.norm(points - pole_pt, axis=1) <= 1.5 * crown_rad)
        if len(near_pole):
            j_arr = np.arange(cols, dtype=np.int64)
            pole_tris = np.column_stack(
                [np.full(cols, pole_idx, dtype=np.int64), j_arr, (j_arr + 1) % cols]
            )
            p_sub = points[near_pole]
            # Evaluate closest pole fan triangle per near-pole point in chunks
            a_p = flat[pole_tris[:, 0]]
            b_p = flat[pole_tris[:, 1]]
            c_p = flat[pole_tris[:, 2]]
            for s in range(0, len(near_pole), 256):
                sl = near_pole[s : s + 256]
                ps = points[sl]
                w_p, d_p = _closest(ps[:, None, :], a_p[None, :, :], b_p[None, :, :], c_p[None, :, :])
                best_p = d_p.argmin(1)
                idx_loc = np.arange(len(sl))
                dp_min = d_p[idx_loc, best_p]
                better = dp_min < dist[sl]
                if np.any(better):
                    upd = sl[better]
                    b_sel = best_p[better]
                    tri[upd] = pole_tris[b_sel]
                    weights[upd] = w_p[idx_loc[better], b_sel]
                    dist[upd] = dp_min[better]

    return tri, weights, dist


def compute_patch_displacements(
    mesh_dir: Path,
    mesh: Any,
    shape_from: np.ndarray,
    shape_to: np.ndarray,
    *,
    subdivide: int = 12,
    patches: tuple[str, ...] = PATCHES,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Compute exact pointDisplacement vectors on canopy patches from ``shape_from`` to ``shape_to``."""
    bnd = read_boundary(mesh_dir)
    pts = read_points(mesh_dir)
    flat_a, _, _, _ = closed_surface_vertices(mesh, shape_from, subdivide)
    flat_b, _, _, _ = closed_surface_vertices(mesh, shape_to, subdivide)
    if flat_a.shape != flat_b.shape:
        raise ValueError(f"Surface vertex shape mismatch: {flat_a.shape} vs {flat_b.shape}")

    disps: dict[str, np.ndarray] = {}
    stats: dict[str, dict[str, float]] = {}
    for name in bnd:
        if name not in patches:
            continue
        first, count = bnd[name]
        order = patch_points(read_faces(mesh_dir, first, count))
        tri, w, dist = locate_closed(pts[order], mesh, shape_from, subdivide)
        disp = (w[..., None] * (flat_b[tri] - flat_a[tri])).sum(1)
        mags = np.linalg.norm(disp, axis=1)
        disps[name] = disp
        stats[name] = {
            "n_points": int(len(order)),
            "mean_surface_dist_mm": float(dist.mean() * 1000.0),
            "p99_surface_dist_mm": float(np.percentile(dist, 99) * 1000.0) if len(dist) else 0.0,
            "max_disp_mm": float(mags.max() * 1000.0) if len(mags) else 0.0,
            "mean_disp_mm": float(mags.mean() * 1000.0) if len(mags) else 0.0,
        }
    return disps, stats


def write_displacement(
    case: Path,
    mesh: Any,
    shape_from: np.ndarray,
    shape_to: np.ndarray,
    *,
    subdivide: int = 12,
    say: Callable[[str], None] = print,
    time_dir: str = "0",
) -> dict[str, Any]:
    """Write ``case/<time_dir>/pointDisplacement`` (total displacement from ``shape_from`` to ``shape_to``)."""
    mesh_dir = Path(case) / "constant" / "polyMesh"
    bnd = read_boundary(mesh_dir)
    disps, stats = compute_patch_displacements(
        mesh_dir, mesh, shape_from, shape_to, subdivide=subdivide
    )

    entries: list[str] = []
    max_disp_m = 0.0
    for name in bnd:
        if name in disps:
            disp = disps[name]
            st = stats[name]
            max_disp_m = max(max_disp_m, st["max_disp_mm"] * 1e-3)
            say(
                f"      {name}: points={st['n_points']}, surf_dist_mean={st['mean_surface_dist_mm']:.2f} mm "
                f"(p99={st['p99_surface_dist_mm']:.2f} mm), max_disp={st['max_disp_mm']:.2f} mm"
            )
            values = "\n".join(f"({x:.9g} {y:.9g} {z:.9g})" for x, y, z in disp)
            entries.append(
                f"    {name}\n    {{\n        type fixedValue;\n"
                f"        value nonuniform List<vector>\n{len(disp)}\n(\n"
                f"{values}\n);\n    }}\n"
            )
        else:
            entries.append(f"    {name} {{ type fixedValue; value uniform (0 0 0); }}\n")

    out_dir = Path(case) / str(time_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    text = (
        "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class pointVectorField;\n"
        "    object pointDisplacement;\n}\ndimensions [0 1 0 0 0 0 0];\n"
        "internalField uniform (0 0 0);\nboundaryField\n{\n"
        + "".join(entries)
        + "}\n"
    )
    (out_dir / "pointDisplacement").write_bytes(text.encode("ascii"))
    return {"max_disp_m": max_disp_m, "patches": stats}
