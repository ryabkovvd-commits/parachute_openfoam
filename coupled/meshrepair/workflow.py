"""Run a bounded series of local repairs and keep the original boundary."""
from collections import Counter

import numpy as np

from .agglomerate import Repair, mesh_metrics
from .relocate import Star
from .stars import StarSplit, remesh
from .topology import Mesh, build_split, write_mesh


def bad_counts(mesh):
    det,weights = mesh_metrics(mesh)
    return int(np.count_nonzero(det < .001)), int(np.count_nonzero(weights < .05))


def split_boundary_cells(mesh):
    det,_ = mesh_metrics(mesh)
    degrees = np.bincount(mesh.owner[:mesh.n_internal],minlength=mesh.n_cell)
    degrees += np.bincount(mesh.nei,minlength=mesh.n_cell)
    cells = np.flatnonzero((det < .001) & (degrees <= 2))
    tets = [cell for cell in cells if len(mesh.around(cell)) == 4]
    return (build_split(mesh,tets) if tets else None), {"split_tetrahedra":len(tets)}


def merge_convex_cells(mesh):
    det,weight = mesh_metrics(mesh)
    dynamic = Repair(mesh)
    options = (.00105,.0502,.0349,8)
    operations = Counter()

    def improve(group,name):
        selected = dynamic.best(group,options,4)
        if selected is not None:
            decision,cells = selected
            dynamic.apply(cells,decision)
            operations[name] += 1

    for face in sorted(np.flatnonzero(weight < .05),key=weight.__getitem__):
        if face not in dynamic.removed and dynamic.weight(face) < .05:
            improve((dynamic.root(mesh.owner[face]),dynamic.root(mesh.nei[face])),"weight")
    for cell in sorted(np.flatnonzero(det < .001),key=det.__getitem__):
        root = dynamic.root(cell)
        if dynamic.det(dynamic.cell(root)) < .001:
            improve((root,),"determinant")
    return (dynamic.result() if operations else None), dict(operations)


def split_with_quality_control(mesh):
    det,weights = mesh_metrics(mesh)
    weak = np.flatnonzero(weights < .05)
    adjacent = set(mesh.owner[weak]) | set(mesh.nei[weak])
    targets = sorted(set(np.flatnonzero(det < .001)) - adjacent,key=det.__getitem__)
    forbidden = set()
    selected = []
    for cell in [*sorted(adjacent),*targets]:
        if cell in forbidden:
            continue
        star = StarSplit(mesh,cell)
        point = star.choose()
        if point is not None:
            selected.append((star,point))
            forbidden.update(star.nei)
            forbidden.add(cell)
    return (remesh(mesh,selected) if selected else None), {"optimized_splits":len(selected)}


def move_interior_points(mesh):
    face_ids = np.repeat(np.arange(len(mesh.faces),dtype=np.int32),3)
    point_ids = mesh.faces.ravel()
    ordered = face_ids[np.argsort(point_ids,kind="stable")]
    starts = np.r_[0,np.cumsum(np.bincount(point_ids,minlength=len(mesh.points)))]
    fixed = np.zeros(len(mesh.points),dtype=bool)
    fixed[mesh.faces[mesh.n_internal:].ravel()] = True
    reports = []
    for _ in range(5):
        determinants,weights = mesh_metrics(mesh)
        targets_d = np.flatnonzero(determinants < .001)
        targets_w = np.flatnonzero(weights < .05)
        if not len(targets_d) and not len(targets_w):
            break
        faces = np.unique(np.concatenate([targets_w,*[mesh.around(cell) for cell in targets_d]]))
        choices,count = np.unique(mesh.faces[faces].ravel(),return_counts=True)
        choices = choices[np.argsort(-count,kind="stable")]
        moves = 0
        for point in choices[~fixed[choices]]:
            touching = ordered[starts[point]:starts[point+1]]
            if Star(mesh,point,touching).min_search(42):
                moves += 1
        reports.append({"cells_before":len(targets_d),"faces_before":len(targets_w),"moves":moves})
        if not moves:
            break
    topology = mesh.faces.copy(),mesh.owner.copy(),mesh.nei.copy(),mesh.points,mesh.n_cell
    return (topology if any(row["moves"] for row in reports) else None), {"relocation":reports}


def local_repairs(start,runner_root,record):
    case = start
    for name,method in (
        ("boundary_split",split_boundary_cells),("convex_merge",merge_convex_cells),
        ("interior_relocation",move_interior_points),("optimized_split",split_with_quality_control),
    ):
        poly = case/"constant/polyMesh"
        mesh = Mesh(poly,poly/"sets")
        before = bad_counts(mesh)
        if before == (0,0):
            break
        result,details = method(mesh)
        report = {"stage":name,"bad_cells_before":before[0],"bad_faces_before":before[1],**details}
        if result is not None:
            case = runner_root/name
            report.update(write_mesh(mesh,result,case))
        record.append(report)
    return case
