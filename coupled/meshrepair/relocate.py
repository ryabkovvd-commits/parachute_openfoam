"""Improve volume points near the residual determinant and interpolation defects."""
import numpy as np
from scipy.optimize import minimize
from .agglomerate import dot, mesh_metrics, weights_from_distances


def accumulate(indices, values, n):
    result = np.zeros((n, *values.shape[1:]))
    np.add.at(result, indices, values)
    return result


class Star:
    def __init__(self, mesh, point, touching):
        self.mesh, self.point = mesh, point
        self.cells = np.unique(np.r_[mesh.owner[touching],mesh.nei[touching]])
        self.n = len(self.cells)
        groups = [mesh.around(cell) for cell in self.cells]
        flat = np.concatenate(groups)
        self.faces, self.local_face = np.unique(flat, return_inverse=True)
        self.cell_index = np.repeat(np.arange(self.n), [len(group) for group in groups])
        self.sign = np.where(mesh.owner[flat] == self.cells[self.cell_index], 1., -1.)
        self.internal = self.faces < mesh.n_internal
        self.internal_incidence = self.internal[self.local_face]
        self.in_face = self.local_face[self.internal_incidence]
        self.in_cell = self.cell_index[self.internal_incidence]
        self.internal_counts = np.bincount(self.in_cell,minlength=self.n)
        self.origin = mesh.centers_c[self.cells].copy()
        self.face_geometry = mesh.points[mesh.faces[self.faces]].copy()
        self.touched = mesh.faces[self.faces] == point
        adjacent = np.unique(mesh.faces[touching])
        lengths = np.linalg.norm(mesh.points[adjacent[adjacent != point]] - mesh.points[point], axis=1)
        self.scale = float(np.quantile(lengths, .40))
        self.start = mesh.points[point].copy()
        interior = self.faces[self.internal]
        self.owner_global, self.nei_global = mesh.owner[interior],mesh.nei[interior]
        direct = {cell:i for i,cell in enumerate(self.cells)}
        self.owner_local = np.array([direct.get(cell,-1) for cell in self.owner_global])
        self.nei_local = np.array([direct.get(cell,-1) for cell in self.nei_global])
        self.local_convex = []
        for i, group in enumerate(groups):
            if len(group) > 4:
                sign = np.where(mesh.owner[group] == self.cells[i], 1., -1.)
                self.local_convex.append((np.searchsorted(self.faces, group),sign))
        self.old = self.evaluate(np.zeros(3))

    def evaluate(self, dx):
        mesh = self.mesh
        geometry = self.face_geometry.copy()
        geometry[self.touched] = self.start + self.scale * dx
        face_center = geometry.mean(axis=1)
        area = np.cross(geometry[:,1] - geometry[:,0],geometry[:,2] - geometry[:,0]) / 2
        offset = face_center[self.local_face] - self.origin[self.cell_index]
        pyramids = self.sign * dot(area[self.local_face],offset) / 3
        volumes = np.bincount(self.cell_index,pyramids,minlength=self.n)
        centers = self.origin + accumulate(self.cell_index,.75*pyramids[:,None]*offset,self.n) / (
            np.maximum(volumes,1.e-30)[:,None])
        normals = area[self.in_face]
        norm = np.linalg.norm(normals,axis=1)
        mean_area = np.bincount(self.in_cell,norm,minlength=self.n) / np.maximum(1,self.internal_counts)
        matrix = accumulate(self.in_cell, normals[:,:,None]*normals[:,None,:], self.n)
        det = np.abs(np.linalg.det(matrix / np.maximum(mean_area[:,None,None]**2,1.e-60)) / 8)
        f = face_center[self.internal]
        internal_area = area[self.internal]

        def updated(values, whole, local):
            return np.where(local[:,None] >= 0, values[np.maximum(local,0)], whole)

        own = updated(centers,mesh.centers_c[self.owner_global],self.owner_local)
        nei = updated(centers,mesh.centers_c[self.nei_global],self.nei_local)
        own_volume = np.where(self.owner_local>=0,volumes[np.maximum(self.owner_local,0)],
                              mesh.volume[self.owner_global])
        nei_volume = np.where(self.nei_local>=0,volumes[np.maximum(self.nei_local,0)],
                              mesh.volume[self.nei_global])
        ratio = np.minimum(own_volume,nei_volume) / np.maximum(np.maximum(own_volume,nei_volume),1.e-30)
        O = dot(f-own,internal_area)
        N = dot(nei-f,internal_area)
        weight = weights_from_distances(np.abs(O),np.abs(N))
        full_delta = nei-own
        delta_length = np.linalg.norm(full_delta,axis=1)
        cosine = (O+N) / np.maximum(delta_length*np.linalg.norm(internal_area,axis=1),1.e-30)
        skew = f-own-full_delta*(O/np.maximum(O+N,1.e-30))[:,None]
        skew_mag = np.linalg.norm(skew,axis=1)
        skew_unit = skew/np.maximum(skew_mag[:,None],1.e-30)
        denom = np.maximum(.2*delta_length,
            np.abs(np.einsum("fpk,fk->fp",geometry[self.internal]-f[:,None],skew_unit)).max(axis=1))
        skewness = skew_mag / np.maximum(denom,1.e-30)
        quality = (det,weight,ratio,cosine,skewness)
        return centers,volumes,face_center,area,quality

    def quality_losses(self, state, dx):
        centers,volumes,fac,area,qualities = state
        det,weight,ratio,cosine,skewness = qualities
        threshold = (.00109,.0515,.0105,.035)
        scores = [np.maximum(0,1.-x/target) for x,target in zip((det,weight,ratio,cosine),threshold)]
        skew_bad = np.maximum(0,skewness/3.90 - 1)
        outward = self.sign * dot(fac[self.local_face]-centers[self.cell_index],area[self.local_face])
        invalid_center = np.minimum(0.,outward / max(self.scale**3,1.e-30))
        score = 9*sum(dot(p,p) for p in scores) + 35*dot(skew_bad,skew_bad)
        score += 1.e4*(dot(invalid_center,invalid_center) + np.count_nonzero(volumes<=0))
        for faces,sign in self.local_convex:
            normals = area[faces]*sign[:,None]
            proximity = (fac[faces] @ normals.T - dot(fac[faces],normals)[None,:]) / (
                np.maximum(np.linalg.norm(normals,axis=1),1e-30)[None,:] * self.scale)
            excess = np.maximum(0.,proximity)
            score += 1.e5 * np.sum(excess**2)
        return float(score + 0.00006*dot(dx,dx))

    def min_search(self, iterations):
        origin = np.zeros(3)
        lost = self.quality_losses(self.old,origin)
        if lost < 1.e-7:
            return False
        def objective(v):
            return self.quality_losses(self.evaluate(v),v)
        candidate = minimize(objective,origin,method="L-BFGS-B",bounds=[(-.48,.48)]*3,
                             options={"maxiter":iterations,"maxfun":iterations*5,"ftol":2e-8,"gtol":1e-6})
        x = candidate.x
        new = self.evaluate(x)
        if candidate.fun >= lost - 1.e-7 or np.min(new[1]) <= 0:
            return False
        old_det,old_weight,old_ratio,old_cosine,old_skew = self.old[4]
        det,weight,ratio,cosine,skew = new[4]
        if (np.any((ratio < .01001) & (old_ratio >= .01001))
                or np.any((skew > 3.99) & (old_skew <= 3.99))
                or np.any((cosine <= .003) & (old_cosine > .003))
                or np.any((weight < .05001) & (old_weight >= .05001))):
            return False
        if np.count_nonzero(det < .001) > np.count_nonzero(old_det < .001):
            return False
        for faces,sign in self.local_convex:
            fc = new[2][faces]
            outward = new[3][faces]*sign[:,None]
            rel = fc[:,None,:]-fc[None,:,:]
            angle = np.einsum("ijk,jk->ij",rel,outward)/np.maximum(
                np.linalg.norm(rel,axis=2)*np.linalg.norm(outward,axis=1)[None,:],1.e-30)
            np.fill_diagonal(angle,-1.)
            if np.any(angle > -3.e-6):
                return False
        self.mesh.points[self.point] = self.start + self.scale * x
        self.mesh.centers_c[self.cells],self.mesh.volume[self.cells] = new[:2]
        self.mesh.centers_f[self.faces],self.mesh.area_f[self.faces] = new[2:4]
        return True

