"""Retetrahedralize individual convex volumes with an optimized interior point."""
from itertools import combinations
import numpy as np
from scipy.optimize import minimize
from .agglomerate import dot, weights_from_distances


def accumulate(ids, values, n):
    result = np.zeros((n,*values.shape[1:]))
    np.add.at(result,ids,values)
    return result


class StarSplit:
    def __init__(self, mesh, cell):
        self.mesh,self.cell = mesh,cell
        self.faces = mesh.around(cell)
        self.n = len(self.faces)
        self.vertex_ids = mesh.faces[self.faces]
        self.xyz = mesh.points[self.vertex_ids]
        self.fc = mesh.centers_f[self.faces]
        self.normal = mesh.area_f[self.faces].copy()
        self.normal *= np.where(mesh.owner[self.faces] == cell, 1, -1)[:,None]
        self.internal = self.faces < mesh.n_internal
        self.nei = np.array([mesh.other(cell,face) for face in self.faces[self.internal]],dtype=np.int32)
        self.center = mesh.centers_c[cell]
        self.scale = np.cbrt(mesh.volume[cell])
        self.child_pairs = []
        self.edges = []
        for i,j in combinations(range(self.n),2):
            edge = np.intersect1d(self.vertex_ids[i],self.vertex_ids[j],assume_unique=True)
            if len(edge) == 2:
                self.child_pairs.append((i,j))
                self.edges.append(edge)
        self.child_pairs = np.asarray(self.child_pairs)
        self.edges = np.asarray(self.edges)
        self.s = mesh.points[self.edges]
        assert len(self.edges)*2 == self.n*3
        self.w0_idx = np.r_[self.child_pairs[:,0],self.child_pairs[:,1],np.flatnonzero(self.internal)]

    def geometry(self, point):
        ctr = .75 * self.fc + .25 * point
        vol = dot(self.fc - point,self.normal)/3
        areas = np.cross(self.s[:,1]-self.s[:,0],point-self.s[:,0]) / 2
        af = (self.s.sum(axis=1)+point)/3
        ix,jx = self.child_pairs.T
        orientation = np.where(dot(ctr[jx]-ctr[ix],areas)>0,1,-1)
        areas *= orientation[:,None]
        return ctr,vol,areas,af,orientation

    def metrics(self, point):
        ctr,vol,areas,af,_ = self.geometry(point)
        ix,jx = self.child_pairs.T
        newer = np.vstack((areas, self.normal[self.internal]))
        nrm = np.linalg.norm(newer,axis=1)
        external = self.mesh.centers_c[self.nei]
        left = np.vstack((ctr[ix],ctr[self.internal]))
        right = np.vstack((ctr[jx],external))
        triangle_point = np.vstack((af,self.fc[self.internal]))
        v0 = np.r_[vol[ix],vol[self.internal]]
        v1 = np.r_[vol[jx],self.mesh.volume[self.nei]]
        dp = dot(triangle_point-left,newer)
        dn = dot(right-triangle_point,newer)
        delta = right-left
        dlen = np.linalg.norm(delta,axis=1)
        cosine = (dp+dn)/np.maximum(nrm*dlen,1e-30)
        weight = weights_from_distances(np.abs(dp),np.abs(dn))
        ratio = np.minimum(v0,v1)/np.maximum(np.maximum(v0,v1),1e-30)
        skew = triangle_point-left-delta*(dp/np.maximum(dp+dn,1e-30))[:,None]
        magnitude = np.linalg.norm(skew,axis=1)
        unit = skew/np.maximum(magnitude[:,None],1e-30)
        coords = np.vstack((np.concatenate((self.s,np.broadcast_to(point,(len(self.s),1,3))),axis=1),
                            self.xyz[self.internal]))
        denom = np.maximum(.2*dlen,np.abs(np.einsum("fpk,fk->fp",coords-triangle_point[:,None],unit)).max(axis=1))
        skewness = magnitude/np.maximum(denom,1e-30)
        n_incidence = np.vstack((areas,areas,self.normal[self.internal]))
        lengths = np.linalg.norm(n_incidence,axis=1)
        areas_mean = (np.bincount(self.w0_idx,lengths,minlength=self.n)
                     /np.bincount(self.w0_idx,minlength=self.n))
        tensor = accumulate(self.w0_idx,n_incidence[:,:,None]*n_incidence[:,None,:],self.n)
        determinant = np.abs(np.linalg.det(tensor/np.maximum(areas_mean[:,None,None]**2,1.e-60))/8)
        return determinant,weight,ratio,cosine,skewness,vol

    def choose(self):
        def objective(x):
            det,w,r,c,skew,volume = self.metrics(self.center + self.scale*x)
            data = (det,w,r,c)
            targets = (.00115,.0515,.0105,.035)
            cost = 0.
            for values,target in zip(data,targets):
                warning = np.maximum(0.,1-values/target)
                cost += dot(warning,warning)
            bad = np.maximum(0.,skew/3.92-1.)
            return float(cost+3.*dot(bad,bad)+1e-6*dot(x,x)) + 1.e4*np.maximum(
                0.,.00005-volume/max(self.mesh.volume[self.cell],1e-30)).sum()

        origin = np.zeros(3)
        score = objective(origin)
        result = minimize(objective,origin,method="L-BFGS-B",bounds=[(-.70,.70)]*3,
                          options={"maxiter":22,"maxfun":112,"ftol":2e-8,"gtol":1e-6}) if score>1e-9 else None
        point = self.center + self.scale * (origin if result is None or result.fun > score else result.x)
        det,w,r,c,skew,volume = self.metrics(point)
        if (min(det)<.00101 or min(w)<.05005 or min(r)<.01005 or min(c)<.018
                or max(skew)>3.96 or min(volume)<.00025*self.mesh.volume[self.cell]):
            return None
        return point


def remesh(mesh, stars):
    owners,neighbours = mesh.owner.copy(),mesh.nei.copy()
    new_faces,new_owners,new_neighbours,new_points = [],[],[],[]
    next_cell = mesh.n_cell
    for star,point in stars:
        new_point = len(mesh.points)+len(new_points)
        new_points.append(point)
        children = np.r_[star.cell,np.arange(next_cell,next_cell+star.n-1)]
        next_cell += star.n-1
        for face,cell in zip(star.faces,children):
            if owners[face] == star.cell:
                owners[face] = cell
            else:
                assert neighbours[face] == star.cell
                neighbours[face] = cell
        orientations = star.geometry(point)[-1]
        for (i,j),edge,sign in zip(star.child_pairs,star.edges,orientations):
            new_faces.append([*(edge if sign>0 else edge[::-1]),new_point])
            new_owners.append(children[i])
            new_neighbours.append(children[j])
    ni = mesh.n_internal
    return (np.vstack((mesh.faces[:ni],np.asarray(new_faces,dtype=np.int32).reshape(-1,3),mesh.faces[ni:])),
            np.r_[owners[:ni],np.asarray(new_owners,dtype=np.int32),owners[ni:]],
            np.r_[neighbours,np.asarray(new_neighbours,dtype=np.int32)],
            np.vstack((mesh.points,np.asarray(new_points).reshape(-1,3))),next_cell)

