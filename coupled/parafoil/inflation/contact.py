"""Experimental frictionless self-contact of the structural triangle surface.

Nonincident vertex/triangle and edge/edge distances, logarithmic barrier,
and conservative advancement of every proposed linear path. This is not an
implementation of the complete IPC method (no friction or mollification).
Suspension cords and the smoothed CFD STL are outside this contact surface.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree


class ContactError(ValueError):
    """Invalid initial geometry or infeasible contact state."""


@dataclass(frozen=True)
class ContactOptions:
    gap: float = 1e-4
    band: float = 5e-4
    stiffness: float | None = None
    max_iterations: int = 8000

    def __post_init__(self):
        if not np.isfinite([self.gap,self.band]).all() or min(self.gap,self.band)<=0:
            raise ValueError('Contact gap and activation band must be finite and positive')
        if self.stiffness is not None and (not np.isfinite(self.stiffness)or self.stiffness<=0):
            raise ValueError('Contact stiffness must be finite and positive')
        if self.max_iterations<1:raise ValueError('Contact iteration limit must be positive')


def triangle_indices(quads):
    ids=np.vstack([quads[:,[0,1,2]],quads[:,[0,2,3]]])
    return ids[np.array([len(set(x))==3 for x in ids],dtype=bool)]


def _bounds(p,ids,delta=None):
    xyz=p[ids];lo=xyz.min(1);hi=xyz.max(1)
    if delta is not None:
        end=xyz+delta[ids];lo=np.minimum(lo,end.min(1));hi=np.maximum(hi,end.max(1))
    return lo,hi


def _pairs(bounds_a,bounds_b,padding,same=False):
    lo,hi=bounds_a;other_lo,other_hi=bounds_b
    centre=(lo+hi)/2;other_centre=(other_lo+other_hi)/2
    radius=np.linalg.norm(hi-lo,axis=1)/2
    other_radius=np.linalg.norm(other_hi-other_lo,axis=1)/2
    neighbours=cKDTree(other_centre).query_ball_point(centre,radius+other_radius.max()+padding)
    lengths=np.fromiter(map(len,neighbours),dtype=int,count=len(neighbours))
    if not lengths.sum():return np.empty((0,2),dtype=int)
    a=np.repeat(np.arange(len(centre)),lengths);b=np.concatenate(neighbours).astype(int)
    keep=np.all(hi[a]+padding>=other_lo[b],axis=1)&np.all(other_hi[b]+padding>=lo[a],axis=1)
    if same:keep&=b>a
    return np.column_stack([a[keep],b[keep]])


def point_triangle(p,tri):
    """Closest barycentric point, including all boundary features."""
    a,b,c=np.moveaxis(tri,1,0);e=b-a;f=c-a;d=p-a
    aa=np.sum(e*e,1);ab=np.sum(e*f,1);bb=np.sum(f*f,1)
    ad=np.sum(e*d,1);bd=np.sum(f*d,1);den=aa*bb-ab*ab
    if np.any(den<=1e-28):raise ContactError('Degenerate contact triangle')
    u=(ad*bb-bd*ab)/den;v=(bd*aa-ad*ab)/den
    weights=np.column_stack([1-u-v,u,v])
    closest=np.einsum('nj,nji->ni',weights,tri)
    best=np.sum((p-closest)**2,1);best[np.any(weights<0,1)]=np.inf
    for i,j in [(0,1),(1,2),(2,0)]:
        edge=tri[:,j]-tri[:,i];t=np.clip(np.sum((p-tri[:,i])*edge,1)/np.sum(edge*edge,1),0,1)
        q=tri[:,i]+t[:,None]*edge;ds=np.sum((p-q)**2,1);better=ds<best
        w=np.zeros_like(weights);w[:,i]=1-t;w[:,j]=t
        weights=np.where(better[:,None],w,weights);best=np.minimum(best,ds)
    closest=np.einsum('nj,nji->ni',weights,tri)
    return p-closest,weights


def edge_edge(a,b,c,d):
    e=b-a;f=d-c;w=a-c
    aa=np.sum(e*e,1);bb=np.sum(e*f,1);cc=np.sum(f*f,1)
    dd=np.sum(e*w,1);ee=np.sum(f*w,1);den=aa*cc-bb*bb
    if np.any(np.minimum(aa,cc)<=1e-28):raise ContactError('Degenerate contact edge')
    s=np.divide(bb*ee-cc*dd,den,out=np.zeros_like(den),where=den>1e-14*aa*cc)
    s=np.clip(s,0,1);t=(bb*s+ee)/cc
    s=np.where(t<0,np.clip(-dd/aa,0,1),s)
    s=np.where(t>1,np.clip((bb-dd)/aa,0,1),s);t=np.clip(t,0,1)
    return a+s[:,None]*e-c-t[:,None]*f,s,t


def _segment_hit(p,q,tri,geometric_tolerance=1e-10):
    e=tri[:,1]-tri[:,0];f=tri[:,2]-tri[:,0];direction=q-p
    h=np.cross(direction,f);det=np.sum(e*h,1)
    valid=np.abs(det)>1e-12*np.linalg.norm(e,axis=1)*np.linalg.norm(f,axis=1)*np.linalg.norm(direction,axis=1)
    inv=np.divide(1.,det,out=np.zeros_like(det),where=valid)
    offset=p-tri[:,0];u=np.sum(offset*h,1)*inv;cross=np.cross(offset,e)
    v=np.sum(direction*cross,1)*inv;t=np.sum(f*cross,1)*inv
    eps=1e-9
    point=p+t[:,None]*direction
    away=(np.linalg.norm(point-p,axis=1)>geometric_tolerance)&(np.linalg.norm(point-q,axis=1)>geometric_tolerance)
    return valid&away&(u>eps)&(v>eps)&(u+v<1-eps)&(t>eps)&(t<1-eps)


def intersection_pairs(p,triangles):
    """Strict triangle penetration plus coplanar area overlap, including neighbours."""
    bounds = _bounds(p,triangles)
    return intersections_in_pairs(p,triangles,_pairs(bounds,bounds,0.,True))


def intersections_in_pairs(p, triangles, pairs, *, geometric_tolerance=None):
    """Test the supplied potentially intersecting triangle pairs."""
    if not len(pairs):return pairs
    xyz=p[triangles];a=xyz[pairs[:,0]];b=xyz[pairs[:,1]]
    if geometric_tolerance is None:
        geometric_tolerance=1e-9*max(float(np.linalg.norm(np.ptp(p,axis=0))),1e-3)
    hit=np.zeros(len(pairs),dtype=bool)
    first,second = triangles[pairs[:,0]],triangles[pairs[:,1]]
    common = first[:,:,None] == second[:,None,:]
    first_shared,second_shared = common.any(axis=2),common.any(axis=1)
    for k in range(3):
        j = (k+1)%3
        # A noncoplanar segment with a known endpoint on the triangle plane
        # cannot hit the same plane again. Reject roundoff near shared vertices.
        eligible = ~(first_shared[:,k] | first_shared[:,j])
        hit[eligible] |= _segment_hit(a[eligible,k],a[eligible,j],b[eligible],geometric_tolerance)
        eligible = ~(second_shared[:,k] | second_shared[:,j])
        hit[eligible] |= _segment_hit(b[eligible,k],b[eligible,j],a[eligible],geometric_tolerance)
    na=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);nb=np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0])
    la=np.linalg.norm(na,axis=1);lb=np.linalg.norm(nb,axis=1)
    if np.any(np.minimum(la,lb)<=1e-20):raise ContactError('Degenerate contact surface')
    na/=la[:,None];nb/=lb[:,None]
    coplanar=(np.linalg.norm(np.cross(na,nb),axis=1)<1e-10)&(np.abs(np.sum((b[:,0]-a[:,0])*na,1))<1e-10)
    for k in np.flatnonzero(coplanar):
        axes=np.delete(np.arange(3),np.argmax(np.abs(na[k])))
        x=a[k][:,axes];y=b[k][:,axes];overlap=True
        for triangle in [x,y]:
            for i in range(3):
                edge=triangle[(i+1)%3]-triangle[i];axis=np.array([-edge[1],edge[0]])
                axis/=np.linalg.norm(axis);px=x@axis;py=y@axis
                if min(px.max(),py.max())-max(px.min(),py.min())<=1e-10:
                    overlap=False;break
            if not overlap:break
        hit[k]|=overlap
    return pairs[hit]


class SelfContact:
    def __init__(self,position,quads,options,stiffness):
        self.options=options;self.stiffness=stiffness if options.stiffness is None else options.stiffness
        if not np.isfinite(self.stiffness)or self.stiffness<=0:
            raise ValueError('A positive numerical contact stiffness is required')
        self.triangles=triangle_indices(quads)
        if not len(self.triangles):raise ContactError('Contact requires a fabric surface')
        self.vertices=np.unique(self.triangles)
        self.edges=np.unique(np.sort(np.vstack([self.triangles[:,[0,1]],self.triangles[:,[1,2]],self.triangles[:,[2,0]]]),axis=1),axis=0)
        lengths=np.linalg.norm(position[self.edges[:,1]]-position[self.edges[:,0]],axis=1)
        self.skin=max(options.band,.25*float(np.median(lengths)))
        self._cache_position=None;self._cache_pairs=None;self._cache_distances=None
        hits=intersection_pairs(position,self.triangles)
        if len(hits):raise ContactError(f'Initial self-contact geometry has {len(hits)} intersecting triangle pairs; use a valid seed')
        self.energy_force(position)

    def nearby(self,p,delta=None):
        """Verlet list: a skin covers relative feature motion up to2*max|dx|."""
        if self._cache_position is not None:
            change=float(np.linalg.norm(p-self._cache_position,axis=1).max())
            if delta is not None:
                change=max(change,float(np.linalg.norm(p+delta-self._cache_position,axis=1).max()))
            if change<.5*self.skin:return self._cache_pairs
        if delta is not None:return self.candidates(p,self.options.gap,delta)
        self._cache_position=p.copy()
        limit=self.options.gap+self.options.band+self.skin
        vf,ee=self.candidates(p,limit)
        distances=[]
        if len(vf):
            vertex=self.vertices[vf[:,0]];tri=self.triangles[vf[:,1]]
            delta,_=point_triangle(p[vertex],p[tri])
            distance=np.linalg.norm(delta,axis=1);keep=distance<=limit
            vf=vf[keep];distances.append(distance[keep])
        else:distances.append(np.empty(0))
        if len(ee):
            a=self.edges[ee[:,0]];b=self.edges[ee[:,1]]
            delta,_,_=edge_edge(p[a[:,0]],p[a[:,1]],p[b[:,0]],p[b[:,1]])
            distance=np.linalg.norm(delta,axis=1);keep=distance<=limit
            ee=ee[keep];distances.append(distance[keep])
        else:distances.append(np.empty(0))
        self._cache_pairs=vf,ee
        self._cache_distances=distances
        return self._cache_pairs

    def relevant(self,p,delta=None):
        pairs=self.nearby(p,delta)
        if pairs is not self._cache_pairs:return pairs
        result=[];change=p-self._cache_position
        cutoff=self.options.gap+(self.options.band if delta is None else 0.)
        for kind,current,distance in zip(['vf','ee'],pairs,self._cache_distances):
            if not len(current):result.append(current);continue
            if kind=='vf':
                vertex=self.vertices[current[:,0]];tri=self.triangles[current[:,1]]
                bound=np.linalg.norm(change[vertex,None,:]-change[tri],axis=2).max(1)
                if delta is not None:
                    end=change+delta
                    bound=np.maximum(bound,np.linalg.norm(end[vertex,None,:]-end[tri],axis=2).max(1))
            else:
                a=self.edges[current[:,0]];b=self.edges[current[:,1]]
                bound=np.linalg.norm(change[a][:,:,None,:]-change[b][:,None,:,:],axis=3).max(axis=(1,2))
                if delta is not None:
                    end=change+delta
                    bound=np.maximum(bound,np.linalg.norm(end[a][:,:,None,:]-end[b][:,None,:,:],axis=3).max(axis=(1,2)))
            # Lipschitz lower bound: far features need no exact closest point.
            result.append(current[distance-bound<=cutoff])
        return tuple(result)

    def candidates(self,p,padding,delta=None):
        vf=_pairs(_bounds(p,self.vertices[:,None],delta),_bounds(p,self.triangles,delta),padding)
        if len(vf):
            point=self.vertices[vf[:,0]];tri=self.triangles[vf[:,1]]
            vf=vf[~np.any(point[:,None]==tri,axis=1)]
        ee=_pairs(_bounds(p,self.edges,delta),_bounds(p,self.edges,delta),padding,True)
        if len(ee):
            a=self.edges[ee[:,0]];b=self.edges[ee[:,1]]
            ee=ee[~np.any(a[:,:,None]==b[:,None,:],axis=(1,2))]
        return vf,ee

    def features(self,p,vf,ee):
        groups=[]
        if len(vf):
            vertex=self.vertices[vf[:,0]];tri=self.triangles[vf[:,1]]
            delta,bary=point_triangle(p[vertex],p[tri])
            groups.append((np.column_stack([vertex,tri]),np.column_stack([np.ones(len(vertex)),-bary]),delta))
        if len(ee):
            a=self.edges[ee[:,0]];b=self.edges[ee[:,1]]
            delta,s,t=edge_edge(p[a[:,0]],p[a[:,1]],p[b[:,0]],p[b[:,1]])
            groups.append((np.column_stack([a,b]),np.column_stack([1-s,s,-(1-t),-t]),delta))
        return groups

    def energy_force(self,p):
        opt=self.options;vf,ee=self.relevant(p)
        force=np.zeros_like(p);energy=0.;count=0;minimum=np.inf
        for ids,weights,delta in self.features(p,vf,ee):
            distance=np.linalg.norm(delta,axis=1)
            if len(distance):minimum=min(minimum,float(distance.min()))
            s=distance-opt.gap
            if np.any(s<=0):raise ContactError('Contact clearance violated; no penetrated state accepted')
            active=s<opt.band
            if not active.any():continue
            ids=ids[active];weights=weights[active];s=s[active];d=distance[active]
            log=np.log(s/opt.band);offset=s-opt.band
            energy+=float(-self.stiffness*np.sum(offset**2*log))
            derivative=self.stiffness*(-2*offset*log-offset**2/s)
            push=(-derivative/d)[:,None]*delta[active]
            np.add.at(force,ids.ravel(),(weights[:,:,None]*push[:,None,:]).reshape(-1,3))
            count+=len(ids)
        return energy,force,dict(active_features=count,minimum_distance_m=None if np.isinf(minimum)else minimum)

    def safe_fraction(self,p,delta,*,iterations=80):
        """Conservative advancement using a Lipschitz bound on feature distance.

        A finite iteration limit only shortens the permitted step; it cannot
        license an unresolved interval. The returned path remains on the
        feasible side of the specified gap within floating-point precision.
        """
        if np.max(np.linalg.norm(delta,axis=1))<1e-16:return 1.
        opt=self.options;vf,ee=self.relevant(p,delta)
        permitted=1.
        for kind,pairs in [('vf',vf),('ee',ee)]:
            if not len(pairs):continue
            if kind=='vf':
                vertex=self.vertices[pairs[:,0]];tri=self.triangles[pairs[:,1]]
                speed=np.linalg.norm(delta[vertex,None,:]-delta[tri],axis=2).max(1)
                ids=np.column_stack([vertex,tri])
            else:
                a=self.edges[pairs[:,0]];b=self.edges[pairs[:,1]]
                speed=np.linalg.norm(delta[a][:,:,None,:]-delta[b][:,None,:,:],axis=3).max(axis=(1,2))
                ids=np.column_stack([a,b])
            t=np.zeros(len(pairs));done=speed<1e-16;t[done]=1.
            for _ in range(iterations):
                active=~done
                if not active.any():break
                x=p[ids[active]]+t[active,None,None]*delta[ids[active]]
                if kind=='vf':difference,_=point_triangle(x[:,0],x[:,1:])
                else:difference,_,_=edge_edge(x[:,0],x[:,1],x[:,2],x[:,3])
                distance=np.linalg.norm(difference,axis=1)
                clearance=distance-opt.gap
                if np.any(clearance<=0):raise ContactError('CCD started from an invalid or numerically unresolved state')
                step=.9*clearance/speed[active]
                current=np.flatnonzero(active);remaining=1-t[active]
                finished=step>=remaining
                t[current]+=np.minimum(step,remaining)
                done[current[finished]]=True
                # Stop close to impact without ever declaring the rest safe.
                close=step<1e-10
                if close.any():
                    permitted=min(permitted,float(t[current[close]].min()))
                    done[current[close]]=True
            if np.any(~done):permitted=min(permitted,float(t[~done].min()))
        return permitted
