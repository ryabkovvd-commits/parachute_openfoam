"""Build the conformal tetrahedral fallback for the Nosarev sector workflow."""
import re

import numpy as np
from scipy.spatial import cKDTree

from mesh_preflight import leaf_pairs


def box_from_block_mesh(path):
    text = path.read_text(encoding="utf-8")
    scale = re.search(r"\b(?:scale|convertToMeters)\s+([+\-.\deE]+)\s*;",text)
    block = re.search(r"\bvertices\s*\((.*?)\)\s*;",text,re.S)
    if not block:
        raise ValueError("Missing blockMesh vertices for the fallback")
    points = np.array([np.fromstring(row,sep=" ") for row in re.findall(r"\(([^()]+)\)",block[1])])
    if points.shape != (8,3) or not np.isfinite(points).all():
        raise ValueError("The Gmsh fallback only supports an axis-aligned rectangular domain")
    lower,upper = points.min(axis=0),points.max(axis=0)
    if np.any(upper <= lower) or len(np.unique(points,axis=0))!=8 or np.any(
            (points!=lower)&(points!=upper)):
        raise ValueError("The Gmsh fallback only supports an axis-aligned rectangular domain")
    factor = float(scale[1]) if scale else 1.
    if not np.isfinite(factor) or factor<=0:
        raise ValueError("Invalid blockMesh scale")
    return np.r_[lower,upper-lower]*factor


def panels(grid,pole,counts):
    rings = [ring[::len(ring)//count] for ring,count in zip(grid,counts)]
    starts = np.r_[0,np.cumsum(counts)]
    facets = []
    for layer,(inside,outside) in enumerate(zip(counts,counts[1:])):
        ratio = outside//inside
        if ratio not in (1,2) or ratio*inside!=outside:
            raise ValueError("Incompatible apex transition")
        for i in range(inside):
            a,b = starts[layer]+i,starts[layer]+(i+1)%inside
            c,d = starts[layer+1]+ratio*i,starts[layer+1]+(ratio*i+1)%outside
            if ratio == 1:
                facets.extend(((a,b,d),(a,d,c)))
            else:
                e = starts[layer+1]+(ratio*i+2)%outside
                facets.extend(((a,b,d),(a,d,c),(b,e,d)))
    facets.extend((starts[-1],(i+1)%counts[0],i) for i in range(counts[0]))
    return np.vstack((*rings,pole)),np.asarray(facets,dtype=np.int32),np.arange(starts[-2],starts[-1])


def dot(a,b):
    return np.einsum("...i,...i->...",a,b)


def sampled_deviation(first,second):
    """Bidirectional distance from a triangular lattice to the opposite facets."""
    def different(a,b):
        unchanged = {tuple(sorted(map(tuple,face))) for face in b}
        return np.asarray([face for face in a if tuple(sorted(map(tuple,face))) not in unchanged])

    def directed(before,after):
        a,b,c = np.moveaxis(after,1,0)[:,None]
        ab,ac = b-a,c-a
        normal = np.cross(ab,ac)
        norm2 = dot(normal,normal)
        aa,bb,uv = dot(ab,ab),dot(ac,ac),dot(ab,ac)
        density = 12
        barycentric = np.array([(i,j,density-i-j) for i in range(density+1)
                                for j in range(density+1-i)])/density
        samples = np.einsum("sn,fni->fsi",barycentric,before).reshape(-1,3)
        worst = 0.
        for start in range(0,len(samples),128):
            point = samples[start:start+128,None]
            t = point-a
            u = (bb*dot(t,ab)-uv*dot(t,ac))/norm2
            v = (aa*dot(t,ac)-uv*dot(t,ab))/norm2
            closest = np.where((u>=0)&(v>=0)&(u+v<=1),dot(t,normal)**2/norm2,np.inf)
            for x,y in ((a,b),(b,c),(c,a)):
                edge = y-x
                t = np.clip(dot(point-x,edge)/dot(edge,edge),0.,1.)
                delta = point-x-t[:,:,None]*edge
                closest = np.minimum(closest,dot(delta,delta))
            worst = max(worst,float(np.sqrt(closest.min(axis=1)).max()))
        return worst

    before,after = different(first,second),different(second,first)
    if not len(before) and not len(after):
        return 0.
    return max(directed(before,after),directed(after,before))


def prepare_geometry(shape,apex_tolerance_m):
    xyz = np.load(shape,allow_pickle=False)
    if xyz.shape != (1250,3) or not np.isfinite(xyz).all() or not np.allclose(xyz[-2],0):
        raise ValueError("The fallback expects a 96-sector, 12-ring Nosarev shape")
    grid,pole = xyz[:-2].reshape(13,96,3),xyz[-1]
    reference = panels(grid,pole,[96]*13)
    if len(leaf_pairs(reference[0],reference[1])):
        raise ValueError("The original fabric panels intersect")
    if apex_tolerance_m <= 0:
        return reference,0.,False
    candidate = panels(grid,pole,[24,48,48]+[96]*10)
    if not np.array_equal(candidate[0][candidate[2]], reference[0][reference[2]]):
        raise ValueError("The candidate changed the original skirt")
    if len(leaf_pairs(candidate[0],candidate[1])):
        return reference,0.,False
    error = sampled_deviation(reference[0][reference[1]],candidate[0][candidate[1]])
    return (candidate,error,True) if error <= apex_tolerance_m else (reference,0.,False)


def graded_size(gmsh, points, far_size):
    fields = []
    lower,upper = points.min(axis=0),points.max(axis=0)
    for extension,near,slope in ((1.,.10,.12),(9.,.25,.15)):
        expressions = [f"Max(0,Max(({lo:.10g})-{axis},{axis}-({hi:.10g})))"
                       for axis,lo,hi in zip("xyz",lower-.25,upper+[.25,.25,extension])]
        distance = "Sqrt(" + "+".join(f"({item})^2" for item in expressions) + ")"
        field = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(field,"F",f"Min({far_size},{near}+{slope}*{distance})")
        fields.append(field)
    minimum = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(minimum,"FieldsList",fields)
    gmsh.model.mesh.field.setAsBackgroundMesh(minimum)


def generate(shape,box,output,*,apex_tolerance_m=.0005,far_size=None):
    import gmsh

    (points,faces,rim),error,regridded = prepare_geometry(shape,apex_tolerance_m)
    far_size = float(far_size if far_size is not None else max(box[3:])/64)
    if np.any(points.min(axis=0) <= box[:3]) or np.any(points.max(axis=0) >= box[:3]+box[3:]):
        raise ValueError("The embedded fabric must stay inside the background domain")
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.model.add("nos6_sector_fallback")
        gmsh.option.setNumber("General.NumThreads",2)
        gmsh.option.setNumber("Mesh.Algorithm3D",10)
        gmsh.option.setNumber("Mesh.MeshSizeMin",min(.035,far_size))
        gmsh.option.setNumber("Mesh.MeshSizeMax",far_size)
        gmsh.option.setNumber("Mesh.MeshOnlyEmpty",1)
        volume = gmsh.model.occ.addBox(*box)
        gmsh.model.occ.synchronize()
        outer = [s for _,s in gmsh.model.getBoundary([(3,volume)],oriented=False)]
        edge = gmsh.model.addDiscreteEntity(1)
        canopy = gmsh.model.addDiscreteEntity(2,boundary=[edge])
        inside = np.setdiff1d(np.arange(len(points)),rim)
        gmsh.model.mesh.addNodes(1,edge,rim+1,points[rim].ravel())
        gmsh.model.mesh.addNodes(2,canopy,inside+1,points[inside].ravel())
        gmsh.model.mesh.addElementsByType(edge,1,[],(np.column_stack((rim,np.roll(rim,-1)))+1).ravel())
        gmsh.model.mesh.addElementsByType(canopy,2,[],(faces+1).ravel())
        gmsh.model.mesh.embed(2,[canopy],3,volume)
        gmsh.model.addPhysicalGroup(2,outer,name="farfield")
        gmsh.model.addPhysicalGroup(2,[canopy],name="canopyFaces")
        gmsh.model.addPhysicalGroup(3,[volume],name="fluid")
        graded_size(gmsh,points,far_size)
        gmsh.model.mesh.generate(3)
        types,_,nodes = gmsh.model.mesh.getElements(2,canopy)
        if list(types)!=[2] or len(nodes[0])!=3*len(faces):
            raise ValueError("Gmsh did not retain the full fabric triangulation")
        tags,coords,_ = gmsh.model.mesh.getNodes(2,canopy,includeBoundary=True)
        surface_tags = np.unique(nodes[0])
        order = np.argsort(tags)
        indices = np.searchsorted(tags[order],surface_tags)
        coords = coords.reshape(-1,3)[order][indices]
        distance,original = cKDTree(points).query(coords)
        if len(original)!=len(points) or len(np.unique(original))!=len(points) or distance.max()>1.e-9:
            raise ValueError("Gmsh changed the embedded fabric vertices")
        connectivity = original[np.searchsorted(surface_tags,nodes[0])].reshape(-1,3)
        if {tuple(sorted(face)) for face in connectivity}!={tuple(sorted(face)) for face in faces}:
            raise ValueError("Gmsh changed the embedded fabric faces")
        gmsh.option.setNumber("Mesh.MshFileVersion",2.2)
        gmsh.option.setNumber("Mesh.Binary",0)
        gmsh.write(str(output))
    finally:
        gmsh.finalize()
    return {"fabric_triangles":len(faces),"apex_retriangulated":regridded,
            "max_sampled_surface_deviation_m":error,"domain_origin_and_lengths_m":list(box),
            "far_size_m":far_size,"gmsh":gmsh.__version__}
