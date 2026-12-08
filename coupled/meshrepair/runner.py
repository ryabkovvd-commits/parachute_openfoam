"""Build, repair and install only meshes accepted by the common preflight gate."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from run_guard import atomic_json
from .gmsh_canopy import box_from_block_mesh, generate
from .workflow import local_repairs

BAFFLE_DICT = """FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object createBafflesDict;
}
internalFacesOnly true;
noFields true;
baffles
{
    fabric
    {
        type faceZone;
        zoneName canopyFaces;
        patches
        {
            master { name canopy; type wall; }
            slave  { name canopy_slave; type wall; }
        }
    }
}
"""


def command(case, log_dir, program, *args):
    log_dir.mkdir(parents=True,exist_ok=True)
    with (log_dir / f"log.{program}").open("wb") as stream:
        return subprocess.run([program,*args],cwd=case,stdout=stream,
                              stderr=subprocess.STDOUT,check=False).returncode


def build_native(case,log_dir,*,delayed_baffle=False):
    stages = [("blockMesh",()),("snappyHexMesh",("-overwrite",))]
    if delayed_baffle:
        stages.append(("createBaffles",("-overwrite",)))
    for program,args in stages:
        status = command(case,log_dir,program,*args)
        if status:
            raise RuntimeError(f"{program} exited with code {status}")


def copy_case_setup(source,target):
    shutil.copytree(source/"system",target/"system")
    shutil.copytree(source/"constant/triSurface",target/"constant/triSurface")


def delayed_baffle_candidate(source,case,archive):
    copy_case_setup(source,case)
    config = case/"system/snappyHexMeshDict"
    text = config.read_text(encoding="utf-8")
    text,count = re.subn(r"(\bfaceZone\s+canopyFaces\s*;\s*faceType\s+)baffle\b",
                        r"\g<1>internal",text)
    if count!=1:
        raise ValueError("No direct canopy baffle entry for the alternative native build")
    config.write_text(text,encoding="utf-8")
    (case/"system/createBafflesDict").write_text(BAFFLE_DICT,encoding="utf-8")
    build_native(case,archive,delayed_baffle=True)


def gmsh_candidate(source,case,archive,input_archive,*,apex_tolerance_m):
    shape = input_archive/"input_shape.npy"
    meta = json.loads((input_archive/"surface_gate.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(shape.read_bytes()).hexdigest()
    if not meta.get("passed") or digest != meta["input_shape_sha256"]:
        raise ValueError("The archived input shape does not match the surface approval")
    copy_case_setup(source,case)
    dims = box_from_block_mesh(source/"system/blockMeshDict")
    path = case/"canopy.msh"
    try:
        result = generate(shape,dims,path,apex_tolerance_m=apex_tolerance_m)
    except ImportError:
        raise
    except Exception as error:
        raise RuntimeError(f"Gmsh rejected the candidate: {error}") from error
    result["input_shape_sha256"] = digest
    atomic_json(archive/"generation.json",result)
    (case/"system/createBafflesDict").write_text(BAFFLE_DICT,encoding="utf-8")
    stages = [
        ("foamDictionary",("system/controlDict","-entry","writeFormat","-set","ascii")),
        ("gmshToFoam",(path.name,)),
        ("createBaffles",("-overwrite",)),
    ]
    for program,args in stages:
        status = command(case,archive,program,*args)
        if status:
            raise RuntimeError(f"{program} exited with code {status}")
    return result


def rejected(archive):
    return json.loads((archive/"mesh_gate.json").read_text(encoding="utf-8"))


def eligible_for_volume_repair(data):
    return (data.get("regions")==1 and (data.get("min_volume_m3") or 0)>0
            and (data.get("exact_pairs") or 0)>0)


def install(case,candidate,archive,report_dir,backup):
    if case!=candidate:
        target = case/"constant/polyMesh"
        incoming = candidate/"constant/polyMesh"
        original = backup/"previous-polyMesh"
        if target.exists():
            target.rename(original)
        try:
            incoming.rename(target)
            shutil.copyfile(candidate/"log.checkMesh.recovery",case/"log.checkMesh.recovery")
            shutil.copyfile(report_dir/"mesh_gate.json",archive/"mesh_gate.json")
        except OSError:
            if target.exists():
                target.rename(incoming)
            if original.exists():
                original.rename(target)
            raise
    else:
        shutil.copyfile(report_dir/"mesh_gate.json",archive/"mesh_gate.json")


def run_repair(case,archive,*,builder,audit,apex_tolerance_m):
    """Retain the original case unless a replacement passes the same strict gate."""
    archive.mkdir(parents=True,exist_ok=True)
    records = []
    summary = {"mode":builder,"accepted":None,"attempts":records}
    repaired = archive/"mesh_repair"
    with TemporaryDirectory(prefix=".mesh-repair-",dir=case.parent) as temp:
        work = Path(temp)
        def record_gate(candidate,name,extra=None,expected_pairs=None):
            details = repaired/name
            status = audit(candidate,details)
            info = rejected(details)
            if expected_pairs is not None and info.get("exact_pairs")!=expected_pairs:
                info.update(passed=False,error=f"Expected {expected_pairs} exact tissue pairs after repair")
                atomic_json(details/"mesh_gate.json",info)
                status = 1
            records.append({"stage":name,**(extra or {}),**info})
            if status==0:
                install(case,candidate,archive,details,work)
                summary["accepted"] = name
            return info

        def local(candidate,name,initial):
            if not eligible_for_volume_repair(initial):
                return
            reports = []
            try:
                new = local_repairs(candidate,work/name,reports)
                if new==candidate:
                    records.append({"stage":name,"local_repairs":reports,"passed":False})
                    return
                record_gate(new,name,{"local_repairs":reports},initial["exact_pairs"])
            except (OSError,ValueError,TypeError,IndexError,AssertionError) as error:
                records.append({"stage":name,"local_repairs":reports,"error":str(error),"passed":False})

        try:
            try:
                if builder=="native":
                    build_native(case,case)
                initial = record_gate(case,"initial")
            except (OSError,RuntimeError) as error:
                initial = {"stage":"initial","error":str(error),"passed":False}
                records.append(initial)
                for name in ("log.blockMesh","log.snappyHexMesh"):
                    if (case/name).is_file():
                        shutil.copyfile(case/name,archive/name)
            if summary["accepted"]:
                return 0
            if builder=="imported":
                local(case,"local_tetrahedra",initial)
                return 0 if summary["accepted"] else 1

            alternative = work/"delayed"
            try:
                delayed_baffle_candidate(case,alternative,repaired/"delayed_baffle")
                record_gate(alternative,"delayed_baffle")
            except (OSError,RuntimeError,ValueError) as error:
                records.append({"stage":"delayed_baffle","error":str(error),"passed":False})
            if summary["accepted"]:
                return 0

            tetra = work/"gmsh"
            try:
                gmsh_info = gmsh_candidate(case,tetra,repaired/"gmsh",archive,
                                           apex_tolerance_m=apex_tolerance_m)
                initial = record_gate(tetra,"gmsh",gmsh_info,gmsh_info["fabric_triangles"])
                if not summary["accepted"]:
                    local(tetra,"local_tetrahedra",initial)
            except (OSError,RuntimeError,ValueError,ImportError) as error:
                records.append({"stage":"gmsh","error":str(error),"passed":False})
            return 0 if summary["accepted"] else 1
        finally:
            if not summary["accepted"]:
                diagnostic = next((row for row in reversed(records) if row.get("exact_pairs") is not None),{})
                errors = [f'{row["stage"]}: {row["error"]}' for row in records if row.get("error")]
                atomic_json(archive/"mesh_gate.json",{**diagnostic,"passed":False,
                            "error":"; ".join(errors) or "No candidate passed the mesh checks"})
            atomic_json(archive/"mesh_repair.json",summary)
            print(json.dumps(summary,ensure_ascii=False),flush=True)
