#!/usr/bin/env python3
"""Unsteady moving-mesh quasi-static FSI driver for the 6 m2 closed circular canopy (nos6).

Native OpenFOAM v2212/v2412 port of the quasi-static unsteady FSI method (pimpleFoam +
dynamicMotionSolverFvMesh + displacementLaplacian) to the Nosarev 6 m2 closed-pole canopy
(D0 = 2.764 m, S0 = 6.0 m2, V = 30 m/s, 24 suspension cords, optional permeable fabricU).

Workflow per case (self-contained, single Slurm node / SLURM_NTASKS cores):
  Phase 0 (Mesh + Steady Warm-Up):
    - Export closed canopy STL (nos6_geometry.export_closed_surface) and 24 cords.
    - Build blockMesh + snappyHexMesh (baffle canopy/canopy_slave) + splitMeshRegions.
    - Run checkMesh -allTopology -allGeometry to record baseline mesh quality.
    - Run steady simpleFoam warm-up (default 600 iters, --relax=0.5, --non-ortho=2) to
      initialize developed U, p, k, omega, nut fields around shape0.
  Phase 1 (Segmented Unsteady Moving-Mesh FSI):
    - Reset physical time to t = 0 with warm-up fields, enable dynamicMotionSolverFvMesh
      (displacementLaplacian, quadratic inverseDistance (canopy canopy_slave)) and
      pimpleFoam (backward, Co <= max_co, dt <= max_dt, nOuterCorrectors=2, nonOrtho=1;
      for permeable fabric, fabric-relax = 0.001 + preserveBaffles decomposition).
    - Advance for N segments of length seg_s (default 30 x 0.05 s = 1.5 s, ~13 Nosarev
      breathing periods T_breath = 1.2 * D0 / V = 0.111 s).
    - After each segment:
        1. Average nodal canopy loads over segment surfacePressure snapshots (+ cord load).
        2. Compute quasi-static structural equilibrium (inflate + attitude_reaction + set_attitude).
        3. Update canopy shape via IQN-ILS or clipped scalar Aitken (with per-segment step cap).
        4. Write exact closed-pole total pointDisplacement (meshmorph_closed) + updated cords.
        5. Run decomposePar -fields -latestTime, advance pimpleFoam, and log checkMesh quality
           (maxNonOrtho, maxSkewness, failedChecks) at EVERY morph step to test the
           displacementLaplacian deformation ceiling directly.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cords import read_cord_load, write_cords  # noqa: E402
from iqn_ils import IQNILSAccelerator, clipped_aitken_omega  # noqa: E402
import meshmorph_closed as mmc  # noqa: E402
from nos6_geometry import closed_circular, export_closed_surface  # noqa: E402
from parafoil.inflation import inflate  # noqa: E402
import porosity_moment_study as pms  # noqa: E402
from run_guard import geometry_quality  # noqa: E402
import vtp  # noqa: E402

NUM_RE = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
SCALE = pms.D0 / 19.51
GORES, RINGS, STRIDE, SHEAR = 96, 12, 4, 0.02
CANOPY_NODES = (RINGS + 1) * GORES
Q = 0.5 * pms.RHO * pms.SPEED ** 2
KIN = 0.5 * pms.SPEED ** 2
TURB_INTENSITY = 0.01
K_IN = 1.5 * (TURB_INTENSITY * pms.SPEED) ** 2
OMEGA_IN = math.sqrt(K_IN) / ((0.09 ** 0.25) * pms.TURBULENCE_LENGTH)


def head(cls: str, obj: str, loc: str | None = None) -> str:
    place = f'\n    location    "{loc}";' if loc else ""
    return (
        f"FoamFile\n{{\n    version 2.0;\n    format ascii;\n"
        f"    class {cls};{place}\n    object {obj};\n}}\n"
    )


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8").replace(b"\r\n", b"\n"))


def set_attitude(pos: np.ndarray, degrees: float, confluence: int) -> np.ndarray:
    """Rigid rotation around confluence aligning mean canopy axis to held angle in xz plane."""
    anchor = pos[confluence]
    rel = pos - anchor
    axis = rel[:CANOPY_NODES].mean(axis=0)
    norm = float(np.linalg.norm(axis))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Undefined attitude axis")
    axis = axis / norm
    tilt = math.radians(degrees)
    want = np.array([math.sin(tilt), 0.0, math.cos(tilt)], dtype=float)
    cross = np.cross(axis, want)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(float(axis @ want), -1.0, 1.0))
    if sine < 1e-12:
        if cosine > 0.0:
            return pos.copy()
        perp = np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
        perp /= float(np.linalg.norm(perp))
        return anchor + rel @ (2.0 * np.outer(perp, perp) - np.eye(3)).T
    skew = np.array(
        [[0.0, -cross[2], cross[1]], [cross[2], 0.0, -cross[0]], [-cross[1], cross[0], 0.0]],
        dtype=float,
    )
    rot = np.eye(3) + skew + (skew @ skew) * ((1.0 - cosine) / (sine * sine))
    return anchor + rel @ rot.T


def attitude_reaction(mesh: Any, load: np.ndarray) -> np.ndarray:
    """Add rigid-rotation reaction torque balancing wind-tunnel angle holder at confluence."""
    anchor = mesh.position[mesh.confluence[0]]
    movable = np.isfinite(mesh.mass)
    r = mesh.position[movable] - anchor
    m = mesh.mass[movable]
    torque = np.cross(r, load[movable]).sum(axis=0)
    inertia = (
        m[:, None, None]
        * ((r * r).sum(axis=1)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None, :])
    ).sum(axis=0)
    eps = -np.linalg.solve(inertia, torque)
    out = load.copy()
    out[movable] += m[:, None] * np.cross(eps, r)
    return out


def skirt_diameter(mesh: Any, pos: np.ndarray) -> float:
    """Mean projected diameter of the skirt ring orthogonal to canopy axis."""
    skirt = pos[mesh.rings * mesh.gores : (mesh.rings + 1) * mesh.gores]
    axis = pos[:CANOPY_NODES].mean(axis=0) - pos[mesh.confluence[0]]
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-12:
        return 0.0
    axis = axis / norm
    rel = skirt - skirt.mean(axis=0)
    radial = rel - np.outer(rel @ axis, axis)
    return float(2.0 * np.linalg.norm(radial, axis=1).mean())


def make_fabric_u_block(
    D: float,
    Cw: float,
    fabric_relax: float,
    fabric_tan: float = 0.0,
    *,
    persist_un: bool = True,
) -> str:
    """Render codedFixedValue boundary entries for canopy and canopy_slave from fabricU.txt.

    When ``persist_un`` is True (default), ``Un`` is initialized on first call from the
    normal component of the loaded boundary velocity ``*this`` rather than zero, so
    warm-up and multi-segment ``pimpleFoam`` restarts preserve permeability seamlessly
    instead of resetting ``Un`` to 0 at every segment boundary.
    """
    code = (HERE / "fabricU.txt").read_text(encoding="utf-8")
    if persist_un:
        old_init = "if (Un.size() != me.size()) Un.setSize(me.size(), 0.0);"
        new_init = (
            "if (Un.size() != me.size())\n"
            "{\n"
            "    Un.setSize(me.size(), 0.0);\n"
            "    const vectorField nf0(me.nf());\n"
            "    const vectorField& prevUb = *this;\n"
            "    forAll(Un, i)\n"
            "    {\n"
            "        Un[i] = (master ? 1.0 : -1.0)*(prevUb[i] & nf0[i]);\n"
            "    }\n"
            "}"
        )
        if old_init not in code:
            raise RuntimeError("fabricU.txt missing expected Un initialization line")
        code = code.replace(old_init, new_init, 1)
        code = code.replace(
            "if (master && now % 50 == 0)",
            "if (master && (now == 1 || now % 50 == 0))",
            1,
        )
    code = (
        code.replace("FAB_D", repr(float(D)))
        .replace("FAB_CW", repr(float(Cw)))
        .replace("FAB_RELAX", repr(float(fabric_relax)))
        .replace("FAB_TAN", repr(float(fabric_tan)))
    )
    blocks: list[str] = []
    for patch, name in (("canopy", "fabricIn"), ("canopy_slave", "fabricOut")):
        blocks.append(
            f"    {patch}\n    {{\n        type codedFixedValue;\n"
            f"        value uniform (0 0 0);\n        name {name};\n"
            f"        code\n        #{{\n{code}\n        #}};\n    }}"
        )
    return "\n".join(blocks)


def write_u_field(
    case: Path,
    *,
    time_dir: str = "0",
    fabric: tuple[float, float] | None = None,
    fabric_relax: float = 0.05,
    persist_un: bool = True,
) -> None:
    vec = f"(0 0 {pms.SPEED:.6f})"
    if fabric is not None:
        canopy_bc = make_fabric_u_block(fabric[0], fabric[1], fabric_relax, persist_un=persist_un)
    else:
        canopy_bc = '    ".*canopy.*" { type noSlip; }'
    write_text(
        case / time_dir / "U",
        head("volVectorField", "U", time_dir)
        + f"\ndimensions [0 1 -1 0 0 0 0];\ninternalField uniform {vec};\nboundaryField\n{{\n"
        f"    farfield {{ type freestreamVelocity; freestreamValue uniform {vec}; }}\n"
        f"{canopy_bc}\n}}\n",
    )


def write_initial_case_dicts(
    case: Path,
    mesh: Any,
    *,
    cores: int,
    mesh_factor: float,
    warmup_iters: int,
    non_ortho: int,
    fabric: tuple[float, float] | None,
    warmup_fabric_relax: float,
    wake_d0: float = 0.0,
    stl_subdivide: int = 12,
) -> None:
    """Create blockMeshDict, snappyHexMeshDict, steady warm-up dicts, cords, and 0/ fields."""
    centre = mesh.position[:CANOPY_NODES].mean(axis=0)
    radius = 11.0 * SCALE
    nx, ny, nz = (round(c * mesh_factor) for c in (40, 40, 64))

    shape_geo = (
        f"    wake {{ type searchableSphere;\n"
        f"           centre ({centre[0]:.4f} {centre[1]:.4f} {centre[2]:.4f}); radius {radius:.4f}; }}"
    )
    wake_reg = ""
    if wake_d0 > 0.0:
        tail = centre[2] + wake_d0 * pms.D0
        shape_geo += (
            f"\n    wakeTube {{ type searchableCylinder;\n"
            f"           point1 ({centre[0]:.4f} {centre[1]:.4f} {centre[2]:.4f});"
            f" point2 ({centre[0]:.4f} {centre[1]:.4f} {tail:.4f});"
            f" radius {0.42 * pms.D0:.4f}; }}"
        )
        wake_reg = "        wakeTube { mode inside; levels ((1e15 3)); }\n"

    write_text(
        case / "system" / "blockMeshDict",
        head("dictionary", "blockMeshDict")
        + f"""
scale {SCALE:.9f};
vertices ( (-80 -80 -48) (80 -80 -48) (80 80 -48) (-80 80 -48)
           (-80 -80 208) (80 -80 208) (80 80 208) (-80 80 208) );
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1) );
edges ();
boundary ( farfield {{ type patch; faces (
    (0 3 2 1) (4 5 6 7) (0 1 5 4) (2 3 7 6) (1 2 6 5) (0 4 7 3) ); }} );
""",
    )

    write_text(
        case / "system" / "snappyHexMeshDict",
        head("dictionary", "snappyHexMeshDict")
        + f"""
castellatedMesh true;  snap true;  addLayers false;
geometry
{{
    canopy.stl {{ type triSurfaceMesh; name canopy; }}
    nearField {{ type searchableBox; min ({-26*SCALE:.6f} {-26*SCALE:.6f} {-10*SCALE:.6f}); max ({26*SCALE:.6f} {26*SCALE:.6f} {75*SCALE:.6f}); }}
{shape_geo}
}}
castellatedMeshControls
{{
    maxLocalCells 6000000;  maxGlobalCells 12000000;
    minRefinementCells 10;  maxLoadUnbalance 0.10;  nCellsBetweenLevels 3;
    features ();
    refinementSurfaces
    {{ canopy {{ level (3 4); faceZone canopyFaces; faceType baffle; }} }}
    resolveFeatureAngle 30;
    refinementRegions
    {{
        nearField {{ mode inside; levels ((1e15 1)); }}
        wake {{ mode inside; levels ((1e15 4)); }}
{wake_reg}    }}
    locationInMesh (0 0 {-36*SCALE:.6f});
    allowFreeStandingZoneFaces true;
}}
snapControls
{{ nSmoothPatch 3; tolerance 2.0; nSolveIter 50; nRelaxIter 5;
  nFeatureSnapIter 10; implicitFeatureSnap true; explicitFeatureSnap false;
  multiRegionFeatureSnap false; }}
addLayersControls {{ relativeSizes true; layers {{}} expansionRatio 1.2;
  finalLayerThickness 0.3; minThickness 0.1; nGrow 0; featureAngle 60;
  nRelaxIter 3; nSmoothSurfaceNormals 1; nSmoothNormals 3;
  nSmoothThickness 10; maxFaceThicknessRatio 0.5;
  maxThicknessToMedialRatio 0.3; minMedialAxisAngle 90;
  nBufferCellsNoExtrude 0; nLayerIter 50; }}
meshQualityControls {{ #includeEtc "caseDicts/meshQualityDict"
  nSmoothScale 4; errorReduction 0.75; }}
writeFlags ( scalarLevels );  mergeTolerance 1e-6;
""",
    )

    write_text(
        case / "constant" / "transportProperties",
        head("dictionary", "transportProperties", "constant")
        + f"\ntransportModel Newtonian;\nnu {pms.NU};\n",
    )
    write_text(
        case / "constant" / "turbulenceProperties",
        head("dictionary", "turbulenceProperties", "constant")
        + "\nsimulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }\n",
    )
    write_text(
        case / "system" / "fvSchemes",
        head("dictionary", "fvSchemes", "system")
        + """
ddtSchemes { default steadyState; }
gradSchemes { default cellLimited Gauss linear 1; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U);
  div(phi,k) bounded Gauss limitedLinear 1;
  div(phi,omega) bounded Gauss limitedLinear 1;
  div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear limited corrected 0.33; }
interpolationSchemes { default linear; }
snGradSchemes { default limited corrected 0.33; }
wallDist { method meshWave; }
""",
    )
    write_text(
        case / "system" / "fvSolution",
        head("dictionary", "fvSolution", "system")
        + f"""
solvers
{{
    p {{ solver GAMG; tolerance 1e-6; relTol 0.01; smoother GaussSeidel; }}
    "(U|k|omega)" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; }}
}}
SIMPLE {{ nNonOrthogonalCorrectors {int(non_ortho)}; consistent yes; }}
relaxationFactors {{ equations {{ ".*" 0.5; }} }}
""",
    )
    write_text(
        case / "system" / "controlDict",
        head("dictionary", "controlDict", "system")
        + f"""
application simpleFoam;  startFrom startTime;  startTime 0;
stopAt endTime;  endTime {int(warmup_iters)};  deltaT 1;
writeControl timeStep;  writeInterval {int(warmup_iters)};  purgeWrite 1;
writeFormat binary;  writePrecision 8;  writeCompression off;
timeFormat general;  timePrecision 8;  runTimeModifiable false;
""",
    )
    # Always preserve baffle pairs on the same MPI rank (both impermeable and porous!)
    # so master/slave canopy faces never drift apart across ranks during morphing.
    baffle_constraint = "\nconstraints { baffles { type preserveBaffles; } }\n"
    write_text(
        case / "system" / "decomposeParDict",
        head("dictionary", "decomposeParDict", "system")
        + f"\nnumberOfSubdomains {int(cores)};\nmethod scotch;{baffle_constraint}",
    )

    (case / "constant" / "triSurface").mkdir(parents=True, exist_ok=True)
    export_closed_surface(mesh, case / "constant" / "triSurface" / "canopy.stl", subdivide=int(stl_subdivide))
    write_cords(mesh, case, head, pms.CORD_MM / 1000.0, pms.CORD_CD)

    # Initial 0/ fields
    write_u_field(case, time_dir="0", fabric=fabric, fabric_relax=warmup_fabric_relax)
    write_text(
        case / "0" / "p",
        head("volScalarField", "p", "0")
        + """
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    farfield { type freestreamPressure; freestreamValue uniform 0; }
    ".*canopy.*" { type zeroGradient; }
}
""",
    )
    write_text(
        case / "0" / "k",
        head("volScalarField", "k", "0")
        + f"""
dimensions [0 2 -2 0 0 0 0];
internalField uniform {K_IN:.6g};
boundaryField
{{
    farfield {{ type freestream; freestreamValue uniform {K_IN:.6g}; }}
    ".*canopy.*" {{ type kqRWallFunction; value uniform {K_IN:.6g}; }}
}}
""",
    )
    write_text(
        case / "0" / "omega",
        head("volScalarField", "omega", "0")
        + f"""
dimensions [0 0 -1 0 0 0 0];
internalField uniform {OMEGA_IN:.6g};
boundaryField
{{
    farfield {{ type freestream; freestreamValue uniform {OMEGA_IN:.6g}; }}
    ".*canopy.*" {{ type omegaWallFunction; value uniform {OMEGA_IN:.6g}; }}
}}
""",
    )
    write_text(
        case / "0" / "nut",
        head("volScalarField", "nut", "0")
        + """
dimensions [0 2 -1 0 0 0 0];
internalField uniform 0;
boundaryField
{
    farfield { type calculated; value uniform 0; }
    ".*canopy.*" { type nutUSpaldingWallFunction; value uniform 0; }
}
""",
    )


def switch_case_to_unsteady_dynamic(
    case: Path,
    *,
    seg_s: float,
    max_co: float,
    max_dt: float,
    outer: int,
    non_ortho: int,
    surface_stride: int,
    fabric: tuple[float, float] | None,
    unsteady_fabric_relax: float,
) -> None:
    """Configure dynamicMotionSolverFvMesh (displacementLaplacian) and pimpleFoam dicts."""
    write_text(
        case / "constant" / "dynamicMeshDict",
        head("dictionary", "dynamicMeshDict", "constant")
        + """
dynamicFvMesh   dynamicMotionSolverFvMesh;
motionSolverLibs (fvMotionSolvers);
motionSolver    displacementLaplacian;
diffusivity     quadratic inverseDistance (canopy canopy_slave);
""",
    )
    write_text(
        case / "system" / "fvSchemes",
        head("dictionary", "fvSchemes", "system")
        + """
ddtSchemes { default backward; }
gradSchemes { default cellLimited Gauss linear 1; }
divSchemes { default none; div(phi,U) Gauss linearUpwind grad(U);
  div(phi,k) Gauss limitedLinear 1;
  div(phi,omega) Gauss limitedLinear 1;
  div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear limited corrected 0.33; }
interpolationSchemes { default linear; }
snGradSchemes { default limited corrected 0.33; }
wallDist { method meshWave; }
""",
    )
    write_text(
        case / "system" / "fvSolution",
        head("dictionary", "fvSolution", "system")
        + f"""
solvers
{{
    p {{ solver GAMG; tolerance 1e-6; relTol 0.01; smoother GaussSeidel; }}
    pFinal {{ $p; relTol 0; }}
    "(U|k|omega)" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.05; }}
    "(U|k|omega)Final" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0; }}
    "cellDisplacement.*" {{ solver GAMG; smoother GaussSeidel; tolerance 1e-8; relTol 0; }}
}}
PIMPLE
{{
    momentumPredictor yes;
    nOuterCorrectors {int(outer)};
    nCorrectors 2;
    nNonOrthogonalCorrectors {int(non_ortho)};
    correctPhi no;
    turbOnFinalIter false;
}}
relaxationFactors {{ equations {{ ".*" 1; }} }}
""",
    )
    init_dt = min(max_dt / 10.0, 1e-4)
    write_text(
        case / "system" / "controlDict",
        head("dictionary", "controlDict", "system")
        + f"""
application pimpleFoam;
startFrom latestTime;  startTime 0;  stopAt endTime;  endTime {seg_s:.8g};
deltaT {init_dt:.8g};  adjustTimeStep yes;  maxCo {max_co:.8g};  maxDeltaT {max_dt:.8g};
writeControl adjustableRunTime;  writeInterval {seg_s:.8g};  purgeWrite 2;
writeFormat binary;  writePrecision 8;  writeCompression off;
timeFormat general;  timePrecision 8;  runTimeModifiable false;
functions
{{
    forces
    {{
        type forces;  libs (forces);
        writeControl timeStep;  writeInterval 1;
        patches ( ".*canopy.*" );  rho rhoInf;  rhoInf {pms.RHO:.8g};
        CofR (0 0 0);
    }}
    surfacePressure
    {{
        type surfaces;  libs (sampling);
        writeControl timeStep;  writeInterval {int(surface_stride)};
        surfaceFormat vtk;  fields (p);  interpolate false;
        surfaces
        {{
            master {{ type patch; patches ( canopy ); }}
            slave  {{ type patch; patches ( canopy_slave ); }}
        }}
    }}
}}
""",
    )
    # If permeable fabric is active, tighten boundary relaxation to 0.001 in 0/U for URANS stability
    if fabric is not None:
        u_path = case / "0" / "U"
        if u_path.is_file():
            raw = u_path.read_bytes()
            # Replace only the lambda = ... scalar line inside codedFixedValue (preserve binary internalField!)
            pat = re.compile(rb"(const scalar Dc = [^;]+, lambda = )([0-9.eE+-]+)(;)")
            updated, hits = pat.subn(
                rf"\g<1>{repr(float(unsteady_fabric_relax))}\g<3>".encode("ascii"),
                raw,
            )
            if hits != 2:
                raise RuntimeError(
                    f"Expected 2 fabricU lambda assignments in 0/U, patched {hits}"
                )
            u_path.write_bytes(updated)


def switch_case_to_unsteady_movemesh(
    case: Path,
    *,
    seg_s: float,
    max_co: float,
    max_dt: float,
    outer: int,
    non_ortho: int,
    surface_stride: int,
    fabric: tuple[float, float] | None,
    unsteady_fabric_relax: float,
    turb_model: str = "ras",
) -> None:
    """Configure pure staticFvMesh pimpleFoam for segments, with one-shot moveMesh between segments.

    Eliminates per-timestep meshWave/displacementLaplacian overhead (~10x speedup) AND avoids
    applying an entire segment's displacement in a single ~0.2 ms sub-step (which previously
    caused a spurious ~90 m/s impulsive wall-kick force spike and Courant collapse).
    When ``turb_model == "ddes"``, switches Phase 1 to ``kOmegaSSTDDES`` (``maxDeltaxyz``)
    to resolve large-scale wake unsteadiness and canopy breathing.
    """
    dyn = case / "constant" / "dynamicMeshDict"
    if dyn.exists():
        dyn.unlink()
    if turb_model == "ddes":
        write_text(
            case / "constant" / "turbulenceProperties",
            head("dictionary", "turbulenceProperties", "constant")
            + """
simulationType LES;
LES
{
    LESModel        kOmegaSSTDDES;
    turbulence      on;
    printCoeffs     on;
    delta           maxDeltaxyz;
    maxDeltaxyzCoeffs { deltaCoeff 1; }
}
""",
        )
    write_text(
        case / "system" / "fvSchemes",
        head("dictionary", "fvSchemes", "system")
        + """
ddtSchemes { default backward; }
gradSchemes { default cellLimited Gauss linear 1; }
divSchemes { default none; div(phi,U) Gauss linearUpwind grad(U);
  div(phi,k) Gauss limitedLinear 1;
  div(phi,omega) Gauss limitedLinear 1;
  div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear limited corrected 0.33; }
interpolationSchemes { default linear; }
snGradSchemes { default limited corrected 0.33; }
wallDist { method meshWave; }
""",
    )
    write_text(
        case / "system" / "fvSolution",
        head("dictionary", "fvSolution", "system")
        + f"""
solvers
{{
    p {{ solver GAMG; tolerance 1e-6; relTol 0.01; smoother GaussSeidel; }}
    pFinal {{ $p; relTol 0; }}
    "(U|k|omega)" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.05; }}
    "(U|k|omega)Final" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0; }}
    "cellDisplacement.*" {{ solver GAMG; smoother GaussSeidel; tolerance 1e-8; relTol 0; }}
}}
PIMPLE
{{
    momentumPredictor yes;
    nOuterCorrectors {int(outer)};
    nCorrectors 2;
    nNonOrthogonalCorrectors {int(non_ortho)};
    correctPhi no;
    turbOnFinalIter false;
}}
relaxationFactors {{ equations {{ ".*" 1; }} }}
""",
    )
    init_dt = min(max_dt / 10.0, 1e-4)
    ctrl_txt = (
        head("dictionary", "controlDict", "system")
        + f"""
application pimpleFoam;
startFrom latestTime;  startTime 0;  stopAt endTime;  endTime {seg_s:.8g};
deltaT {init_dt:.8g};  adjustTimeStep yes;  maxCo {max_co:.8g};  maxDeltaT {max_dt:.8g};
writeControl adjustableRunTime;  writeInterval {seg_s:.8g};  purgeWrite 2;
writeFormat binary;  writePrecision 8;  writeCompression off;
timeFormat general;  timePrecision 8;  runTimeModifiable false;
functions
{{
    forces
    {{
        type forces;  libs (forces);
        writeControl timeStep;  writeInterval 1;
        patches ( ".*canopy.*" );  rho rhoInf;  rhoInf {pms.RHO:.8g};
        CofR (0 0 0);
    }}
    surfacePressure
    {{
        type surfaces;  libs (sampling);
        writeControl timeStep;  writeInterval {int(surface_stride)};
        surfaceFormat vtk;  fields (p);  interpolate false;
        surfaces
        {{
            master {{ type patch; patches ( canopy ); }}
            slave  {{ type patch; patches ( canopy_slave ); }}
        }}
    }}
}}
"""
    )
    write_text(case / "system" / "controlDict", ctrl_txt)
    write_text(case / "system" / "controlDict.pimple", ctrl_txt)

    if fabric is not None:
        u_path = case / "0" / "U"
        if u_path.is_file():
            raw = u_path.read_bytes()
            pat = re.compile(rb"(const scalar Dc = [^;]+, lambda = )([0-9.eE+-]+)(;)")
            updated, hits = pat.subn(
                rf"\g<1>{repr(float(unsteady_fabric_relax))}\g<3>".encode("ascii"),
                raw,
            )
            if hits != 2:
                raise RuntimeError(
                    f"Expected 2 fabricU lambda assignments in 0/U, patched {hits}"
                )
            u_path.write_bytes(updated)


def parse_fabric_seg_log(log_path: Path) -> dict[str, Any]:
    """Parse first and last fabricWall lines from a segment pimpleFoam log (verifies Un persistence)."""
    if not log_path.is_file():
        return {}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    pat = re.compile(
        r"fabricWall:\s+time\s+(\S+)\s+mean dp\s+(\S+)\s+mean Un\s+(\S+)\s+"
        r"max\|Un\|\s+(\S+)\s+flux\s+(\S+)\s+pairGap\s+(\S+)"
    )
    matches = pat.findall(text)
    if not matches:
        return {}
    first = matches[0]
    last = matches[-1]
    return {
        "fabric_first_time": first[0],
        "fabric_first_Un_ms": float(first[2]),
        "fabric_first_flux_m3s": float(first[4]),
        "fabric_last_time": last[0],
        "fabric_mean_dp_kin": float(last[1]),
        "fabric_last_Un_ms": float(last[2]),
        "fabric_max_abs_Un_ms": float(last[3]),
        "fabric_last_flux_m3s": float(last[4]),
        "fabric_pair_gap_m": float(last[5]),
    }


def parse_checkmesh_quality(log_path: Path) -> dict[str, Any]:
    """Parse checkMesh log for non-orthogonality, skewness, min volume, and topology failure flags."""
    if not log_path.is_file():
        return {"mesh_ok": None, "failed_checks": None}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    m_no = re.search(
        r"Mesh non-orthogonality Max:\s*(" + NUM_RE + r")\s+average:\s*(" + NUM_RE + r")",
        text,
    )
    m_sk = re.search(r"Max skewness\s*=\s*(" + NUM_RE + r")", text)
    m_vol = re.search(r"Min volume\s*=\s*(" + NUM_RE + r")", text)
    m_cells = re.search(r"cells:\s*(\d+)", text)
    m_fail = re.search(r"Failed\s+(\d+)\s+mesh checks", text)
    min_vol = float(m_vol.group(1)) if m_vol else None
    has_neg = bool(
        (min_vol is not None and min_vol <= 0.0)
        or re.search(
            r"Zero or negative cell volume|Zero or negative face area|Negative volume(?!\s+decomposition\s+tets)|Error in face pyramids|incorrectly oriented",
            text,
            re.I,
        )
    )
    mesh_ok = bool(re.search(r"^Mesh OK\.", text, re.M)) and not has_neg
    return {
        "cells": int(m_cells.group(1)) if m_cells else None,
        "max_non_ortho": float(m_no.group(1)) if m_no else None,
        "avg_non_ortho": float(m_no.group(2)) if m_no else None,
        "max_skewness": float(m_sk.group(1)) if m_sk else None,
        "min_volume": min_vol,
        "failed_checks": int(m_fail.group(1)) if m_fail else (0 if mesh_ok else None),
        "has_negative_or_inverted": has_neg,
        "mesh_ok": mesh_ok,
    }


def load_segment_nodal_load(
    case: Path,
    mesh: Any,
    t_from: float,
    t_to: float,
    *,
    last_time_str: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Average canopy surfacePressure nodal loads across (t_from, t_to] and add cord loads."""
    sp_root = case / "postProcessing" / "surfacePressure"
    if not sp_root.is_dir():
        raise RuntimeError(f"Missing surfacePressure directory: {sp_root}")
    step_dirs: list[tuple[float, Path]] = []
    for d in sp_root.iterdir():
        if not d.is_dir():
            continue
        try:
            tv = float(d.name)
        except ValueError:
            continue
        if t_from < tv <= t_to + 1e-8 and (d / "master.vtp").is_file() and (d / "slave.vtp").is_file():
            step_dirs.append((tv, d))
    step_dirs.sort(key=lambda item: item[0])
    if not step_dirs:
        raise RuntimeError(f"No surfacePressure snapshots in ({t_from}, {t_to}]")

    anchor = mesh.position[mesh.confluence[0]]
    loads: list[np.ndarray] = []
    totals: list[np.ndarray] = []
    moments: list[np.ndarray] = []
    dcps: list[float] = []
    for _tv, d in step_dirs:
        ld, tot, dcp = vtp.nodal_load(mesh, d, q=Q, kin=KIN, strict=True)
        loads.append(ld)
        totals.append(tot)
        moments.append(np.cross(mesh.position - anchor, ld).sum(axis=0))
        dcps.append(float(dcp.mean()))

    canopy_load = np.mean(loads, axis=0)
    tot_arr = np.asarray(totals, dtype=float)
    mom_arr = np.asarray(moments, dtype=float)

    # Direct cord drag load at end of segment (written on writeTime = segment end)
    cord_load = np.zeros_like(canopy_load)
    cord_cx = 0.0
    cord_cy = 0.0
    cord_mz = 0.0
    cords_root = case / "postProcessing" / "cords"
    if cords_root.is_dir():
        c_cands: list[tuple[float, Path]] = []
        for cd in cords_root.iterdir():
            if not cd.is_dir():
                continue
            try:
                ctv = float(cd.name)
            except ValueError:
                continue
            if t_from < ctv <= t_to + 1e-8:
                c_cands.append((ctv, cd))
        if c_cands:
            c_cands.sort(key=lambda item: item[0])
            c_dir = c_cands[-1][1]
            dummy_sp = sp_root / c_dir.name
            try:
                cord_load = read_cord_load(mesh, dummy_sp, pms.RHO)
                ctot = cord_load.sum(axis=0)
                cmom = np.cross(mesh.position - anchor, cord_load).sum(axis=0)
                cord_cx = float(ctot[2] / (Q * pms.S0))
                cord_cy = float(ctot[0] / (Q * pms.S0))
                cord_mz = float(cmom[1] / (Q * pms.S0 * pms.D0))
            except ValueError:
                pass

    total_load = canopy_load + cord_load
    qs = Q * pms.S0
    qsd = qs * pms.D0
    stats = {
        "n_vtp_samples": len(step_dirs),
        "dcp_mean": float(np.mean(dcps)),
        "cx_canopy": float(tot_arr[:, 2].mean() / qs),
        "cy_canopy": float(tot_arr[:, 0].mean() / qs),
        "mz_canopy": float(mom_arr[:, 1].mean() / qsd),
        "mz_canopy_min": float(mom_arr[:, 1].min() / qsd),
        "mz_canopy_max": float(mom_arr[:, 1].max() / qsd),
        "cord_cx": cord_cx,
        "cord_cy": cord_cy,
        "cord_mz": cord_mz,
        "cx_total": float(tot_arr[:, 2].mean() / qs) + cord_cx,
        "cy_total": float(tot_arr[:, 0].mean() / qs) + cord_cy,
        "mz_total": float(mom_arr[:, 1].mean() / qsd) + cord_mz,
        "snapshot_dirs": [str(d) for _tv, d in step_dirs],
    }
    return total_load, stats


def _run_bash(
    script: str,
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    term_flag: dict[str, bool],
) -> int:
    sh_path = cwd / "_ufsi_step.sh"
    write_text(sh_path, script)
    return pms.run_child_with_sigterm(
        ["bash", str(sh_path)],
        cwd=cwd,
        env=env,
        log_path=log_path,
        term_flag=term_flag,
    )


def _mpirun_cmd(cores: int, solver_cmd: str) -> str:
    extra = os.environ.get("NOS6_MPIRUN_EXTRA", "").strip()
    if int(cores) <= 1 and not extra:
        return solver_cmd
    prefix = f"mpirun {extra} -np {int(cores)}" if extra else f"mpirun -np {int(cores)}"
    return f"{prefix} {solver_cmd} -parallel"


def build_phase0_script(cores: int, warmup_iters: int) -> str:
    """Bash script for Phase 0: blockMesh -> snappyHexMesh -> splitMeshRegions -> warm-up simpleFoam."""
    use_par = int(cores) > 1 or bool(os.environ.get("NOS6_MPIRUN_EXTRA", "").strip())
    decomp = "decomposePar -force                      > log.decomposePar.warm 2>&1 || exit 13\n" if use_par else ""
    solve = f"{_mpirun_cmd(cores, 'simpleFoam')} > log.simpleFoam.warm 2>&1 || exit 14"
    recon = "reconstructPar -latestTime               > log.reconstruct.warm 2>&1 || exit 18\n" if use_par else ""
    return f"""set -eo pipefail
rm -rf processor* postProcessing dynamicCode constant/polyMesh
blockMesh                                > log.blockMesh 2>&1      || exit 11
snappyHexMesh -overwrite                 > log.snappyHexMesh 2>&1  || exit 12
splitMeshRegions -largestOnly -overwrite > log.split 2>&1          || exit 15
cp -f constant/polyMesh/points constant/polyMesh/points.orig
checkMesh -allTopology -allGeometry      > log.checkMesh.base 2>&1 || true
{decomp}{solve}
{recon}[ -d "{int(warmup_iters)}" ] || exit 18
for f in U p k omega nut; do
    if [ -f "{int(warmup_iters)}/$f" ]; then
        cp -f "{int(warmup_iters)}/$f" "0/$f"
    elif [ -f "{int(warmup_iters)}/$f.gz" ]; then
        cp -f "{int(warmup_iters)}/$f.gz" "0/$f.gz"
    else
        echo "Missing warm-up field $f" >&2
        exit 18
    fi
done
# Keep dynamicCode compiled from warm-up so cordDrag never races across MPI ranks on seg 1.
rm -rf "{int(warmup_iters)}" 0/phi 0/phi.gz 0/uniform processor* postProcessing
"""


def build_segment_script(cores: int, seg_idx: int, end_time: float, *, first_segment: bool) -> str:
    """Bash script for one unsteady pimpleFoam + displacementLaplacian segment (legacy dynamic mode)."""
    decomp_block = (
        "decomposePar -force > log.decomposePar.ufsi 2>&1 || exit 13\n"
        if first_segment
        else (
            'LAST=$(foamListTimes -processor -latestTime 2>/dev/null | tail -1)\n'
            'if [ -n "$LAST" ] && [ -f "$LAST/pointDisplacement" ]; then\n'
            '    decomposePar -fields -latestTime > log.decomposeFields.seg 2>&1 || exit 13\n'
            '    [ "$LAST" != "0" ] && rm -rf "$LAST"\n'
            'fi\n'
        )
    )
    return f"""set -eo pipefail
foamDictionary system/controlDict -entry endTime -set {end_time:.8g} > /dev/null 2>&1
{decomp_block}{_mpirun_cmd(cores, 'pimpleFoam')} > log.pimpleFoam.seg{seg_idx:03d} 2>&1 || exit 14
{_mpirun_cmd(cores, 'checkMesh -latestTime')} > log.checkMesh.seg{seg_idx:03d} 2>&1 || true
LAST_DONE=$(foamListTimes -processor -latestTime 2>/dev/null | tail -1)
echo "UFSI_LAST_TIME=$LAST_DONE"
"""


def build_movemesh_segment_script(cores: int, seg_idx: int, end_time: float, *, first_segment: bool) -> str:
    """Run one pure staticFvMesh pimpleFoam segment and reconstruct latest time for one-shot morphing."""
    use_par = int(cores) > 1 or bool(os.environ.get("NOS6_MPIRUN_EXTRA", "").strip())
    decomp_block = (
        "decomposePar -force > log.decomposePar.ufsi 2>&1 || exit 13\n"
        if (first_segment and use_par)
        else ""
    )
    recon_block = (
        f"reconstructPar -latestTime > log.reconstruct.seg{seg_idx:03d} 2>&1 || exit 18\n"
        'LAST_DONE=$(foamListTimes -processor -latestTime 2>/dev/null | tail -1)\n'
        if use_par
        else 'LAST_DONE=$(foamListTimes -latestTime 2>/dev/null | tail -1)\n'
    )
    return f"""set -eo pipefail
cp -f system/controlDict.pimple system/controlDict
foamDictionary system/controlDict -entry endTime -set {end_time:.8g} > /dev/null 2>&1
{decomp_block}{_mpirun_cmd(cores, 'pimpleFoam')} > log.pimpleFoam.seg{seg_idx:03d} 2>&1 || exit 14
{recon_block}echo "UFSI_LAST_TIME=$LAST_DONE"
"""


def build_apply_movemesh_script(cores: int, seg_idx: int, last_time_str: str) -> str:
    """Apply one-shot moveMesh (time 0 -> 99999, never colliding with t=1.0), checkMesh, and re-decompose."""
    use_par = int(cores) > 1 or bool(os.environ.get("NOS6_MPIRUN_EXTRA", "").strip())
    decomp_block = (
        f"rm -rf processor*\ndecomposePar -force -latestTime > log.decomposePar.seg{seg_idx:03d} 2>&1 || exit 13\n"
        if use_par
        else ""
    )
    return f"""set -eo pipefail
cat > constant/dynamicMeshDict <<'EOF'
FoamFile {{ version 2.0; format ascii; class dictionary; location "constant"; object dynamicMeshDict; }}
dynamicFvMesh   dynamicMotionSolverFvMesh;
motionSolverLibs (fvMotionSolvers);
motionSolver    displacementLaplacian;
diffusivity     quadratic inverseDistance (canopy canopy_slave);
EOF
cat > system/controlDict <<'EOF'
FoamFile {{ version 2.0; format ascii; class dictionary; location "system"; object controlDict; }}
application moveMesh;
startFrom startTime;  startTime 0;  stopAt endTime;  endTime 99999;  deltaT 99999;
writeControl timeStep;  writeInterval 1;  purgeWrite 0;
writeFormat binary;  writePrecision 8;  writeCompression off;
timeFormat general;  timePrecision 8;  runTimeModifiable false;
EOF
moveMesh > log.moveMesh.seg{seg_idx:03d} 2>&1 || exit 16
checkMesh -time 99999 -allTopology -allGeometry > log.checkMesh.seg{seg_idx:03d} 2>&1 || true
[ -f 99999/polyMesh/points ] || exit 16
cp -f 99999/polyMesh/points constant/polyMesh/points
rm -rf 99999 0/pointDisplacement constant/dynamicMeshDict
cp -f system/controlDict.pimple system/controlDict
# Drop stale face flux so pimpleFoam recomputes phi = fvc::flux(U) on updated face areas,
# and prune older reconstructed time dirs (keeping 0 and {last_time_str}).
rm -f "{last_time_str}/phi" "{last_time_str}/phi.gz"
rm -rf "{last_time_str}/uniform"
for d in $(foamListTimes 2>/dev/null || true); do
    if [ "$d" != "0" ] && [ "$d" != "{last_time_str}" ]; then
        rm -rf "$d"
    fi
done
{decomp_block}"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Unsteady moving-mesh quasi-static FSI driver for nos6")
    ap.add_argument("--work-dir", required=True, help="Case working directory")
    ap.add_argument("--seed", required=True, help="Input shape .npy (already rotated to --angle)")
    ap.add_argument("--angle", type=float, required=True, help="Held angle of attack in degrees")
    ap.add_argument("--fabric", default=None, help="Optional D,Cw fabric permeability pair")
    ap.add_argument("--warmup-fabric-relax", type=float, default=0.05)
    ap.add_argument("--unsteady-fabric-relax", type=float, default=0.001)
    ap.add_argument("--mesh", type=float, default=1.0, help="Background mesh refinement multiplier")
    ap.add_argument("--wake", type=float, default=0.0, help="Optional downstream wake tube length in D0")
    ap.add_argument("--warmup-iters", type=int, default=600)
    ap.add_argument("--duration", type=float, default=1.5, help="Total unsteady physical duration [s]")
    ap.add_argument("--seg", type=float, default=0.05, help="Segment duration between mesh updates [s]")
    ap.add_argument("--max-co", type=float, default=0.5)
    ap.add_argument("--max-dt", type=float, default=0.001)
    ap.add_argument("--outer", type=int, default=2)
    ap.add_argument("--non-ortho", type=int, default=1)
    ap.add_argument("--surface-stride", type=int, default=20, help="surfacePressure writeInterval in timeSteps")
    ap.add_argument("--ufsi-accel", choices=("aitken", "iqn_ils"), default="iqn_ils")
    ap.add_argument("--omega-init", type=float, default=0.5)
    ap.add_argument("--iqn-max-ratio", type=float, default=1.0, help="IQN-ILS trust-region cap ||dx||/||r||")
    ap.add_argument("--morph-mode", choices=("movemesh", "dynamic"), default="movemesh", help="Mesh morph strategy")
    ap.add_argument("--turb", choices=("ras", "ddes"), default="ras", help="Phase 1 unsteady turbulence model (URANS kOmegaSST vs kOmegaSSTDDES)")
    ap.add_argument("--max-seg-disp", type=float, default=0.06, help="Max canopy node displacement per segment [m]")
    ap.add_argument("--max-skew", type=float, default=12.0, help="checkMesh skewness ceiling for morphing")
    ap.add_argument("--cores", type=int, default=int(os.environ.get("SLURM_NTASKS", "4")))
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def run_unsteady_morph_fsi(args: argparse.Namespace) -> dict[str, Any]:
    work_dir = Path(args.work_dir).resolve()
    case_dir = work_dir / "case"
    out_dir = work_dir / "out"
    frames_dir = out_dir / "ufsi_frames"
    case_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    fabric: tuple[float, float] | None = None
    if args.fabric:
        parts = [float(x) for x in args.fabric.split(",")]
        if len(parts) != 2 or not all(math.isfinite(x) and x >= 0.0 for x in parts) or not any(x > 0.0 for x in parts):
            raise ValueError(f"Invalid --fabric={args.fabric!r}")
        fabric = (parts[0], parts[1])

    n_seg = max(1, int(round(float(args.duration) / float(args.seg))))
    mesh = closed_circular(pms.D0, pms.D0, gores=GORES, rings=RINGS, line_stride=STRIDE, shear_ratio=SHEAR)
    seed_pos = np.load(Path(args.seed).resolve(), allow_pickle=False)
    if seed_pos.shape != mesh.position.shape:
        raise ValueError(f"Seed shape {seed_pos.shape} != expected {mesh.position.shape}")
    shape0 = set_attitude(seed_pos, float(args.angle), mesh.confluence[0])
    mesh.position = shape0.copy()
    geometry_quality(mesh)
    np.save(frames_dir / "seg000.npy", shape0)

    write_initial_case_dicts(
        case_dir,
        mesh,
        cores=args.cores,
        mesh_factor=args.mesh,
        warmup_iters=args.warmup_iters,
        non_ortho=max(2, int(args.non_ortho)),
        fabric=fabric,
        warmup_fabric_relax=args.warmup_fabric_relax,
        wake_d0=args.wake,
        stl_subdivide=2 if args.dry_run else 12,
    )

    if args.dry_run:
        summary = {
            "status": "dry_run",
            "angle_deg": float(args.angle),
            "fabric": list(fabric) if fabric else None,
            "mesh_factor": float(args.mesh),
            "wake_d0": float(args.wake),
            "morph_mode": str(args.morph_mode),
            "turb_model": str(args.turb),
            "n_segments": n_seg,
            "seg_s": float(args.seg),
            "duration_s": round(n_seg * float(args.seg), 6),
            "ufsi_accel": args.ufsi_accel,
            "cores": int(args.cores),
        }
        pms.atomic_write_json(out_dir / "ufsi_summary.json", summary)
        print(f"[DRY-RUN] Prepared unsteady_morph_fsi ({args.turb}) case in {case_dir}", flush=True)
        return summary

    term_flag = {"triggered": False}

    def _handle_term(signum: int, _frame: Any) -> None:
        print(f"[UFSI SIGNAL] Caught signal {signum}; stopping cleanly...", flush=True)
        term_flag["triggered"] = True

    signal.signal(signal.SIGTERM, _handle_term)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, _handle_term)

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    t_start = time.monotonic()
    print(
        f"[UFSI PHASE 0] Mesh + steady warm-up ({args.warmup_iters} iters, mesh={args.mesh:g}, "
        f"wake={args.wake:g}, turb={args.turb}, alpha={args.angle:g} deg, fabric={fabric})",
        flush=True,
    )
    rc0 = _run_bash(
        build_phase0_script(args.cores, args.warmup_iters),
        cwd=case_dir,
        env=env,
        log_path=work_dir / "phase0.log",
        term_flag=term_flag,
    )
    base_qm = parse_checkmesh_quality(case_dir / "log.checkMesh.base")
    if rc0 != 0 or term_flag["triggered"]:
        summary = {
            "status": "timeout_sigterm" if term_flag["triggered"] else "phase0_failed",
            "rc": int(rc0),
            "base_checkmesh": base_qm,
            "segments_completed": 0,
            "elapsed_s": round(time.monotonic() - t_start, 2),
        }
        pms.atomic_write_json(out_dir / "ufsi_summary.json", summary)
        return summary

    morph_mode = str(args.morph_mode)
    if morph_mode == "movemesh":
        switch_case_to_unsteady_movemesh(
            case_dir,
            seg_s=args.seg,
            max_co=args.max_co,
            max_dt=args.max_dt,
            outer=args.outer,
            non_ortho=args.non_ortho,
            surface_stride=args.surface_stride,
            fabric=fabric,
            unsteady_fabric_relax=args.unsteady_fabric_relax,
            turb_model=args.turb,
        )
    else:
        if args.turb == "ddes":
            raise ValueError("--turb=ddes requires --morph-mode=movemesh")
        switch_case_to_unsteady_dynamic(
            case_dir,
            seg_s=args.seg,
            max_co=args.max_co,
            max_dt=args.max_dt,
            outer=args.outer,
            non_ortho=args.non_ortho,
            surface_stride=args.surface_stride,
            fabric=fabric,
            unsteady_fabric_relax=args.unsteady_fabric_relax,
        )
        mmc.write_displacement(case_dir, mesh, shape0, shape0, say=lambda _s: None, time_dir="0")

    iqn = (
        IQNILSAccelerator(
            omega_init=args.omega_init,
            max_cols=8,
            qr_tol=1e-3,
            max_step_ratio=float(args.iqn_max_ratio),
        )
        if args.ufsi_accel == "iqn_ils"
        else None
    )
    last_residual: np.ndarray | None = None
    last_omega = float(args.omega_init)

    history: list[dict[str, Any]] = []
    morph_breakdown: dict[str, Any] | None = None
    t_curr = 0.0
    status = "ok"
    final_rc = 0

    for seg in range(1, n_seg + 1):
        if term_flag["triggered"]:
            status = "timeout_sigterm"
            break
        seg_t0 = time.monotonic()
        end_t = round(t_curr + float(args.seg), 6)
        seg_log = work_dir / f"seg_{seg:03d}.log"
        seg_script = (
            build_movemesh_segment_script(args.cores, seg, end_t, first_segment=(seg == 1))
            if morph_mode == "movemesh"
            else build_segment_script(args.cores, seg, end_t, first_segment=(seg == 1))
        )
        rc = _run_bash(
            seg_script,
            cwd=case_dir,
            env=env,
            log_path=seg_log,
            term_flag=term_flag,
        )
        qm = (
            dict(base_qm)
            if (morph_mode == "movemesh" and seg == 1)
            else parse_checkmesh_quality(
                case_dir / f"log.checkMesh.seg{(seg - 1) if morph_mode == 'movemesh' else seg:03d}"
            )
        )

        if rc != 0:
            # Record exact breakdown point
            morph_breakdown = {
                "seg": seg,
                "t_end": end_t,
                "rc": int(rc),
                "reason": "pimpleFoam_failed_after_morph" if seg > 1 else "pimpleFoam_failed_seg1",
                "checkmesh": qm,
                "cum_max_disp_mm": float(np.linalg.norm(mesh.position - shape0, axis=1).max() * 1000.0),
            }
            status = "morph_limit_reached" if seg > 1 else "failed"
            final_rc = 0 if seg > 1 else int(rc)
            print(f"[UFSI STOP] Segment {seg} failed (rc={rc}); recorded morph breakdown.", flush=True)
            break

        # Detect last written time directory name
        log_txt = seg_log.read_text(encoding="utf-8", errors="replace")
        m_lt = re.search(r"UFSI_LAST_TIME=(\S+)", log_txt)
        last_time_str = m_lt.group(1) if m_lt else f"{end_t:g}"

        fab_seg_stats = parse_fabric_seg_log(case_dir / f"log.pimpleFoam.seg{seg:03d}")
        load, lstats = load_segment_nodal_load(case_dir, mesh, t_curr, end_t, last_time_str=last_time_str)

        # Keep selected VTP snapshots (every 5th segment and final); prune others to stay compact
        keep_vtp = (seg % 5 == 0) or (seg == n_seg)
        for idx_sp, sp_s in enumerate(lstats.pop("snapshot_dirs")):
            if not (keep_vtp and idx_sp == lstats["n_vtp_samples"] - 1):
                shutil.rmtree(sp_s, ignore_errors=True)

        before = mesh.position.copy()
        applied = attitude_reaction(mesh, load)
        r_inf = inflate(
            mesh,
            node_force=applied,
            damping=0.98,
            tolerance=2e-3,
            drift_tolerance=1e-6,
            max_steps=150_000,
        )
        settled = set_attitude(mesh.position, float(args.angle), mesh.confluence[0])
        residual = settled - before

        iqn_diag: dict[str, Any] | None = None
        if iqn is not None:
            dx, iqn_diag = iqn.update(before, settled)
            omega_used = float(iqn_diag["effective_omega"])
        else:
            omega_used = clipped_aitken_omega(
                residual.ravel(),
                None if last_residual is None else last_residual.ravel(),
                last_omega,
                omega_init=args.omega_init,
            )
            dx = omega_used * residual
            last_residual = residual.copy()
            last_omega = omega_used

        # Per-segment physical displacement safety cap (protects displacementLaplacian from startup jumps)
        node_step_m = float(np.linalg.norm(dx, axis=1).max())
        step_capped = False
        if node_step_m > float(args.max_seg_disp) and node_step_m > 1e-12:
            dx = dx * (float(args.max_seg_disp) / node_step_m)
            step_capped = True

        next_pos = set_attitude(before + dx, float(args.angle), mesh.confluence[0])
        mesh.position = next_pos
        geometry_quality(mesh)
        write_cords(mesh, case_dir, head, pms.CORD_MM / 1000.0, pms.CORD_CD)
        np.save(frames_dir / f"seg{seg:03d}.npy", next_pos)

        # Apply mesh morph for next segment
        morph_rc = 0
        if morph_mode == "movemesh":
            if seg < n_seg:
                points_orig = case_dir / "constant" / "polyMesh" / "points.orig"
                points_cur = case_dir / "constant" / "polyMesh" / "points"
                if points_orig.is_file():
                    shutil.copy2(points_orig, points_cur)
                disp_info = mmc.write_displacement(
                    case_dir,
                    mesh,
                    shape0,
                    next_pos,
                    say=lambda _s: None,
                    time_dir="0",
                )
                morph_log = work_dir / f"morph_{seg:03d}.log"
                morph_rc = _run_bash(
                    build_apply_movemesh_script(args.cores, seg, last_time_str),
                    cwd=case_dir,
                    env=env,
                    log_path=morph_log,
                    term_flag=term_flag,
                )
                qm = parse_checkmesh_quality(case_dir / f"log.checkMesh.seg{seg:03d}")
            else:
                disp_info = {"max_disp_m": float(np.linalg.norm(next_pos - shape0, axis=1).max())}
        else:
            disp_info = mmc.write_displacement(
                case_dir,
                mesh,
                shape0,
                next_pos,
                say=lambda _s: None,
                time_dir=last_time_str,
            )

        cum_disp_mm = float(np.linalg.norm(next_pos - shape0, axis=1).max() * 1000.0)
        seg_disp_mm = float(np.linalg.norm(next_pos - before, axis=1).max() * 1000.0)
        gap_mm = float(np.linalg.norm(residual, axis=1).mean() * 1000.0)
        dp_d0 = float(skirt_diameter(mesh, next_pos) / pms.D0)

        row = {
            "seg": seg,
            "t_start": round(t_curr, 6),
            "t_end": end_t,
            "last_time_str": last_time_str,
            "morph_mode": morph_mode,
            "dp_d0": dp_d0,
            "gap_mean_mm": round(gap_mm, 3),
            "seg_max_disp_mm": round(seg_disp_mm, 3),
            "cum_max_disp_mm": round(cum_disp_mm, 3),
            "patch_max_disp_mm": round(disp_info["max_disp_m"] * 1000.0, 3),
            "step_capped": step_capped,
            "relaxed": bool(r_inf.converged),
            "omega_eff": round(omega_used, 5),
            "iqn_diag": iqn_diag,
            "checkmesh_ok": qm.get("mesh_ok"),
            "max_non_ortho": qm.get("max_non_ortho"),
            "max_skewness": qm.get("max_skewness"),
            "min_volume": qm.get("min_volume"),
            "failed_checks": qm.get("failed_checks"),
            "elapsed_s": round(time.monotonic() - seg_t0, 2),
            **fab_seg_stats,
            **lstats,
        }
        history.append(row)
        pms.atomic_write_json(out_dir / "ufsi_history.json", history)
        un_tag = (
            f" Un={fab_seg_stats['fabric_first_Un_ms']:.2f}->{fab_seg_stats['fabric_last_Un_ms']:.2f}m/s"
            if "fabric_first_Un_ms" in fab_seg_stats
            else ""
        )
        print(
            f"[UFSI seg {seg:02d}/{n_seg}] t={end_t:.3f}s Cx={row['cx_total']:.4f} "
            f"mz={row['mz_total']:+.4f} Dp/D0={dp_d0:.4f} disp={cum_disp_mm:.1f}mm{un_tag} "
            f"nonOrtho={qm.get('max_non_ortho')} skew={qm.get('max_skewness')} "
            f"ok={qm.get('mesh_ok')} ({row['elapsed_s']:.1f}s)",
            flush=True,
        )

        # Stop cleanly if moveMesh failed, inverted cells appeared, or skewness ceiling exceeded
        skew_val = qm.get("max_skewness")
        if (
            morph_rc != 0
            or qm.get("has_negative_or_inverted")
            or (skew_val is not None and skew_val > float(args.max_skew))
        ):
            morph_breakdown = {
                "seg": seg,
                "t_end": end_t,
                "rc": int(morph_rc),
                "reason": "moveMesh_failed" if morph_rc != 0 else "checkMesh_quality_ceiling_exceeded",
                "checkmesh": qm,
                "cum_max_disp_mm": cum_disp_mm,
            }
            status = "morph_limit_reached"
            print(f"[UFSI LIMIT] displacementLaplacian ceiling reached at seg {seg} ({morph_breakdown['reason']})!", flush=True)
            break

        t_curr = end_t

    # Second-half statistics across completed segments
    tail = history[len(history) // 2 :] if history else []
    tail_un = [r["fabric_last_Un_ms"] for r in tail if r.get("fabric_last_Un_ms") is not None]
    tail_flux = [r["fabric_last_flux_m3s"] for r in tail if r.get("fabric_last_flux_m3s") is not None]

    def _fft_peak_hz(rows: list[dict[str, Any]], key: str) -> float | None:
        if len(rows) < 6:
            return None
        ts = np.asarray([float(r["t_end"]) for r in rows], dtype=float)
        vs = np.asarray([float(r[key]) for r in rows], dtype=float)
        if not np.all(np.isfinite(vs)) or float(np.std(vs)) < 1e-12:
            return None
        dt_u = float(np.median(np.diff(ts)))
        if dt_u <= 0.0:
            return None
        sig = vs - vs.mean()
        spec = np.abs(np.fft.rfft(sig))
        freqs = np.fft.rfftfreq(len(sig), d=dt_u)
        if len(freqs) <= 1:
            return None
        return float(freqs[int(np.argmax(spec[1:]) + 1)])

    cx_freq = _fft_peak_hz(tail, "cx_total")
    mz_freq = _fft_peak_hz(tail, "mz_total")
    dp_freq = _fft_peak_hz(tail, "dp_d0")
    dp_strouhal = float(dp_freq * pms.D0 / pms.SPEED) if dp_freq is not None else None

    summary: dict[str, Any] = {
        "status": status,
        "rc": int(final_rc),
        "angle_deg": float(args.angle),
        "fabric": list(fabric) if fabric else None,
        "mesh_factor": float(args.mesh),
        "wake_d0": float(args.wake),
        "morph_mode": morph_mode,
        "turb_model": str(args.turb),
        "ufsi_accel": args.ufsi_accel,
        "iqn_max_ratio": float(args.iqn_max_ratio),
        "n_segments_requested": n_seg,
        "segments_completed": len(history),
        "last_time_s": history[-1]["t_end"] if history else 0.0,
        "base_checkmesh": base_qm,
        "final_checkmesh": (
            {
                "max_non_ortho": history[-1]["max_non_ortho"],
                "max_skewness": history[-1]["max_skewness"],
                "min_volume": history[-1]["min_volume"],
                "failed_checks": history[-1]["failed_checks"],
                "mesh_ok": history[-1]["checkmesh_ok"],
            }
            if history
            else None
        ),
        "max_cum_disp_mm": max((r["cum_max_disp_mm"] for r in history), default=0.0),
        "max_observed_non_ortho": max(
            (r["max_non_ortho"] for r in history if r["max_non_ortho"] is not None),
            default=base_qm.get("max_non_ortho"),
        ),
        "max_observed_skewness": max(
            (r["max_skewness"] for r in history if r["max_skewness"] is not None),
            default=base_qm.get("max_skewness"),
        ),
        "morph_breakdown": morph_breakdown,
        "second_half_cx_mean": float(np.mean([r["cx_total"] for r in tail])) if tail else None,
        "second_half_cx_std": float(np.std([r["cx_total"] for r in tail])) if tail else None,
        "second_half_mz_mean": float(np.mean([r["mz_total"] for r in tail])) if tail else None,
        "second_half_mz_std": float(np.std([r["mz_total"] for r in tail])) if tail else None,
        "second_half_dp_d0_mean": float(np.mean([r["dp_d0"] for r in tail])) if tail else None,
        "second_half_dp_d0_std": float(np.std([r["dp_d0"] for r in tail])) if tail else None,
        "second_half_cx_freq_hz": cx_freq,
        "second_half_mz_freq_hz": mz_freq,
        "second_half_dp_freq_hz": dp_freq,
        "second_half_dp_strouhal": dp_strouhal,
        "second_half_fabric_Un_ms": float(np.mean(tail_un)) if tail_un else None,
        "second_half_fabric_flux_m3s": float(np.mean(tail_flux)) if tail_flux else None,
        "elapsed_s": round(time.monotonic() - t_start, 2),
    }
    pms.atomic_write_json(out_dir / "ufsi_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_unsteady_morph_fsi(args)
    return int(summary.get("rc", 0))


if __name__ == "__main__":
    raise SystemExit(main())
