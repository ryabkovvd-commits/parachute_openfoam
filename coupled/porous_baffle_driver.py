#!/usr/bin/env python3
"""Native OpenFOAM coupled cyclic porousBafflePressure driver for the 6 m2 closed circular canopy.

Directly tests OpenFOAM's implicit coupled cyclic baffle formulation (``porousBafflePressure``
on ``p`` with ``type cyclic`` on ``U``, ``k``, ``omega``, ``nut``) against the decoupled
``fabricU`` blowing/suction wall boundary condition on the exact same Nosarev 6 m2 closed-pole
canopy (``D0 = 2.764 m``, ``S0 = 6.0 m2``, ``V = 30 m/s``, 24 suspension cords).

Exact Rysev (1981) permeability equivalence (incompressible kinematic pressure ``p / rho``):
  - ``fabricU`` law:             ``dp_kin = D_fab * Un + Cw * |Un| * Un``
  - ``porousBafflePressure``:    ``dp_kin = -(D_OF * nu + 0.5 * I_OF * |Un|) * Un * L``
  - Exact parameter mapping:     ``D_OF = D_fab / (nu * L)``, ``I_OF = 2 * Cw / L`` (with ``L = 1.0 m``)

Critical OpenFOAM v2212/v2412 invariants enforced here (verified live in OpenFOAM):
  1. ``snappyHexMesh`` creates ``faceZone canopyFaces`` with ``faceType internal`` and
     ``writeFlags ()`` (avoiding stale ``0/pointLevel`` patches).
  2. ``createBaffles -overwrite`` splits ``canopyFaces`` into matched cyclic patches
     ``canopy`` / ``canopy_slave`` BEFORE writing ``0/{U,p,k,omega,nut}`` so ``createBaffles``
     never overwrites ``0/p``'s ``porousBafflePressure`` entry.
  3. ``0/p`` sets ``relax <jump_relax>;`` directly inside ``porousBafflePressure``
     (``fixedJumpFvPatchField::relaxFactor_`` defaults to -1 = unrelaxed, which diverges
     for steep Darcy-Forchheimer jumps unless explicitly under-relaxed).
  4. Linear solver uses ``PBiCGStab + DILU`` for ``(U|k|omega)`` (converges in 1 iter vs
     1000-iter stall of ``symGaussSeidel`` across coupled cyclic baffles).
  5. Aerodynamic loads ``(Cx, Cy, mz)`` and 5-band meridian-tau zonal breakdowns are extracted
     directly from ``surfacePressure`` (``master.vtp`` / ``slave.vtp``) + ``cordDrag``,
     because OpenFOAM's ``forces`` functionObject returns zero on ``cyclic`` patches.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cords import read_cord_load, write_cords  # noqa: E402
from nos6_geometry import closed_circular, export_closed_surface  # noqa: E402
import porosity_moment_study as pms  # noqa: E402
from run_guard import geometry_quality  # noqa: E402
import unsteady_morph_fsi as umf  # noqa: E402
import vtp  # noqa: E402

SCALE = pms.D0 / 19.51
GORES, RINGS, STRIDE, SHEAR = 96, 12, 4, 0.02
CANOPY_NODES = (RINGS + 1) * GORES
Q = 0.5 * pms.RHO * pms.SPEED ** 2
KIN = 0.5 * pms.SPEED ** 2
TURB_INTENSITY = 0.01
K_IN = 1.5 * (TURB_INTENSITY * pms.SPEED) ** 2
OMEGA_IN = math.sqrt(K_IN) / ((0.09 ** 0.25) * pms.TURBULENCE_LENGTH)


def flow_scales(speed: float = pms.SPEED) -> dict[str, float]:
    """Compute dynamic pressure, kinematic q, and freestream turbulence scales for a given speed."""
    v = float(speed)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"Invalid speed={speed!r}")
    kin = 0.5 * v * v
    q = pms.RHO * kin
    k_in = 1.5 * (TURB_INTENSITY * v) ** 2
    omega_in = math.sqrt(k_in) / ((0.09 ** 0.25) * pms.TURBULENCE_LENGTH)
    eps_in = (0.09 ** 0.75) * (k_in ** 1.5) / pms.TURBULENCE_LENGTH
    return {
        "speed": v,
        "q": q,
        "kin": kin,
        "k_in": k_in,
        "omega_in": omega_in,
        "eps_in": eps_in,
    }


def rysev_to_porous_baffle_coeffs(
    D_fab: float,
    Cw: float,
    *,
    nu: float = pms.NU,
    length: float = 1.0,
) -> tuple[float, float, float]:
    """Map Rysev fabric law ``dp/rho = D_fab*Un + Cw*|Un|*Un`` to OpenFOAM ``(D_OF, I_OF, L)``."""
    if not all(math.isfinite(x) for x in (D_fab, Cw, nu, length)):
        raise ValueError("All permeability inputs must be finite")
    if D_fab < 0.0 or Cw < 0.0 or (D_fab + Cw) <= 0.0 or nu <= 0.0 or length <= 0.0:
        raise ValueError(f"Invalid porous baffle inputs: D_fab={D_fab}, Cw={Cw}, nu={nu}, length={length}")
    D_of = float(D_fab) / (float(nu) * float(length))
    I_of = (2.0 * float(Cw)) / float(length)
    return D_of, I_of, float(length)


def format_porous_coeff(
    val_target: float,
    *,
    val_start: float | None = None,
    ramp_iters: int = 0,
) -> str:
    """Format a porousBafflePressure ``D`` or ``I`` Function1 entry.

    For stiff low-permeability fabrics (< 120 CFM), ramping ``D(t)`` and ``I(t)`` smoothly in
    log-space via OpenFOAM's native ``Function1 table`` over iterations ``0..ramp_iters``
    eliminates the iteration-1 startup shock while keeping ``D`` and ``I`` strictly constant
    at ``val_target`` for all iterations ``>= ramp_iters``.
    """
    if int(ramp_iters) <= 0 or val_start is None or val_target <= val_start * 1.05:
        return f"{val_target:.10g}"
    n_steps = 10
    pts: list[tuple[int, float]] = [(0, float(val_start))]
    ratio = float(val_target) / float(val_start)
    for k in range(1, n_steps + 1):
        frac = k / n_steps
        t_k = int(round(frac * int(ramp_iters)))
        v_k = float(val_start) * (ratio ** frac)
        pts.append((t_k, v_k))
    pts.append((1000000, float(val_target)))
    body = " ".join(f"({t} {v:.10g})" for t, v in pts)
    return f"table ( {body} )"


def write_zero_fields(
    case: Path,
    *,
    D_of: float,
    I_of: float,
    length: float,
    jump_relax: float,
    speed: float = pms.SPEED,
    ras_model: str = "kOmegaSST",
    ramp_iters: int = 0,
) -> None:
    """Write ``0/{U,p,k,omega|epsilon,nut}`` for coupled cyclic ``porousBafflePressure``."""
    fs = flow_scales(speed)
    vec = f"(0 0 {fs['speed']:.6f})"
    umf.write_text(
        case / "0" / "U",
        umf.head("volVectorField", "U", "0")
        + f"""
dimensions [0 1 -1 0 0 0 0];
internalField uniform {vec};
boundaryField
{{
    farfield {{ type freestreamVelocity; freestreamValue uniform {vec}; }}
    canopy {{ type cyclic; }}
    canopy_slave {{ type cyclic; }}
}}
""",
    )
    D_base, I_base, _ = rysev_to_porous_baffle_coeffs(pms.BASE_D, pms.BASE_CW, length=length)
    d_entry = format_porous_coeff(D_of, val_start=min(D_of, D_base), ramp_iters=ramp_iters)
    i_entry = format_porous_coeff(I_of, val_start=min(I_of, I_base), ramp_iters=ramp_iters)
    patch_p = (
        f"        type            porousBafflePressure;\n"
        f"        patchType       cyclic;\n"
        f"        D               {d_entry};\n"
        f"        I               {i_entry};\n"
        f"        length          {length:.10g};\n"
        f"        uniformJump     false;\n"
        f"        relax           {jump_relax:.6g};\n"
        f"        jump            uniform 0;\n"
        f"        value           uniform 0;\n"
    )
    umf.write_text(
        case / "0" / "p",
        umf.head("volScalarField", "p", "0")
        + f"""
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{{
    farfield {{ type freestreamPressure; freestreamValue uniform 0; }}
    canopy
    {{
{patch_p}    }}
    canopy_slave
    {{
{patch_p}    }}
}}
""",
    )
    umf.write_text(
        case / "0" / "k",
        umf.head("volScalarField", "k", "0")
        + f"""
dimensions [0 2 -2 0 0 0 0];
internalField uniform {fs['k_in']:.6g};
boundaryField
{{
    farfield {{ type freestream; freestreamValue uniform {fs['k_in']:.6g}; }}
    canopy {{ type cyclic; }}
    canopy_slave {{ type cyclic; }}
}}
""",
    )
    if ras_model == "realizableKE":
        umf.write_text(
            case / "0" / "epsilon",
            umf.head("volScalarField", "epsilon", "0")
            + f"""
dimensions [0 2 -3 0 0 0 0];
internalField uniform {fs['eps_in']:.6g};
boundaryField
{{
    farfield {{ type freestream; freestreamValue uniform {fs['eps_in']:.6g}; }}
    canopy {{ type cyclic; }}
    canopy_slave {{ type cyclic; }}
}}
""",
        )
        old_om = case / "0" / "omega"
        if old_om.exists():
            old_om.unlink()
    else:
        umf.write_text(
            case / "0" / "omega",
            umf.head("volScalarField", "omega", "0")
            + f"""
dimensions [0 0 -1 0 0 0 0];
internalField uniform {fs['omega_in']:.6g};
boundaryField
{{
    farfield {{ type freestream; freestreamValue uniform {fs['omega_in']:.6g}; }}
    canopy {{ type cyclic; }}
    canopy_slave {{ type cyclic; }}
}}
""",
        )
        old_ep = case / "0" / "epsilon"
        if old_ep.exists():
            old_ep.unlink()
    umf.write_text(
        case / "0" / "nut",
        umf.head("volScalarField", "nut", "0")
        + """
dimensions [0 2 -1 0 0 0 0];
internalField uniform 0;
boundaryField
{
    farfield { type calculated; value uniform 0; }
    canopy { type cyclic; }
    canopy_slave { type cyclic; }
}
""",
    )


def write_case_dicts(
    case: Path,
    mesh: Any,
    *,
    cores: int,
    mesh_factor: float,
    iters: int,
    eq_relax: float,
    non_ortho: int,
    D_of: float,
    I_of: float,
    length: float,
    jump_relax: float,
    wake_d0: float = 0.0,
    stl_subdivide: int = 12,
    speed: float = pms.SPEED,
    ras_model: str = "kOmegaSST",
    ramp_iters: int = 0,
) -> None:
    """Stage mesh dicts, createBafflesDict, steady RANS solver dicts, cords, and 0.orig/ fields."""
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

    umf.write_text(
        case / "system" / "blockMeshDict",
        umf.head("dictionary", "blockMeshDict")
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
    umf.write_text(
        case / "system" / "snappyHexMeshDict",
        umf.head("dictionary", "snappyHexMeshDict")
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
    {{ canopy {{ level (3 4); faceZone canopyFaces; faceType internal; }} }}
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
writeFlags ();  mergeTolerance 1e-6;
""",
    )
    umf.write_text(
        case / "system" / "createBafflesDict",
        umf.head("dictionary", "createBafflesDict")
        + """
internalFacesOnly true;
baffles
{
    canopyBaffle
    {
        type        faceZone;
        zoneName    canopyFaces;
        patches
        {
            master
            {
                name            canopy;
                type            cyclic;
                neighbourPatch  canopy_slave;
            }
            slave
            {
                name            canopy_slave;
                type            cyclic;
                neighbourPatch  canopy;
            }
        }
    }
}
""",
    )
    umf.write_text(
        case / "constant" / "transportProperties",
        umf.head("dictionary", "transportProperties", "constant")
        + f"\ntransportModel Newtonian;\nnu {pms.NU};\n",
    )
    umf.write_text(
        case / "constant" / "turbulenceProperties",
        umf.head("dictionary", "turbulenceProperties", "constant")
        + f"\nsimulationType RAS;\nRAS {{ RASModel {ras_model}; turbulence on; printCoeffs on; }}\n",
    )
    umf.write_text(
        case / "system" / "fvSchemes",
        umf.head("dictionary", "fvSchemes", "system")
        + """
ddtSchemes { default steadyState; }
gradSchemes { default cellLimited Gauss linear 1; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U);
  div(phi,k) bounded Gauss limitedLinear 1;
  div(phi,omega) bounded Gauss limitedLinear 1;
  div(phi,epsilon) bounded Gauss limitedLinear 1;
  div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear limited corrected 0.33; }
interpolationSchemes { default linear; }
snGradSchemes { default limited corrected 0.33; }
wallDist { method meshWave; }
""",
    )
    umf.write_text(
        case / "system" / "fvSolution",
        umf.head("dictionary", "fvSolution", "system")
        + f"""
solvers
{{
    p {{ solver GAMG; tolerance 1e-6; relTol 0.01; smoother GaussSeidel; }}
    "(U|k|omega|epsilon)" {{ solver PBiCGStab; preconditioner DILU; tolerance 1e-8; relTol 0.1; }}
}}
SIMPLE {{ nNonOrthogonalCorrectors {int(non_ortho)}; consistent yes; }}
relaxationFactors {{ equations {{ ".*" {eq_relax:g}; }} }}
""",
    )
    umf.write_text(
        case / "system" / "controlDict",
        umf.head("dictionary", "controlDict", "system")
        + f"""
application simpleFoam;  startFrom startTime;  startTime 0;
stopAt endTime;  endTime {int(iters)};  deltaT 1;
writeControl timeStep;  writeInterval {int(iters)};  purgeWrite 1;
writeFormat binary;  writePrecision 8;  writeCompression off;
timeFormat general;  timePrecision 8;  runTimeModifiable false;
functions
{{
    canopyFlux
    {{
        type surfaceFieldValue;  libs (fieldFunctionObjects);
        writeControl timeStep;  writeInterval 25;
        writeFields false;  log true;
        regionType patch;  name canopy;
        operation sum;  fields (phi);
    }}
    pMaster
    {{
        type surfaceFieldValue;  libs (fieldFunctionObjects);
        writeControl timeStep;  writeInterval 25;
        writeFields false;  log true;
        regionType patch;  name canopy;
        operation areaAverage;  fields (p);
    }}
    pSlave
    {{
        type surfaceFieldValue;  libs (fieldFunctionObjects);
        writeControl timeStep;  writeInterval 25;
        writeFields false;  log true;
        regionType patch;  name canopy_slave;
        operation areaAverage;  fields (p);
    }}
    surfacePressure
    {{
        type surfaces;  libs (sampling);
        writeControl onEnd;  surfaceFormat vtk;  fields (p U);
        interpolate false;
        surfaces
        {{
            master {{ type patch; patches ( canopy ); }}
            slave  {{ type patch; patches ( canopy_slave ); }}
        }}
    }}
}}
""",
    )
    umf.write_text(
        case / "system" / "decomposeParDict",
        umf.head("dictionary", "decomposeParDict", "system")
        + f"\nnumberOfSubdomains {int(cores)};\nmethod scotch;\n",
    )

    (case / "constant" / "triSurface").mkdir(parents=True, exist_ok=True)
    export_closed_surface(mesh, case / "constant" / "triSurface" / "canopy.stl", subdivide=int(stl_subdivide))
    write_cords(mesh, case, umf.head, pms.CORD_MM / 1000.0, pms.CORD_CD)

    # Write clean 0.orig/ template so the bash runner copies it into 0/ AFTER createBaffles -overwrite
    write_zero_fields(
        case, D_of=D_of, I_of=I_of, length=length, jump_relax=jump_relax,
        speed=speed, ras_model=ras_model, ramp_iters=ramp_iters,
    )
    orig = case / "0.orig"
    if orig.exists():
        shutil.rmtree(orig)
    shutil.copytree(case / "0", orig)


def switch_case_to_ddes(
    case: Path,
    *,
    duration: float,
    avg_start: float,
    sample_interval: float,
    max_co: float,
    max_dt: float,
    outer: int,
    non_ortho: int,
) -> None:
    """Configure unsteady kOmegaSSTDDES (pimpleFoam) with fieldAverage + time-resolved VTP sampling."""
    umf.write_text(
        case / "constant" / "turbulenceProperties",
        umf.head("dictionary", "turbulenceProperties", "constant")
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
    umf.write_text(
        case / "system" / "fvSchemes",
        umf.head("dictionary", "fvSchemes", "system")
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
    umf.write_text(
        case / "system" / "fvSolution",
        umf.head("dictionary", "fvSolution", "system")
        + f"""
solvers
{{
    p {{ solver GAMG; tolerance 1e-6; relTol 0.01; smoother GaussSeidel; }}
    pFinal {{ $p; relTol 0; }}
    "(U|k|omega)" {{ solver PBiCGStab; preconditioner DILU; tolerance 1e-8; relTol 0.05; }}
    "(U|k|omega)Final" {{ solver PBiCGStab; preconditioner DILU; tolerance 1e-8; relTol 0; }}
}}
PIMPLE
{{
    momentumPredictor yes;
    nOuterCorrectors {int(outer)};
    nCorrectors 2;
    nNonOrthogonalCorrectors {int(non_ortho)};
    turbOnFinalIter false;
}}
relaxationFactors {{ equations {{ ".*" 1; }} }}
""",
    )
    init_dt = min(max_dt / 10.0, 1e-4)
    umf.write_text(
        case / "system" / "controlDict",
        umf.head("dictionary", "controlDict", "system")
        + f"""
application pimpleFoam;
startFrom startTime;  startTime 0;  stopAt endTime;  endTime {duration:.8g};
deltaT {init_dt:.8g};  adjustTimeStep yes;  maxCo {max_co:.8g};  maxDeltaT {max_dt:.8g};
writeControl adjustableRunTime;  writeInterval {duration / 4.0:.8g};  purgeWrite 2;
writeFormat binary;  writePrecision 8;  writeCompression off;
timeFormat general;  timePrecision 8;  runTimeModifiable false;
functions
{{
    fieldAverage
    {{
        type fieldAverage;  libs (fieldFunctionObjects);
        writeControl writeTime;  timeStart {avg_start:.8g};
        fields
        (
            p {{ mean on; prime2Mean off; base time; }}
            U {{ mean on; prime2Mean off; base time; }}
        );
    }}
    canopyFlux
    {{
        type surfaceFieldValue;  libs (fieldFunctionObjects);
        writeControl timeStep;  writeInterval 10;
        writeFields false;  log false;
        regionType patch;  name canopy;
        operation sum;  fields (phi);
    }}
    surfacePressure
    {{
        type surfaces;  libs (sampling);
        writeControl adjustableRunTime;  writeInterval {sample_interval:.8g};
        surfaceFormat vtk;  fields (p U);
        interpolate false;
        surfaces
        {{
            master {{ type patch; patches ( canopy ); }}
            slave  {{ type patch; patches ( canopy_slave ); }}
        }}
    }}
    surfacePressureMean
    {{
        type surfaces;  libs (sampling);
        writeControl onEnd;  surfaceFormat vtk;  fields (p U pMean UMean);
        interpolate false;
        surfaces
        {{
            master {{ type patch; patches ( canopy ); }}
            slave  {{ type patch; patches ( canopy_slave ); }}
        }}
    }}
}}
""",
    )


def build_rans_script(cores: int, iters: int, *, prepare_ddes_start: bool = False) -> str:
    """Mesh -> createBaffles (cyclic) -> restore 0.orig -> checkMesh -> simpleFoam."""
    use_par = int(cores) > 1 or bool(os.environ.get("NOS6_MPIRUN_EXTRA", "").strip())
    decomp = "decomposePar -force                      > log.decomposePar 2>&1    || exit 13\n" if use_par else ""
    solve = f"{umf._mpirun_cmd(cores, 'simpleFoam')} > log.simpleFoam 2>&1      || exit 14"
    post = ""
    if prepare_ddes_start:
        recon = "reconstructPar -latestTime               > log.reconstruct.warm 2>&1 || exit 18\n" if use_par else ""
        post = (
            f"{recon}[ -d \"{int(iters)}\" ] || exit 18\n"
            f"for f in U p k omega nut; do\n"
            f"    if [ -f \"{int(iters)}/$f\" ]; then cp -f \"{int(iters)}/$f\" \"0/$f\";\n"
            f"    elif [ -f \"{int(iters)}/$f.gz\" ]; then cp -f \"{int(iters)}/$f.gz\" \"0/$f.gz\";\n"
            f"    else echo \"Missing warm-up field $f\" >&2; exit 18; fi\n"
            f"done\n"
            f"rm -rf \"{int(iters)}\" 0/phi 0/phi.gz 0/uniform processor* postProcessing\n"
        )
    return f"""set -eo pipefail
rm -rf processor* postProcessing dynamicCode constant/polyMesh 0 [1-9]*
blockMesh                                > log.blockMesh 2>&1      || exit 11
snappyHexMesh -overwrite                 > log.snappyHexMesh 2>&1  || exit 12
splitMeshRegions -largestOnly -overwrite > log.split 2>&1          || exit 15
rm -rf 0
createBaffles -overwrite                 > log.createBaffles 2>&1  || exit 16
rm -rf 0
cp -r 0.orig 0
test -f 0/p && test -f 0/U && test -f 0/k && test -f 0/nut && (test -f 0/omega || test -f 0/epsilon) || exit 16
checkMesh -allTopology -allGeometry      > log.checkMesh 2>&1      || true
{decomp}{solve}
{post}"""


def build_ddes_script(cores: int) -> str:
    """Decompose warm-up fields and run kOmegaSSTDDES pimpleFoam."""
    use_par = int(cores) > 1 or bool(os.environ.get("NOS6_MPIRUN_EXTRA", "").strip())
    decomp = "decomposePar -force > log.decomposePar.ddes 2>&1 || exit 13\n" if use_par else ""
    solve = f"{umf._mpirun_cmd(cores, 'pimpleFoam')} > log.pimpleFoam.ddes 2>&1 || exit 14"
    return f"set -eo pipefail\n{decomp}{solve}\n"


def analyze_baffle_vtp(
    mesh: Any,
    vtp_dir: Path,
    *,
    angle_deg: float,
    D_fab: float,
    Cw: float,
    p_field: str = "p",
    u_field: str = "U",
    speed: float = pms.SPEED,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute canopy pressure loads, exact Rysev jump-law check, and 5-band meridian-tau zones."""
    fs = flow_scales(speed)
    q_dyn = fs["q"]
    kin_q = fs["kin"]
    orig_arrays = vtp.arrays
    avail_m = orig_arrays(vtp_dir / "master.vtp")
    avail_s = orig_arrays(vtp_dir / "slave.vtp")
    if p_field not in avail_m or p_field not in avail_s:
        raise ValueError(f"Field {p_field!r} not in {vtp_dir} (master={sorted(avail_m)}, slave={sorted(avail_s)})")

    def _reader(path: Path) -> dict[str, Any]:
        data = orig_arrays(path)
        data["p"] = data[p_field]
        return data

    try:
        vtp.arrays = _reader
        c_m, a_m, n_m, p_m = vtp.faces_of(vtp_dir / "master.vtp")
        c_s, a_s, n_s, p_s = vtp.faces_of(vtp_dir / "slave.vtp")
    finally:
        vtp.arrays = orig_arrays

    mate = vtp.nearest(c_m, c_s)
    back = vtp.nearest(c_s, c_m)
    dist = np.linalg.norm(c_m - c_s[mate], axis=1)
    paired = (dist <= 1e-4) & (back[mate] == np.arange(len(c_m)))
    if not paired.any():
        raise ValueError(f"No paired baffle faces in {vtp_dir}")

    cp_m = p_m / kin_q
    cp_s = p_s[mate] / kin_q
    dcp = cp_m - cp_s

    anchor = mesh.position[mesh.confluence[0]]
    canopy_pts = mesh.position[:CANOPY_NODES]
    pole_pt = canopy_pts[:GORES].mean(axis=0)
    rim_pt = mesh.position[mesh.skirt].mean(axis=0)
    pole_to_rim = rim_pt - pole_pt
    height = max(float(np.linalg.norm(pole_to_rim)), 1e-12)
    u_pr = pole_to_rim / height
    tau = np.clip(((c_m - pole_pt) @ u_pr) / height, 0.0, 1.0)

    theta = math.radians(float(angle_deg))
    e1 = np.array([math.cos(theta), 0.0, -math.sin(theta)], dtype=np.float64)
    half_width = max(float(np.max(np.abs((mesh.position[mesh.skirt] - rim_pt) @ e1))), 1e-12)
    xi = ((c_m - rim_pt) @ e1) / half_width

    outward_dot = np.einsum("ij,ij->i", n_m, c_m - rim_pt)
    master_is_inside = bool(np.average(outward_dot[paired], weights=a_m[paired]) >= 0.0)
    cp_in = cp_m if master_is_inside else cp_s
    cp_out = cp_s if master_is_inside else cp_m
    dcp_oriented = cp_in - cp_out

    # Aerodynamic forces & moments about confluence (invariant to master/slave orientation)
    face_f = (dcp * a_m * q_dyn)[:, None] * n_m
    face_m = np.cross(c_m - anchor, face_f)
    qs = q_dyn * pms.S0
    qsd = qs * pms.D0
    dcx = face_f[:, 2] / qs
    dcy = face_f[:, 0] / qs
    dmz = face_m[:, 1] / qsd

    def wavg(vals: np.ndarray, m: np.ndarray) -> float | None:
        if not m.any() or float(a_m[m].sum()) <= 0.0:
            return None
        return float(np.average(vals[m], weights=a_m[m]))

    # Velocity / flux and Rysev pressure-jump verification
    flow_stats: dict[str, Any] = {}
    if u_field in avail_m:
        u_m = np.asarray(avail_m[u_field], dtype=np.float64)
        # Positive normal velocity flows from inside to outside
        sign_out = 1.0 if master_is_inside else -1.0
        un = sign_out * np.einsum("ij,ij->i", u_m, n_m)
        dp_kin_obs = (p_m - p_s[mate]) * sign_out
        dp_kin_law = D_fab * un + Cw * np.abs(un) * un
        rel_err = np.abs(dp_kin_obs[paired] - dp_kin_law[paired]) / np.maximum(np.abs(dp_kin_law[paired]), 1.0)
        flow_stats = {
            "mean_Un_ms": wavg(un, paired),
            "max_abs_Un_ms": float(np.max(np.abs(un[paired]))),
            "flux_m3s": float(np.sum(un[paired] * a_m[paired])),
            "mean_dp_kin_obs": wavg(dp_kin_obs, paired),
            "mean_dp_kin_law": wavg(dp_kin_law, paired),
            "law_median_rel_err": float(np.median(rel_err)),
        }

    wind_all = paired & (xi >= 0.0)
    lee_all = paired & (xi < 0.0)
    wind_rim = wind_all & (tau >= 0.6)
    lee_rim = lee_all & (tau >= 0.6)
    wind_crown = wind_all & (tau < 0.6)
    lee_crown = lee_all & (tau < 0.6)

    summary = {
        "n_faces": int(len(c_m)),
        "wetted_area_m2": float(a_m[paired].sum()),
        "paired_area_fraction": float(a_m[paired].sum() / max(float(a_m.sum()), 1e-30)),
        "unpaired_faces": int((~paired).sum()),
        "master_is_inside": master_is_inside,
        "p_field": p_field,
        "u_field": u_field,
        "cx_canopy": float(dcx[paired].sum()),
        "cy_canopy": float(dcy[paired].sum()),
        "mz_canopy": float(dmz[paired].sum()),
        "mz_windward": float(dmz[wind_all].sum()),
        "mz_leeward": float(dmz[lee_all].sum()),
        "mz_windward_rim": float(dmz[wind_rim].sum()),
        "mz_leeward_rim": float(dmz[lee_rim].sum()),
        "mz_windward_crown": float(dmz[wind_crown].sum()),
        "mz_leeward_crown": float(dmz[lee_crown].sum()),
        "cp_in_mean": wavg(cp_in, paired),
        "cp_out_mean": wavg(cp_out, paired),
        "dcp_mean": wavg(dcp_oriented, paired),
        "cp_in_windward": wavg(cp_in, wind_all),
        "cp_out_windward": wavg(cp_out, wind_all),
        "dcp_windward": wavg(dcp_oriented, wind_all),
        "cp_in_leeward": wavg(cp_in, lee_all),
        "cp_out_leeward": wavg(cp_out, lee_all),
        "dcp_leeward": wavg(dcp_oriented, lee_all),
        "cp_in_windward_rim": wavg(cp_in, wind_rim),
        "cp_out_windward_rim": wavg(cp_out, wind_rim),
        "dcp_windward_rim": wavg(dcp_oriented, wind_rim),
        "cp_in_leeward_rim": wavg(cp_in, lee_rim),
        "cp_out_leeward_rim": wavg(cp_out, lee_rim),
        "dcp_leeward_rim": wavg(dcp_oriented, lee_rim),
        **flow_stats,
    }

    bands: list[dict[str, Any]] = []
    for side_name, side_mask in (("windward", xi >= 0.0), ("leeward", xi < 0.0)):
        for i, (t0, t1) in enumerate(zip(pms.TAU_EDGES[:-1], pms.TAU_EDGES[1:])):
            in_band = (tau >= t0) & (tau <= t1 if i == len(pms.TAU_EDGES) - 2 else tau < t1)
            m = paired & side_mask & in_band
            bands.append({
                "side": side_name,
                "tau_min": t0,
                "tau_max": t1,
                "faces": int(m.sum()),
                "area_m2": float(a_m[m].sum()),
                "cp_in": wavg(cp_in, m),
                "cp_out": wavg(cp_out, m),
                "dcp": wavg(dcp_oriented, m),
                "dcx": float(dcx[m].sum()),
                "dcy": float(dcy[m].sum()),
                "dmz": float(dmz[m].sum()),
            })
    return summary, bands


def read_latest_cord_coeffs(case: Path, mesh: Any, *, speed: float = pms.SPEED) -> dict[str, float]:
    """Read latest available cordDrag output in ``postProcessing/cords/``."""
    q_dyn = flow_scales(speed)["q"]
    cords_root = case / "postProcessing" / "cords"
    if not cords_root.is_dir():
        return {"cord_cx": 0.0, "cord_cy": 0.0, "cord_mz": 0.0}
    cands: list[tuple[float, Path]] = []
    for d in cords_root.iterdir():
        if not d.is_dir():
            continue
        try:
            cands.append((float(d.name), d))
        except ValueError:
            continue
    if not cands:
        return {"cord_cx": 0.0, "cord_cy": 0.0, "cord_mz": 0.0}
    cands.sort(key=lambda item: item[0])
    latest_name = cands[-1][1].name
    dummy_sp = case / "postProcessing" / "surfacePressure" / latest_name
    try:
        cord_load = read_cord_load(mesh, dummy_sp, pms.RHO)
        anchor = mesh.position[mesh.confluence[0]]
        ctot = cord_load.sum(axis=0)
        cmom = np.cross(mesh.position - anchor, cord_load).sum(axis=0)
        qs = q_dyn * pms.S0
        return {
            "cord_cx": float(ctot[2] / qs),
            "cord_cy": float(ctot[0] / qs),
            "cord_mz": float(cmom[1] / (qs * pms.D0)),
            "cord_time": latest_name,
        }
    except Exception:
        return {"cord_cx": 0.0, "cord_cy": 0.0, "cord_mz": 0.0}


def parse_surface_field_tail(case: Path, name: str, tail_iters: int = 500) -> dict[str, Any]:
    """Read tail-500 stability range from a surfaceFieldValue.dat history."""
    root = case / "postProcessing" / name
    if not root.is_dir():
        return {}
    dat_files = sorted(root.glob("*/surfaceFieldValue.dat"))
    if not dat_files:
        return {}
    ts, vals = [], []
    for ln in dat_files[-1].read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            try:
                ts.append(float(parts[0]))
                vals.append(float(parts[1]))
            except ValueError:
                continue
    if not ts:
        return {}
    t_arr = np.asarray(ts, dtype=float)
    v_arr = np.asarray(vals, dtype=float)
    mask = t_arr >= (t_arr[-1] - float(tail_iters))
    if mask.sum() < 2:
        mask = np.ones_like(t_arr, dtype=bool)
    return {
        f"{name}_last": float(v_arr[-1]),
        f"{name}_tail_mean": float(v_arr[mask].mean()),
        f"{name}_tail_range": float(v_arr[mask].max() - v_arr[mask].min()),
    }


def analyze_ddes_timeseries(
    case: Path,
    mesh: Any,
    *,
    avg_start: float,
    cord_coeffs: dict[str, float],
    prune_intermediate_vtp: bool = True,
    speed: float = pms.SPEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fast rigid-mesh extraction of Cx(t), Cy(t), mz(t), Un(t), flux(t) across all DDES snapshots."""
    fs = flow_scales(speed)
    q_dyn = fs["q"]
    kin_q = fs["kin"]
    sp_root = case / "postProcessing" / "surfacePressure"
    if not sp_root.is_dir():
        return [], {}
    snaps: list[tuple[float, Path]] = []
    for d in sp_root.iterdir():
        if not d.is_dir():
            continue
        if not ((d / "master.vtp").is_file() and (d / "slave.vtp").is_file()):
            continue
        try:
            snaps.append((float(d.name), d))
        except ValueError:
            continue
    snaps.sort(key=lambda item: item[0])
    if not snaps:
        return [], {}

    # Geometry is rigid -> compute face pairing & lever arms ONCE!
    c_m, a_m, n_m, _ = vtp.faces_of(snaps[0][1] / "master.vtp")
    c_s, _, _, _ = vtp.faces_of(snaps[0][1] / "slave.vtp")
    mate = vtp.nearest(c_m, c_s)
    back = vtp.nearest(c_s, c_m)
    dist = np.linalg.norm(c_m - c_s[mate], axis=1)
    paired = (dist <= 1e-4) & (back[mate] == np.arange(len(c_m)))

    anchor = mesh.position[mesh.confluence[0]]
    rim_pt = mesh.position[mesh.skirt].mean(axis=0)
    outward_dot = np.einsum("ij,ij->i", n_m, c_m - rim_pt)
    sign_out = 1.0 if (np.average(outward_dot[paired], weights=a_m[paired]) >= 0.0) else -1.0

    # Precompute linear weights: F_face = dcp * (a_m * q_dyn) * n_m
    qs = q_dyn * pms.S0
    qsd = qs * pms.D0
    w_cx = (a_m[paired] * q_dyn * n_m[paired, 2]) / qs
    w_cy = (a_m[paired] * q_dyn * n_m[paired, 0]) / qs
    r_m = c_m[paired] - anchor
    cross_y = r_m[:, 2] * n_m[paired, 0] - r_m[:, 0] * n_m[paired, 2]
    w_mz = (a_m[paired] * q_dyn * cross_y) / qsd
    a_paired = a_m[paired]
    n_paired = n_m[paired]
    area_tot = max(float(a_paired.sum()), 1e-30)

    c_cx = float(cord_coeffs.get("cord_cx", 0.0))
    c_cy = float(cord_coeffs.get("cord_cy", 0.0))
    c_mz = float(cord_coeffs.get("cord_mz", 0.0))

    rows: list[dict[str, Any]] = []
    for idx, (tv, d) in enumerate(snaps):
        am_d = vtp.arrays(d / "master.vtp")
        as_d = vtp.arrays(d / "slave.vtp")
        pm = np.asarray(am_d["p"], dtype=np.float64).ravel()
        ps = np.asarray(as_d["p"], dtype=np.float64).ravel()
        dcp_p = (pm[paired] - ps[mate[paired]]) / kin_q
        cx_c = float(np.dot(dcp_p, w_cx))
        cy_c = float(np.dot(dcp_p, w_cy))
        mz_c = float(np.dot(dcp_p, w_mz))
        mean_un = None
        flux = None
        if "U" in am_d:
            u_p = np.asarray(am_d["U"], dtype=np.float64)[paired]
            un = sign_out * np.einsum("ij,ij->i", u_p, n_paired)
            flux = float(np.dot(un, a_paired))
            mean_un = flux / area_tot
        rows.append({
            "t": tv,
            "cx_canopy": cx_c,
            "cy_canopy": cy_c,
            "mz_canopy": mz_c,
            "cx_total": cx_c + c_cx,
            "cy_total": cy_c + c_cy,
            "mz_total": mz_c + c_mz,
            "mean_Un_ms": mean_un,
            "flux_m3s": flux,
        })
        if prune_intermediate_vtp and idx < len(snaps) - 1:
            shutil.rmtree(d, ignore_errors=True)

    # Windowed statistics over t >= avg_start
    win = [r for r in rows if r["t"] >= avg_start - 1e-9]
    if len(win) < 2:
        win = rows[len(rows) // 2 :] if rows else []

    t_w = np.asarray([r["t"] for r in win], dtype=float)
    cx_w = np.asarray([r["cx_total"] for r in win], dtype=float)
    cy_w = np.asarray([r["cy_total"] for r in win], dtype=float)
    mz_w = np.asarray([r["mz_total"] for r in win], dtype=float)
    un_w = np.asarray([r["mean_Un_ms"] for r in win if r["mean_Un_ms"] is not None], dtype=float)
    fl_w = np.asarray([r["flux_m3s"] for r in win if r["flux_m3s"] is not None], dtype=float)

    # Dominant frequency / Strouhal number from evenly interpolated mz(t)
    dom_freq = None
    dom_sh = None
    if len(t_w) >= 8 and (t_w[-1] - t_w[0]) > 0.1:
        dt_u = float(np.median(np.diff(t_w)))
        if dt_u > 0:
            t_grid = np.arange(t_w[0], t_w[-1], dt_u)
            if len(t_grid) >= 8:
                sig = np.interp(t_grid, t_w, mz_w)
                sig = sig - sig.mean()
                spec = np.abs(np.fft.rfft(sig))
                freqs = np.fft.rfftfreq(len(sig), d=dt_u)
                if len(freqs) > 1:
                    peak_i = int(np.argmax(spec[1:]) + 1)
                    dom_freq = float(freqs[peak_i])
                    dom_sh = float(dom_freq * pms.D0 / fs["speed"])

    # Max Courant number from log.pimpleFoam.ddes
    max_co = None
    ddes_log = case / "log.pimpleFoam.ddes"
    if ddes_log.is_file():
        cos = [float(x) for x in re.findall(r"Courant Number mean:\s*\S+\s+max:\s*([0-9.eE+-]+)", ddes_log.read_text(encoding="utf-8", errors="replace"))]
        if cos:
            max_co = float(max(cos))

    report = {
        "n_snapshots_total": len(rows),
        "n_snapshots_window": len(win),
        "avg_start_s": float(avg_start),
        "t_end_s": float(rows[-1]["t"]) if rows else 0.0,
        "max_logged_Courant": max_co,
        "dominant_freq_hz": dom_freq,
        "dominant_strouhal": dom_sh,
        "totals": {
            "urans_cx_total": float(cx_w.mean()) if len(cx_w) else None,
            "urans_cx_std": float(cx_w.std()) if len(cx_w) else None,
            "urans_cy_total": float(cy_w.mean()) if len(cy_w) else None,
            "urans_mz_total": float(mz_w.mean()) if len(mz_w) else None,
            "urans_mz_std": float(mz_w.std()) if len(mz_w) else None,
            "urans_mz_min": float(mz_w.min()) if len(mz_w) else None,
            "urans_mz_max": float(mz_w.max()) if len(mz_w) else None,
            "urans_mean_Un_ms": float(un_w.mean()) if len(un_w) else None,
            "urans_flux_m3s": float(fl_w.mean()) if len(fl_w) else None,
            **cord_coeffs,
        },
    }
    return rows, report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Native OpenFOAM coupled cyclic porousBafflePressure driver")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--angle", type=float, required=True)
    ap.add_argument("--fabric", required=True, help="D_fab,Cw Rysev fabric pair")
    ap.add_argument("--mode", choices=("rans", "ddes"), default="rans")
    ap.add_argument("--speed", type=float, default=pms.SPEED, help="Freestream velocity [m/s]")
    ap.add_argument("--ras-model", choices=("kOmegaSST", "realizableKE"), default="kOmegaSST")
    ap.add_argument("--mesh", type=float, default=1.25)
    ap.add_argument("--wake", type=float, default=0.0)
    ap.add_argument("--iters", type=int, default=2400, help="Steady RANS iterations (or DDES warm-up iters)")
    ap.add_argument("--eq-relax", type=float, default=0.5)
    ap.add_argument("--jump-relax", type=float, default=0.02, help="fixedJumpFvPatchField relax in 0/p")
    ap.add_argument("--ramp-iters", type=int, default=0, help="Optional Function1 table log-ramp iterations for stiff low-CFM fabrics")
    ap.add_argument("--non-ortho", type=int, default=2)
    ap.add_argument("--ddes-duration", type=float, default=2.0)
    ap.add_argument("--ddes-avg-start", type=float, default=1.0)
    ap.add_argument("--ddes-sample-interval", type=float, default=0.01)
    ap.add_argument("--ddes-max-co", type=float, default=0.25)
    ap.add_argument("--ddes-max-dt", type=float, default=0.001)
    ap.add_argument("--ddes-outer", type=int, default=2)
    ap.add_argument("--ddes-non-ortho", type=int, default=1)
    ap.add_argument("--cores", type=int, default=int(os.environ.get("SLURM_NTASKS", "4")))
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def run_porous_baffle(args: argparse.Namespace) -> dict[str, Any]:
    work_dir = Path(args.work_dir).resolve()
    case_dir = work_dir / "case"
    out_dir = work_dir / "out"
    case_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    parts = [float(x) for x in args.fabric.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected --fabric=D,Cw, got {args.fabric!r}")
    if args.mode == "ddes" and args.ras_model != "kOmegaSST":
        raise ValueError(f"DDES mode requires --ras-model=kOmegaSST for warm-up, got {args.ras_model!r}")
    if args.mode == "ddes" and int(args.ramp_iters) > 0:
        raise ValueError("--ramp-iters is only supported for steady RANS (DDES resets time to t=0..T)")
    if int(args.ramp_iters) < 0 or (int(args.ramp_iters) > 0 and int(args.ramp_iters) >= int(args.iters)):
        raise ValueError(f"--ramp-iters ({args.ramp_iters}) must be 0 or < --iters ({args.iters})")
    D_fab, Cw = parts
    D_of, I_of, length = rysev_to_porous_baffle_coeffs(D_fab, Cw)

    mesh = closed_circular(pms.D0, pms.D0, gores=GORES, rings=RINGS, line_stride=STRIDE, shear_ratio=SHEAR)
    seed_pos = np.load(Path(args.seed).resolve(), allow_pickle=False)
    if seed_pos.shape != mesh.position.shape:
        raise ValueError(f"Seed shape {seed_pos.shape} != expected {mesh.position.shape}")
    pos = umf.set_attitude(seed_pos, float(args.angle), mesh.confluence[0])
    mesh.position = pos
    geometry_quality(mesh)
    np.save(out_dir / "input_shape.npy", pos)

    write_case_dicts(
        case_dir,
        mesh,
        cores=args.cores,
        mesh_factor=args.mesh,
        iters=args.iters,
        eq_relax=args.eq_relax,
        non_ortho=args.non_ortho,
        D_of=D_of,
        I_of=I_of,
        length=length,
        jump_relax=args.jump_relax,
        wake_d0=args.wake,
        stl_subdivide=2 if args.dry_run else 12,
        speed=args.speed,
        ras_model=args.ras_model,
        ramp_iters=args.ramp_iters,
    )

    if args.dry_run:
        summary = {
            "status": "dry_run",
            "rc": 0,
            "mode": args.mode,
            "ras_model": args.ras_model,
            "speed_ms": float(args.speed),
            "angle_deg": float(args.angle),
            "D_fab": D_fab,
            "Cw": Cw,
            "D_of": D_of,
            "I_of": I_of,
            "length": length,
            "jump_relax": float(args.jump_relax),
            "eq_relax": float(args.eq_relax),
            "ramp_iters": int(args.ramp_iters),
            "mesh_factor": float(args.mesh),
            "wake_d0": float(args.wake),
            "iters": int(args.iters),
            "cores": int(args.cores),
        }
        pms.atomic_write_json(out_dir / "porous_baffle_summary.json", summary)
        print(f"[DRY-RUN] Prepared porousBafflePressure ({args.mode}) case in {case_dir}", flush=True)
        return summary

    term_flag = {"triggered": False}

    def _handle_term(signum: int, _frame: Any) -> None:
        print(f"[PB SIGNAL] Caught signal {signum}; stopping cleanly...", flush=True)
        term_flag["triggered"] = True

    signal.signal(signal.SIGTERM, _handle_term)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, _handle_term)

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    t0 = time.monotonic()
    print(
        f"[PB START] mode={args.mode} ras={args.ras_model} V={args.speed:g}m/s alpha={args.angle:g} deg | "
        f"D_fab={D_fab:g} Cw={Cw:g} -> D_OF={D_of:.6g} I_OF={I_of:.6g} jump_relax={args.jump_relax:g} "
        f"eq_relax={args.eq_relax:g} mesh={args.mesh:g} wake={args.wake:g} iters={args.iters}",
        flush=True,
    )

    rc_rans = umf._run_bash(
        build_rans_script(args.cores, args.iters, prepare_ddes_start=(args.mode == "ddes")),
        cwd=case_dir,
        env=env,
        log_path=work_dir / "rans.log",
        term_flag=term_flag,
    )
    qm = umf.parse_checkmesh_quality(case_dir / "log.checkMesh")
    if rc_rans != 0 or term_flag["triggered"]:
        summary = {
            "status": "timeout_sigterm" if term_flag["triggered"] else "failed",
            "rc": int(rc_rans),
            "mode": args.mode,
            "ras_model": args.ras_model,
            "speed_ms": float(args.speed),
            "angle_deg": float(args.angle),
            "D_fab": D_fab,
            "Cw": Cw,
            "D_of": D_of,
            "I_of": I_of,
            "jump_relax": float(args.jump_relax),
            "checkmesh": qm,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        pms.atomic_write_json(out_dir / "porous_baffle_summary.json", summary)
        return summary

    if args.mode == "rans":
        sp_root = case_dir / "postProcessing" / "surfacePressure"
        tdirs = sorted(
            [d for d in sp_root.iterdir() if d.is_dir() and (d / "master.vtp").is_file()],
            key=lambda p: float(p.name),
        )
        if not tdirs:
            raise RuntimeError(f"Missing surfacePressure VTP in {sp_root}")
        vtp_dir = tdirs[-1]
        zsum, zbands = analyze_baffle_vtp(
            mesh, vtp_dir, angle_deg=args.angle, D_fab=D_fab, Cw=Cw, speed=args.speed
        )
        cords = read_latest_cord_coeffs(case_dir, mesh, speed=args.speed)
        flux_tail = parse_surface_field_tail(case_dir, "canopyFlux")
        pm_tail = parse_surface_field_tail(case_dir, "pMaster")
        ps_tail = parse_surface_field_tail(case_dir, "pSlave")

        cx_total = zsum["cx_canopy"] + cords["cord_cx"]
        cy_total = zsum["cy_canopy"] + cords["cord_cy"]
        mz_total = zsum["mz_canopy"] + cords["cord_mz"]

        pms.atomic_write_json(out_dir / "porosity_zones.json", {"summary": zsum, "bands": zbands})
        with (out_dir / "porosity_zones.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(zbands[0].keys()))
            w.writeheader()
            w.writerows(zbands)

        summary = {
            "status": "ok",
            "rc": 0,
            "mode": "rans",
            "ras_model": args.ras_model,
            "speed_ms": float(args.speed),
            "angle_deg": float(args.angle),
            "D_fab": D_fab,
            "Cw": Cw,
            "D_of": D_of,
            "I_of": I_of,
            "length": length,
            "jump_relax": float(args.jump_relax),
            "eq_relax": float(args.eq_relax),
            "ramp_iters": int(args.ramp_iters),
            "iters": int(args.iters),
            "cells": qm.get("cells"),
            "checkmesh": qm,
            "cx_total": cx_total,
            "cy_total": cy_total,
            "mz_total": mz_total,
            "cx_canopy": zsum["cx_canopy"],
            "cy_canopy": zsum["cy_canopy"],
            "mz_canopy": zsum["mz_canopy"],
            **cords,
            "mean_Un_ms": zsum.get("mean_Un_ms"),
            "flux_m3s": zsum.get("flux_m3s"),
            "law_median_rel_err": zsum.get("law_median_rel_err"),
            "mz_windward": zsum.get("mz_windward"),
            "mz_leeward": zsum.get("mz_leeward"),
            "mz_windward_rim": zsum.get("mz_windward_rim"),
            "cp_out_windward_rim": zsum.get("cp_out_windward_rim"),
            "dcp_windward_rim": zsum.get("dcp_windward_rim"),
            "dcp_mean": zsum.get("dcp_mean"),
            **flux_tail,
            **pm_tail,
            **ps_tail,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        pms.atomic_write_json(out_dir / "porous_baffle_summary.json", summary)
        _un_s = f"{zsum['mean_Un_ms']:.3f}" if zsum.get("mean_Un_ms") is not None else "-"
        _fl_s = f"{zsum['flux_m3s']:.2f}" if zsum.get("flux_m3s") is not None else "-"
        _le_s = f"{zsum['law_median_rel_err']:.3f}" if zsum.get("law_median_rel_err") is not None else "-"
        print(
            f"[PB RANS OK] Cx={cx_total:.4f} Cy={cy_total:+.4f} mz={mz_total:+.4f} "
            f"Un={_un_s}m/s flux={_fl_s}m3/s lawErr={_le_s} ({summary['elapsed_s']:.1f}s)",
            flush=True,
        )
        return summary

    # DDES Phase 1: switch to kOmegaSSTDDES and integrate
    switch_case_to_ddes(
        case_dir,
        duration=args.ddes_duration,
        avg_start=args.ddes_avg_start,
        sample_interval=args.ddes_sample_interval,
        max_co=args.ddes_max_co,
        max_dt=args.ddes_max_dt,
        outer=args.ddes_outer,
        non_ortho=args.ddes_non_ortho,
    )
    rc_ddes = umf._run_bash(
        build_ddes_script(args.cores),
        cwd=case_dir,
        env=env,
        log_path=work_dir / "ddes.log",
        term_flag=term_flag,
    )
    if rc_ddes != 0 or term_flag["triggered"]:
        summary = {
            "status": "timeout_sigterm" if term_flag["triggered"] else "failed",
            "rc": int(rc_ddes),
            "mode": "ddes",
            "ras_model": args.ras_model,
            "speed_ms": float(args.speed),
            "angle_deg": float(args.angle),
            "D_fab": D_fab,
            "Cw": Cw,
            "D_of": D_of,
            "I_of": I_of,
            "jump_relax": float(args.jump_relax),
            "checkmesh": qm,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        pms.atomic_write_json(out_dir / "porous_baffle_summary.json", summary)
        return summary

    cords = read_latest_cord_coeffs(case_dir, mesh, speed=args.speed)
    ts_rows, drep = analyze_ddes_timeseries(
        case_dir,
        mesh,
        avg_start=args.ddes_avg_start,
        cord_coeffs=cords,
        prune_intermediate_vtp=True,
        speed=args.speed,
    )
    if ts_rows:
        with (out_dir / "ddes_timeseries.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ts_rows[0].keys()))
            w.writeheader()
            w.writerows(ts_rows)

    # Zonal breakdown from time-averaged pMean / UMean on surfacePressureMean
    zsum: dict[str, Any] = {}
    spm_root = case_dir / "postProcessing" / "surfacePressureMean"
    if spm_root.is_dir():
        mdirs = sorted(
            [d for d in spm_root.iterdir() if d.is_dir() and (d / "master.vtp").is_file()],
            key=lambda p: float(p.name),
        )
        if mdirs:
            avail = vtp.arrays(mdirs[-1] / "master.vtp")
            pf = "pMean" if "pMean" in avail else "p"
            uf = "UMean" if "UMean" in avail else "U"
            zsum, zbands = analyze_baffle_vtp(
                mesh, mdirs[-1], angle_deg=args.angle, D_fab=D_fab, Cw=Cw,
                p_field=pf, u_field=uf, speed=args.speed,
            )
            pms.atomic_write_json(out_dir / "porosity_zones.json", {"summary": zsum, "bands": zbands})
            with (out_dir / "porosity_zones.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(zbands[0].keys()))
                w.writeheader()
                w.writerows(zbands)

    pms.atomic_write_json(out_dir / "ddes_report.json", drep)
    dtot = drep.get("totals", {})
    cx_mean = (
        zsum["cx_canopy"] + cords["cord_cx"]
        if "cx_canopy" in zsum
        else dtot.get("urans_cx_total")
    )
    cy_mean = (
        zsum["cy_canopy"] + cords["cord_cy"]
        if "cy_canopy" in zsum
        else dtot.get("urans_cy_total")
    )
    mz_mean = (
        zsum["mz_canopy"] + cords["cord_mz"]
        if "mz_canopy" in zsum
        else dtot.get("urans_mz_total")
    )
    summary = {
        "status": "ok",
        "rc": 0,
        "mode": "ddes",
        "ras_model": args.ras_model,
        "speed_ms": float(args.speed),
        "angle_deg": float(args.angle),
        "D_fab": D_fab,
        "Cw": Cw,
        "D_of": D_of,
        "I_of": I_of,
        "length": length,
        "jump_relax": float(args.jump_relax),
        "cells": qm.get("cells"),
        "checkmesh": qm,
        "cx_total": cx_mean,
        "cy_total": cy_mean,
        "mz_total": mz_mean,
        "ddes_cx_total": dtot.get("urans_cx_total"),
        "ddes_cx_std": dtot.get("urans_cx_std"),
        "ddes_mz_total": dtot.get("urans_mz_total"),
        "ddes_mz_std": dtot.get("urans_mz_std"),
        "ddes_freq_hz": drep.get("dominant_freq_hz"),
        "ddes_strouhal": drep.get("dominant_strouhal"),
        "ddes_max_courant": drep.get("max_logged_Courant"),
        **cords,
        "mean_Un_ms": zsum.get("mean_Un_ms", dtot.get("urans_mean_Un_ms")),
        "flux_m3s": zsum.get("flux_m3s", dtot.get("urans_flux_m3s")),
        "law_median_rel_err": zsum.get("law_median_rel_err"),
        "mz_windward": zsum.get("mz_windward"),
        "mz_leeward": zsum.get("mz_leeward"),
        "mz_windward_rim": zsum.get("mz_windward_rim"),
        "cp_out_windward_rim": zsum.get("cp_out_windward_rim"),
        "dcp_windward_rim": zsum.get("dcp_windward_rim"),
        "dcp_mean": zsum.get("dcp_mean"),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    pms.atomic_write_json(out_dir / "porous_baffle_summary.json", summary)
    _cx_s = f"{cx_mean:.4f}" if cx_mean is not None else "-"
    _mz_s = f"{mz_mean:+.4f}" if mz_mean is not None else "-"
    _ts_mz = f"{dtot['urans_mz_total']:+.4f}" if dtot.get("urans_mz_total") is not None else "-"
    _ts_sd = f"{dtot['urans_mz_std']:.4f}" if dtot.get("urans_mz_std") is not None else "-"
    print(
        f"[PB DDES OK] Cx={_cx_s} mz={_mz_s} (ts={_ts_mz} +/- {_ts_sd}, "
        f"f={drep.get('dominant_freq_hz')} Hz) ({summary['elapsed_s']:.1f}s)",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_porous_baffle(args)
    return int(summary.get("rc", 0))


if __name__ == "__main__":
    raise SystemExit(main())
