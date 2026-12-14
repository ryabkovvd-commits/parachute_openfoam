"""Additive cs.py patch module for canopy structural permeability masks and rig sting.

Use via ``--patch=nos6,cords,validation_flags,canopy_features`` without modifying core
``coupled.py``, ``cs.py``, ``fabricU.txt``, or ``validation_flags.py``.

Supported CLI flags:
- ``--ribs-mm=W``        24 impermeable radial reinforcement tapes along the 24 suspension-line
                         meridians (width W in mm, sub-cell area-fraction weighted).
- ``--rim-band-mm=W``    impermeable hem/reinforcement band along the canopy skirt edge (W in mm,
                         following the 24-gore festooned skirt contour).
- ``--rim-tau-min=T``    impermeable band for axial coordinate tau >= T in (0, 1) (optional).
- ``--pole-ring-mm=D``   impermeable circular metal pole ring of diameter D in mm at the apex.
- ``--sting-mm=D``       rigid wind-tunnel longitudinal support tube of diameter D in mm along
                         the canopy axis (split cleanly around the canopy pole membrane so
                         canopy/canopy_slave baffle pairing remains 100% bijective; starts at
                         s = 0.25 m downstream of confluence so all 24 cords stay in the fluid).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

SUPPORTED_FLAGS = (
    "--ribs-mm",
    "--rim-band-mm",
    "--rim-tau-min",
    "--pole-ring-mm",
    "--sting-mm",
)

STING_S_START_M = 0.25          # Downstream of confluence (cord cone r ~ 82 mm >> 27.5 mm)
STING_POLE_GAP_M = 0.045        # Half-gap on each side of canopy pole to avoid baffle cut
STING_WAKE_EXT_M = 1.50         # Downstream wake extension behind pole
STING_SEGMENTS = 36


def parse_nonneg_float(raw: str, flag_name: str, *, hi: float) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"canopy_features: {flag_name} must be a number, got {raw!r}") from exc
    if not math.isfinite(value) or not (0.0 <= value <= hi):
        raise ValueError(f"canopy_features: {flag_name} must satisfy 0 <= val <= {hi:g}, got {raw!r}")
    return value


def compute_canopy_frame(pos: np.ndarray, *, gores: int = 96, rings: int = 12, line_stride: int = 4) -> dict[str, Any]:
    """Compute canopy axis frame, pole/rim axial coordinates, and 24-rib azimuth reference."""
    n_ring_nodes = gores * (rings + 1)
    if pos.shape[0] < n_ring_nodes + 2 or pos.shape[1] != 3:
        raise ValueError(f"Unexpected canopy position shape {pos.shape} for gores={gores}, rings={rings}")

    conf = pos[n_ring_nodes].astype(float)
    pole = pos[n_ring_nodes + 1].astype(float)
    canopy_pts = pos[:n_ring_nodes].astype(float)

    axis_raw = (canopy_pts - conf).mean(axis=0)
    anorm = float(np.linalg.norm(axis_raw))
    if anorm <= 1e-12:
        raise ValueError("Degenerate canopy axis")
    e_axis = axis_raw / anorm

    # Orthonormal transverse basis (e_u in symmetry plane, e_v along +y)
    ref = np.array([0.0, 1.0, 0.0], dtype=float)
    if abs(float(np.dot(e_axis, ref))) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=float)
    e_u = np.cross(ref, e_axis)
    e_u = e_u / float(np.linalg.norm(e_u))
    e_v = np.cross(e_axis, e_u)
    e_v = e_v / float(np.linalg.norm(e_v))

    s_pole = float(np.dot(pole - conf, e_axis))
    rim_pts = pos[rings * gores : (rings + 1) * gores].astype(float) - conf
    s_rim_all = rim_pts @ e_axis
    line_idx = np.arange(0, gores, line_stride)
    lobe_idx = np.arange(line_stride // 2, gores, line_stride)
    s_rim_line = float(np.mean(s_rim_all[line_idx]))
    s_rim_lobe = float(np.mean(s_rim_all[lobe_idx]))
    s_rim_mean = float(np.mean(s_rim_all))

    # Mean azimuth offset phi0 (mod 2*pi/n_ribs) of the 24 line-attachment meridians
    n_ribs = gores // line_stride
    sector = 2.0 * math.pi / n_ribs
    u_lr = rim_pts[line_idx] @ e_u
    v_lr = rim_pts[line_idx] @ e_v
    phis = np.arctan2(v_lr, u_lr)
    # Circular mean of n_ribs * phi to extract phase offset modulo sector
    ang_sum = np.exp(1j * n_ribs * phis).mean()
    phi0 = float(np.angle(ang_sum) / n_ribs)

    return {
        "conf": conf.tolist(),
        "pole": pole.tolist(),
        "e_axis": e_axis.tolist(),
        "e_u": e_u.tolist(),
        "e_v": e_v.tolist(),
        "s_pole": s_pole,
        "s_rim_line": s_rim_line,
        "s_rim_lobe": s_rim_lobe,
        "s_rim_mean": s_rim_mean,
        "n_ribs": int(n_ribs),
        "phi0": phi0,
    }


def _cylinder_triangles(
    p0: np.ndarray,
    e_axis: np.ndarray,
    e_u: np.ndarray,
    e_v: np.ndarray,
    s0: float,
    s1: float,
    radius: float,
    n_seg: int = STING_SEGMENTS,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return outward-oriented closed-cylinder triangles (normal, v0, v1, v2)."""
    if s1 <= s0 or radius <= 0.0:
        return []
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    c0 = p0 + s0 * e_axis
    c1 = p0 + s1 * e_axis
    ring0 = [c0 + radius * (math.cos(a) * e_u + math.sin(a) * e_v) for a in angles]
    ring1 = [c1 + radius * (math.cos(a) * e_u + math.sin(a) * e_v) for a in angles]

    tris: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def add_tri(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
        n = np.cross(b - a, c - a)
        nn = float(np.linalg.norm(n))
        if nn > 1e-18:
            tris.append((n / nn, a, b, c))

    for i in range(n_seg):
        j = (i + 1) % n_seg
        # Side wall outward: (ring0[i], ring0[j], ring1[j]) and (ring0[i], ring1[j], ring1[i])
        add_tri(ring0[i], ring0[j], ring1[j])
        add_tri(ring0[i], ring1[j], ring1[i])
        # Cap at s0 (normal -e_axis)
        add_tri(c0, ring0[j], ring0[i])
        # Cap at s1 (normal +e_axis)
        add_tri(c1, ring1[i], ring1[j])
    return tris


def write_sting_stl(
    path: Path,
    frame: dict[str, Any],
    *,
    diameter_m: float,
    s_start: float = STING_S_START_M,
    pole_gap: float = STING_POLE_GAP_M,
    wake_ext: float = STING_WAKE_EXT_M,
) -> dict[str, Any]:
    """Write closed ASCII STL of Nosarev's longitudinal support tube (front + wake segments).

    The front segment runs from s_start (downstream of confluence so suspension cords remain
    strictly in the fluid) up to s_pole - pole_gap; the rear segment continues from
    s_pole + pole_gap to s_pole + wake_ext. Combined with the pole ring mask on the canopy
    apex, this faithfully models the through-pole rigid support tube with zero risk of
    creating unpaired canopy/canopy_slave baffle faces during snappyHexMesh snapping.
    """
    p0 = np.asarray(frame["conf"], dtype=float)
    e_axis = np.asarray(frame["e_axis"], dtype=float)
    e_u = np.asarray(frame["e_u"], dtype=float)
    e_v = np.asarray(frame["e_v"], dtype=float)
    s_pole = float(frame["s_pole"])
    rad = 0.5 * float(diameter_m)

    f_end = s_pole - float(pole_gap)
    r_start = s_pole + float(pole_gap)
    r_end = s_pole + float(wake_ext)

    tris = _cylinder_triangles(p0, e_axis, e_u, e_v, s_start, f_end, rad)
    tris.extend(_cylinder_triangles(p0, e_axis, e_u, e_v, r_start, r_end, rad))

    lines = ["solid sting"]
    for n, a, b, c in tris:
        lines.append(f"  facet normal {n[0]:.8e} {n[1]:.8e} {n[2]:.8e}")
        lines.append("    outer loop")
        lines.append(f"      vertex {a[0]:.8e} {a[1]:.8e} {a[2]:.8e}")
        lines.append(f"      vertex {b[0]:.8e} {b[1]:.8e} {b[2]:.8e}")
        lines.append(f"      vertex {c[0]:.8e} {c[1]:.8e} {c[2]:.8e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid sting\n")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return {
        "diameter_mm": round(diameter_m * 1000.0, 2),
        "s_front": [round(s_start, 4), round(f_end, 4)],
        "s_rear": [round(r_start, 4), round(r_end, 4)],
        "triangles": len(tris),
    }


def _build_mask_cpp_snippet(
    *,
    frame: dict[str, Any],
    ribs_m: float,
    rim_band_m: float,
    rim_tau_min: float | None,
    pole_ring_m: float,
) -> str:
    """Build C++ code computing per-face sub-cell openFrac[i] in [0, 1] inside fabricU."""
    c = frame["conf"]
    ea = frame["e_axis"]
    eu = frame["e_u"]
    ev = frame["e_v"]
    s_pole = float(frame["s_pole"])
    s_line = float(frame["s_rim_line"])
    s_lobe = float(frame["s_rim_lobe"])
    s_mean = float(frame["s_rim_mean"])
    n_ribs = int(frame["n_ribs"])
    phi0 = float(frame["phi0"])
    tau_cut = float(rim_tau_min) if rim_tau_min is not None else 2.0

    return f"""
static scalarField openFrac;
static scalar localBlockedArea = 0.0;
static scalar localTotalArea = 0.0;
static label localFullBlocked = 0;
static bool openFracLogged = false;
if (openFrac.size() != me.size())
{{
    openFrac.setSize(me.size(), 1.0);
    localBlockedArea = 0.0;
    localTotalArea = 0.0;
    localFullBlocked = 0;
    const vector orig({c[0]:.10e}, {c[1]:.10e}, {c[2]:.10e});
    const vector eAxis({ea[0]:.10e}, {ea[1]:.10e}, {ea[2]:.10e});
    const vector eU({eu[0]:.10e}, {eu[1]:.10e}, {eu[2]:.10e});
    const vector eV({ev[0]:.10e}, {ev[1]:.10e}, {ev[2]:.10e});
    const scalar sPole = {s_pole:.10e};
    const scalar sLine = {s_line:.10e};
    const scalar sLobe = {s_lobe:.10e};
    const scalar sMean = {s_mean:.10e};
    const scalar sSpan = max(sPole - sMean, 1e-6);
    const label nRibs = {n_ribs};
    const scalar sector = 2.0*3.14159265358979323846/scalar(nRibs);
    const scalar phi0 = {phi0:.10e};
    const scalar halfRib = {0.5 * ribs_m:.10e};
    const scalar rimBand = {rim_band_m:.10e};
    const scalar rimTauCut = {tau_cut:.10e};
    const scalar ringRad = {0.5 * pole_ring_m:.10e};

    const vectorField& cf = me.Cf();
    const scalarField& magSf = me.magSf();

    forAll(cf, i)
    {{
        const scalar area = magSf[i];
        const scalar h = max(Foam::sqrt(area), 1e-6);
        const vector rel = cf[i] - orig;
        const scalar s = (rel & eAxis);
        const scalar u = (rel & eU);
        const scalar v = (rel & eV);
        const scalar r = Foam::sqrt(u*u + v*v);
        scalar open = 1.0;

        // 1. 24 impermeable radial reinforcement ribs along suspension-line meridians
        if (halfRib > 0.0)
        {{
            if (r*sector <= 2.0*halfRib)
            {{
                open = 0.0;
            }}
            else
            {{
                const scalar phi = Foam::atan2(v, u);
                scalar dphi = phi - phi0;
                while (dphi < 0.0) dphi += sector;
                while (dphi >= sector) dphi -= sector;
                if (dphi > 0.5*sector) dphi = sector - dphi;
                const scalar dRib = r*dphi;
                const scalar lo = max(dRib - 0.5*h, -halfRib);
                const scalar hi = min(dRib + 0.5*h,  halfRib);
                const scalar fracBlock = max(0.0, min(1.0, (hi - lo)/h));
                open *= (1.0 - fracBlock);
            }}
        }}

        // 2. Impermeable hem / reinforcement band along the festooned skirt edge
        if (rimBand > 0.0)
        {{
            const scalar phi = Foam::atan2(v, u);
            const scalar sn = Foam::sin(0.5*scalar(nRibs)*(phi - phi0));
            const scalar sEdge = sLine + (sLobe - sLine)*sn*sn;
            const scalar sCut = sEdge + rimBand;
            const scalar fracBlock = max(0.0, min(1.0, (sCut - (s - 0.5*h))/h));
            open *= (1.0 - fracBlock);
        }}

        // 3. Optional axial-tau impermeable band near skirt (tau >= rimTauCut)
        if (rimTauCut < 1.5)
        {{
            const scalar tau = (sPole - s)/sSpan;
            const scalar dTau = 0.5*h/sSpan;
            const scalar fracBlock = max(0.0, min(1.0, ((tau + dTau) - rimTauCut)/(2.0*dTau)));
            open *= (1.0 - fracBlock);
        }}

        // 4. Impermeable metal pole ring at canopy apex (r <= ringRad)
        if (ringRad > 0.0)
        {{
            const scalar fracBlock = max(0.0, min(1.0, (ringRad - (r - 0.5*h))/h));
            open *= (1.0 - fracBlock);
        }}

        if (open < 1e-3) {{ open = 0.0; ++localFullBlocked; }}
        openFrac[i] = open;
        localBlockedArea += (1.0 - open)*area;
        localTotalArea += area;
    }}
}}
if (master && !openFracLogged)
{{
    openFracLogged = true;
    const scalar totBlocked = returnReduce(localBlockedArea, sumOp<scalar>());
    const scalar totArea = returnReduce(localTotalArea, sumOp<scalar>());
    const label totFull = returnReduce(localFullBlocked, sumOp<label>());
    Info<< "canopyFeatures: blockedArea " << totBlocked
        << " / totalArea " << totArea
        << " (" << (100.0*totBlocked/max(totArea, VSMALL)) << "%)"
        << " fullyBlockedFaces " << totFull << endl;
}}
"""


def inject_mask_into_fabric_u(
    fabric_u_text: str,
    *,
    frame: dict[str, Any],
    ribs_m: float,
    rim_band_m: float,
    rim_tau_min: float | None,
    pole_ring_m: float,
) -> str:
    """Inject spatial openFrac[i] mask into the generated codedFixedValue block (both patches)."""
    if ribs_m <= 0.0 and rim_band_m <= 0.0 and rim_tau_min is None and pole_ring_m <= 0.0:
        return fabric_u_text

    mask_cpp = _build_mask_cpp_snippet(
        frame=frame,
        ribs_m=ribs_m,
        rim_band_m=rim_band_m,
        rim_tau_min=rim_tau_min,
        pole_ring_m=pole_ring_m,
    )

    anchor_init = "static scalarField Un;\n"
    if fabric_u_text.count(anchor_init) != 2:
        raise RuntimeError(
            f"canopy_features: expected 2 occurrences of {anchor_init!r} in fabric_u, "
            f"got {fabric_u_text.count(anchor_init)}"
        )
    out = fabric_u_text.replace(anchor_init, mask_cpp + "\n" + anchor_init)

    anchor_update = "        Un[i] += lambda*(target - Un[i]);\n"
    if out.count(anchor_update) != 2:
        raise RuntimeError(
            f"canopy_features: expected 2 occurrences of {anchor_update!r} in fabric_u, "
            f"got {out.count(anchor_update)}"
        )
    out = out.replace(
        anchor_update,
        "        target *= openFrac[i];\n"
        "        Un[i] = (openFrac[i] <= 0.0) ? 0.0 : (Un[i] + lambda*(target - Un[i]));\n",
    )
    return out


if __name__ == "__main__":
    # Executed inside cs.py's namespace via exec(..., "canopy_features.py", "exec").
    _ribs_mm = parse_nonneg_float(FLAG["--ribs-mm"], "--ribs-mm", hi=200.0) if "--ribs-mm" in FLAG else 0.0  # noqa: F821
    _rim_mm = parse_nonneg_float(FLAG["--rim-band-mm"], "--rim-band-mm", hi=600.0) if "--rim-band-mm" in FLAG else 0.0  # noqa: F821
    _rim_tau = parse_nonneg_float(FLAG["--rim-tau-min"], "--rim-tau-min", hi=0.999) if "--rim-tau-min" in FLAG else None  # noqa: F821
    _ring_mm = parse_nonneg_float(FLAG["--pole-ring-mm"], "--pole-ring-mm", hi=600.0) if "--pole-ring-mm" in FLAG else 0.0  # noqa: F821
    _sting_mm = parse_nonneg_float(FLAG["--sting-mm"], "--sting-mm", hi=300.0) if "--sting-mm" in FLAG else 0.0  # noqa: F821

    _has_mask = (_ribs_mm > 0.0) or (_rim_mm > 0.0) or (_rim_tau is not None) or (_ring_mm > 0.0)
    _has_sting = _sting_mm > 0.0

    if _has_mask and not FABRIC:  # noqa: F821
        sys.exit("canopy_features: permeability mask flags require --fabric=D,CW")  # noqa: F821

    if _has_mask or _has_sting:
        # Resolve seed path from positional argv[6] (same convention as coupled.py)
        _pos_args = [a for a in sys.argv[1:] if not a.startswith("--")]  # noqa: F821
        if len(_pos_args) < 6:
            sys.exit("canopy_features: requires explicit seed .npy path as 6th positional argument")  # noqa: F821
        _seed_file = Path(_pos_args[5]).resolve()
        if not _seed_file.is_file():
            sys.exit(f"canopy_features: seed file not found: {_seed_file}")  # noqa: F821
        _seed_pos = np.load(_seed_file, allow_pickle=False)
        _gores = int(FLAG.get("--полотнищ", "96"))  # noqa: F821
        _stride = int(FLAG.get("--шаг", "4"))  # noqa: F821
        _frame = compute_canopy_frame(_seed_pos, gores=_gores, rings=12, line_stride=_stride)

        if _has_mask:
            _orig_fabric_u = fabric_u  # noqa: F821

            def fabric_u():  # noqa: F811
                return inject_mask_into_fabric_u(
                    _orig_fabric_u(),
                    frame=_frame,
                    ribs_m=_ribs_mm * 1e-3,
                    rim_band_m=_rim_mm * 1e-3,
                    rim_tau_min=_rim_tau,
                    pole_ring_m=_ring_mm * 1e-3,
                )

            _parts_desc = []
            if _ribs_mm > 0.0:
                _parts_desc.append(f"24 ленты {_ribs_mm:g} мм")
            if _rim_mm > 0.0:
                _parts_desc.append(f"кромка {_rim_mm:g} мм")
            if _rim_tau is not None:
                _parts_desc.append(f"пояс tau>={_rim_tau:g}")
            if _ring_mm > 0.0:
                _parts_desc.append(f"полюсное кольцо Ø{_ring_mm:g} мм")
            MODE.append("Каркас/маска непроницаемости: " + ", ".join(_parts_desc))  # noqa: F821

        if _has_sting:
            # Add sting.stl to snappyHexMeshDict, export sting.stl alongside canopy.stl, and add wall BCs.
            sub(  # noqa: F821
                "import vtp\n",
                "import vtp\n"
                "from canopy_features import write_sting_stl as _cf_write_sting_stl\n"
                f"_CF_STING_FRAME = {_frame!r}\n"
                f"_CF_STING_DIAM_M = {_sting_mm * 1e-3!r}\n",
            )
            sub(  # noqa: F821
                "    canopy.stl {{ type triSurfaceMesh; name canopy; }}\n",
                "    canopy.stl {{ type triSurfaceMesh; name canopy; }}\n"
                "    sting.stl {{ type triSurfaceMesh; name sting; }}\n",
            )
            sub(  # noqa: F821
                "    refinementSurfaces\n"
                "    { canopy { level (3 4); faceZone canopyFaces; faceType baffle; } }\n",
                "    refinementSurfaces\n"
                "    {\n"
                "        canopy { level (3 4); faceZone canopyFaces; faceType baffle; }\n"
                "        sting { level (5 5); patchInfo { type wall; } }\n"
                "    }\n",
            )
            sub(  # noqa: F821
                '    farfield {{ type freestreamVelocity; freestreamValue uniform {vec}; }}\n',
                '    farfield {{ type freestreamVelocity; freestreamValue uniform {vec}; }}\n'
                '    sting {{ type noSlip; }}\n',
            )
            sub(  # noqa: F821
                '    farfield { type freestreamPressure; freestreamValue uniform 0; }\n',
                '    farfield { type freestreamPressure; freestreamValue uniform 0; }\n'
                '    sting { type zeroGradient; }\n',
            )
            sub(  # noqa: F821
                '    farfield {{ type freestream; freestreamValue uniform {K_IN:.6g}; }}\n',
                '    farfield {{ type freestream; freestreamValue uniform {K_IN:.6g}; }}\n'
                '    sting {{ type kqRWallFunction; value uniform {K_IN:.6g}; }}\n',
            )
            sub(  # noqa: F821
                '    farfield {{ type freestream; freestreamValue uniform {OMEGA_IN:.6g}; }}\n',
                '    farfield {{ type freestream; freestreamValue uniform {OMEGA_IN:.6g}; }}\n'
                '    sting {{ type omegaWallFunction; value uniform {OMEGA_IN:.6g}; }}\n',
            )
            sub(  # noqa: F821
                '    farfield { type calculated; value uniform 0; }\n',
                '    farfield { type calculated; value uniform 0; }\n'
                '    sting { type nutUSpaldingWallFunction; value uniform 0; }\n',
            )
            # Export sting.stl right after export_closed_surface(mesh, ... canopy.stl)
            sub(  # noqa: F821
                '    export_closed_surface(mesh, CASE / "constant" / "triSurface" / "canopy.stl",\n'
                '                   subdivide=12)\n',
                '    export_closed_surface(mesh, CASE / "constant" / "triSurface" / "canopy.stl",\n'
                '                   subdivide=12)\n'
                '    _cf_write_sting_stl(CASE / "constant" / "triSurface" / "sting.stl", '
                '_CF_STING_FRAME, diameter_m=_CF_STING_DIAM_M)\n',
                count=2,
            )
            MODE.append(f"Державка стенда ЦАГИ: жёсткая труба Ø{_sting_mm:g} мм вдоль оси купола (wall, без включения в forces купола)")  # noqa: F821

        # Record feature flags in out/<name>.json history row
        sub(  # noqa: F821
            '    row["mz"] = row["moment"] / (Q * S0 * D0)\n',
            '    row["mz"] = row["moment"] / (Q * S0 * D0)\n'
            f'    row["ribs_mm"] = {float(_ribs_mm)!r}\n'
            f'    row["rim_band_mm"] = {float(_rim_mm)!r}\n'
            f'    row["rim_tau_min"] = {_rim_tau!r}\n'
            f'    row["pole_ring_mm"] = {float(_ring_mm)!r}\n'
            f'    row["sting_mm"] = {float(_sting_mm)!r}\n',
        )
