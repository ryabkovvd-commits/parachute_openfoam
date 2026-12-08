"""Additive cs.py patch module for article validation controls.

Use via ``--patch=nos6,cords,validation_flags`` without modifying core
``coupled.py`` or ``cs.py``. Supported flags:

- ``--relax=ALPHA``         SIMPLEC equation relaxation factor in (0, 1] (default 0.9)
- ``--non-ortho=N``         nNonOrthogonalCorrectors integer in [0, 6] (default 0)
- ``--tight-linear``        set linear solver relTol to 0 for p, U, k, omega
- ``--mz-tol=E``            require ``|Δm_z| < E`` for two consecutive passes
- ``--mz-rel-tol=R``        require ``|Δm_z| / |m_z| < R`` for two consecutive passes
- ``--write-yplus``         add onEnd yPlus functionObject (stats only, no volume field)
- ``--write-checkmesh``     run ``checkMesh -allTopology -allGeometry`` and archive log
"""

from __future__ import annotations

import math

SUPPORTED_FLAGS = (
    "--relax",
    "--non-ortho",
    "--tight-linear",
    "--mz-tol",
    "--mz-rel-tol",
    "--write-yplus",
    "--write-checkmesh",
)


def parse_positive_float(raw: str, flag_name: str, *, max_val: float | None = None) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"validation_flags: {flag_name} must be a number, got {raw!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"validation_flags: {flag_name} must be finite and positive, got {raw!r}")
    if max_val is not None and value > max_val:
        raise ValueError(f"validation_flags: {flag_name} must be <= {max_val:g}, got {raw!r}")
    return value


def parse_non_ortho(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"validation_flags: --non-ortho must be an integer, got {raw!r}") from exc
    if str(value) != raw.strip() or not (0 <= value <= 6):
        raise ValueError(f"validation_flags: --non-ortho must be an integer in 0..6, got {raw!r}")
    return value


def turbulence_viscosity_ratio(speed: float, intensity: float, length_m: float, nu: float) -> tuple[float, float, float, float]:
    """Return ``(k_in, omega_in, nu_t_in, nu_t_in / nu)`` matching coupled.py."""
    if not all(math.isfinite(x) and x > 0 for x in (speed, intensity, length_m, nu)):
        raise ValueError("Turbulence inputs must be finite and positive")
    k_in = 1.5 * (intensity * speed) ** 2
    omega_in = math.sqrt(k_in) / ((0.09 ** 0.25) * length_m)
    nu_t_in = k_in / omega_in
    return k_in, omega_in, nu_t_in, nu_t_in / nu


if __name__ == "__main__":
    # Executed inside cs.py's namespace via exec(..., "validation_flags.py", "exec").
    _is_robust = "--robust" in sys.argv  # noqa: F821
    _is_pcg = "--pcg" in sys.argv  # noqa: F821
    _is_urans = bool(URANS)  # noqa: F821

    _relax = None
    if "--relax" in FLAG:  # noqa: F821
        if _is_urans:
            sys.exit("validation_flags: --relax is only for steady SIMPLEC (incompatible with --urans)")  # noqa: F821
        if _is_robust:
            sys.exit("validation_flags: do not combine --relax with --robust")  # noqa: F821
        _relax = parse_positive_float(FLAG["--relax"], "--relax", max_val=1.0)  # noqa: F821
        sub(  # noqa: F821
            'relaxationFactors { equations { ".*" 0.9; } }',
            f'relaxationFactors {{ equations {{ ".*" {_relax:g}; }} }}',
        )
        MODE.append(f"Релаксация уравнений SIMPLEC: {_relax:g}")  # noqa: F821

    _non_ortho = None
    if "--non-ortho" in FLAG:  # noqa: F821
        if _is_robust and not _is_urans:
            sys.exit("validation_flags: do not combine --non-ortho with --robust")  # noqa: F821
        _non_ortho = parse_non_ortho(FLAG["--non-ortho"])  # noqa: F821
        if _is_urans:
            sub(  # noqa: F821
                "PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; }",
                f"PIMPLE {{ nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors {_non_ortho}; }}",
            )
        else:
            sub(  # noqa: F821
                "SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; }",
                f"SIMPLE {{ nNonOrthogonalCorrectors {_non_ortho}; consistent yes; }}",
            )
        MODE.append(f"Неортогональные корректоры давления: {_non_ortho}")  # noqa: F821

    _tight_linear = "--tight-linear" in sys.argv  # noqa: F821
    if _tight_linear:
        if _is_pcg and not _is_urans:
            sys.exit("validation_flags: do not combine --tight-linear with --pcg")  # noqa: F821
        sub(  # noqa: F821
            "    p { solver GAMG; tolerance 1e-6; relTol 0.01; smoother GaussSeidel; }",
            "    p { solver GAMG; tolerance 1e-6; relTol 0; smoother GaussSeidel; }",
        )
        sub(  # noqa: F821
            '    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel;\n'
            "                    tolerance 1e-8; relTol 0.1; }",
            '    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel;\n'
            "                    tolerance 1e-8; relTol 0; }",
        )
        MODE.append("Линейные решатели: relTol = 0 для p, U, k, omega")  # noqa: F821

    _mz_tol = (
        parse_positive_float(FLAG["--mz-tol"], "--mz-tol")  # noqa: F821
        if "--mz-tol" in FLAG  # noqa: F821
        else None
    )
    _mz_rel_tol = (
        parse_positive_float(FLAG["--mz-rel-tol"], "--mz-rel-tol")  # noqa: F821
        if "--mz-rel-tol" in FLAG  # noqa: F821
        else None
    )

    if "--write-yplus" in sys.argv:  # noqa: F821
        sub(  # noqa: F821
            "    cut\n    {{",
            "    yPlus\n"
            "    {{\n"
            "        type yPlus;  libs (fieldFunctionObjects);\n"
            "        writeControl onEnd;  writeFields false;  log true;\n"
            "    }}\n"
            "    cut\n    {{",
        )
        MODE.append("Диагностика yPlus на оболочке: включена (onEnd, без объёмного поля)")  # noqa: F821

    if "--write-checkmesh" in sys.argv:  # noqa: F821
        sub(  # noqa: F821
            "splitMeshRegions -largestOnly -overwrite > log.split 2>&1        || exit 15\n",
            "splitMeshRegions -largestOnly -overwrite > log.split 2>&1        || exit 15\n"
            "checkMesh -allTopology -allGeometry     > log.checkMesh 2>&1     || true\n",
        )
        sub(  # noqa: F821
            'cp -r postProcessing "$KEEP/" || exit 19\n',
            'cp -r postProcessing "$KEEP/" || exit 19\n'
            'cp -f log.checkMesh log.split "$KEEP/" 2>/dev/null || true\n',
            count=2,
        )
        MODE.append("Проверка checkMesh -allTopology -allGeometry: включена на каждом проходе")  # noqa: F821

    # Always log inlet eddy viscosity ratio and moment step changes into out/<name>.json.
    _relax_rec = 1.0 if _is_urans else (0.9 if _relax is None else _relax)
    _no_rec = 0 if _non_ortho is None else _non_ortho
    sub(  # noqa: F821
        '    row["mz"] = row["moment"] / (Q * S0 * D0)\n',
        '    row["mz"] = row["moment"] / (Q * S0 * D0)\n'
        '    row["mz_change"] = abs(row["mz"] - history[-1]["mz"]) if history else None\n'
        '    row["mz_rel_change"] = (\n'
        '        row["mz_change"] / abs(row["mz"])\n'
        '        if row["mz_change"] is not None and abs(row["mz"]) > 1e-8 else None\n'
        "    )\n"
        f'    row["mz_tol"] = {_mz_tol!r}\n'
        f'    row["mz_rel_tol"] = {_mz_rel_tol!r}\n'
        f'    row["equation_relaxation"] = {_relax_rec!r}\n'
        f'    row["non_orthogonal_correctors"] = {_no_rec!r}\n'
        f'    row["tight_linear_reltol"] = {_tight_linear!r}\n'
        '    row["turbulence_viscosity_ratio_in"] = float((K_IN / OMEGA_IN) / NU)\n',
    )

    # Record effective turbulence viscosity ratio in run log header.
    _v_val = float(FLAG.get("--V", 30.0))  # noqa: F821
    _nu_val = float(FLAG.get("--nu", 1.46e-5))  # noqa: F821
    _lt_val = float(FLAG.get("--turbulence-length", 1.24))  # noqa: F821
    _ti_val = float(FLAG.get("--turbulence-intensity", 0.01))  # noqa: F821
    _, _, _, _ratio = turbulence_viscosity_ratio(_v_val, _ti_val, _lt_val, _nu_val)
    MODE.append(f"Входная турбулентность: L_t = {_lt_val:g} м, I = {_ti_val*100:g} %, nu_t,in/nu = {_ratio:.2f}")  # noqa: F821

    # Add optional moment stopping rules to held-angle coupling criterion (two consecutive passes).
    _extra_quiet = []
    if _mz_tol is not None:
        _extra_quiet.append(f"row['mz_change'] is not None and row['mz_change'] < {_mz_tol!r}")
        MODE.append(f"Критерий остановки по |Δm_z|: < {_mz_tol:g} (два прохода подряд)")  # noqa: F821
    if _mz_rel_tol is not None:
        _extra_quiet.append(
            f"row['mz_rel_change'] is not None and row['mz_rel_change'] < {_mz_rel_tol!r}"
        )
        MODE.append(f"Критерий остановки по |Δm_z|/|m_z|: < {_mz_rel_tol*100:g} % (два прохода подряд)")  # noqa: F821
    if _extra_quiet:
        _cond = " and ".join(f"({c})" for c in _extra_quiet)
        sub(  # noqa: F821
            "    if HOLD is not None:\n"
            "        quiet = quiet and row['cx_change'] is not None and row['cx_change']<CX_TOL\n",
            "    if HOLD is not None:\n"
            "        quiet = quiet and row['cx_change'] is not None and row['cx_change']<CX_TOL\n"
            f"        quiet = quiet and ({_cond})\n",
        )
