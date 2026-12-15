"""Additive cs.py patch module for OpenFOAM FSI theory tests (Cardiff 2016/2017 & hybrid RANS-LES).

Use via ``--patch=nos6,cords,validation_flags,fsi_theory_patches`` (and optionally
``urans_controls`` before ``fsi_theory_patches`` for unsteady runs) WITHOUT modifying
core ``coupled.py``, ``cs.py``, ``validation_flags.py``, or ``urans_controls.py``.

Supported CLI flags:
- ``--grad-scheme=KEY``     OpenFOAM v2212-verified gradient scheme replacing default
                            ``cellLimited Gauss linear 1``:
                              - ``gauss_cl`` : ``cellLimited Gauss linear 1`` (baseline)
                              - ``lsq_cl``   : ``cellLimited leastSquares 1``
                              - ``pcls_cl``  : ``cellLimited pointCellsLeastSquares 1``
                              - ``lsq``      : ``leastSquares``
                              - ``pcls``     : ``pointCellsLeastSquares``
                            Cannot be combined with ``--pressure-gradient=gauss``.
- ``--fsi-accel=MODE``      Partitioned FSI outer-loop accelerator:
                              - ``aitken``   : original scalar Aitken (default)
                              - ``iqn_ils``  : Quasi-Newton IQN-ILS with QR2 filtering
- ``--iqn-window=Q``        IQN-ILS history window length in [1, 20] (default 8)
- ``--iqn-qr-tol=EPS``      IQN-ILS QR2 collinearity tolerance in (0, 1) (default 1e-3)
- ``--iqn-max-ratio=B``     IQN-ILS trust-region cap ||dx||/||r|| in (0, 5] (default 1.5)
- ``--turb-model=MODEL``    Turbulence closure:
                              - ``kOmegaSST``     : baseline RAS (default)
                              - ``kOmegaSSTSAS``  : Scale-Adaptive Simulation (RAS)
                              - ``kOmegaSSTDDES`` : Delayed Detached-Eddy Simulation (LES, requires ``--urans=T``)
- ``--ddes-delta=DELTA``    LES filter length scale for DDES: ``maxDeltaxyz`` (default) or ``cubeRootVol``
- ``--div-u=SCHEME``        Unsteady momentum convection scheme (requires ``--urans=T``):
                              - ``linearUpwind``  : ``Gauss linearUpwind grad(U)`` (default)
                              - ``LUST``          : ``Gauss LUST grad(U)`` (75% linear + 25% linearUpwind)
"""
from __future__ import annotations

import math

SUPPORTED_FLAGS = (
    "--grad-scheme",
    "--fsi-accel",
    "--iqn-window",
    "--iqn-qr-tol",
    "--iqn-max-ratio",
    "--turb-model",
    "--ddes-delta",
    "--div-u",
)

GRAD_SCHEME_MAP: dict[str, str] = {
    "gauss_cl": "cellLimited Gauss linear 1",
    "lsq_cl": "cellLimited leastSquares 1",
    "pcls_cl": "cellLimited pointCellsLeastSquares 1",
    "lsq": "leastSquares",
    "pcls": "pointCellsLeastSquares",
}

TURB_MODELS = ("kOmegaSST", "kOmegaSSTSAS", "kOmegaSSTDDES")
DDES_DELTAS = ("maxDeltaxyz", "cubeRootVol")
DIV_U_SCHEMES = ("linearUpwind", "LUST")
FSI_ACCELS = ("aitken", "iqn_ils")


def parse_grad_scheme(raw: str) -> tuple[str, str]:
    key = raw.strip()
    if key not in GRAD_SCHEME_MAP:
        raise ValueError(
            f"fsi_theory_patches: --grad-scheme must be one of {sorted(GRAD_SCHEME_MAP)}, got {raw!r}"
        )
    return key, GRAD_SCHEME_MAP[key]


def parse_fsi_accel(raw: str) -> str:
    key = raw.strip()
    if key not in FSI_ACCELS:
        raise ValueError(f"fsi_theory_patches: --fsi-accel must be one of {FSI_ACCELS}, got {raw!r}")
    return key


def parse_turb_model(raw: str) -> str:
    key = raw.strip()
    if key not in TURB_MODELS:
        raise ValueError(f"fsi_theory_patches: --turb-model must be one of {TURB_MODELS}, got {raw!r}")
    return key


def parse_ddes_delta(raw: str) -> str:
    key = raw.strip()
    if key not in DDES_DELTAS:
        raise ValueError(f"fsi_theory_patches: --ddes-delta must be one of {DDES_DELTAS}, got {raw!r}")
    return key


def parse_div_u(raw: str) -> str:
    key = raw.strip()
    if key not in DIV_U_SCHEMES:
        raise ValueError(f"fsi_theory_patches: --div-u must be one of {DIV_U_SCHEMES}, got {raw!r}")
    return key


def parse_int_range(raw: str, name: str, lo: int, hi: int) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"fsi_theory_patches: {name} must be an integer, got {raw!r}") from exc
    if str(val) != raw.strip() or not (lo <= val <= hi):
        raise ValueError(f"fsi_theory_patches: {name} must be in {lo}..{hi}, got {raw!r}")
    return val


def parse_float_range(raw: str, name: str, lo: float, hi: float, *, strict_lo: bool = True) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"fsi_theory_patches: {name} must be a number, got {raw!r}") from exc
    ok_lo = (val > lo) if strict_lo else (val >= lo)
    if not math.isfinite(val) or not (ok_lo and val <= hi):
        op = "<" if strict_lo else "<="
        raise ValueError(f"fsi_theory_patches: {name} must satisfy {lo:g} {op} val <= {hi:g}, got {raw!r}")
    return val


def build_ddes_turbulence_dict(delta: str = "maxDeltaxyz") -> str:
    """Return OpenFOAM v2212-compatible constant/turbulenceProperties body for kOmegaSSTDDES."""
    delta_key = parse_ddes_delta(delta)
    return (
        "\nsimulationType LES;\n"
        "LES\n"
        "{\n"
        "    LESModel        kOmegaSSTDDES;\n"
        "    turbulence      on;\n"
        "    printCoeffs     on;\n"
        f"    delta           {delta_key};\n"
        f"    {delta_key}Coeffs {{ deltaCoeff 1; }}\n"
        "}\n"
    )


if __name__ == "__main__":
    # Executed inside cs.py's namespace via exec(..., "fsi_theory_patches.py", "exec").
    _grad_key, _grad_expr = (
        parse_grad_scheme(FLAG["--grad-scheme"])  # noqa: F821
        if "--grad-scheme" in FLAG  # noqa: F821
        else ("gauss_cl", GRAD_SCHEME_MAP["gauss_cl"])
    )
    _fsi_accel = parse_fsi_accel(FLAG.get("--fsi-accel", "aitken"))  # noqa: F821
    _iqn_window = parse_int_range(FLAG.get("--iqn-window", "8"), "--iqn-window", 1, 20)  # noqa: F821
    _iqn_qr_tol = parse_float_range(FLAG.get("--iqn-qr-tol", "1e-3"), "--iqn-qr-tol", 0.0, 0.999)  # noqa: F821
    _iqn_max_ratio = parse_float_range(FLAG.get("--iqn-max-ratio", "1.5"), "--iqn-max-ratio", 0.0, 5.0)  # noqa: F821
    _turb_model = parse_turb_model(FLAG.get("--turb-model", "kOmegaSST"))  # noqa: F821
    _ddes_delta = parse_ddes_delta(FLAG.get("--ddes-delta", "maxDeltaxyz"))  # noqa: F821
    _div_u = parse_div_u(FLAG.get("--div-u", "linearUpwind"))  # noqa: F821

    # 1. Gradient scheme override
    if "--grad-scheme" in FLAG:  # noqa: F821
        if PRESSURE_GRADIENT != "default":  # noqa: F821
            sys.exit("fsi_theory_patches: do not combine --grad-scheme with --pressure-gradient=gauss")  # noqa: F821
        if _grad_key != "gauss_cl":
            sub(  # noqa: F821
                "gradSchemes { default cellLimited Gauss linear 1; }",
                f"gradSchemes {{ default {_grad_expr}; }}",
            )
            MODE.append(f"Схема градиентов fvSchemes: default {_grad_expr} ({_grad_key})")  # noqa: F821

    # 2. Turbulence closure override (kOmegaSSTDDES or kOmegaSSTSAS)
    if _turb_model == "kOmegaSSTDDES":
        if not URANS:  # noqa: F821
            sys.exit("fsi_theory_patches: --turb-model=kOmegaSSTDDES requires --urans=T")  # noqa: F821
        _old_turb = (
            '          + "\\nsimulationType RAS;\\nRAS { RASModel kOmegaSST; turbulence on;"\n'
            '            " printCoeffs on; }\\n")'
        )
        _ddes_body = build_ddes_turbulence_dict(_ddes_delta)
        sub(_old_turb, f"          + {_ddes_body!r})")  # noqa: F821
        MODE.append(f"Турбулентность: kOmegaSSTDDES (LES/DDES, delta={_ddes_delta})")  # noqa: F821
    elif _turb_model == "kOmegaSSTSAS":
        sub("RASModel kOmegaSST;", "RASModel kOmegaSSTSAS;")  # noqa: F821
        MODE.append("Турбулентность: kOmegaSSTSAS (Scale-Adaptive Simulation)")  # noqa: F821
    elif "--ddes-delta" in FLAG:  # noqa: F821
        sys.exit("fsi_theory_patches: --ddes-delta requires --turb-model=kOmegaSSTDDES")  # noqa: F821

    # 3. Unsteady momentum divergence scheme (Gauss LUST grad(U))
    if _div_u == "LUST":
        if not URANS:  # noqa: F821
            sys.exit("fsi_theory_patches: --div-u=LUST requires --urans=T")  # noqa: F821
        sub(  # noqa: F821
            "div(phi,U) Gauss linearUpwind grad(U);",
            "div(phi,U) Gauss LUST grad(U);",
        )
        MODE.append("Конвективная схема импульса: div(phi,U) Gauss LUST grad(U)")  # noqa: F821

    # 4. Quasi-Newton IQN-ILS FSI outer-loop accelerator
    if _fsi_accel == "iqn_ils":
        sub(  # noqa: F821
            "import vtp\n",
            "import vtp\nfrom iqn_ils import IQNILSAccelerator\n",
        )
        sub(  # noqa: F821
            "steady, last_residual, omega = 0, None, OMEGA_START\n",
            "steady, last_residual, omega = 0, None, OMEGA_START\n"
            f"_iqn_accel = IQNILSAccelerator(omega_init=OMEGA_START, omega_min=OMEGA_MIN, "
            f"omega_max=OMEGA_MAX, max_cols={_iqn_window!r}, qr_tol={_iqn_qr_tol!r}, "
            f"max_step_ratio={_iqn_max_ratio!r})\n"
            "_iqn_diag = None\n",
        )
        _old_step = (
            "    residual = settled - previous\n"
            "    omega = 0.0 if FIXED_SHAPE else aitken_factor(residual, last_residual, omega)\n"
            "    contact_outer_fraction=1.0\n"
            "    if contact_model is not None:\n"
            "        contact_outer_fraction=contact_model.safe_fraction(previous,omega*residual)\n"
            "        if contact_outer_fraction<1.0:\n"
            "            omega*=.9*contact_outer_fraction\n"
            "    mesh.position = previous + omega * residual\n"
        )
        _new_step = (
            "    residual = settled - previous\n"
            "    if FIXED_SHAPE:\n"
            "        omega = 0.0\n"
            "        _iqn_dx = np.zeros_like(residual)\n"
            "        _iqn_diag = None\n"
            "    else:\n"
            "        _iqn_dx, _iqn_diag = _iqn_accel.update(previous, settled)\n"
            "        omega = float(_iqn_diag['effective_omega'])\n"
            "    contact_outer_fraction = 1.0\n"
            "    if contact_model is not None:\n"
            "        contact_outer_fraction = contact_model.safe_fraction(previous, _iqn_dx)\n"
            "        if contact_outer_fraction < 1.0:\n"
            "            _iqn_dx = (0.9 * contact_outer_fraction) * _iqn_dx\n"
            "            omega *= 0.9 * contact_outer_fraction\n"
            "    mesh.position = previous + _iqn_dx\n"
        )
        sub(_old_step, _new_step)  # noqa: F821
        MODE.append(
            f"Ускоритель FSI-связки: IQN-ILS (окно q={_iqn_window}, QR2 eps={_iqn_qr_tol:g}, "
            f"max_step_ratio={_iqn_max_ratio:g})"
        )  # noqa: F821
    else:
        sub(  # noqa: F821
            "steady, last_residual, omega = 0, None, OMEGA_START\n",
            "steady, last_residual, omega = 0, None, OMEGA_START\n_iqn_diag = None\n",
        )

    # 5. Record theory-test metadata in every out/<name>.json history row
    sub(  # noqa: F821
        '    row["mz"] = row["moment"] / (Q * S0 * D0)\n',
        '    row["mz"] = row["moment"] / (Q * S0 * D0)\n'
        f'    row["grad_scheme_key"] = {_grad_key!r}\n'
        f'    row["grad_scheme_expr"] = {_grad_expr!r}\n'
        f'    row["fsi_accel"] = {_fsi_accel!r}\n'
        f'    row["turbulence_model"] = {_turb_model!r}\n'
        f'    row["ddes_delta"] = {(_ddes_delta if _turb_model == "kOmegaSSTDDES" else None)!r}\n'
        f'    row["div_u_scheme"] = {_div_u!r}\n'
        '    row["iqn_diagnostics"] = _iqn_diag\n',
    )
