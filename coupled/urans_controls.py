"""Additive cs.py patch module for fine-grained URANS (pimpleFoam) controls.

Use via ``--patch=nos6,cords,validation_flags,urans_controls`` together with
``--urans=T`` without modifying core ``coupled.py``, ``cs.py``, or
``validation_flags.py`` (preserving existing source_sha256 fingerprints).

Supported flags (valid only when ``--urans=T`` is active):
- ``--urans-max-co=VAL``    Courant number limit in (0, 1] (default in cs.py: 1)
- ``--urans-max-dt=VAL``    maximum time step maxDeltaT in (0, 0.05] s (default: 0.05)
- ``--urans-outer=N``       PIMPLE nOuterCorrectors integer in [1, 6] (default: 1)
- ``--urans-write-div=K``   writeInterval = T / K, integer in [1, 64] (default: 8)
"""
from __future__ import annotations

import math

SUPPORTED_FLAGS = (
    "--urans-max-co",
    "--urans-max-dt",
    "--urans-outer",
    "--urans-write-div",
)


def parse_bounded_float(raw: str, flag_name: str, *, lo: float = 0.0, hi: float) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"urans_controls: {flag_name} must be a number, got {raw!r}") from exc
    if not math.isfinite(value) or not (lo < value <= hi):
        raise ValueError(f"urans_controls: {flag_name} must satisfy {lo:g} < val <= {hi:g}, got {raw!r}")
    return value


def parse_bounded_int(raw: str, flag_name: str, *, lo: int, hi: int) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"urans_controls: {flag_name} must be an integer, got {raw!r}") from exc
    if str(value) != raw.strip() or not (lo <= value <= hi):
        raise ValueError(f"urans_controls: {flag_name} must be an integer in {lo}..{hi}, got {raw!r}")
    return value


if __name__ == "__main__":
    # Executed inside cs.py's namespace via exec(..., "urans_controls.py", "exec").
    _active_flags = [f for f in SUPPORTED_FLAGS if f in FLAG]  # noqa: F821
    if _active_flags and not URANS:  # noqa: F821
        sys.exit(f"urans_controls: {', '.join(_active_flags)} require --urans=T")  # noqa: F821

    _max_co = None
    if "--urans-max-co" in FLAG:  # noqa: F821
        _max_co = parse_bounded_float(FLAG["--urans-max-co"], "--urans-max-co", hi=1.0)  # noqa: F821
        sub(  # noqa: F821
            "adjustTimeStep yes;  maxCo 1;",
            f"adjustTimeStep yes;  maxCo {_max_co:g};",
        )
        MODE.append(f"URANS: maxCo = {_max_co:g}")  # noqa: F821

    _max_dt = None
    if "--urans-max-dt" in FLAG:  # noqa: F821
        _max_dt = parse_bounded_float(FLAG["--urans-max-dt"], "--urans-max-dt", hi=0.05)  # noqa: F821
        _init_dt = min(_max_dt / 10.0, 1e-4)
        sub(  # noqa: F821
            "deltaT 0.002;\nadjustTimeStep yes;",
            f"deltaT {_init_dt:g};\nadjustTimeStep yes;",
        )
        sub(  # noqa: F821
            "maxDeltaT 0.05;",
            f"maxDeltaT {_max_dt:g};",
        )
        MODE.append(f"URANS: deltaT0 = {_init_dt:g} с, maxDeltaT = {_max_dt:g} с")  # noqa: F821

    _outer = None
    if "--urans-outer" in FLAG:  # noqa: F821
        _outer = parse_bounded_int(FLAG["--urans-outer"], "--urans-outer", lo=1, hi=6)  # noqa: F821
        sub(  # noqa: F821
            "PIMPLE { nOuterCorrectors 1; nCorrectors 2;",
            f"PIMPLE {{ nOuterCorrectors {_outer}; nCorrectors 2;",
        )
        MODE.append(f"URANS: nOuterCorrectors = {_outer}")  # noqa: F821

    _wdiv = None
    if "--urans-write-div" in FLAG:  # noqa: F821
        _wdiv = parse_bounded_int(FLAG["--urans-write-div"], "--urans-write-div", lo=1, hi=64)  # noqa: F821
        _old_wi = f"writeControl adjustable;  writeInterval {URANS / 8:g};"  # noqa: F821
        _new_wi = f"writeControl adjustable;  writeInterval {URANS / _wdiv:g};"  # noqa: F821
        sub(_old_wi, _new_wi)  # noqa: F821
        MODE.append(f"URANS: writeInterval = {URANS / _wdiv:g} с (T/{_wdiv})")  # noqa: F821

    if URANS:  # noqa: F821
        # Also write UMean alongside pMean and ensure adjustableRunTime keyword compatibility.
        sub(  # noqa: F821
            "fields ( p {{ mean on; prime2Mean off; base time; }} );",
            "fields ( p {{ mean on; prime2Mean off; base time; }} U {{ mean on; prime2Mean off; base time; }} );",
        )
        sub(  # noqa: F821
            '    row["mz"] = row["moment"] / (Q * S0 * D0)\n',
            '    row["mz"] = row["moment"] / (Q * S0 * D0)\n'
            f'    row["urans_duration_s"] = {float(URANS)!r}\n'  # noqa: F821
            f'    row["urans_max_co"] = {(_max_co if _max_co is not None else 1.0)!r}\n'
            f'    row["urans_max_dt_s"] = {(_max_dt if _max_dt is not None else 0.05)!r}\n'
            f'    row["urans_outer_correctors"] = {(_outer if _outer is not None else 1)!r}\n',
        )
