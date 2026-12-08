"""Optional non-orthogonal corrector patch for staged fixed_urans cases.

Does NOT modify coupled/fixed_urans.py; patches only system/fvSolution inside a
newly prepared run directory after `fixed_urans.py prepare` completes.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path


def patch_nonorth(case_dir: Path, n_nonorth: int) -> None:
    if n_nonorth < 0 or n_nonorth > 4:
        raise ValueError(f"Expected n_nonorth in 0..4, got {n_nonorth}")
    fvs = case_dir / "system" / "fvSolution"
    text = fvs.read_text(encoding="utf-8")
    updated, count = re.subn(
        r"\bnNonOrthogonalCorrectors\s+\d+\s*;",
        f"nNonOrthogonalCorrectors {n_nonorth};",
        text,
    )
    if count != 1:
        raise ValueError(f"Expected 1 nNonOrthogonalCorrectors entry in {fvs}, found {count}")
    fvs.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python patch_fixed_urans_nonorth.py CASE_DIR N_NONORTH")
    patch_nonorth(Path(sys.argv[1]), int(sys.argv[2]))
