"""Quasi-Newton IQN-ILS interface accelerator for partitioned FSI coupling.

Implements Interface Quasi-Newton with Inverse Jacobian from Least Squares
(Degroote, Bathe & Vierendeels, 2009; Haelterman et al. QR2 column filtering;
Cardiff 2017 OpenFOAM FSI course, slides 15 & 35-36) in pure NumPy.

Fixed-point formulation:
    x_k       : current interface geometry sent to CFD (shape (N, 3))
    x_tilde_k : structural equilibrium geometry returned for CFD load on x_k
    r_k       : x_tilde_k - x_k  (interface residual; r = 0 at FSI equilibrium)

At iteration k >= 1 (with q saved previous pairs):
    V_k = [r_k - r_{k-1}, ..., r_k - r_{k-q}]   (most recent column first)
    W_k = [x_tilde_k - x_tilde_{k-1}, ..., x_tilde_k - x_tilde_{k-q}]
    Thin QR with QR2 collinearity filtering:  V_k[:, keep] = Q R
    Solve R c = -Q^T r_k
    Quasi-Newton step:  dx_QN = W_k[:, keep] c + r_k

Safety mechanisms for stochastic CFD/remeshing noise:
  - QR2 relative orthogonal-norm column filter (qr_tol, default 1e-3)
  - Upper-triangular condition number guard (cond_max = 1e8)
  - Automatic fallback to clipped scalar Aitken when no independent columns survive
  - Trust-region step-norm cap (||dx|| <= max_step_ratio * ||r_k||)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def clipped_aitken_omega(
    residual: np.ndarray,
    last_residual: np.ndarray | None,
    last_omega: float,
    *,
    omega_init: float = 0.5,
    omega_min: float = 0.10,
    omega_max: float = 1.0,
) -> float:
    """Scalar Aitken relaxation factor matching coupled.py's aitken_factor()."""
    if last_residual is None:
        return float(omega_init)
    delta = residual - last_residual
    denom = float(np.dot(delta, delta))
    if denom < 1e-30:
        return float(last_omega)
    raw = -float(last_omega) * float(np.dot(last_residual, delta)) / denom
    if not math.isfinite(raw):
        return float(omega_init)
    return float(np.clip(raw, omega_min, omega_max))


def _qr2_filter(
    v_mat: np.ndarray,
    qr_tol: float,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Incrementally build a well-conditioned thin QR of selected columns of V.

    Uses modified Gram-Schmidt with full re-orthogonalization (DGKS / twice-is-enough)
    so orthogonality holds to machine precision even for ill-conditioned inputs.
    A column j is kept iff ||q_orth||_2 >= qr_tol * ||v_j||_2 and ||v_j||_2 > 1e-14.
    """
    n_rows, n_cols = v_mat.shape
    q_cols: list[np.ndarray] = []
    r_cols: list[np.ndarray] = []
    kept: list[int] = []

    for j in range(n_cols):
        v = v_mat[:, j].astype(np.float64, copy=True)
        v_norm = float(np.linalg.norm(v))
        if not math.isfinite(v_norm) or v_norm <= 1e-14:
            continue

        k = len(q_cols)
        r_vec = np.zeros(k + 1, dtype=np.float64)
        w = v.copy()
        # Two-pass modified Gram-Schmidt for near-machine-precision orthogonality
        for _ in range(2):
            for i in range(k):
                proj = float(np.dot(q_cols[i], w))
                r_vec[i] += proj
                w -= proj * q_cols[i]

        w_norm = float(np.linalg.norm(w))
        if not math.isfinite(w_norm) or w_norm < qr_tol * v_norm or w_norm <= 1e-14:
            continue

        r_vec[k] = w_norm
        q_cols.append(w / w_norm)
        r_cols.append(r_vec)
        kept.append(j)
        if len(kept) >= n_rows:
            break

    if not kept:
        return np.empty((n_rows, 0), dtype=np.float64), np.empty((0, 0), dtype=np.float64), []

    m = len(kept)
    q_mat = np.column_stack(q_cols)
    r_mat = np.zeros((m, m), dtype=np.float64)
    for col_idx, r_vec in enumerate(r_cols):
        r_mat[: col_idx + 1, col_idx] = r_vec
    return q_mat, r_mat, kept


class IQNILSAccelerator:
    """Stateful IQN-ILS interface accelerator with Aitken fallback and trust-region guard."""

    def __init__(
        self,
        *,
        omega_init: float = 0.5,
        omega_min: float = 0.10,
        omega_max: float = 1.0,
        max_cols: int = 8,
        qr_tol: float = 1e-3,
        max_step_ratio: float = 1.5,
        cond_max: float = 1e8,
    ) -> None:
        if not (0.0 < omega_min <= omega_init <= omega_max <= 2.0):
            raise ValueError("Require 0 < omega_min <= omega_init <= omega_max <= 2.0")
        if int(max_cols) < 1:
            raise ValueError(f"max_cols must be >= 1, got {max_cols!r}")
        if not (0.0 < qr_tol < 1.0):
            raise ValueError(f"qr_tol must lie in (0, 1), got {qr_tol!r}")
        if not (math.isfinite(max_step_ratio) and max_step_ratio > 0.0):
            raise ValueError(f"max_step_ratio must be positive, got {max_step_ratio!r}")

        self.omega_init = float(omega_init)
        self.omega_min = float(omega_min)
        self.omega_max = float(omega_max)
        self.max_cols = int(max_cols)
        self.qr_tol = float(qr_tol)
        self.max_step_ratio = float(max_step_ratio)
        self.cond_max = float(cond_max)

        self._history_x_tilde: list[np.ndarray] = []
        self._history_r: list[np.ndarray] = []
        self._last_omega: float = float(omega_init)
        self._step_count: int = 0

    def reset(self) -> None:
        """Clear secant history (e.g., after a remesh or restart discontinuity)."""
        self._history_x_tilde.clear()
        self._history_r.clear()
        self._last_omega = self.omega_init

    def update(
        self,
        x_curr: np.ndarray,
        x_tilde: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Compute interface step dx = x_{k+1} - x_k and return (dx, diagnostics)."""
        x_arr = np.asarray(x_curr, dtype=np.float64)
        xt_arr = np.asarray(x_tilde, dtype=np.float64)
        if x_arr.shape != xt_arr.shape:
            raise ValueError(f"Shape mismatch: x_curr={x_arr.shape}, x_tilde={xt_arr.shape}")
        if not (np.isfinite(x_arr).all() and np.isfinite(xt_arr).all()):
            raise ValueError("Non-finite coordinates passed to IQNILSAccelerator")

        r_vec = (xt_arr - x_arr).ravel()
        xt_vec = xt_arr.ravel()
        r_norm = float(np.linalg.norm(r_vec))
        self._step_count += 1

        if r_norm <= 1e-30:
            self._record(xt_vec, r_vec)
            return np.zeros_like(x_arr), {
                "method": "zero_residual",
                "cols_raw": len(self._history_r) - 1,
                "cols_kept": 0,
                "cond_r": None,
                "step_ratio": 0.0,
                "clamped": False,
                "fallback": False,
                "effective_omega": 0.0,
                "residual_l2": 0.0,
            }

        # Pass 1: no secant history yet -> initial under-relaxation
        if not self._history_r:
            dx_vec = self.omega_init * r_vec
            self._last_omega = self.omega_init
            self._record(xt_vec, r_vec)
            return dx_vec.reshape(x_arr.shape), {
                "method": "init_relax",
                "cols_raw": 0,
                "cols_kept": 0,
                "cond_r": None,
                "step_ratio": self.omega_init,
                "clamped": False,
                "fallback": False,
                "effective_omega": self.omega_init,
                "residual_l2": r_norm,
            }

        # Build V and W with MOST RECENT differences first (newest history prioritized in QR2)
        n_hist = len(self._history_r)
        v_cols = [r_vec - self._history_r[i] for i in range(n_hist - 1, -1, -1)]
        w_cols = [xt_vec - self._history_x_tilde[i] for i in range(n_hist - 1, -1, -1)]
        v_mat = np.column_stack(v_cols)
        w_mat = np.column_stack(w_cols)

        q_mat, r_mat, kept = _qr2_filter(v_mat, self.qr_tol)
        method = "iqn_ils"
        fallback = False
        cond_r: float | None = None
        clamped = False
        dx_vec: np.ndarray | None = None

        if kept:
            try:
                cond_val = float(np.linalg.cond(r_mat))
            except np.linalg.LinAlgError:
                cond_val = float("inf")
            if math.isfinite(cond_val) and cond_val <= self.cond_max:
                cond_r = cond_val
                rhs = -(q_mat.T @ r_vec)
                try:
                    alpha = np.linalg.solve(r_mat, rhs)
                    cand = w_mat[:, kept] @ alpha + r_vec
                    if np.isfinite(cand).all():
                        dx_vec = cand
                except np.linalg.LinAlgError:
                    dx_vec = None

        if dx_vec is None:
            # Safe fallback to scalar Aitken
            fallback = True
            method = "aitken_fallback"
            omega_fb = clipped_aitken_omega(
                r_vec,
                self._history_r[-1],
                self._last_omega,
                omega_init=self.omega_init,
                omega_min=self.omega_min,
                omega_max=self.omega_max,
            )
            dx_vec = omega_fb * r_vec
            self._last_omega = omega_fb

        dx_norm = float(np.linalg.norm(dx_vec))
        raw_ratio = dx_norm / r_norm
        if raw_ratio > self.max_step_ratio:
            scale = self.max_step_ratio / raw_ratio
            dx_vec = dx_vec * scale
            dx_norm = float(np.linalg.norm(dx_vec))
            clamped = True

        eff_omega = dx_norm / r_norm
        if not fallback:
            self._last_omega = float(np.clip(eff_omega, self.omega_min, self.omega_max))

        self._record(xt_vec, r_vec)
        diag = {
            "method": method,
            "cols_raw": int(n_hist),
            "cols_kept": int(len(kept)),
            "cond_r": round(cond_r, 4) if cond_r is not None else None,
            "step_ratio": round(raw_ratio, 6),
            "clamped": bool(clamped),
            "fallback": bool(fallback),
            "effective_omega": round(eff_omega, 6),
            "residual_l2": r_norm,
        }
        return dx_vec.reshape(x_arr.shape), diag

    def _record(self, xt_vec: np.ndarray, r_vec: np.ndarray) -> None:
        self._history_x_tilde.append(xt_vec.copy())
        self._history_r.append(r_vec.copy())
        # Keep at most max_cols + 1 states so V/W have at most max_cols difference columns
        while len(self._history_r) > self.max_cols + 1:
            self._history_x_tilde.pop(0)
            self._history_r.pop(0)
