"""Predicates and atomic formula evaluation for LCL model checking.

Each predicate maps (M_E, N) → bool, determining whether chain position N
satisfies a given atomic label.

Two families of predicates:

  (A) Size-indexed predicates (original):
      Based on val_N = ⟨ψ_N|ψ_N⟩ = tr(M_E^N), a size-dependent norm.
      NOT physical two-point correlators; renamed to avoid confusion.

  (B) Site-indexed genuine two-point correlators (new):
      Based on C(r, N) = ⟨O_1 O_{1+r}⟩_N / ⟨ψ_N|ψ_N⟩ - ⟨O_1⟩_N²
      computed via the sandwich transfer matrix formula:
          ⟨O_i O_j⟩_N = tr(M_O · M_E^{r-1} · M_O · M_E^{N-r-1})
      These are the standard condensed-matter two-point correlation functions.
"""

import numpy as np
from typing import Callable, Dict, Optional

from utils.backend import get_xp, to_numpy


def val_N(M_E, N: int) -> float:
    """Compute val_N = ⟨ψ_N|ψ_N⟩ = tr(M_E^N)."""
    xp = get_xp()
    M = xp.asarray(M_E)
    return float(xp.real(xp.trace(xp.linalg.matrix_power(M, N))))


def norm_diff_1_N(M_E, N: int) -> float:
    """Compute norm difference: val_N - val_1.

    NOTE: This is NOT a physical two-point correlation function in the
    condensed matter sense (⟨(X_i - X̄_i)(X_j - X̄_j)⟩). It is a difference
    of squared norms at different chain lengths, used as a proxy for
    size-dependent behavior in the LCL framework.
    """
    return val_N(M_E, N) - val_N(M_E, 1)


# Backward-compatible alias
corr_1_N = norm_diff_1_N


def ratio_N(M_E, N: int) -> float:
    """Compute val_{N+1} / val_N."""
    v_N = val_N(M_E, N)
    if abs(v_N) < 1e-15:
        return float('inf')
    return val_N(M_E, N + 1) / v_N


# ─── Atomic label evaluators ───

def check_l_nz(M_E, N: int, **kwargs) -> bool:
    """ℓ_nz: state validity / nonzero. val_N > 0."""
    return val_N(M_E, N) > 0


def check_l_bd(M_E, N: int, eps: float = 0.01, **kwargs) -> bool:
    """ℓ_bd: normalization / energy bound. val_N ∈ (1-ε, 1+ε)."""
    v = val_N(M_E, N)
    return (1 - eps) < v < (1 + eps)


def check_l_rat(M_E, N: int, gamma: float = 1.0, **kwargs) -> bool:
    """ℓ_rat: ratio decay. |val_{N+1}/val_N| < γ."""
    r = ratio_N(M_E, N)
    return abs(r) < gamma


def check_l_clust(M_E, N: int, eps: float = 0.01, **kwargs) -> bool:
    """ℓ_clust: norm stabilization (clustering proxy). |val_N - val_1| < ε."""
    return abs(norm_diff_1_N(M_E, N)) < eps


def check_l_osc(M_E, N: int, **kwargs) -> bool:
    """ℓ_osc: oscillating norm difference. sign(val_N - val_1) ≠ sign(val_{N+1} - val_1)."""
    c_N = norm_diff_1_N(M_E, N)
    c_N1 = norm_diff_1_N(M_E, N + 1)
    if abs(c_N) < 1e-15 or abs(c_N1) < 1e-15:
        return False
    return np.sign(c_N) != np.sign(c_N1)


def check_l_per_k(M_E, N: int, k: int = 1, **kwargs) -> bool:
    """ℓ_per,k: period-k periodicity. val_N = val_{N+k}."""
    return np.isclose(val_N(M_E, N), val_N(M_E, N + k), atol=1e-10)


def check_l_lro(M_E, N: int, delta: float = 0.01, **kwargs) -> bool:
    """ℓ_lro: persistent norm deviation (LRO proxy). |val_N - val_1| > δ."""
    return abs(norm_diff_1_N(M_E, N)) > delta


# ─── Genuine two-point correlator (site-indexed) ───

def two_point_connected(M_E, M_O, r: int, N: int) -> float:
    """Compute the genuine connected two-point correlator C(r, N).

    Uses the sandwich transfer matrix formula (cyclic trace form):
        ⟨O_1 O_{1+r}⟩_N = tr(M_O · M_E^{r-1} · M_O · M_E^{N-r-1})
        ⟨O_1⟩_N          = tr(M_O · M_E^{N-1}) / tr(M_E^N)
        C(r, N)           = ⟨O_1 O_{1+r}⟩_N / ⟨ψ_N|ψ_N⟩ - ⟨O_1⟩_N²

    Args:
        M_E: D²×D² transfer matrix
        M_O: D²×D² operator transfer matrix
        r:   site separation (j - i), must satisfy 1 ≤ r ≤ N-1
        N:   chain length

    Returns:
        Connected correlator C(r, N) as a real float.
    """
    if r < 1 or r >= N:
        raise ValueError(f"Site separation r={r} must satisfy 1 ≤ r ≤ N-1={N-1}")

    xp = get_xp()
    ME = xp.asarray(M_E)
    MO = xp.asarray(M_O)

    denom = float(xp.real(xp.trace(xp.linalg.matrix_power(ME, N))))
    if abs(denom) < 1e-15:
        return 0.0

    ME_r   = xp.linalg.matrix_power(ME, r - 1)
    ME_rem = xp.linalg.matrix_power(ME, N - r - 1)
    numerator_2pt = float(xp.real(xp.trace(MO @ ME_r @ MO @ ME_rem)))

    numerator_1pt = float(xp.real(xp.trace(MO @ xp.linalg.matrix_power(ME, N - 1))))

    exp_2pt = numerator_2pt / denom
    exp_1pt = numerator_1pt / denom

    return exp_2pt - exp_1pt ** 2


def check_l_corr_decay(M_E, N: int,
                        M_O=None,
                        r: int = 1,
                        delta: float = 0.01, **kwargs) -> bool:
    """ℓ_corr_decay: genuine two-point correlator has decayed. |C(r,N)| < δ."""
    if M_O is None:
        raise ValueError("check_l_corr_decay requires M_O in predicate_params")
    return abs(two_point_connected(M_E, M_O, r, N)) < delta


def check_l_corr_lro(M_E, N: int,
                      M_O=None,
                      r: int = 1,
                      delta: float = 0.01, **kwargs) -> bool:
    """ℓ_corr_lro: genuine two-point correlator is large. |C(r,N)| > δ."""
    if M_O is None:
        raise ValueError("check_l_corr_lro requires M_O in predicate_params")
    return abs(two_point_connected(M_E, M_O, r, N)) > delta


def check_l_corr_osc(M_E, N: int,
                      M_O=None,
                      r: int = 1, **kwargs) -> bool:
    """ℓ_corr_osc: genuine correlator oscillates in sign between r and r+1."""
    if M_O is None:
        raise ValueError("check_l_corr_osc requires M_O in predicate_params")
    if r + 1 >= N:
        return False
    c_r  = two_point_connected(M_E, M_O, r,     N)
    c_r1 = two_point_connected(M_E, M_O, r + 1, N)
    if abs(c_r) < 1e-12 or abs(c_r1) < 1e-12:
        return False
    return np.sign(c_r) != np.sign(c_r1)


# ─── Registry ───

PREDICATE_REGISTRY: Dict[str, Callable] = {
    'l_nz':         check_l_nz,
    'l_bd':         check_l_bd,
    'l_rat':        check_l_rat,
    'l_clust':      check_l_clust,
    'l_osc':        check_l_osc,
    'l_lro':        check_l_lro,
    'l_corr_decay': check_l_corr_decay,
    'l_corr_lro':   check_l_corr_lro,
    'l_corr_osc':   check_l_corr_osc,
}


def get_predicate(label: str) -> Callable:
    """Get predicate function by label name.

    Handles parameterized labels:
      'l_per_3'    → check_l_per_k with k=3
      'l_corr_r_2' → check_l_corr_decay with r=2 (alias for l_corr_decay)
    """
    if label in PREDICATE_REGISTRY:
        return PREDICATE_REGISTRY[label]
    if label.startswith('l_per_'):
        k = int(label.split('_')[-1])
        return lambda M_E, N, **kw: check_l_per_k(M_E, N, k=k, **kw)
    # Parameterized genuine correlator: 'l_corr_decay_r2', 'l_corr_lro_r3', etc.
    if label.startswith('l_corr_decay_r'):
        r = int(label.split('r')[-1])
        return lambda M_E, N, **kw: check_l_corr_decay(M_E, N, r=r, **kw)
    if label.startswith('l_corr_lro_r'):
        r = int(label.split('r')[-1])
        return lambda M_E, N, **kw: check_l_corr_lro(M_E, N, r=r, **kw)
    if label.startswith('l_corr_osc_r'):
        r = int(label.split('r')[-1])
        return lambda M_E, N, **kw: check_l_corr_osc(M_E, N, r=r, **kw)
    raise ValueError(f"Unknown predicate label: {label}")
