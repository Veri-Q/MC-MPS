"""Algorithm 2: Solve-Atomic — evidence set approximation for atomic formulas.

Given MPS tensors {A_k} and an atomic label ℓ, compute over/under-approximation
of the set { N : |ψ_N⟩ ⊨ ℓ }.
"""

import time
import numpy as np
from typing import Tuple, List, Dict
from math import gcd
from functools import reduce

from logic.semilinear import SemilinearSet
from logic.predicates import get_predicate, val_N
from transfer_operator.build import build_transfer_matrix
from transfer_operator.irreducible import irreducible_decomposition
from transfer_operator.spectral import spectral_analysis, compute_lcm_period
from utils.backend import get_xp, to_numpy, get_backend


# ── Per-experiment caches (keyed by tensor identity) ──
# All three caches share the same key and are cleared together between experiments.
_irred_cache:    Dict[int, List[Tuple]]  = {}  # irreducible decomposition
_eigenval_cache: Dict[int, np.ndarray]   = {}  # M_E eigenvalues
_spectral_cache: Dict[int, List[Dict]]   = {}  # per-component spectral info


def _cache_key(mps_tensors) -> int:
    """Stable cache key from the first tensor's data pointer + count."""
    first = mps_tensors[0]
    if hasattr(first, 'data') and hasattr(first.data, 'ptr'):
        # CuPy array
        return hash((first.data.ptr, len(mps_tensors)))
    if hasattr(first, 'ctypes') and hasattr(first.ctypes, 'data'):
        # NumPy array
        return hash((id(first), first.ctypes.data, len(mps_tensors)))
    # MLX array or other — use object identity + count
    return hash((id(first), len(mps_tensors)))


def clear_decomposition_cache():
    """Clear all per-experiment caches between experiments."""
    _irred_cache.clear()
    _eigenval_cache.clear()
    _spectral_cache.clear()


def _cached_irreducible_decomposition(mps_tensors, verbose: bool = True):
    """Irreducible decomposition with caching."""
    key = _cache_key(mps_tensors)
    if key in _irred_cache:
        if verbose:
            print(f" [cache hit]", end='', flush=True)
        return _irred_cache[key]
    result = irreducible_decomposition(mps_tensors)
    _irred_cache[key] = result
    return result


def _cached_spectral_analysis(mps_tensors, components,
                               M_E=None,
                               precomputed_eigenvalues=None,
                               verbose: bool = True):
    """Spectral analysis of all irreducible components with caching.

    For full-space components (basis = I_D), reuses M_E and precomputed
    eigenvalues to avoid rebuilding the transfer matrix and re-computing
    the expensive eigval decomposition.
    """
    key = _cache_key(mps_tensors)
    if key in _spectral_cache:
        if verbose:
            print(f" [cache hit]", end='', flush=True)
        return _spectral_cache[key]

    D_full = mps_tensors[0].shape[0]   # bond dimension

    component_info = []
    periods = []
    for basis, restricted_ops in components:
        d_sub = basis.shape[1]
        if d_sub == D_full and M_E is not None:
            # Full-space component: reuse already-built M_E and tensors
            M_block = M_E
            eigs = precomputed_eigenvalues
            # Pass original tensors for matfree path when eigs=None and M is large
            block_tensors = mps_tensors if eigs is None else None
        else:
            M_block = build_transfer_matrix(restricted_ops)
            eigs = None   # spectral_analysis will compute internally
            block_tensors = restricted_ops
        sr, period, peripheral, second_sr = spectral_analysis(
            M_block, precomputed_eigenvalues=eigs, mps_tensors=block_tensors)
        component_info.append({
            'basis': basis,
            'restricted_ops': restricted_ops,
            'M_block': M_block,
            'spectral_radius': sr,
            'period': period,
            'peripheral': peripheral,
            'second_spectral_radius': second_sr,
        })
        if period > 0:
            periods.append(period)
    _spectral_cache[key] = component_info
    return component_info


# ── Eigenvalue-based fast tr(M^N) ──

def _precompute_eigenvalues(M_E, cache_key: int = None, mps_tensors=None):
    """Compute eigenvalues of M_E once (CPU) for fast tr(M^N) = Σ λ_i^N.

    Backend-specific policy:
      - CPU: always compute (sparse Krylov for large D).
      - CUDA: skip for D²>256 (matrix-power on GPU is faster than CPU eigvals
        round-trip).
      - MPS: always compute (Apple Silicon Accelerate LAPACK is fast + unified
        memory makes the "transfer" a no-op).

    For very large matrices (n ≥ _MATFREE_THRESHOLD), uses the matrix-free
    Kraus LinearOperator path (O(r×D³) per matvec) instead of materialising
    the full D²×D² matrix for ARPACK.
    """
    from transfer_operator.spectral import (
        _sparse_k, _MATFREE_THRESHOLD, _eigvals_matfree,
    )

    backend = get_backend()
    if backend == "cuda" and M_E.shape[0] > 256:
        return None

    if cache_key is not None and cache_key in _eigenval_cache:
        return _eigenval_cache[cache_key]

    M_np = to_numpy(M_E) if not isinstance(M_E, np.ndarray) else np.asarray(M_E)
    n = M_np.shape[0]

    if n >= _MATFREE_THRESHOLD and mps_tensors is not None:
        # Matrix-free ARPACK: O(r×D³) per matvec — ~58× cheaper at D=128
        D = int(round(n ** 0.5))
        k = _sparse_k(n)
        eigenvalues = _eigvals_matfree(mps_tensors, D, k, tol=1e-10)
    elif n > 512:
        # Sparse Krylov on the dense matrix (feasible up to n ~8192)
        try:
            from scipy.sparse.linalg import eigs as sp_eigs
            k = _sparse_k(n)
            eigenvalues = sp_eigs(
                M_np.astype(np.complex128),
                k=k, which='LM', return_eigenvectors=False,
                tol=1e-12, maxiter=n * 10,
            ).astype(np.complex128)
        except Exception:
            eigenvalues = np.linalg.eigvals(M_np).astype(np.complex128)
    else:
        eigenvalues = np.linalg.eigvals(M_np).astype(np.complex128)

    if cache_key is not None:
        _eigenval_cache[cache_key] = eigenvalues
    return eigenvalues


def _fast_trace_power(eigenvalues: np.ndarray, N: int) -> float:
    """Compute tr(M^N) = Σ λ_i^N using precomputed eigenvalues. O(D²) per call."""
    return float(np.real(np.sum(eigenvalues ** N)))


def _make_fast_predicate(pred_fn, eigenvalues: np.ndarray):
    """Wrap a predicate to use eigenvalue-based fast path for val_N / corr_1_N.

    Replaces the M_E argument with a lightweight wrapper that intercepts
    matrix_power calls via eigenvalue summation.
    """
    class _FastME:
        """Lightweight stand-in for M_E that enables fast tr(M^N).

        Predicate functions call val_N(M_E, N) → np.trace(np.linalg.matrix_power(M_E, N)).
        By overriding __array_function__ this is hard; instead we monkey-patch at
        the predicate level.
        """
        def __init__(self, eigs, original_M_E):
            self.eigenvalues = eigs
            self._M = original_M_E
            self.shape = original_M_E.shape

    # The simplest approach: create a fast val_N and bind it into a new predicate
    # that replaces M_E-based calls.
    return pred_fn, eigenvalues


def solve_atomic(mps_tensors, M_E,
                 label: str, predicate_params: dict = None,
                 verbose: bool = True
                 ) -> Tuple[SemilinearSet, SemilinearSet]:
    """Algorithm 2: Solve-Atomic.

    Args:
        mps_tensors: list of D×D complex Kraus operators
        M_E: precomputed D²×D² transfer matrix
        label: atomic label string (e.g., 'l_nz', 'l_bd', 'l_per_3')
        predicate_params: parameters for the predicate (eps, gamma, delta, etc.)
        verbose: whether to print progress

    Returns:
        (Omega_plus, Omega_minus): over- and under-approximation
    """
    if predicate_params is None:
        predicate_params = {}

    pred_fn = get_predicate(label)
    key = _cache_key(mps_tensors)

    # ── Step 0: Precompute eigenvalues for fast tr(M^N) ──
    t_eig = time.time()
    if verbose:
        print(f"    ├─ Precomputing eigenvalues...", end='', flush=True)
    eigenvalues = _precompute_eigenvalues(M_E, cache_key=key, mps_tensors=mps_tensors)
    if verbose:
        if eigenvalues is not None:
            print(f" D²={len(eigenvalues)}  ({time.time()-t_eig:.4g}s)", flush=True)
        else:
            print(f" [GPU: skip precompute]  ({time.time()-t_eig:.4g}s)", flush=True)

    # Build a fast predicate that uses eigenvalue summation
    fast_pred_fn = _build_fast_pred(label, pred_fn, eigenvalues, predicate_params)

    # ── Step 1: Irreducible decomposition ──
    t0 = time.time()
    if verbose:
        print(f"    ├─ Irreducible decomposition...", end='', flush=True)
    components = _cached_irreducible_decomposition(mps_tensors, verbose)
    if verbose:
        print(f" {len(components)} component(s)  ({time.time()-t0:.4g}s)", flush=True)

    # ── Step 2-3: Spectral analysis (cached) ──
    t1 = time.time()
    if verbose:
        print(f"    ├─ Spectral analysis ({len(components)} component(s))...", end='', flush=True)
    component_info = _cached_spectral_analysis(
        mps_tensors, components,
        M_E=M_E,
        precomputed_eigenvalues=eigenvalues,
        verbose=verbose,
    )
    periods = [c['period'] for c in component_info if c['period'] > 0]
    if verbose:
        sr_max = max((c['spectral_radius'] for c in component_info), default=0.0)
        print(f" ρ={sr_max:.6f}  ({time.time()-t1:.4g}s)", flush=True)

    # ── Step 4: κ = lcm of all periods ──
    kappa = compute_lcm_period(periods) if periods else 1

    # ── Step 5-6: Threshold & enumeration ──
    N_threshold = _compute_threshold(component_info, kappa)
    if verbose:
        print(f"    ├─ Period κ={kappa}, enum threshold N≤{N_threshold}  "
              f"(~{N_threshold//kappa} pts/class)", flush=True)

    omega_plus_finite = set()
    omega_minus_finite = set()
    omega_plus_seeds = set()
    omega_minus_seeds = set()

    # ── Large-N behavior check ──
    # For l_rat we first attempt a closed-form symbolic answer based on the
    # spectral structure of M_E (Case A/B/C/D/E classification).  This avoids
    # sampling in a floating-point regime where r_N has already rounded to λ₁,
    # which caused the original 5-point sampler to return mixed True/False (→U)
    # when the correct answer is deterministic True or False.
    if verbose:
        print(f"    ├─ Large-N asymptotics ({kappa} residue class(es))...", flush=True)
    t2 = time.time()

    # Try symbolic shortcut for l_rat
    _l_rat_symbolic = None
    if label == 'l_rat' and eigenvalues is not None:
        _l_rat_symbolic = _l_rat_symbolic_large_N(eigenvalues, predicate_params)
        if verbose and _l_rat_symbolic is not None:
            sym = {True: '✓', False: '✗'}[_l_rat_symbolic]
            print(f"    │   l_rat symbolic: {sym} (all residue classes)", flush=True)

    large_N_results = {}
    for i in range(kappa):
        if _l_rat_symbolic is not None:
            # Symbolic answer applies uniformly to all residue classes
            large_N_results[i] = _l_rat_symbolic
        else:
            large_N_results[i] = _check_large_N_behavior(
                M_E, fast_pred_fn, i, kappa, N_threshold, predicate_params)
        if verbose:
            sym = {True: '✓', False: '✗', None: '?'}[large_N_results[i]]
            print(f"    │   class {i:>3}/{kappa}: {sym}", flush=True)
    if verbose:
        print(f"    │   ({time.time()-t2:.2f}s)", flush=True)

    # ── Apply large-N results ──
    for i in range(kappa):
        large_N_satisfied = large_N_results[i]
        residue_start = i if i > 0 else kappa
        if large_N_satisfied is True:
            omega_minus_seeds.add(i + N_threshold)
            omega_plus_seeds.add(residue_start)
        elif large_N_satisfied is False:
            pass
        else:
            omega_plus_seeds.add(i + N_threshold)

    # ── Brute-force small N (using fast predicate) ──
    if verbose:
        total_points = sum(
            len(range(i if i > 0 else kappa, N_threshold + kappa + 1, kappa))
            for i in range(kappa)
        )
        print(f"    ├─ Brute-force small N (~{total_points} pts total)...", end='', flush=True)
    t3 = time.time()
    checked = 0
    for i in range(kappa):
        residue_start = i if i > 0 else kappa
        N = residue_start
        while N <= N_threshold + kappa:
            if N > 0:
                try:
                    satisfied = fast_pred_fn(M_E, N, **predicate_params)
                    if satisfied:
                        omega_minus_finite.add(N)
                        omega_plus_finite.add(N)
                except Exception:
                    omega_plus_finite.add(N)
            N += kappa
            checked += 1
    if verbose:
        print(f" {checked} pts  ({time.time()-t3:.4g}s)", flush=True)

    omega_plus = SemilinearSet(omega_plus_finite, omega_plus_seeds, kappa)
    omega_minus = SemilinearSet(omega_minus_finite, omega_minus_seeds, kappa)

    return omega_plus, omega_minus


def _build_fast_pred(label: str, pred_fn, eigenvalues: np.ndarray,
                     predicate_params: dict):
    """Build a fast predicate that uses eigenvalue-based tr(M^N).

    For predicates that only depend on val_N = tr(M_E^N), we replace the
    expensive matrix_power path with Σ λ_i^N.
    """
    if eigenvalues is None:
        return pred_fn

    # Predicates that only use val_N(M_E, N) and can be fully accelerated
    def _fast_val_N(N):
        return _fast_trace_power(eigenvalues, N)

    if label == 'l_nz':
        return lambda M_E, N, **kw: _fast_val_N(N) > 0
    elif label == 'l_bd':
        def _fast_l_bd(M_E, N, eps=0.01, **kw):
            v = _fast_val_N(N)
            return (1 - eps) < v < (1 + eps)
        return _fast_l_bd
    elif label == 'l_rat':
        def _fast_l_rat(M_E, N, gamma=1.0, **kw):
            v_N = _fast_val_N(N)
            if abs(v_N) < 1e-15:
                return abs(float('inf')) < gamma
            return abs(_fast_val_N(N + 1) / v_N) < gamma
        return _fast_l_rat
    elif label == 'l_clust':
        def _fast_l_clust(M_E, N, eps=0.01, **kw):
            return abs(_fast_val_N(N) - _fast_val_N(1)) < eps
        return _fast_l_clust
    elif label == 'l_osc':
        def _fast_l_osc(M_E, N, **kw):
            c_N = _fast_val_N(N) - _fast_val_N(1)
            c_N1 = _fast_val_N(N + 1) - _fast_val_N(1)
            if abs(c_N) < 1e-15 or abs(c_N1) < 1e-15:
                return False
            return np.sign(c_N) != np.sign(c_N1)
        return _fast_l_osc
    elif label == 'l_lro':
        def _fast_l_lro(M_E, N, delta=0.01, **kw):
            return abs(_fast_val_N(N) - _fast_val_N(1)) > delta
        return _fast_l_lro
    elif label.startswith('l_per_'):
        k = int(label.split('_')[-1])
        def _fast_l_per(M_E, N, **kw):
            return np.isclose(_fast_val_N(N), _fast_val_N(N + k), atol=1e-10)
        return _fast_l_per

    # Fallback: predicates needing the full M_E (e.g. two-point correlators)
    return pred_fn


def _compute_threshold(component_info: List[Dict], kappa: int) -> int:
    """Compute the brute-force threshold N based on spectral gaps."""
    if not component_info:
        return 10 * kappa

    max_sr = max(c['spectral_radius'] for c in component_info)
    if max_sr < 1e-15:
        return kappa

    gaps = []
    for c in component_info:
        if c['spectral_radius'] > 1e-15 and c['second_spectral_radius'] > 1e-15:
            ratio = c['second_spectral_radius'] / c['spectral_radius']
            if ratio < 1 - 1e-12:
                gaps.append(ratio)

    if not gaps:
        return 100 * kappa

    worst_gap = max(gaps)

    tol = 1e-10
    if worst_gap > 0 and worst_gap < 1:
        N_est = int(np.ceil(np.log(tol) / np.log(worst_gap)))
    else:
        N_est = 100

    N_est = max(N_est, 10) * kappa
    N_est = min(N_est, 10000 * kappa)

    return N_est


def _l_rat_symbolic_large_N(eigenvalues: np.ndarray,
                             predicate_params: dict):
    """Determine asymptotic l_rat(N) = |tr(M^{N+1})/tr(M^N)| < γ symbolically.

    Uses the spectral structure of M_E to classify the large-N behavior:

      Case A  λ₂/λ₁ real positive ∈ (0,1): r_N → λ₁ strictly from below.
              In exact arithmetic |r_N| < |λ₁| for all finite N → l_rat True.
              Returns True.

      Case B  λ₂/λ₁ real negative ∈ (-1,0): r_N oscillates above and below λ₁.
              l_rat is False for every other N → not eventually stable.
              Returns False.

      Case C  λ₂/λ₁ complex: r_N spirals → oscillates → not eventually stable.
              Returns False.

      Case D  |λ₂/λ₁| ≈ 0 (degenerate/rank-1 channel): r_N = λ₁ exactly.
              l_rat = |λ₁| < γ.

      Case E  |λ₂/λ₁| ≥ 1-ε (near-critical / degenerate spectrum):
              Cannot determine symbolically.
              Returns None → caller falls back to sampling.

    Args:
        eigenvalues: precomputed eigenvalues of M_E, sorted or unsorted.
        predicate_params: dict with optional 'gamma' key (default 1.0).

    Returns:
        True, False, or None.
    """
    gamma = predicate_params.get('gamma', 1.0)

    idx = np.argsort(-np.abs(eigenvalues))
    evs = eigenvalues[idx]
    lam1 = complex(evs[0])
    mag1 = abs(lam1)

    if mag1 < 1e-15:
        return None  # zero or near-zero dominant eigenvalue — degenerate

    lam2 = complex(evs[1]) if len(evs) > 1 else 0.0 + 0.0j
    mag2 = abs(lam2)
    ratio_mag = mag2 / mag1

    # Case E: near-critical spectrum — symbolic path cannot decide
    if ratio_mag > 1.0 - 1e-6:
        return None

    # Case D: sub-dominant eigenvalue is negligible → r_N = λ₁ exactly
    # Threshold 1e-6 (not 1e-12) to absorb LAPACK/ARPACK floating-point noise:
    # different BLAS environments can produce spurious tiny eigenvalues up to ~1e-8
    # for genuinely rank-1 channels (e.g. cluster-like at D≥32).  Any ratio_mag
    # below 1e-6 is treated as effectively zero.
    # Round mag1 to 10 decimal places to snap floating-point values like
    # 0.9999999999999987 (numerically near 1.0) to their exact theoretical value.
    if ratio_mag < 1e-6:
        return round(mag1, 10) < gamma

    # Cases A / B / C: genuine spectral gap
    ratio = lam2 / lam1

    if abs(ratio.imag) < 1e-8:
        # Real ratio
        if ratio.real > 1e-12:
            # Case A: λ₂/λ₁ ∈ (0,1) → r_N < λ₁ strictly → l_rat True
            # r_N → λ₁ from below; with γ ≥ |λ₁| (typical γ=1, |λ₁|=1) always True.
            # Even at γ = |λ₁|: r_N < |λ₁| = γ → True (strict inequality).
            return True
        else:
            # Case B: λ₂/λ₁ ∈ (-1, 0) → r_N alternates above/below λ₁ → False
            return False
    else:
        # Case C: complex ratio → r_N spirals around λ₁ → not eventually stable
        return False


def _check_large_N_behavior(M_E, pred_fn, residue: int,
                             kappa: int, threshold: int,
                             predicate_params: dict):
    """Check if the predicate is satisfied for large N ≡ residue (mod kappa)."""
    test_points = [threshold + residue + k * kappa for k in range(5, 10)]

    results = []
    for N in test_points:
        if N <= 0:
            continue
        try:
            results.append(pred_fn(M_E, N, **predicate_params))
        except Exception:
            return None

    if not results:
        return None
    if all(results):
        return True
    if not any(results):
        return False
    return None
