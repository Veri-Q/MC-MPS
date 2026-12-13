"""Algorithm 2: Solve-Atomic — evidence set approximation for atomic formulas.

Given MPS tensors {A_k} and an atomic label ℓ, compute over/under-approximation
of the set { N : |ψ_N⟩ ⊨ ℓ }.

Large N is decided from the spectrum of the whole transfer matrix M_E (so the
cross blocks between irreducible components are included): per residue class
N ≡ i (mod K) the exact leading term of every quantity the label reads, with
an explicit bound on the rest (checker.asymptotics).  K starts at the period
of the peripheral phases and is refined by the period of the next layer when
a class degenerates.  A class whose verdict cannot be derived (aperiodic first
non-cancelling layer, boundary limit, threshold beyond the cap) goes to Ω⁺
only.  No sampling.  The irreducible decomposition is no longer needed here.
"""

import time
import numpy as np
from typing import Tuple, List, Dict
from math import gcd
from functools import reduce

from logic.semilinear import SemilinearSet
from logic.predicates import get_predicate, val_N
from transfer_operator.irreducible import irreducible_decomposition
from utils.backend import to_numpy, get_backend
from checker.asymptotics import Layers, PMAX, _lcm
from checker.label_analysis import (ValAnalysis, CorrAnalysis, Refine, VAL_LABELS,
                                    T, F, U)


# ── Per-experiment caches (keyed by tensor identity) ──
# All three caches share the same key and are cleared together between experiments.
_irred_cache:    Dict[int, List[Tuple]]  = {}  # irreducible decomposition
_eigenval_cache: Dict[int, np.ndarray]   = {}  # M_E eigenvalues
_spectral_cache: Dict[int, List[Dict]]   = {}  # unused, kept for API
_full_eig_cache: Dict[int, np.ndarray]   = {}  # complete spectrum of M_E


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
    _full_eig_cache.clear()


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



_FULL_EIG_MAX_N = 4096    # compute the complete spectrum of M_E up to D = 64
_NCAP = 200_000           # largest certified threshold searched
_WORK_CAP = 2_000_000_000 # eigenvalue x length evaluations allowed for small N
_U_PTS = 100              # small-N points per undecided class


def _spectrum(M_E, eigenvalues, key):
    """(eigenvalues, n_total): complete when n <= 4096, else ARPACK's top part."""
    M_np = to_numpy(M_E) if not isinstance(M_E, np.ndarray) else np.asarray(M_E)
    n = M_np.shape[0]
    if eigenvalues is not None and len(eigenvalues) == n:
        return np.asarray(eigenvalues), n
    if n <= _FULL_EIG_MAX_N:
        if key not in _full_eig_cache:
            _full_eig_cache[key] = np.linalg.eigvals(M_np).astype(np.complex128)
        return _full_eig_cache[key], n
    if eigenvalues is None:
        from transfer_operator.spectral import _compute_eigvals
        eigenvalues = _compute_eigvals(M_np)
    return np.asarray(eigenvalues), n


def _residue_start(i, K, min_N):
    N = i if i > 0 else K
    while N < min_N:
        N += K
    return N


def _threshold(an, ld, verdict, start, K):
    """Least N0 = start + mK with coarse verdict == verdict (then for all larger)."""
    want = T if verdict == 'T' else F
    m_hi = max((_NCAP - start) // K, 0)
    if an.coarse(ld, start + m_hi * K) != want:
        return None
    lo, hi = 0, m_hi
    while lo < hi:
        mid = (lo + hi) // 2
        if an.coarse(ld, start + mid * K) == want:
            hi = mid
        else:
            lo = mid + 1
    for extra in (1, 2, 3):                       # sanity: stays decided
        if an.coarse(ld, start + (lo + extra) * K) != want:
            return None
    return start + lo * K


def solve_atomic(mps_tensors, M_E,
                 label: str, predicate_params: dict = None,
                 verbose: bool = True
                 ) -> Tuple[SemilinearSet, SemilinearSet]:
    """Algorithm 2: Solve-Atomic.

    Returns (Omega_plus, Omega_minus): over- and under-approximation of
    { N >= 1 : |psi_N> |= label }.
    """
    if predicate_params is None:
        predicate_params = {}
    params = dict(predicate_params)
    pred_fn = get_predicate(label)
    key = _cache_key(mps_tensors)
    t0 = time.time()

    eig0 = _precompute_eigenvalues(M_E, cache_key=key, mps_tensors=mps_tensors)
    eigs, n_total = _spectrum(M_E, eig0, key)
    M_np = to_numpy(M_E) if not isinstance(M_E, np.ndarray) else np.asarray(M_E)

    an = None
    if label in VAL_LABELS or label.startswith('l_per_'):
        layers = Layers(eigs, n_total)
        v1 = float(np.real(np.trace(M_np)))
        an = ValAnalysis(label, params, layers, v1)
        point = an.point
        n_eval = len(eigs)
    else:
        try:
            if n_total > 1024:
                raise np.linalg.LinAlgError('too large to diagonalise')
            an = CorrAnalysis(label, params, M_np, pred_fn)
        except (np.linalg.LinAlgError, KeyError, ValueError) as e:
            if verbose:
                print(f"    ├─ {label}: large N undecided ({e})", flush=True)
            an = None
        point = an.point if an is not None else None
        n_eval = n_total

    # ── residue classes, refined layer by layer ──
    K = an.layers.top_period() if an is not None else 1
    stuck = set()
    while True:
        leads, refine = {}, 1
        for i in range(K):
            if an is None or i in stuck:
                continue
            try:
                leads[i] = an.leads(i, K)
            except Refine as r:
                refine = _lcm(refine, r.p)
        if refine == 1:
            break
        K2 = _lcm(K, refine)
        if K2 > PMAX:
            stuck = {i for i in range(K) if i not in leads}
            break
        K = K2

    min_N = an.min_N if an is not None else 1
    verdicts, thresholds = {}, {}
    for i in range(K):
        if i not in leads:
            verdicts[i] = 'U'
            continue
        v = an.limit(leads[i])
        if v in ('T', 'F'):
            N0 = _threshold(an, leads[i], v, _residue_start(i, K, min_N), K)
            if N0 is None or N0 * max(n_eval, 1) > _WORK_CAP:
                v = 'U'
            else:
                thresholds[i] = N0
        verdicts[i] = v

    # ── small N: exact values (intervals for a partial spectrum) ──
    om_plus_fin, om_minus_fin = set(), set()
    om_plus_seeds, om_minus_seeds = set(), set()
    for i in range(K):
        start = _residue_start(i, K, 1)
        if verdicts[i] == 'U':
            stop = start + _U_PTS * K
        else:
            stop = thresholds[i]
        Ns = np.arange(start, stop, K)
        if len(Ns):
            if point is None:
                codes = np.full(len(Ns), U, dtype=np.int8)
            else:
                codes = np.concatenate([point(Ns[a:a + 4096]) for a in range(0, len(Ns), 4096)])
            for N, c in zip(Ns.tolist(), codes.tolist()):
                if c == T:
                    om_minus_fin.add(N)
                    om_plus_fin.add(N)
                elif c == U:
                    om_plus_fin.add(N)
        if verdicts[i] == 'T':
            om_minus_seeds.add(stop)
            om_plus_seeds.add(stop)
        elif verdicts[i] == 'U':
            om_plus_seeds.add(stop)

    if verbose:
        cnt = {x: sum(1 for v in verdicts.values() if v == x) for x in 'TFU'}
        print(f"    ├─ {label}: K={K}  classes T/F/U = {cnt['T']}/{cnt['F']}/{cnt['U']}  "
              f"max threshold {max(thresholds.values(), default=0)}  "
              f"({time.time() - t0:.3g}s)", flush=True)

    return (SemilinearSet(om_plus_fin, om_plus_seeds, K),
            SemilinearSet(om_minus_fin, om_minus_seeds, K))
