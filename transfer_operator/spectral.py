"""Spectral analysis of transfer matrices: spectral radius, peripheral
eigenvalues, period, and second spectral radius.

Performance notes:
  - Eigenvalues are computed ONCE in run_experiment and passed in via
    ``precomputed_eigenvalues``; spectral_analysis itself does O(k) work.
  - For n > SPARSE_THRESHOLD, a sparse Krylov eigensolver (ARPACK) is used
    with an adaptive k (see _sparse_k).  D=64 (n=4096): ~3-6 s with k=60.
    D=128 (n=16384): ~47 s with k=30 (4 GB dense matrix, bandwidth-limited).
  - Matrix-free LinearOperator (_eigvals_matfree) is reserved for D ≥ 256
    (n ≥ 65536), where materialising M_E is infeasible.  For tensor-power
    models (r = r₀^t >> D) it is slower than dense due to O(r×D³) matvec.
  - Falls back to scipy.linalg.eigvals (full dense) → numpy.linalg.eigvals
    if the sparse solver fails.
"""

import numpy as np
from typing import Tuple, List, Optional
from math import gcd

from utils.backend import get_xp, to_numpy

# Matrices larger than this threshold use the sparse Krylov solver.
_SPARSE_THRESHOLD = 512   # n × n elements; i.e. D ≥ ~23  → M_E ≥ 512×512

# When n exceeds this, prefer the matrix-free LinearOperator over dense ARPACK.
# The matfree path wins when r (# Kraus ops) < D/2.  For tensor-power models
# (r = r₀^t, D = 2^t) r >> D so dense is still faster for D ≤ 128.
# Threshold set to D=256 (n=65536) where the dense 16 GB matrix is infeasible.
_MATFREE_THRESHOLD = 65536   # n ≥ this → use Kraus-based LinearOperator


# ── Eigenvalue solvers ──────────────────────────────────────────────────────

def _matvec_from_kraus(Ks: np.ndarray, v: np.ndarray, D: int) -> np.ndarray:
    """Compute M_E @ v without materialising the D²×D² matrix.

    Derivation: M_E = Σ_s conj(A_s) ⊗ A_s, so
        (M_E @ v)[i*D+k] = (Σ_s A_s @ V.T @ A_s†)[k, i]
    where V[j,l] = v[j*D+l] and A_s† = conj(A_s).T.

    Cost per matvec: O(r × D³) vs O(D⁴) for dense — ~58× faster at D=128.

    Args:
        Ks: (r, D, D) numpy array of Kraus operators
        v:  (D²,) numpy complex vector
        D:  bond dimension
    """
    V = v.reshape(D, D)               # V[j, l] = v[j*D+l]
    KsH = np.conj(Ks).transpose(0, 2, 1)   # (r, D, D), each A_s†
    # Batched: A_s @ V.T  →  (r, D, D)
    KsVT = np.matmul(Ks, V.T)
    # Batched: (A_s @ V.T) @ A_s†  →  (r, D, D)
    C_batch = np.matmul(KsVT, KsH)
    C = C_batch.sum(axis=0)            # (D, D)
    return C.T.ravel()


def _eigvals_matfree(mps_tensors, D: int, k: int, tol: float) -> np.ndarray:
    """Eigenvalues of M_E via matrix-free ARPACK LinearOperator.

    Never materialises M_E; each matvec uses the Kraus-operator formula.
    KsH is precomputed once outside the closure to avoid per-matvec allocations.

    Note: this path is only faster than dense ARPACK when r < D/2 (i.e., the
    number of Kraus operators is small).  For tensor-power models (r = r₀^t,
    D = 2^t) with large r, the dense path is preferred — use _MATFREE_THRESHOLD
    to gate correctly.
    """
    from scipy.sparse.linalg import eigs as sp_eigs, LinearOperator
    r = len(mps_tensors)
    Ks = np.stack([to_numpy(A).astype(np.complex128) for A in mps_tensors])
    # Precompute conjugate-transpose once — avoids 72 MB allocation per matvec
    KsH = np.conj(Ks).transpose(0, 2, 1).copy()   # contiguous (r, D, D)
    n = D * D

    def mv(v):
        V = v.reshape(D, D)
        KsVT = np.matmul(Ks, V.T)          # (r, D, D) — batched BLAS
        C_batch = np.matmul(KsVT, KsH)     # (r, D, D)
        return C_batch.sum(axis=0).T.ravel()

    op = LinearOperator((n, n), matvec=mv, dtype=np.complex128)
    k_req = min(k, n - 2)
    try:
        vals = sp_eigs(op, k=k_req, which='LM', return_eigenvectors=False,
                       tol=max(tol * 1e-2, 1e-10), maxiter=n * 5)
        return vals.astype(np.complex128)
    except Exception:
        # Fall back to dense if LinearOperator fails
        M_np = sum(np.kron(np.conj(to_numpy(A)), to_numpy(A))
                   for A in mps_tensors).astype(np.complex128)
        return _eigvals_full(M_np)


def _sparse_k(n: int) -> int:
    """Number of eigenvalues to request from ARPACK, scaled to matrix size.

    For large matrices (D≥64, n≥4096) requesting 120 eigenvalues makes
    ARPACK take hundreds of seconds. We only need enough to identify:
      - spectral radius ρ  (top 1)
      - period p           (peripheral eigs, at most ~20 for physical models)
      - second spectral radius ρ₂  (top few non-peripheral)
    Adaptive k keeps convergence fast while covering edge cases.
    """
    if n >= 16384:   # D=128
        return 30
    if n >= 4096:    # D=64
        return 60
    return min(120, n - 2)


def _eigvals_sparse(M_np: np.ndarray, tol: float) -> np.ndarray:
    """Return dominant eigenvalues via scipy sparse Krylov (ARPACK).

    Requests an adaptive k eigenvalues (see _sparse_k) to keep runtime
    bounded at large D. Falls back to full dense eigvals on any failure.
    """
    n = M_np.shape[0]
    k = _sparse_k(n)
    try:
        from scipy.sparse.linalg import eigs as sp_eigs
        vals = sp_eigs(
            M_np.astype(np.complex128),
            k=k,
            which='LM',
            return_eigenvectors=False,
            tol=max(tol * 1e-2, 1e-12),
            maxiter=n * 10,
        )
        return vals.astype(np.complex128)
    except Exception:
        return _eigvals_full(M_np)


def _eigvals_full(M_np: np.ndarray) -> np.ndarray:
    """Full eigenvalue decomposition: scipy first, numpy fallback."""
    try:
        from scipy.linalg import eigvals as scipy_eigvals
        return scipy_eigvals(M_np, check_finite=False).astype(np.complex128)
    except Exception:
        return np.linalg.eigvals(M_np).astype(np.complex128)


def _compute_eigvals(M_np: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Choose sparse or full solver based on matrix size."""
    if M_np.shape[0] > _SPARSE_THRESHOLD:
        return _eigvals_sparse(M_np, tol)
    return _eigvals_full(M_np)


# ── Public API ──────────────────────────────────────────────────────────────

def spectral_analysis(M_E, tol: float = 1e-10,
                      precomputed_eigenvalues: np.ndarray = None,
                      mps_tensors=None,
                      ) -> Tuple[float, int, np.ndarray, float]:
    """Perform spectral analysis on a transfer matrix block.

    Args:
        M_E: D²×D² (or smaller) transfer matrix of an irreducible component
             (numpy or cupy array).  May be None if precomputed_eigenvalues
             is provided.
        tol: numerical tolerance for identifying peripheral eigenvalues
        precomputed_eigenvalues: if provided, skip the eigval decomposition
             and use these values directly (numpy complex array).
        mps_tensors: original Kraus operators (list of D×D arrays).  When
             provided and the matrix is large (n ≥ _MATFREE_THRESHOLD), the
             matrix-free LinearOperator path is used instead of materialising
             the full D²×D² matrix for ARPACK.

    Returns:
        spectral_radius: ρ
        period:          p (number of peripheral eigenvalues)
        peripheral_eigenvalues: numpy array of peripheral eigenvalues
        second_spectral_radius: largest |λ| among non-peripheral eigenvalues
    """
    if precomputed_eigenvalues is not None:
        eigenvalues = np.asarray(precomputed_eigenvalues, dtype=np.complex128)
    elif M_E is None and mps_tensors is not None:
        # Pure matfree path: caller has Kraus ops but no materialised matrix
        D = mps_tensors[0].shape[0]
        n = D * D
        k = _sparse_k(n)
        eigenvalues = _eigvals_matfree(mps_tensors, D, k, tol)
    else:
        # Always compute eigenvalues on CPU; GPU geev not universally stable.
        M_np = to_numpy(M_E) if not isinstance(M_E, np.ndarray) else np.asarray(M_E)
        n = M_np.shape[0]
        if n >= _MATFREE_THRESHOLD and mps_tensors is not None:
            D = int(round(n ** 0.5))
            k = _sparse_k(n)
            eigenvalues = _eigvals_matfree(mps_tensors, D, k, tol)
        else:
            eigenvalues = _compute_eigvals(M_np, tol)

    abs_eigs = np.abs(eigenvalues)
    spectral_radius = float(np.max(abs_eigs))

    if spectral_radius < tol:
        return 0.0, 1, np.array([]), 0.0

    # Peripheral eigenvalues: |λ| ≈ ρ
    peripheral_mask = np.abs(abs_eigs - spectral_radius) < tol * spectral_radius
    peripheral = eigenvalues[peripheral_mask]

    # Determine period from peripheral eigenvalue phases
    period = _determine_period(peripheral, spectral_radius, tol)

    # Second spectral radius: max |λ| among non-peripheral eigenvalues
    non_peripheral = eigenvalues[~peripheral_mask]
    second_sr = float(np.max(np.abs(non_peripheral))) if len(non_peripheral) > 0 else 0.0

    return spectral_radius, period, peripheral, second_sr


# ── Period detection ────────────────────────────────────────────────────────

def _determine_period(peripheral: np.ndarray, rho: float,
                      tol: float = 1e-10) -> int:
    """Determine the period p from peripheral eigenvalues.

    Peripheral eigenvalues should be ρ·exp(2πi·k/p) for k=0,...,p-1.
    """
    if len(peripheral) <= 1:
        return 1

    # Normalize phases to [0, 1)
    phases = np.angle(peripheral) / (2 * np.pi)
    phases = np.mod(phases, 1.0)
    phases = np.sort(phases)

    # The period p is the number of distinct equally-spaced phases
    p = len(peripheral)

    # Verify: phases should be multiples of 1/p
    expected = np.arange(p) / p
    # Find best rotation to match
    for shift in phases:
        shifted = np.sort(np.mod(phases - shift, 1.0))
        if np.allclose(shifted, expected, atol=tol):
            return p

    # Fallback: lcm of the orders of the phases as roots of unity.
    # 0 means "not periodic": some peripheral phase is not a root of unity
    # (possible for a reducible E, whose cross blocks A^(m) (x) conj(A^(n))
    # carry phases e^{i phi} of blocks that agree up to a phase).
    q = peripheral_phase_period(peripheral, tol=max(tol, _PHASE_TOL))
    return 0 if q is None else q


_PHASE_TOL = 1e-8     # tolerance on a phase theta/2pi in [0, 1)
_PHASE_QMAX = 64      # largest root-of-unity order accepted


def _root_of_unity_order(phase: float, tol: float = _PHASE_TOL,
                         qmax: int = _PHASE_QMAX):
    """Smallest q <= qmax with q*phase within q*tol of an integer, else None."""
    for q in range(1, qmax + 1):
        x = phase * q
        if abs(x - round(x)) < q * tol:
            return q
    return None


def peripheral_phase_period(peripheral: np.ndarray, tol: float = _PHASE_TOL,
                            qmax: int = _PHASE_QMAX):
    """Period of the peripheral part of tr(M^N), from the peripheral eigenvalues.

    Each peripheral eigenvalue is rho * e^{2 pi i theta}.  If every theta is a
    root-of-unity phase k/q, the peripheral part of tr(M^N) / rho^N is periodic
    in N with period lcm(q); return it.  Otherwise return None (no period).

    Pass the peripheral eigenvalues of the *whole* transfer matrix M_E, not of
    its diagonal blocks: cross blocks between irreducible components can add
    peripheral eigenvalues with new phases.
    """
    peripheral = np.asarray(peripheral)
    if len(peripheral) == 0:
        return 1
    phases = np.mod(np.angle(peripheral) / (2 * np.pi), 1.0)
    period = 1
    for t in phases:
        q = _root_of_unity_order(float(t), tol, qmax)
        if q is None:
            return None
        period = period * q // gcd(period, q)
    return period


def peripheral_eigenvalues(eigenvalues: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Eigenvalues whose modulus equals the spectral radius (relative tol)."""
    eigenvalues = np.asarray(eigenvalues, dtype=np.complex128)
    if len(eigenvalues) == 0:
        return eigenvalues
    a = np.abs(eigenvalues)
    rho = float(np.max(a))
    if rho < tol:
        return eigenvalues[:0]
    return eigenvalues[np.abs(a - rho) < tol * rho]


def second_spectral_radius_from_eigdecomp(
        M_E, peripheral_eigenvals: np.ndarray,
        tol: float = 1e-10) -> float:
    """Compute second spectral radius by projecting out peripheral eigenspace.

    Args:
        M_E: transfer matrix (numpy or cupy)
        peripheral_eigenvals: peripheral eigenvalues to remove
        tol: tolerance

    Returns:
        second spectral radius
    """
    M_np = to_numpy(M_E) if not isinstance(M_E, np.ndarray) else M_E
    eigenvalues, eigvecs = np.linalg.eig(M_np)
    rho = float(np.max(np.abs(eigenvalues)))

    M_reduced = M_np.copy()
    for i, lam in enumerate(eigenvalues):
        if abs(abs(lam) - rho) < tol * rho:
            v = eigvecs[:, i]
            v_norm = v / (v.conj() @ v)
            M_reduced -= lam * np.outer(v, v_norm.conj())

    reduced_eigs = np.linalg.eigvals(M_reduced)
    return float(np.max(np.abs(reduced_eigs)))


def compute_lcm_period(periods: List[int]) -> int:
    """Compute LCM of a list of periods."""
    from math import gcd
    from functools import reduce
    def lcm(a, b):
        return a * b // gcd(a, b)
    return reduce(lcm, periods, 1)
