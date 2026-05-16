"""Auxiliary helper functions for the MPS model checking framework."""

import numpy as np
from typing import List

from utils.backend import get_xp, to_numpy


def verify_cptp(kraus_ops: List[np.ndarray], tol: float = 1e-10) -> bool:
    """Verify trace-preserving condition: Σ_k K_k† K_k = I.

    Uses errstate + nan_to_num to handle sparse/nilpotent Kraus operators
    (e.g. AKLT t=4 produces 81 rank-1 matrices) that can trigger NumPy
    BLAS divide-by-zero / overflow warnings for degenerate complex matmul.
    """
    xp = get_xp()
    D = kraus_ops[0].shape[0]
    total = xp.zeros((D, D), dtype=xp.complex128)
    for K in kraus_ops:
        K_xp = xp.asarray(K, dtype=xp.complex128)
        if xp is np:
            with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
                contrib = xp.conj(K_xp).T @ K_xp
                contrib = np.nan_to_num(contrib, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            contrib = xp.conj(K_xp).T @ K_xp
        total += contrib
    total_np = to_numpy(total)
    return np.allclose(total_np, np.eye(D), atol=tol)


def verify_cp(kraus_ops: List[np.ndarray]) -> bool:
    """Verify complete positivity: check that Choi matrix is PSD."""
    xp = get_xp()
    D = kraus_ops[0].shape[0]
    choi = xp.zeros((D * D, D * D), dtype=xp.complex128)
    for K in kraus_ops:
        K_xp = xp.asarray(K, dtype=xp.complex128)
        vec_K = K_xp.flatten()
        choi += xp.outer(vec_K, xp.conj(vec_K))
    # eigvalsh on cupy works the same way
    eigenvalues = to_numpy(xp.linalg.eigvalsh(choi))
    return np.all(eigenvalues > -1e-10)


def matrix_power_trace(M, N: int) -> complex:
    """Compute tr(M^N) efficiently using eigendecomposition for large N."""
    xp = get_xp()
    M_xp = xp.asarray(M)
    if N <= 0:
        return M_xp.shape[0]  # tr(I)
    if N <= 10:
        return complex(xp.trace(xp.linalg.matrix_power(M_xp, N)))
    # For large N, use eigendecomposition: tr(M^N) = Σ λ_i^N
    eigenvalues = xp.linalg.eigvals(M_xp)
    return complex(xp.sum(eigenvalues ** N))


def normalize_mps_tensors(tensors: List[np.ndarray]) -> List[np.ndarray]:
    """Normalize MPS tensors so that the transfer operator has spectral radius 1."""
    xp = get_xp()
    from transfer_operator.build import build_transfer_matrix
    from transfer_operator.spectral import spectral_analysis

    M_E = build_transfer_matrix(tensors)
    sr, _, _, _ = spectral_analysis(M_E)

    if sr < 1e-15:
        return tensors

    scale = 1.0 / np.sqrt(sr)
    return [scale * xp.asarray(A) for A in tensors]


def example1_tensors() -> List[np.ndarray]:
    """Construct the specific Example 1 from the paper.

    d=3, D=4 with specific α coefficients.

    NOTE: These tensors are CP but NOT trace-preserving (CPTP).
    Σ A_k† A_k ≠ I. This matches the paper's example which uses
    non-normalized states (as noted by Reviewer C). The MPS is still
    valid but the induced state |ψ_N⟩ is not normalized.

    Returns:
        list of 3 matrices, each 4×4 complex
    """
    s3 = np.sqrt(3.0)
    s2 = np.sqrt(2.0)

    alpha1 = s3 / 6.0 + s2 / 4.0
    alpha2 = -s3 / 6.0 + s2 / 4.0
    alpha3 = s3 * 1j / 6.0 + s2 / 4.0
    alpha4 = -s3 * 1j / 6.0 + s2 / 4.0
    alpha5 = s3 / 6.0
    alpha6 = -s3 / 6.0

    A1 = np.zeros((4, 4), dtype=complex)
    A1[0, 0] = alpha1
    A1[1, 1] = alpha2
    A1[2, 2] = alpha3
    A1[3, 3] = alpha4

    A2 = np.zeros((4, 4), dtype=complex)
    A2[0, 1] = alpha5
    A2[2, 3] = alpha6

    A3 = np.zeros((4, 4), dtype=complex)
    A3[1, 0] = alpha5
    A3[3, 2] = alpha6

    return [A1, A2, A3]
