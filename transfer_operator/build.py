"""Construct the transfer matrix M_E from MPS tensors.

Three backend paths:
  - CPU: einsum-based accumulation via numpy BLAS tensordot (~1.5-2× over kron)
  - CUDA: single batched einsum across all Kraus ops (~3-8× @ D≥64) with
    OOM chunking fallback
  - MPS: MLX einsum-kron with mx.eval() at completion to cap graph depth
"""

import numpy as np
from typing import List

from utils.backend import (
    get_xp, to_numpy, to_backend, is_gpu_enabled, get_backend,
    complex_dtype, mlx_eval, mem_info,
)


_GEMM_THRESHOLD = 8   # use GEMM path when r > this


def _build_gemm(mps_tensors, D, dtype=np.complex64):
    """Build M_E via a single BLAS GEMM (Choi-matrix identity).

    M_E = Σ_k conj(A_k) ⊗ A_k
        = (conj(Q) @ Q.T).reshape(D,D,D,D).transpose(0,2,1,3).reshape(D²,D²)

    where Q is (D², r) with Q[:,k] = A_k.ravel().

    This replaces r individual D⁴-element kron allocations with one
    (D²,r)×(r,D²) BLAS call — typically 10-50× faster for large r.
    Memory: Q ≈ D²·r·8B (complex64) + M_E ≈ D⁴·8B.
    """
    D2 = D * D
    r = len(mps_tensors)
    Q = np.stack([np.asarray(A, dtype=dtype).ravel() for A in mps_tensors], axis=1)  # (D², r)
    temp = np.conj(Q) @ Q.T          # (D², D²) — single BLAS ZGEMM/CGEMM
    M_E = temp.reshape(D, D, D, D).transpose(0, 2, 1, 3).reshape(D2, D2)
    if not np.all(np.isfinite(M_E)):
        np.nan_to_num(M_E, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return M_E


def _build_cpu(mps_tensors, D):
    """CPU path: GEMM for large r, in-place kron for small r."""
    r = len(mps_tensors)
    if r > _GEMM_THRESHOLD:
        return _build_gemm(mps_tensors, D, dtype=np.complex128)

    dtype = np.complex128
    M_E = np.zeros((D * D, D * D), dtype=dtype)
    for A_k in mps_tensors:
        A = np.asarray(A_k, dtype=dtype)
        contrib = np.kron(np.conj(A), A)
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            contrib = np.nan_to_num(contrib, nan=0.0, posinf=0.0, neginf=0.0)
        M_E += contrib
    return M_E


def _build_cuda(mps_tensors, D):
    """CUDA path: single batched einsum over all Kraus ops.

    Stacks (r, D, D) → einsum('rab,rcd->racbd') → reshape+sum.
    Memory: r * D^4 * 16 bytes (complex128) or 8 bytes (complex64).
    Falls back to chunked loop when budget exceeds 70% of free VRAM.
    """
    import cupy as cp
    dtype = complex_dtype()
    bytes_per = 8 if dtype == cp.complex64 else 16

    r = len(mps_tensors)
    Ks = cp.stack([cp.asarray(K, dtype=dtype) for K in mps_tensors])  # (r, D, D)

    # Memory budget
    free, _ = cp.cuda.Device().mem_info
    budget = int(0.7 * free)
    needed = r * (D ** 4) * bytes_per

    if needed <= budget:
        # Single-shot batched einsum
        # contrib_i = conj(A_i) ⊗ A_i; we want Σ_i contrib_i.
        # einsum('rij,rkl->rikjl', conj(Ks), Ks).sum(axis=0).reshape(D², D²)
        result = cp.einsum('rij,rkl->ikjl', cp.conj(Ks), Ks)
        M_E = result.reshape(D * D, D * D)
        return M_E

    # OOM fallback: chunked accumulation
    chunk = max(1, budget // ((D ** 4) * bytes_per))
    M_E = cp.zeros((D * D, D * D), dtype=dtype)
    for i in range(0, r, chunk):
        Ks_chunk = Ks[i:i + chunk]  # (c, D, D)
        part = cp.einsum('rij,rkl->ikjl', cp.conj(Ks_chunk), Ks_chunk)
        M_E += part.reshape(D * D, D * D)
        del part
    return M_E


def _build_mps(mps_tensors, D):
    """MPS path: GEMM via numpy/Accelerate, wrap result as MLX array.

    Apple Silicon's Accelerate BLAS (CGEMM) is extremely fast for the
    (D², r) × (r, D²) matmul. Unified memory makes the final mx.array()
    wrap zero-copy.
    """
    import mlx.core as mx
    r = len(mps_tensors)
    if r > _GEMM_THRESHOLD:
        M_E = _build_gemm(mps_tensors, D, dtype=np.complex64)
    else:
        M_E = np.zeros((D * D, D * D), dtype=np.complex64)
        for A_k in mps_tensors:
            A = np.asarray(A_k, dtype=np.complex64)
            M_E += np.kron(np.conj(A), A)
        if not np.all(np.isfinite(M_E)):
            np.nan_to_num(M_E, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return mx.array(M_E)


def build_transfer_matrix(mps_tensors) -> np.ndarray:
    """Construct transfer matrix M_E = Σ_k conj(A_k) ⊗ A_k.

    Dispatches to one of three backend-specific implementations.

    Args:
        mps_tensors: list of D×D complex arrays

    Returns:
        D²×D² complex array (on active backend)
    """
    D = mps_tensors[0].shape[0]
    backend = get_backend()
    if backend == "cuda":
        return _build_cuda(mps_tensors, D)
    if backend == "mps":
        return _build_mps(mps_tensors, D)
    return _build_cpu(mps_tensors, D)


def build_operator_transfer_matrix(mps_tensors,
                                    O: np.ndarray) -> np.ndarray:
    """Construct the operator-inserted transfer matrix M_O = Σ_{k,k'} O[k,k'] conj(A_k) ⊗ A_{k'}.

    This is the "impurity" transfer matrix used to compute genuine two-point
    correlation functions via the sandwich formula.

    Args:
        mps_tensors: list of D×D complex arrays (d tensors total)
        O: d×d complex Hermitian operator in the physical (site) Hilbert space

    Returns:
        D²×D² complex array M_O (on active backend)
    """
    xp = get_xp()
    d = O.shape[0]
    D = mps_tensors[0].shape[0]
    assert len(mps_tensors) == d, (
        f"Number of MPS tensors ({len(mps_tensors)}) must match operator dimension ({d})"
    )
    backend = get_backend()
    if backend == "mps":
        # Handle MPS backend via numpy (cheap due to unified memory)
        # since operator-inserted is rarely hot path.
        import mlx.core as mx
        O_np = np.asarray(O, dtype=np.complex128)
        tensors_np = [np.asarray(A, dtype=np.complex128) for A in mps_tensors]
        M_O = np.zeros((D * D, D * D), dtype=np.complex128)
        for k in range(d):
            for kp in range(d):
                if abs(complex(O_np[k, kp])) > 1e-15:
                    contrib = np.einsum('ij,kl->ikjl', np.conj(tensors_np[k]),
                                        tensors_np[kp]).reshape(D * D, D * D)
                    M_O += O_np[k, kp] * contrib
        M_O = np.nan_to_num(M_O, nan=0.0, posinf=0.0, neginf=0.0)
        return mx.array(M_O)

    # CPU or CUDA path
    dtype = complex_dtype() if backend == "cuda" else np.complex128
    O_xp = xp.asarray(O, dtype=dtype)
    M_O = xp.zeros((D * D, D * D), dtype=dtype)
    for k in range(d):
        for kp in range(d):
            if abs(complex(O_xp[k, kp])) > 1e-15:
                Ak  = xp.asarray(mps_tensors[k],  dtype=dtype)
                Akp = xp.asarray(mps_tensors[kp], dtype=dtype)
                contrib = xp.einsum('ij,kl->ikjl', xp.conj(Ak), Akp).reshape(D * D, D * D)
                contrib = O_xp[k, kp] * contrib
                if backend == "cpu":
                    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
                        contrib = np.nan_to_num(contrib, nan=0.0, posinf=0.0, neginf=0.0)
                M_O += contrib
    return M_O
