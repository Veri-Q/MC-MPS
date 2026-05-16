"""MLX numpy-like shim for Apple Silicon (MPS backend).

MLX is Apple's array framework optimized for M-series chips. It exposes a
numpy-like API but lacks a few pieces we rely on (kron, matrix_power,
linalg.eigvals). This module fills the gaps.

Design:
  - Re-export the MLX functions that map 1:1 to numpy.
  - Implement kron via einsum (MLX has einsum; no native kron).
  - Implement matrix_power via repeated squaring with periodic mx.eval()
    to prevent lazy-graph blowup.
  - linalg.eigvals raises NotImplementedError: callers must route eigen-
    decomposition through utils.backend.cpu_xp() (numpy/Accelerate LAPACK).
"""
from __future__ import annotations

import numpy as np

try:
    import mlx.core as mx
except ImportError as e:
    raise ImportError(
        "utils/backend_mlx.py imported but MLX is not installed.\n"
        "  pip install mlx"
    ) from e


# ── Direct re-exports (numpy-compatible names) ──
matmul = mx.matmul
stack = mx.stack
concatenate = mx.concatenate
conj = mx.conjugate if hasattr(mx, "conjugate") else mx.conj
transpose = mx.transpose
einsum = mx.einsum
zeros = mx.zeros
ones = mx.ones
eye = mx.eye
reshape = mx.reshape
sum = mx.sum  # noqa: A001
abs = mx.abs  # noqa: A001
diag = mx.diag
array = mx.array
asarray = mx.array
trace = mx.trace if hasattr(mx, "trace") else None


# Dtypes
complex64 = getattr(mx, "complex64", None)
complex128 = getattr(mx, "complex64", None)  # MLX often lacks c128; alias to c64
float32 = mx.float32
float64 = mx.float32  # MLX is float32-native on Apple Silicon


# ── kron via einsum ──
def kron(A, B):
    """Kronecker product via einsum.

    A: (m, n)    B: (p, q)  →  (m*p, n*q)
    """
    m, n = A.shape
    p, q = B.shape
    # 'ij,kl->ikjl' then reshape to (m*p, n*q)
    return mx.einsum("ij,kl->ikjl", A, B).reshape(m * p, n * q)


# ── matrix_power via repeated squaring ──
def matrix_power(A, n: int):
    """A^n via repeated squaring. Inserts mx.eval() every 4 squarings."""
    if n < 0:
        raise ValueError("Negative powers not supported.")
    if n == 0:
        return eye(A.shape[0], dtype=A.dtype)
    result = None
    base = A
    count = 0
    while n > 0:
        if n & 1:
            result = base if result is None else matmul(result, base)
        n >>= 1
        if n > 0:
            base = matmul(base, base)
            count += 1
            if count % 4 == 0:
                mx.eval(base)
                if result is not None:
                    mx.eval(result)
    return result


# ── linalg submodule (eigvals NotImplemented; QR NotImplemented) ──
class _LinalgShim:
    @staticmethod
    def eigvals(M):  # noqa: D401
        raise NotImplementedError(
            "MLX does not support eigvals. Route eigendecomposition through "
            "utils.backend.cpu_xp() (numpy) instead."
        )

    @staticmethod
    def eig(M):
        raise NotImplementedError(
            "MLX does not support eig. Route eigendecomposition through "
            "utils.backend.cpu_xp() (numpy) instead."
        )

    @staticmethod
    def qr(M, mode: str = "reduced"):
        raise NotImplementedError(
            "MLX does not support qr. Route QR through utils.backend.cpu_xp() "
            "(numpy) instead."
        )

    @staticmethod
    def norm(a, ord=None, axis=None):
        # MLX may or may not have linalg.norm depending on version.
        if hasattr(mx, "linalg") and hasattr(mx.linalg, "norm"):
            return mx.linalg.norm(a, ord=ord, axis=axis)
        # Fallback: manual Frobenius
        sq = mx.abs(a) ** 2
        if axis is None:
            return mx.sqrt(mx.sum(sq))
        return mx.sqrt(mx.sum(sq, axis=axis))


linalg = _LinalgShim()


# ── eval passthrough ──
def eval(*arrays):  # noqa: A001
    """Force MLX lazy evaluation."""
    mx.eval(*arrays)


# ── numpy-compat helpers ──
def nan_to_num(a, nan=0.0, posinf=None, neginf=None):
    """MLX lacks nan_to_num. Route via numpy (unified memory → cheap)."""
    return mx.array(np.nan_to_num(np.array(a, copy=False), nan=nan, posinf=posinf, neginf=neginf))
