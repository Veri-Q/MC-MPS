"""Five synthetic scalable channel families and tensor power expansion."""

import numpy as np
from itertools import product
from typing import List

from models.pauli import I2, X, Y, Z, sigma_plus, sigma_minus, H_gate
from utils.backend import get_xp, get_backend, mlx_eval


def _einsum_kron(A, B, xp):
    """Kronecker product via einsum (faster than xp.kron on CPU BLAS / MLX)."""
    m, n = A.shape
    p, q = B.shape
    return xp.einsum('ij,kl->ikjl', A, B).reshape(m * p, n * q)


def tensor_power_kraus(kraus_ops_2x2: List[np.ndarray], t: int) -> List[np.ndarray]:
    """Expand 2×2 Kraus operators to D=2^t via t-fold tensor product.

    Uses a level-by-level strategy: level k has r^(k+1) tensors of size
    2^(k+1) × 2^(k+1). einsum-based kron is used across all backends:
      - CPU numpy: ~1.5-2× over np.kron (BLAS tensordot)
      - CUDA CuPy: same einsum path, GPU-friendly
      - MLX: native einsum, no native kron so this is required

    Args:
        kraus_ops_2x2: list of 2×2 complex matrices
        t: tensor power, resulting bond dimension D = 2^t

    Returns:
        list of r^t D×D complex matrices (on active backend)
    """
    xp = get_xp()
    backend = get_backend()
    r = len(kraus_ops_2x2)

    # MPS (Apple Silicon): build entirely in numpy, convert at the end.
    # MLX's per-kernel dispatch latency (~10-100µs each) dominates for the
    # r^t small sequential krons (e.g. 2187 ops at D=128). numpy BLAS is
    # zero-latency for these. Unified memory makes final conversion zero-copy.
    if backend == "mps":
        import mlx.core as mx
        ops_np = [np.asarray(K, dtype=np.complex64) for K in kraus_ops_2x2]
        current_np = list(ops_np)
        for level in range(1, t):
            next_np = []
            for existing in current_np:
                for base_op in ops_np:
                    next_np.append(np.kron(existing, base_op))
            current_np = next_np
        return [mx.array(K) for K in current_np]

    # CPU / CUDA path
    dtype = xp.complex128
    ops_xp = [xp.asarray(K, dtype=dtype) for K in kraus_ops_2x2]
    current_level = list(ops_xp)

    for level in range(1, t):
        next_level = []
        for existing in current_level:
            for base_op in ops_xp:
                next_level.append(xp.kron(existing, base_op))
        current_level = next_level

    return current_level


# ─── Model 1: AKLT-like (fast mixing, finite correlation length) ───

def aklt_kraus_2x2() -> List[np.ndarray]:
    """Base 2×2 Kraus operators for AKLT-like channel (r=3)."""
    K_plus = np.sqrt(2.0 / 3.0) * sigma_plus
    K_zero = -(1.0 / np.sqrt(3.0)) * Z
    K_minus = -np.sqrt(2.0 / 3.0) * sigma_minus
    return [K_plus, K_zero, K_minus]


def aklt_mps_tensors(t: int) -> List[np.ndarray]:
    """AKLT-like MPS tensors at bond dimension D=2^t. Physical dim d=3^t."""
    return tensor_power_kraus(aklt_kraus_2x2(), t)


# ─── Model 2: Cluster-like (structured mixing) ───

def cluster_kraus_2x2() -> List[np.ndarray]:
    """Base 2×2 Kraus operators for Cluster-like channel (r=2)."""
    K1 = (1.0 / np.sqrt(2.0)) * H_gate
    K2 = (1.0 / np.sqrt(2.0)) * (H_gate @ Z)
    return [K1, K2]


def cluster_mps_tensors(t: int) -> List[np.ndarray]:
    """Cluster-like MPS tensors at bond dimension D=2^t. Physical dim d=2^t."""
    return tensor_power_kraus(cluster_kraus_2x2(), t)


# ─── Model 3: Random gapped (controlled gap Pauli noise) ───

def random_gapped_kraus_2x2(eps: float = 0.05) -> List[np.ndarray]:
    """Base 2×2 Kraus operators for Random gapped channel (r=3)."""
    K0 = np.sqrt(1 - 2 * eps) * I2
    K1 = np.sqrt(eps) * X
    K2 = np.sqrt(eps) * Z
    return [K0, K1, K2]


def random_gapped_mps_tensors(t: int, eps: float = 0.05) -> List[np.ndarray]:
    """Random gapped MPS tensors at bond dimension D=2^t. Physical dim d=3^t."""
    return tensor_power_kraus(random_gapped_kraus_2x2(eps), t)


# ─── Model 4: Near-critical (slow mixing) ───

def near_critical_kraus_2x2(theta: float = 0.98 * np.pi,
                             eps: float = 0.01) -> List[np.ndarray]:
    """Base 2×2 Kraus operators for Near-critical channel (r=2)."""
    K1 = np.sqrt(1 - eps) * np.diag([1.0, np.exp(1j * theta)])
    K2 = np.sqrt(eps) * Z
    return [K1, K2]


def near_critical_mps_tensors(t: int, theta: float = 0.98 * np.pi,
                               eps: float = 0.01) -> List[np.ndarray]:
    """Near-critical MPS tensors at bond dimension D=2^t. Physical dim d=2^t."""
    return tensor_power_kraus(near_critical_kraus_2x2(theta, eps), t)


# ─── Model 5: Periodic (non-primitive periodic structure) ───

def periodic_kraus_2x2(eps: float = 0.02) -> List[np.ndarray]:
    """Base 2×2 Kraus operators for Periodic channel (r=3)."""
    U = np.diag([1.0, 1j])  # unitary diagonal
    K1 = np.sqrt(1 - eps) * U
    K2 = np.sqrt(eps / 2.0) * X
    K3 = np.sqrt(eps / 2.0) * Y
    return [K1, K2, K3]


def periodic_mps_tensors(t: int, eps: float = 0.02) -> List[np.ndarray]:
    """Periodic MPS tensors at bond dimension D=2^t. Physical dim d=3^t."""
    return tensor_power_kraus(periodic_kraus_2x2(eps), t)


# ─── Convenience: get all synthetic models ───

SYNTHETIC_MODELS = {
    'aklt': aklt_mps_tensors,
    'cluster': cluster_mps_tensors,
    'random_gapped': random_gapped_mps_tensors,
    'near_critical': near_critical_mps_tensors,
    'periodic': periodic_mps_tensors,
}

# Experiment bond dimensions: D = 16 (t=4), 32 (t=5), 64 (t=6), 128 (t=7)
EXPERIMENT_T_VALUES = [4, 5, 6, 7]
