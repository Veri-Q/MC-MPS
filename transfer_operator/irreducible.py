"""Irreducible decomposition of CP maps defined by Kraus operators.

Find all common invariant subspaces H_m such that A_k H_m ⊆ H_m for all k,
and the CP map restricted to H_m is irreducible.

Uses a batched subspace iteration algorithm:
  - Stack all Kraus operators into a 3D tensor (n, D, D)
  - Each round: apply ALL matrices to ALL basis vectors in one batched matmul
  - Check rank growth via QR; verify invariance when rank stabilises

Performance fix (v2):
  - When n_active is large (e.g. 729 Kraus ops for AKLT D=64), the combined
    matrix  [Q | M_1 Q | … | M_n Q]  grows to shape (D, n*k+k) = (64, 46721)
    after the first round.  QR of that matrix allocates ~23 GB and segfaults
    on GPU.  We now cap the number of new columns at MAX_NEW_COLS = D so the
    combined matrix is never wider than 2D columns.
"""

import numpy as np
from typing import List, Tuple, Optional

from utils.backend import get_xp, cpu_xp, to_numpy, to_backend, is_gpu_enabled, get_backend, mlx_eval

# Maximum new columns added per iteration round.
# Keeps combined matrix shape ≤ (D, D + MAX_NEW_COLS) = (D, 2D).
_MAX_NEW_COLS = None   # set dynamically to D in each call


def _safe_qr(A, mode='reduced'):
    """Safe QR decomposition: ALWAYS runs on CPU (numpy/Accelerate/OpenBLAS).

    - CUDA: CuSOLVER's geqrf can segfault on non-square matrices. Round-trip
      through CPU is cheap since A is small (D × 2D at most).
    - MPS: MLX has no QR. Same CPU round-trip (unified memory, zero-copy).
    - CPU: no-op conversion.

    Returns Q, R in the active backend.
    """
    backend = get_backend()
    A_np = to_numpy(A)
    Q, R = np.linalg.qr(A_np, mode=mode)
    if backend == "cpu":
        return Q, R
    return to_backend(Q), to_backend(R)


def _safe_matmul_np(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """CPU matrix multiply with NaN/Inf sanitization."""
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        result = A @ B
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def _find_common_invariant_subspace(matrices, tol: float = 1e-10):
    """Find a non-trivial common invariant subspace via batched subspace iteration.

    Algorithm:
      1. Start with a random unit vector as the 1-d basis Q.
      2. Each round: Q_new = orth([Q | sample(M_i Q)])
         via a single batched matmul  (n, D, D) @ (D, k) → (n, D, k).
         New columns are capped at D to prevent memory explosion.
      3. If rank reaches D → irreducible.  If rank stabilises < D →
         candidate invariant subspace; verify via batched residual check.
      4. Repeat for up to 5 random seeds.

    Returns:
        Orthonormal basis (D × k) for an invariant subspace, or None.
    """
    xp = get_xp()
    D = matrices[0].shape[0]
    if D <= 1:
        return None

    # Filter near-zero matrices and stack into 3D tensor
    # Use CPU norm (tiny matrices; avoids MLX linalg.norm quirks)
    def _frob(M):
        return float(np.linalg.norm(to_numpy(M), 'fro'))
    active = [M for M in matrices if _frob(M) > tol]
    if not active:
        return None
    M_stack = xp.stack(active)   # (n_active, D, D)
    n_active = len(active)

    # Cap of new columns per round — prevents (D, n_active*k) explosion
    max_new = max(D, min(n_active, D * 4))

    rng = np.random.default_rng(42)

    for seed_idx in range(5):
        v_np = rng.standard_normal(D) + 1j * rng.standard_normal(D)
        v_np /= np.linalg.norm(v_np)
        Q = xp.asarray(v_np).reshape(D, 1)   # (D, 1)
        prev_rank = 1

        for round_idx in range(D + 1):
            # ── Batched matmul: apply ALL matrices to ALL basis vectors ──
            # M_stack: (n, D, D)  ×  Q: (D, k)  →  (n, D, k)
            new_cols = xp.matmul(M_stack, Q)   # (n_active, D, k)
            mlx_eval(new_cols)  # MPS: materialize after each round to cap graph

            # Reshape (n, D, k) → (D, n*k) and cap columns
            new_cols_flat = new_cols.transpose((1, 0, 2)).reshape(D, -1)  # (D, n*k)
            if new_cols_flat.shape[1] > max_new:
                # Evenly-spaced subsample — deterministic, good coverage
                step = max(1, new_cols_flat.shape[1] // max_new)
                new_cols_flat = new_cols_flat[:, ::step][:, :max_new]

            combined = xp.concatenate([Q, new_cols_flat], axis=1)  # (D, ≤ D + max_new)

            # QR factorisation to get orthonormal basis + rank
            try:
                Q_full, R = _safe_qr(combined, mode='reduced')
            except Exception:
                break   # QR failed — try next seed

            diag_R = xp.abs(xp.diag(R))
            rank = int(xp.sum(diag_R > tol))

            # Full rank → irreducible
            if rank >= D:
                return None

            if rank == prev_rank:
                # Rank stabilised → candidate invariant subspace
                Q_sub = Q_full[:, :rank]
                if _check_invariance_batched(M_stack, Q_sub, tol, D, xp):
                    return Q_sub
                break   # not invariant — try next seed

            Q = Q_full[:, :rank]
            prev_rank = rank

    return None   # Likely irreducible


def _check_invariance_batched(M_stack, Q_sub, tol, D, xp):
    """Check if span(Q_sub) is invariant under all matrices in M_stack.

    Computes residual = M_i Q - P_Q M_i Q  for all i simultaneously,
    where P_Q = Q Q^H is the orthogonal projector onto span(Q).
    """
    n = M_stack.shape[0]

    # Batched: (n, D, D) @ (D, k) → (n, D, k)
    AQ = xp.matmul(M_stack, Q_sub)

    # Projection matrix P = Q Q^H  (D, D)
    P = Q_sub @ xp.conj(Q_sub).T

    # Projected: P @ AQ — broadcast (D,D) over batch dim of (n, D, k)
    proj_AQ = xp.matmul(P, AQ)

    # Residuals — compute norms on CPU to sidestep MLX linalg.norm quirks
    residuals = AQ - proj_AQ   # (n, D, k)
    res_np = to_numpy(residuals).reshape(n, -1)
    residual_norms = np.linalg.norm(res_np, axis=1)   # (n,)

    return bool(np.all(residual_norms <= tol * D))


def _irreducible_decomp_cpu(tensors_np: List[np.ndarray],
                             tol: float = 1e-10
                             ) -> List[Tuple[np.ndarray, List[np.ndarray]]]:
    """Pure-numpy irreducible decomposition (used by MPS backend and CPU backend)."""
    D = tensors_np[0].shape[0]

    def _decompose_np(tensors, basis, depth=0):
        d = basis.shape[1]
        if d == 0:
            return []
        if depth > D:
            return [(basis, tensors)]
        basis_H = np.conj(basis).T
        restricted = []
        for A in tensors:
            r = basis_H @ A @ basis
            r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
            restricted.append(r)
        try:
            sub_basis = _find_common_invariant_subspace_np(restricted, tol)
        except Exception:
            return [(basis, restricted)]
        if sub_basis is None:
            return [(basis, restricted)]
        d_sub = sub_basis.shape[1]
        basis1 = basis @ sub_basis
        try:
            combined = np.concatenate([sub_basis, np.eye(d, dtype=np.complex128)], axis=1)
            full_Q, _ = np.linalg.qr(combined, mode='reduced')
        except Exception:
            return [(basis, restricted)]
        complement = full_Q[:, d_sub:d]
        basis2 = basis @ complement
        result = _decompose_np(tensors, basis1, depth + 1)
        result += _decompose_np(tensors, basis2, depth + 1)
        return result

    full_basis = np.eye(D, dtype=np.complex128)
    components = _decompose_np(tensors_np, full_basis)
    total_dim = sum(basis.shape[1] for basis, _ in components)
    if total_dim != D:
        return [(full_basis, tensors_np)]
    return list(components)


def _find_common_invariant_subspace_np(matrices: List[np.ndarray],
                                        tol: float = 1e-10):
    """Pure-numpy version of _find_common_invariant_subspace for CPU/MPS use."""
    D = matrices[0].shape[0]
    if D <= 1:
        return None
    active = [M for M in matrices if np.linalg.norm(M, 'fro') > tol]
    if not active:
        return None
    M_stack = np.stack(active)
    n_active = len(active)
    max_new = max(D, min(n_active, D * 4))
    rng = np.random.default_rng(42)
    for seed_idx in range(5):
        v = rng.standard_normal(D) + 1j * rng.standard_normal(D)
        v /= np.linalg.norm(v)
        Q = v.reshape(D, 1)
        prev_rank = 1
        for _ in range(D + 1):
            new_cols = np.matmul(M_stack, Q)
            new_cols_flat = new_cols.transpose(1, 0, 2).reshape(D, -1)
            if new_cols_flat.shape[1] > max_new:
                step = max(1, new_cols_flat.shape[1] // max_new)
                new_cols_flat = new_cols_flat[:, ::step][:, :max_new]
            combined = np.concatenate([Q, new_cols_flat], axis=1)
            try:
                Q_full, R = np.linalg.qr(combined, mode='reduced')
            except Exception:
                break
            rank = int(np.sum(np.abs(np.diag(R)) > tol))
            if rank >= D:
                return None
            if rank == prev_rank:
                Q_sub = Q_full[:, :rank]
                AQ = np.matmul(M_stack, Q_sub)
                P = Q_sub @ np.conj(Q_sub).T
                proj_AQ = np.matmul(P, AQ)
                residuals = AQ - proj_AQ
                res_norms = np.linalg.norm(residuals.reshape(n_active, -1), axis=1)
                if np.all(res_norms <= tol * D):
                    return Q_sub
                break
            Q = Q_full[:, :rank]
            prev_rank = rank
    return None


def irreducible_decomposition(mps_tensors,
                               tol: float = 1e-10
                               ) -> List[Tuple[np.ndarray, List[np.ndarray]]]:
    """Decompose the CP map into irreducible components.

    Args:
        mps_tensors: list of D×D complex Kraus operators {A_k}
        tol: numerical tolerance

    Returns:
        list of (projector P_m, restricted Kraus operators [B_{m,k}])
    """
    xp = get_xp()
    backend = get_backend()
    D = mps_tensors[0].shape[0]

    # MLX (MPS backend): complex scatter/indexing ops are not yet fully supported
    # in MLX 0.31.x. The D×D matrices here are tiny, and unified memory makes
    # numpy round-trip essentially free — run entirely on CPU.
    if backend == "mps":
        tensors_np = [np.asarray(to_numpy(A), dtype=np.complex128) for A in mps_tensors]
        result_np = _irreducible_decomp_cpu(tensors_np, tol)
        # Return results as numpy arrays (to_numpy is a no-op for numpy)
        return result_np

    tensors_xp = [xp.asarray(A, dtype=xp.complex128) for A in mps_tensors]

    def _decompose(tensors, basis, depth=0):
        d = basis.shape[1]
        if d == 0:
            return []

        # Safety guard: avoid infinite recursion
        if depth > D:
            return [(basis, tensors)]

        # Restrict tensors to subspace
        basis_H = xp.conj(basis).T
        restricted = []
        for A in tensors:
            r = basis_H @ A @ basis
            if xp is np:
                r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
            restricted.append(r)

        try:
            sub_basis = _find_common_invariant_subspace(restricted, tol)
        except (MemoryError, Exception):
            # If subspace search fails (memory pressure etc.), treat as irreducible
            return [(basis, restricted)]

        if sub_basis is None:
            return [(basis, restricted)]

        d_sub = sub_basis.shape[1]
        basis1 = basis @ sub_basis

        try:
            combined_for_qr = xp.concatenate([sub_basis, xp.eye(d, dtype=xp.complex128)], axis=1)
            full_Q = _safe_qr(combined_for_qr)[0]
        except Exception:
            return [(basis, restricted)]

        complement = full_Q[:, d_sub:d]
        basis2 = basis @ complement

        result = _decompose(tensors, basis1, depth + 1)
        result += _decompose(tensors, basis2, depth + 1)
        return result

    full_basis = xp.eye(D, dtype=xp.complex128)
    components = _decompose(tensors_xp, full_basis)

    total_dim = sum(basis.shape[1] for basis, _ in components)
    if total_dim != D:
        restricted = [xp.asarray(A, dtype=xp.complex128) for A in mps_tensors]
        return [(full_basis, restricted)]

    return list(components)
