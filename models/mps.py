"""MPS class: store tensors, compute inner products, and build transfer matrices."""

import numpy as np
from typing import List, Optional

from utils.backend import get_xp, to_numpy


class MPS:
    """Periodic Matrix Product State defined by a set of D×D complex matrices {A_k}.

    The state on N sites is:
        |ψ_N⟩ = Σ_{k1,...,kN} tr(A_{k1} · ... · A_{kN}) |k1⟩ ⊗ ... ⊗ |kN⟩
    """

    def __init__(self, tensors: List[np.ndarray]):
        """
        Args:
            tensors: list of D×D complex numpy arrays (the MPS tensors {A_k})
        """
        xp = get_xp()
        self.tensors = [xp.asarray(A, dtype=xp.complex128) for A in tensors]
        self.d = len(tensors)  # physical dimension
        self.D = tensors[0].shape[0]  # bond dimension
        self._transfer_matrix = None

    @property
    def transfer_matrix(self):
        """Lazily build and cache the transfer matrix M_E = Σ_k A_k* ⊗ A_k."""
        if self._transfer_matrix is None:
            self._transfer_matrix = self._build_transfer_matrix()
        return self._transfer_matrix

    def _build_transfer_matrix(self):
        """Construct M_E = Σ_k conj(A_k) ⊗ A_k, a D²×D² matrix."""
        xp = get_xp()
        D = self.D
        M_E = xp.zeros((D ** 2, D ** 2), dtype=xp.complex128)
        for A_k in self.tensors:
            M_E += xp.kron(xp.conj(A_k), A_k)
        return M_E

    def squared_norm(self, N: int) -> float:
        """Compute ⟨ψ_N|ψ_N⟩ = tr(M_E^N)."""
        xp = get_xp()
        return float(xp.real(xp.trace(xp.linalg.matrix_power(self.transfer_matrix, N))))

    def val_N(self, N: int) -> float:
        """Alias for squared_norm."""
        return self.squared_norm(N)

    def verify_cptp(self, tol: float = 1e-10) -> bool:
        """Verify trace-preserving condition: Σ_k A_k† A_k = I_D."""
        xp = get_xp()
        D = self.D
        total = xp.zeros((D, D), dtype=xp.complex128)
        for A_k in self.tensors:
            total += xp.conj(A_k).T @ A_k
        total_np = to_numpy(total)
        return np.allclose(total_np, np.eye(D), atol=tol)

    def __repr__(self):
        return f"MPS(d={self.d}, D={self.D})"
