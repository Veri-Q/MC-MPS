"""Physical spin-chain families: TFIM, XXZ, and Kitaev chain.

MPS tensors are obtained via iDMRG (TeNPy). If TeNPy is not installed,
stubs raise ImportError with installation instructions.
"""

import numpy as np
from typing import List

try:
    import tenpy
    from tenpy.models.tf_ising import TFIChain
    from tenpy.models.xxz_chain import XXZChain
    from tenpy.models.model import CouplingMPOModel
    from tenpy.networks.site import SpinHalfSite
    from tenpy.networks.mps import MPS as TenPyMPS
    from tenpy.algorithms import dmrg
    HAS_TENPY = True
except ImportError:
    HAS_TENPY = False


def _require_tenpy():
    if not HAS_TENPY:
        raise ImportError(
            "TeNPy is required for physical spin-chain models. "
            "Install with: pip install physics-tenpy"
        )


# ─── iDMRG runner ───────────────────────────────────────────────────────────

def _run_idmrg(model, chi_max: int = 32) -> 'TenPyMPS':
    """Run infinite DMRG and return the converged ground-state MPS."""
    _require_tenpy()
    psi = TenPyMPS.from_lat_product_state(model.lat, [['up']])
    dmrg_params = {
        'trunc_params': {'chi_max': chi_max},
        'mixer': True,
        'mixer_params': {'amplitude': 1.e-5, 'decay': 1.5, 'disable_after': 50},
    }
    eng = dmrg.TwoSiteDMRGEngine(psi, model, dmrg_params)
    eng.run()
    return psi


# ─── Tensor extraction ──────────────────────────────────────────────────────

def _tenpy_to_ndarray(B) -> np.ndarray:
    """Convert a TeNPy np_conserved.Array to a plain numpy ndarray.

    TeNPy's charge-conserving arrays must be converted via .to_ndarray()
    before any numpy-style indexing.  For arrays that already are ndarray
    (e.g. in tests) we fall back to np.asarray().
    """
    if hasattr(B, 'to_ndarray'):
        return np.asarray(B.to_ndarray(), dtype=complex)
    return np.asarray(B, dtype=complex)


def _extract_mps_tensors(psi: 'TenPyMPS') -> List[np.ndarray]:
    """Extract translation-invariant MPS tensors {A_k} from a TeNPy iDMRG result.

    For a 2-site unit cell we build the *effective 1-site* transfer matrix
    by extracting site-0 and site-1 tensors and returning both sets together.
    The physical index iterates over all combinations (d^2 effective states).

    For spin-1/2 (d=2) this yields 4 matrices of shape D×D that define the
    combined unit-cell MPS: tr(A_{s0,s1} … ) = <ψ| s0 s1 …>.

    Returns:
        list of d_eff D×D complex matrices  (d_eff = d  for L=1, d² for L=2)
    """
    L = psi.L  # unit cell size

    site_tensors = []
    for site in range(L):
        B = psi.get_B(site, form='B')          # (vL, p, vR)
        B_np = _tenpy_to_ndarray(B)            # now a plain numpy array
        chi_L, d, chi_R = B_np.shape
        mats = []
        for k in range(d):
            A = B_np[:, k, :]                  # chi_L × chi_R
            # Pad to square if dimensions differ (shouldn't happen for converged iDMRG)
            if chi_L != chi_R:
                D = max(chi_L, chi_R)
                A_sq = np.zeros((D, D), dtype=complex)
                A_sq[:chi_L, :chi_R] = A
                A = A_sq
            mats.append(A.copy())
        site_tensors.append(mats)  # site_tensors[i] = list of d matrices

    if L == 1:
        return site_tensors[0]

    # L=2: contract unit cell to get effective single-site tensors
    # A_{(k0,k1)} = B0[k0] @ B1[k1]  — gives d² matrices of shape D×D
    combined = []
    for A0 in site_tensors[0]:
        for A1 in site_tensors[1]:
            combined.append(A0 @ A1)
    return combined


# ─── Model 6: TFIM ──────────────────────────────────────────────────────────
# H = -J Σ_i Z_i Z_{i+1} - h Σ_i X_i    (critical at h/J = 1)

def tfim_mps_tensors(g: float = 0.95, J: float = 1.0,
                     chi_max: int = 32) -> List[np.ndarray]:
    """Ground-state MPS tensors for the transverse-field Ising model.

    Args:
        g:       h/J ratio (near-critical ≈ 1.0, gapped < 1 or > 1)
        J:       Ising coupling
        chi_max: bond dimension D

    Returns:
        list of 4 D×D complex matrices (2-site unit cell contracted)
    """
    _require_tenpy()
    model_params = {
        'L': 2,
        'J': J,
        'g': g,
        'bc_MPS': 'infinite',
        'conserve': None,
    }
    model = TFIChain(model_params)
    psi = _run_idmrg(model, chi_max=chi_max)
    return _extract_mps_tensors(psi)


# ─── Model 7: XXZ ───────────────────────────────────────────────────────────
# H = Σ_i (Sx Sx + Sy Sy + Δ Sz Sz)
#   Δ > 1 : gapped Ising   |Δ| < 1 : gapless XY   Δ = 1 : Heisenberg (critical)

def xxz_mps_tensors(Jz: float = 1.5, Jxx: float = 1.0,
                    chi_max: int = 32) -> List[np.ndarray]:
    """Ground-state MPS tensors for the XXZ spin chain.

    Args:
        Jz:      anisotropy Δ
        Jxx:     XY coupling
        chi_max: bond dimension D

    Returns:
        list of 4 D×D complex matrices (2-site unit cell contracted)
    """
    _require_tenpy()
    model_params = {
        'L': 2,
        'Jxx': Jxx,
        'Jz': Jz,
        'bc_MPS': 'infinite',
        'conserve': 'Sz',
    }
    model = XXZChain(model_params)
    psi = _run_idmrg(model, chi_max=chi_max)
    return _extract_mps_tensors(psi)


# ─── Model 8: Kitaev chain ──────────────────────────────────────────────────
# H = -μ Σ c†c - t Σ (c†c_{i+1} + h.c.) + Δ Σ (c c_{i+1} + h.c.)
# Topological phase transition at |μ| = 2t.
#
# Jordan-Wigner mapping onto spin-1/2 (using TeNPy Sp/Sm/Sz convention):
#   c_j   → ( ∏_{i<j} σz_i ) σ-_j
#   c†_j  → ( ∏_{i<j} σz_i ) σ+_j
#
# Nearest-neighbour terms (JW string absorbed):
#   c†_j c_{j+1}           →  Sp_j Sm_{j+1}
#   c_j c_{j+1}            →  Sm_j Sm_{j+1}
#   on-site: -μ c†_j c_j   → -μ (Sz_j + 1/2)  ≡  -μ Sz_j  (up to constant)
#
# TeNPy operators: Sp = σ+, Sm = σ-, Sz = σz/2

class KitaevChain(CouplingMPOModel):
    """Kitaev p-wave superconductor mapped to spin-1/2 via Jordan-Wigner."""

    def init_sites(self, model_params):
        return SpinHalfSite(conserve=None)   # pairing breaks U(1)

    def init_terms(self, model_params):
        mu    = model_params.get('mu',    1.0)
        t_hop = model_params.get('t',     1.0)
        delta = model_params.get('delta', 1.0)

        # On-site: -μ Sz_j  (Sz = σz/2, so -μ Sz → -μ/2 σz energy)
        for u in range(len(self.lat.unit_cell)):
            self.add_onsite(-mu, u, 'Sz')

        # Nearest-neighbour coupling for all (u1, u2, dx) pairs
        for u1, u2, dx in self.lat.pairs['nearest_neighbors']:
            # Hopping: +t (Sp_j Sm_{j+1} + Sm_j Sp_{j+1})
            # (sign: c†_j c_{j+1} → Sp Sm after JW, hopping term is -t → net +t)
            self.add_coupling( t_hop, u1, 'Sp', u2, 'Sm', dx)
            self.add_coupling( t_hop, u1, 'Sm', u2, 'Sp', dx)
            # Pairing: Δ (Sm_j Sm_{j+1} + Sp_j Sp_{j+1})
            self.add_coupling( delta, u1, 'Sm', u2, 'Sm', dx)
            self.add_coupling( delta, u1, 'Sp', u2, 'Sp', dx)


def kitaev_mps_tensors(mu: float = 1.0, t_hop: float = 1.0,
                       delta: float = 1.0,
                       chi_max: int = 32) -> List[np.ndarray]:
    """Ground-state MPS tensors for the Kitaev chain.

    Args:
        mu:      chemical potential  (topological phase for |μ| < 2t)
        t_hop:   hopping amplitude
        delta:   p-wave pairing gap
        chi_max: bond dimension D

    Returns:
        list of 4 D×D complex matrices (2-site unit cell contracted)
    """
    _require_tenpy()
    model_params = {
        'L': 2,
        'mu': mu,
        't': t_hop,
        'delta': delta,
        'bc_MPS': 'infinite',
        'conserve': None,
    }
    model = KitaevChain(model_params)
    psi = _run_idmrg(model, chi_max=chi_max)
    return _extract_mps_tensors(psi)


# ─── Registry ───────────────────────────────────────────────────────────────

PHYSICAL_MODELS = {
    'tfim':   tfim_mps_tensors,
    'xxz':    xxz_mps_tensors,
    'kitaev': kitaev_mps_tensors,
}
