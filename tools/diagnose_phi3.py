#!/usr/bin/env python3
"""Diagnostic script for Φ₃ = E G (l_rat ∧ ¬X¬l_rat) verdict instability.

Run from repo root:
    python3 tools/diagnose_phi3.py

For each synthetic model at D=16:
  1. Print top 8 eigenvalues of M_E (by |λ|) with arg(λ)
  2. Print |λ₂/λ₁| spectral gap
  3. Print r_N = tr(M^{N+1}) / tr(M^N) for a range of N
  4. Check |r_N| < 1.0 (γ=1.0 default) and |r_N| < 0.999 (tighter)

Categorizes each model into:
  A : λ₂ real positive ∈ (0,1)  → r_N → 1⁻ monotonically  → Φ₃ should be T
  B : λ₂ real negative ∈ (-1,0) → r_N oscillates          → Φ₃ should be F
  C : λ₂ complex, |λ₂|<1        → r_N spirals to 1        → Φ₃ should be F
  D : |λ₂| = 1 (periodic)       → r_N periodic            → Φ₃ should be F
  E : |λ₂| ≈ 1 (near critical)  → numerically undefined   → Φ₃ = U is correct
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np

from utils.backend import enable_backend
enable_backend('cpu')  # force CPU for reproducibility

from models.synthetic_channels import SYNTHETIC_MODELS
from transfer_operator.build import build_transfer_matrix
from logic.predicates import val_N


def top_eigenvalues(M_E: np.ndarray, k: int = 8):
    """Return top-k eigenvalues by |λ|, descending."""
    evs = np.linalg.eigvals(M_E)
    idx = np.argsort(-np.abs(evs))
    return evs[idx[:k]]


def classify(lam1: complex, lam2: complex) -> str:
    """Map (λ₁, λ₂) to category A/B/C/D/E."""
    ratio = lam2 / lam1
    mag = abs(ratio)
    if mag >= 0.99:
        if mag >= 1.0 - 1e-10:
            return "D (|λ₂/λ₁|=1, periodic)"
        return "E (|λ₂/λ₁|≈1, near critical)"
    # |λ₂/λ₁| < 0.99: clean spectral gap
    imag = abs(ratio.imag)
    real = ratio.real
    if imag < 1e-8:
        if real > 0:
            return "A (λ₂ real positive, r_N→1⁻) ⇒ Φ₃ should be T"
        else:
            return "B (λ₂ real negative, oscillates) ⇒ Φ₃ should be F"
    return "C (λ₂ complex, spirals to 1) ⇒ Φ₃ should be F"


def r_N_via_eigs(evs_all: np.ndarray, N: int) -> complex:
    """Compute r_N = tr(M^{N+1}) / tr(M^N) analytically from eigenvalues.

    Avoids matrix_power overflow/underflow for large N.
    """
    # tr(M^N) = Σ λ_i^N
    # Use log-sum-exp-like stability: factor out max magnitude
    lam_max = evs_all[np.argmax(np.abs(evs_all))]
    scaled = evs_all / lam_max
    # trace(M^N) / λ_max^N = Σ (λ_i/λ_max)^N
    trN_scaled = np.sum(scaled ** N)
    trN1_scaled = np.sum(scaled ** (N + 1))
    # r_N = λ_max * (trN1_scaled / trN_scaled)
    if abs(trN_scaled) < 1e-300:
        return complex('inf')
    return lam_max * trN1_scaled / trN_scaled


def diagnose_model(name: str, t: int = 4):
    """Diagnose one synthetic model at D=2^t."""
    D = 2 ** t
    print(f"\n{'='*72}")
    print(f"=== {name}  (D={D}, t={t}) ===")
    print('='*72)

    tensors = SYNTHETIC_MODELS[name](t=t)
    M_E = build_transfer_matrix(tensors)
    M_E = np.asarray(M_E)
    print(f"M_E shape: {M_E.shape}")

    evs_top = top_eigenvalues(M_E, k=8)
    evs_all = np.linalg.eigvals(M_E)
    print(f"\nTop-8 eigenvalues by |λ|:")
    for i, lam in enumerate(evs_top, 1):
        print(f"  λ_{i}: {lam.real:+.10f}{lam.imag:+.10f}j   "
              f"|λ|={abs(lam):.10f}   arg={np.angle(lam):+.4f} rad")

    lam1, lam2 = evs_top[0], evs_top[1]
    ratio = lam2 / lam1
    print(f"\n|λ₂/λ₁| = {abs(ratio):.10f}")
    print(f"arg(λ₂/λ₁) = {np.angle(ratio):+.6f} rad")
    print(f"Classification: {classify(lam1, lam2)}")

    # r_N sweep via eigenvalue formula (stable for any N)
    print(f"\n r_N = tr(M^{{N+1}}) / tr(M^N) via eigenvalue formula:")
    print(f"  {'N':>8}  {'Re(r_N)':>18}  {'Im(r_N)':>18}  {'|r_N|':>18}  "
          f"{'<1?':>6}  {'<0.999?':>8}")
    N_list = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    verdicts_1 = []
    verdicts_999 = []
    for N in N_list:
        try:
            r = r_N_via_eigs(evs_all, N)
        except Exception as e:
            print(f"  N={N}: error {e}")
            continue
        mag = abs(r)
        ok1 = mag < 1.0
        ok999 = mag < 0.999
        verdicts_1.append(ok1)
        verdicts_999.append(ok999)
        print(f"  {N:>8}  {r.real:>+18.12f}  {r.imag:>+18.12f}  {mag:>18.12f}  "
              f"{str(ok1):>6}  {str(ok999):>8}")

    # Also do direct matrix-power computation at small N for sanity check
    print(f"\n Direct matrix_power (small N only, sanity check):")
    for N in [5, 10, 20]:
        try:
            v_N = val_N(M_E, N)
            v_N1 = val_N(M_E, N + 1)
            r_direct = v_N1 / v_N if abs(v_N) > 1e-15 else float('inf')
            r_eigs = r_N_via_eigs(evs_all, N)
            print(f"  N={N}: direct r_N = {r_direct:.12f}   "
                  f"eig-based r_N = {r_eigs.real:+.12f}{r_eigs.imag:+.12f}j")
        except Exception as e:
            print(f"  N={N}: {e}")

    # Summary
    all_true_1 = all(verdicts_1)
    all_false_1 = not any(verdicts_1)
    mixed_1 = not all_true_1 and not all_false_1
    all_true_999 = all(verdicts_999)
    all_false_999 = not any(verdicts_999)
    mixed_999 = not all_true_999 and not all_false_999

    summary_1 = ("ALL True" if all_true_1 else
                 "ALL False" if all_false_1 else "MIXED")
    summary_999 = ("ALL True" if all_true_999 else
                   "ALL False" if all_false_999 else "MIXED")

    print(f"\n Summary for {name}:")
    print(f"   |r_N| < 1.0   over tested N: {summary_1}")
    print(f"   |r_N| < 0.999 over tested N: {summary_999}")
    print(f"   Category: {classify(lam1, lam2)}")


def main():
    print("Φ₃ Root-Cause Diagnostic")
    print("="*72)
    print("Formula: Φ₃ = E G (l_rat ∧ ¬X¬l_rat)")
    print("l_rat(N) ≡ |tr(M^{N+1}) / tr(M^N)| < γ=1.0")
    print("Paper Table 2 expects Φ₃=F for all synthetic models.")
    print("Code currently outputs U (some T) — investigating why.\n")

    for name in ['aklt', 'cluster', 'random_gapped', 'near_critical', 'periodic']:
        try:
            diagnose_model(name, t=4)
        except Exception as e:
            print(f"\n!!! {name} failed: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()


if __name__ == '__main__':
    main()
