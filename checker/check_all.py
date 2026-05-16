"""Algorithm 1: Check-All — top-down evidence set computation for LCL formulas.

Given a chain model C (defined by MPS family) and an LCL formula Φ,
compute over-approximation Ω⁺ and under-approximation Ω⁻ of the
set of chain lengths N satisfying the formula.
"""

import numpy as np
from typing import Tuple

from logic.formula import (
    Formula, TrueFormula, AtomFormula, NotFormula, AndFormula,
    NextFormula, EventuallyFormula, GloballyFormula, neg, eventually
)
from logic.semilinear import SemilinearSet
from checker.solve_atomic import solve_atomic


def check_all(mps_tensors, M_E: np.ndarray, phi: Formula,
              predicate_params: dict = None,
              verbose: bool = True,
              _depth: int = 0
              ) -> Tuple[SemilinearSet, SemilinearSet]:
    """Algorithm 1: Check-All.

    Recursively compute evidence sets for LCL formula Φ.

    Args:
        mps_tensors: list of D×D complex matrices defining the MPS
        M_E: D²×D² transfer matrix
        phi: LCL formula
        predicate_params: optional parameters for atomic predicates
        verbose: whether to print progress
        _depth: recursion depth (for indentation)

    Returns:
        (Omega_plus, Omega_minus): over- and under-approximation SemilinearSets
    """
    if predicate_params is None:
        predicate_params = {}

    indent = "  " * _depth

    # Base case: true
    if isinstance(phi, TrueFormula):
        all_set = SemilinearSet.all_nonneg()
        return all_set, all_set

    # Atomic label
    if isinstance(phi, AtomFormula):
        if verbose:
            print(f"{indent}  [atomic] {phi.label}", flush=True)
        return solve_atomic(mps_tensors, M_E, phi.label, predicate_params,
                            verbose=verbose)

    # Negation: ¬Φ₁
    if isinstance(phi, NotFormula):
        if verbose:
            print(f"{indent}  [¬] Computing subformula...", flush=True)
        omega_plus_sub, omega_minus_sub = check_all(
            mps_tensors, M_E, phi.sub, predicate_params, verbose, _depth + 1)
        omega_plus = omega_minus_sub.complement()
        omega_minus = omega_plus_sub.complement()
        return omega_plus, omega_minus

    # Conjunction: Φ₁ ∧ Φ₂
    if isinstance(phi, AndFormula):
        if verbose:
            print(f"{indent}  [∧] Left subformula...", flush=True)
        op1, om1 = check_all(mps_tensors, M_E, phi.left, predicate_params,
                             verbose, _depth + 1)
        if verbose:
            print(f"{indent}  [∧] Right subformula...", flush=True)
        op2, om2 = check_all(mps_tensors, M_E, phi.right, predicate_params,
                             verbose, _depth + 1)
        return op1.intersection(op2), om1.intersection(om2)

    # Next: X Φ₁
    if isinstance(phi, NextFormula):
        if verbose:
            print(f"{indent}  [X] Computing subformula...", flush=True)
        op_sub, om_sub = check_all(mps_tensors, M_E, phi.sub, predicate_params,
                                   verbose, _depth + 1)
        omega_plus = op_sub.remove_zero().shift_down(1)
        omega_minus = om_sub.remove_zero().shift_down(1)
        return omega_plus, omega_minus

    # Eventually: E Φ₁
    if isinstance(phi, EventuallyFormula):
        if verbose:
            print(f"{indent}  [E] Computing subformula...", flush=True)
        op_sub, om_sub = check_all(mps_tensors, M_E, phi.sub, predicate_params,
                                   verbose, _depth + 1)
        omega_plus = _eventually_set(op_sub)
        omega_minus = _eventually_set(om_sub)
        return omega_plus, omega_minus

    # Globally: G Φ₁ = ¬E¬Φ₁
    if isinstance(phi, GloballyFormula):
        if verbose:
            print(f"{indent}  [G] Expanding as ¬E¬...", flush=True)
        e_neg_phi = eventually(neg(phi.sub))
        op_e, om_e = check_all(mps_tensors, M_E, e_neg_phi, predicate_params,
                               verbose, _depth + 1)
        omega_plus = om_e.complement()
        omega_minus = op_e.complement()
        return omega_plus, omega_minus

    raise ValueError(f"Unknown formula type: {type(phi)}")


def _eventually_set(omega: SemilinearSet) -> SemilinearSet:
    """Compute E(Ω): if Ω is not finite → [0,∞); if non-empty → [0, sup(Ω)]; else ∅."""
    if not omega.is_finite():
        return SemilinearSet.all_nonneg()
    if omega.is_empty():
        return SemilinearSet.empty()
    sup = omega.supremum()
    if sup is not None:
        return SemilinearSet(set(range(sup + 1)), set(), 1)
    return SemilinearSet.empty()


def model_check(mps_tensors, phi: Formula, predicate_params: dict = None
                ) -> Tuple[SemilinearSet, SemilinearSet]:
    """High-level entry point: build transfer matrix and run Check-All."""
    from transfer_operator.build import build_transfer_matrix
    M_E = build_transfer_matrix(mps_tensors)
    return check_all(mps_tensors, M_E, phi, predicate_params)
