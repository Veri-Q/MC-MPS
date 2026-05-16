"""LCL formula syntax tree data structure.

Supported operators: true, atom(label), not, and, X (next), E (eventually), G (globally).
"""

from dataclasses import dataclass
from typing import Union


class Formula:
    """Base class for LCL formula nodes."""
    pass


@dataclass
class TrueFormula(Formula):
    """The constant 'true'."""
    def __repr__(self):
        return "true"


@dataclass
class AtomFormula(Formula):
    """Atomic label ℓ."""
    label: str

    def __repr__(self):
        return self.label


@dataclass
class NotFormula(Formula):
    """Negation ¬Φ."""
    sub: Formula

    def __repr__(self):
        return f"¬({self.sub})"


@dataclass
class AndFormula(Formula):
    """Conjunction Φ₁ ∧ Φ₂."""
    left: Formula
    right: Formula

    def __repr__(self):
        return f"({self.left} ∧ {self.right})"


@dataclass
class NextFormula(Formula):
    """Next operator X Φ."""
    sub: Formula

    def __repr__(self):
        return f"X({self.sub})"


@dataclass
class EventuallyFormula(Formula):
    """Eventually operator E Φ (= F in standard LTL)."""
    sub: Formula

    def __repr__(self):
        return f"E({self.sub})"


@dataclass
class GloballyFormula(Formula):
    """Globally operator G Φ."""
    sub: Formula

    def __repr__(self):
        return f"G({self.sub})"


# ─── Convenience constructors ───

def true_() -> TrueFormula:
    return TrueFormula()

def atom(label: str) -> AtomFormula:
    return AtomFormula(label)

def neg(phi: Formula) -> NotFormula:
    return NotFormula(phi)

def and_(phi1: Formula, phi2: Formula) -> AndFormula:
    return AndFormula(phi1, phi2)

def or_(phi1: Formula, phi2: Formula) -> NotFormula:
    """Disjunction via ¬(¬Φ₁ ∧ ¬Φ₂)."""
    return neg(and_(neg(phi1), neg(phi2)))

def next_(phi: Formula) -> NextFormula:
    return NextFormula(phi)

def eventually(phi: Formula) -> EventuallyFormula:
    return EventuallyFormula(phi)

def globally(phi: Formula) -> GloballyFormula:
    return GloballyFormula(phi)

def next_power(phi: Formula, n: int) -> Formula:
    """X^n Φ = X(X(...X(Φ)...))."""
    result = phi
    for _ in range(n):
        result = next_(result)
    return result


# ─── Build the 7 experiment formulas ───

def build_experiment_formulas(J: int = 1):
    """Build the 7 LCL formulas used in the experiment presets.

    Args:
        J: starting threshold parameter (X^{J-1} prefix)

    Returns:
        dict mapping formula name to Formula object
    """
    l_nz = atom('l_nz')
    l_bd = atom('l_bd')
    l_rat = atom('l_rat')
    l_clust = atom('l_clust')
    l_osc = atom('l_osc')
    l_lro = atom('l_lro')

    # Φ₁: X^{J-1} G(ℓ_nz ∧ ¬X¬ℓ_nz)
    phi1 = next_power(globally(and_(l_nz, neg(next_(neg(l_nz))))), J - 1)

    # Φ₂: X^{J-1} G(ℓ_bd ∧ X ℓ_bd)
    phi2 = next_power(globally(and_(l_bd, next_(l_bd))), J - 1)

    # Φ₃: X^{J-1} E G(ℓ_rat ∧ ¬X¬ℓ_rat)
    phi3 = next_power(eventually(globally(and_(l_rat, neg(next_(neg(l_rat)))))), J - 1)

    # Φ₄: X^{J-1} G(ℓ_clust ∧ ¬ℓ_osc)
    phi4 = next_power(globally(and_(l_clust, neg(l_osc))), J - 1)

    # Φ₅: X^{J-1} G(¬ℓ_per_k)  — parameterized by k
    phi5 = lambda k: next_power(globally(neg(atom(f'l_per_{k}'))), J - 1)

    # Φ₆: X^{J-1} E G(ℓ_lro ∧ ¬ℓ_clust)
    phi6 = next_power(eventually(globally(and_(l_lro, neg(l_clust)))), J - 1)

    # Φ₇: X^{J-1} E G(ℓ_clust)  — finite correlation length (Section 4.2, Property 3)
    # E G(|corr_{1,N}| < ε), where corr_{1,N} = val_N - val_1
    phi7 = next_power(eventually(globally(l_clust)), J - 1)

    return {
        'Phi1': phi1,
        'Phi2': phi2,
        'Phi3': phi3,
        'Phi4': phi4,
        'Phi5': phi5,  # callable: phi5(k)
        'Phi6': phi6,
        'Phi7': phi7,
    }
