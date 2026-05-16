"""Semilinear set data structure and set operations.

A semilinear set is: Λ = Λ₀ ⊎ ∪_{λ∈Λ₁} (λ + κ·ℕ)
where Λ₀ is a finite set, Λ₁ is a finite set of seeds, κ is the common difference.
"""

import numpy as np
from typing import Set, Optional, Union


class SemilinearSet:
    """Represents a semilinear subset of non-negative integers.

    The set is: Lambda_0 ∪ { λ + κ·n : λ ∈ Lambda_1, n ∈ ℕ }

    Special cases:
        - EMPTY: Lambda_0 = {}, Lambda_1 = {}, kappa = 1
        - ALL (= [0, ∞)): Lambda_0 = {}, Lambda_1 = {0}, kappa = 1
        - Finite set: Lambda_0 = {...}, Lambda_1 = {}, kappa = 1
    """

    def __init__(self, finite_part: Set[int] = None,
                 periodic_seeds: Set[int] = None,
                 common_diff: int = 1):
        self.Lambda_0: Set[int] = finite_part if finite_part is not None else set()
        self.Lambda_1: Set[int] = periodic_seeds if periodic_seeds is not None else set()
        self.kappa: int = common_diff

    @staticmethod
    def empty() -> 'SemilinearSet':
        return SemilinearSet(set(), set(), 1)

    @staticmethod
    def all_nonneg() -> 'SemilinearSet':
        """[0, ∞)"""
        return SemilinearSet(set(), {0}, 1)

    @staticmethod
    def from_finite(s: Set[int]) -> 'SemilinearSet':
        return SemilinearSet(s, set(), 1)

    @staticmethod
    def from_ray(start: int, kappa: int) -> 'SemilinearSet':
        """{ start + kappa·n : n ≥ 0 }"""
        return SemilinearSet(set(), {start}, kappa)

    def is_empty(self) -> bool:
        return len(self.Lambda_0) == 0 and len(self.Lambda_1) == 0

    def is_finite(self) -> bool:
        return len(self.Lambda_1) == 0

    def is_cofinite(self) -> bool:
        """Check if complement is finite (i.e., contains all but finitely many n)."""
        if not self.Lambda_1:
            return False
        # If every residue class mod kappa has a seed, it's cofinite
        residues = {s % self.kappa for s in self.Lambda_1}
        return residues == set(range(self.kappa))

    def contains(self, n: int) -> bool:
        """Check if n is in the set."""
        if n < 0:
            return False
        if n in self.Lambda_0:
            return True
        for seed in self.Lambda_1:
            if n >= seed and (n - seed) % self.kappa == 0:
                return True
        return False

    def supremum(self) -> Optional[int]:
        """Return sup of the set, or None if infinite."""
        if self.Lambda_1:
            return None  # infinite set
        if self.Lambda_0:
            return max(self.Lambda_0)
        return None  # empty

    def union(self, other: 'SemilinearSet') -> 'SemilinearSet':
        """Compute self ∪ other."""
        from math import gcd, lcm
        new_kappa = lcm(self.kappa, other.kappa) if (self.Lambda_1 or other.Lambda_1) else 1

        # Convert seeds to common kappa
        new_seeds = set()
        for s in self.Lambda_1:
            for i in range(new_kappa // self.kappa):
                new_seed = s + i * self.kappa
                new_seeds.add(new_seed)
        for s in other.Lambda_1:
            for i in range(new_kappa // other.kappa):
                new_seed = s + i * other.kappa
                new_seeds.add(new_seed)

        new_finite = self.Lambda_0 | other.Lambda_0
        # Remove from finite any elements covered by periodic part
        result = SemilinearSet(new_finite, new_seeds, new_kappa)
        result._clean()
        return result

    def intersection(self, other: 'SemilinearSet') -> 'SemilinearSet':
        """Compute self ∩ other."""
        from math import lcm, ceil
        new_kappa = lcm(self.kappa, other.kappa)

        # Finite ∩ finite
        fin_fin = self.Lambda_0 & other.Lambda_0

        # Finite ∩ periodic
        fin_per = {n for n in self.Lambda_0 if other.contains(n)}
        fin_per |= {n for n in other.Lambda_0 if self.contains(n)}

        # Periodic ∩ periodic
        # {s1 + κ₁·n} ∩ {s2 + κ₂·m} = {x : x ≡ s1 (mod κ₁), x ≡ s2 (mod κ₂), x ≥ max(s1,s2)}
        new_seeds = set()
        for s1 in self.Lambda_1:
            for s2 in other.Lambda_1:
                sol = _crt(s1, self.kappa, s2, other.kappa)
                if sol is not None:
                    x0, mod = sol
                    # x0 is the CRT solution modulo mod (may be < max(s1, s2))
                    # Advance to smallest x ≥ max(s1, s2) satisfying the congruences
                    min_start = max(s1, s2)
                    if x0 < min_start:
                        n_adv = ceil((min_start - x0) / mod)
                        x0 += n_adv * mod
                    # Expand to cover all residue copies within new_kappa
                    for i in range(new_kappa // mod):
                        new_seeds.add(x0 + i * mod)

        new_finite = fin_fin | fin_per
        result = SemilinearSet(new_finite, new_seeds, new_kappa)
        result._clean()
        return result

    def complement(self) -> 'SemilinearSet':
        """Compute ℕ \\ self  (complement in {0, 1, 2, ...})."""
        # ── Special case: empty set ──
        if self.is_empty():
            return SemilinearSet.all_nonneg()

        # ── Special case: purely finite set (no periodic part) ──
        # complement = {n ∈ [0, max_a] : n ∉ self} ∪ [max_a+1, ∞)
        if self.is_finite():
            max_a = max(self.Lambda_0)
            comp_finite = {n for n in range(max_a + 1) if n not in self.Lambda_0}
            return SemilinearSet(comp_finite, {max_a + 1}, 1)

        # ── General case: has periodic part ──
        kappa = self.kappa

        # Minimum seed per residue class
        min_seeds = {}
        for s in self.Lambda_1:
            r = s % kappa
            if r not in min_seeds or s < min_seeds[r]:
                min_seeds[r] = s

        covered  = set(min_seeds.keys())
        uncovered = set(range(kappa)) - covered

        # Threshold: beyond max_seed the periodic structure is stable
        max_seed    = max(self.Lambda_1)
        max_lambda0 = max(self.Lambda_0, default=-1)
        threshold   = max(max_seed, max_lambda0) + kappa - 1

        # Enumerate every n in [0, threshold] not in self
        pre_candidates = [n for n in range(threshold + 1) if not self.contains(n)]

        # For n > threshold: n ∈ self  iff  n%kappa ∈ covered
        # So complement for n > threshold = {n : n%kappa ∈ uncovered}
        # Build periodic seeds for those uncovered classes (first occurrence > threshold)
        new_seeds = set()
        for r in uncovered:
            # Smallest n > threshold with n % kappa == r
            base = ((threshold // kappa) + 1) * kappa + r
            if base % kappa != r:              # adjust if kappa > 1
                base += (r - base % kappa) % kappa
            new_seeds.add(base)

        # Partition pre_candidates: those whose residue is uncovered are already
        # covered by new_seeds if new_seed ≤ n; otherwise they go to finite part.
        new_finite = set()
        for n in pre_candidates:
            if n % kappa in uncovered:
                # Only add to finite if no new_seed ≤ n covers it
                covered_by_seed = any(
                    s <= n and (n - s) % kappa == 0 for s in new_seeds
                )
                if not covered_by_seed:
                    new_finite.add(n)
            else:
                new_finite.add(n)

        result = SemilinearSet(new_finite, new_seeds, kappa)
        result._clean()
        return result

    def shift(self, offset: int) -> 'SemilinearSet':
        """Shift all elements: { n + offset : n ∈ self, n + offset ≥ 0 }."""
        new_finite = {n + offset for n in self.Lambda_0 if n + offset >= 0}
        new_seeds = {s + offset for s in self.Lambda_1 if s + offset >= 0}
        return SemilinearSet(new_finite, new_seeds, self.kappa)

    def shift_down(self, offset: int = 1) -> 'SemilinearSet':
        """For X operator: {n-offset : n ∈ self, n ≥ offset}."""
        new_finite = {n - offset for n in self.Lambda_0 if n >= offset}
        new_seeds = set()
        for s in self.Lambda_1:
            if s >= offset:
                new_seeds.add(s - offset)
            else:
                # Some elements n = s + k*kappa >= offset
                # First valid: s + ceil((offset-s)/kappa)*kappa
                k = int(np.ceil((offset - s) / self.kappa))
                new_seed = s + k * self.kappa - offset
                if new_seed >= 0:
                    new_seeds.add(new_seed)
        result = SemilinearSet(new_finite, new_seeds, self.kappa)
        result._clean()
        return result

    def remove_zero(self) -> 'SemilinearSet':
        """Remove 0 from the set."""
        new_finite = self.Lambda_0 - {0}
        new_seeds = set()
        for s in self.Lambda_1:
            if s == 0:
                new_seeds.add(self.kappa)
                # Add 0 won't be there since we're removing it
            else:
                new_seeds.add(s)
        new_finite -= {0}
        return SemilinearSet(new_finite, new_seeds, self.kappa)

    def _clean(self):
        """Remove redundant elements from finite part that are covered by periodic part."""
        to_remove = set()
        for n in self.Lambda_0:
            for s in self.Lambda_1:
                if n >= s and (n - s) % self.kappa == 0:
                    to_remove.add(n)
                    break
        self.Lambda_0 -= to_remove

    def enumerate_up_to(self, N: int) -> Set[int]:
        """Enumerate all elements up to N."""
        result = {n for n in self.Lambda_0 if n <= N}
        for s in self.Lambda_1:
            n = s
            while n <= N:
                result.add(n)
                n += self.kappa
        return result

    def __repr__(self):
        parts = []
        if self.Lambda_0:
            parts.append(f"finite={sorted(self.Lambda_0)}")
        if self.Lambda_1:
            parts.append(f"seeds={sorted(self.Lambda_1)}, κ={self.kappa}")
        return f"SemilinearSet({', '.join(parts)})" if parts else "SemilinearSet(∅)"

    def __eq__(self, other):
        if not isinstance(other, SemilinearSet):
            return False
        return (self.Lambda_0 == other.Lambda_0 and
                self.Lambda_1 == other.Lambda_1 and
                self.kappa == other.kappa)


def _crt(a1: int, m1: int, a2: int, m2: int) -> Optional[tuple]:
    """Chinese Remainder Theorem: find x ≡ a1 (mod m1) and x ≡ a2 (mod m2).

    Returns (x, lcm(m1, m2)) or None if no solution.
    """
    from math import gcd
    g = gcd(m1, m2)
    if (a2 - a1) % g != 0:
        return None
    lcm_val = m1 * m2 // g
    # Extended gcd
    _, s, _ = _extended_gcd(m1, m2)
    x = a1 + m1 * ((a2 - a1) // g) * s
    x = x % lcm_val
    return (x, lcm_val)


def _extended_gcd(a: int, b: int) -> tuple:
    """Extended GCD: returns (g, s, t) with a*s + b*t = g."""
    if a == 0:
        return b, 0, 1
    g, s, t = _extended_gcd(b % a, a)
    return g, t - (b // a) * s, s
