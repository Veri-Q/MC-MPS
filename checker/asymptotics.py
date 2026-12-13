"""Exact large-N analysis of exponential sums, per residue class.

Every quantity an atomic label reads is an exponential sum over the
eigenvalues lambda_l of M_E:

    S(N) = Re sum_l w_l lambda_l^N          (v(N) = tr(M_E^N): all w_l = 1).

This holds for every matrix: tr(M^N) is the sum of the N-th powers of the
eigenvalues with algebraic multiplicity, Jordan blocks or not.

Eigenvalues are grouped into *layers* of equal modulus r_j.  In a layer whose
phases are all roots of unity (order q_l), sum_{l in layer} w_l (lambda_l/r_j)^N
depends only on N mod p_j (p_j = lcm q_l); the phases are snapped to the exact
roots of unity, and for integer weights a coefficient that is numerically 0
is an exact cancellation and is set to 0.  A layer with a phase that is not a
root of unity is *aperiodic*.

For a combination g(N) = sum_t a_t S_t(N + s_t) + const and a residue class
N = i (mod K) (K a multiple of the periods used), ``Combo.lead`` scans the
layers from the largest modulus down:
  * ('zero',)             g = 0 on the class (all layers cancel exactly);
  * ('lead', r, c, j)     g(N) = r^N c + e(N), |e(N)| <= tail_{>j}(N);
  * ('bounded', r, j)     |g(N)| <= tail_{>=j}(N) = O(r^N), sign unknown
                          (first non-cancelling layer is aperiodic, or only
                          the unknown part of a partial spectrum remains);
  * ('refine', p)         the class must be split modulo lcm(K, p) first.
Degenerate layers are thus skipped layer by layer (the refinement of the
paper's Alg.2), and the tail bound is explicit, so the interval
[r^N c - tail, r^N c + tail] contains g(N) for every N of the class.
Partial spectra (ARPACK) are handled by bounding the unknown eigenvalues by
count x (smallest known modulus)^N.
"""

from __future__ import annotations

from math import gcd
from typing import Dict, List, Optional, Tuple

import numpy as np

from transfer_operator.spectral import _root_of_unity_order

LAYER_TOL = 1e-8     # relative: |r_a - r_b| <= LAYER_TOL * r_a  -> same layer
ZERO_TOL = 1e-9      # relative to the layer's weight: exact cancellation
UNIT_TOL = 1e-10     # |r - 1| below this: r is exactly 1
PMAX = 4096          # largest layer period / class modulus accepted
_ROUND = 64 * np.finfo(float).eps   # per-step relative rounding allowance


def _pow(a: float, n) -> float:
    """a**n as a float, inf/0 instead of OverflowError."""
    with np.errstate(over='ignore', under='ignore'):
        return float(np.power(np.float64(a), n))


def _lcm(a: int, b: int) -> int:
    return a * b // gcd(a, b)


class Layers:
    """Eigenvalues of M_E grouped by modulus, with root-of-unity phases."""

    def __init__(self, eigenvalues: np.ndarray, n_total: Optional[int] = None):
        ev = np.asarray(eigenvalues, dtype=np.complex128)
        order = np.argsort(-np.abs(ev), kind='stable')
        ev = ev[order]
        self.order = order                    # weights must be permuted alike
        self.eigs = ev
        self.n_total = len(ev) if n_total is None else int(n_total)
        self.n_unknown = self.n_total - len(ev)
        mods = np.abs(ev)
        self.r_unknown = float(mods[-1]) if (self.n_unknown > 0 and len(ev)) else 0.0

        self.layers: List[dict] = []
        start = 0
        while start < len(ev):
            r0 = mods[start]
            end = start + 1
            while end < len(ev) and abs(mods[end] - r0) <= LAYER_TOL * max(r0, 1e-300):
                end += 1
            idx = np.arange(start, end)
            r = float(np.mean(mods[idx]))
            if abs(r - 1.0) < UNIT_TOL:
                r = 1.0
            if r < 1e-14 * max(mods[0], 1e-300):
                r = 0.0
            k = np.zeros(len(idx), dtype=np.int64)
            q = np.ones(len(idx), dtype=np.int64)
            period = 1
            if r > 0:
                for a, l in enumerate(idx):
                    t = float(np.mod(np.angle(ev[l]) / (2 * np.pi), 1.0))
                    qq = _root_of_unity_order(t)
                    if qq is None:
                        period = None
                        break
                    q[a] = qq
                    k[a] = int(round(t * qq)) % qq
                    period = _lcm(period, qq)
                    if period > PMAX:
                        period = None
                        break
            self.layers.append(dict(r=r, idx=idx, k=k, q=q, period=period))
            start = end

    def index_of_unit(self) -> Optional[int]:
        for j, L in enumerate(self.layers):
            if L['r'] == 1.0:
                return j
        return None

    def top_period(self) -> int:
        if not self.layers or self.layers[0]['r'] == 0.0:
            return 1
        return self.layers[0]['period'] or 1


class ExpSum:
    """S(N) = Re sum_l w_l lambda_l^N over the eigenvalues of ``layers``."""

    def __init__(self, layers: Layers, weights: Optional[np.ndarray] = None,
                 unknown_weight: float = 1.0):
        self.L = layers
        self.exact = weights is None          # integer weights: snap cancellations
        if weights is None:
            w = np.ones(len(layers.eigs), complex)
        else:
            w = np.asarray(weights, dtype=np.complex128)[layers.order]
        self.w = w
        self.unknown_weight = unknown_weight
        self.absw = [float(np.sum(np.abs(w[Ly['idx']]))) for Ly in layers.layers]
        # coefficient tables over residues mod period (periodic layers)
        self.tables = []
        for j, Ly in enumerate(layers.layers):
            p = Ly['period']
            if p is None or Ly['r'] == 0.0:
                self.tables.append(None)
                continue
            t = np.arange(p)
            ph = np.exp(2j * np.pi * (np.outer(t, Ly['k']) % Ly['q']) / Ly['q'])
            tab = np.real(ph @ w[Ly['idx']])
            if self.exact:
                tab = np.where(np.abs(tab) <= ZERO_TOL * max(self.absw[j], 1.0), 0.0, tab)
            self.tables.append(tab)

    def coeff(self, j: int, n: int) -> float:
        """Re sum_{l in layer j} w_l (lambda_l / r_j)^n (periodic layer)."""
        tab = self.tables[j]
        return float(tab[n % len(tab)])

    def values(self, Ns: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Centre and radius of S(N) for an array of exponents N >= 0."""
        Ns = np.asarray(Ns, dtype=np.int64)
        c = np.zeros(len(Ns))
        rad = np.zeros(len(Ns))
        for j, Ly in enumerate(self.L.layers):
            r = Ly['r']
            if r == 0.0:
                c += np.where(Ns == 0, float(np.real(np.sum(self.w[Ly['idx']]))), 0.0)
                continue
            with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                rN = r ** Ns.astype(float)
                # rounding: |w| r^N per eigenvalue, relative error ~ (N+1) eps
                rnd = _ROUND * (Ns + 1) * rN * self.absw[j]
                if self.tables[j] is not None:
                    coef = self.tables[j][Ns % len(self.tables[j])]
                    c += rN * coef
                    rad += np.where(coef == 0.0, 0.0, rnd)   # exact zeros stay exact
                else:
                    lam = self.L.eigs[Ly['idx']]
                    c += np.real((lam[None, :] ** Ns[:, None]) @ self.w[Ly['idx']])
                    rad += rnd
        if self.L.n_unknown > 0:
            with np.errstate(over='ignore'):
                rad += self.L.n_unknown * self.unknown_weight * self.L.r_unknown ** Ns.astype(float)
        return c, rad


class Combo:
    """g(N) = sum_t a_t S_t(N + s_t) + const, all S_t on the same Layers."""

    def __init__(self, terms: List[Tuple[float, ExpSum, int]], const: float = 0.0):
        self.terms = terms
        self.const = float(const)
        self.L = terms[0][1].L
        self.unit = self.L.index_of_unit()
        # position of the constant (modulus 1) among the layers
        self.cpos = self.unit if self.unit is not None else next(
            (j for j, Ly in enumerate(self.L.layers) if Ly['r'] < 1.0), len(self.L.layers))

    # per-layer scale  sum_t |a_t| r_j^{s_t} |w|_j
    def _scale(self, j: int) -> float:
        r = self.L.layers[j]['r']
        s = sum(abs(a) * _pow(r, sh) * S.absw[j] for a, S, sh in self.terms)
        if j == self.unit:
            s += abs(self.const)
        return s

    def lead(self, i: int, K: int):
        const_left = self.const if self.unit is None else 0.0
        for j, Ly in enumerate(self.L.layers):
            r = Ly['r']
            if const_left != 0.0 and j == self.cpos:  # virtual layer of modulus 1
                return ('lead', 1.0, const_left, ('const', j))
            if r == 0.0:
                break
            sc = self._scale(j)
            if sc == 0.0:
                continue
            p = Ly['period']
            if p is None:
                return ('bounded', r, j)
            if K % p:
                return ('refine', p)
            c = sum(a * _pow(r, sh) * S.coeff(j, i + sh) for a, S, sh in self.terms)
            if j == self.unit:
                c += self.const
            if abs(c) <= ZERO_TOL * max(sc, 1e-300):
                continue
            return ('lead', r, c, j)
        if const_left != 0.0:
            return ('lead', 1.0, const_left, ('const', len(self.L.layers)))
        if self.L.n_unknown > 0:
            return ('bounded', self.L.r_unknown, len(self.L.layers))
        return ('zero',)

    def tail(self, N: int, j_from: int, with_const: bool = True) -> float:
        """Bound on |sum over layers >= j_from (and the unknown part)| at N."""
        tot = abs(self.const) if (with_const and j_from <= self.cpos) else 0.0
        for j in range(j_from, len(self.L.layers)):
            r = self.L.layers[j]['r']
            for a, S, sh in self.terms:
                e = N + sh
                if r == 0.0:
                    tot += abs(a) * S.absw[j] * (1.0 if e == 0 else 0.0)
                else:
                    tot += abs(a) * S.absw[j] * _pow(r, e)
        if self.L.n_unknown > 0:
            for a, S, sh in self.terms:
                tot += abs(a) * self.L.n_unknown * S.unknown_weight * _pow(self.L.r_unknown, N + sh)
        return tot

    def interval(self, lead, N: int) -> Tuple[float, float]:
        """Interval containing g(N), from the class lead (N in the class)."""
        kind = lead[0]
        if kind == 'zero':
            return 0.0, 0.0
        if kind == 'bounded':
            t = self.tail(N, lead[2])
            return -t, t
        _, r, c, j = lead
        if isinstance(j, tuple):                     # virtual constant layer
            t = self.tail(N, j[1], with_const=False)
            return c - t, c + t
        centre = _pow(r, N) * c
        t = self.tail(N, j + 1)
        return centre - t, centre + t

    def rel_interval(self, lead, N: int) -> Tuple[float, float]:
        """Interval containing g(N) / r^N (lead modulus r): same signs as g(N),
        computed without forming r^N, so no underflow/overflow."""
        kind = lead[0]
        if kind == 'zero':
            return 0.0, 0.0
        if kind == 'bounded':
            return -np.inf, np.inf
        _, r, c, j = lead
        j_from = j[1] if isinstance(j, tuple) else j + 1
        tot = 0.0
        if not isinstance(j, tuple) and j_from <= self.cpos:
            tot += abs(self.const) / _pow(r, N) if r != 1.0 else abs(self.const)
        for jj in range(j_from, len(self.L.layers)):
            rj = self.L.layers[jj]['r']
            if rj == 0.0:
                continue
            for a, S, sh in self.terms:
                tot += abs(a) * S.absw[jj] * _pow(rj / r, N) * _pow(rj, sh)
        if self.L.n_unknown > 0:
            for a, S, sh in self.terms:
                tot += abs(a) * self.L.n_unknown * S.unknown_weight * \
                    _pow(self.L.r_unknown / r, N) * _pow(self.L.r_unknown, sh)
        return c - tot, c + tot

    def values(self, Ns: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Centre/radius of g(N) for an array of N (direct evaluation)."""
        c = np.full(len(Ns), self.const)
        rad = np.zeros(len(Ns))
        for a, S, sh in self.terms:
            cc, rr = S.values(np.asarray(Ns) + sh)
            c += a * cc
            rad += abs(a) * rr
        return c, rad


# ── limits from leads ───────────────────────────────────────────────────────

def lim_abs(lead):
    """lim |g(N)| on the class: 0.0, np.inf, a positive value, or None (unknown)."""
    kind = lead[0]
    if kind == 'zero':
        return 0.0
    r = lead[1]
    if kind == 'bounded':
        return 0.0 if r < 1.0 else None
    if r > 1.0:
        return np.inf
    if r < 1.0:
        return 0.0
    return abs(lead[2])


def sign(lead):
    if lead[0] == 'zero':
        return 0
    if lead[0] == 'lead':
        return 1 if lead[2] > 0 else -1
    return None


def cmp(a: float, b: float, tol: float = 1e-9) -> Optional[int]:
    """-1 / +1 if a < b / a > b beyond a relative tolerance, None on the boundary."""
    if a == np.inf and b == np.inf:
        return None
    if abs(a - b) <= tol * max(abs(a), abs(b), 1.0):
        return None
    return -1 if a < b else 1
