"""Per-label large-N decision for Solve-Atomic, built on checker.asymptotics.

For a label l and a residue class N = i (mod K) an analysis gives
  * ``leads(i, K)``  the class leads of the exponential sums l reads
                     (raises ``Refine(p)`` if K must be refined first);
  * ``limit(leads)``  'T' / 'F' / 'U': the value of l for all large N of the
                     class, from exact limits ('U' on a boundary, for an
                     aperiodic first non-cancelling layer, ...);
  * ``coarse(leads, N)``  the verdict implied at N by the lead intervals
                     [r^N c - tail, r^N c + tail] (used to find a threshold:
                     these intervals only tighten, relative to the scale, as
                     N grows along the class);
  * ``point(Ns)``    verdicts at small N from the exact spectral values
                     (interval-valued when the spectrum is partial).
Verdict codes in arrays: 1 = T, 0 = F, -1 = U.
"""

from __future__ import annotations

import numpy as np

from checker.asymptotics import ExpSum, Combo, Layers, lim_abs, sign, cmp

T, F, U = 1, 0, -1
_TINY = 1e-15          # thresholds hard-coded in the predicates themselves
_CTINY = 1e-12


class Refine(Exception):
    def __init__(self, p):
        self.p = p


def _lead(combo, i, K):
    ld = combo.lead(i, K)
    if ld[0] == 'refine':
        raise Refine(ld[1])
    return ld


# ── interval helpers (arrays lo, hi) ────────────────────────────────────────

def _absmin(lo, hi):
    return np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))


def _absmax(lo, hi):
    return np.maximum(np.abs(lo), np.abs(hi))


def _within(lo, hi, a):          # [lo, hi] inside the open interval (-a, a)
    return (lo > -a) & (hi < a)


def _definite(lo, hi, a):        # |x| >= a for every x in [lo, hi]
    return (lo >= a) | (hi <= -a)


def _code(t_mask, f_mask):
    out = np.full(t_mask.shape, U, dtype=np.int8)
    out[f_mask] = F
    out[t_mask] = T
    return out


def _from_limit(v):
    return {T: 'T', F: 'F', U: 'U'}[v]


# ── labels on v(N) = tr(M_E^N) ──────────────────────────────────────────────

VAL_LABELS = ('l_nz', 'l_bd', 'l_rat', 'l_clust', 'l_osc', 'l_lro')


class ValAnalysis:
    min_N = 1

    def __init__(self, label: str, params: dict, layers: Layers, v1_exact: float):
        self.label = label
        self.p = params
        self.layers = layers
        self.v = ExpSum(layers)
        v = self.v
        self.k = None
        if label.startswith('l_per_'):
            self.k = int(label.split('_')[-1])
        L = label
        if L == 'l_nz':
            self.combos = {'g': Combo([(1.0, v, 0)])}
        elif L == 'l_bd':
            self.combos = {'h': Combo([(1.0, v, 0)], const=-1.0)}
        elif L in ('l_clust', 'l_lro'):
            self.combos = {'h': Combo([(1.0, v, 0)], const=-v1_exact)}
        elif L == 'l_osc':
            self.combos = {'a': Combo([(1.0, v, 0)], const=-v1_exact),
                           'b': Combo([(1.0, v, 1)], const=-v1_exact)}
        elif L == 'l_rat':
            self.combos = {'v0': Combo([(1.0, v, 0)]), 'v1': Combo([(1.0, v, 1)])}
        elif self.k is not None:
            self.combos = {'g': Combo([(1.0, v, 0), (-1.0, v, self.k)]),
                           'w': Combo([(1.0, v, self.k)])}
        else:
            raise ValueError(label)

    # leads ------------------------------------------------------------------
    def leads(self, i, K):
        out = {n: _lead(c, i, K) for n, c in self.combos.items()}
        if self.label == 'l_rat' and out['v0'][0] == 'lead' and out['v1'][0] == 'lead':
            g = self.p.get('gamma', 1.0)
            s0, s1 = sign(out['v0']), sign(out['v1'])
            h = Combo([(float(s1), self.v, 1), (-g * s0, self.v, 0)])
            out['h'] = _lead(h, i, K)
            out['_h'] = h
            out['_s'] = (s0, s1)
        return out

    # exact limits -------------------------------------------------------------
    def limit(self, ld):
        L, p = self.label, self.p
        if L == 'l_nz':
            g = ld['g']
            if g[0] == 'zero':
                return 'F'
            s = sign(g)
            return 'U' if s is None else ('T' if s > 0 else 'F')
        if L in ('l_bd', 'l_clust'):
            eps = p.get('eps', 0.01)
            a = lim_abs(ld['h'])
            if a is None:
                return 'U'
            if a == np.inf:
                return 'F'
            c = cmp(a, eps)
            return 'U' if c is None else ('T' if c < 0 else 'F')
        if L == 'l_lro':
            dl = p.get('delta', 0.01)
            a = lim_abs(ld['h'])
            if a is None:
                return 'U'
            if a == np.inf:
                return 'T'
            c = cmp(a, dl)
            return 'U' if c is None else ('T' if c > 0 else 'F')
        if L == 'l_osc':
            la, lb = lim_abs(ld['a']), lim_abs(ld['b'])
            if la == 0.0 or lb == 0.0:
                return 'F'                      # eventually |.| < 1e-15
            if la is None or lb is None:
                return 'U'
            return 'T' if sign(ld['a']) != sign(ld['b']) else 'F'
        if L == 'l_rat':
            l0 = lim_abs(ld['v0'])
            if l0 == 0.0:
                return 'F'                      # eventually |v_N| < 1e-15 -> ratio inf
            if l0 is None:
                return 'U'
            v1 = ld['v1']
            if v1[0] == 'zero':
                return 'T' if p.get('gamma', 1.0) > 0 else 'F'
            if v1[0] == 'bounded':
                return 'T' if v1[1] < ld['v0'][1] * (1 - 1e-9) else 'U'
            h = ld['h']
            if h[0] == 'zero':
                return 'F'                      # |v_{N+1}| = gamma |v_N|: not <
            s = sign(h)
            return 'U' if s is None else ('T' if s < 0 else 'F')
        if self.k is not None:                  # l_per_k: |g| <= 1e-10 + 1e-5 |w|
            g, w = ld['g'], ld['w']
            if g[0] == 'zero':
                return 'T'
            lg = lim_abs(g)
            if lg is None:
                return 'U'
            if lg == 0.0:
                return 'T'
            rg = g[1]
            lw = lim_abs(w)
            if w[0] == 'lead':
                rv = w[1]
                if rv > rg * (1 + 1e-9):
                    return 'T'
                if rv >= rg * (1 - 1e-9):        # same modulus
                    rhs = 1e-5 * abs(w[2]) + (1e-10 if rg == 1.0 else 0.0)
                    c = cmp(abs(g[2]), rhs)
                    return 'U' if c is None else ('T' if c <= 0 else 'F')
            elif w[0] == 'bounded' and w[1] >= rg * (1 - 1e-9):
                return 'U'
            # |w| negligible against |g| (or 0)
            if lg == np.inf:
                return 'F'
            c = cmp(lg, 1e-10)
            return 'U' if c is None else ('T' if c < 0 else 'F')
        return 'U'

    # intervals ----------------------------------------------------------------
    def _decide(self, I, use_h=None):
        L, p = self.label, self.p
        if L == 'l_nz':
            lo, hi = I['g']
            return _code(lo > 0, hi <= 0)
        if L in ('l_bd', 'l_clust'):
            eps = p.get('eps', 0.01)
            lo, hi = I['h']
            return _code(_within(lo, hi, eps), (hi <= -eps) | (lo >= eps))
        if L == 'l_lro':
            dl = p.get('delta', 0.01)
            lo, hi = I['h']
            return _code((lo > dl) | (hi < -dl), (lo >= -dl) & (hi <= dl))
        if L == 'l_osc':
            (alo, ahi), (blo, bhi) = I['a'], I['b']
            small = _within(alo, ahi, _TINY) | _within(blo, bhi, _TINY)
            da, db = _definite(alo, ahi, _TINY), _definite(blo, bhi, _TINY)
            sa, sb = alo > 0, blo > 0
            both = da & db & ~small
            return _code(both & (sa != sb), small | (both & (sa == sb)))
        if L == 'l_rat':
            gam = p.get('gamma', 1.0)
            (lo0, hi0), (lo1, hi1) = I['v0'], I['v1']
            zero0 = _within(lo0, hi0, _TINY)
            def0 = _definite(lo0, hi0, _TINY)
            with np.errstate(divide='ignore', invalid='ignore'):
                rmax = _absmax(lo1, hi1) / _absmin(lo0, hi0)
                rmin = _absmin(lo1, hi1) / _absmax(lo0, hi0)
            t = def0 & (rmax < gam)
            f = zero0 | (def0 & (rmin >= gam))
            if use_h is not None:
                (hlo, hhi), (s0, s1) = use_h
                sign_ok = def0 & ((lo0 > 0) == (s0 > 0)) & \
                    (((lo1 > 0) & (s1 > 0)) | ((hi1 < 0) & (s1 < 0)))
                # where the signs are known, h decides alone: the ratio of the
                # rounded values is useless once both round to the same float
                t = np.where(sign_ok, hhi < 0, t)
                f = np.where(sign_ok, zero0 | (hlo >= 0), f)
            return _code(t & ~f, f)
        if self.k is not None:
            (glo, ghi), (wlo, whi) = I['g'], I['w']
            return _code(_absmax(glo, ghi) <= 1e-10 + 1e-5 * _absmin(wlo, whi),
                         _absmin(glo, ghi) > 1e-10 + 1e-5 * _absmax(wlo, whi))
        return np.full(len(next(iter(I.values()))[0]), U, dtype=np.int8)

    def coarse(self, ld, N):
        I = {}
        for n, c in self.combos.items():
            lo, hi = c.interval(ld[n], N)
            I[n] = (np.array([lo]), np.array([hi]))
        if self.label == 'l_nz' and ld['g'][0] == 'lead':   # sign only: rescale
            lo, hi = self.combos['g'].rel_interval(ld['g'], N)
            I['g'] = (np.array([lo]), np.array([hi]))
        use_h = None
        if 'h' in ld and self.label == 'l_rat':
            hlo, hhi = ld['_h'].rel_interval(ld['h'], N)
            use_h = ((np.array([hlo]), np.array([hhi])), ld['_s'])
        return int(self._decide(I, use_h)[0])

    def point(self, Ns):
        Ns = np.asarray(Ns, dtype=np.int64)
        I = {}
        for n, c in self.combos.items():
            cen, rad = c.values(Ns)
            I[n] = (cen - rad, cen + rad)
        return self._decide(I)


# ── genuine two-point correlators ───────────────────────────────────────────

class CorrAnalysis:
    """l_corr_decay_r / l_corr_lro_r / l_corr_osc_r via a diagonalisation of
    M_E: tr(X M^n) = sum_l (R^{-1} X R)_{ll} lambda_l^n.  Only used when M_E
    is diagonalisable with a well-conditioned eigenbasis; otherwise the
    caller treats all large N as unknown."""

    def __init__(self, label, params, M_E, pred_fn):
        self.label = label
        self.p = params
        self.pred_fn = pred_fn
        self.kind = label.split('_')[2]            # decay / lro / osc
        self.r = int(label.split('_')[-1])
        self.min_N = self.r + 2
        M = np.asarray(M_E, dtype=np.complex128)
        MO = np.asarray(params['M_O'], dtype=np.complex128)
        lam, R = np.linalg.eig(M)
        if np.linalg.cond(R) > 1e8:
            raise np.linalg.LinAlgError('M_E not safely diagonalisable')
        Rinv = np.linalg.inv(R)
        layers = Layers(lam)
        self.layers = layers

        def weights(X):
            return np.einsum('ij,ji->i', Rinv @ X, R)

        r = self.r
        Mr1 = np.linalg.matrix_power(M, r - 1)
        self.V = Combo([(1.0, ExpSum(layers), 0)])
        self.B = Combo([(1.0, ExpSum(layers, weights(MO)), -1)])
        self.A = Combo([(1.0, ExpSum(layers, weights(MO @ Mr1 @ MO)), -r - 1)])
        self.A2 = None
        if self.kind == 'osc':
            Mr = Mr1 @ M
            self.A2 = Combo([(1.0, ExpSum(layers, weights(MO @ Mr @ MO)), -r - 2)])

    def leads(self, i, K):
        out = {'V': _lead(self.V, i, K), 'B': _lead(self.B, i, K), 'A': _lead(self.A, i, K)}
        if self.A2 is not None:
            out['A2'] = _lead(self.A2, i, K)
        return out

    @staticmethod
    def _q(x, v):
        """lim x/v on the class (v a 'lead' with |v| not -> 0)."""
        r = v[1]
        if x[0] == 'zero':
            return 0.0
        if x[1] < r * (1 - 1e-9):
            return 0.0
        if x[0] == 'lead' and x[1] <= r * (1 + 1e-9):
            return x[2] / v[2]
        return None

    def limit(self, ld):
        dl = self.p.get('delta', 0.01)
        lv = lim_abs(ld['V'])
        if lv == 0.0:                               # C = 0.0 once |v| < 1e-15
            return {'decay': 'T', 'lro': 'F', 'osc': 'F'}[self.kind]
        if lv is None or ld['V'][0] != 'lead':
            return 'U'

        def clim(A):
            qa, qb = self._q(A, ld['V']), self._q(ld['B'], ld['V'])
            return None if (qa is None or qb is None) else qa - qb * qb

        C = clim(ld['A'])
        if C is None:
            return 'U'
        if self.kind == 'decay':
            c = cmp(abs(C), dl)
            return 'U' if c is None else ('T' if c < 0 else 'F')
        if self.kind == 'lro':
            c = cmp(abs(C), dl)
            return 'U' if c is None else ('T' if c > 0 else 'F')
        C2 = clim(ld['A2'])
        if C2 is None or abs(C) < 1e-9 or abs(C2) < 1e-9:
            return 'U'
        return 'T' if np.sign(C) != np.sign(C2) else 'F'

    def coarse(self, ld, N):
        dl = self.p.get('delta', 0.01)
        vlo, vhi = self.V.interval(ld['V'], N)
        if vlo > -_TINY and vhi < _TINY:            # predicate returns C = 0.0
            Cs = [(0.0, 0.0), (0.0, 0.0)]
        elif not (vlo >= _TINY or vhi <= -_TINY):
            return U
        else:
            vmin, vmax = sorted([abs(vlo), abs(vhi)])

            def div(x):
                lo, hi = x
                cands = [lo / vlo, lo / vhi, hi / vlo, hi / vhi]
                return min(cands), max(cands)

            qb = div(self.B.interval(ld['B'], N))
            sq = (0.0 if qb[0] <= 0 <= qb[1] else min(qb[0] ** 2, qb[1] ** 2),
                  max(qb[0] ** 2, qb[1] ** 2))
            Cs = []
            for nm, comb in (('A', self.A), ('A2', self.A2)):
                if comb is None:
                    continue
                qa = div(comb.interval(ld[nm], N))
                Cs.append((qa[0] - sq[1], qa[1] - sq[0]))
        lo, hi = Cs[0]
        amax, amin = max(abs(lo), abs(hi)), (0.0 if lo <= 0 <= hi else min(abs(lo), abs(hi)))
        if self.kind == 'decay':
            return T if amax < dl else (F if amin >= dl else U)
        if self.kind == 'lro':
            return T if amin > dl else (F if amax <= dl else U)
        lo2, hi2 = Cs[1]
        small = (lo > -_CTINY and hi < _CTINY) or (lo2 > -_CTINY and hi2 < _CTINY)
        if small:
            return F
        if (lo >= _CTINY or hi <= -_CTINY) and (lo2 >= _CTINY or hi2 <= -_CTINY):
            return T if (lo > 0) != (lo2 > 0) else F
        return U

    def point(self, Ns):
        """Small N from the same diagonalisation (C(r, N) as the predicate
        computes it, incl. its 1e-15 / 1e-12 cut-offs and its domain)."""
        Ns = np.asarray(Ns, dtype=np.int64)
        dl = self.p.get('delta', 0.01)
        r = self.r
        out = np.full(len(Ns), U, dtype=np.int8)
        V = self.V.values(Ns)[0]
        B = self.B.values(Ns)[0]

        def corr(Acomb, sep):
            A = Acomb.values(Ns)[0]
            with np.errstate(divide='ignore', invalid='ignore'):
                C = A / V - (B / V) ** 2
            C = np.where(np.abs(V) < _TINY, 0.0, C)
            return np.where(Ns > sep, C, np.nan)    # predicate needs sep <= N-1
        C = corr(self.A, r)
        if self.kind == 'decay':
            out = np.where(np.isnan(C), U, np.where(np.abs(C) < dl, T, F))
        elif self.kind == 'lro':
            out = np.where(np.isnan(C), U, np.where(np.abs(C) > dl, T, F))
        else:
            C2 = corr(self.A2, r + 1)
            osc = (np.abs(C) >= _CTINY) & (np.abs(C2) >= _CTINY) & (np.sign(C) != np.sign(C2))
            out = np.where(Ns <= r + 1, F, np.where(osc, T, F))
        return out.astype(np.int8)
