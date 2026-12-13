"""Soundness check of solve_atomic: Omega+ must contain, Omega- must avoid,
the brute-force truth for N <= NMAX.  Truth comes from powers of M_E in
double precision; lengths whose truth is within MARGIN of a predicate
boundary are reported as ambiguous and not compared.

    python soundness.py NMAX            (prints a table; exit code 1 on a violation)
"""

import sys

import numpy as np

import conftest  # noqa: F401  (path + mlx stub)
import models_small as ms
from checker.solve_atomic import solve_atomic, clear_decomposition_cache

MARGIN = 1e-9
REL_MARGIN = 1e-12      # relative to sum |lambda|^N: double-precision model data
SCALE = None

LABELS = [("l_nz", {}), ("l_bd", {"eps": 0.05}), ("l_rat", {"gamma": 1.0}),
          ("l_rat", {"gamma": 0.95}), ("l_clust", {"eps": 0.05}), ("l_osc", {}),
          ("l_lro", {"delta": 0.05}), ("l_per_2", {}), ("l_per_3", {})]


def models():
    out = {
        "ex1": ms.ex1(),
        "twisted_pi": ms.twisted(np.pi),
        "twisted_pi3": ms.twisted(np.pi / 3),
        "twisted_1rad": ms.twisted(1.0),
        "ghz": ms.ghz(),
        "upper_tri": ms.upper_triangular(),
        "injective": ms.injective2(3),
        "aklt": ms.aklt(),
    }
    out["aklt_x0.98"] = [0.98 * a for a in ms.aklt()]            # rho < 1
    out["twisted_pi3_x1.01"] = [1.01 * a for a in ms.twisted(np.pi / 3)]   # rho > 1
    out["ex1_x0.99"] = [0.99 * a for a in ms.ex1()]
    return out


def traces(M, nmax, dps=50):
    """tr(M^N) for N <= nmax+3 at ``dps`` decimal digits (mpmath eigenvalues of
    the given double matrix): double-precision powers lose everything where
    v(N) cancels to ~0 while M^N has entries ~1e13."""
    import mpmath as mp
    mp.mp.dps = dps
    lam = mp.eig(mp.matrix(M.tolist()), left=False, right=False)
    v = np.zeros(nmax + 4)
    scale = np.zeros(nmax + 4)
    pw = [mp.mpc(1)] * len(lam)
    for N in range(1, nmax + 4):
        pw = [p * l for p, l in zip(pw, lam)]
        v[N] = float(mp.re(mp.fsum(pw)))
        scale[N] = float(mp.fsum([abs(p) for p in pw]))
    global SCALE
    SCALE = scale
    return v


def truth(label, p, v, N):
    """(value, ambiguous) for the predicate at N from the trace table v."""
    global MARGIN
    MARGIN = 1e-9 + REL_MARGIN * max(SCALE[N], SCALE[min(N + 3, len(SCALE) - 1)])
    if label == "l_nz":
        return v[N] > 0, abs(v[N]) < MARGIN
    if label == "l_bd":
        e = p["eps"]
        return abs(v[N] - 1) < e, abs(abs(v[N] - 1) - e) < MARGIN
    if label in ("l_clust", "l_lro"):
        e = p.get("eps", p.get("delta"))
        d = abs(v[N] - v[1])
        return (d < e if label == "l_clust" else d > e), abs(d - e) < MARGIN
    if label == "l_osc":
        a, b = v[N] - v[1], v[N + 1] - v[1]
        amb = min(abs(a), abs(b)) < MARGIN
        return (abs(a) >= 1e-15 and abs(b) >= 1e-15 and np.sign(a) != np.sign(b)), amb
    if label == "l_rat":
        g = p["gamma"]
        if abs(v[N]) < MARGIN:
            return False, True
        q = abs(v[N + 1] / v[N])
        return q < g, abs(q - g) < MARGIN
    if label.startswith("l_per_"):
        k = int(label.split("_")[-1])
        g, w = abs(v[N] - v[N + k]), abs(v[N + k])
        rhs = 1e-10 + 1e-5 * w
        return g <= rhs, abs(g - rhs) < MARGIN
    raise ValueError(label)


def run(nmax):
    bad = 0
    for name, A in models().items():
        M = ms.transfer(A)
        v = traces(M, nmax)
        for label, p in LABELS:
            clear_decomposition_cache()
            op, om = solve_atomic(A, M, label, p, verbose=False)
            miss = wrong = amb = 0
            examples = []
            for N in range(1, nmax + 1):
                t, a = truth(label, p, v, N)
                if a:
                    amb += 1
                    continue
                if t and not op.contains(N):
                    miss += 1
                    examples.append(("miss", N))
                if (not t) and om.contains(N):
                    wrong += 1
                    examples.append(("wrong", N))
            und = sum(1 for N in range(1, nmax + 1) if op.contains(N) and not om.contains(N))
            flag = "VIOLATION" if (miss or wrong) else "ok"
            bad += miss + wrong
            tag = f"{label}{p}" if p else label
            print(f"{name:18s} {tag:28s} {flag:9s} miss={miss} wrong={wrong} "
                  f"undecided={und} ambiguous={amb} {examples[:4]}")
    return bad


if __name__ == "__main__":
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    sys.exit(1 if run(nmax) else 0)
