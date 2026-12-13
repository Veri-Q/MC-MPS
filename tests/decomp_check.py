"""Random block structures: the decomposition must recover the block sizes,
every block must pass the Burnside test, and traces must split.

    python decomp_check.py TRIALS
"""

import sys

import numpy as np

import conftest  # noqa: F401
from transfer_operator.irreducible import irreducible_decomposition, algebra_dimension


def random_block(d, nk, rng):
    return [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(nk)]


def instance(rng):
    nk = int(rng.integers(2, 4))
    dims, blocks = [], []
    for _ in range(int(rng.integers(1, 4))):
        d = int(rng.integers(1, 4))
        B = random_block(d, nk, rng)
        dims.append(d)
        blocks.append(B)
        if rng.random() < 0.5:                     # repeat up to a phase / scale
            ph = np.exp(1j * rng.choice([np.pi, np.pi / 3, 1.0, 0.0]))
            sc = rng.choice([1.0, 0.7])
            dims.append(d)
            blocks.append([sc * ph * b for b in B])
    D = sum(dims)
    A = []
    for k in range(nk):
        M = np.zeros((D, D), complex)
        o = 0
        for d, B in zip(dims, blocks):
            M[o:o + d, o:o + d] = B[k]
            M[o:o + d, o + d:] = 0.3 * rng.normal(size=(d, D - o - d)) if rng.random() < 0.3 else 0
            o += d
        A.append(M)
    Q, _ = np.linalg.qr(rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D)))
    return [Q @ M @ Q.conj().T for M in A], sorted(dims)


def main(trials):
    rng = np.random.default_rng(2026)
    fails = 0
    for t in range(trials):
        A, dims = instance(rng)
        comps = irreducible_decomposition(A)
        got = sorted(b.shape[1] for b, _ in comps)
        burn = all(algebra_dimension(Bs) == Bs[0].shape[0] ** 2 for _, Bs in comps)
        word = list(rng.integers(0, len(A), size=5))
        full = np.trace(np.linalg.multi_dot([A[k] for k in word]))
        parts = sum(np.trace(np.linalg.multi_dot([Bs[k] for k in word])) for _, Bs in comps)
        scale = float(np.prod([np.linalg.norm(A[k], 2) for k in word]))   # size of the terms
        ok = (got == dims) and burn and abs(full - parts) < 1e-6 * max(1.0, scale)
        if not ok:
            fails += 1
            print(f"trial {t}: dims {dims} got {got} burnside {burn} trace_err {abs(full - parts):.2e} rel(scale) {abs(full - parts) / max(1.0, scale):.2e}")
    print(f"{trials - fails}/{trials} random block structures recovered")
    return fails


if __name__ == "__main__":
    sys.exit(1 if main(int(sys.argv[1]) if len(sys.argv) > 1 else 200) else 0)
