"""Small MPS families with known block structure, for tests and soundness checks."""

import numpy as np

_s2, _s3 = np.sqrt(2.0), np.sqrt(3.0)
_w8 = np.exp(1j * np.pi / 4)


def ex1():
    """CAV Example 1 (blocks of dims 2, 1, 1; B_3 = -B_2)."""
    a1, a2 = _s3 / 6 + _s2 / 4, -_s3 / 6 + _s2 / 4
    a3, a4 = _s3 * _w8 / 6 + _s2 / 4, -_s3 * _w8 / 6 + _s2 / 4
    a5, a6 = _s3 / 6, -_s3 / 6
    return [np.array(m, complex) for m in (
        [[0, 0, a1, a2], [0, 0, a2, a1], [a1, a2, 0, 0], [a2, a1, 0, 0]],
        [[0, 0, a3, a4], [0, 0, a4, a3], [a3, a4, 0, 0], [a4, a3, 0, 0]],
        [[a5, a6, 0, 0], [a6, a5, 0, 0], [0, 0, a6, a5], [0, 0, a5, a6]])]


def injective2(seed=0):
    """A random trace-preserving 2x2 Kraus pair (irreducible, primitive)."""
    rng = np.random.default_rng(seed)
    G = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    S = sum(g.conj().T @ g for g in G)
    w, V = np.linalg.eigh(S)
    Sm = V @ np.diag(w ** -0.5) @ V.conj().T
    return [g @ Sm for g in G]


def twisted(phi, seed=0):
    """A (+) e^{i phi} A: two copies of one block, differing by a phase."""
    G = injective2(seed)
    Z = np.zeros((2, 2))
    return [np.block([[g, Z], [Z, np.exp(1j * phi) * g]]) for g in G]


def ghz():
    return [np.diag([1.0, 0.0]).astype(complex), np.diag([0.0, 1.0]).astype(complex)]


def upper_triangular(seed=1):
    """[[B1, C], [0, B2]]: invariant first block without invariant complement."""
    rng = np.random.default_rng(seed)
    B1 = injective2(seed)
    B2 = [0.8 * b for b in injective2(seed + 7)]
    return [np.block([[b1, rng.normal(size=(2, 2))], [np.zeros((2, 2)), b2]]).astype(complex)
            for b1, b2 in zip(B1, B2)]


def aklt():
    X = np.array([[0, 1], [1, 0]], complex)
    Y = np.array([[0, -1j], [1j, 0]], complex)
    Z = np.diag([1.0, -1.0]).astype(complex)
    return [P / _s3 for P in (X, Y, Z)]


def transfer(Ks):
    return sum(np.kron(K, K.conj()) for K in Ks)
