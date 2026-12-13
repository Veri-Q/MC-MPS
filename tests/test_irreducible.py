import itertools

import numpy as np
import pytest

from transfer_operator.irreducible import irreducible_decomposition, algebra_dimension
import models_small as ms


CASES = {
    "ex1": (ms.ex1(), [1, 1, 2]),
    "twisted_pi": (ms.twisted(np.pi), [2, 2]),
    "twisted_pi3": (ms.twisted(np.pi / 3), [2, 2]),
    "twisted_1rad": (ms.twisted(1.0), [2, 2]),
    "twisted_0": (ms.twisted(0.0), [2, 2]),
    "ghz": (ms.ghz(), [1, 1]),
    "upper_triangular": (ms.upper_triangular(), [2, 2]),
    "injective": (ms.injective2(3), [2]),
    "aklt": (ms.aklt(), [2]),
}


@pytest.mark.parametrize("name", list(CASES))
def test_block_dims_and_irreducible(name):
    Ks, dims = CASES[name]
    comps = irreducible_decomposition(Ks)
    assert sorted(b.shape[1] for b, _ in comps) == dims
    for _, Bs in comps:
        d = Bs[0].shape[0]
        assert algebra_dimension(Bs) == d * d          # Burnside: irreducible


@pytest.mark.parametrize("name", list(CASES))
def test_traces_decompose(name):
    Ks, _ = CASES[name]
    comps = irreducible_decomposition(Ks)
    B = np.concatenate([b for b, _ in comps], axis=1)
    assert np.allclose(B.conj().T @ B, np.eye(B.shape[1]))
    for word in itertools.islice(itertools.product(range(len(Ks)), repeat=4), 40):
        full = np.trace(np.linalg.multi_dot([Ks[k] for k in word]))
        parts = sum(np.trace(np.linalg.multi_dot([Bs[k] for k in word])) for _, Bs in comps)
        assert abs(full - parts) < 1e-9
