import numpy as np

import models_small as ms
import soundness
from checker.solve_atomic import solve_atomic, clear_decomposition_cache
from transfer_operator.spectral import peripheral_phase_period


def test_sound_small_n():
    assert soundness.run(120) == 0


def test_kappa_from_whole_spectrum():
    for phi, want in [(np.pi, 2), (np.pi / 3, 6), (1.0, None)]:
        M = ms.transfer(ms.twisted(phi))
        e = np.linalg.eigvals(M)
        per = e[np.abs(np.abs(e) - 1) < 1e-9]
        assert peripheral_phase_period(per) == want


def test_ex1_exact():
    A = ms.ex1()
    M = ms.transfer(A)
    clear_decomposition_cache()
    op, om = solve_atomic(A, M, "l_nz", {}, verbose=False)
    # psi_N = 0 exactly for odd N; Gamma(2m) > 0
    assert all(om.contains(N) == (N % 2 == 0) for N in range(1, 400))
    assert all(op.contains(N) == om.contains(N) for N in range(1, 400))


def test_aklt_ratio_exact():
    A = ms.aklt()
    M = ms.transfer(A)
    clear_decomposition_cache()
    op, om = solve_atomic(A, M, "l_rat", {"gamma": 1.0}, verbose=False)
    assert all(om.contains(N) == (N % 2 == 0) for N in range(1, 400))
    # N = 1: v(1) = tr(M_E) = 0 cancels across layers of different modulus;
    # against the predicate's hard 1e-15 cut-off this stays undecided (Omega+ only)
    assert op.contains(1) and not om.contains(1)
    assert all(op.contains(N) == om.contains(N) for N in range(2, 400))


def test_irrational_phase_is_undecided_not_wrong():
    A = ms.twisted(1.0)
    M = ms.transfer(A)
    clear_decomposition_cache()
    op, om = solve_atomic(A, M, "l_bd", {"eps": 0.05}, verbose=False)
    assert all(op.contains(N) for N in range(300, 3000))     # no false exclusion
