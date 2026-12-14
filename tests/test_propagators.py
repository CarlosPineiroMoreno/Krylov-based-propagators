"""Correctness checks against a dense matrix exponential.

Uses a small random Hermitian matrix so the suite runs without PySCF; the CASCI
path is exercised by ``scripts/benchmark.py``.
"""

import numpy as np
import pytest
from scipy.linalg import expm

from krylov_adaptive import (KrylovBasis, MatvecCounter, asil, lanczos,
                             propagate_phipm, propagate_phipm_adaptive,
                             propagate_sil, sil_step)

N = 60
T_FINAL = 1.0
TOL = 1e-10


@pytest.fixture(scope="module")
def system():
    rng = np.random.default_rng(20240828)
    A = rng.standard_normal((N, N))
    A = (A + A.T) / 2
    v0 = rng.standard_normal(N) + 0j
    v0 /= np.linalg.norm(v0)
    return A, v0, expm(-1j * A * T_FINAL) @ v0


def test_lanczos_basis_is_orthonormal(system):
    A, v0, _ = system
    dec = lanczos(lambda x: A @ x, v0, 12)
    assert np.allclose(dec.Q.conj().T @ dec.Q, np.eye(12), atol=1e-12)


def test_incremental_basis_matches_one_shot(system):
    A, v0, _ = system
    matvec = lambda x: A @ x
    ref = lanczos(matvec, v0, 8)
    inc = KrylovBasis(matvec, v0, 20).get(8)
    assert np.allclose(inc.alpha, ref.alpha)
    assert np.allclose(inc.beta, ref.beta)
    assert inc.beta_m == pytest.approx(ref.beta_m)


def test_residual_based_propagators_reach_the_requested_tolerance(system):
    """Both phipm variants control the error they claim to control."""
    A, v0, exact = system
    matvec = lambda x: A @ x
    for traj in (propagate_phipm(matvec, v0, T_FINAL, m=8, tol=TOL),
                 propagate_phipm_adaptive(matvec, v0, T_FINAL, tol=TOL, m=6)):
        assert np.linalg.norm(traj.states[-1] - exact) < 1e-8


def test_apriori_criterion_is_consistent_but_not_a_tolerance(system):
    """Eq. 14 converges as eps is tightened, but eps is not the achieved error.

    It comes from inverting an asymptotic bound, dropping the prefactor and
    replacing the spectral radius by that of the projection, so it only sets an
    order of magnitude.  Here eps = 1e-10 lands around 1e-5.  This test pins the
    behaviour down rather than pretending it does not happen.
    """
    A, v0, exact = system
    matvec = lambda x: A @ x
    errors = [np.linalg.norm(
        propagate_sil(matvec, v0, T_FINAL, m=8, eps=eps).states[-1] - exact)
        for eps in (1e-6, 1e-10)]
    assert errors[1] < errors[0]        # tightening eps does help
    assert errors[1] > 1e-8             # but it does not deliver eps


def test_norm_is_conserved(system):
    A, v0, _ = system
    traj = propagate_phipm(lambda x: A @ x, v0, T_FINAL, m=8, tol=TOL)
    assert np.linalg.norm(traj.states[-1]) == pytest.approx(1.0, abs=1e-12)


def test_invariant_subspace_is_detected(system):
    """Starting from an eigenvector the residual vanishes and the propagation is
    exact for any step, so the a posteriori controller should cross t_final in a
    handful of matrix-vector products.  The a priori criterion sees only
    ||H_m|| and cannot tell the problem got easier."""
    A, _, _ = system
    w, V = np.linalg.eigh(A)
    v0 = V[:, 0].astype(np.complex128)
    exact = np.exp(-1j * w[0] * T_FINAL) * v0

    phipm = MatvecCounter(lambda x: A @ x)
    traj = propagate_phipm_adaptive(phipm, v0, T_FINAL, tol=TOL, m=6)
    assert np.abs(np.abs(np.vdot(exact, traj.states[-1])) - 1.0) < 1e-10

    ap = MatvecCounter(lambda x: A @ x)
    propagate_sil(ap, v0, T_FINAL, m=6, eps=1e-6)
    assert phipm.count < ap.count


def test_error_estimate_brackets_the_true_error(system):
    """Uncorrected, the Eq. 9 estimate stays within an order of magnitude of the
    true one-step error across a wide range of tau."""
    A, v0, _ = system
    dec = lanczos(lambda x: A @ x, v0, 10)
    for tau in (0.05, 0.1, 0.2):
        approx, est = sil_step(dec, tau, corrected=False)
        true = np.linalg.norm(expm(-1j * A * tau) @ v0 - approx)
        assert 0.1 < est / true < 10.0


def test_adaptive_dimension_costs_less_than_a_fixed_small_subspace(system):
    """The whole point of Algorithm 3: it should not be stuck with the initial m."""
    A, v0, exact = system
    matvec = lambda x: A @ x
    fixed = MatvecCounter(matvec)
    propagate_phipm(fixed, v0, T_FINAL, m=6, tol=TOL)
    adaptive = MatvecCounter(matvec)
    traj = propagate_phipm_adaptive(adaptive, v0, T_FINAL, tol=TOL, m=6)
    assert np.linalg.norm(traj.states[-1] - exact) < 1e-8
    assert adaptive.count < fixed.count


# --- the asil entry point ---------------------------------------------------

def test_asil_dispatches_to_the_same_thing_as_the_named_wrappers(system):
    """The wrappers must be nothing more than a name for a method= string."""
    A, v0, _ = system
    matvec = lambda x: A @ x
    pairs = ((asil(matvec, v0, T_FINAL, method="sil", m=8, eps=1e-6),
              propagate_sil(matvec, v0, T_FINAL, m=8, eps=1e-6)),
             (asil(matvec, v0, T_FINAL, method="phipm", m=8, tol=TOL),
              propagate_phipm(matvec, v0, T_FINAL, m=8, tol=TOL)),
             (asil(matvec, v0, T_FINAL, method="phipm_adaptive", m=6, tol=TOL),
              propagate_phipm_adaptive(matvec, v0, T_FINAL, tol=TOL, m=6)))
    for a, b in pairs:
        assert np.array_equal(a.states[-1], b.states[-1])
        assert a.steps == b.steps


def test_eps_and_tol_are_not_interchangeable(system):
    """The two are different quantities, so mixing them must fail loudly.

    Silently accepting eps= for a phipm run would hide exactly the distinction
    this package exists to measure.
    """
    A, v0, _ = system
    matvec = lambda x: A @ x
    with pytest.raises(TypeError):
        asil(matvec, v0, T_FINAL, method="phipm", m=6, eps=1e-6)
    with pytest.raises(TypeError):
        asil(matvec, v0, T_FINAL, method="sil", m=6, tol=TOL)
    with pytest.raises(TypeError):
        asil(matvec, v0, T_FINAL, method="phipm", m=6)
    with pytest.raises(ValueError):
        asil(matvec, v0, T_FINAL, method="nonsense", m=6, tol=TOL)
