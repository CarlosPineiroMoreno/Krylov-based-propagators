"""Global Chebyshev against a dense matrix exponential."""

import numpy as np
import pytest
from scipy.linalg import expm

from krylov_adaptive.exponentials.chebyshev import (chebyshev_expm, chebyshev_terms,
                                       propagate_chebyshev, spectral_bounds)

DIM = 60


@pytest.fixture(scope="module")
def system():
    rng = np.random.default_rng(7)
    a = rng.standard_normal((DIM, DIM))
    H = (a + a.T) / 2 - 30.0 * np.eye(DIM)        # offset, as a CI Hamiltonian has
    v = rng.standard_normal(DIM)
    return H, v / np.linalg.norm(v)


def test_bounds_enclose_spectrum(system):
    H, _ = system
    E = np.linalg.eigvalsh(H)
    emin, emax = spectral_bounds(lambda x: H @ x, DIM)
    assert emin < E[0] and emax > E[-1]


@pytest.mark.parametrize("tol", [1e-4, 1e-8, 1e-12])
def test_error_within_tolerance(system, tol):
    """The Bessel tail is a rigorous bound once the bounds enclose the spectrum."""
    H, v = system
    t = 7.0
    res = propagate_chebyshev(lambda x: H @ x, v, t, tol)
    err = np.linalg.norm(res.state - expm(-1j * t * H) @ v)
    assert err <= tol
    assert err > tol * 1e-4          # and not wastefully far below it


def test_truncations_share_one_recursion(system):
    H, v = system
    E = np.linalg.eigvalsh(H)
    lo, hi = E[0] - 0.1, E[-1] + 0.1
    t = 3.0
    Ks = [chebyshev_terms((hi - lo) / 2 * t, tol) for tol in (1e-3, 1e-9)]
    calls = []
    states = chebyshev_expm(lambda x: calls.append(1) or H @ x, v, t, lo, hi, Ks)
    assert len(calls) == max(Ks) - 1
    for K, s in zip(Ks, states):
        alone, = chebyshev_expm(lambda x: H @ x, v, t, lo, hi, [K])
        np.testing.assert_allclose(s, alone, atol=1e-14)


def test_bad_bounds_detected(system):
    H, v = system
    E = np.linalg.eigvalsh(H)
    with pytest.raises(RuntimeError, match="enclose"):
        chebyshev_expm(lambda x: H @ x, v, 20.0, E[0] + 1.0, E[-1], [400])


def test_cfet_with_chebyshev_inner():
    """Same dt control, Chebyshev in place of Lanczos: same accuracy."""
    import krylov_adaptive as ka
    from krylov_adaptive.models.chain import build_driven_model, reference_solution

    s = ka.System.chain(dim=48)
    ref = reference_solution(build_driven_model(dim=48), s.psi0, 3.0)
    for inner in (ka.Krylov(60), ka.Chebyshev()):
        r = ka.propagate(s, 3.0, scheme=ka.CFET("cf4"), exponential=inner,
                         controller=ka.StepDoubling(), tol=1e-7)
        assert np.linalg.norm(r.state - ref) < 1e-7
