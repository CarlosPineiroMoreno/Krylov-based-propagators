"""Correctness checks for the arbitrary-order Magnus expansion.

Small random Hermitian matrices throughout, so the suite stays fast and needs no
PySCF.  The reference propagator is a dense high-order ODE solve.
"""

from fractions import Fraction

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from krylov_adaptive.algebra.dense import bernoulli, magnus, magnus_terms

DIM = 5
T0 = 0.4


@pytest.fixture(scope="module")
def system():
    """``H(t) = H0 + f(t) H1 + g(t) H2`` with deliberately non-commuting terms."""
    rng = np.random.default_rng(20260831)

    def hermitian():
        m = rng.standard_normal((DIM, DIM)) + 1j * rng.standard_normal((DIM, DIM))
        return m + m.conj().T

    h = [hermitian(), hermitian(), hermitian()]
    a = [None,
         lambda t: np.cos(1.7 * t) + 0.3 * t,
         lambda t: np.exp(-0.5 * t) * np.sin(2.1 * t)]
    return h, a


def reference(h, a, t0, dt):
    """``U(t0+dt, t0)`` by dense integration, tight enough to test order 11."""
    def hamiltonian(t):
        out = h[0].astype(complex).copy()
        for matrix, scalar in zip(h[1:], a[1:]):
            out = out + scalar(t) * matrix
        return out

    def rhs(t, y):
        return (-1j * (hamiltonian(t) @ y.reshape(DIM, DIM))).ravel()

    sol = solve_ivp(rhs, (t0, t0 + dt), np.eye(DIM, dtype=complex).ravel(),
                    method="DOP853", rtol=1e-13, atol=1e-15)
    return sol.y[:, -1].reshape(DIM, DIM)


def test_bernoulli_numbers():
    b = bernoulli(8)
    assert b[0] == 1
    assert b[1] == Fraction(-1, 2)          # the x/(e^x - 1) convention
    assert b[2] == Fraction(1, 6)
    assert b[4] == Fraction(-1, 30)
    assert b[6] == Fraction(1, 42)
    assert all(b[j] == 0 for j in (3, 5, 7))


def test_constant_hamiltonian_truncates_at_first_term(system):
    """A constant ``H`` commutes with itself, so every ``Omega_k`` past the
    first has to vanish identically -- and ``Omega_1`` is exactly ``-i dt H``."""
    h, _ = system
    terms = magnus_terms([h[0]], [None], T0, 0.3, 5)
    assert np.allclose(terms[0], -1j * 0.3 * h[0], atol=1e-14)
    for term in terms[1:]:
        assert np.linalg.norm(term) < 1e-14


def test_commuting_terms_truncate_at_first_term():
    """Same argument with genuine time dependence: diagonal ``H_i`` commute, so
    the expansion collapses to the plain time integral of ``H``."""
    rng = np.random.default_rng(7)
    h = [np.diag(rng.standard_normal(DIM)).astype(complex) for _ in range(2)]
    a = [None, lambda t: np.sin(3.0 * t)]
    dt = 0.4
    terms = magnus_terms(h, a, T0, dt, 4)
    integral = (np.cos(3.0 * T0) - np.cos(3.0 * (T0 + dt))) / 3.0
    assert np.allclose(terms[0], -1j * (dt * h[0] + integral * h[1]), atol=1e-13)
    for term in terms[1:]:
        assert np.linalg.norm(term) < 1e-13


def test_first_two_terms_match_direct_quadrature(system):
    """``Omega_1`` and ``Omega_2`` against their defining integrals, evaluated
    by brute-force Gauss-Legendre rather than by the recursion under test."""
    h, a = system
    dt = 0.3

    def operator(t):
        return -1j * (h[0] + a[1](t) * h[1] + a[2](t) * h[2])

    nodes, weights = np.polynomial.legendre.leggauss(60)

    def quad(func, lo, hi):
        x = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
        w = 0.5 * (hi - lo) * weights
        return sum(wi * func(xi) for xi, wi in zip(x, w))

    omega1 = quad(operator, T0, T0 + dt)
    omega2 = 0.5 * quad(
        lambda t1: quad(lambda t2: operator(t1) @ operator(t2)
                        - operator(t2) @ operator(t1), T0, t1),
        T0, T0 + dt)

    terms = magnus_terms(h, a, T0, dt, 2, degree=12)
    assert np.allclose(terms[0], omega1, atol=1e-12)
    assert np.allclose(terms[1], omega2, atol=1e-12)


@pytest.mark.parametrize("order", [2, 4, 6])
def test_local_error_order(system, order):
    """The realised order exceeds the ``O(dt^{n+1})`` guarantee; assert only the
    guarantee, with a margin, so the test does not encode the observed table."""
    h, a = system
    dts = np.array([0.1, 0.05])
    errors = [np.linalg.norm(expm(magnus(h, a, T0, dt, order))
                             - reference(h, a, T0, dt)) for dt in dts]
    measured = np.log(errors[0] / errors[1]) / np.log(dts[0] / dts[1])
    assert measured > order + 0.5


def test_default_degree_does_not_limit_the_order(system):
    """The polynomial fit of the ``a_i`` must not be what sets the accuracy.

    Regression test: ``degree = order - 1``, which the naive ``O(dt^{n+1})``
    bound would sanction, costs two orders at ``order = 2``.
    """
    h, a = system
    dt = 0.05
    for order in (2, 4, 6):
        default = np.linalg.norm(expm(magnus(h, a, T0, dt, order))
                                 - reference(h, a, T0, dt))
        rich = np.linalg.norm(expm(magnus(h, a, T0, dt, order, degree=18))
                              - reference(h, a, T0, dt))
        assert default <= 1.05 * max(rich, 1e-15)


def test_factor_selects_imaginary_time(system):
    """``factor`` multiplies the whole operator, so ``-1.0`` gives ``exp(-int H)``."""
    h, _ = system
    dt = 0.2
    term = magnus_terms([h[0]], [None], T0, dt, 3, factor=-1.0)[0]
    assert np.allclose(term, -dt * h[0], atol=1e-14)
