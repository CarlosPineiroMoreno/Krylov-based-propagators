"""Magnus expansion of arbitrary order on dense matrices: the reference.

For ``H(t) = sum_i a_i(t) H_i``.

The propagator over one step is written ``U(t0+dt, t0) = exp(Omega)``, and
``Omega`` is built from the recursion of Klarsfeld-Oteo / Iserles-Norsett,

    Omega' = sum_{j>=0} (B_j / j!) ad^j_Omega (A),      Omega(t0) = 0,

with ``A(t) = -i H(t)`` and ``B_j`` the Bernoulli numbers of the generating
function ``x / (e^x - 1)`` (so ``B_1 = -1/2``).  Grading in a formal parameter
gives the term-by-term form implemented here::

    Omega_1(t) = int_{t0}^{t} A
    Omega_k(t) = sum_{j=1}^{k-1} (B_j / j!) int_{t0}^{t} S_k^{(j)},   k >= 2

    S_k^{(1)} = [Omega_{k-1}, A]
    S_k^{(j)} = sum_{m=1}^{k-j} [Omega_m, S_{k-m}^{(j-1)}],           2 <= j <= k-1

``order`` is where the sum is truncated.  ``Omega_k = O(dt^k)`` guarantees a
local error ``O(dt^{n+1})``, but the realised order is higher, because the
integrand of ``Omega_k`` vanishes on the diagonal ``t_1 = ... = t_k`` and the
expansion is time-symmetric about the midpoint of the step.  Measured on a
three-term random Hamiltonian:

    n      1   2   3   4   5   6   7   8
    order  3   5   5   7   7   9   9  11

so an odd truncation buys nothing over the even one below it -- take ``order``
even.  What is guaranteed is ``O(dt^{n+1})``; the table is an observation, not a
theorem, and a Hamiltonian without the usual smoothness need not show it.

Why the factorised Hamiltonian makes this easy
----------------------------------------------
For ``H(t) = sum_i a_i(t) H_i`` every bit of time dependence sits in *scalar*
functions, and the operators are constant.  Approximate each ``a_i`` on the step
by a polynomial in the local variable ``x = (t - t0)/dt`` and ``A(x)`` becomes a
polynomial with constant matrix coefficients.  Every operation the recursion
asks for then closes on that representation:

* a commutator is a polynomial convolution of matrix commutators,
* ``int_{t0}^{t}`` is term-by-term polynomial integration, times ``dt``.

Both are exact.  No quadrature enters the nested integrals, no tabulated order
conditions are needed, and ``order`` is genuinely arbitrary -- the usual
obstacle, that the ``k``-fold time-ordered integrals have to be evaluated
numerically, simply does not arise.

The one approximation is the polynomial fit of the ``a_i``.  A degree-``d`` fit
leaves an interpolation error ``O(dt^{d+1})`` in ``A``, hence ``O(dt^{d+2})`` in
``Omega_1``, so ``d >= p - 2`` is needed not to spoil an order-``p`` result.
With ``p <= n + 3`` from the table above, ``degree = order + 1`` is the default
and is what the tests check.  Choosing ``degree = order - 1``, which the naive
``O(dt^{n+1})`` bound would sanction, silently costs two orders at ``n = 2``.

What this costs
---------------
``Omega`` is assembled densely, so this is a reference object: it prices out at
``O(n_terms * dim^3)`` and is meant for validating cheaper schemes, for small
systems, and for studying the expansion itself.  The commutator-free product
forms (:class:`~krylov_adaptive.schemes.CFET`) and the word form
(:mod:`~krylov_adaptive.algebra.magnus`) exist precisely to avoid building it.

References
----------
[1] S. Blanes, F. Casas, J. A. Oteo, J. Ros, Phys. Rep. 470, 151 (2009).
[2] A. Iserles, S. P. Norsett, Philos. Trans. R. Soc. A 357, 983 (1999).
[3] A. Alvermann, H. Fehske, J. Comput. Phys. 230, 5930 (2011).
"""

from collections.abc import Callable, Sequence
from fractions import Fraction
from math import comb, factorial

import numpy as np

__all__ = ["bernoulli", "magnus", "magnus_terms",
           "polynomial_coefficients"]


def bernoulli(n: int) -> list[Fraction]:
    """``B_0 ... B_n`` as exact fractions, in the ``B_1 = -1/2`` convention.

    That is the convention of ``x / (e^x - 1)``, which is the generating
    function appearing in the Magnus recursion; the other common convention
    (``B_1 = +1/2``) would flip the sign of every even-order term.
    """
    b = [Fraction(0)] * (n + 1)
    b[0] = Fraction(1)
    for m in range(1, n + 1):
        b[m] = -sum(comb(m + 1, j) * b[j] for j in range(m)) / (m + 1)
    return b


def polynomial_coefficients(f: Callable[[float], complex], t0: float, dt: float,
                            degree: int) -> np.ndarray:
    """Interpolate ``f(t0 + dt x)`` on ``x in [0, 1]`` in the monomial basis.

    Chebyshev interpolation, converted to monomials afterwards: interpolating
    directly in the monomial basis would mean solving a Vandermonde system,
    which is badly conditioned even at these modest degrees.  Exact (to
    round-off) whenever ``f`` restricted to the step is a polynomial of degree
    at most ``degree``.
    """
    if degree < 0:
        raise ValueError("degree must be non-negative")
    series = np.polynomial.chebyshev.Chebyshev.interpolate(
        lambda x: np.asarray([f(t0 + dt * xi) for xi in np.atleast_1d(x)]),
        degree, domain=[0.0, 1.0])
    coef = series.convert(kind=np.polynomial.polynomial.Polynomial).coef
    out = np.zeros(degree + 1, dtype=complex)
    out[:len(coef)] = coef
    return out


# --- polynomials with constant matrix coefficients --------------------------
# A time-dependent operator is stored as an array of shape (deg+1, dim, dim):
# ``P[d]`` is the coefficient of ``x^d``, with ``x = (t - t0)/dt`` in [0, 1].

def _add(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    if p.shape[0] < q.shape[0]:
        p, q = q, p
    out = p.copy()
    out[:q.shape[0]] += q
    return out


def _commutator(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """``[P, Q]`` as a polynomial: convolution of the matrix commutators."""
    out = np.zeros((p.shape[0] + q.shape[0] - 1,) + p.shape[1:], dtype=complex)
    for i, pi in enumerate(p):
        for j, qj in enumerate(q):
            out[i + j] += pi @ qj - qj @ pi
    return out


def _integrate(p: np.ndarray, dt: float) -> np.ndarray:
    """``int_{t0}^{t} P``, i.e. ``dt int_0^x P(y) dy``; vanishes at ``x = 0``."""
    out = np.zeros((p.shape[0] + 1,) + p.shape[1:], dtype=complex)
    for d in range(p.shape[0]):
        out[d + 1] = p[d] * (dt / (d + 1))
    return out


def _evaluate(p: np.ndarray, x: float = 1.0) -> np.ndarray:
    """``P(x)``, by Horner."""
    acc = np.zeros(p.shape[1:], dtype=complex)
    for coefficient in reversed(p):
        acc = acc * x + coefficient
    return acc


def _operator_polynomial(hamiltonians, coefficients, t0, dt, degree, factor):
    """``A(x) = factor * sum_i a_i(t0 + dt x) H_i`` as a polynomial-matrix."""
    dim = hamiltonians[0].shape[0]
    out = np.zeros((degree + 1, dim, dim), dtype=complex)
    for matrix, a in zip(hamiltonians, coefficients):
        if a is None:                       # a constant term, a_i == 1
            out[0] += factor * matrix
            continue
        scalars = polynomial_coefficients(a, t0, dt, degree)
        for d, c in enumerate(scalars):
            if c != 0.0:
                out[d] += (factor * c) * matrix
    return out


def magnus_terms(hamiltonians: Sequence[np.ndarray],
                 coefficients: Sequence[Callable[[float], complex] | None],
                 t0: float, dt: float, order: int, *,
                 factor: complex = -1j,
                 degree: int | None = None) -> list[np.ndarray]:
    """The individual terms ``Omega_1 ... Omega_order`` over ``[t0, t0+dt]``.

    ``hamiltonians`` are the constant ``H_i``; ``coefficients`` the matching
    scalar functions ``a_i(t)``, where ``None`` stands for the constant 1 (the
    common case of a static ``H_0``).  ``factor`` multiplies the whole operator:
    ``-1j`` gives the Schrodinger propagator ``exp(-i int H)``, ``-1.0`` the
    imaginary-time one.

    Returned separately rather than summed because the size of the last term is
    the honest diagnostic of whether ``dt`` is small enough: the expansion is
    asymptotic, not convergent, and ``||Omega_n||`` failing to fall is the
    signal that no truncation will help.
    """
    if order < 1:
        raise ValueError("order must be at least 1")
    if len(hamiltonians) != len(coefficients):
        raise ValueError("one coefficient function per Hamiltonian term")
    if degree is None:
        degree = order + 1
    hamiltonians = [np.asarray(h) for h in hamiltonians]

    a_poly = _operator_polynomial(hamiltonians, coefficients, t0, dt,
                                  degree, factor)
    b = bernoulli(order)

    omega: dict[int, np.ndarray] = {1: _integrate(a_poly, dt)}
    s: dict[int, dict[int, np.ndarray]] = {}
    for k in range(2, order + 1):
        s[k] = {1: _commutator(omega[k - 1], a_poly)}
        for j in range(2, k):
            # S_k^{(j)} = sum_{m=1}^{k-j} [Omega_m, S_{k-m}^{(j-1)}]
            acc = None
            for m in range(1, k - j + 1):
                term = _commutator(omega[m], s[k - m][j - 1])
                acc = term if acc is None else _add(acc, term)
            s[k][j] = acc
        # Only even j past 1 survive -- B_j = 0 for odd j >= 3 -- but the
        # vanishing terms still have to be built, since S_k^{(j)} feeds
        # S_{k'}^{(j+1)}.
        rhs = None
        for j in range(1, k):
            weight = float(b[j]) / factorial(j)
            if weight == 0.0:
                continue
            term = weight * s[k][j]
            rhs = term if rhs is None else _add(rhs, term)
        omega[k] = (_integrate(rhs, dt) if rhs is not None
                    else np.zeros_like(omega[1]))

    return [_evaluate(omega[k]) for k in range(1, order + 1)]


def magnus(hamiltonians: Sequence[np.ndarray],
           coefficients: Sequence[Callable[[float], complex] | None],
           t0: float, dt: float, order: int, *,
           factor: complex = -1j,
           degree: int | None = None) -> np.ndarray:
    """``Omega`` truncated at ``order``, so that ``exp(Omega)`` propagates ``dt``.

    Local error is at least ``O(dt^{order+1})`` and in practice higher; see the
    module docstring for the measured orders, and :func:`magnus_terms` for the
    arguments and the individual contributions.
    """
    return sum(magnus_terms(hamiltonians, coefficients, t0, dt, order,
                            factor=factor, degree=degree))
