"""Exact exponentials by diagonalization (docs/design.md, §4.4).

``exp(factor tau A) v = V exp(factor tau E) V^dagger v`` with ``A = V E
V^dagger`` diagonalized once and cached on the Hamiltonian: per term for the
factors of a splitting (one term, any weight), per combination otherwise.
Small systems only (``dim <= 4000``); no size to choose, no error.  Each
application is two dense products, counted in ``H.dense_products``.
"""

from collections.abc import Callable

import numpy as np

__all__ = ["Dense", "DenseApproximation"]


def _apply(M, x):
    """``M @ x`` for complex ``x``; a real ``M`` is read once for both parts."""
    if np.iscomplexobj(M):
        return M @ x
    y = M @ np.column_stack([x.real, x.imag])
    return y[:, 0] + 1j * y[:, 1]


class DenseApproximation:
    built = 0
    breakdown = True

    def __init__(self, e, V, Vh, v, factor: complex = -1j, H=None):
        self.e, self.V, self.Vh, self.v, self.factor = e, V, Vh, v, factor
        self.H = H                  # counts the two dense products (H.dense_products)

    def to_tolerance(self, tau: float, tol: float = 0.0, m_init: int = 0):
        """``(x, 0, 0, False)``.  A real factor gives ``x`` up to a positive scale
        (the largest exponent is subtracted, so nothing overflows)."""
        z = self.factor * tau * self.e
        if not np.iscomplex(self.factor):
            z = z - np.max(np.real(z))
        x = _apply(self.V, np.exp(z) * _apply(self.Vh, np.asarray(self.v, complex)))
        if self.H is not None:
            self.H.dense_products += 2
        return x, 0.0, 0, False

    def step(self, m: int, tau: float):
        x, err, dim, _ = self.to_tolerance(tau)
        return x, err, dim

    def error(self, m: int, tau: float) -> float:
        return 0.0


class Dense:
    """Level-3 exponential: exact, by diagonalizing the factor's operator once."""

    tunable = False
    needs_context = True
    needs_operator = False          # the eigendecomposition is all it uses
    hermitian_only = True

    def build(self, op: Callable, v: np.ndarray, *, exponent, H, factor: complex = -1j):
        return DenseApproximation(*H.eig(exponent.weights, v.size), v, factor, H)

    def __repr__(self):
        return "Dense()"
