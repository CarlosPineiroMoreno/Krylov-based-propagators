"""A factor whose term is diagonal in the representation: phases (§4.4).

``exp(factor tau w d) * v``, O(N), exact, no products.  In the eigenbasis of
``H0`` (:mod:`~krylov_adaptive.models.representations`) that is every ``H0``
factor of a splitting, and the whole propagator of a time-independent ``H``.
"""

import numpy as np

__all__ = ["Diagonal", "DiagonalApproximation"]


class DiagonalApproximation:
    built = 0
    breakdown = True

    def __init__(self, d, v, factor: complex = -1j):
        self.d, self.v, self.factor = d, v, factor

    def to_tolerance(self, tau: float, tol: float = 0.0, m_init: int = 0):
        """``(x, 0, 0, False)``.  A real factor gives ``x`` up to a positive scale."""
        z = self.factor * tau * self.d
        if not np.iscomplex(self.factor):
            z = z - np.max(z)
        return np.exp(z) * self.v, 0.0, 0, False

    def step(self, m: int, tau: float):
        x, err, dim, _ = self.to_tolerance(tau)
        return x, err, dim

    def error(self, m: int, tau: float) -> float:
        return 0.0


class Diagonal:
    """Level-3 exponential for a factor of one diagonal term (``Term.diagonal``)."""

    tunable = False
    needs_context = True
    needs_operator = False

    def build(self, op, v, *, exponent, H, factor: complex = -1j):
        k, w = exponent._single()
        d = H.terms[k].diagonal
        if k == H.shifted:
            d = d - H.shift
        return DiagonalApproximation(w * d, v, factor)

    def __repr__(self):
        return "Diagonal()"
