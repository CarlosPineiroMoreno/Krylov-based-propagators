"""Truncation estimators: how far a step's product is from the exact propagator.

docs/design.md, §4.5.  An estimator measures the truncation error of ONE step
of size ``tau`` from ``v``; the controller measures every few steps and
extrapolates ``C tau^(p+1)`` in between.  ``measure`` returns ``(error,
cost)``; the controller passes the step's truncation budget ``tol`` and its
``select`` (which exponential computes which factor), which only
:class:`Doubling` uses.
"""

import numpy as np

from ..algebra import WordOperator, bch_error_words

__all__ = ["BCH", "Doubling", "NextMagnusTerm"]


class BCH:
    """``||E v||`` with ``E = log(prod exp(B_j)) - Omega`` as words (:mod:`..algebra.bch`).

    For schemes with linear exponents (CFET).  Words up to length ``p + 1``;
    their number grows like ``K^(p+1)`` (§4.5).
    """

    uses_words = True       # compares with the Magnus series of H's own letters

    def measure(self, H, scheme, exponents, t, tau, v, **_) -> tuple[float, float]:
        """``(error, cost)``: the estimate and what one measurement cost."""
        words = bch_error_words([e.weights for e in exponents], H.coefficients,
                                t, tau, scheme.order + 1)
        est = WordOperator(words, H.letters)
        return float(np.linalg.norm(est(v))), H.cost(est.applications)

    def __repr__(self):
        return "BCH()"


class NextMagnusTerm:
    """``||(Omega_{n+1} + Omega_{n+2}) v||``, for the Magnus schemes.

    Kormann, Holmgren and Karlsson [J. Sci. Comput. 55, 525 (2013)], Eq. 15,
    with both terms kept because for even ``n`` they are of the same order.
    The scheme gives the words
    (:meth:`~krylov_adaptive.schemes.Magnus.truncation_words`).
    """

    uses_words = True

    def measure(self, H, scheme, exponents, t, tau, v, **_) -> tuple[float, float]:
        est = WordOperator(scheme.truncation_words(H, t, tau), H.letters)
        return float(np.linalg.norm(est(v))), H.cost(est.applications)

    def __repr__(self):
        return "NextMagnusTerm()"


class Doubling:
    """``||U_tau v - U_tau/2 U_tau/2 v|| / (1 - 2^-p)``: any scheme, any ``K``.

    Three applications of the scheme, each factor to ``inner`` times the
    step's truncation budget (split over the ``s`` factors), so that the
    exponentials' own error does not read as truncation (cf.
    :data:`~krylov_adaptive.controllers.doubling.INNER_SAFETY`).  About ``3 s
    m`` products per measurement whatever ``K`` is; the alternative to
    :class:`BCH` when its words are too many (K > 2 with CF8).  A difference
    below the round-off of the step (:func:`~.doubling.round_off`) reads as 0.
    """

    def __init__(self, inner: float = 1e-2, m_init: int = 2):
        self.inner, self.m_init = inner, m_init

    def measure(self, H, scheme, exponents, t, tau, v, *, tol, select, **_):
        from .doubling import apply_scheme, round_off
        c0 = H.cost()
        tol_each = self.inner * tol / scheme.n_exp
        half = 0.5 * tau

        def U(x, t0, dt):
            return apply_scheme(H, scheme, select, x, t0, dt, tol_each, self.m_init,
                                normalize=False)[0]
        v1 = U(v, t, tau)
        v2 = U(U(v, t, half), t + half, half)
        diff = float(np.linalg.norm(v1 - v2))
        err = diff / (1.0 - 2.0 ** (-scheme.order)) if diff > round_off(scheme) else 0.0
        return err, H.cost() - c0

    def __repr__(self):
        return f"Doubling(inner={self.inner})"
