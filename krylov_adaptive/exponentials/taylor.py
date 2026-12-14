"""Taylor series for a cheap factor: ``exp(theta X) v`` with ``X`` one-body (§4.4).

Used for the conjugating factors ``exp(+-theta mu)`` of
:class:`~krylov_adaptive.schemes.MagnusConjugated`, where ``mu`` is a one-body
operator whose products cost a small fraction of an ``H0`` product.  The series
is summed to round-off, so the factor adds no error and no size to choose.
"""

from collections.abc import Callable
from math import ceil

import numpy as np

__all__ = ["Taylor", "TaylorApproximation", "one_body_exp"]


def one_body_exp(apply: Callable, theta: complex, v: np.ndarray,
                 rtol: float = 1e-16, max_terms: int = 200) -> np.ndarray:
    """``exp(theta X) v`` by Taylor series, for a cheap ``X`` and small ``theta``.

    The series is cut into substeps when ``|theta| ||X v|| / ||v||`` is not
    small, so that it never sums large terms that cancel.
    """
    nv = float(np.linalg.norm(v))
    if theta == 0 or nv == 0.0:
        return v.copy()
    pieces = max(1, ceil(4.0 * abs(theta) * float(np.linalg.norm(apply(v))) / nv))
    h = theta / pieces
    out = v
    for _ in range(pieces):
        term, acc = out, out.copy()
        for k in range(1, max_terms + 1):
            term = (h / k) * apply(term)
            acc = acc + term
            if float(np.linalg.norm(term)) <= rtol * nv:
                break
        else:
            raise RuntimeError("one-body exponential: Taylor series did not converge")
        out = acc
    return out


class TaylorApproximation:
    """``exp(theta A) v``; ``theta = -i tau`` unless given.  Exact: no error, no ``m``."""

    built = 0
    breakdown = True

    def __init__(self, op: Callable, v: np.ndarray, theta: complex | None = None,
                 factor: complex = -1j):
        self.op, self.v, self.theta, self.factor = op, v, theta, factor

    def step(self, m: int, tau: float) -> tuple[np.ndarray, float, int]:
        theta = self.factor * tau if self.theta is None else self.theta
        return one_body_exp(self.op, theta, self.v), 0.0, 0

    def error(self, m: int, tau: float) -> float:
        return 0.0

    def to_tolerance(self, tau: float, tol: float, m_init: int = 0):
        x, err, dim = self.step(0, tau)
        return x, err, dim, False


class Taylor:
    """Level-3 exponential for ``kind="cheap"`` factors: no tunable size."""

    tunable = False

    def build(self, op: Callable, v: np.ndarray, theta: complex | None = None,
              factor: complex = -1j):
        return TaylorApproximation(op, v, theta, factor)

    def __repr__(self):
        return "Taylor()"
