"""Chebyshev expansions: the global reference, and one factor of a scheme (§4.4).

The whole interval at once (:func:`propagate_chebyshev`), or one factor
``exp(-i tau A) v`` of a step (:class:`Chebyshev`), whose number of terms is
fixed in advance by the Bessel tail for the tolerance: there is no size to
arbitrate.  The controller passes ``bounds=exponent.bounds(H)``.

Global Chebyshev propagation: the reference the Krylov schemes are measured against.

With ``[b - a, b + a]`` enclosing the spectrum and ``Hs = (H - b) / a``,

    exp(-i t H) v = exp(-i b t) sum_k (2 - delta_k0) (-i)^k J_k(a t) T_k(Hs) v

(Tal-Ezer & Kosloff 1984).  One expansion covers the whole interval: there is no
step and no controller, only the number of terms ``K``.  The Bessel coefficients
decay super-exponentially once ``k > a t``, so ``K`` is ``a t`` plus a margin
that grows like ``(a t)^(1/3)``.

Three properties decide how it compares with the stepping schemes:

* **The tolerance is a real one.**  ``|T_k(x)| <= 1`` on ``[-1, 1]``, so the
  truncation error is bounded by the Bessel tail ``2 sum_{k>=K} |J_k(a t)|``
  for a normalised ``v`` -- the bound :func:`chebyshev_terms` inverts.  Unlike
  Eq. 14 of Shee et al., nothing is dropped on the way.
* **It needs spectral bounds.**  Should ``[b - a, b + a]`` miss part of the
  spectrum, ``T_k(Hs)`` grows exponentially there and the series diverges, so
  the bounds are padded, and the Lanczos run that estimates them is part of the
  cost.  The width ``2a`` is that of the *whole* spectrum, whatever the state:
  the expansion cannot exploit a state that occupies only part of it.
* **The recursion stays real.**  For a real symmetric ``H`` and a real ``v``
  every ``T_k(Hs) v`` is real, and only the scalar coefficients are complex.  A
  stepping propagator's state is complex after its first step, and a CI
  sigma-vector of a complex vector costs two real ones (PySCF splits it).

References
----------
[1] H. Tal-Ezer, R. Kosloff, J. Chem. Phys. 81, 3967 (1984).
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
from scipy.special import ive, jv

from .krylov import lanczos

__all__ = ["Chebyshev", "ChebyshevApproximation", "ChebyshevResult", "chebyshev_expm",
           "chebyshev_terms", "propagate_chebyshev", "spectral_bounds"]


class ChebyshevResult(NamedTuple):
    state: np.ndarray
    n_terms: int        # K, the number of sigma-vectors the expansion used
    emin: float
    emax: float


def spectral_bounds(matvec: Callable[[np.ndarray], np.ndarray], n: int,
                    m: int = 40, pad_rel: float = 0.01, pad_abs: float = 0.05,
                    seed: int = 0) -> tuple[float, float]:
    """Padded estimate of ``[E_min, E_max]`` from ``m`` steps of real Lanczos.

    Ritz values lie *inside* the spectrum, so the extreme ones are pulled outward
    by ``pad_rel`` of the width plus ``pad_abs`` -- the padding the N2+
    calculations use.  ``matvec`` must be real symmetric; it is fed real
    vectors, so each step costs one real sigma-vector.
    """
    v = np.random.default_rng(seed).standard_normal(n)
    dec = lanczos(lambda q: matvec(np.ascontiguousarray(q.real)), v, m)
    ritz = np.linalg.eigvalsh(np.diag(dec.alpha) + np.diag(dec.beta, 1)
                              + np.diag(dec.beta, -1))
    pad = pad_rel * (ritz[-1] - ritz[0]) + pad_abs
    return float(ritz[0] - pad), float(ritz[-1] + pad)


def chebyshev_terms(x: float, tol: float) -> int:
    """Smallest ``K`` with ``2 sum_{k>=K} |J_k(x)| <= tol``, where ``x = a t``."""
    k_max = int(x + 30 * max(x, 1.0) ** (1 / 3) + 60)
    tail = 2 * np.cumsum(np.abs(jv(np.arange(k_max), x))[::-1])[::-1]
    below = np.flatnonzero(tail <= tol)
    return int(below[0]) if below.size else k_max


def chebyshev_terms_real(z: float, tol: float) -> int:
    """Smallest ``K`` with ``2 sum_{k>=K} I_k(z) e^{-z} <= tol`` (imaginary time)."""
    k_max = int(z + 30 * max(z, 1.0) ** (1 / 3) + 60)
    tail = 2 * np.cumsum(ive(np.arange(k_max), z)[::-1])[::-1]
    below = np.flatnonzero(tail <= tol)
    return int(below[0]) if below.size else k_max


def chebyshev_expm(matvec: Callable[[np.ndarray], np.ndarray], v0: np.ndarray,
                   t: float, emin: float, emax: float,
                   n_terms: Sequence[int], factor: complex = -1j) -> list[np.ndarray]:
    """``exp(factor t H) v0`` truncated after each ``K`` in ``n_terms``.

    One recursion serves every truncation, so a whole error-versus-cost curve
    costs as many sigma-vectors as its longest member.  A real ``v0`` keeps the
    recursion real.  ``factor=-1j``: real time, Bessel ``J_k``.  A real
    ``factor`` (``-1``: imaginary time): modified Bessel ``I_k``, and the result
    is returned up to the positive scale ``exp(factor t b + |factor| t a)``
    (``b``, ``a`` the centre and half-width), which would overflow.
    """
    a, b = (emax - emin) / 2, (emax + emin) / 2
    wanted = sorted(set(int(k) for k in n_terms))
    k_last = wanted[-1]
    if factor == -1j:
        J = jv(np.arange(k_last), a * t)
        coef = np.where(np.arange(k_last) == 0, 1.0, 2.0) * (-1j) ** np.arange(k_last) * J
        phase = np.exp(-1j * b * t)
    else:
        s = float(np.real(factor)) * t
        coef = (np.where(np.arange(k_last) == 0, 1.0, 2.0) * np.sign(s) ** np.arange(k_last)
                * ive(np.arange(k_last), abs(s) * a))
        phase = 1.0
    hs = lambda v: (matvec(v) - b * v) / a
    bound = 2.0 * np.linalg.norm(v0)

    out = {}
    acc = np.zeros(v0.shape, dtype=np.complex128)
    p_prev, p = None, v0
    for k in range(k_last):
        acc += coef[k] * p
        if k + 1 in wanted:
            out[k + 1] = phase * acc
        if k + 1 == k_last:
            break
        p_prev, p = p, (hs(p) if p_prev is None else 2 * hs(p) - p_prev)
        # |T_k| <= 1 on [-1, 1]: growth means the bounds miss part of the spectrum.
        if np.linalg.norm(p) > bound:
            raise RuntimeError(f"Chebyshev recursion grows at k={k + 1}: "
                               f"[{emin}, {emax}] does not enclose the spectrum")
    return [out[k] for k in sorted(int(k) for k in n_terms)]


def propagate_chebyshev(matvec, v0, t_final, tol, bounds=None,
                        m_bounds=40) -> ChebyshevResult:
    """``exp(-i t_final H) v0`` to tolerance ``tol``, estimating the bounds if not given."""
    emin, emax = bounds if bounds is not None else spectral_bounds(
        matvec, v0.shape[0], m_bounds)
    K = chebyshev_terms((emax - emin) / 2 * t_final, tol)
    v, = chebyshev_expm(matvec, v0, t_final, emin, emax, [K])
    return ChebyshevResult(v, K, emin, emax)


# --- one factor of a scheme ----------------------------------------------------------

class ChebyshevApproximation:
    built = 0
    breakdown = False

    def __init__(self, op: Callable, v: np.ndarray, bounds: tuple[float, float],
                 factor: complex = -1j):
        self.op, self.v, self.factor = op, v, factor
        self.lo, self.hi = bounds

    def to_tolerance(self, tau: float, tol: float, m_init: int = 0):
        """``(x, tol, K - 1, False)``: ``K - 1`` products; the error is the
        Bessel tail, at most ``tol``.  A real factor gives ``x`` up to a
        positive scale (see :func:`chebyshev_expm`)."""
        x = (self.hi - self.lo) / 2 * tau
        K = (chebyshev_terms(x, tol) if self.factor == -1j
             else chebyshev_terms_real(abs(float(np.real(self.factor))) * x, tol))
        out, = chebyshev_expm(self.op, self.v, tau, self.lo, self.hi, [K], self.factor)
        return out, tol, K - 1, False

    def step(self, m: int, tau: float):
        raise NotImplementedError("Chebyshev has no Krylov size: use to_tolerance "
                                  "(NW with Chebyshev: docs/design.md, §10)")


class Chebyshev:
    """Level-3 exponential: a priori Chebyshev expansion; needs spectral bounds."""

    tunable = False
    needs_bounds = True
    hermitian_only = True

    def build(self, op: Callable, v: np.ndarray, bounds: tuple[float, float],
              factor: complex = -1j):
        return ChebyshevApproximation(op, v, bounds, factor)

    def __repr__(self):
        return "Chebyshev()"
