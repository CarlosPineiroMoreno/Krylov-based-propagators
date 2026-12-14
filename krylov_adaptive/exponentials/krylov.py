"""Krylov exponential: Lanczos or Arnoldi basis, ``exp(-i tau A) v`` and its error.

Lanczos (Hermitian ``A``) with full reorthogonalisation, in two flavours:

:func:`lanczos`
    A basis of fixed dimension in one go (field-free propagators, spectral
    bounds).

:class:`KrylovBasis`
    Incremental.  The basis is *nested*: growing it from ``m`` to ``m'`` costs
    ``m' - m`` products, and truncating to any smaller dimension is exact.  The
    Niesen-Wright controller depends on this; if changing ``m`` forced a
    rebuild, adapting it could never pay for itself.

:class:`ArnoldiBasis`
    The same, for any ``A`` (non-Hermitian: absorbing potentials, complex
    terms): an upper Hessenberg projection instead of a tridiagonal one.
    Full reorthogonalisation makes it cost what Lanczos costs (docs/design.md,
    §7); on Hermitian input the two agree to round-off.

For dimension ``m`` the projection is ``alpha`` (m,), ``beta`` (m-1,), the basis
``Q`` (n, m), the residual norm ``beta_m`` and the next vector ``q_next``.  The
last two give the a posteriori error estimate (:func:`sil_step`, Eq. 9 of
Ref. [1]); a plain Lanczos routine tends to throw them away.

:class:`Krylov` is the level-3 exponential of the design (docs/design.md,
§4.4): ``Krylov(m_max).build(A, v)`` returns a :class:`KrylovApproximation`,
which gives ``exp(-i tau A) v`` and its error at any ``m`` up to what has been
built, for any ``tau``, without new products below that.

References
----------
[1] J. Niesen, W. M. Wright, ACM Trans. Math. Softw. 38, 22 (2012).
"""

from collections.abc import Callable
from math import e, pi, sqrt
from typing import NamedTuple

import numpy as np
from scipy.linalg import expm

__all__ = ["ArnoldiBasis", "Krylov", "KrylovApproximation", "KrylovBasis",
           "LanczosDecomposition",
           "lanczos", "ritz_centre", "sil_error", "sil_step", "tau_initial"]

# Below this the residual is indistinguishable from round-off and the Krylov
# subspace is treated as invariant; relative to the largest Ritz value so that
# the test does not depend on where the zero of energy sits.
BREAKDOWN_RTOL = 1e-14


# --- Lanczos ----------------------------------------------------------------------

class LanczosDecomposition(NamedTuple):
    """The Lanczos decomposition of dimension ``m``: ``H Q = Q T + r e_m^T``."""

    alpha: np.ndarray      # (m,)   diagonal of the tridiagonal projection
    beta: np.ndarray       # (m-1,) off-diagonal couplings
    Q: np.ndarray          # (n, m) orthonormal Krylov basis
    beta_m: float          # ||r_m||, the residual after m steps
    q_next: np.ndarray     # (n,)   normalised residual direction
    breakdown: bool        # True if the subspace closed before reaching m
    norm0: float = 1.0     # ||v0||: Q is orthonormal, so the scale lives here
    Hm: np.ndarray | None = None   # Arnoldi: the (m, m) Hessenberg projection


def lanczos(matvec: Callable[[np.ndarray], np.ndarray],
            v0: np.ndarray, m: int) -> LanczosDecomposition:
    """Build an ``m``-dimensional Krylov basis for ``matvec`` starting at ``v0``.

    ``matvec`` must apply a Hermitian operator.  Full reorthogonalisation costs
    O(m^2 n) flops but keeps ``Q`` orthonormal to machine precision -- worth it
    because ``m`` is small and each product dominates the cost.
    """
    n = v0.shape[0]
    m = min(m, n)
    Q = np.zeros((n, m), dtype=np.complex128)
    alpha = np.zeros(m)
    beta = np.zeros(max(m - 1, 0))

    q_prev = np.zeros(n, dtype=np.complex128)
    beta_prev = 0.0
    norm0 = float(np.linalg.norm(v0))
    q = v0 / norm0
    scale = 0.0

    for j in range(m):
        Q[:, j] = q
        w = matvec(q)
        a = float(np.real(np.vdot(q, w)))
        alpha[j] = a
        scale = max(scale, abs(a))
        w = w - beta_prev * q_prev - a * q
        for k in range(j + 1):                      # full reorthogonalisation
            w = w - np.vdot(Q[:, k], w) * Q[:, k]
        b = float(np.linalg.norm(w))

        if b <= BREAKDOWN_RTOL * max(scale, 1.0):
            # Invariant subspace: propagation inside it is already exact.
            return LanczosDecomposition(alpha[:j + 1], beta[:j], Q[:, :j + 1],
                                        b, w, True, norm0)
        if j < m - 1:
            beta[j] = b
        q_prev, beta_prev = q, b
        q = w / b

    return LanczosDecomposition(alpha, beta, Q, b, q, False, norm0)


class KrylovBasis:
    """Incrementally extendable Lanczos basis.

    ``get(m)`` returns the same data as :func:`lanczos` for dimension ``m``,
    building only the columns that are still missing.  Below what has been
    built, the residual is ``beta[m-1]`` and the next vector ``Q[:, m]``, so the
    error estimate of every smaller dimension is free.
    """

    def __init__(self, matvec: Callable[[np.ndarray], np.ndarray],
                 v0: np.ndarray, m_max: int):
        self.matvec = matvec
        self.n = v0.shape[0]
        self.m_max = min(m_max, self.n)
        self.Q = np.zeros((self.n, self.m_max + 1), dtype=np.complex128)
        self.norm0 = float(np.linalg.norm(v0))
        self.Q[:, 0] = v0 / self.norm0
        self.alpha: list[float] = []
        self.beta: list[float] = []
        self.built = 0
        self.breakdown = False
        self._scale = 0.0
        self._q_prev = np.zeros(self.n, dtype=np.complex128)
        self._beta_prev = 0.0

    def extend(self, m: int) -> None:
        """Grow the basis to dimension ``m`` (no-op if already there)."""
        m = min(m, self.m_max)
        while self.built < m and not self.breakdown:
            j = self.built
            q = self.Q[:, j]
            w = self.matvec(q)
            a = float(np.real(np.vdot(q, w)))
            self.alpha.append(a)
            self._scale = max(self._scale, abs(a))
            w = w - self._beta_prev * self._q_prev - a * q
            for k in range(j + 1):
                w = w - np.vdot(self.Q[:, k], w) * self.Q[:, k]
            b = float(np.linalg.norm(w))
            self.beta.append(b)
            self.built += 1
            if b <= BREAKDOWN_RTOL * max(self._scale, 1.0):
                self.breakdown = True
                self.Q[:, self.built] = 0.0
            else:
                self._q_prev, self._beta_prev = q.copy(), b
                self.Q[:, self.built] = w / b

    def get(self, m: int) -> LanczosDecomposition:
        """Return the projection onto the first ``min(m, built)`` vectors."""
        self.extend(m)
        mm = min(m, self.built)
        alpha = np.array(self.alpha[:mm])
        beta = np.array(self.beta[:mm - 1]) if mm > 1 else np.zeros(0)
        return LanczosDecomposition(
            alpha, beta, self.Q[:, :mm], self.beta[mm - 1],
            self.Q[:, mm], self.breakdown and mm == self.built, self.norm0)


class ArnoldiBasis:
    """Incrementally extendable Arnoldi basis, for any ``A``.

    Same interface as :class:`KrylovBasis`; :meth:`get` returns a
    :class:`LanczosDecomposition` whose ``Hm`` is the Hessenberg projection
    (``alpha`` its diagonal, ``beta`` its subdiagonal), so the error estimate,
    the step and the nested reuse are unchanged.  Classical Gram-Schmidt run
    twice: orthonormal to round-off, like the Lanczos above.
    """

    def __init__(self, matvec: Callable[[np.ndarray], np.ndarray],
                 v0: np.ndarray, m_max: int):
        self.matvec = matvec
        self.n = v0.shape[0]
        self.m_max = min(m_max, self.n)
        self.Q = np.zeros((self.n, self.m_max + 1), dtype=np.complex128)
        self.h = np.zeros((self.m_max + 1, self.m_max), dtype=np.complex128)
        self.norm0 = float(np.linalg.norm(v0))
        self.Q[:, 0] = v0 / self.norm0
        self.built = 0
        self.breakdown = False
        self._scale = 0.0

    def extend(self, m: int) -> None:
        m = min(m, self.m_max)
        while self.built < m and not self.breakdown:
            j = self.built
            w = self.matvec(self.Q[:, j])
            Qj = self.Q[:, :j + 1]
            for _ in range(2):
                c = Qj.conj().T @ w
                w = w - Qj @ c
                self.h[:j + 1, j] += c
            b = float(np.linalg.norm(w))
            self.h[j + 1, j] = b
            self._scale = max(self._scale, float(np.abs(self.h[:j + 1, j]).max()))
            self.built += 1
            if b <= BREAKDOWN_RTOL * max(self._scale, 1.0):
                self.breakdown = True
                self.Q[:, self.built] = 0.0
            else:
                self.Q[:, self.built] = w / b

    def get(self, m: int) -> LanczosDecomposition:
        self.extend(m)
        mm = min(m, self.built)
        Hm = self.h[:mm, :mm].copy()
        return LanczosDecomposition(
            np.diag(Hm).copy(), np.abs(np.diag(Hm, -1)), self.Q[:, :mm],
            float(self.h[mm, mm - 1].real), self.Q[:, mm],
            self.breakdown and mm == self.built, self.norm0, Hm)


# --- the small exponential and its error (Ref. [1], Eqs. 9, 10, 17) ----------------

def _tridiag(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)


def _ritz(dec) -> np.ndarray:
    """Ritz values: the eigenvalues of the projected Hamiltonian (Arnoldi:
    their real parts, sorted)."""
    if dec.Hm is not None:
        return np.sort(np.linalg.eigvals(dec.Hm).real)
    return np.linalg.eigvalsh(_tridiag(dec.alpha, dec.beta))


def ritz_centre(dec) -> float:
    """Centre of the Ritz values, used to shift ``H_m`` before exponentiating.

    The Krylov approximation is exactly invariant under ``H -> H - sigma``, but
    the Eq. 9 *estimate* is not: its neglected terms scale with
    ``(tau rho)^j``.  With the zero of energy at the total energy ``rho`` is an
    arbitrary constant (~76 Ha for H2O/6-31G against a ~5 Ha spectral width) and
    the estimate degrades badly; centring makes it essentially exact.
    """
    lam = _ritz(dec)
    return 0.5 * float(lam[0] + lam[-1])


def _augmented_exp(dec, tau, factor):
    """``exp([[A, 0], [c^T, 0]])`` of :func:`sil_step` and its scalar prefactor."""
    m = len(dec.alpha)
    sigma = ritz_centre(dec)
    A = np.zeros((m + 1, m + 1), dtype=np.complex128)
    if dec.Hm is not None:
        A[:m, :m] = factor * tau * (dec.Hm - sigma * np.eye(m))
    else:
        A[:m, :m] = factor * tau * _tridiag(dec.alpha - sigma, dec.beta)
    A[m, m - 1] = factor * tau * dec.beta_m
    return expm(A), np.exp(factor * tau * sigma)    # a phase if factor = -1j


def sil_error(dec, tau: float, factor: complex = -1j) -> float:
    """The Eq. 9 estimate of :func:`sil_step` alone, without forming the step.

    A nested basis gives it for every dimension below what it reached
    (``basis.get(j)``) and any ``tau``, for an exponential of a small matrix
    and no product: what a controller needs to price a smaller ``m`` exactly.
    """
    E, scale = _augmented_exp(dec, tau, factor)
    return float(abs(E[len(dec.alpha), 0]) * abs(scale) * dec.norm0)


def sil_step(dec, tau: float, corrected: bool = True,
             factor: complex = -1j) -> tuple[np.ndarray, float]:
    """``exp(factor tau A) v`` and its a posteriori error (Eqs. 9 and 10).

    ``factor = -1j`` is the Schrodinger propagator, ``factor = 1`` the plain
    exponential.  Step and estimate come out of one exponential of the
    augmented ``(m+1)``-square matrix ``[[A, 0], [c^T, 0]]``, whose ``(m+1, 1)``
    entry is the Eq. 9 term, used both as estimate and as Eq. 10 corrector.
    The spectrum is centred (:func:`ritz_centre`) and the shift put back as a
    scalar.  Returns the (unnormalised) vector and ``|eps|``, on the same scale.
    """
    m = len(dec.alpha)
    E, scale = _augmented_exp(dec, tau, factor)
    v = dec.Q @ E[:m, 0]
    if corrected:
        v = v + E[m, 0] * dec.q_next           # Eq. 10
    # Q is orthonormal, so the scale of the starting vector is put back.
    return v * (scale * dec.norm0), abs(E[m, 0]) * abs(scale) * dec.norm0   # Eq. 9


def tau_initial(dec, tol: float, m_ave: float | None = None) -> float:
    """Eq. 17 of Ref. [1], the expokit initial-step guess, without its factor 10.

    Evaluated on the half-width of the Ritz values (shifted spectrum).
    ``m_ave`` is the order the formula is evaluated at; Ref. [1] uses
    ``(m + m_max) / 2``, and the choice matters (the Stirling factor makes
    ``tau_0`` depend violently on it).
    """
    m = len(dec.alpha) if m_ave is None else m_ave
    lam = _ritz(dec)
    half_width = max(0.5 * float(lam[-1] - lam[0]), 1e-12)
    fact = sqrt(2 * pi * (m + 1)) * ((m + 1) / e) ** (m + 1)
    return (1.0 / half_width) * (fact * tol / (4.0 * half_width)) ** (1.0 / m)


# --- the level-3 exponential -------------------------------------------------------

class KrylovApproximation:
    """``exp(-i tau A) v`` from one nested Lanczos (or Arnoldi) basis of ``A``.

    ``step(m, tau)`` builds what is missing up to ``m`` and returns
    ``(x, err, dim)``; ``error(m, tau)`` reads the estimate of any ``m`` up to
    :attr:`built` for any ``tau``, with no product.  ``to_tolerance(tau, tol,
    m_init)`` grows ``m`` one vector at a time instead (step doubling).
    """

    def __init__(self, op: Callable, v: np.ndarray, m_max: int, factor: complex = -1j,
                 arnoldi: bool = False):
        self.basis = (ArnoldiBasis if arnoldi else KrylovBasis)(op, v, m_max)
        self.factor = factor
        self.m_max = m_max

    @property
    def built(self) -> int:
        return self.basis.built

    @property
    def breakdown(self) -> bool:
        return self.basis.breakdown

    def step(self, m: int, tau: float) -> tuple[np.ndarray, float, int]:
        dec = self.basis.get(m)
        x, err = sil_step(dec, tau, factor=self.factor)
        return x, err, len(dec.alpha)

    def error(self, m: int, tau: float) -> float:
        return sil_error(self.basis.get(min(m, self.basis.built)), tau, factor=self.factor)

    def to_tolerance(self, tau: float, tol: float,
                     m_init: int = 2) -> tuple[np.ndarray, float, int, bool]:
        """``(x, err, dim, capped)``: the smallest ``m >= m_init`` whose Eq. 9
        estimate is under ``tol``, stopping at an invariant subspace or at
        ``m_max`` (``capped``)."""
        p, capped = m_init, False
        while True:
            dec = self.basis.get(p)
            x, err = sil_step(dec, tau, factor=self.factor)
            if err <= tol:
                break
            if self.basis.breakdown and len(dec.alpha) < p:
                break
            if p >= self.m_max:
                capped = True
                break
            p += 1
        return x, err, len(dec.alpha), capped


class Krylov:
    """Level-3 exponential: nested Krylov basis up to ``m_max``.

    ``method``: ``"lanczos"``, ``"arnoldi"``, or ``"auto"`` (default): Lanczos
    when the factor is Hermitian (:meth:`~krylov_adaptive.Exponent.is_hermitian`),
    Arnoldi otherwise.  ``m`` is the tunable size the Niesen-Wright controller
    arbitrates.
    """

    tunable = True
    needs_hermitian = True

    def __init__(self, m_max: int = 60, method: str = "auto"):
        if method not in ("auto", "lanczos", "arnoldi"):
            raise ValueError(f"Krylov method {method!r}: auto, lanczos or arnoldi")
        self.m_max = m_max
        self.method = method

    def build(self, op: Callable, v: np.ndarray, factor: complex = -1j,
              hermitian: bool = True) -> KrylovApproximation:
        arnoldi = self.method == "arnoldi" or (self.method == "auto" and not hermitian)
        return KrylovApproximation(op, v, self.m_max, factor, arnoldi)

    def __repr__(self):
        extra = "" if self.method == "auto" else f", method={self.method!r}"
        return f"Krylov(m_max={self.m_max}{extra})"
