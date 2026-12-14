"""Magnus schemes: ``exp(Omega^[n])`` as words, or order 4 conjugated (§4.3).

For ``H(t) = sum_k c_k(t) H_k`` the time-ordered propagator over
``[t, t + tau]`` is replaced by ``exp(Omega^[n])``, the Magnus expansion
truncated after ``n`` terms.  ``Omega`` is a combination of words in the
constant ``H_k`` (:func:`~krylov_adaptive.algebra.magnus_words`): which words
appear depends on the order only, the step changes the scalar coefficients.
Commutators are never formed as operators; a Krylov vector of ``Omega`` costs
one walk of the word trie.

``n`` terms give a local error ``O(tau^(p+1))`` with ``p = n + 2`` for even
``n`` (``Omega_{n+1}`` and ``Omega_{n+2}`` are of the same order) and
``p = n + 1`` for odd ``n``.  The words are fitted to degree ``n + 3`` so that
the fit does not spoil the two omitted terms the truncation estimate
(:class:`~krylov_adaptive.controllers.NextMagnusTerm`) applies.
"""

from ..algebra.magnus import magnus_words
from ..algebra.words import merge
from ..hamiltonian import Exponent, Hamiltonian

__all__ = ["EVERY", "Magnus", "MagnusConjugated"]

EVERY = 4          # truncation-measurement interval a controller uses by default


class _Terms:
    """``Omega_1 ... Omega_count`` of the last step asked for, computed once.

    The scheme needs ``n`` terms, its estimate ``n + 2``; the two extra are
    computed only when asked for (with many letters they are most of the work).
    The first terms do not depend on how many follow.
    """

    def __init__(self):
        self._key = self._terms = None

    def get(self, H, t, tau, count, degree):
        if (self._key is None or self._key[0] is not H or self._key[1:] != (t, tau)
                or len(self._terms) < count):
            self._key = (H, t, tau)
            self._terms = magnus_words(H.coefficients, t, tau, count, degree=degree)
        return self._terms


class Magnus:
    """Level-2 scheme: one exponential of ``Omega^[n] / (-i tau)``, as words.

    ``Magnus(order)`` for even ``order >= 2`` (``n = 1`` for order 2, else
    ``n = order - 2``), or ``Magnus(terms=n)``.  Any number of terms ``K``;
    the cost of a Krylov vector grows quickly with the order and with ``K``.

    ``precompute=True`` (dense models: ``dim`` up to a few thousand) forms the
    product of each word once as a matrix; per step ``Omega`` is their sum
    with the step's coefficients, one matrix, and a Krylov vector costs one
    product, as for CFET -- with one exponential per step instead of ``s``.
    Memory: one ``dim x dim`` matrix per word and suffix (up to
    ``K + K^2 + ... + K^n``).
    """

    n_exp = 1
    every = EVERY

    def __init__(self, order: int | None = 4, *, terms: int | None = None,
                 degree: int | None = None, precompute: bool = False):
        if terms is None:
            if order is None or order < 2 or order % 2:
                raise ValueError("Magnus order is even and at least 2")
            terms = 1 if order == 2 else order - 2
        elif terms < 1:
            raise ValueError("at least one Magnus term")
        self.n_terms = terms
        self.order = terms + 2 if terms % 2 == 0 else terms + 1
        self.degree = terms + 3 if degree is None else degree
        self.precompute = precompute
        self._cache = _Terms()

    def check(self, H: Hamiltonian) -> None:
        if self.precompute and H.sampled:
            raise ValueError("Magnus(precompute=True) keeps word products across steps; "
                             "a sampled A(t) changes its letters every step")

    def _terms(self, H, t, tau, extra=True):
        return self._cache.get(H, t, tau, self.n_terms + (2 if extra else 0), self.degree)

    def _split(self, H, t, tau, extra=True) -> tuple[dict, dict]:
        """``(Omega^[n], truncation words)``.

        With the Legendre letters of a sampled ``A(t)`` (``H.letter_degree``)
        the words holding a letter of degree ``>= ceil(p/2)`` leave the scheme:
        what remains is the Magnus series of the first ``p/2`` moments, of
        order ``p`` (docs/design.md §6.4), and they join ``Omega_{n+1} +
        Omega_{n+2}`` in the estimate.
        """
        terms = self._terms(H, t, tau, extra)
        omega, rest = merge(terms[:self.n_terms]), merge(terms[self.n_terms:])
        degree = getattr(H, "letter_degree", None)
        cut = -(-self.order // 2)
        high = {k for k, d in enumerate(degree or []) if d is not None and d >= cut}
        if not high:
            return omega, rest
        keep = {}
        for w, c in omega.items():
            if any(letter in high for letter in w):
                rest[w] = rest.get(w, 0.0) + c
            else:
                keep[w] = c
        return keep, rest

    def exponents(self, H: Hamiltonian, t: float, tau: float) -> list[Exponent]:
        return [Exponent(words=self._split(H, t, tau, extra=False)[0], scale=1.0 / (-1j * tau),
                         dense=self.precompute)]

    def truncation_words(self, H: Hamiltonian, t: float, tau: float) -> dict:
        """``Omega_{n+1} + Omega_{n+2}``: the leading omitted terms (and, for a
        sampled ``A(t)``, the words of the moments the scheme leaves out)."""
        return self._split(H, t, tau)[1]

    def truncation(self):
        from ..controllers.truncation import NextMagnusTerm
        return NextMagnusTerm()

    def __repr__(self):
        extra = ", precompute=True" if self.precompute else ""
        return f"Magnus(terms={self.n_terms}{extra})"


def _conjugated(terms, tau):
    """Order 4 as ``U exp(-i tau Hbar) U^-1`` with ``U = exp(theta mu)``.

    For ``H = H0 + f(t) mu`` the order-4 truncation is exactly

        Omega_1 + Omega_2 = -i tau Hbar + c [H0, mu],   Hbar = H0 + (F/tau) mu,

    with ``F`` the integral of ``f`` over the step.  Conjugating by the one-body
    ``U`` gives ``exp(U Omega_1 U^-1)`` and ``U Omega_1 U^-1 = Omega_1 + theta
    [mu, Omega_1] + theta^2/2 [mu, [mu, Omega_1]] + ...``; choosing ``theta =
    c / (i tau)`` reproduces ``Omega_2`` exactly.  ``theta`` is imaginary, so ``U``
    is unitary, and ``theta = O(tau^2)``, so what is left over, ``-i tau
    theta^2 / 2 [mu, [mu, H0]]``, is ``O(tau^5)``: the same order as the
    truncation itself.  The Krylov space is built for the *real* ``Hbar`` --
    one sigma-vector per vector, like a CFET exponential, but one exponential
    per step -- and ``U`` costs one-body products only.  With ``mu`` folded
    into the commutator instead, ``Omega`` would be complex Hermitian and every
    Krylov vector would cost two sigma-vectors.

    Returns ``(b, theta, leftover)``: ``Hbar = H0 + b mu`` and the words of the
    leftover, which the truncation estimate subtracts.
    """
    b = complex(terms[0].get((1,), 0.0) / (-1j * tau)).real
    c = terms[1].get((0, 1), 0.0) if len(terms) > 1 else 0.0
    theta = c / (1j * tau)
    k2 = -1j * tau * theta ** 2 / 2
    leftover = {(1, 1, 0): k2, (1, 0, 1): -2 * k2, (0, 1, 1): k2}
    return b, theta, leftover


class MagnusConjugated:
    """Level-2 scheme: Magnus order 4 as ``exp(-theta mu) exp(-i tau Hbar) exp(theta mu)``.

    For ``H0 + f(t) mu`` with ``mu`` cheap (one-body): the outer factors are
    ``kind="cheap"`` (Taylor), the middle one is linear and folds into one
    product per Krylov vector.  See :func:`_conjugated`.
    """

    order = 4
    n_exp = 3
    every = EVERY
    n_terms = 2

    def __init__(self, degree: int | None = None):
        self.degree = self.n_terms + 3 if degree is None else degree
        self._cache = _Terms()

    @staticmethod
    def why_not(H: Hamiltonian) -> str | None:
        """Why the conjugation does not apply to ``H`` (``None``: it does)."""
        if H.sampled:
            return "MagnusConjugated is for H0 + f(t) mu, not a sampled A(t)"
        c, w = H.coefficients, H.weights
        if H.K != 2 or c[0] is not None or c[1] is None or not w[1] < w[0]:
            return "MagnusConjugated is for H0 + f(t) mu with mu the cheap term"
        if not H.is_hermitian():
            return "MagnusConjugated assumes a Hermitian H (theta imaginary)"
        return None

    def check(self, H: Hamiltonian) -> None:
        reason = self.why_not(H)
        if reason is not None:
            raise ValueError(reason)

    def _terms(self, H, t, tau):
        return self._cache.get(H, t, tau, self.n_terms + 2, self.degree)

    def exponents(self, H: Hamiltonian, t: float, tau: float) -> list[Exponent]:
        b, theta, _ = _conjugated(self._terms(H, t, tau), tau)
        mu = (0.0, 1.0)
        return [Exponent(mu, kind="cheap", theta=-theta),        # acts first
                Exponent((1.0, b)),
                Exponent(mu, kind="cheap", theta=theta)]

    def truncation_words(self, H: Hamiltonian, t: float, tau: float) -> dict:
        """``Omega_3 + Omega_4`` minus what the conjugation adds (the leftover)."""
        terms = self._terms(H, t, tau)
        _, _, leftover = _conjugated(terms, tau)
        return merge(terms[2:4] + [{w: -x for w, x in leftover.items()}])

    def truncation(self):
        from ..controllers.truncation import NextMagnusTerm
        return NextMagnusTerm()

    def __repr__(self):
        return "MagnusConjugated()"
