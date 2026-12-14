"""Truncation error of a product of exponentials, as words (BCH).

In the free algebra on the letters ``H_k`` both a product scheme and the exact
propagator are exponentials: the product's exponent is
``log(exp(X_s) ... exp(X_1))`` (Baker-Campbell-Hausdorff, evaluated as a
series) and the exact one is the Magnus ``Omega``.  Their difference ``E``,
truncated at word length ``p + 1``, is the leading local error of the step, and
``||E v||`` estimates it.

Words of length ``k`` carry at least ``tau^k``, but the low lengths are *not*
zero: a CFET reproduces the moments of ``f`` only to its order, so ``E`` has
length-2 and length-3 words of size ``tau^(p+1)`` as well.  All lengths from 2
to ``p + 1`` are therefore kept; longer words start at ``tau^(p+2)``.  Measured
on N2+ (7 active orbitals), one estimate costs 30, 125 and 500 ``H0`` products
for CF4, CF6 and CF8 -- against ``s m`` for the step itself -- which is why the
controller measures it every few steps only.  Dropping small words saves little
(the trie already shares suffixes) and can break cancellations.
"""

from collections.abc import Callable, Sequence

import numpy as np

from .magnus import magnus_words
from .words import gexp1, glog, gmul, graded, gzero, ungraded

__all__ = ["bch_error_words"]

# Words of E smaller than this, relative to the largest, are dropped: they are
# round-off from the cancellation of large low-degree terms, and each kept word
# costs operator applications.
ERROR_RTOL = 1e-8
# K^L coefficients per degree: beyond this the graded arithmetic and the word
# dictionary take gigabytes (CF8 with five letters: 5^9 ~ 2e6 ate 35 GB).
MAX_GRADED = 300_000


def bch_error_words(weights: Sequence[Sequence[float]],
                    coefficients: Sequence[Callable | None],
                    t0: float, tau: float, length: int) -> dict:
    """``E = log(prod exp(-i tau A_j)) - Omega`` over ``[t0, t0+tau]``, as ``{word: c}``.

    ``weights[j]`` are the letter weights of ``A_j = sum_k w_jk H_k``, in the
    order the exponentials act (first acts first); one weight per letter,
    ``K = len(coefficients)``.  Words up to ``length`` are kept, minus
    round-off.
    """
    L, K = length, len(coefficients)
    if K ** L > MAX_GRADED:
        raise ValueError(f"BCH words: {K} letters to length {L} ({K ** L:.1e} per degree) "
                         "is too many; use the Doubling estimate")
    P = gzero(L, K)
    P[0][0] = 1.0
    for w in weights:                            # the first acts first
        x = -1j * tau * np.asarray(w, dtype=float)
        if x.size != K:
            raise ValueError("one weight per letter")
        P = gmul(gexp1(x, L), P, L)
    omega = {}
    for term in magnus_words(coefficients, t0, tau, L, degree=L + 2):
        for word, c in term.items():
            omega[word] = omega.get(word, 0.0) + c
    E = [a - b for a, b in zip(glog(P, L), graded(omega, L, K))]
    words = ungraded(E, range(2, L + 1))
    big = max((abs(c) for c in words.values()), default=0.0)
    return {w: c for w, c in words.items() if abs(c) > ERROR_RTOL * big}
