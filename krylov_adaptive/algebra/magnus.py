"""The Magnus series as words, to any order (docs/design.md, §4.2, §4.5).

For ``H(t) = sum_i a_i(t) H_i`` the recursion of
:func:`krylov_adaptive.magnus.magnus_terms` runs on *words* instead of
matrices: ``Omega`` is a combination of products of the constant ``H_i``,

    Omega = sum_w c_w  H_{w_1} H_{w_2} ... H_{w_k},

whose coefficients are polynomials in ``x = (s - t) / tau`` while the recursion
runs, and numbers at ``x = 1`` once it is done.  A commutator concatenates
words and convolves coefficients, an integral acts on the coefficients alone,
so every step is exact and the order is arbitrary.
"""

from collections.abc import Callable, Sequence
from math import factorial

import numpy as np

from .dense import bernoulli, polynomial_coefficients
from .words import Word

__all__ = ["magnus_words"]

# Relative size below which a word is dropped: exact cancellations (``[H, H]``)
# come out as exact zeros, but sums of commutators that cancel mathematically
# leave round-off, and every surviving word costs operator applications.
PRUNE_RTOL = 1e-13


def _padd(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    if len(p) < len(q):
        p, q = q, p
    out = p.copy()
    out[:len(q)] += q
    return out


def _accumulate(out: dict, word: Word, c: np.ndarray) -> None:
    out[word] = _padd(out[word], c) if word in out else c


def _prune(p: dict) -> dict:
    if not p:
        return p
    size = {w: float(np.max(np.abs(c))) for w, c in p.items()}
    big = max(size.values())
    if big == 0.0:
        return {}
    return {w: c for w, c in p.items() if size[w] > PRUNE_RTOL * big}


def _sum(terms) -> dict:
    out: dict = {}
    for p in terms:
        for w, c in p.items():
            _accumulate(out, w, c)
    return _prune(out)


def _commutator(p: dict, q: dict) -> dict:
    """``[P, Q]``: concatenated words, convolved coefficients."""
    out: dict = {}
    for u, cu in p.items():
        for w, cw in q.items():
            c = np.convolve(cu, cw)
            _accumulate(out, u + w, c)
            _accumulate(out, w + u, -c)
    return _prune(out)


def _integrate(p: dict, tau: float) -> dict:
    """``tau int_0^x``, term by term."""
    out = {}
    for w, c in p.items():
        r = np.zeros(len(c) + 1, dtype=complex)
        r[1:] = c * (tau / np.arange(1, len(c) + 1))
        out[w] = r
    return out


def magnus_words(coefficients: Sequence[Callable[[float], float] | None],
                 t0: float, tau: float, order: int, *, factor: complex = -1j,
                 degree: int | None = None) -> list[dict[Word, complex]]:
    """``Omega_1 ... Omega_order`` over ``[t0, t0 + tau]`` as ``{word: c}``.

    ``coefficients[i]`` is ``a_i(t)``, ``None`` for the constant 1; the letter
    ``i`` of a word stands for ``H_i``.  The recursion and the polynomial fit of
    the ``a_i`` are those of :func:`~krylov_adaptive.magnus.magnus_terms`, so the
    two agree term by term once the letters are replaced by matrices.
    """
    if order < 1:
        raise ValueError("order must be at least 1")
    if degree is None:
        degree = order + 1
    a: dict = {}
    for i, f in enumerate(coefficients):
        if f is None:
            a[(i,)] = np.array([factor], dtype=complex)
        else:
            c = factor * polynomial_coefficients(f, t0, tau, degree)
            if np.any(c != 0):
                a[(i,)] = c
    b = bernoulli(order)
    omega = {1: _integrate(a, tau)}
    s: dict = {}
    for k in range(2, order + 1):
        s[k] = {1: _commutator(omega[k - 1], a)}
        for j in range(2, k):
            s[k][j] = _sum(_commutator(omega[m], s[k - m][j - 1])
                           for m in range(1, k - j + 1))
        rhs = _sum({w: c * (float(b[j]) / factorial(j)) for w, c in s[k][j].items()}
                   for j in range(1, k) if b[j] != 0)
        omega[k] = _integrate(rhs, tau)
    out = []
    for k in range(1, order + 1):
        vals = {w: complex(np.sum(c)) for w, c in omega[k].items()}
        big = max((abs(c) for c in vals.values()), default=0.0)
        out.append({w: c for w, c in vals.items() if abs(c) > PRUNE_RTOL * big})
    return out
