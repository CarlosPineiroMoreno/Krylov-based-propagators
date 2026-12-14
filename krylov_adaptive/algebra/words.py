"""Words in the constant operators ``H_k`` and how to apply them.

A *word* ``(w_1, ..., w_L)`` stands for the product ``H_{w_1} ... H_{w_L}``
(acting right to left).  Operators built from the terms of a Hamiltonian --
the Magnus ``Omega``, the BCH truncation error of a CFET step -- are linear
combinations of words, ``{word: coefficient}``.

:class:`WordOperator` applies such a combination to a vector on a trie of the
reversed words, so a shared suffix is applied once, and counts the products of
each ``H_k`` one application costs.

Graded arithmetic (``K`` letters)
---------------------------------
With ``K`` letters a word of length ``L`` is a number in base ``K``, so a
homogeneous element of degree ``L`` is a vector of ``K^L`` coefficients and
concatenation is an outer product: ``(u w)`` has index ``i K^b + j``.
Exponentials, products and the logarithm are then a few numpy outer products
per degree.  ``K`` is read off the degree-1 part, ``G[1].size``.
"""

from collections.abc import Callable, Sequence

import numpy as np

__all__ = ["Word", "WordOperator", "merge"]

Word = tuple[int, ...]


def merge(terms: Sequence[dict]) -> dict:
    """Sum of word combinations."""
    out: dict = {}
    for term in terms:
        for w, c in term.items():
            out[w] = out.get(w, 0.0) + c
    return out


class _Node:
    __slots__ = ("c", "kids")

    def __init__(self):
        self.c = 0j
        self.kids: dict[int, "_Node"] = {}


class WordOperator:
    """``v -> sum_w c_w H_{w_1} ... H_{w_k} v``, one walk over a trie.

    Words act right to left, so the trie is keyed on reversed words and every
    node holds the vector its path produces: a suffix shared by many words is
    applied once.  The walk is depth first, so only the current path is held.
    ``applications[i]`` counts the ``H_i`` products one call costs.
    """

    def __init__(self, words: dict[Word, complex], letters: Sequence[Callable]):
        self.letters = letters
        self.root = _Node()
        for w, c in words.items():
            node = self.root
            for letter in reversed(w):
                node = node.kids.setdefault(letter, _Node())
            node.c += c
        self.applications = [0] * len(letters)
        stack = [self.root]
        while stack:
            node = stack.pop()
            for letter, kid in node.kids.items():
                self.applications[letter] += 1
                stack.append(kid)

    def __call__(self, v: np.ndarray) -> np.ndarray:
        out = np.zeros(v.shape, dtype=np.complex128)
        stack = [(self.root, v)]
        while stack:
            node, vec = stack.pop()
            for letter, kid in node.kids.items():
                u = self.letters[letter](vec)
                if kid.c != 0:
                    out += kid.c * u
                if kid.kids:
                    stack.append((kid, u))
        return out


# --- graded elements of the free algebra on K letters ------------------------------

def gzero(L, K):
    return [np.zeros(K ** k, dtype=complex) for k in range(L + 1)]


def gmul(A, B, L):
    C = gzero(L, A[1].size)
    for a in range(L + 1):
        if not A[a].any():
            continue
        for b in range(L + 1 - a):
            if B[b].any():
                C[a + b] += np.outer(A[a], B[b]).ravel()
    return C


def gexp1(x, L):
    """``exp(X)`` for ``X`` of degree 1 (coefficients ``x`` of the ``K`` letters)."""
    E = gzero(L, len(x))
    E[0][0] = 1.0
    term = np.ones(1, dtype=complex)
    for k in range(1, L + 1):
        term = np.outer(term, x).ravel() / k
        E[k] = term
    return E


def glog(P, L):
    """``log(P)`` for ``P = 1 + Q``, ``Q`` without degree 0."""
    Q = [q.copy() for q in P]
    Q[0][:] = 0.0
    out, power = gzero(L, P[1].size), Q
    for k in range(1, L + 1):
        for d in range(L + 1):
            out[d] += ((-1) ** (k + 1) / k) * power[d]
        power = gmul(power, Q, L)
    return out


def _index(word, K) -> int:
    i = 0
    for letter in word:
        i = i * K + letter
    return i


def graded(words: dict, L, K) -> list:
    """``{word: c}`` -> graded element, words longer than ``L`` dropped."""
    G = gzero(L, K)
    for w, c in words.items():
        if len(w) <= L:
            G[len(w)][_index(w, K)] += c
    return G


def ungraded(G, degrees) -> dict:
    """Graded element -> ``{word: c}``, nonzero words of the given degrees."""
    K = G[1].size
    out = {}
    for d in degrees:
        for i in np.flatnonzero(G[d]):
            out[tuple(int(b) for b in np.unravel_index(i, (K,) * d))] = complex(G[d][i])
    return out
