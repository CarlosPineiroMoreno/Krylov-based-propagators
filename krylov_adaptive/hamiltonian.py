"""``H(t) = sum_k c_k(t) H_k``: the terms, their products, and what they cost.

docs/design.md, §4.1, §4.2 and §5.

A :class:`Term` is a constant operator ``v -> H_k v`` (complex vectors in and
out), its coefficient ``c_k(t)`` (``None`` for the constant 1), a name and a
weight: the cost of one product in units of the main ``H0 v``.  A
:class:`Hamiltonian` holds the terms, counts every product per term, and builds
the operators the schemes need:

``combination(w_0, ..., w_K-1)``
    ``sum_k w_k H_k`` as one operator.  With ``fold(w_0, ..., w_K-1)`` -- a
    model that can form the sum as ONE product (CI vectors: every ``b_d mu_d``
    folds into the one-body integrals; matrices: the sum is formed once) -- a
    vector costs one product, counted on the dearest term.  Without it the
    terms with a nonzero weight are applied one by one.

``letters``
    Each ``H_k`` alone, counted (for word operators).

``shift`` (e.g. the centre of the spectrum of ``H0``) is subtracted here, by the
Hamiltonian, from the first constant-coefficient term: in its letter and in
every combination, folded or not.  Terms and ``fold`` are given UNSHIFTED.
Commutators do not see the shift, so a scheme puts it back as a phase
``exp(-i tau shift)``.  It keeps Krylov estimates and words well scaled.

``bounds(w_0, ..., w_K-1)``, optional, encloses the spectrum of the unshifted
``sum_k w_k H_k`` (Chebyshev needs it); :meth:`Hamiltonian.bounds_of` shifts it.

``K`` counts the independent functions of time, not the components of an
operator: a laser polarized along ``e`` is ONE term ``f(t) (e . mu)``; a
circularly polarized one is two, ``E cos(wt) mu_x + E sin(wt) mu_y``.

The cost of a run is ``sum_k weight_k calls_k``.  In the manuscript ``H0`` has
weight 1 and the dipole 0: the count is products of ``H0``.
:meth:`Hamiltonian.measure_weights` times one product of each term instead
(§5, ``weights="measured"``).
"""

from __future__ import annotations

import time

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Exponent", "Hamiltonian", "Term"]


@dataclass
class Term:
    op: Callable[[np.ndarray], np.ndarray]     # v -> H_k v (complex in, complex out), unshifted
    coeff: Callable[[float], float] | None     # c_k(t); None = the constant 1
    name: str = ""
    weight: float = 0.0                        # cost of one product, in H0 v (§5)
    hermitian: bool = True
    dense: Callable[[], np.ndarray] | None = None   # H_k as a matrix (small systems)
    eigh: Callable[[], tuple] | None = None          # (e, V) of H_k, cached by its owner
    diagonal: np.ndarray | None = None               # H_k = diag(d) in the representation


class Hamiltonian:
    """``H(t) = sum_k c_k(t) H_k``, with products counted per term."""

    # A time-dependent operator sampled per step (:mod:`krylov_adaptive.sampled`)
    # overrides on() and configure(); a separable H is its own step Hamiltonian.
    sampled = False

    def __init__(self, terms: Sequence[Term], shift: float = 0.0, label: str = "",
                 fold: Callable[..., Callable] | None = None,
                 bounds: Callable[..., tuple[float, float]] | None = None):
        terms = list(terms)
        if not terms:
            raise ValueError("a Hamiltonian needs at least one term")
        constant = [k for k, t in enumerate(terms) if t.coeff is None]
        if shift and not constant:
            raise ValueError("a shift needs a constant-coefficient term")
        self.terms = terms
        self.shift = float(shift)
        self.shifted = constant[0] if shift else None     # the term carrying it
        self.label = label
        self.fold = fold
        self.bounds = bounds
        self.calls = [0] * len(terms)
        self.dense_products = 0     # by Dense factors (V^dagger, then V), not in calls
        self.letters = [self._counted(k, self._shifted(t.op) if k == self.shifted else t.op)
                        for k, t in enumerate(terms)]

    # --- per step ------------------------------------------------------------------

    def on(self, t: float, tau: float) -> "Hamiltonian":
        """The Hamiltonian a scheme sees on the step ``[t, t + tau]``: ``self``
        (a sampled ``A(t)`` builds its letters here, docs/design.md §6.4)."""
        return self

    def configure(self, scheme, truncation=None) -> None:
        """Told by the controller which scheme and estimate it runs (nothing to do
        for a separable H; a sampled one chooses its nodes)."""

    # --- structure ------------------------------------------------------------------

    @property
    def K(self) -> int:
        return len(self.terms)

    @property
    def coefficients(self) -> list:
        return [t.coeff for t in self.terms]

    @property
    def weights(self) -> list[float]:
        return [t.weight for t in self.terms]

    @property
    def dearest(self) -> int:
        """The term a folded product is counted on: the largest weight (first if tied)."""
        return int(np.argmax(self.weights))

    def is_hermitian(self) -> bool:
        """All terms Hermitian (the coefficients are real functions here)."""
        return all(t.hermitian for t in self.terms)

    def measure_weights(self, v: np.ndarray, repeats: int = 3) -> list[float]:
        """Set each term's weight to the time of one of its products relative to
        the dearest term's (best of ``repeats``), and return the weights.

        A folded product is still counted on the dearest term, at weight 1.
        """
        v = np.asarray(v, dtype=np.complex128)
        times = []
        for t in self.terms:
            best = float("inf")
            for _ in range(repeats):
                t0 = time.perf_counter()
                t.op(v)
                best = min(best, time.perf_counter() - t0)
            times.append(best)
        ref = times[self.dearest]
        for t, x in zip(self.terms, times):
            t.weight = x / ref if ref > 0 else t.weight
        self.terms[self.dearest].weight = 1.0
        return self.weights

    # --- products ---------------------------------------------------------------------

    def _shifted(self, f):
        shift = self.shift

        def g(v):
            return f(v) - shift * v
        return g

    def _counted(self, k, f):
        def g(v):
            self.calls[k] += 1
            return f(v)
        return g

    def combination(self, *w: float) -> Callable:
        """``v -> sum_k w_k H_k v``, with the constant term shifted, as one matvec.

        With ``fold``, ``fold(*w)`` gives the unshifted sum in one product,
        counted on :attr:`dearest`, and ``w_s shift v`` is subtracted here.
        Without it, the (shifted) letters with ``w_k != 0`` are applied one by
        one: a field component that is off costs nothing.
        """
        if len(w) != self.K:
            raise ValueError(f"{len(w)} weights for {self.K} terms")
        if self.fold is None:
            parts = [(wk, L) for wk, L in zip(w, self.letters) if wk != 0.0]

            def separate(v):
                if not parts:
                    return np.zeros(v.shape, dtype=np.complex128)
                out = parts[0][0] * parts[0][1](v)
                for wk, L in parts[1:]:
                    out = out + wk * L(v)
                return out
            return separate
        mv, k = self.fold(*w), self.dearest
        shift = 0.0 if self.shifted is None else w[self.shifted] * self.shift

        def one_product(v):
            self.calls[k] += 1
            return mv(v) - shift * v
        return one_product

    def matrix(self, k: int, dim: int) -> np.ndarray:
        """``H_k`` as a dense Hermitian matrix, unshifted (``Term.dense`` if given,
        else from ``dim`` products, not counted).  Small systems only."""
        t = self.terms[k]
        if t.dense is not None:
            return t.dense()
        if dim > 4000:
            raise ValueError(f"dim {dim} is too large for a dense matrix")
        M = np.column_stack([t.op(e) for e in np.eye(dim, dtype=np.complex128)])
        if t.hermitian:
            M = (M + M.conj().T) / 2
        if np.abs(M.imag).max() <= 1e-14 * max(np.abs(M.real).max(), 1.0):
            M = np.ascontiguousarray(M.real)
        return M

    def word_matrix(self, words: dict, dim: int) -> np.ndarray:
        """``sum_w c_w H_{w_1} ... H_{w_L}`` as one dense matrix, in the shifted
        letters.  Each word's product is formed once and cached, with its
        suffixes (``Magnus(precompute=True)``): per step only the sum is new."""
        if not hasattr(self, "_word_cache"):
            self._word_cache = {}
        cache = self._word_cache

        def C(w):
            if w not in cache:
                if len(w) == 1:
                    M = np.asarray(self.matrix(w[0], dim))
                    if w[0] == self.shifted:
                        M = M - self.shift * np.eye(dim)
                    cache[w] = M
                else:
                    cache[w] = C(w[:1]) @ C(w[1:])
            return cache[w]
        out = np.zeros((dim, dim), dtype=np.complex128)
        for w, c in words.items():
            out += c * C(w)
        return out

    def eig(self, weights: tuple, dim: int):
        """``(e, V, V^dagger)`` of the shifted ``sum_k w_k H_k``, cached per term
        (a single term, any weight) or per combination."""
        if not hasattr(self, "_eig"):
            self._eig = {}
        nz = [(k, w) for k, w in enumerate(weights) if w != 0.0]
        if len(nz) == 1:
            k, w = nz[0]
            if ("term", k) not in self._eig:
                t = self.terms[k]
                e, V = t.eigh() if t.eigh is not None else np.linalg.eigh(self.matrix(k, dim))
                if k == self.shifted:
                    e = e - self.shift
                self._eig["term", k] = (e, V, np.ascontiguousarray(V.conj().T))
            e, V, Vh = self._eig["term", k]
            return w * e, V, Vh
        key = tuple(weights)
        if key not in self._eig:
            M = sum(w * self.matrix(k, dim) for k, w in nz)
            e, V = np.linalg.eigh(M)
            if self.shifted is not None:
                e = e - weights[self.shifted] * self.shift
            self._eig[key] = (e, V, np.ascontiguousarray(V.conj().T))
        return self._eig[key]

    def bounds_of(self, *w: float) -> tuple[float, float]:
        """Enclosure of the spectrum of ``sum_k w_k H_k`` with the shift applied."""
        if self.bounds is None:
            raise ValueError("this Hamiltonian has no spectral bounds (bounds=)")
        lo, hi = self.bounds(*w)
        if self.shifted is None:
            return lo, hi
        s = w[self.shifted] * self.shift
        return lo - s, hi - s

    def at(self, t: float) -> Callable:
        """``H(t)`` (shifted) as a matvec; for the initial step only."""
        a = [1.0 if c is None else float(c(t)) for c in self.coefficients]

        def mv(v):
            return sum(ai * L(v) for ai, L in zip(a, self.letters) if ai != 0.0)
        return mv

    # --- cost -----------------------------------------------------------------------

    def reset(self) -> None:
        self.calls = [0] * len(self.calls)
        self.dense_products = 0

    def cost(self, applications: Sequence[int] | None = None) -> float:
        """``sum_k weight_k calls_k`` so far, or of the given product counts."""
        n = self.calls if applications is None else applications
        return sum(c * w for c, w in zip(n, self.weights) if w)


@dataclass
class Exponent:
    """``A`` in a factor ``exp(-i tau A)`` (or ``exp(theta A)``), built from the terms.

    ``tau`` is not inside ``A``, so a Krylov basis of ``A`` serves any ``tau``.
    Either

    * linear, ``weights``: ``A = sum_k w_k H_k`` (CFET; folded by the model), or
    * ``words``: ``A = scale * sum_w c_w H_{w_1} ... H_{w_L}`` (Magnus, where the
      words hold ``Omega`` and ``scale = 1 / (-i tau)``).

    ``kind="cheap"`` marks a one-body factor computed by Taylor
    (:class:`~krylov_adaptive.exponentials.Taylor`); with ``theta`` the factor
    is ``exp(theta A)`` with that ``theta`` instead of ``exp(-i tau A)``.
    ``dense=True`` (words only) forms ``A`` as one matrix from the cached word
    products (:meth:`Hamiltonian.word_matrix`): one product per application,
    counted on the dearest term.
    """

    weights: tuple[float, ...] | None = None
    words: dict | None = None
    scale: complex = 1.0
    kind: str = "krylov"
    theta: complex | None = None
    dense: bool = False
    _word_op: object = field(default=None, repr=False, compare=False)

    def is_linear(self) -> bool:
        return self.words is None

    def _words(self, H: Hamiltonian):
        if self._word_op is None or self._word_op[0] is not H:
            from .algebra.words import WordOperator
            self._word_op = (H, WordOperator(self.words, H.letters))
        return self._word_op[1]

    def _single(self):
        """``(k, w)`` if exactly one weight is nonzero, else ``None``."""
        nz = [(k, w) for k, w in enumerate(self.weights) if w != 0.0]
        return nz[0] if len(nz) == 1 else None

    def is_hermitian(self, H: Hamiltonian) -> bool:
        """Whether ``A`` is Hermitian: every term it involves is (words: all of
        ``H``, since ``Omega`` of a Hermitian ``H`` is anti-Hermitian and
        ``scale = 1/(-i tau)``)."""
        if self.words is not None:
            return H.is_hermitian()
        return all(t.hermitian for t, w in zip(H.terms, self.weights) if w != 0.0)

    def operator(self, H: Hamiltonian) -> Callable:
        """``A`` as a matvec, counted on ``H``."""
        if self.words is not None and self.dense:
            k, box = H.dearest, {}

            def one_product(u):
                if "A" not in box:
                    box["A"] = self.scale * H.word_matrix(self.words, u.size)
                H.calls[k] += 1
                return box["A"] @ u
            return one_product
        if self.words is not None:
            op, s = self._words(H), self.scale
            return lambda u: s * op(u)
        if self.kind == "cheap" and self._single() is not None:
            # one cheap term: its own letter, never the (expensive) fold
            k, w = self._single()
            L = H.letters[k]
            return L if w == 1.0 else (lambda u: w * L(u))
        return H.combination(*self.weights)

    def bounds(self, H: Hamiltonian) -> tuple[float, float]:
        """Enclosure of the spectrum of ``A`` (linear exponents only)."""
        if self.words is not None:
            raise ValueError("spectral bounds of a word exponent are not available")
        return H.bounds_of(*self.weights)

    def cost(self, H: Hamiltonian) -> float:
        """Products per application of ``A``, in the cost model's units, as counted.

        Words: what one walk of the trie applies (at least 1).  Linear and
        folded: one product of the dearest term.  Otherwise every term with a
        nonzero weight is applied (:meth:`Hamiltonian.combination`).
        """
        if self.words is not None and self.dense:
            return H.terms[H.dearest].weight
        if self.words is not None:
            return max(H.cost(self._words(H).applications), 1)
        if hasattr(H, "combination_cost") and self.kind != "cheap":
            return H.combination_cost(self.weights)
        if H.fold is not None and not (self.kind == "cheap" and self._single() is not None):
            return H.terms[H.dearest].weight
        return sum(t.weight for t, w in zip(H.terms, self.weights) if w != 0.0)
