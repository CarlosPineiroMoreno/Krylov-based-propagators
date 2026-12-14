"""A time-dependent operator ``A(t)`` that is not a sum of terms (docs/design.md, §6.4).

``H(t) = sum_k c_k(t) H_k + A(t)``, with ``A`` given as a function of time
only.  On each step ``[t, t + tau]`` the operator is evaluated at ``q``
Gauss-Legendre nodes and replaced by its interpolant,

    A(t + x tau) ~ sum_{n<q} P_n(x) L_n,   L_n = (2n+1) sum_l w_l P_n(x_l) A(t_l),

which within the step is ``sum_n c_n(s) L_n``: constant operators with scalar
coefficients, the form every scheme, estimator and exponential already
handles.  :meth:`SampledHamiltonian.on` builds that per-step
:class:`~krylov_adaptive.hamiltonian.Hamiltonian`; the controllers call it once
per attempt.

Matrices (``A(t)`` an ndarray or sparse matrix) get the Legendre letters,
scaled so that a word's coefficient carries its size, and any combination of
them is one matrix (one product per Krylov vector).  Operators (a
``LinearOperator`` or a callable ``v -> A(t) v``) get the nodal values
``A(t_l)`` as letters, with Lagrange coefficients: one product per letter,
``q`` per combination.

How many nodes (:func:`nodes_for`): ``p/2`` keep order ``p`` (Blanes, Casas,
Oteo, Ros, Phys. Rep. 470, 151 (2009), §5.4); an estimate made of words
(``BCH``, ``NextMagnusTerm``) compares with the Magnus series of the
interpolant, so it gets ``p/2 + 1`` nodes, which puts the interpolation error
two orders below what it measures.
"""

from __future__ import annotations

import time

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .hamiltonian import Hamiltonian, Term

__all__ = ["SampledHamiltonian", "SampledTerm", "gauss_legendre", "nodes_for"]

# A Legendre letter smaller than this relative to the first is dropped: the part
# of A(t) it would carry is constant in time on the step (or round-off).
DROP_RTOL = 1e-13
# Per-step Hamiltonians kept, so that the same interval asked for twice (an
# attempt and its Doubling estimate) evaluates A(t) once.
CACHE_SIZE = 8


@dataclass
class SampledTerm:
    """``A(t)``: a function of time returning a matrix (ndarray, sparse) or an
    operator (``LinearOperator``, callable ``v -> A(t) v``).

    ``bounds``, when given, encloses the spectrum of ``A(t)`` for every ``t``
    (Chebyshev, and the centre of the spectrum).  ``weight`` is the cost of one
    product, in the units of ``H0 v`` (§5).
    """

    at: Callable[[float], object]
    name: str = "A"
    weight: float = 1.0
    hermitian: bool = True
    bounds: tuple[float, float] | None = None
    matrix: bool = True


def _is_matrix(A) -> bool:
    return isinstance(A, np.ndarray) or hasattr(A, "tocsr")


def _matvec(A) -> Callable:
    if callable(A) and not hasattr(A, "shape"):
        return A
    if hasattr(A, "matvec"):
        return A.matvec
    return A.__matmul__


def _frobenius(A) -> float:
    if hasattr(A, "tocsr"):
        from scipy.sparse.linalg import norm
        return float(norm(A))
    return float(np.linalg.norm(A))


def _legendre(n: int, x):
    """Shifted Legendre ``P_n`` on [0, 1]."""
    x = np.asarray(x, dtype=float)
    p_prev, p = np.ones_like(x), 2.0 * x - 1.0
    if n == 0:
        return p_prev
    for k in range(1, n):
        p_prev, p = p, ((2 * k + 1) * (2 * x - 1) * p - k * p_prev) / (k + 1)
    return p


def gauss_legendre(q: int) -> tuple[np.ndarray, np.ndarray]:
    """``(x, Q)``: the ``q`` Gauss-Legendre nodes on [0, 1] and the matrix with
    ``L_n = sum_l Q[n, l] A(t + x_l tau)`` (the discrete Legendre transform)."""
    if q < 1:
        raise ValueError("at least one node")
    x, w = np.polynomial.legendre.leggauss(q)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    Q = np.array([(2 * n + 1) * w * _legendre(n, x) for n in range(q)])
    return x, Q


def nodes_for(order: int | None, truncation=None, moments: int = 0) -> int:
    """Nodes per step for a scheme of ``order`` with this truncation estimate:
    ``ceil(p/2)``, one more when the estimate is made of words, and at least
    the ``moments`` the scheme reads (CF6:5Opt reads 4: with 3 nodes its error
    is ~50x larger) (§6.4)."""
    if order is None:
        raise ValueError("a time-dependent A(t) needs a scheme with an order "
                         "(CFET, Magnus), not Exact")
    q = -(-order // 2) + (1 if getattr(truncation, "uses_words", False) else 0)
    return max(q, moments)


def _unavailable(v):
    raise RuntimeError("A(t) has no fixed operator: use the per-step H.on(t, tau)")


def _sampled_coefficient(t):
    raise RuntimeError("A(t) is sampled per step: use H.on(t, tau)")


class SampledHamiltonian(Hamiltonian):
    """``sum_k c_k(t) H_k + sum_b A_b(t)``: the separable terms as usual, and
    sampled operators that :meth:`on` turns into letters step by step.

    ``terms``, ``fold`` and ``bounds`` are those of the separable part (as in
    :class:`~krylov_adaptive.hamiltonian.Hamiltonian`); ``boxes`` the
    :class:`SampledTerm` s.  ``shift`` is subtracted from the constant term
    ``H0`` when there is one (``carrier="H0"``), else from the first sampled
    operator (``carrier=0``).  ``nodes`` overrides :func:`nodes_for`.
    Products are counted here, one entry of :attr:`calls` per separable term
    and per sampled operator; :attr:`evaluations` counts calls of ``A(t)``.
    """

    sampled = True

    def __init__(self, terms: Sequence[Term], boxes: Sequence[SampledTerm],
                 shift: float = 0.0, label: str = "", fold=None, bounds=None,
                 nodes: int | None = None, carrier=None):
        self.sep_terms = list(terms)
        self.boxes = list(boxes)
        if not self.boxes:
            raise ValueError("a SampledHamiltonian needs at least one sampled operator")
        self.n_sep = len(self.sep_terms)
        holders = [Term(_unavailable, _sampled_coefficient, b.name, b.weight,
                        hermitian=b.hermitian) for b in self.boxes]
        super().__init__(self.sep_terms + holders, 0.0, label, fold, None)
        if shift and carrier is None:
            raise ValueError("a shift needs a carrier: 'H0' or a sampled operator's index")
        self.shift = float(shift)
        self.carrier = carrier if shift else None
        self.sep_bounds = bounds
        self.nodes = nodes
        self.q = nodes
        self.evaluations = 0
        self._steps: OrderedDict = OrderedDict()
        sep_w = [t.weight for t in self.sep_terms]
        self.sep_dearest = int(np.argmax(sep_w)) if sep_w else None

    # --- per step -------------------------------------------------------------------

    def configure(self, scheme, truncation=None) -> None:
        """Nodes per step for this scheme and estimate (unless ``nodes`` was given)."""
        self.q = (self.nodes if self.nodes is not None else
                  nodes_for(scheme.order, truncation, getattr(scheme, "moments", 0)))
        self._steps.clear()

    def on(self, t: float, tau: float) -> "StepHamiltonian":
        """The Hamiltonian of the step ``[t, t + tau]``: separable terms and letters."""
        q = self.q if self.q is not None else 3
        key = (float(t), float(tau), q)
        step = self._steps.get(key)
        if step is None:
            step = StepHamiltonian(self, float(t), float(tau), q)
            self._steps[key] = step
            if len(self._steps) > CACHE_SIZE:
                self._steps.popitem(last=False)
        return step

    def evaluate(self, b: int, times) -> list:
        """``A_b`` at each of ``times`` (counted in :attr:`evaluations`)."""
        self.evaluations += len(times)
        return [self.boxes[b].at(float(s)) for s in times]

    # --- what the controllers ask of the whole H -----------------------------------

    def at(self, t: float) -> Callable:
        """``H(t)`` (shifted) as a matvec; for the initial step only."""
        a = [1.0 if t_.coeff is None else float(t_.coeff(t)) for t_ in self.sep_terms]
        boxes = [_matvec(V) for b in range(len(self.boxes)) for V in self.evaluate(b, [t])]
        shift, n = self.shift, self.n_sep

        def mv(v):
            out = -shift * v if shift else np.zeros(v.shape, dtype=np.complex128)
            for ak, L in zip(a, self.letters[:n]):
                if ak != 0.0:
                    out = out + ak * L(v)
            for b, op in enumerate(boxes):
                self.calls[n + b] += 1
                out = out + op(v)
            return out
        return mv

    def reset(self) -> None:
        super().reset()
        self.evaluations = 0
        self._steps.clear()

    def measure_weights(self, v: np.ndarray, repeats: int = 3) -> list[float]:
        """Weights from one timed product of each separable term and of each
        ``A_b(0)``, relative to the dearest (as for a separable H)."""
        v = np.asarray(v, dtype=np.complex128)
        ops = [t.op for t in self.sep_terms] + [_matvec(b.at(0.0)) for b in self.boxes]
        times = []
        for op in ops:
            best = float("inf")
            for _ in range(repeats):
                t0 = time.perf_counter()
                op(v)
                best = min(best, time.perf_counter() - t0)
            times.append(best)
        k = int(np.argmax(times))
        ref = times[k]
        for term, x in zip(self.terms, times):
            term.weight = x / ref if ref > 0 else term.weight
        self.terms[k].weight = 1.0
        for b, box in enumerate(self.boxes):
            box.weight = self.terms[self.n_sep + b].weight
        sep_w = [t.weight for t in self.sep_terms]
        self.sep_dearest = int(np.argmax(sep_w)) if sep_w else None
        return self.weights

    def word_matrix(self, words, dim):
        raise ValueError("Magnus(precompute=True) keeps word products across steps; "
                         "A(t) changes its letters every step")

    def eig(self, weights, dim):
        raise ValueError("Dense exponentials are not available for a sampled A(t)")

    def __repr__(self):
        return f"SampledHamiltonian({self.label or 'unnamed'}, q={self.q})"


class StepHamiltonian(Hamiltonian):
    """``H`` on one step ``[t, t + tau]``: the separable terms of the parent and
    the letters of each sampled operator, with coefficients on the step.

    Products are counted on the parent (:attr:`SampledHamiltonian.calls`), so
    the cost of a run is the parent's whatever steps were built.
    ``letter_degree[k]`` is the Legendre degree of a letter (``None`` for the
    separable terms and for nodal letters): :class:`~krylov_adaptive.schemes.Magnus`
    reads it to keep its own order.
    """

    sampled = True

    def __init__(self, parent: SampledHamiltonian, t: float, tau: float, q: int):
        self.parent, self.t0, self.tau, self.q = parent, t, tau, q
        n = parent.n_sep
        terms = list(parent.sep_terms)
        owner = list(range(n))
        degree: list = [None] * n
        shift_w = [0.0] * n
        if parent.carrier == "H0":
            shift_w[0] = 1.0
        x, Q = gauss_legendre(q)
        self._boxes = []
        for b, box in enumerate(parent.boxes):
            values = parent.evaluate(b, t + x * tau)
            carries = 1.0 if parent.carrier == b else 0.0
            start = len(terms)
            if box.matrix:
                L = []
                for i in range(q):
                    Li = Q[i, 0] * values[0]
                    for l in range(1, q):
                        Li = Li + Q[i, l] * values[l]
                    L.append(Li)
                norms = [_frobenius(Li) for Li in L]
                ref = norms[0] if norms[0] > 0 else max(max(norms), 1.0)
                mats, rows = [], []
                for i, Li in enumerate(L):
                    s_i = 1.0 if i == 0 else norms[i] / ref
                    if i > 0 and s_i <= DROP_RTOL:
                        continue
                    M = Li if s_i == 1.0 else Li * (1.0 / s_i)
                    coeff = None if i == 0 else _legendre_coefficient(i, s_i, t, tau)
                    terms.append(Term(M.__matmul__, coeff, f"{box.name}_L{i}", box.weight,
                                      hermitian=box.hermitian))
                    owner.append(n + b)
                    degree.append(i)
                    shift_w.append(carries if i == 0 else 0.0)
                    mats.append(M)
                    rows.append(Q[i] / s_i)
                self._boxes.append(("matrix", start, len(terms), mats, np.array(rows), b))
            else:
                ops = [_matvec(V) for V in values]
                for l in range(q):
                    terms.append(Term(ops[l], _lagrange_coefficient(Q[:, l], t, tau),
                                      f"{box.name}@{l}", box.weight, hermitian=box.hermitian))
                    owner.append(n + b)
                    degree.append(None)
                    shift_w.append(carries)
                self._boxes.append(("nodal", start, len(terms), None, np.eye(q), b))
        self.owner = owner
        self.letter_degree = degree
        self._shift_w = shift_w
        super().__init__(terms, 0.0, parent.label, None, None)
        self.shift = parent.shift
        sh = self.shift
        self.letters = []
        for k, term in enumerate(terms):
            f = term.op
            if shift_w[k] and sh:
                f = (lambda g: (lambda v: g(v) - sh * v))(f)
            self.letters.append(self._counted(k, f))

    def _counted(self, k, f):
        calls, j = self.parent.calls, self.owner[k]

        def g(v):
            calls[j] += 1
            return f(v)
        return g

    def on(self, t: float, tau: float):
        return self.parent.on(t, tau)

    def configure(self, scheme, truncation=None) -> None:
        self.parent.configure(scheme, truncation)

    def cost(self, applications=None) -> float:
        """The run's cost so far (the parent's), or that of the given letter counts."""
        if applications is None:
            return self.parent.cost()
        return super().cost(applications)

    def _shift_of(self, w) -> float:
        return self.shift * sum(wk * sk for wk, sk in zip(w, self._shift_w) if sk)

    def combination(self, *w: float) -> Callable:
        """``sum_k w_k H_k`` (shifted): the separable part folded when the model
        can, each sampled operator's letters as one matrix (matrix form) or as
        its nodal products (operators)."""
        if len(w) != self.K:
            raise ValueError(f"{len(w)} weights for {self.K} terms")
        p, n = self.parent, self.parent.n_sep
        parts = []
        ws = w[:n]
        if any(x != 0.0 for x in ws):
            if p.fold is not None:
                mv, j = p.fold(*ws), p.sep_dearest
                s = self._shift_of(list(ws) + [0.0] * (self.K - n))
                calls = p.calls

                def sep(v, mv=mv, s=s, j=j):
                    calls[j] += 1
                    return mv(v) - s * v if s else mv(v)
                parts.append(sep)
            else:
                parts += [(lambda v, a=wk, L=L: a * L(v))
                          for wk, L in zip(ws, self.letters[:n]) if wk != 0.0]
        for form, lo, hi, mats, _, b in self._boxes:
            wb = w[lo:hi]
            if not any(x != 0.0 for x in wb):
                continue
            if form == "matrix":
                M = None
                for x_, Mi in zip(wb, mats):
                    if x_ != 0.0:
                        M = x_ * Mi if M is None else M + x_ * Mi
                s = self.shift * sum(x_ * self._shift_w[lo + i] for i, x_ in enumerate(wb))
                calls, j = p.calls, n + b

                def box(v, M=M, s=s, j=j, calls=calls):
                    calls[j] += 1
                    return M @ v - s * v if s else M @ v
                parts.append(box)
            else:
                parts += [(lambda v, a=x_, L=L: a * L(v))
                          for x_, L in zip(wb, self.letters[lo:hi]) if x_ != 0.0]

        def apply(v):
            if not parts:
                return np.zeros(v.shape, dtype=np.complex128)
            out = parts[0](v)
            for f in parts[1:]:
                out = out + f(v)
            return out
        return apply

    def combination_cost(self, w) -> float:
        """Products per application of :meth:`combination`, in cost units."""
        p, n = self.parent, self.parent.n_sep
        wt = p.weights
        cost = 0.0
        ws = w[:n]
        if any(x != 0.0 for x in ws):
            cost += (wt[p.sep_dearest] if p.fold is not None
                     else sum(wt[k] for k, x in enumerate(ws) if x != 0.0))
        for form, lo, hi, _, _, b in self._boxes:
            nz = sum(1 for x in w[lo:hi] if x != 0.0)
            if nz:
                cost += wt[n + b] * (1 if form == "matrix" else nz)
        return cost

    def bounds_of(self, *w: float) -> tuple[float, float]:
        """Enclosure of the spectrum of ``sum_k w_k H_k`` with the shift applied:
        the separable part by the model's bounds, each sampled operator by its
        ``bounds`` at the nodes (Weyl)."""
        p, n = self.parent, self.parent.n_sep
        lo = hi = 0.0
        ws = w[:n]
        if any(x != 0.0 for x in ws):
            if p.sep_bounds is None:
                raise ValueError("this Hamiltonian has no spectral bounds (bounds=)")
            lo, hi = p.sep_bounds(*ws)
        for _, a, z, _, rows, b in self._boxes:
            wb = np.asarray(w[a:z], dtype=float)
            if not wb.any():
                continue
            bb = p.boxes[b].bounds
            if bb is None:
                raise ValueError(f"Chebyshev needs bounds of {p.boxes[b].name}(t): "
                                 "give bounds=(lo, hi), valid for every t")
            for beta in wb @ rows:
                x = sorted((beta * bb[0], beta * bb[1]))
                lo, hi = lo + x[0], hi + x[1]
        s = self._shift_of(w)
        return lo - s, hi - s

    def word_matrix(self, words, dim):
        return self.parent.word_matrix(words, dim)

    def eig(self, weights, dim):
        return self.parent.eig(weights, dim)

    def at(self, t: float) -> Callable:
        return self.parent.at(t)

    def __repr__(self):
        return f"StepHamiltonian(t={self.t0:g}, tau={self.tau:g}, q={self.q}, K={self.K})"


def _legendre_coefficient(i, scale, t, tau):
    def c(s):
        return scale * float(_legendre(i, (s - t) / tau))
    return c


def _lagrange_coefficient(column, t, tau):
    """``l(x) = sum_n Q[n, l] P_n(x)``: 1 at its node, 0 at the others."""
    col = np.asarray(column, dtype=float)

    def c(s):
        x = (s - t) / tau
        return float(sum(cn * _legendre(i, x) for i, cn in enumerate(col)))
    return c
