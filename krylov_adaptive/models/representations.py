"""Representations: in which basis the vector lives (docs/design.md, §2, §6.2).

:class:`EigenBasis` rewrites a :class:`~krylov_adaptive.System` in the
eigenstates of ``H0``: all of them (``M=None``, exact) or the ``M`` lowest.
``H0`` becomes diagonal (``Term.diagonal``), so its factors are phases
(:class:`~krylov_adaptive.exponentials.Diagonal`); each coupling becomes the
``M x M`` matrix ``mu_M = V^dagger mu V = C diag(w) C^dagger``, whose factors
:class:`~krylov_adaptive.exponentials.Dense` applies with two dense products
and whose products (Krylov, words) are one dense product each.  No product of
the original ``H0`` is needed after the set-up.

Cost weights in this basis: a coupling product is 1 (one ``M x M`` product),
an ``H0`` product ``1 / M`` (``M`` phases); ``Dense`` counts its own products
(:attr:`~krylov_adaptive.hamiltonian.Hamiltonian.dense_products`).

What ``tol`` does not control is the truncation of the basis (``M < N``).
:meth:`Basis.monitor` follows a rigorous bound on it during the run: with
``P`` the projector on the basis, ``H0`` does not couple it to the rest, so

    ||psi(T) - V x(T)|| <= ||psi0 - V x(0)|| + int_0^T ||(1 - P) sum_k c_k(t) mu_k V x(t)|| dt,

and the integrand is ``||R (c_1 x, ..., c_K x)||`` with ``R`` the triangular
factor of ``[(1 - P) mu_1 V, ..., (1 - P) mu_K V]``: ``(K M)^2`` per
evaluation, nothing of size ``N``.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from ..exponentials.dense import _apply
from ..hamiltonian import Hamiltonian, Term

__all__ = ["Basis", "EigenBasis", "eigenbasis", "warn_if_truncated"]


@dataclass
class Basis:
    """A system written in a representation: what :func:`~krylov_adaptive.propagate` runs."""

    H: Hamiltonian
    into: object                  # psi (original basis) -> x
    out: object                   # x -> psi
    M: int
    N: int
    outside: float = 0.0          # 1 - ||P psi0||^2
    start_error: float = 0.0      # ||psi0 - out(into(psi0))||
    R: np.ndarray | None = field(default=None, repr=False)   # leakage factor, M < N
    coefficients: list = field(default_factory=list, repr=False)
    setup: dict = field(default_factory=dict)

    def monitor(self, x0, every: int = 1):
        """``(observe, summary)``: ``observe(t, x)`` integrates the leakage
        bound by the trapezoidal rule over every ``every``-th accepted step
        (``None`` when there is nothing to follow); ``summary()`` gives the
        diagnostics."""
        if self.R is None:
            return None, lambda: self.diagnostics(0.0)

        def rate(t, x):
            c = np.array([f(t) for f in self.coefficients])
            return float(np.linalg.norm(self.R @ np.kron(c, x)))
        state = dict(t=0.0, r=rate(0.0, x0), leak=0.0, n=0)

        def observe(t, x):
            state["n"] += 1
            if state["n"] % every:
                return
            r = rate(t, x)
            state["leak"] += 0.5 * (t - state["t"]) * (state["r"] + r)
            state["t"], state["r"] = t, r
        return observe, lambda: self.diagnostics(state["leak"])

    def diagnostics(self, leak: float) -> dict:
        return dict(M=self.M, N=self.N, outside=self.outside, start_error=self.start_error,
                    leak=leak, bound=self.start_error + leak, **self.setup)


class EigenBasis:
    """Level-0 representation: the eigenstates of ``H0``, all or the ``M`` lowest.

    ``M=None``: the whole space, by dense ``eigh`` (``dim <= max_dim``; above
    it, give ``M``).  ``M < N``: the ``M`` lowest states -- from the dense
    decomposition when ``dim <= 4000``, else by ``scipy.sparse.linalg.eigsh``
    on ``H0`` as an operator.  ``centre``: subtract the centre of the kept
    spectrum (the controllers put the phase back).

    The decompositions are cached on the system (they depend on ``H0`` and the
    coupling operators, not on the fields): a scan over pulses pays the set-up
    once.
    """

    def __init__(self, M: int | None = None, *, centre: bool = True, max_dim: int = 10_000):
        if M is not None and M < 1:
            raise ValueError("M must be a positive number of states")
        self.M, self.centre, self.max_dim = M, centre, max_dim

    def build(self, system) -> Basis:
        if system.sampled or system.H0 is None:
            raise ValueError("the eigenbasis needs H0 and fixed couplings; a sampled A(t) "
                             "has neither (use CFET or Magnus)")
        N = system.dim
        M = None if self.M is None or self.M >= N else int(self.M)
        if M is None and N > self.max_dim:
            raise ValueError(f"dim {N} > max_dim {self.max_dim}: give EigenBasis(M) "
                             "(the M lowest states)")
        if not system.hermitian or not all(c.hermitian for c in system.couplings):
            raise ValueError("EigenBasis needs a Hermitian H0 and Hermitian couplings")
        cache = system.__dict__.setdefault("_eigenbasis", {})
        key = (M, tuple(id(c.op) for c in system.couplings))
        if key not in cache:
            cache[key] = _full(system, self.max_dim) if M is None else _truncated(system, M)
        data = cache[key]
        E = data["E"]
        Mk = E.size
        shift = 0.5 * (E[0] + E[-1]) if self.centre else 0.0
        terms = [Term(lambda x: E * x, None, "H0", 1.0 / Mk, diagonal=E,
                      eigh=lambda: (E, np.eye(Mk)))]
        for c, cp in zip(system.couplings, data["couplings"]):
            terms.append(Term(cp["matvec"], c.f, c.name, 1.0, eigh=cp["eigh"]))
        label = system.label + (" (H0 eigenbasis)" if M is None
                                else f" (M = {M} lowest states of H0)")
        H = Hamiltonian(terms, shift, label)
        return Basis(H, data["into"], data["out"], Mk, N, data["outside"](system.psi0),
                     data["start"](system.psi0), data.get("R"),
                     [c.f for c in system.couplings], data["setup"])

    def __repr__(self):
        return f"EigenBasis(M={self.M})"


def _coupling(w, C, muM=None):
    """Products and eigendecomposition of one coupling in the basis."""
    box = {} if muM is None else {"A": muM}

    def matvec(x):
        if "A" not in box:                       # formed once, only if asked for
            box["A"] = np.ascontiguousarray(C @ (w[:, None] * C.conj().T))
        return _apply(box["A"], x)
    return dict(matvec=matvec, eigh=lambda: (w, C))


def _full(system, max_dim):
    """M = N: everything from the dense matrices, as ``trotter*`` always did."""
    t0 = time.perf_counter()
    e, V = system.eigenstates("H0", limit=max_dim)
    Vh = np.ascontiguousarray(V.conj().T)
    couplings = []
    for i in range(len(system.couplings)):
        w, W = system.eigenstates(i, limit=max_dim)
        couplings.append(_coupling(w, Vh @ W))
    return dict(E=e, couplings=couplings,
                into=lambda v: _apply(Vh, np.asarray(v, complex)),
                out=lambda x: _apply(V, x),
                outside=lambda psi0: 0.0, start=lambda psi0: 0.0,
                setup=dict(setup_wall=time.perf_counter() - t0, setup_products=0))


def _lowest(system, M):
    """``(E, V, products)``: the ``M`` lowest eigenpairs of ``H0``, ascending."""
    if system.dim <= 4000:
        e, V = system.eigenstates("H0")
        return e[:M], np.ascontiguousarray(V[:, :M]), 0
    from scipy.sparse.linalg import LinearOperator, eigsh
    probe = np.random.default_rng(0).standard_normal(system.dim)
    real = not np.abs(np.asarray(system.H0(probe.astype(complex))).imag).any()
    dtype = float if real else complex
    count = [0]

    def mv(v):
        count[0] += 1
        y = system.H0(np.asarray(v).ravel().astype(complex))
        return y.real if real else y
    op = LinearOperator((system.dim, system.dim), matvec=mv, dtype=dtype)
    v0 = np.asarray(system.psi0.real if real else system.psi0, dtype=dtype)
    e, V = eigsh(op, k=M, which="SA", v0=v0)
    order = np.argsort(e)
    return e[order], np.ascontiguousarray(V[:, order]), count[0] + 1


def _truncated(system, M):
    """M < N: the M lowest states, each coupling projected, and the leakage factor."""
    t0 = time.perf_counter()
    E, V, products = _lowest(system, M)
    Vh = np.ascontiguousarray(V.conj().T)
    small = system.dim <= 4000
    couplings, Q = [], []
    for i, c in enumerate(system.couplings):
        if small:
            muV = system.dense(i) @ V
        else:
            muV = np.column_stack([c.op(V[:, j].astype(complex)) for j in range(M)])
            if np.isrealobj(V) and not np.abs(muV.imag).any():
                muV = muV.real
        muM = Vh @ muV
        muM = np.ascontiguousarray(0.5 * (muM + muM.conj().T))
        w, C = np.linalg.eigh(muM)
        couplings.append(_coupling(w, C, muM))
        q = muV - V @ muM
        Q.append(q - V @ (Vh @ q))                 # projected out twice
    R = np.linalg.qr(np.hstack(Q), mode="r") if Q else None

    def into(v):
        x = _apply(Vh, np.asarray(v, complex))
        return x / np.linalg.norm(x)

    def outside(psi0):
        p = np.asarray(psi0, complex)
        r = p - _apply(V, _apply(Vh, p))
        return float(np.vdot(r, r).real / np.vdot(p, p).real)

    def start(psi0):                             # ||psi0 - P psi0 / ||P psi0|| ||, psi0 normalized
        q = outside(psi0)
        return float(np.sqrt(2.0 * q / (1.0 + np.sqrt(max(1.0 - q, 0.0)))))
    setup = dict(setup_wall=time.perf_counter() - t0,
                 setup_products=products + (0 if small else M * len(system.couplings)))
    return dict(E=E, couplings=couplings, into=into, out=lambda x: _apply(V, x),
                outside=outside, start=start, R=R, setup=setup)


def eigenbasis(system):
    """``(H, into, out)`` in the whole eigenbasis of ``H0``, unshifted (``trotter*``)."""
    b = EigenBasis(centre=False).build(system)
    return b.H, b.into, b.out


def warn_if_truncated(diagnostics: dict, tol: float) -> None:
    """A warning when the bound on the basis truncation exceeds the tolerance."""
    if diagnostics["M"] < diagnostics["N"] and diagnostics["bound"] > tol:
        warnings.warn(f"EigenBasis(M={diagnostics['M']}): the bound on the basis "
                      f"truncation error is {diagnostics['bound']:.1e} (start "
                      f"{diagnostics['start_error']:.1e}, leakage {diagnostics['leak']:.1e}), "
                      f"above tol {tol:g}: increase M", stacklevel=3)
