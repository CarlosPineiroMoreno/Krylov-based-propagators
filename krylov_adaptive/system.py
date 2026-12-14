"""A system: ``H(t) = H0 + sum_k f_k(t) mu_k`` and a start vector (docs/design.md, §3, §6).

Build one with a constructor (:meth:`System.from_matrices`,
:meth:`~System.from_operators`, :meth:`~System.from_ci_integrals`,
:meth:`~System.chain`, :meth:`~System.n2_cation`, :meth:`~System.from_pyscf`,
:meth:`~System.spin_chain`); :meth:`System.hamiltonian` gives the counted
:class:`~krylov_adaptive.Hamiltonian` every propagator runs on.  ``f=None`` is a
field-free ``H0``.

One field is ``mu, f`` (K = 2); several are ``couplings=[(mu_x, f_x), (mu_y,
f_y), ...]``, one per independent function of time.  ``system.mu`` and
``system.f`` are then the first coupling's.  An operator that is not of that
form, ``A(t)``, is added with :meth:`System.from_function` (docs/design.md, §6.4).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .exponentials.chebyshev import spectral_bounds
from .exponentials.krylov import ArnoldiBasis, lanczos
from .fields import N2_PULSES, gaussian_pulse
from .hamiltonian import Hamiltonian, Term
from .models.chain import build_driven_model
from .sampled import SampledHamiltonian, SampledTerm

__all__ = ["Coupling", "System"]


@dataclass
class Coupling:
    """One field term ``f(t) mu``: the operator (a matvec), its coefficient,
    and what is known about it."""

    op: Callable[[np.ndarray], np.ndarray]
    f: Callable[[float], float]
    name: str = "mu"
    bounds: tuple[float, float] | None = None
    hermitian: bool = True
    diagonal: np.ndarray | None = field(default=None, repr=False)


def _is_matrix(A) -> bool:
    """A dense array or a scipy sparse matrix (not a LinearOperator, not a callable)."""
    return isinstance(A, np.ndarray) or hasattr(A, "tocsr")


def _as_matvec(A) -> Callable[[np.ndarray], np.ndarray]:
    if callable(A) and not hasattr(A, "shape"):
        return A
    if hasattr(A, "matvec"):                       # scipy LinearOperator
        return A.matvec
    return lambda v: A @ v                         # ndarray or sparse matrix


def _is_hermitian(A) -> bool:
    """Checked for matrices; a LinearOperator or callable is taken as Hermitian."""
    if isinstance(A, np.ndarray):
        return bool(np.allclose(A, A.conj().T, rtol=0.0,
                                atol=1e-12 * max(float(np.abs(A).max()), 1.0)))
    if hasattr(A, "tocsr"):
        D = abs(A - A.conj().T)
        return bool(D.max() <= 1e-12 * max(float(abs(A).max()), 1.0)) if D.nnz else True
    return True


def _diagonal(A):
    """The diagonal of a sparse matrix that has nothing else, else ``None``."""
    if not hasattr(A, "tocoo"):
        return None
    B = A.tocoo()
    off = (B.row != B.col) & (B.data != 0)
    if off.any():
        return None
    d = np.asarray(A.diagonal())
    return d.real.copy() if np.isrealobj(d) or not np.abs(d.imag).any() else d


def _extremes(matvec, dim, m=40, pad_rel=0.02, seed=0, hermitian=True):
    """Padded [E_min, E_max] of a Hermitian operator from complex Lanczos (not
    Hermitian: the real parts of Arnoldi's Ritz values, for centring only)."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    if hermitian:
        dec = lanczos(matvec, v / np.linalg.norm(v), min(m, dim))
        T = (np.diag(dec.alpha.real) + np.diag(np.abs(dec.beta), 1)
             + np.diag(np.abs(dec.beta), -1))
        ritz = np.linalg.eigvalsh(T)
    else:
        dec = ArnoldiBasis(matvec, v, min(m, dim)).get(m)
        ritz = np.sort(np.linalg.eigvals(dec.Hm).real)
    pad = pad_rel * (ritz[-1] - ritz[0]) + 1e-8
    return float(ritz[0] - pad), float(ritz[-1] + pad)


def _dense_bounds(A):
    e = np.linalg.eigvalsh(np.asarray(A))
    return float(e[0]), float(e[-1])


def _couplings(couplings) -> list[Coupling]:
    """``Coupling`` objects from ``(op, f)`` / ``(op, f, name)`` tuples."""
    out = []
    for i, c in enumerate(couplings):
        if isinstance(c, Coupling):
            out.append(c)
            continue
        op, f, *rest = c
        if f is None:
            raise ValueError("a coupling needs a coefficient f(t)")
        out.append(Coupling(op, f, rest[0] if rest else ("mu" if i == 0 else f"mu{i}")))
    return out


@dataclass
class System:
    """``H(t) = H0 + sum_k f_k(t) mu_k`` and a start vector, in every form the
    propagators use.

    Build one with a constructor (:meth:`from_matrices`, :meth:`from_operators`,
    :meth:`from_ci_integrals`, :meth:`chain`, :meth:`n2_cation`,
    :meth:`from_pyscf`, :meth:`spin_chain`) rather than directly.
    ``h0_bounds`` and each coupling's ``bounds`` enclose the spectra; they are
    estimated when not given and are needed by the Chebyshev methods and to
    centre the spectrum.  ``effective(w_0, w_1, ..., w_K)``, when given, is
    ``sum w_k H_k`` (``H_0 = H0``) as one matvec.  ``hermitian=False`` marks
    a non-Hermitian ``H0`` (absorbing potentials): Arnoldi, no renormalizing.
    """

    H0: Callable[[np.ndarray], np.ndarray]
    mu: Callable[[np.ndarray], np.ndarray] | None
    f: Callable[[float], float] | None
    psi0: np.ndarray
    label: str = ""
    h0_bounds: tuple[float, float] | None = None
    mu_bounds: tuple[float, float] | None = None
    # (w_0, ..., w_K) -> v -> (w_0 H0 + sum w_k mu_k) v in one sigma-vector, when
    # that is cheaper than K + 1 products (CI: every w_k mu_k folds into the
    # one-body part; matrices: the sum is formed once).
    effective: Callable[..., Callable] | None = field(default=None, repr=False)
    couplings: list | None = field(default=None, repr=False)
    hermitian: bool = True                                  # H0's
    h0_diagonal: np.ndarray | None = field(default=None, repr=False)
    # A(t) not of the form sum c_k H_k (SampledTerm), sampled per step (§6.4);
    # H0 may then be None.  nodes: Gauss nodes per step (default: by the estimate).
    sampled: list | None = field(default=None, repr=False)
    nodes: int | None = None

    def __post_init__(self):
        v = np.asarray(self.psi0, dtype=np.complex128).ravel()
        self.psi0 = v / np.linalg.norm(v)
        self.dim = v.size
        self.sampled = list(self.sampled) if self.sampled else []
        if self.H0 is None and not self.sampled:
            raise ValueError("a system needs H0 (or a sampled A(t))")
        if self.H0 is None and (self.couplings or self.f is not None):
            raise ValueError("couplings go with an H0 (give H0, e.g. zeros)")
        if self.couplings is not None:
            if self.mu is not None or self.f is not None:
                raise ValueError("give mu and f, or couplings, not both")
            self.couplings = _couplings(self.couplings)
        elif self.f is not None:
            if self.mu is None:
                raise ValueError("a field f(t) needs a coupling operator mu")
            self.couplings = [Coupling(self.mu, self.f, "mu", self.mu_bounds)]
        else:
            self.couplings = []          # a mu without a field is kept, but not a term
        kind = ("time-dependent" if self.sampled else
                "driven" if self.couplings else "field-free")
        self.label = self.label or f"{kind} system, dim {self.dim}"
        if self.h0_bounds is None and self.H0 is not None:
            self.h0_bounds = _extremes(self.H0, self.dim, hermitian=self.hermitian)
        for c in self.couplings:
            if c.bounds is None:
                c.bounds = _extremes(c.op, self.dim, hermitian=c.hermitian)
        if self.couplings:
            first = self.couplings[0]
            self.mu, self.f, self.mu_bounds = first.op, first.f, first.bounds
        elif self.mu is not None and self.mu_bounds is None:
            self.mu_bounds = _extremes(self.mu, self.dim)
        self._ready = True

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        if name in ("f", "mu") and self.__dict__.get("_ready"):
            self._first_field_changed(name)

    def _first_field_changed(self, name):
        """``system.f = ...`` / ``system.mu = ...`` after construction: the
        first coupling follows (created if there was none, dropped for
        ``f = None``)."""
        if name == "mu":
            for key in [k for k in self.__dict__ if k in ("_dense_mu", "_eig_mu",
                                                          "_eigenbasis")]:
                del self.__dict__[key]
            self.effective = None            # a fold built on the old mu would be stale
            self.mu_bounds = None if self.mu is None else _extremes(self.mu, self.dim)
            if self.couplings:
                if self.mu is None:
                    raise ValueError("set system.f = None to remove the field")
                self.couplings[0].op, self.couplings[0].bounds = self.mu, self.mu_bounds
            return
        if self.f is None:
            if len(self.couplings) > 1:
                raise ValueError("several fields: edit system.couplings instead")
            self.couplings = []
        elif self.couplings:
            self.couplings[0].f = self.f
        else:
            if self.mu is None:
                raise ValueError("a field f(t) needs a coupling operator mu")
            self.couplings = [Coupling(self.mu, self.f, "mu", self.mu_bounds)]

    @property
    def driven(self) -> bool:
        return bool(self.couplings) or bool(self.sampled)

    @property
    def K(self) -> int:
        """Terms of ``H(t)``: ``H0``, one per coupling, one per sampled ``A(t)``."""
        return (self.H0 is not None) + len(self.couplings) + len(self.sampled)

    def __repr__(self):
        kind = "driven" if self.driven else "field-free"
        return f"System({self.label or 'unnamed'}, dim={self.dim}, {kind})"

    # constructors ---------------------------------------------------------------

    @classmethod
    def from_matrices(cls, H0, mu=None, f=None, psi0=None, label="", *, couplings=None,
                      hermitian=None):
        """Dense arrays, scipy sparse matrices or LinearOperators (complex allowed).

        ``psi0`` defaults to the ground state of ``H0``.  See :meth:`from_operators`.
        """
        return cls.from_operators(H0, mu, f, psi0, label, couplings=couplings,
                                  hermitian=hermitian)

    @classmethod
    def from_operators(cls, H0, mu=None, f=None, psi0=None, label="", h0_bounds=None,
                       mu_bounds=None, *, couplings=None, hermitian=None, fold=None):
        """Any operators: NumPy arrays, SciPy sparse matrices or ``LinearOperator``s,
        or callables ``v -> H v`` (complex vectors in and out).

        One field: ``mu, f``; several: ``couplings=[(mu_x, f_x), (mu_y, f_y)]``
        (or ``(op, f, name)``).  ``psi0`` defaults to the ground state of ``H0``.

        * Matrices fold automatically: ``sum w_k H_k`` is formed once per
          exponential, then one product per Krylov vector.  Callables fold only
          with ``fold(w_0, ..., w_K) -> matvec``.
        * Hermiticity is checked for matrices (``hermitian`` overrides it for
          ``H0``); callables are taken as Hermitian unless ``hermitian=False``.
        * Bounds: exact for dense matrices up to 4000, else 40 Lanczos steps.
        * A sparse matrix with nothing off its diagonal is declared diagonal:
          a factor of that term alone is applied as phases.
        """
        if couplings is not None and mu is not None:
            raise ValueError("give mu and f, or couplings, not both")
        if f is not None and mu is None:
            raise ValueError("a field f(t) needs a coupling operator mu")
        if couplings is not None:
            entries = _couplings(couplings)
        elif mu is not None and f is not None:
            entries = [Coupling(mu, f, "mu", mu_bounds)]
        else:
            entries = []
        herm0 = _is_hermitian(H0) if hermitian is None else bool(hermitian)
        mats = [H0] + [c.op for c in entries]
        small = lambda A: isinstance(A, np.ndarray) and A.shape[0] <= 4000  # noqa: E731
        if h0_bounds is None and herm0 and small(H0):
            h0_bounds = _dense_bounds(H0)
        for c in entries:
            c.hermitian = c.hermitian and _is_hermitian(c.op)
            if c.bounds is None and c.hermitian and small(c.op):
                c.bounds = _dense_bounds(c.op)
            c.diagonal = _diagonal(c.op)
        if psi0 is None:
            psi0 = _ground_state(H0)
        if mu is not None and f is None:
            mats.append(mu)                 # kept for a field set later (system.f = ...)
        if fold is None and len(mats) > 1 and all(_is_matrix(A) for A in mats):
            # Matrices: sum w_k H_k formed once per exponential, then one
            # product per Krylov vector instead of K + 1.
            def fold(*w):
                M = w[0] * mats[0]
                for wk, A in zip(w[1:], mats[1:]):
                    M = M + wk * A
                return M.__matmul__
        for c in entries:
            c.op = _as_matvec(c.op)
        lone_mu = _as_matvec(mu) if (mu is not None and f is None) else None
        if lone_mu is not None and mu_bounds is None and small(mu):
            mu_bounds = _dense_bounds(mu)
        return cls(_as_matvec(H0), lone_mu, None, psi0, label, h0_bounds,
                   mu_bounds if lone_mu is not None else None, fold,
                   couplings=entries or None, hermitian=herm0, h0_diagonal=_diagonal(H0))

    @classmethod
    def from_function(cls, A, psi0=None, label="", *, H0=None, couplings=None,
                      hermitian=None, bounds=None, nodes=None, name="A"):
        """``H(t) = [H0 + sum_k f_k(t) mu_k] + A(t)`` with ``A`` any function of time
        (docs/design.md, §6.4).

        ``A(t)`` returns a matrix (NumPy array, SciPy sparse) or an operator
        (``LinearOperator``, callable ``v -> A(t) v``); ``A(0)`` decides which.
        It is evaluated at a few Gauss nodes per step and interpolated there, so
        any scheme with an order (CFET, Magnus) and every controller apply;
        splittings and the eigenbasis do not.  ``H0`` and ``couplings`` are the
        separable part, as in :meth:`from_operators`.

        ``psi0`` defaults to the ground state of ``H0 + A(0)`` (matrices only).
        ``hermitian``: checked on ``A(0)`` for a matrix, assumed for an operator;
        ``False`` -> Arnoldi.  ``bounds=(lo, hi)``: an enclosure of the spectrum
        of ``A(t)`` valid for every ``t`` (needed by Chebyshev only).
        ``nodes``: Gauss nodes per step (default: ``p/2``, or ``p/2 + 1`` with a
        truncation estimate made of words).
        """
        A0 = A(0.0)
        matrix = _is_matrix(A0)
        herm = _is_hermitian(A0) if hermitian is None else bool(hermitian)
        box = SampledTerm(A, name, 1.0, herm, None if bounds is None else tuple(bounds),
                          matrix)
        if psi0 is None:
            if not matrix or (H0 is not None and not _is_matrix(H0)):
                raise ValueError("psi0 is needed when A(t) or H0 is not a matrix")
            M = A0 if H0 is None else H0 + A0
            psi0 = _ground_state(M)
        if H0 is not None:
            s = cls.from_operators(H0, psi0=psi0, label=label, couplings=couplings,
                                   hermitian=hermitian)
            s.sampled, s.nodes = [box], nodes
            s.label = label or f"time-dependent system, dim {s.dim}"
            return s
        if couplings is not None:
            raise ValueError("couplings go with an H0 (give H0, e.g. zeros)")
        return cls(None, None, None, psi0, label, sampled=[box], nodes=nodes)

    @classmethod
    def from_ci_integrals(cls, h1, eri, ncas, nelec, psi0, mu1=None, f=None, label="",
                          h0_bounds=None, *, couplings=None):
        """FCI space of ``ncas`` orbitals and ``nelec = (n_alpha, n_beta)`` electrons.

        ``h1``, ``eri`` are the active-space integrals (e.g. ``mc.get_h1eff()``,
        ``ao2mo.restore(1, mc.get_h2eff(), ncas)``), ``mu1`` the one-body
        operator the field couples to (``-<p|z|q>`` for the length gauge);
        several fields: ``couplings=[(mu1_x, f_x), (mu1_y, f_y), ...]`` (or
        ``(mu1, f, name)``), active-space matrices.  Every combination
        ``w_0 H0 + sum w_k mu_k`` is one ``contract_2e``.  The core energy is
        left out: a global phase.
        """
        from pyscf import fci

        from .models.molecules import ci_matvec

        nelec = tuple(nelec)
        H0 = ci_matvec(h1, eri, ncas, nelec)
        if h0_bounds is None:
            h0_bounds = spectral_bounds(H0, np.asarray(psi0).size)
        nb = fci.cistring.num_strings(ncas, nelec[1])

        def one_body(m1):
            def real_mu(x):
                return fci.direct_spin1.contract_1e(
                    m1, np.ascontiguousarray(x).reshape(-1, nb), ncas, nelec).reshape(-1)

            def mu(v):
                if np.iscomplexobj(v):
                    return real_mu(v.real) + 1j * real_mu(v.imag)
                return real_mu(v)

            # Extreme many-body eigenvalues of a one-body operator: sums of the
            # extreme orbital ones, one per electron of each spin.
            w = np.linalg.eigvalsh(m1)
            na, nb_ = nelec
            return mu, (w[:na].sum() + w[:nb_].sum(), w[::-1][:na].sum() + w[::-1][:nb_].sum())

        if couplings is not None:
            if mu1 is not None:
                raise ValueError("give mu1 and f, or couplings, not both")
            terms = [(np.asarray(c[0]), c[1], c[2] if len(c) > 2 else
                      ("mu" if i == 0 else f"mu{i}")) for i, c in enumerate(couplings)]
        elif mu1 is not None and f is not None:
            terms = [(mu1, f, "mu")]
        else:
            terms = []

        folded = [m1 for m1, _, _ in terms] or ([mu1] if mu1 is not None else [])

        def effective(*w):
            h = w[0] * h1
            for wk, m1 in zip(w[1:], folded):
                h = h + wk * m1
            return ci_matvec(h, w[0] * eri, ncas, nelec)

        entries = []
        for m1, fk, name in terms:
            op, bounds = one_body(m1)
            entries.append(Coupling(op, fk, name, bounds))
        lone = mu_bounds = None
        if mu1 is not None and f is None:          # a dipole without a field: kept, no term
            lone, mu_bounds = one_body(mu1)
        return cls(H0, lone, None, psi0, label, tuple(h0_bounds), mu_bounds,
                   effective if folded else None, couplings=entries or None)

    @classmethod
    def chain(cls, dim=128, E0=1.0, omega=4.0, sigma=1.0, t0=2.5, **kw):
        """Disordered tight-binding chain under a Gaussian pulse; starts in its ground state."""
        m = build_driven_model(dim, E0, omega, sigma, t0, **kw)
        return cls.from_matrices(m.H0.real, m.mu.real, m.f, label=m.label)

    @classmethod
    def n2_cation(cls, basis="sto-3g", ncas=None, pulse="uv", R=2.4):
        """N2+ after sudden ionization (the charge-migration problem).

        ``ncas=None``: every orbital above the 1s core (STO-3G: 3920
        determinants); ``ncas=7``: 735.  ``pulse`` is ``"uv"``, ``"ir"``, a dict
        of :func:`gaussian_pulse` arguments, any callable ``f(t)``, or ``None``.
        Times are in atomic units; the pulses are centred at 5 fs (``5 * FS``).
        """
        from .models.molecules import build_n2_cation

        c = build_n2_cation(R, basis, ncas)
        if isinstance(pulse, str):
            pulse = N2_PULSES[pulse]
        if isinstance(pulse, dict):
            pulse = gaussian_pulse(**pulse)
        return cls.from_ci_integrals(c.h1, c.eri, c.ncas, c.nelec, c.psi0, c.mu, pulse,
                                     c.label + ("" if ncas is None else f" CAS{ncas}"))

    @classmethod
    def from_pyscf(cls, mol, f=None, ncas=None, ncore=0, axis="z", label=None, *,
                   couplings=None):
        """Any closed-shell molecule: RHF, active space, FCI ground state as psi0.

        ``ncas=None`` keeps every orbital above ``ncore``.  The field couples
        to the electronic dipole along ``axis``; the nuclear part only adds a
        global phase.  The neutral ground state is the start: add a pulse
        ``f`` to excite it.

            mol = pyscf.gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
            s = ka.System.from_pyscf(mol, f=ka.gaussian_pulse(0.03, 0.94, 40, 160))

        Several fields: ``couplings=[(op, f_k), ...]`` with ``op`` an axis
        (``"x"``), a polarization vector (``(1, 1, 0)``, normalized here) or an
        AO-basis one-body matrix (:func:`~krylov_adaptive.dipole`).  Entries
        that share the same ``f`` object are summed into one term: K counts
        independent functions of time (§6).
        """
        from pyscf import ao2mo, fci, mcscf, scf

        mf = scf.RHF(mol).run(conv_tol=1e-12, verbose=0)
        ncas = mf.mo_coeff.shape[1] - ncore if ncas is None else ncas
        nel = mol.nelectron - 2 * ncore
        nelec = (nel - nel // 2, nel // 2)
        mc = mcscf.CASCI(mf, ncas, nel)
        mc.ncore = ncore
        h1, _ = mc.get_h1eff()
        eri = ao2mo.restore(1, mc.get_h2eff(), ncas)
        C = mf.mo_coeff[:, ncore:ncore + ncas]
        solver = fci.direct_spin1.FCI()
        solver.conv_tol = 1e-12
        _, c0 = solver.kernel(h1, eri, ncas, nelec)
        name = label or f"{mol.atom if isinstance(mol.atom, str) else 'molecule'} " \
                        f"{mol.basis if isinstance(mol.basis, str) else ''}".strip()
        if couplings is not None:
            if f is not None:
                raise ValueError("give f (with axis), or couplings, not both")
            from .models.molecules import dipole
            grouped: list = []                     # [(f, AO matrix, name)]
            for i, (op, fk, *rest) in enumerate(couplings):
                A = dipole(mol, op) if isinstance(op, str) or np.ndim(op) == 1 else op
                for g in grouped:
                    if g[0] is fk:
                        g[1] = g[1] + A
                        break
                else:
                    grouped.append([fk, np.asarray(A, dtype=float),
                                    rest[0] if rest else (op if isinstance(op, str)
                                                          else f"mu{i}")])
            act = []
            for fk, A, nm in grouped:
                m1 = C.T @ A @ C
                act.append(((m1 + m1.T) / 2, fk, nm))
            return cls.from_ci_integrals(h1, eri, ncas, nelec, np.asarray(c0).ravel(),
                                         label=name, couplings=act)
        r = mol.intor("int1e_r")["xyz".index(axis)]
        mu1 = -(C.T @ r @ C)
        return cls.from_ci_integrals(h1, eri, ncas, nelec, np.asarray(c0).ravel(),
                                     (mu1 + mu1.T) / 2, f, name)

    @classmethod
    def spin_chain(cls, n=8, model="ising", f=None, drive="x", psi0="up", periodic=False,
                   label=None, **params):
        """A spin-1/2 chain of ``n`` sites (:mod:`~krylov_adaptive.models.spin`),
        sparse, driven by ``f(t) sum_i sigma^drive_i``.

        ``model``: ``"ising"`` (``J sum zz + h sum x + g sum z``; with ``h = g
        = 0``, the default, ``H0`` is diagonal), ``"xxz"`` (``J sum (xx + yy
        + delta zz)``), ``"heisenberg"`` (``delta = 1``); ``dm=D`` adds the
        Dzyaloshinskii-Moriya term ``D sum (x_i y_j - y_i x_j)``, which makes
        ``H0`` complex.  ``drive``: ``"x"``, ``"y"`` (a complex ``mu``), ``"z"``
        or a sparse matrix; several fields: ``f=[(drive, f_k), ...]``.
        ``psi0``: ``"up"``, ``"neel"``, ``"ground"`` or a vector.
        """
        from .models import spin

        H0 = spin.hamiltonian(n, model, periodic=periodic, **params)
        fields = f if isinstance(f, (list, tuple)) else ([] if f is None else [(drive, f)])
        couplings = [(spin.field(n, d) if isinstance(d, str) else d, fk,
                      f"sigma_{d}" if isinstance(d, str) else f"mu{i}")
                     for i, (d, fk) in enumerate(fields)]
        v0 = None if isinstance(psi0, str) and psi0 == "ground" else (
            spin.product_state(n, psi0) if isinstance(psi0, str) else psi0)
        return cls.from_operators(H0, psi0=v0, couplings=couplings or None,
                                  label=label or f"{model} chain n={n}")

    def _operator(self, which):
        """``(key, matvec, hermitian)`` of ``"H0"``, ``"mu"`` (the first coupling),
        a coupling's index (0 = the first) or name."""
        if which == "H0":
            if self.H0 is None:
                raise ValueError("this system has no H0 (only a sampled A(t))")
            return "H0", self.H0, self.hermitian
        if which == "mu":
            if self.couplings:
                which = 0
            elif self.mu is None:
                raise ValueError("this system has no mu")
            else:
                return "mu", self.mu, True
        if isinstance(which, str):
            names = [c.name for c in self.couplings]
            if which not in names:
                raise ValueError(f"no coupling {which!r}; one of {', '.join(names)}")
            which = names.index(which)
        c = self.couplings[which]
        return ("mu" if which == 0 else f"mu{which}"), c.op, c.hermitian

    def dense(self, which="H0", limit: int = 4000) -> np.ndarray:
        """``H0``, ``mu`` or a coupling (index or name) as a dense matrix
        (small systems: ``dim <= limit``)."""
        if self.dim > limit:
            raise ValueError(f"dim {self.dim} is too large for a dense matrix (limit {limit})")
        name, op, hermitian = self._operator(which)
        key = f"_dense_{name}"
        if not hasattr(self, key):
            M = np.column_stack([op(e) for e in np.eye(self.dim, dtype=np.complex128)])
            if hermitian:
                M = (M + M.conj().T) / 2
            if np.abs(M.imag).max() <= 1e-14 * max(np.abs(M.real).max(), 1.0):
                M = np.ascontiguousarray(M.real)        # real symmetric: half the memory
            setattr(self, key, M)
        return getattr(self, key)

    def eigenstates(self, which="H0", limit: int = 4000):
        """Eigenvalues and eigenvectors of ``H0`` (or a coupling), ascending
        (dense: ``dim <= limit``)."""
        name, _, hermitian = self._operator(which)
        if not hermitian:
            raise ValueError(f"{name} is not Hermitian")
        key = f"_eig_{name}"
        if not hasattr(self, key):
            setattr(self, key, np.linalg.eigh(self.dense(which, limit)))
        return getattr(self, key)

    # the forms the propagators take ----------------------------------------------

    def hamiltonian(self, centre: bool = True, weights=None) -> Hamiltonian:
        """``H0`` and the couplings as counted terms, centred on the spectrum of
        ``H0`` unless ``centre=False``.

        Cost weights: 1 for ``H0``, 0 for the couplings (products of ``H0``);
        ``weights="measured"`` times one product of each instead (§5).
        Spectral bounds of a combination by Weyl: the sum of the terms' ranges.
        Dense matrices (for ``Dense``) from :meth:`dense`, when ``dim <= 4000``.
        """
        small = self.dim <= 4000
        if self.H0 is None:
            terms, ranges, shift = [], [], 0.0
        else:
            shift = 0.5 * (self.h0_bounds[0] + self.h0_bounds[1]) if centre else 0.0
            terms = [Term(self.H0, None, "H0", 1.0, hermitian=self.hermitian,
                          dense=(lambda: self.dense("H0")) if small else None,
                          eigh=(lambda: self.eigenstates("H0")) if small and self.hermitian
                          else None, diagonal=self.h0_diagonal)]
            ranges = [self.h0_bounds]
        for i, c in enumerate(self.couplings):
            terms.append(Term(c.op, c.f, c.name, 0.0, hermitian=c.hermitian,
                              dense=(lambda i=i: self.dense(i)) if small else None,
                              eigh=(lambda i=i: self.eigenstates(i)) if small and c.hermitian
                              else None, diagonal=c.diagonal))
            ranges.append(c.bounds)

        def weyl(*w):
            lo = hi = 0.0
            for wk, (l, h) in zip(w, ranges):
                x = sorted((wk * l, wk * h))
                lo, hi = lo + x[0], hi + x[1]
            return lo, hi
        if self.sampled:
            carrier = "H0" if self.H0 is not None else 0
            if self.H0 is None and centre:
                box = self.sampled[0]
                lo, hi = box.bounds if box.bounds is not None else _extremes(
                    _as_matvec(box.at(0.0)), self.dim, hermitian=box.hermitian)
                shift = 0.5 * (lo + hi)
            H = SampledHamiltonian(terms, self.sampled, shift, self.label,
                                   fold=self.effective if terms else None,
                                   bounds=weyl if terms else None, nodes=self.nodes,
                                   carrier=carrier)
        else:
            H = Hamiltonian(terms, shift, self.label, fold=self.effective, bounds=weyl)
        if weights == "measured":
            H.measure_weights(self.psi0)
        elif weights is not None:
            raise ValueError(f"weights={weights!r}: None or 'measured'")
        return H


def _ground_state(H0):
    if isinstance(H0, np.ndarray) and H0.shape[0] <= 4000:
        return np.linalg.eigh(H0)[1][:, 0]
    from scipy.sparse.linalg import aslinearoperator, eigsh
    return eigsh(aslinearoperator(H0), k=1, which="SA")[1][:, 0]
