"""Run a method on a system by name, and compare methods (docs/design.md, §3, §8).

    import krylov_adaptive as ka

    sys = ka.System.chain(dim=64)                    # or from_matrices, n2_cation, ...
    res = ka.propagate(sys, 5.0, "cf6_nw", tol=1e-8)
    print(res)                                       # cost, steps, rejections
    cmp = ka.compare(sys, 5.0, ["cf6_nw", "cf6_sd"], tols=[1e-6, 1e-7, 1e-8])
    print(cmp)                                       # runs and cost at equal error
    cmp.plot()

A method name is a recipe of :mod:`.registry` (``methods()`` lists them).  Any
other combination runs with ``scheme=``, ``exponential=`` and ``controller=``::

    ka.propagate(sys, 5.0, scheme=ka.CFET("cf6"), exponential=ka.Krylov(30),
                 controller=ka.StepDoubling(), tol=1e-8)

Time-independent H (``f=None``): ``chebyshev`` (default), ``eig``, ``nw``,
``phipm``, ``sil``; ``times=[...]`` gives the state at each output time
(``Result.states``) and ``factor=-1`` propagates in imaginary time.
``weights="measured"`` prices each term by a timed product instead of
counting products of ``H0`` (docs/design.md, §5); ``cost`` is then a float.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import pathlib
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .fieldfree import MatvecCounter, asil
from .models.representations import warn_if_truncated
from .registry import DESCRIPTIONS, FIELD_FREE, plan
from .system import System

__all__ = ["Comparison", "Result", "compare", "convergence_in_M", "methods", "populations",
           "propagate", "reference_state"]


def methods() -> dict[str, str]:
    """Every method name :func:`propagate` accepts, with what it is."""
    return dict(DESCRIPTIONS)


@dataclass
class Result:
    """One run.  ``cost`` is in sigma-vectors (products ``H0 v``; trotter: steps)."""

    method: str
    tol: float
    t_final: float
    state: np.ndarray = field(repr=False)
    cost: float                            # int when products are counted
    steps: int
    rejections: int
    wall: float
    taus: np.ndarray = field(repr=False)
    ms: np.ndarray | None = field(default=None, repr=False)   # Krylov dim per step
    error: float | None = None             # ||state - reference||, if one was given
    trajectory: object = field(default=None, repr=False)      # the propagator's own record
    states: list | None = field(default=None, repr=False)     # at times=, if asked for
    diagnostics: dict | None = None        # EigenBasis(M): truncation of the basis (§6.2)

    def __str__(self):
        err = "" if self.error is None else f", error {self.error:.2e}"
        m = "" if self.ms is None or not len(self.ms) else f", <m> {np.mean(self.ms):.1f}"
        d = self.diagnostics
        basis = ("" if d is None or d["M"] >= d["N"]
                 else f", M {d['M']}: basis bound {d['bound']:.1e}")
        unit = "dense" if self.diagnostics is not None or self.method == "split4_dense" else "H0v"
        cost = self.cost if isinstance(self.cost, int) else f"{self.cost:.0f}"
        return (f"{self.method} tol {self.tol:.0e}: cost {cost} {unit}, {self.steps} steps, "
                f"{self.rejections} rejected{m}{err}{basis}  ({self.wall:.1f} s)")

    def row(self) -> dict:
        """The scalar fields, for tables and JSON."""
        return dict(method=self.method, tol=self.tol, cost=self.cost, steps=self.steps,
                    rejections=self.rejections, error=self.error, wall=self.wall,
                    tau_median=float(np.median(self.taus)) if len(self.taus) else None,
                    m_mean=None if self.ms is None else float(np.mean(self.ms)),
                    basis_bound=None if self.diagnostics is None else self.diagnostics["bound"])


def propagate(system: System, t_final: float, method: str | None = None,
              tol: float = 1e-8, *, reference: np.ndarray | None = None,
              scheme=None, exponential=None, controller=None, basis=None,
              **options) -> Result:
    """Propagate ``system.psi0`` from 0 to ``t_final`` (atomic units).

    ``method``: a name of :func:`methods` (default ``cf6_nw`` for a driven
    system, ``chebyshev`` for a time-independent one), or ``None`` with
    ``scheme``, ``exponential`` and ``controller`` given.  ``tol`` is the
    global tolerance on the final state (for the step-doubling methods their
    ``eps``; for trotter the step).  With ``reference`` the actual error is
    measured.  ``options`` go to the method (``observe=``, ``times=``,
    ``factor=``, and those listed by :func:`methods`).

    ``fixed_dimension=m``: every Krylov exponential uses exactly ``m`` vectors
    (at most the dimension of ``H``, where it is exact); the controller then
    chooses ``tau`` only.  ``fixed_time_step=dt``: steps of ``dt`` (rounded so
    that ``t_final`` is hit), each exponential grown to its share of ``tol dt /
    t_final``.  Both: nothing adaptive, ``tol`` plays no part.  ``basis``
    (:class:`~krylov_adaptive.models.representations.EigenBasis`) runs the
    given pieces in that representation; the cost is then in dense products
    and ``Result.diagnostics`` reports the truncation of the basis.
    """
    custom = scheme is not None or exponential is not None or controller is not None
    if custom and method is not None:
        raise ValueError("give a method name or scheme/exponential/controller, not both")
    if basis is not None and not custom:
        raise ValueError("basis= goes with scheme/exponential/controller; the *_eig methods "
                         "take M= instead")
    if method is None and not custom:
        method = "cf6_nw" if system.driven else "chebyshev"
    if method is not None and method not in DESCRIPTIONS:
        raise ValueError(f"unknown method {method!r}; one of {', '.join(DESCRIPTIONS)}")
    if method is not None and method != "dop853" and system.driven == (method in FIELD_FREE):
        need = "a time-independent" if method in FIELD_FREE else "a driven"
        raise ValueError(f"{method} needs {need} system; {system} is not")
    psi0, opts = system.psi0, dict(options)
    weights = opts.pop("weights", None)
    fixed_m = opts.pop("fixed_dimension", None)
    fixed_dt = opts.pop("fixed_time_step", None)
    if (fixed_m is not None or fixed_dt is not None) and (
            custom or method in ("dop853", "nw", "phipm_adaptive", "phipm", "sil")):
        raise ValueError("fixed_dimension= and fixed_time_step= are for the method names "
                         "(not dop853, nw, phipm, sil); with custom pieces use "
                         "Krylov(m_max=), NW(m=, m_min=) or Fixed(dt)")
    if weights is not None and method in ("dop853", "nw", "phipm_adaptive", "phipm", "sil"):
        raise ValueError(f"weights= is for the compositions, not {method}")
    t0 = time.perf_counter()
    ms = states = out = diagnostics = leak = None

    if method == "dop853":
        from scipy.integrate import solve_ivp
        fields = [(c.f, c.op) for c in system.couplings]
        boxes = [b.at for b in system.sampled]
        if system.H0 is not None:
            H0 = MatvecCounter(system.H0)
        else:                       # products of A(t) are the cost
            from .sampled import _matvec
            H0 = MatvecCounter(lambda y: 0.0)
            first = boxes.pop(0)
            boxes.insert(0, lambda t, first=first: _counted_at(H0, _matvec(first(t))))
        if len(fields) == 1 and not boxes:
            (f, mu), = fields
            rhs = lambda t, y: -1j * (H0(y) + f(t) * mu(y))         # noqa: E731
        elif fields or boxes:
            from .sampled import _matvec

            def rhs(t, y):
                out_ = H0(y) if system.H0 is not None else 0.0
                for fk, op in fields:
                    out_ = out_ + fk(t) * op(y)
                for at in boxes:
                    out_ = out_ + _matvec(at(t))(y)
                return -1j * out_
        else:
            rhs = lambda t, y: -1j * H0(y)                          # noqa: E731
        tr = solve_ivp(rhs, (0.0, t_final), psi0, method="DOP853", rtol=tol, atol=tol,
                       **opts)
        if not tr.success:
            raise RuntimeError(f"DOP853 failed: {tr.message}")
        state, cost, rej = tr.y[:, -1], H0.count, 0
        taus = np.diff(tr.t)
        tr = None
    elif method in ("nw", "phipm_adaptive", "phipm", "sil"):
        if "times" in opts:
            raise ValueError(f"times= is supported by chebyshev and eig, not {method}")
        H0 = MatvecCounter(system.H0)
        if method == "nw":
            opts.setdefault("m_max", 60)
        key = "eps" if method == "sil" else "tol"
        tr = asil(H0, psi0, t_final, method="phipm_adaptive" if method == "nw" else method,
                  **{key: tol}, **opts)
        state, cost, rej = tr.states[-1], H0.count, tr.rejections
        taus = np.array([s[0] for s in tr.steps])
        ms = np.array([s[1] for s in tr.steps])
        tr = tr._replace(states=[])
    else:
        observe = opts.pop("observe", None)
        if custom:
            if None in (scheme, exponential, controller):
                raise ValueError("give scheme, exponential and controller together")
            if opts:
                raise TypeError(f"unknown options {', '.join(opts)} (configure the pieces)")
            sizes, unit, centre, leak_every = None, "products", True, 1
            if basis is not None:
                unit = "dense"
        else:
            p = plan(method, tol, opts)
            scheme, exponential, controller = p.scheme, p.exponential, p.controller
            sizes, unit, centre, basis, leak_every = p.sizes, p.cost, p.centre, p.basis, \
                p.leak_every
        if basis is not None:
            rep = basis.build(system)
            H, out = rep.H, rep.out
            psi0 = rep.into(psi0)
            if weights == "measured":
                H.measure_weights(psi0)
            elif weights is not None:
                raise ValueError(f"weights={weights!r}: None or 'measured'")
            leak, summary = rep.monitor(psi0, leak_every)
        else:
            H = system.hamiltonian(centre=centre, weights=weights)
        if method == "magnus4_nw" and scheme.why_not(H) is not None:
            # The same Magnus 4, with its commutator as words (= magnus4w_nw), when
            # H is not H0 + f(t) mu: several fields, a sampled A(t), non-Hermitian.
            from .schemes import Magnus
            scheme = Magnus(4, degree=scheme.degree)
        if fixed_m is not None or fixed_dt is not None:
            controller = _pin(method, H, scheme, exponential, controller, fixed_m, fixed_dt,
                              tol, t_final, psi0.size)
        if out is not None and observe is not None:
            seen = observe
            observe = lambda t, x: seen(t, out(x))           # noqa: E731
        if out is not None and leak is not None:
            user = observe

            def observe(t, x):
                leak(t, x)
                if user is not None:
                    user(t, x)
        tr = controller.run(H, psi0, t_final, scheme, exponential, tol, observe=observe)
        if out is not None:
            tr.state = out(tr.state)
            tr.states = [out(x) for x in tr.states]
            if unit != "steps":
                diagnostics = summary()
                warn_if_truncated(diagnostics, tol)
        state, rej = tr.state, tr.rejections
        taus = np.array([s.tau for s in tr.steps])
        cost = (len(taus) if unit == "steps"
                else tr.cost + H.dense_products if unit == "dense" else tr.cost)
        if sizes is not None:
            ms = np.array([getattr(s, sizes) for s in tr.steps])
        states = tr.states or None

    error = None if reference is None else float(np.linalg.norm(state - reference))
    cost = int(cost) if float(cost).is_integer() else float(cost)
    return Result(method or "custom", tol, t_final, state, cost, len(taus), int(rej),
                  time.perf_counter() - t0, taus, ms, error, tr, states, diagnostics)


def _counted_at(counter, op):
    """``op`` with each product added to ``counter`` (dop853 on a sampled A(t))."""
    def g(y):
        counter.count += 1
        return op(y)
    return g


def _pin(method, H, scheme, exponential, controller, m, dt, tol, t_final, dim):
    """``fixed_dimension=m`` and ``fixed_time_step=dt`` applied to a method's pieces;
    returns the controller to run (``Fixed(dt)`` when ``dt`` is given)."""
    from .controllers import NW, Fixed, StepDoubling
    from .exponentials import Krylov
    if m is not None:
        if not isinstance(exponential, Krylov):
            raise ValueError(f"{method} has no Krylov dimension to fix "
                             f"(its exponential is {exponential!r})")
        if int(m) != m or m < 2:
            raise ValueError("fixed_dimension must be an integer >= 2")
        m = int(m)
        if m > dim:
            import warnings
            warnings.warn(f"fixed_dimension={m} is above the dimension of H ({dim}): "
                          f"using {dim}, where the Krylov exponential is exact", stacklevel=3)
            m = dim
        exponential.m_max = m
        if isinstance(controller, NW):
            controller.m = controller.m_min = m
        elif isinstance(controller, StepDoubling):
            controller.m_init = m
    if dt is None:
        return controller
    if dt <= 0:
        raise ValueError("fixed_time_step must be positive")
    scheme.check(H)
    m_init = m if m is not None else getattr(controller, "m_init", 2)
    # Each factor gets its share of the step's budget tol dt / t_final (unless m is
    # fixed too: then the exponentials take exactly m vectors and tol plays no part).
    tol_each = tol * dt / t_final / max(scheme.n_exp, 1)
    return Fixed(dt, tol_each=tol_each, m_init=m_init)


def convergence_in_M(system: System, t_final: float, Ms: Sequence[int],
                     method: str = "split4_eig", tol: float = 1e-6, *,
                     reference: np.ndarray | None = None, **options) -> list[dict]:
    """The third diagnostic of a truncated eigenbasis (docs/design.md, §6.2):
    the same run for each ``M``, and how much the final state moves to the next.

    One row per ``M`` (ascending): ``cost``, ``steps``, ``bound`` (the
    rigorous bound of the basis truncation), ``error`` (with ``reference``) and
    ``change`` = ``||psi_M - psi_M'||`` with ``M'`` the next ``M`` of the list.
    The bound warnings of the single runs are silenced: the rows carry them.
    """
    import warnings
    rows, last = [], None
    for M in sorted(Ms):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = propagate(system, t_final, method, tol, M=M, reference=reference, **options)
        if last is not None:
            rows[-1]["change"] = float(np.linalg.norm(r.state - last))
        rows.append(dict(M=r.diagnostics["M"], cost=r.cost, steps=r.steps,
                         bound=r.diagnostics["bound"], error=r.error, change=None,
                         wall=r.wall))
        last = r.state
    return rows


def populations(system: System, psi: np.ndarray) -> np.ndarray:
    """``|<k|psi>|^2`` over the eigenstates ``k`` of ``H0`` (small systems)."""
    return np.abs(system.eigenstates("H0")[1].conj().T @ psi) ** 2


def reference_state(system: System, t_final: float, tol: float = 1e-10,
                    method: str | None = None, check: bool = False,
                    verbose: bool = True) -> np.ndarray:
    """A converged ``psi(t_final)`` to measure errors against.

    Driven: CF8 with Chebyshev exponentials at ``tol`` (cheap and tight; a
    sampled ``A(t)``, which has no bounds in general: CF8 with Krylov and step
    doubling); field-free: global Chebyshev.  ``check=True`` also runs DOP853 at 1e-13
    and reports the difference -- slow beyond a few thousand states.
    """
    if method is None:
        # A sampled A(t) has no spectral bounds in general: step doubling with Krylov.
        method = ("chebyshev" if not system.driven else
                  "cf8_sd" if system.sampled else "cf8_cheb")
    r = propagate(system, t_final, method, tol)
    msg = f"reference: {method} tol {tol:g}, cost {r.cost} H0v ({r.wall:.0f} s)"
    if check:
        d = propagate(system, t_final, "dop853", 1e-13)
        msg += f"; DOP853 differs by {np.linalg.norm(d.state - r.state):.1e} ({d.wall:.0f} s)"
    if verbose:
        print(msg, flush=True)
    return r.state


# --- comparing -----------------------------------------------------------------

def _interp_cost(rows, target):
    """Cost at final error ``target``, log-log between the two runs around it."""
    pts = sorted(((r["error"], r["cost"]) for r in rows if r["error"]), reverse=True)
    for (e1, c1), (e2, c2) in zip(pts, pts[1:]):
        if e2 <= target <= e1 and e1 > e2:
            w = np.log(e1 / target) / np.log(e1 / e2)
            return float(np.exp(np.log(c1) + w * np.log(c2 / c1)))
    return None


@dataclass
class Comparison:
    """Every run of :func:`compare`; ``print`` it for the tables."""

    label: str
    t_final: float
    runs: list[Result]
    failed: list[dict] = field(default_factory=list)

    @property
    def methods(self) -> list[str]:
        return list(dict.fromkeys(r.method for r in self.runs))

    def cost_at(self, error: float) -> dict[str, float | None]:
        """Cost of each method at final error ``error`` (None outside its range)."""
        return {m: _interp_cost([r.row() for r in self.runs if r.method == m], error)
                for m in self.methods}

    def _targets(self):
        errs = [r.error for r in self.runs if r.error]
        if not errs:
            return []
        lo, hi = np.ceil(np.log10(min(errs))), np.floor(np.log10(max(errs)))
        return [10.0 ** k for k in np.arange(hi, lo - 1, -1)]

    def table(self, targets: Sequence[float] | None = None) -> str:
        lines = [f"{self.label}, t_final = {self.t_final:g} a.u.", ""]
        w = max([len(m) for m in self.methods] + [6])
        lines.append(f"  {'method':{w}s}   tol    cost   steps  rej    error     <m>")
        for r in sorted(self.runs, key=lambda r: (self.methods.index(r.method), -r.tol)):
            m = "   -" if r.ms is None else f"{np.mean(r.ms):5.1f}"
            e = "     -   " if r.error is None else f"{r.error:9.2e}"
            lines.append(f"  {r.method:{w}s} {r.tol:6.0e} {r.cost:7.0f} {r.steps:6d} "
                         f"{r.rejections:4d}  {e}  {m}")
        for f in self.failed:
            lines.append(f"  {f['method']:{w}s} {f['tol']:6.0e}  FAILED: {f['failed']}")
        targets = self._targets() if targets is None else targets
        if targets:
            lines += ["", "  cost at equal final error (log-log interpolation):",
                      f"  {'':{w}s}" + "".join(f"{t:>10.0e}" for t in targets)]
            costs = [self.cost_at(t) for t in targets]
            for m in self.methods:
                lines.append(f"  {m:{w}s}" + "".join(
                    f"{c[m]:10.0f}" if c[m] else f"{'-':>10s}" for c in costs))
        return "\n".join(lines)

    def __str__(self):
        return self.table()

    def plot(self, ax=None):
        """Final error against cost, one curve per method."""
        import matplotlib.pyplot as plt
        ax = ax or plt.subplots(figsize=(6, 4.2))[1]
        for m in self.methods:
            rs = sorted((r for r in self.runs if r.method == m and r.error), key=lambda r: r.cost)
            ax.loglog([r.cost for r in rs], [r.error for r in rs], "o-", ms=4, label=m)
        ax.set_xlabel("cost (products H0 v)")
        ax.set_ylabel("final error")
        ax.set_title(self.label, fontsize=10)
        ax.legend(fontsize=8, frameon=False)
        return ax

    def save(self, path):
        """Scalars only (no states), as JSON."""
        pathlib.Path(path).write_text(json.dumps(dict(
            label=self.label, t_final=self.t_final, runs=[r.row() for r in self.runs],
            failed=self.failed), indent=1))


_JOB = {}


def _single_threaded():
    """In a forked worker: OpenMP (PySCF's contract_2e) deadlocks in a child of a
    process that already ran a parallel region, unless the child stays on one
    thread.  The workers are the parallelism anyway."""
    try:
        from pyscf import lib
        lib.num_threads(1)
    except ImportError:
        pass


def _run_one(task):
    method, tol = task
    try:
        r = propagate(_JOB["system"], _JOB["t_final"], method, tol,
                      reference=_JOB["reference"], **_JOB["options"].get(method, {}))
        r.trajectory = None if _JOB["light"] else r.trajectory
        return r
    except Exception as exc:              # one failure must not stop the rest
        return dict(method=method, tol=tol, failed=f"{type(exc).__name__}: {exc}")


def compare(system: System, t_final: float,
            methods: Sequence[str] = ("cf6_nw", "cf6_sd", "magnus4_nw", "cf4_sd"),
            tols: Sequence[float] = (1e-5, 1e-6, 1e-7, 1e-8, 1e-9), *,
            reference: np.ndarray | None = None, options: dict | None = None,
            workers: int = 1, verbose: bool = True, keep_trajectories: bool = False
            ) -> Comparison:
    """Run every method at every tolerance and measure the final errors.

    ``reference`` defaults to :func:`reference_state`.  ``options`` maps a
    method name to its keyword arguments, e.g. ``{"cf6_nw": {"every": 10}}``.
    ``workers > 1`` runs in parallel processes (Linux/macOS fork); set
    ``OMP_NUM_THREADS=1`` before importing numpy so they do not fight over cores.
    """
    if reference is None:
        reference = reference_state(system, t_final, verbose=verbose)
    _JOB.update(system=system, t_final=t_final, reference=reference,
                options=options or {}, light=not keep_trajectories)
    tasks = [(m, t) for m in methods for t in tols]
    out = []
    if workers > 1:
        with mp.get_context("fork").Pool(workers, initializer=_single_threaded) as pool:
            for r in pool.imap_unordered(_run_one, tasks):
                out.append(r)
                if verbose:
                    print(f"  {r}" if isinstance(r, Result) else f"  FAILED {r}", flush=True)
    else:
        for task in tasks:
            r = _run_one(task)
            out.append(r)
            if verbose:
                print(f"  {r}" if isinstance(r, Result) else f"  FAILED {r}", flush=True)
    runs = [r for r in out if isinstance(r, Result)]
    failed = [r for r in out if not isinstance(r, Result)]
    order = {m: i for i, m in enumerate(methods)}
    runs.sort(key=lambda r: (order[r.method], -r.tol))
    return Comparison(system.label, t_final, runs, failed)
