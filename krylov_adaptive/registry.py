"""Method names -> (scheme, exponential, controller) (docs/design.md, §8).

Each name is a recipe: :func:`plan` returns the Hamiltonian the method runs
on and the three levels, built from the user's options.  :mod:`.run` runs it.
A few methods are not compositions -- ``dop853`` (scipy) and the field-free
TD-ASCI comparison (``sil``, ``phipm``, ``phipm_adaptive`` = ``nw``, through
:func:`~krylov_adaptive.fieldfree.asil`) -- and are run directly by :mod:`.run`.
"""

from dataclasses import dataclass

from .controllers import NW, Fixed, Single, StepDoubling
from .controllers.truncation import Doubling
from .exponentials import Chebyshev, Dense, Krylov
from .models.representations import EigenBasis
from .schemes import CFET, Exact, Magnus, MagnusConjugated, Splitting

__all__ = ["DESCRIPTIONS", "DRIVEN", "FIELD_FREE", "Plan", "plan"]

DESCRIPTIONS = {
    "cf4_nw": "CFET order 4 (2 exponentials), (tau, m) by Eq. 24. "
              "Options: every=4, m_max=60, m=8, magnus_share=0.5, krylov_profile=True, "
              "truncation=BCH() (or Doubling(), or None)",
    "cf6_nw": "CFET order 6 (5 exponentials), (tau, m) by Eq. 24. Options as cf4_nw, every=20",
    "cf8_nw": "CFET order 8 (11 exponentials), (tau, m) by Eq. 24. Options as cf4_nw, every=10",
    "magnus4_nw": "Magnus order 4, one exponential conjugated by exp(mu), (tau, m) by Eq. 24; "
                  "when H is not H0 + f(t) mu (several fields, a sampled A(t), non-Hermitian) "
                  "the same Magnus 4 with its commutator as words (as magnus4w_nw). "
                  "Options: every=4, m_max=60",
    "magnus4w_nw": "Magnus order 4 with its commutator, Krylov on the whole Omega "
                   "(2 products H0 per Krylov vector), (tau, m) by Eq. 24. Options: every=4, m_max=60",
    "magnus6_nw": "Magnus order 6 with its commutators, Krylov on the whole Omega "
                  "(13 products H0 per Krylov vector), (tau, m) by Eq. 24. Options: every=4, "
                  "m_max=60, precompute=False (dense models: each word's matrix formed once, "
                  "then one product per Krylov vector; also for magnus4w_nw)",
    "cf4_sd": "CFET order 4, tau by step doubling, m by the residual. Options: m_max=60, dt0",
    "cf6_sd": "CFET order 6, tau by step doubling, m by the residual. Options: m_max=60, dt0",
    "cf8_sd": "CFET order 8, tau by step doubling, m by the residual. Options: m_max=60, dt0",
    "cf8_cheb": "CFET order 8 with Chebyshev exponentials, tau by step doubling. Options: dt0",
    "dop853": "scipy DOP853, rtol = atol = tol. Independent of everything else here",
    "trotter1": "Lie-Trotter, exp(-i dt f(t) mu) exp(-i dt H0), FIXED step: tol is dt here. "
                "In the eigenbasis of H0 (dense, dim <= 4000): two dense products per step; "
                "cost counts steps, not H0v",
    "trotter2": "Strang splitting, field at the midpoint, FIXED step: tol is dt here. "
                "Same caveats as trotter1",
    "split4_eig": "Yoshida 4 splitting in the eigenbasis of H0 (all of it, or the M lowest "
                  "states: M=): H0 factors are phases, mu factors two dense M x M products "
                  "(3 per step); tau by NW with the Doubling estimate (every=4). Options: M=None, "
                  "control='nw' (or 'sd': step doubling, dt0). Reports the basis truncation "
                  "(Result.diagnostics); cost in dense M x M products",
    "split6_eig": "Yoshida 6 (7 stages) in the eigenbasis of H0: 7 mu factors per step. "
                  "Options as split4_eig",
    "cf6_eig": "CFET order 6 in the eigenbasis of H0 (M=): Krylov on the M x M matrix, "
               "(tau, m) by Eq. 24. Options: M=None and those of cf6_nw; cost in dense products",
    "split4_dense": "Yoshida 4 splitting in the original basis, every term diagonalized once "
                    "(dim <= 4000; two dense products per factor); tau as split4_eig. "
                    "Options: control='nw' or 'sd'; cost in dense products",
    "chebyshev": "time-independent H (default): one Chebyshev expansion to tol over the whole "
                 "interval, restarted at each of times=; factor=-1 for imaginary time",
    "eig": "time-independent H, small systems: diagonalize H once, then exp(-i t E) at "
           "every one of times= with no products; factor=-1 for imaginary time",
    "nw": "time-independent H: phipm with tau and m adaptive (Niesen-Wright Alg. 3), "
          "same as phipm_adaptive. Options: m_max=60",
    "phipm_adaptive": "time-independent H: Niesen-Wright Alg. 3 (tau and m). Options: m, m_max",
    "phipm": "time-independent H: Niesen-Wright with fixed m (tau adaptive). Options: m",
    "sil": "time-independent H: TD-ASCI Eq. 14, a priori step, fixed m; tol is its eps",
}

FIELD_FREE = ("chebyshev", "eig", "nw", "phipm_adaptive", "phipm", "sil")
DRIVEN = tuple(m for m in DESCRIPTIONS if m not in FIELD_FREE and m != "dop853")

# Magnus with commutators ("words"): method name -> order of the scheme.
_MAGNUS_ORDER = {"magnus4w": 4, "magnus6": 6}


@dataclass
class Plan:
    """What a method runs: on which Hamiltonian, with which three levels."""

    centre: bool                # system.hamiltonian(centre=...)
    scheme: object
    exponential: object
    controller: object
    sizes: str | None = None    # per-step size reported as Result.ms: "m", "m_mean" or None
    cost: str = "products"      # or "steps" (trotter), "dense" (dense products + weighted calls)
    basis: EigenBasis | None = None   # run in this representation (models.representations)
    leak_every: int = 1         # EigenBasis(M): leakage bound evaluated every n steps


def _no_more(method, opts):
    if opts:
        raise TypeError(f"{method}: unknown options {', '.join(opts)}")


def plan(method: str, tol: float, opts: dict) -> Plan:
    """The recipe of ``method``; consumes the options it knows from ``opts``."""
    name, kind = method.split("_")[0], method.split("_")[-1]
    times, factor = opts.pop("times", None), opts.pop("factor", -1j)
    if (times is not None or factor != -1j) and method not in ("chebyshev", "eig"):
        raise ValueError("times= and factor= are supported by chebyshev and eig "
                         "(factor= also by nw, phipm, sil)")

    if kind == "nw" and name.startswith("cf"):
        scheme = CFET(name, n_quad=opts.pop("n_quad", 12))
        return Plan(True, scheme, Krylov(m_max=opts.pop("m_max", 60)), NW(**opts), "m")
    if kind == "nw":
        degree = opts.pop("degree", None)
        if name == "magnus4":
            scheme = MagnusConjugated(degree)
        else:
            scheme = Magnus(_MAGNUS_ORDER[name], degree=degree,
                            precompute=opts.pop("precompute", False))
        krylov = Krylov(m_max=opts.pop("m_max", 60))
        if not opts.pop("estimate", True):
            opts["truncation"] = None
        # The Magnus numbers were made without re-measuring when tau grows.
        opts.setdefault("remeasure", None)
        return Plan(True, scheme, krylov, NW(**opts), "m")
    if kind in ("sd", "cheb"):
        scheme = CFET(name, n_quad=opts.pop("n_quad", 12))
        m_max = opts.pop("p_cap", opts.pop("m_max", 60))
        exponential = Krylov(m_max=m_max) if kind == "sd" else Chebyshev()
        opts.setdefault("m_init", opts.pop("p_init", 2))
        # Unshifted: the step-doubling numbers were made on a H0 + b mu.
        return Plan(False, scheme, exponential, StepDoubling(**opts),
                    "m_mean" if kind == "sd" else None)
    if method in ("split4_eig", "split6_eig", "cf6_eig", "split4_dense"):
        basis = EigenBasis(opts.pop("M", None)) if kind == "eig" else None
        leak_every = opts.pop("leak_every", 1)
        if name == "cf6":
            scheme = CFET(name, n_quad=opts.pop("n_quad", 12))
            return Plan(True, scheme, Krylov(m_max=opts.pop("m_max", 60)), NW(**opts), "m",
                        cost="dense", basis=basis, leak_every=leak_every)
        split = Splitting("yoshida6" if name == "split6" else "yoshida4")
        control = opts.pop("control", "nw")
        if control == "nw":
            opts.setdefault("truncation", Doubling())
            controller = NW(**opts)
        elif control == "sd":
            controller = StepDoubling(**opts)
        else:
            raise ValueError(f"control={control!r}: 'sd' (step doubling) or 'nw'")
        return Plan(False, split, Dense(), controller, cost="dense", basis=basis,
                    leak_every=leak_every)
    if name.startswith("trotter"):
        split = Splitting("lie" if method == "trotter1" else "strang")
        dt = opts.pop("dt", tol)
        _no_more(method, opts)
        return Plan(False, split, Dense(), Fixed(dt), cost="steps",
                    basis=EigenBasis(centre=False))
    if method in ("chebyshev", "eig"):
        _no_more(method, opts)
        if method == "chebyshev":
            return Plan(False, Exact(), Chebyshev(), Single(times, factor))
        return Plan(False, Exact(), Dense(), Single(times, factor),
                    basis=EigenBasis(centre=False))
    raise AssertionError(method)
