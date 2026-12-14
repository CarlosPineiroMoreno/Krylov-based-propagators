"""Real-time propagators built on a short iterative Lanczos (SIL) scheme.

All of them are SIL in the sense of Ref. [1]: build a Krylov basis for the
current state, exponentiate the projection, advance.  What separates them is how
the time step ``tau`` -- and, for the last one, the subspace dimension ``m`` --
is chosen.  :func:`asil` is the single entry point, selected by ``method``:

``method="sil"``
    Eq. 14 of Ref. [1].  The step follows from the norm of the projected
    Hamiltonian alone.  Takes ``eps``.

``method="phipm"``
    The step-size controller of Ref. [2] (Eqs. 17/18/20), named after their
    ``phipm`` implementation: an a posteriori residual estimate with step
    rejection, at fixed subspace dimension.  Takes ``tol``.

``method="phipm_adaptive"``
    Algorithm 3 of Ref. [2], which its authors call *fully adaptive*: it
    additionally varies ``m`` via Eqs. 21-22, choosing at each rejection whether
    to move ``tau`` or ``m`` by comparing the two costs.  Takes ``tol``.

``eps`` and ``tol`` are deliberately separate arguments rather than one shared
one.  They are not the same kind of quantity: ``tol`` is a tolerance the
controller actually enforces, while the ``eps`` of Eq. 14 is what is left after
inverting an asymptotic bound and dropping its prefactor.  Merging them in the
signature would paper over exactly the distinction this package exists to
measure, so passing the wrong one is an error rather than a silent conversion.

The last two are the *same* algorithm: ``phipm`` is Algorithm 3 with ``m``
frozen.  ``sil`` shares the outer loop but not the body, having no error
estimate to reject a step against -- that absence is the point of the
comparison.  :func:`propagate_sil`, :func:`propagate_phipm` and
:func:`propagate_phipm_adaptive` are one-line wrappers, so the benchmark can
name the three schemes the way the papers do.

All of them take ``matvec``, a callable applying the Hamiltonian, and count
their own cost in matrix-vector products -- sigma-vector evaluations, in the
language of Ref. [1] -- if ``matvec`` is wrapped in :class:`MatvecCounter`.

References
----------
[1] A. Shee, Z. Huang, M. Head-Gordon, K. B. Whaley, J. Chem. Phys. 162, 124105 (2025).
[2] J. Niesen, W. M. Wright, ACM Trans. Math. Softw. 38, 22 (2012).
"""

from math import ceil, factorial, log
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from .exponentials.krylov import KrylovBasis, _ritz, sil_step, tau_initial

# Defaults from Sec. 3.4 of Ref. [2].  gamma is the safety factor and delta the
# tolerance on omega above which a step is rejected.  Niesen & Wright use a much
# less conservative gamma than an ODE solver would (0.8 against ~0.25) because a
# rejected step here costs no matrix-vector products: the Krylov basis is
# independent of tau, only the small (m+1)-by-(m+1) exponential is redone.
GAMMA = 0.8
DELTA = 1.2

METHODS = ("sil", "phipm", "phipm_adaptive")

def tau_apriori(dec, eps: float) -> float:
    """Eq. 14 of Ref. [1]: ``tau = (eps * m! / ||H_m||)^(1/m)``.

    ``eps`` is *not* a tolerance: the expression comes from inverting an
    asymptotic bound with its prefactor dropped, so it fixes an order of
    magnitude at best.  See ``tests/test_propagators.py``.
    """
    m = len(dec.alpha)
    norm = float(np.max(np.abs(_ritz(dec))))
    if norm < 1e-12:
        return np.inf
    return (eps * factorial(m) / norm) ** (1.0 / m)


def expm_flops(h_norm: float) -> float:
    """``M(H_m)`` of Ref. [2], Sec. 3.1: the prefactor of the ``(m+1)^3`` term.

    Higham's degree-13 Pade with scaling and squaring costs one matrix division
    (``8/3`` cubics) plus ``6 + ceil(log2(||H||_1 / 5.37))_+`` matrix products
    (``2`` cubics each)::

        M = 8/3 + 2 (6 + s),    s = ceil(log2(||H||_1 / 5.37))_+

    So it floors at ``14.67`` and grows by 2 per doubling of the norm.  Note what
    that implies: shrinking ``tau`` shrinks ``||tau H_m||`` and therefore buys a
    cheaper exponential too -- an asymmetry in favour of ``tau`` that a constant
    prefactor hides.
    """
    s = max(0, ceil(log(max(h_norm, 1e-300) / 5.37, 2))) if h_norm > 5.37 else 0
    return 8.0 / 3.0 + 2.0 * (6 + s)


def cost_sigma(m, n, n_a, h_norm=0.0):
    """``C1 = m``: Eq. 23 reduced to its leading term, in sigma-vectors.

    Valid when the sigma-vector dominates -- true for selected CI at small ``m``,
    and the model the manuscript's benchmark uses.
    """
    return float(m)


def cost_eq23(m, n, n_a, h_norm=0.0):
    """Eq. 23 of Ref. [2] for Lanczos, in flops.

        C1 = m N_A + 3 m n + M(||tau H_m||_1) (m+1)^3

    The cubic term is the exponential of the projected matrix, and is precisely
    what :func:`cost_sigma` throws away.  ``h_norm`` is ``||tau H_m||_1`` for the
    candidate being priced, so the number of squarings enters the comparison.
    """
    return m * n_a + 3.0 * m * n + expm_flops(h_norm) * (m + 1) ** 3


COST_MODELS = {"sigma": cost_sigma, "eq23": cost_eq23}


def eq23_flops(traj, n_matvec: int, n: int, n_a: float) -> float:
    """Total cost of a whole propagation, in flops, by Eq. 23 of Ref. [2].

    The three terms scale differently in ``m``, which is exactly why counting
    only ``H|v>`` products flatters whichever scheme runs at the largest
    subspace dimension::

        m N_A            the matrix-vector products     (linear in m)
        m^2 n            orthogonalisation              (quadratic)
        M(H_m) (m+1)^3   the exponential of H_m         (cubic)

    ``N_A`` is ``nnz(A)`` (Ref. [2], p. 5); one sparse product costs ``2 N_A``
    flops, and Eq. 23 drops that 2 throughout, as their reference code notes.

    Ref. [2] gives a Lanczos variant with ``3 m n`` for the middle term, on the
    assumption of the bare three-term recurrence.  That is not what
    :func:`~krylov_adaptive.lanczos.lanczos` does: it reorthogonalises against
    the whole basis, which is the ``m^2 n`` of their Arnoldi variant.  Costing
    it as Lanczos would understate what a large subspace costs -- the very term
    that decides whether adapting ``m`` pays for itself.

    The small exponential is charged once per *attempt*, since a rejected step
    still had to be exponentiated; the basis is charged once per step at its
    widest, since the Krylov basis is nested and shared across the attempts of
    a step.  Counting matrix-vector products alone is the ``N_A -> infinity``
    limit of this expression.
    """
    if traj.decisions:
        widest: dict[float, int] = {}
        for d in traj.decisions:
            key = round(d.t, 9)
            widest[key] = max(widest.get(key, 0), d.m)
        attempts = [d.m for d in traj.decisions]
        per_step = list(widest.values())
    else:                       # no arbitration recorded: one attempt per step
        attempts = [m for _, m in traj.steps]
        per_step = attempts
    orth = sum(float(m) ** 2 * n for m in per_step)
    small = sum(expm_flops(1.0) * (m + 1) ** 3 for m in attempts)
    return n_matvec * float(n_a) + orth + small


class MatvecCounter:
    """Wrap a matrix-vector product to count calls.

    In a selected-CI calculation the sigma-vector dominates the cost, so this
    count -- not wall time -- is the meaningful measure when comparing schemes.
    """

    def __init__(self, matvec: Callable[[np.ndarray], np.ndarray]):
        self.matvec = matvec
        self.count = 0

    def __call__(self, v: np.ndarray) -> np.ndarray:
        self.count += 1
        return self.matvec(v)


class Decision(NamedTuple):
    """One application of the Eq. 24 cost comparison, at a rejected step.

    Recorded so the strategy can be inspected rather than inferred: ``tau`` and
    ``m`` are two remedies for the *same* error here, which is exactly the
    precondition that makes comparing their costs meaningful.
    """
    t: float            # time at which the step was rejected
    tau: float          # the step that failed
    m: int              # dimension in use
    omega: float        # Eq. 18: how far over tolerance the estimate landed
    kappa: float        # Eq. 21 convergence rate in m; 2.0 is the default
    kappa_measured: bool  # False while Eq. 21 has too little data and 2.0 is used
    tau_new: float      # candidate step   (Eq. 20)
    m_new: int          # candidate dimension (Eq. 22)
    cost_tau: float     # Eq. 24 for moving tau
    cost_m: float       # Eq. 24 for moving m
    chose: str          # "tau" or "m"


class Trajectory(NamedTuple):
    times: np.ndarray
    states: list[np.ndarray]
    steps: list[tuple[float, int]]   # (tau, m) actually used at each step
    rejections: int
    decisions: tuple = ()            # populated only by the fully adaptive scheme


def _march(v0, t_final, max_steps, step, normalise=True) -> Trajectory:
    """March from 0 to ``t_final``, recording the trajectory.

    ``step(v, t)`` produces one *accepted* step from state ``v`` at time ``t``
    and returns ``(v_new, tau, m_used, rejections)``, with ``v_new``
    unnormalised.  Everything that distinguishes the schemes lives in that
    callback; the bookkeeping around it is identical for all of them.

    ``normalise`` renormalises after every step.  That is right only when the
    evolution preserves the norm -- a unitary propagator, where it merely kills
    round-off drift.  For a real exponential the norm carries the answer and
    rescaling would destroy it.
    """
    t, v = 0.0, v0.copy()
    times, states, steps, nrej = [0.0], [v.copy()], [], 0
    for _ in range(max_steps):
        if t >= t_final - 1e-12:
            break
        v_new, tau, m_used, rejections = step(v, t)
        v = v_new / np.linalg.norm(v_new) if normalise else v_new
        t += tau
        times.append(t); states.append(v.copy()); steps.append((tau, m_used))
        nrej += rejections
    else:
        raise RuntimeError(f"max_steps={max_steps} reached before t_final")
    return Trajectory(np.array(times), states, steps, nrej)


def _apriori_step(matvec, t_final, m, eps, factor=-1j):
    """One step under Eq. 14 of Ref. [1]: chosen, taken, never questioned.

    There is no rejection loop because the criterion yields no estimate of the
    error committed to test the step against, and the Eq. 10 correction is
    dropped, so that the scheme stays the one that was published.
    """
    def step(v, t):
        dec = KrylovBasis(matvec, v, m).get(m)
        tau = min(tau_apriori(dec, eps), t_final - t)
        v_new, _ = sil_step(dec, tau, corrected=False, factor=factor)
        return v_new, tau, len(dec.alpha), 0

    return step


def _residual_step(matvec, t_final, tol, m, adapt_m, m_min, m_max, gamma, delta,
                   cost=cost_sigma, n_a=0.0, factor=-1j, tau_growth=None,
                   tau0=None, initial_step="eq17"):
    """One step under the controller of Ref. [2], with ``m`` optionally free.

        omega   = t_final * eps / (tau * tol)                    (Eq. 18)
        tau_new = tau * (gamma / omega)^(1 / (q_hat + 1))        (Eq. 20)

    where ``q_hat`` is what Ref. [2] calls the *heuristic order*.  Algorithm 4
    picks it three ways: from Eq. 19 once two step sizes have been tried in this
    step, else the estimate kept from the previous rejection, else the default
    ``m/4``.  ``kappa`` (Eq. 21) follows the same rule.  A step is accepted when
    ``omega <= delta``.

    Freezing ``m`` really does reduce this to the fixed-dimension algorithm: the
    ``2 tau`` cap on ``tau_new`` cannot bind on a rejection, where
    ``omega > delta > gamma`` forces the update factor below one.
    """
    # Ref. [2] ships two routines and they differ here: the fully adaptive one
    # lets tau grow by at most 2 per attempt, the fixed-dimension one by 5.  The
    # shrink limit is 1/5 in both.
    if tau_growth is None:
        tau_growth = 2.0 if adapt_m else 5.0
    tau = tau0
    decisions: list[Decision] = []

    def step(v, t):
        nonlocal tau, m
        # With m frozen the basis can never grow past it, so this costs the same
        # m matrix-vector products a one-shot ``lanczos`` call would.
        basis = KrylovBasis(matvec, v, m_max if adapt_m else m)
        dec = basis.get(m)
        if tau is None:
            # Where the first step comes from.
            #
            # Ref. [2] uses Eq. 17: the expokit guess raised by an order of
            # magnitude, evaluated at ceil(m_max/2) when m is free -- its prose
            # says "the average of the input and maximum allowed size", but the
            # code uses the ceiling alone, so the start does not depend on the
            # seed at all.  It is deliberately longer than the seed subspace can
            # carry, on the argument that a rejection costs no sigma-vectors, so
            # the first attempt is *meant* to fail and m leaves the seed before
            # any step is accepted.
            #
            # The default here is Eq. 14 instead, calibrated to what the seed m
            # actually supports, so the first attempt succeeds at the dimension
            # the caller asked for.  Measured on the H2O benchmark that costs 2%
            # at Tol=1e-6 and 20% at 1e-10: the optimistic start pays a few
            # rejections up front and then sails, the cautious one spends the
            # whole run pushing tau against the growth cap.
            if initial_step == "eq17":
                tau = tau_initial(dec, tol,
                                  m_ave=ceil(m_max / 2) if adapt_m else m)  # Eq. 17
            else:
                tau = tau_apriori(dec, tol)                                 # Eq. 14
        tau = min(tau, t_final - t)
        # State for Algorithm 4 of Ref. [2].  ``moved`` records which knob the
        # previous rejection turned, which is what selects between estimating
        # q_hat/kappa, reusing the last estimate, and falling back to a default.
        tau_prev = eps_prev = omega_prev = m_prev = moved = None
        q_hat_kept = kappa_kept = None
        rejections = 0

        while True:
            dec = basis.get(m)
            mm = len(dec.alpha)
            v_new, err = sil_step(dec, tau, factor=factor)
            omega = t_final * err / (tau * tol)                   # Eq. 18

            # --- q_hat, the "heuristic order" (Algorithm 4 of Ref. [2]) -------
            # Estimable only once two step sizes have been tried within this
            # step; otherwise reuse the last estimate, else fall back on m/4.
            #
            # Eq. 19 is printed in Ref. [2] as
            #     q_hat = log(tau/tau_old) / log(|eps|/|eps_old|) - 1
            # but that cannot be right: with eps ~ C tau^(q+1) it evaluates to
            # 1/(q+1) - 1, not q.  The reference implementation instead uses the
            # omega ratio, which does give q since omega ~ tau^q, and that is
            # what is used here.
            if (moved == "tau" and omega_prev is not None and omega > 0
                    and omega_prev > 0 and tau != tau_prev):
                q_hat = max(1.0, log(omega / omega_prev) / log(tau / tau_prev))
                q_hat_kept = q_hat
            elif q_hat_kept is not None:
                q_hat = q_hat_kept
            else:
                q_hat = mm / 4                                       # Eq. 19 default

            # --- taunew and mnew, always, before the accept test -------------
            # Ref. [2]'s Algorithm 3 computes both candidates on every attempt
            # and clamps them at the end of the iteration, accepted or not.  So
            # an accepted step also updates tau *and* m -- and with omega < gamma
            # Eq. 22 returns m_opt < m, which is how the dimension comes back
            # down.  A separate "growth" rule for tau, as this package used to
            # have, has no counterpart in the reference implementation.
            happy = basis.breakdown and mm < m
            if happy:
                omega = 0.0
                tau_new, m_new = tau, m
                kappa, measured = 2.0, False
            else:
                tau_opt = tau * (gamma / max(omega, 1e-300)) ** (1.0 / max(q_hat, 0.25))
                if not adapt_m or (mm >= m_max and omega > delta):
                    # Nothing to arbitrate: either m is pinned, or the subspace
                    # already sits at its ceiling and only tau can move.  Still
                    # recorded, so the log covers every attempt of every scheme
                    # and a rejection is simply an entry with omega > delta.
                    tau_new, m_new = tau_opt, m
                    kappa, measured = 2.0, False
                    decisions.append(Decision(t, tau, mm, omega, kappa, measured,
                                              tau_new, m, float("nan"),
                                              float("nan"), "tau"))
                else:
                    # --- kappa, same three-way rule as q_hat (Algorithm 4) ----
                    # Ref. [2] writes "m was reduced"; Eq. 21 is symmetric in the
                    # sign of m_old - m, so "m was changed" is the only reading
                    # that leaves the branch reachable.
                    measured = (moved == "m" and eps_prev is not None
                                and m_prev is not None and m_prev != mm
                                and err > 0 and eps_prev > 0)
                    if measured:
                        kappa = max(1.1, (err / eps_prev) ** (1.0 / (m_prev - mm)))
                        kappa_kept = kappa
                    elif kappa_kept is not None:
                        kappa, measured = kappa_kept, True
                    else:
                        kappa = 2.0                              # default of Ref. [2]
                    m_opt = max(m_min,
                                ceil(mm + log(max(omega / gamma, 1e-300)) / log(kappa)))
                    # Eq. 24: whichever of moving tau and moving m costs less.
                    n_dim = v_new.shape[0]
                    nrm = float(np.max(np.abs(dec.alpha)))
                    if len(dec.beta):
                        nrm += 2.0 * float(np.max(np.abs(dec.beta)))
                    left = t_final - t
                    cost_tau = max(ceil(left / tau_opt), 1) * cost(
                        mm, n_dim, n_a, tau_opt * nrm)
                    cost_m = max(ceil(left / tau), 1) * cost(
                        m_opt, n_dim, n_a, tau * nrm)
                    if cost_tau < cost_m:
                        tau_new, m_new = tau_opt, m
                    else:
                        tau_new, m_new = tau, m_opt
                    decisions.append(Decision(t, tau, mm, omega, kappa, measured,
                                              tau_new, m_opt, float(cost_tau),
                                              float(cost_m),
                                              "tau" if cost_tau < cost_m else "m"))

            # The tau floor is ours, not Ref. [2]'s: without it a pathological
            # step could shrink forever inside a loop that has no other bound.
            accepted = omega <= delta or tau <= 1e-13
            if accepted:
                tau_used, m_used, v_result = tau, mm, v_new
                left = t_final - (t + tau)
            else:
                rejections += 1
                left = t_final - t

            # --- the safety factors, on every iteration (Algorithm 3) ---------
            moved = "tau" if tau_new != tau else ("m" if m_new != m else moved)
            tau_prev, eps_prev, omega_prev, m_prev = tau, err, omega, mm
            tau = max(tau / 5, min(tau_growth * tau, tau_new))
            if left > 0:
                tau = min(left, tau)
            m = max(m_min, min(m_max, max((3 * m) // 4, min(m_new, -(-4 * m // 3)))))

            if accepted:
                break

        return v_result, tau_used, m_used, rejections

    step.decisions = decisions
    return step


def asil(matvec, v0, t_final, *, method="phipm_adaptive", m=6, eps=None,
         tol=None, m_min=2, m_max=15, gamma=GAMMA, delta=DELTA,
         max_steps=200_000, cost_model="sigma", n_a=0.0,
         factor: complex = -1j, normalise: bool | None = None,
         tau_growth: float | None = None, tau0: float | None = None,
         initial_step: str = "eq17") -> Trajectory:
    """Adaptive short iterative Lanczos: propagate ``v0`` to ``t_final``.

    ``method`` is one of :data:`METHODS`; see the module docstring.  ``m`` is the
    Krylov dimension -- fixed for ``"sil"`` and ``"phipm"``, the starting value
    for ``"phipm_adaptive"``, matching the ``m`` argument of ``phipm`` itself.
    ``m_min`` and ``m_max`` bound it and apply only when it is free: for the two
    fixed-dimension methods they are forced to ``m``, which is also the order
    Eq. 17 is evaluated at.  ``m_max`` does two jobs for the adaptive method, as
    it does in Ref. [2]: it caps the subspace, and Eq. 17 is evaluated at
    ``ceil(m_max/2)``, so it also sets the initial step and with it the whole
    trajectory.  Ref. [2] hardcodes 100; it is a parameter here, fixed once at
    the start of a run.

    Pass ``eps`` for ``method="sil"`` and ``tol`` for the other two; supplying
    the wrong one raises, since the two are not interchangeable quantities.

    ``factor`` multiplies ``tau H`` in the exponent: ``-1j`` for the Schrodinger
    propagation this package exists for, ``1`` for the plain matrix exponential
    Ref. [2] benchmarks against expokit.  ``normalise`` defaults to whether that
    choice preserves the norm.

    ``initial_step`` selects where the first step comes from: ``"eq17"``
    (Ref. [2]'s own, the default) or ``"apriori"`` (Eq. 14).  Seeding with Eq. 14
    honours the caller's ``m`` on the first step, but costs 20% at Tol=1e-10 and,
    worse, inherits Eq. 14's blindness: started inside an invariant subspace it
    prescribes a microscopic step where the propagation is exact for any step,
    turning 1 matrix-vector product into 4489.  ``tau0`` overrides both.

    ``tau_growth`` caps how much ``tau`` may grow in one attempt; ``None`` takes
    the value Ref. [2] uses for the method in question (2 when ``m`` is free, 5
    when it is pinned).

    ``cost_model`` selects which form of Eq. 23 arbitrates between ``tau`` and
    ``m`` (see :data:`COST_MODELS`); ``n_a`` is the flop count of one matrix-vector
    product, needed only by ``"eq23"``.  The default keeps the manuscript's
    sigma-vector model, so results do not move unless the model is changed.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")

    if method == "sil":
        if eps is None:
            raise TypeError("method='sil' needs eps=... (Eq. 14 of Ref. [1]); "
                            "note that eps is not a tolerance")
        if tol is not None:
            raise TypeError("method='sil' is driven by eps=, not tol=")
        step = _apriori_step(matvec, t_final, m, eps, factor)
    else:
        if tol is None:
            raise TypeError(f"method={method!r} needs tol=... (Ref. [2])")
        if eps is not None:
            raise TypeError(f"method={method!r} is driven by tol=, not eps=")
        # A fixed-dimension run cannot grow the subspace, so the bounds that
        # Eq. 17 averages over collapse onto m itself.  Deriving them here rather
        # than in the wrapper keeps propagate_phipm a pure alias for this call.
        adapt = method == "phipm_adaptive"
        lo, hi = (m_min, m_max) if adapt else (m, m)
        step = _residual_step(matvec, t_final, tol, m, adapt, lo, hi,
                              gamma, delta, COST_MODELS[cost_model], n_a, factor,
                              tau_growth, tau0, initial_step)

    if normalise is None:                 # unitary iff the factor is imaginary
        normalise = abs(complex(factor).real) < 1e-15
    traj = _march(v0, t_final, max_steps, step, normalise)
    return traj._replace(decisions=tuple(getattr(step, "decisions", ())))


def propagate_sil(matvec, v0, t_final, m, eps, max_steps=200_000, **kw):
    """SIL with the a priori step of Eq. 14 (Ref. [1]), at fixed ``m``."""
    return asil(matvec, v0, t_final, method="sil", m=m, eps=eps,
                max_steps=max_steps, **kw)


def propagate_phipm(matvec, v0, t_final, m, tol, gamma=GAMMA, delta=DELTA,
                    max_steps=200_000, **kw):
    """The ``phipm`` step-size controller of Ref. [2], at fixed ``m``."""
    return asil(matvec, v0, t_final, method="phipm", m=m, tol=tol,
                gamma=gamma, delta=delta, max_steps=max_steps, **kw)


def propagate_phipm_adaptive(matvec, v0, t_final, tol, m=6, m_min=2, m_max=15,
                             gamma=GAMMA, delta=DELTA, max_steps=200_000,
                             cost_model="sigma", n_a=0.0, **kw):
    """Algorithm 3 of Ref. [2], *fully adaptive*: both ``tau`` and ``m``."""
    return asil(matvec, v0, t_final, method="phipm_adaptive", m=m, tol=tol,
                m_min=m_min, m_max=m_max, gamma=gamma, delta=delta,
                max_steps=max_steps, cost_model=cost_model, n_a=n_a, **kw)
