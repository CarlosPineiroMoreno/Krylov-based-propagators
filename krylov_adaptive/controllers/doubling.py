"""Step doubling: ``tau`` from one step against two half steps (docs/design.md, §4.6).

Three controls, each aimed at the error it can actually see:

* the scheme's order ``p`` is **fixed**;
* ``tau`` follows the *truncation* error, estimated by step doubling,
  ``||U_tau v - U_tau/2 U_tau/2 v|| / (1 - 2^-p)``.  The estimate is of the
  scheme's own order: a lower-order one is what costs Ref. [3] a factor 27 in
  their 2(4) against 4(6) comparison;
* each exponential is computed to a tolerance on its own: Krylov grows ``m``
  one vector at a time until the Eq. 9 residual of Ref. [2] is met (capped at
  the exponential's ``m_max``); Chebyshev fixes its degree from the Bessel tail.

The per-step budget ``tol tau / t_final`` is the local/global distribution of
Ref. [3], Sec. 2.2.  A fraction ``inner_safety`` of it, split over the ``s``
factors, goes to the exponentials: their error does not scale as
``tau^(p+1)``, so whatever of it reaches the doubling estimate is read as
truncation error and shrinks ``tau`` for nothing.  A Chebyshev exponential
errs by about its whole budget (the Bessel tail is nearly tight): with the full
budget it took 3x the steps on the driven chain.  On N2+ with a UV pulse, a
hundredth makes Lanczos ~30% cheaper at equal final error and Chebyshev ~2x;
tighter buys nothing.

Each attempt costs three applications of the scheme -- one of ``tau``, two of
``tau/2`` -- and the pair of half steps is what advances the solution.

References
----------
[2] J. Niesen, W. M. Wright, ACM Trans. Math. Softw. 38, 22 (2012).
[3] K. Kormann, S. Holmgren, H. O. Karlsson, J. Sci. Comput. 55, 525 (2013).
"""

from typing import NamedTuple

import numpy as np

from ..exponentials.select import Select, build
from .trajectory import Trajectory

__all__ = ["DoublingRecord", "StepDoubling", "apply_scheme", "round_off"]

INNER_SAFETY = 1e-2
# Round-off of one step-doubling difference, per factor of the scheme: three
# applications, each factor a few eps.  A difference below it says nothing about
# the truncation (measured ~5e-15 for Yoshida 4 on 37 states, against 7e-14 here);
# taken at face value, a budget tol tau / t_final that shrinks with tau makes the
# step collapse.  The Doubling estimator of NW reads such estimates as zero;
# StepDoubling keeps them (the manuscript numbers were made that way), so below
# the round-off it can run out of steps.
ROUND_OFF = 48 * np.finfo(float).eps


def round_off(scheme) -> float:
    """The difference a step-doubling estimate cannot resolve for ``scheme``."""
    return ROUND_OFF * max(scheme.n_exp, 1)


class DoublingRecord(NamedTuple):
    """One accepted step of :class:`StepDoubling`."""

    t: float                # start of the step
    tau: float
    m_mean: float           # mean size over the step's exponentials (Krylov m, Chebyshev K-1)
    m: int                  # largest one
    err: float              # step-doubling estimate of this step's error
    err_accum: float        # running sum: the a posteriori global bound, Ref. [3] Eq. 5
    cost: float             # cumulative, in the cost model's units
    rejections: int         # attempts thrown away before this one
    capped: int             # exponentials that stopped at m_max
    sizes: tuple = ()       # every size used in the step (the half steps for doubling)


def apply_scheme(H, scheme, select, v, t, tau, tol_each, m_init=2, *, factor=-1j,
                 normalize=True):
    """One step of ``scheme`` with every factor to ``tol_each``.

    Returns ``(v, sizes, capped)``; ``v`` normalized unless ``normalize=False``.
    """
    sizes, capped = [], 0
    Hs = H.on(t, tau)            # H itself, or a sampled A(t)'s letters on the step
    for e in scheme.exponents(Hs, t, tau):
        exp = select.pick(e, Hs)
        op = e.operator(Hs) if getattr(exp, "needs_operator", True) else None
        ap = build(exp, e, Hs, op, v, factor)
        v, _, dim, c = ap.to_tolerance(tau, tol_each, m_init)
        sizes.append(dim)
        capped += c
    if Hs.shift:
        v = v * np.exp(factor * tau * Hs.shift)
    return (v / np.linalg.norm(v) if normalize else v), sizes, capped


class StepDoubling:
    """Level-1 controller: ``tau`` by step doubling, each factor to a tolerance.

    ``m_init``: first Krylov size tried per factor (the cap is the
    exponential's ``m_max``).  ``dt0``: first step (default ``t_final / 100``).
    ``tau`` grows by ``safety (tol_step / err)^(1/(p+1))``, clipped to
    ``[0.2, 5]``.  ``keep_states`` stores every accepted state in
    ``Trajectory.states`` (6 MB a step at 392040 determinants).
    """

    def __init__(self, *, m_init: int = 2, dt0: float | None = None, safety: float = 0.8,
                 dt_min: float = 1e-10, inner_safety: float = INNER_SAFETY,
                 max_steps: int = 200_000, keep_states: bool = False):
        self.m_init, self.dt0, self.safety = m_init, dt0, safety
        self.dt_min, self.inner_safety = dt_min, inner_safety
        self.max_steps, self.keep_states = max_steps, keep_states

    def run(self, H, v0, t_final, scheme, exponential, tol, *, observe=None) -> Trajectory:
        scheme.check(H)
        H.configure(scheme, None)           # step doubling sees the whole error
        select = exponential if isinstance(exponential, Select) else Select(exponential)
        n, s = scheme.order, scheme.n_exp
        denom = 1.0 - 2.0 ** (-n)          # psi_tau - psi_2x(tau/2) ~ err (1 - 2^-n)

        H.reset()
        unitary = H.is_hermitian()          # else the norm is physics: keep it
        t, v = 0.0, v0.copy()
        dt = t_final / 100.0 if self.dt0 is None else self.dt0
        times, states, log = [0.0], [v.copy()] if self.keep_states else [], []
        err_accum, n_rej, rejected_here = 0.0, 0, 0

        for _ in range(self.max_steps):
            if t >= t_final - 1e-13:
                break
            dt = min(dt, t_final - t)
            tol_step = tol * dt / t_final
            tol_each = self.inner_safety * tol_step / s

            v1, _, _ = apply_scheme(H, scheme, select, v, t, dt, tol_each, self.m_init,
                                    normalize=unitary)
            half = 0.5 * dt
            va, da, ca = apply_scheme(H, scheme, select, v, t, half, tol_each, self.m_init,
                                      normalize=unitary)
            v2, db, cb = apply_scheme(H, scheme, select, va, t + half, half, tol_each,
                                      self.m_init, normalize=unitary)
            err = float(np.linalg.norm(v1 - v2)) / denom

            if err <= tol_step or dt <= self.dt_min:
                sizes = da + db
                err_accum += err
                v, t = v2, t + dt
                times.append(t)
                if self.keep_states:
                    states.append(v.copy())
                log.append(DoublingRecord(t - dt, dt, float(np.mean(sizes)),
                                          int(np.max(sizes)), err, err_accum, H.cost(),
                                          rejected_here, ca + cb, tuple(sizes)))
                rejected_here = 0
                if observe is not None:
                    observe(t, v)
            else:
                n_rej += 1
                rejected_here += 1

            growth = self.safety * (tol_step / max(err, 1e-300)) ** (1.0 / (n + 1))
            dt *= min(max(growth, 0.2), 5.0)
        else:
            raise RuntimeError(f"max_steps={self.max_steps} reached before t_final")

        return Trajectory(v, np.array(times), log, list(H.calls), H.cost(), n_rej,
                          states=states)

    def __repr__(self):
        return f"StepDoubling(m_init={self.m_init}, dt0={self.dt0})"
