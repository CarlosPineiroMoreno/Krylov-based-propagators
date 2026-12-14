"""Niesen-Wright controller: ``tau`` and ``m`` chosen together by Eq. 24.

docs/design.md, §4.6.  Ref. [1]'s Algorithms 3 and 4, extended to a step made
of several exponentials and to a truncation error that caps ``tau``.

The error of a step has two parts.  The exponentials report theirs (Krylov:
Eq. 9 from the residual), summed over the ``s`` factors; the truncation
estimator reports how far the product is from the exact propagator.  ``tol``
is the global tolerance in Ref. [1]'s sense (per-step budget ``tol tau /
t_final``), shared between the two by ``magnus_share``.  Each part becomes an
Eq. 18 ratio ``omega``; a step is accepted when both are below ``delta``.

What changes with respect to Ref. [1]
-------------------------------------
1. **The operator depends on ``tau``.**  In Ref. [1] the Krylov basis does not
   depend on ``tau``, so trying another ``tau`` costs one small exponential.
   Here a new ``tau`` means new exponents and new bases, while a new ``m`` at
   the same ``tau`` only extends the first basis.  On a rejected attempt Eq. 24
   is therefore charged the retry too: a full rebuild for the ``tau`` option,
   the extra vectors for the ``m`` option.
2. **The truncation caps ``tau``**: ``tau_cap = tau (gamma / omega_trunc)^(1/p)``,
   a ceiling no ``m`` can lift; Eq. 24 compares the options as they will be
   taken under it.
3. **``m`` is read off the bases** (``krylov_profile``): the estimate of every
   smaller dimension and any ``tau`` is free on a nested basis, so both
   candidates' ``m`` come from it instead of Eq. 22's ``kappa`` model.
4. **The truncation estimate is measured every ``every`` steps** and
   extrapolated as ``C tau^(p+1)`` in between, and re-measured once ``tau``
   has grown ``remeasure`` times since the last measurement.
5. **Only the tunable factors have an ``m``.**  A factor computed exactly
   (Taylor for a cheap one-body factor, phases for a diagonal one) adds no
   error and no size; factors before the first tunable one are applied once
   per ``tau``, so the first tunable factor keeps its basis across retries in
   ``m``.  A step with no tunable factor is exact but for the truncation.

A non-Hermitian ``H`` (``Term.hermitian=False``) is propagated with Arnoldi
and its state is not renormalized.

References
----------
[1] J. Niesen, W. M. Wright, ACM Trans. Math. Softw. 38, 22 (2012).
"""

from math import ceil, log

import numpy as np

from ..exponentials.krylov import ArnoldiBasis, KrylovBasis, tau_initial
from ..exponentials.select import Select, build
from .trajectory import Decision, StepRecord, Trajectory

__all__ = ["NW", "Arbiter"]

GAMMA = 0.8
DELTA = 1.2
# Rejections allowed within one step before the controller gives up: a stuck
# retry loop must fail loudly, not fill the memory with decisions.
MAX_REJECTIONS = 200
# A step below TAU_FLOOR * t_final means the budget per step has fallen under the
# round-off of the estimates (tol too tight for t_final): fail instead of crawling.
TAU_FLOOR = 1e-12

_DEFAULT = object()


class Arbiter:
    """Algorithms 3 and 4 of Ref. [1], shared by the NW controllers.

    Per attempt, :meth:`decide` estimates ``q_hat`` and ``kappa``, forms the
    Eq. 20 and Eq. 22 candidates, compares them by Eq. 24, and applies the cap
    from the truncation estimate; :meth:`advance` applies Algorithm 3's safety
    factors.  :meth:`new_step` clears what Algorithm 4 keeps within a step.
    What differs between schemes is passed in as costs: the price of a step of
    dimension ``m`` and, on a rejected attempt, the price of retrying with a
    new ``tau`` or a new ``m``.
    """

    def __init__(self, gamma, delta, m_min, m_max, p_mag):
        self.gamma, self.delta = gamma, delta
        self.m_min, self.m_max, self.p_mag = m_min, m_max, p_mag
        self.new_step()

    def new_step(self) -> None:
        self.tau_prev = self.eps_prev = self.omega_prev = self.m_prev = None
        self.moved = self.q_kept = self.kappa_kept = None

    def _m_from_profile(self, omega_of, tau_x, mm):
        """The smallest ``m`` whose ``omega`` at ``tau_x`` meets ``gamma``.

        Read off the basis for ``m <= mm``, where the estimate is exact; above
        ``mm``, extrapolated at the rate of the last dimension.
        """
        top = omega_of(tau_x, mm)
        if top <= self.gamma:
            j = mm
            while j > self.m_min and omega_of(tau_x, j - 1) <= self.gamma:
                j -= 1
            return max(self.m_min, j)
        rate = max(1.1, omega_of(tau_x, mm - 1) / top) if mm > 1 and top > 0 else 2.0
        return max(self.m_min, min(self.m_max, ceil(mm + log(top / self.gamma) / log(rate))))

    def decide(self, tau, m, mm, err, omega, omega_mag, happy, left,
               step_cost, retry_tau, retry_m, omega_of=None):
        """``(accepted, tau_new, m_new, kappa, chose, cost_tau, cost_m, capped)``.

        ``omega_of(tau', m')``, when given, is the exponential ``omega`` an
        attempt at ``(tau', m')`` would have on the current bases.  The ``m`` of
        both Eq. 24 candidates is then read off it instead of Eq. 22's
        ``kappa^-(m'-m)``: the default ``kappa = 2`` of Ref. [1]'s Algorithm 4
        is far too small for Lanczos past its superlinear onset (on N2+ a
        smaller ``m`` chosen by it was rejected three times in four).
        """
        gamma, delta = self.gamma, self.delta
        # q_hat from two attempts that differ in tau only.  A tau change of a
        # few ulp (a cap that moved by round-off) gives a quotient of noise; a
        # q_hat of 10^14 then froze tau for good, so such pairs are skipped,
        # and q_hat is kept below mm, the order in tau of a Krylov error.
        dlog = log(tau / self.tau_prev) if self.tau_prev else 0.0
        if (self.moved == "tau" and self.omega_prev and omega > 0
                and mm == self.m_prev and abs(dlog) > 1e-2):
            q_hat = min(max(1.0, log(omega / self.omega_prev) / dlog), max(mm, 1))
            self.q_kept = q_hat
        elif self.q_kept is not None:
            q_hat = self.q_kept
        else:
            q_hat = mm / 4                                       # Eq. 19 default

        accepted = (omega <= delta or happy) and omega_mag <= delta
        # The truncation sets a ceiling on tau that no choice of m can lift, so
        # Eq. 24 must compare the options as they will actually be taken: with
        # the ceiling in force, a tau move may gain nothing, and then the slack
        # in the Krylov error is worth spending on a smaller m.
        tau_cap = (tau * (gamma / omega_mag) ** (1.0 / self.p_mag)
                   if omega_mag > 0 else float("inf"))
        kappa, chose = 2.0, "-"
        cost_tau = cost_m = float("nan")
        if happy:
            # The Krylov part is exact (invariant subspace): only the truncation
            # limits tau.  Keeping min(tau, cap) here froze tau at its first
            # value for good on small spaces (H2: 4 determinants, tau = 0.53
            # all along, also where the field is off); advance() still caps
            # the growth at 2x per step.
            tau_new, m_new = tau_cap, m
        else:
            try:
                tau_opt = tau * (gamma / max(omega, 1e-300)) ** (1.0 / max(q_hat, 0.25))
            except OverflowError:       # Krylov error ~0 (basis spans the space): no limit
                tau_opt = float("inf")
            if mm >= self.m_max and omega > delta:
                tau_new, m_new = min(tau_opt, tau_cap), m
            else:
                tau_b = min(tau, tau_cap)            # move m, keep tau if allowed
                if omega_of is not None:
                    if mm > 1 and omega > 0:
                        kappa = omega_of(tau, mm - 1) / omega   # for the record
                    m_b = self._m_from_profile(omega_of, tau_b, mm)
                    if tau_opt <= tau_cap:           # move tau, keep m (Eq. 20)
                        tau_a, m_a = tau_opt, m
                    else:
                        tau_a = tau_cap
                        m_a = self._m_from_profile(omega_of, tau_a, mm)
                else:
                    if (self.moved == "m" and self.eps_prev and self.m_prev is not None
                            and self.m_prev != mm and err > 0):
                        kappa = max(1.1, (err / self.eps_prev) ** (1.0 / (self.m_prev - mm)))
                        self.kappa_kept = kappa
                    elif self.kappa_kept is not None:
                        kappa = self.kappa_kept
                    m_b = max(self.m_min, min(self.m_max, ceil(
                        mm + log(max(omega / gamma, 1e-300)) / log(kappa))))  # Eq. 22
                    if tau_opt <= tau_cap:           # move tau, keep m (Eq. 20)
                        tau_a, m_a = tau_opt, m
                    else:
                        # The ceiling binds before tau_opt: take the ceiling, and
                        # size m for it -- Eq. 22 at the omega the ceiling implies.
                        tau_a = tau_cap
                        omega_a = omega * (tau_a / tau) ** max(q_hat, 0.25)
                        m_a = max(self.m_min, min(self.m_max, ceil(
                            mm + log(max(omega_a / gamma, 1e-300)) / log(kappa))))
                # Eq. 24, with the retry terms of item 1 of the module docstring.
                cost_tau = max(ceil(left / tau_a), 1) * step_cost(m_a)
                cost_m = max(ceil(left / tau_b), 1) * step_cost(m_b)
                if not accepted:
                    cost_tau += retry_tau(m_a) if tau_a != tau else retry_m(m_a)
                    cost_m += retry_m(m_b) if tau_b == tau else retry_tau(m_b)
                if cost_tau < cost_m:
                    tau_new, m_new, chose = tau_a, m_a, "tau"
                else:
                    tau_new, m_new, chose = tau_b, m_b, "m"
        capped = tau_new == tau_cap
        if not accepted and tau_new > 0.99 * tau and min(m_new, self.m_max) <= m:
            # A rejected attempt must be followed by a different one, or it
            # repeats forever.
            tau_new = tau / 2
        return accepted, tau_new, m_new, kappa, chose, cost_tau, cost_m, capped

    def advance(self, tau, m, mm, err, omega, tau_new, m_new, left):
        """Algorithm 3's safety factors: the ``(tau, m)`` of the next attempt."""
        self.moved = "tau" if tau_new != tau else ("m" if m_new != m else self.moved)
        self.tau_prev, self.eps_prev, self.omega_prev, self.m_prev = tau, err, omega, mm
        tau = max(tau / 5, min(2.0 * tau, tau_new))
        if left > 0:
            tau = min(left, tau)
        m = max(self.m_min, min(self.m_max,
                                max((3 * m) // 4, min(m_new, -(-4 * m // 3)))))
        return tau, m


class NW:
    """Level-1 controller: Niesen-Wright, ``(tau, m)`` by Eq. 24, truncation caps ``tau``.

    ``every``: measure the truncation estimate every ``every`` steps (default:
    the scheme's own, ``scheme.every``), and again once ``tau`` exceeds
    ``remeasure`` times the ``tau`` of the last measurement (``None``: never),
    and once it falls below the last measurement's ``tau / remeasure_down``
    (default: 2 for a sampled ``A(t)``, never for a separable ``H``).
    ``truncation``: the estimator (default: the scheme's own,
    ``scheme.truncation()``, or ``Doubling()`` for a sampled ``A(t)``; ``None`` turns it off and gives all of ``tol`` to
    the exponentials).  ``m`` is the first Krylov dimension tried; ``m_max`` is
    the exponential's.  ``exponential`` may be a
    :class:`~krylov_adaptive.exponentials.Select` (one per kind of factor).
    """

    def __init__(self, *, every: int | None = None, truncation=_DEFAULT,
                 remeasure: float | None = 2.0, remeasure_down=_DEFAULT,
                 gamma: float = GAMMA, delta: float = DELTA,
                 magnus_share: float = 0.5, krylov_profile: bool = True,
                 m: int = 8, m_min: int = 2, tau0: float | None = None,
                 max_steps: int = 100_000):
        self.every = every
        self.truncation = truncation
        self.remeasure = remeasure
        self.remeasure_down = remeasure_down
        self.gamma, self.delta = gamma, delta
        self.magnus_share = magnus_share
        self.krylov_profile = krylov_profile
        self.m, self.m_min, self.tau0 = m, m_min, tau0
        self.max_steps = max_steps

    def run(self, H, v0, t_final, scheme, exponential, tol, *, observe=None) -> Trajectory:
        """Propagate ``v0`` from 0 to ``t_final`` under ``H``.

        ``observe(t, v)``, if given, is called after every accepted step.
        """
        scheme.check(H)
        p = scheme.order
        every = self.every if self.every is not None else getattr(scheme, "every", 1)
        trunc = scheme.truncation() if self.truncation is _DEFAULT else self.truncation
        if self.truncation is _DEFAULT and H.sampled and trunc is not None:
            # A sampled A(t) has as many letters as nodes, and the word estimates
            # grow like K^(p+1): Doubling was faster in every case measured
            # (moving well, 24 sites: CF4 3x, Magnus 4 1.4x, CF6 60x, Magnus 6 6-12x
            # in wall time, all at tol).  BCH() / NextMagnusTerm() on request.
            from .truncation import Doubling
            trunc = Doubling()
        if trunc is None:
            tol_k, tol_m = tol, 0.0
        else:
            tol_k, tol_m = tol * (1.0 - self.magnus_share), tol * self.magnus_share
        select = exponential if isinstance(exponential, Select) else Select(exponential)
        m_max = select.m_max
        grow = self.remeasure
        # Re-measure also once tau has fallen below tau_meas / down.  A first
        # attempt far too long (tau_initial on a sampled A(t)) measured outside
        # the C tau^(p+1) regime, and extrapolated down to the tau finally taken
        # it underestimated ~100x.  Off for separable H (manuscript numbers).
        down = (self.remeasure_down if self.remeasure_down is not _DEFAULT
                else (2.0 if H.sampled else None))
        H.configure(scheme, trunc)

        H.reset()
        hermitian = H.is_hermitian()
        t = 0.0
        v = np.asarray(v0, dtype=np.complex128)
        v = v / np.linalg.norm(v)
        m = self.m
        tau0 = self.tau0
        if tau0 is None:
            basis = KrylovBasis if hermitian else ArnoldiBasis
            dec0 = basis(H.at(0.0), v, m).get(m)
            tau0 = tau_initial(dec0, tol, m_ave=m)
        tau = min(tau0, t_final)

        times, steps, decisions = [0.0], [], []
        rejections = rebuilds = 0
        k_est = 0
        c_mag = None                    # err_trunc / tau^(p+1), last measurement
        tau_meas = 0.0
        arb = Arbiter(self.gamma, self.delta, self.m_min, m_max, p)

        for n_step in range(self.max_steps):
            if t >= t_final - 1e-12:
                break
            tau = min(tau, t_final - t)
            built_tau = None
            # Re-measure early once tau has doubled since the last measurement:
            # C tau^(p+1) is the leading term only, and extrapolated over a much
            # longer step it underestimates (H2, tol 1e-4: error 1e-2).
            measure = trunc is not None and (
                n_step % every == 0 or c_mag is None
                or (grow is not None and min(tau, t_final - t) > grow * tau_meas)
                or (down is not None and min(tau, t_final - t) < tau_meas / down))
            measured = False
            arb.new_step()
            rej_here = 0

            while True:
                if tau < TAU_FLOOR * t_final < t_final - t:
                    raise RuntimeError(
                        f"tau fell to {tau:.1e} at t={t:.6g}: tol {tol:g} is below what the "
                        "estimates resolve (round-off of the step); loosen it")
                if built_tau != tau:
                    if built_tau is not None:
                        rebuilds += 1
                    # The step's Hamiltonian: H itself, or the letters of a sampled
                    # A(t) on [t, t + tau] (docs/design.md, §6.4).
                    Hs = H.on(t, tau)
                    exps = scheme.exponents(Hs, t, tau)
                    picks = [select.pick(e, Hs) for e in exps]
                    ops = [e.operator(Hs) for e in exps]
                    tunable = [p_.tunable for p_ in picks]
                    j0 = tunable.index(True) if any(tunable) else len(exps)
                    k_vec = [e.cost(Hs) for e, tn in zip(exps, tunable) if tn]
                    # Factors before the first tunable one: once per tau.
                    x0, err0 = v, 0.0
                    for j in range(j0):
                        x0, e_, _ = build(picks[j], exps[j], Hs, ops[j], x0).step(m, tau)
                        err0 += e_
                    first = (build(picks[j0], exps[j0], Hs, ops[j0], x0)
                             if j0 < len(exps) else None)
                    if trunc is None:
                        err_mag = 0.0
                    elif (measure and not measured) or (
                            down is not None and tau < tau_meas / down):
                        err_mag, k_est = trunc.measure(
                            Hs, scheme, exps, t, tau, v,
                            tol=tol_m * tau / t_final, select=select)
                        c_mag = err_mag / tau ** (p + 1)
                        tau_meas = tau
                        measured = True
                    else:
                        err_mag = c_mag * tau ** (p + 1)
                    built_tau = tau

                # The chain of exponentials at dimension m.  The first tunable
                # one keeps its basis across retries; the factors after it start
                # from what the previous factor produced, so they are rebuilt.
                x, err, mm, happy = x0, err0, 0, True
                apps = []
                for j in range(j0, len(exps)):
                    ap = first if j == j0 else build(picks[j], exps[j], Hs, ops[j], x)
                    x, e, dim = ap.step(m, tau)
                    err += e
                    if tunable[j]:
                        mm = max(mm, dim)
                        happy &= ap.breakdown and dim < m
                        apps.append(ap)
                omega = t_final * err / (tau * tol_k)
                omega_mag = t_final * err_mag / (tau * tol_m) if trunc is not None else 0.0

                omega_of = None
                if self.krylov_profile:
                    # The s estimates of an attempt at (tau', m' <= mm), from the
                    # bases just built: no product.
                    memo = {}

                    def omega_of(tau_x, j, apps=apps, memo=memo):
                        if (tau_x, j) not in memo:
                            e = sum(ap.error(j, tau_x) for ap in apps)
                            memo[tau_x, j] = t_final * e / (tau_x * tol_k)
                        return memo[tau_x, j]

                est_per_step = k_est / every
                (accepted_now, tau_new, m_new, kappa, chose, cost_tau, cost_m,
                 capped) = arb.decide(
                    tau, m, mm, err, omega, omega_mag, happy, t_final - t,
                    step_cost=lambda d: sum(k * d for k in k_vec) + est_per_step,
                    retry_tau=lambda d: sum(k * d for k in k_vec),
                    retry_m=lambda d: (max(d - first.built, 0) * k_vec[0]
                                       + sum(k * d for k in k_vec[1:])) if k_vec else 0.0,
                    omega_of=omega_of)

                accepted = accepted_now or tau <= 1e-13
                decisions.append(Decision(t, tau, mm, omega, omega_mag, kappa, tau_new,
                                          m_new, cost_tau, cost_m, chose, capped, accepted))
                if accepted:
                    tau_used, m_used = tau, mm
                    v_out = x * np.exp(-1j * tau * Hs.shift)
                    left = t_final - (t + tau)
                else:
                    rejections += 1
                    rej_here += 1
                    left = t_final - t
                    if rej_here > MAX_REJECTIONS:
                        raise RuntimeError(f"{rej_here} rejections at t={t:.6g} "
                                           f"(tau={tau:.3g}, m={mm}, omega={omega:.3g}, "
                                           f"omega_trunc={omega_mag:.3g})")
                tau, m = arb.advance(tau, m, mm, err, omega, tau_new, m_new, left)
                if accepted:
                    break

            v = v_out / np.linalg.norm(v_out) if hermitian else v_out
            t += tau_used
            times.append(t)
            steps.append(StepRecord(t - tau_used, tau_used, m_used, err, err_mag,
                                    rej_here, measured, H.cost()))
            if observe is not None:
                observe(t, v)
        else:
            raise RuntimeError(f"max_steps={self.max_steps} reached before t_final")

        return Trajectory(v, np.array(times), steps, list(H.calls), H.cost(), rejections,
                          decisions, rebuilds, k_est, sum(k_vec) if steps else 0)

    def __repr__(self):
        trunc = "scheme's" if self.truncation is _DEFAULT else repr(self.truncation)
        return (f"NW(every={self.every}, truncation={trunc}, "
                f"gamma={self.gamma}, delta={self.delta})")
