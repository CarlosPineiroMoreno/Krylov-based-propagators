"""Fixed step: nothing to decide (docs/design.md, §4.6)."""

import numpy as np

from ..exponentials.select import Select
from .doubling import DoublingRecord, apply_scheme
from .trajectory import Trajectory

__all__ = ["Fixed"]


class Fixed:
    """Level-1 controller: a fixed step ``dt`` (rounded so that ``t_final`` is hit),
    each factor to ``tol_each`` (default 1e-12) with Krylov sizes from ``m_init``."""

    def __init__(self, dt: float, *, tol_each: float = 1e-12, m_init: int = 2):
        self.dt, self.tol_each, self.m_init = dt, tol_each, m_init

    def run(self, H, v0, t_final, scheme, exponential, tol=None, *, observe=None) -> Trajectory:
        scheme.check(H)
        if scheme.order is not None:
            H.configure(scheme, None)
        select = exponential if isinstance(exponential, Select) else Select(exponential)
        n_steps = max(int(np.ceil(t_final / self.dt - 1e-9)), 1)
        dt = t_final / n_steps
        H.reset()
        v = v0.copy()
        times, log, capped = [0.0], [], 0
        for k in range(n_steps):
            v, sizes, c = apply_scheme(H, scheme, select, v, k * dt, dt, self.tol_each,
                                       self.m_init, normalize=H.is_hermitian())
            capped += c
            times.append((k + 1) * dt)
            log.append(DoublingRecord(k * dt, dt, float(np.mean(sizes)), int(np.max(sizes)),
                                      0.0, 0.0, H.cost(), 0, c, tuple(sizes)))
            if observe is not None:
                observe((k + 1) * dt, v)
        return Trajectory(v, np.array(times), log, list(H.calls), H.cost(), 0)

    def __repr__(self):
        return f"Fixed(dt={self.dt})"
