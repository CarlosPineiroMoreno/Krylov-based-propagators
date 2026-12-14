"""One step over the whole interval (docs/design.md, §4.6 and §6.3).

For a time-independent ``H`` with the :class:`~krylov_adaptive.schemes.Exact`
scheme there is nothing to approximate but the exponential, and an
exponential that reaches ``tol`` at any ``tau`` (Chebyshev, Dense) can take
the whole interval at once.  With output ``times`` it restarts at each one;
the budget is split over the intervals in proportion to their length.
"""

import numpy as np

from ..exponentials.select import Select
from .doubling import DoublingRecord, apply_scheme
from .trajectory import Trajectory

__all__ = ["Single"]


class Single:
    """Level-1 controller: one step to ``t_final``, or one per output time.

    ``times``: increasing output times in ``(0, t_final]``; the state at each is
    kept in ``Trajectory.states``.  ``factor``: ``-1j`` (real time) or a real
    number (``-1``: imaginary time ``exp(-tau H)``, the result normalized).
    """

    def __init__(self, times=None, factor: complex = -1j):
        self.times = None if times is None else [float(t) for t in times]
        self.factor = factor

    def run(self, H, v0, t_final, scheme, exponential, tol, *, observe=None) -> Trajectory:
        scheme.check(H)
        select = exponential if isinstance(exponential, Select) else Select(exponential)
        times = [t_final] if self.times is None else list(self.times)
        if any(b <= a for a, b in zip([0.0] + times, times)) or times[-1] > t_final + 1e-12:
            raise ValueError("times must increase within (0, t_final]")
        imaginary = np.isreal(self.factor)
        H.reset()
        t, v = 0.0, v0
        log, states = [], []
        for t_out in times:
            dt = t_out - t
            tol_i = tol if len(times) == 1 else tol * dt / t_final
            v, sizes, _ = apply_scheme(H, scheme, select, v, t, dt, tol_i, factor=self.factor,
                                       normalize=imaginary)
            log.append(DoublingRecord(t, dt, float(np.mean(sizes)), int(np.max(sizes)),
                                      0.0, 0.0, H.cost(), 0, 0, tuple(sizes)))
            t = t_out
            if self.times is not None:
                states.append(v)
            if observe is not None:
                observe(t, v)
        return Trajectory(v, np.array([0.0] + times), log, list(H.calls), H.cost(), 0,
                          states=states)

    def __repr__(self):
        return f"Single(times={self.times}, factor={self.factor})"
