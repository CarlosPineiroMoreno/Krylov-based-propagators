"""What a controller returns (docs/design.md, §4.7)."""

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

__all__ = ["Decision", "StepRecord", "Trajectory"]


class StepRecord(NamedTuple):
    """One accepted step."""

    t: float                    # start of the step
    tau: float
    m: int                      # largest Krylov dimension used in the step
    err_exp: float              # error estimate of the exponentials (summed)
    err_trunc: float            # truncation estimate (measured or extrapolated)
    rejections: int             # attempts thrown away before this one
    measured: bool              # truncation estimate measured, not extrapolated
    cost: float                 # cumulative, in the cost model's units


class Decision(NamedTuple):
    """One attempt of the NW controller: the Eq. 24 comparison and its outcome."""

    t: float
    tau: float
    m: int
    omega_exp: float            # Eq. 18 on the exponential's estimate
    omega_trunc: float          # same, on the truncation estimate (0 if off)
    kappa: float
    tau_new: float
    m_new: int
    cost_tau: float
    cost_m: float
    chose: str                  # "tau", "m" or "-" (nothing to arbitrate)
    capped: bool                # the truncation estimate set tau_new
    accepted: bool


@dataclass
class Trajectory:
    state: np.ndarray
    times: np.ndarray
    steps: list[StepRecord]
    calls: list[int]            # products per term
    cost: float                 # sum_k weight_k calls_k
    rejections: int
    decisions: list[Decision] = field(default_factory=list, repr=False)
    rebuilds: int = 0           # bases thrown away because tau moved
    per_estimate: float = 0.0   # cost of one measured truncation estimate
    per_vector: float = 0.0     # cost of one Krylov vector in every tunable factor
    states: list = field(default_factory=list, repr=False)   # accepted states, if kept
