"""Level 1: which steps tau (and Krylov sizes m) to take (docs/design.md, §4.6)."""

from .doubling import DoublingRecord, StepDoubling
from .fixed import Fixed
from .nw import NW, Arbiter
from .single import Single
from .trajectory import Decision, StepRecord, Trajectory
from .truncation import BCH, Doubling, NextMagnusTerm

__all__ = ["BCH", "Doubling", "NextMagnusTerm", "NW", "StepDoubling", "Fixed", "Single", "Arbiter",
           "Decision", "DoublingRecord", "StepRecord", "Trajectory"]
