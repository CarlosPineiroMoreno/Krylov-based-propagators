"""Level 2: which product of exponentials approximates the step (docs/design.md, §4.3)."""

from .cfet import CFET
from .exact import Exact
from .magnus import Magnus, MagnusConjugated
from .splitting import Splitting

__all__ = ["CFET", "Exact", "Magnus", "MagnusConjugated", "Splitting"]
