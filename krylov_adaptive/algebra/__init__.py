"""Operators built from the terms of a Hamiltonian, as words (docs/design.md, §4.2, §4.5)."""

from .bch import bch_error_words
from .magnus import magnus_words
from .words import WordOperator, merge

__all__ = ["WordOperator", "bch_error_words", "magnus_words", "merge"]
