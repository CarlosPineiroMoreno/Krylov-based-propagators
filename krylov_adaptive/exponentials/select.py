"""Which exponential computes which factor (docs/design.md, §4.4, "Per-factor choice")."""

from .diagonal import Diagonal
from .taylor import Taylor

__all__ = ["Select", "build"]


def build(exponential, exponent, H, op, v, factor: complex = -1j):
    """``exponential.build`` with what this exponential needs from the factor.

    Spectral bounds (Chebyshev), the factor itself and ``H`` (Dense), the
    explicit ``theta`` of a cheap factor (Taylor), whether the factor is
    Hermitian (Krylov: Lanczos or Arnoldi), and ``factor`` when it is not the
    Schrodinger ``-i``.  Exponentials that assume a Hermitian factor
    (Chebyshev, Dense) refuse any other.
    """
    kw = {}
    if getattr(exponential, "hermitian_only", False) and not exponent.is_hermitian(H):
        raise ValueError(f"{exponential!r} needs a Hermitian factor; use Krylov (Arnoldi)")
    if getattr(exponential, "needs_hermitian", False):
        kw["hermitian"] = exponent.is_hermitian(H)
    if getattr(exponential, "needs_bounds", False):
        kw["bounds"] = exponent.bounds(H)
    if getattr(exponential, "needs_context", False):
        kw["exponent"], kw["H"] = exponent, H
    if exponent.theta is not None:
        kw["theta"] = exponent.theta
    elif factor != -1j:
        kw["factor"] = factor
    return exponential.build(op, v, **kw)


class Select:
    """One exponential per kind of factor.

    A factor of one term that is diagonal in the representation
    (``Term.diagonal``) goes to ``diagonal``; ``cheap`` factors (one-body,
    small: ``Exponent.kind == "cheap"``) to ``cheap``; everything else to
    ``default``.  A controller given a bare exponential wraps it as
    ``Select(default=it)``.
    """

    def __init__(self, default, *, cheap=None, diagonal=None):
        self.default = default
        self.cheap = Taylor() if cheap is None else cheap
        self.diagonal = Diagonal() if diagonal is None else diagonal

    def pick(self, exponent, H=None):
        if exponent.kind == "cheap":
            return self.cheap
        if H is not None and exponent.weights is not None:
            one = exponent._single()
            if one is not None and H.terms[one[0]].diagonal is not None:
                return self.diagonal
        return self.default

    @property
    def m_max(self) -> int:
        return getattr(self.default, "m_max", 0)       # no Krylov: nothing to size

    def __repr__(self):
        return f"Select({self.default!r}, cheap={self.cheap!r}, diagonal={self.diagonal!r})"
