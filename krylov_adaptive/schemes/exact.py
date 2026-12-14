"""``Exact()``: the propagator of a time-independent H is one exponential (§6.3)."""

from ..hamiltonian import Exponent, Hamiltonian

__all__ = ["Exact"]


class Exact:
    """Level-2 scheme for ``H(t) = H`` (every coefficient constant): one factor
    ``exp(-i tau H)``, no truncation error.  The problem is the exponential."""

    order = None                # no truncation: nothing to estimate
    n_exp = 1
    every = 1

    def check(self, H: Hamiltonian) -> None:
        if any(c is not None for c in H.coefficients):
            raise ValueError("Exact is for a time-independent H (every coefficient constant)")

    def exponents(self, H: Hamiltonian, t: float, tau: float) -> list[Exponent]:
        return [Exponent(tuple(1.0 for _ in H.terms))]

    def truncation(self):
        return None

    def __repr__(self):
        return "Exact()"
