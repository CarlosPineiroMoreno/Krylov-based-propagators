"""Splittings: one exponential per term (docs/design.md, §4.3).

``"lie"`` (order 1): ``exp(-i tau c_{K-1} H_{K-1}) ... exp(-i tau c_0 H_0)``,
the coefficients at the start of the step.  ``"strang"`` (order 2): half steps
of ``H_0 ... H_{K-2}``, a full step of ``H_{K-1}``, the half steps back, the
coefficients at the midpoint.  Strang with the midpoint is time-symmetric (it is
the Strang splitting of the autonomous problem with ``t`` as a variable), so
symmetric compositions of it raise the order for a time-dependent ``H`` too:

* ``"yoshida4"``: the triple jump ``S(g1 h) S(g2 h) S(g1 h)``, ``g1 = 1 / (2 -
  2^(1/3))``, ``g2 = 1 - 2 g1`` (order 4, 3 stages);
* ``"yoshida6"``: Yoshida's solution A, ``S(w3 h) S(w2 h) S(w1 h) S(w0 h)
  S(w1 h) S(w2 h) S(w3 h)`` (order 6, 7 stages).  H. Yoshida, Phys. Lett. A
  150, 262 (1990), Table 1.

Each stage's coefficients are taken at its own midpoint (stages with negative
weight run backwards in time).  Adjacent factors of the same term -- the
``H_0`` half steps where two stages meet -- are merged into one, which is exact
(a term commutes with itself): Yoshida 4 with K = 2 is 7 factors, 3 of them
``H_1``.  A factor whose coefficient is exactly 0 (a field that is off) is the
identity and is left out.  With ``Dense``/``Diagonal`` every factor is exact
and the error is the splitting's alone (``trotter1``, ``trotter2``,
``split*_eig``).
"""

from ..hamiltonian import Exponent, Hamiltonian

__all__ = ["SPLITTINGS", "Splitting"]

_G1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_W = (-1.17767998417887100695, 0.235573213359358133684, 0.784513610477557263819)
_W0 = 1.0 - 2.0 * sum(_W)

# name -> (order, stage weights)
SPLITTINGS = {
    "lie": (1, (1.0,)),
    "strang": (2, (1.0,)),
    "yoshida4": (4, (_G1, 1.0 - 2.0 * _G1, _G1)),
    "yoshida6": (6, (_W[2], _W[1], _W[0], _W0, _W[0], _W[1], _W[2])),
}


class Splitting:
    """Level-2 scheme: a splitting of ``H = sum_k c_k H_k`` into its terms, any K.

    ``name``: ``"lie"``, ``"strang"``, ``"yoshida4"``, ``"yoshida6"``.
    """

    every = 4                       # NW: measure the truncation estimate every 4 steps

    def __init__(self, name: str = "strang"):
        if name not in SPLITTINGS:
            raise ValueError(f"unknown splitting {name!r}; one of {', '.join(SPLITTINGS)}")
        self.name = name
        self.order, self.stages = SPLITTINGS[name]

    @property
    def n_exp(self) -> int:
        return self._n if hasattr(self, "_n") else 0

    def check(self, H: Hamiltonian) -> None:
        if H.sampled:
            raise ValueError("splittings need fixed terms H_k; a sampled A(t) has none "
                             "(use CFET or Magnus)")
        self._n = len(self._sequence(H.K, [None] * H.K, 0.0, 1.0))

    @staticmethod
    def _one(K, k, w):
        weights = [0.0] * K
        weights[k] = w
        return Exponent(tuple(weights))

    def _sequence(self, K, coefficients, t, tau):
        """``[(k, w), ...]``: the factors in order, adjacent ones of a term merged."""
        def value(f, at):
            return 1.0 if f is None else float(f(at))
        if self.name == "lie":                                       # H_0 acts first
            return [(k, w) for k in range(K) if (w := value(coefficients[k], t)) != 0.0]
        out, s = [], t
        for g in self.stages:
            h = g * tau
            mid = s + h / 2
            c = [value(f, mid) for f in coefficients]
            half = [(k, 0.5 * g * c[k]) for k in range(K - 1)]
            for k, w in half + [(K - 1, g * c[K - 1])] + half[::-1]:
                if w == 0.0:                 # a field that is off: the identity
                    continue
                if out and out[-1][0] == k:
                    out[-1] = (k, out[-1][1] + w)
                else:
                    out.append((k, w))
            s += h
        return out

    def exponents(self, H: Hamiltonian, t: float, tau: float) -> list[Exponent]:
        return [self._one(H.K, k, w) for k, w in self._sequence(H.K, H.coefficients, t, tau)]

    def __repr__(self):
        return f"Splitting({self.name!r})"
