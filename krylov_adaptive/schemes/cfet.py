"""Commutator-free Magnus (CFET) schemes, Ref. [1] (docs/design.md, §4.3).

``A(t) = -i H(t)`` is expanded in shifted Legendre polynomials over the step,

    A(t) = (1/tau) sum_n A_n P_{n-1}(t/tau),
    A_n  = (2n-1) int_0^tau A(t) P_{n-1}(t/tau) dt,                    (Eq. 25)

and the propagator is a product of exponentials of weighted sums of the moments,

    U = exp(Omega_1) ... exp(Omega_s),   Omega_j = sum_k f_{j,k} A_k.  (Eq. 7)

For ``H0 + f(t) mu`` with constant ``H0`` the Legendre polynomials of degree
>= 1 integrate to zero, so every moment beyond the first sees only ``mu``,
``A_1 = -i (tau H0 + g_1 mu)``, ``A_n = -i g_n mu``, with the *scalar* moments
``g_n`` of ``f``.  Each exponent collapses to ``-i tau (a_j H0 + b_j mu)``: no
commutators, one product per Krylov vector, and the quadrature evaluates the
scalar ``f`` only.  The price is ``s`` exponentials per step.

References
----------
[1] A. Alvermann, H. Fehske, J. Comput. Phys. 230, 5930 (2011).
[2] K. Kormann, S. Holmgren, H. O. Karlsson, J. Sci. Comput. 55, 525 (2013).
"""

from typing import NamedTuple

import numpy as np

from ..hamiltonian import Exponent, Hamiltonian

__all__ = ["CFET", "SCHEMES", "legendre_moments", "scheme_rows"]

# How often a controller measures the truncation estimate (every k steps,
# extrapolated in between): measured best on N2+ and the driven chain.
EVERY = {"cf4": 4, "cf6": 20, "cf8": 10}

# --- CFET coefficient tables ------------------------------------------------
# Rows are the f_{j,k}; only the first ceil(s/2) are stored, the rest follow from
# time-reversal symmetry  f_{s+1-j,k} = (-1)^(k-1) f_{j,k}  (Ref. [1], Sec. 3.2).
_F1 = [0.1714, 0.15409059414309687213, 0.11947178242929061641, 0.07195]
_F2 = [0.37496374319946236513, 0.13813675394387646682,
       -0.13090674649282935743, -0.21123356253315514306]
_F3 = [1.0 - 2 * _F2[0] - 2 * _F1[0], 0.0, -2 * _F2[2] - 2 * _F1[2], 0.0]

# Ref. [1], Table 4: CF8:11.  The order conditions here could only be solved
# numerically, in high-precision arithmetic, so the digits are given in full.
_G = [
    [0.169715531043933180094151, 0.152866146944615909929839,
     0.119167378745981369601216, 0.068619226448029559107538],
    [0.379420807516005431504230, 0.148839980923180990943008,
     -0.115880829186628075021088, -0.188555246668412628269760],
    [0.469459306644050573017994, -0.379844237839363505173921,
     0.022898814729462898505141, 0.571855043580130805495594],
    [-0.448225927391070886302766, 0.362889857410989942809900,
     -0.022565582830528472333301, -0.544507517141613383517695],
    [-0.293924473106317605373923, -0.026255628265819381983204,
     0.096761509131620390100068, 0.000018330145571671744069],
    # Central exponential: self-mirrored, so the even moments must drop out.
    [0.447109510586798614120629, 0.0, -0.200762581179816221704073, 0.0],
]


class Scheme(NamedTuple):
    name: str
    order: int          # order of the propagator in dt
    half: list          # the stored rows
    n_exp: int          # s, exponentials per step


SCHEMES = {
    # Second order: the exact first moment.  One exponential, one Krylov basis.
    "cf2": Scheme("CF2", 2, [[1.0]], 1),
    # Ref. [1] Eq. 38: exp(A1/2 + A2/3) exp(A1/2 - A2/3).
    "cf4": Scheme("CF4:2", 4, [[0.5, 1.0 / 3.0]], 2),
    # Ref. [1] Table 6, CF6:5Opt -- "generally the most efficient" 6th-order CFET.
    "cf6": Scheme("CF6:5Opt", 6, [_F1, _F2, _F3], 5),
    # Ref. [1] Table 4.  Eleven exponentials: eleven Krylov bases per step.
    "cf8": Scheme("CF8:11", 8, _G, 11),
}


def scheme_rows(scheme: str) -> np.ndarray:
    """Expand the stored half-table into all ``s`` rows using the symmetry."""
    sch = SCHEMES[scheme]
    half = [list(r) for r in sch.half]
    n_mom = len(half[0])
    rows = list(half)
    sign = np.array([(-1.0) ** k for k in range(n_mom)])   # (-1)^(k-1), k from 1
    for j in range(sch.n_exp - len(half), 0, -1):
        rows.append(list(np.asarray(half[j - 1]) * sign))
    assert len(rows) == sch.n_exp, (scheme, len(rows), sch.n_exp)
    return np.asarray(rows)


def _shifted_legendre(n: int, x: np.ndarray) -> np.ndarray:
    """``P_n`` on [0, 1] by the recurrence of Ref. [1], Eq. 20."""
    p_prev, p = np.ones_like(x), 2.0 * x - 1.0
    if n == 0:
        return p_prev
    for k in range(1, n):
        p_prev, p = p, ((2 * k + 1) * (2 * x - 1) * p - k * p_prev) / (k + 1)
    return p


def legendre_moments(f, t0: float, dt: float, n_mom: int,
                     n_quad: int = 12) -> np.ndarray:
    """Scalar moments ``g_n = (2n-1) int_0^dt f(t0+t) P_{n-1}(t/dt) dt``.

    Gauss-Legendre, mapped to [0, 1].  ``f`` is a scalar function, so the nodes
    cost nothing -- unlike Ref. [2], where each node is a Hamiltonian evaluation.
    """
    x, w = np.polynomial.legendre.leggauss(n_quad)
    x = 0.5 * (x + 1.0)                       # [-1,1] -> [0,1]
    w = 0.5 * w
    fx = np.array([f(t0 + xi * dt) for xi in x])
    return np.array([(2 * n + 1) * dt * np.sum(w * fx * _shifted_legendre(n, x))
                     for n in range(n_mom)])


class CFET:
    """Level-2 scheme: CFET of order 4, 6 or 8 (``"cf4"``, ``"cf6"``, ``"cf8"``).

    ``exponents(H, t, tau)`` gives the ``s`` linear exponents of the step from
    ``t`` to ``t + tau``, in the order they act.  ``H = sum_k c_k(t) H_k`` with
    any number of terms: exponent ``j`` has the weight ``row_j . g(c_k) / tau``
    on ``H_k`` (``g`` the Legendre moments), which is ``row_j[0]`` for a
    constant term.
    ``every`` is the truncation-measurement interval a controller uses by
    default.
    """

    def __init__(self, name: str = "cf6", n_quad: int = 12):
        if name not in SCHEMES:
            raise ValueError(f"unknown CFET scheme {name!r}; one of {', '.join(SCHEMES)}")
        self.name = name
        self.n_quad = n_quad
        self.rows = scheme_rows(name)
        self.order = SCHEMES[name].order
        self.n_exp = SCHEMES[name].n_exp
        self.moments = self.rows.shape[1]     # Legendre moments each exponent reads
        self.every = EVERY.get(name, 1)

    def check(self, H: Hamiltonian) -> None:
        if all(c is None for c in H.coefficients):
            raise ValueError("H does not depend on time: use the Exact scheme (§6.3)")

    def exponents(self, H: Hamiltonian, t: float, tau: float) -> list[Exponent]:
        n = self.rows.shape[1]
        g = [None if c is None else legendre_moments(c, t, tau, n, self.n_quad)
             for c in H.coefficients]
        # exp(Omega_1) ... exp(Omega_s): the last row acts first.
        return [Exponent(tuple(float(row[0]) if gk is None else float(row @ gk) / tau
                               for gk in g))
                for row in self.rows[::-1]]

    def truncation(self):
        from ..controllers.truncation import BCH
        return BCH()

    def __repr__(self):
        return f"CFET({self.name!r})"
