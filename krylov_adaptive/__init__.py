"""Adaptive Krylov propagators for real-time electronic dynamics.

Four levels (docs/design.md): a :class:`Hamiltonian` ``H(t) = sum_k c_k(t) H_k``;
a scheme (:class:`CFET`, :class:`Magnus`, :class:`Splitting`, :class:`Exact`)
that approximates one step by a product of exponentials; an exponential
(:class:`Krylov`, :class:`Chebyshev`, :class:`Dense`, :class:`Taylor`) for each
factor; a controller (:class:`NW`, :class:`StepDoubling`, :class:`Fixed`,
:class:`Single`) that chooses the steps.

:class:`System`, :func:`propagate` and :func:`compare` are the easy way in: any
method by name, driven (``H0 + f(t) mu``) or time-independent.  :func:`asil`
and the ``propagate_*`` functions run the field-free TD-ASCI comparison [1, 2].

[1] A. Shee, Z. Huang, M. Head-Gordon, K. B. Whaley, J. Chem. Phys. 162, 124105 (2025).
[2] J. Niesen, W. M. Wright, ACM Trans. Math. Softw. 38, 22 (2012).
"""

from .algebra.dense import bernoulli, magnus, magnus_terms
from .controllers import BCH, NW, Doubling, Fixed, NextMagnusTerm, Single, StepDoubling
from .exponentials import Chebyshev, Dense, Diagonal, Krylov, Select, Taylor
from .exponentials.krylov import (ArnoldiBasis, KrylovBasis, LanczosDecomposition, lanczos,
                                  ritz_centre, sil_step, tau_initial)
from .fieldfree import (COST_MODELS, METHODS, Decision, MatvecCounter, Trajectory, asil,
                        eq23_flops, expm_flops, propagate_phipm, propagate_phipm_adaptive,
                        propagate_sil, tau_apriori)
from .fields import FS, N2_PULSES, gaussian_pulse
from .hamiltonian import Exponent, Hamiltonian, Term
from .models import dipole
from .models.representations import Basis, EigenBasis
from .run import (Comparison, Result, compare, convergence_in_M, methods, populations,
                  propagate, reference_state)
from .sampled import SampledHamiltonian, SampledTerm
from .schemes import CFET, Exact, Magnus, MagnusConjugated, Splitting
from .system import Coupling, System

__version__ = "0.2.0"

__all__ = [
    "System", "Coupling", "propagate", "compare", "reference_state", "methods",
    "populations", "Result", "Comparison", "gaussian_pulse", "dipole", "FS", "N2_PULSES",
    "EigenBasis", "Basis", "convergence_in_M",
    "Hamiltonian", "Term", "Exponent", "SampledHamiltonian", "SampledTerm",
    "CFET", "Magnus", "MagnusConjugated", "Splitting", "Exact",
    "Krylov", "Chebyshev", "Dense", "Diagonal", "Taylor", "Select",
    "NW", "StepDoubling", "Fixed", "Single", "BCH", "Doubling", "NextMagnusTerm",
    "lanczos", "KrylovBasis", "ArnoldiBasis", "LanczosDecomposition",
    "tau_apriori", "sil_step", "tau_initial", "ritz_centre",
    "asil", "METHODS", "COST_MODELS",
    "propagate_sil", "propagate_phipm", "propagate_phipm_adaptive",
    "MatvecCounter", "Trajectory", "Decision",
    "eq23_flops", "expm_flops",
    "magnus", "magnus_terms", "bernoulli",
]
