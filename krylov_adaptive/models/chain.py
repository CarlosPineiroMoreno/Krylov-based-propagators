"""A synthetic laser-driven system for testing time-dependent propagators.

The Hamiltonian has the two-term form

    H(t) = H0 + f(t) mu,

with ``H0`` a disordered tight-binding chain and ``mu`` a dipole-like diagonal
operator.  This is the semiclassical light-matter Hamiltonian in the length
gauge, and structurally the same as Eq. 18 of Ref. [1] and Eq. 47 of Ref. [2] --
invented, but not arbitrary.

Two properties matter and are asserted by the tests:

* ``[H0, mu] != 0``.  Were they to commute, the time-ordering would factor out
  (the exact propagator would be ``exp(-i(t H0 + mu int f))``) and every Magnus
  order above the first would be exact -- the experiment would measure nothing.
* ``H0`` is real symmetric and ``mu`` diagonal, so every operator handed to
  Lanczos is Hermitian and the propagation stays unitary.

Cost is counted in applications of the *effective* operator ``a H0 + b mu``,
one per Lanczos iteration.  In a selected-CI setting that is one sigma-vector:
``mu`` is diagonal and free, ``H0`` is the expensive part.

References
----------
[1] K. Kormann, S. Holmgren, H. O. Karlsson, J. Sci. Comput. 55, 525 (2013).
[2] A. Alvermann, H. Fehske, J. Comput. Phys. 230, 5930 (2011).
"""

from collections.abc import Callable

import numpy as np

from ..fields import gaussian_pulse  # noqa: F401


class DrivenModel:
    """``H(t) = H0 + f(t) mu`` with a counter on effective-operator products."""

    def __init__(self, H0: np.ndarray, mu: np.ndarray,
                 f: Callable[[float], float], label: str = ""):
        self.H0 = np.asarray(H0, dtype=np.complex128)
        self.mu = np.asarray(mu, dtype=np.complex128)
        self.f = f
        self.label = label
        self.dim = self.H0.shape[0]
        self.count = 0

    def reset(self) -> None:
        self.count = 0

    def effective_matvec(self, a: float, b: float) -> Callable:
        """``v -> (a H0 + b mu) v``, counted as one sigma-vector per call.

        Every CFET exponential is of exactly this form, because the Legendre
        moments of ``H(t)`` beyond the first see only ``mu`` (``H0`` is
        constant, and the Legendre polynomials of degree >= 1 integrate to
        zero).  That is what keeps the schemes commutator-free *and* keeps the
        per-iteration cost at one sigma-vector.
        """
        def mv(v):
            self.count += 1
            return a * (self.H0 @ v) + b * (self.mu @ v)
        return mv

    def bounds(self, a: float, b: float) -> tuple[float, float]:
        """Exact spectrum of ``a H0 + b mu``, for the Chebyshev inner exponential."""
        e = np.linalg.eigvalsh(a * self.H0 + b * self.mu)
        return float(e[0]), float(e[-1])

    def dense(self, t: float) -> np.ndarray:
        """``H(t)`` as a dense matrix, for the reference solution only."""
        return self.H0 + self.f(t) * self.mu

    def spectral_radius(self) -> float:
        """Rough ``rho`` over the whole pulse, for the ``p ~ e h rho`` estimate."""
        peak = max(abs(self.f(t)) for t in np.linspace(0.0, 1.0, 3))
        return float(np.max(np.abs(np.linalg.eigvalsh(self.H0 + peak * self.mu))))


def build_driven_model(dim: int = 128, E0: float = 1.0, omega: float = 4.0,
                       sigma: float = 1.0, t0: float = 2.5, hop: float = 1.0,
                       disorder: float = 0.5, seed: int = 20260830) -> DrivenModel:
    """Disordered tight-binding chain driven by a Gaussian laser pulse.

    ``hop`` sets the bandwidth (and hence the spectral radius that governs the
    Lanczos convergence floor); ``E0`` sets how strongly the time-dependence
    couples, i.e. how large the Magnus error is.  Sweeping ``E0`` moves the
    system between the two regimes the experiment is meant to separate.
    """
    rng = np.random.default_rng(seed)
    onsite = disorder * rng.standard_normal(dim)
    H0 = np.diag(onsite) + np.diag(-hop * np.ones(dim - 1), 1) \
                         + np.diag(-hop * np.ones(dim - 1), -1)
    # Dipole operator: position measured from the centre of the chain.
    x = np.arange(dim) - (dim - 1) / 2
    mu = np.diag(x / np.max(np.abs(x)))
    return DrivenModel(H0, mu, gaussian_pulse(E0, omega, sigma, t0),
                       label=f"chain{dim} E0={E0:g} w={omega:g}")


def initial_state(model: DrivenModel, seed: int = 7) -> np.ndarray:
    """Ground state of ``H0`` -- a physically sensible, reproducible start."""
    _, vecs = np.linalg.eigh(model.H0)
    v = vecs[:, 0].astype(np.complex128)
    return v / np.linalg.norm(v)


def reference_solution(model: DrivenModel, v0: np.ndarray, t_final: float,
                       rtol: float = 1e-12, atol: float = 1e-12) -> np.ndarray:
    """Numerically exact ``psi(t_final)`` via DOP853 on the dense ``H(t)``.

    Deliberately shares no code with the propagators under test: agreement
    between the two is then evidence, not a tautology.
    """
    from scipy.integrate import solve_ivp

    def rhs(t, y):
        return -1j * (model.dense(t) @ y)

    sol = solve_ivp(rhs, (0.0, t_final), v0, method="DOP853",
                    rtol=rtol, atol=atol, dense_output=False)
    if not sol.success:
        raise RuntimeError(f"reference solver failed: {sol.message}")
    return sol.y[:, -1]


def reference_dense(model: DrivenModel, v0: np.ndarray, t_final: float,
                    rtol: float = 1e-13, atol: float = 1e-13):
    """Reference solution as a callable ``t -> psi(t)``, for error-vs-time curves."""
    from scipy.integrate import solve_ivp

    sol = solve_ivp(lambda t, y: -1j * (model.dense(t) @ y), (0.0, t_final), v0,
                    method="DOP853", rtol=rtol, atol=atol, dense_output=True)
    if not sol.success:
        raise RuntimeError(f"reference solver failed: {sol.message}")
    return sol.sol
