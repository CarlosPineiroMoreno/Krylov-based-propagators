"""Models with K terms (docs/design.md, §4.1, §6): matrices, callables, spin chains, PySCF."""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.linalg import expm

import krylov_adaptive as ka
from krylov_adaptive.models import spin
from krylov_adaptive.models.chain import build_driven_model


def _dop853(H0, fields, v0, T, tol=1e-12):
    """Reference on the matrices themselves, sharing no code with the package."""
    def rhs(t, y):
        out = H0 @ y
        for m, f in fields:
            out = out + f(t) * (m @ y)
        return -1j * out
    sol = solve_ivp(rhs, (0.0, T), np.asarray(v0, complex), method="DOP853",
                    rtol=tol, atol=tol)
    return sol.y[:, -1]


def _circular(dim=48):
    """The chain under a circularly polarized pulse: H0 + f_x mu_x + f_y mu_y."""
    model = build_driven_model(dim=dim)
    rng = np.random.default_rng(3)
    M = rng.standard_normal((dim, dim))
    mu_y = (M + M.T) / np.linalg.norm(M + M.T, 2)
    env = lambda t: np.exp(-0.5 * (t - 2.5) ** 2)                  # noqa: E731
    fx = lambda t: env(t) * np.cos(4.0 * (t - 2.5))                 # noqa: E731
    fy = lambda t: env(t) * np.sin(4.0 * (t - 2.5))                 # noqa: E731
    return model.H0.real, [(model.mu.real, fx), (mu_y, fy)]


# --- K = 3 from matrices and from callables ------------------------------------------

def test_three_terms_against_dop853_and_dense_cf6():
    H0, fields = _circular()
    s = ka.System.from_matrices(H0, couplings=fields)
    assert s.K == 3 and s.driven and [c.name for c in s.couplings] == ["mu", "mu1"]
    ref = _dop853(H0, fields, s.psi0, 3.0)

    r = ka.propagate(s, 3.0, "cf6_nw", 1e-8, every=1, reference=ref)
    assert r.error < 1e-8
    assert r.cost == r.trajectory.calls[0]          # folded: products of H0 only
    assert np.linalg.norm(ka.propagate(s, 3.0, "dop853", 1e-12).state - ref) < 1e-9

    # Same scheme and steps, exact exponentials: Krylov and Dense agree.
    kw = dict(scheme=ka.CFET("cf6"), controller=ka.Fixed(0.1, tol_each=1e-14))
    a = ka.propagate(s, 3.0, exponential=ka.Krylov(48), **kw)
    b = ka.propagate(s, 3.0, exponential=ka.Dense(), **kw)
    assert np.linalg.norm(a.state - b.state) < 1e-11
    assert np.linalg.norm(b.state - ref) < 1e-6


def test_callables_with_and_without_fold():
    H0, fields = _circular()
    s = ka.System.from_matrices(H0, couplings=fields)
    ref = _dop853(H0, fields, s.psi0, 3.0)
    ops = [(lambda v, m=m: m @ v, f) for m, f in fields]
    mats = [H0] + [m for m, _ in fields]

    def fold(*w):
        return sum(wk * m for wk, m in zip(w, mats)).__matmul__

    for kw in ({}, {"fold": fold}):
        c = ka.System.from_operators(lambda v: H0 @ v, couplings=ops, psi0=s.psi0, **kw)
        assert (c.effective is None) == (not kw)
        r = ka.propagate(c, 3.0, "cf6_nw", 1e-8, every=1, reference=ref)
        assert r.error < 1e-8


def test_mu_and_couplings_are_the_same_system():
    m = build_driven_model(dim=32)
    a = ka.System.from_matrices(m.H0.real, m.mu.real, m.f)
    b = ka.System.from_matrices(m.H0.real, couplings=[(m.mu.real, m.f)])
    ra, rb = (ka.propagate(x, 3.0, "cf6_nw", 1e-8) for x in (a, b))
    assert ra.cost == rb.cost and np.array_equal(ra.state, rb.state)
    with pytest.raises(ValueError):
        ka.System.from_matrices(m.H0.real, m.mu.real, m.f, couplings=[(m.mu.real, m.f)])


def test_a_dipole_without_a_field_is_not_a_term():
    m = build_driven_model(dim=24)
    s = ka.System.from_matrices(m.H0.real, m.mu.real)
    assert not s.driven and s.hamiltonian().K == 1
    r = ka.propagate(s, 2.0, "chebyshev", 1e-10)
    exact = expm(-2j * m.H0.real) @ s.psi0
    assert np.linalg.norm(r.state - exact) < 1e-9


def test_setting_the_field_after_construction():
    """``system.f = pulse`` (the tutorial does it) makes the system driven, as if
    the pulse had been given to the constructor; ``f = None`` undoes it."""
    m = build_driven_model(dim=32)
    s = ka.System.from_matrices(m.H0.real, m.mu.real)
    assert not s.driven
    s.f = m.f
    assert s.driven and s.K == 2 and s.couplings[0].f is m.f
    direct = ka.System.from_matrices(m.H0.real, m.mu.real, m.f)
    a, b = (ka.propagate(x, 3.0, "cf6_nw", 1e-8) for x in (s, direct))
    assert a.cost == b.cost and np.array_equal(a.state, b.state)
    s.f = None
    assert not s.driven and s.hamiltonian().K == 1


# --- spin chains ---------------------------------------------------------------------

def _pulse(t):
    return 0.8 * np.exp(-0.5 * (t - 2.0) ** 2) * np.sin(3.0 * t)


def test_spin_operators():
    n = 4
    assert spin.field(n, "z").shape == (16, 16)
    X, Y, Z = (spin.pauli(n, 1, a).toarray() for a in "xyz")
    assert np.allclose(X @ Y - Y @ X, 2j * Z)
    assert np.isrealobj(spin.field(n, "x").data) and np.iscomplexobj(spin.field(n, "y").data)
    H = spin.hamiltonian(n, "xxz", delta=0.5, dm=0.3).toarray()
    assert np.allclose(H, H.conj().T) and np.abs(H.imag).max() > 0
    assert np.isclose(spin.product_state(n, "neel") @ (spin.field(n, "z") @
                                                       spin.product_state(n, "neel")), 0.0)


def test_driven_ising_against_dop853():
    """``J sum zz + f(t) sum x``: H0 diagonal (declared so), mu not."""
    s = ka.System.spin_chain(6, "ising", f=_pulse, drive="x")
    assert s.h0_diagonal is not None and s.couplings[0].diagonal is None
    H0 = spin.hamiltonian(6, "ising")
    ref = _dop853(H0, [(spin.field(6, "x"), _pulse)], s.psi0, 4.0)
    for method in ("cf6_nw", "cf4_nw", "magnus4_nw", "cf6_sd"):
        r = ka.propagate(s, 4.0, method, 1e-8, reference=ref)
        assert r.error < 1e-7, (method, r.error)


def test_complex_hamiltonian_and_sigma_y_drive():
    """XXZ with a Dzyaloshinskii-Moriya term (complex H0), driven along y."""
    s = ka.System.spin_chain(6, "xxz", f=_pulse, drive="y", psi0="neel", delta=0.5, dm=0.3)
    assert s.hermitian and s.couplings[0].hermitian
    H0 = spin.hamiltonian(6, "xxz", delta=0.5, dm=0.3)
    ref = _dop853(H0, [(spin.field(6, "y"), _pulse)], s.psi0, 4.0)
    for method in ("cf6_nw", "magnus6_nw", "cf8_cheb"):
        r = ka.propagate(s, 4.0, method, 1e-8, reference=ref)
        assert r.error < 1e-7, (method, r.error)
    r = ka.propagate(s, 4.0, "trotter2", 0.005, reference=ref)
    assert r.error < 1e-3


def test_time_independent_spin_chain_against_expm():
    s = ka.System.spin_chain(6, "ising", h=0.7, psi0="neel")
    exact = expm(-3j * spin.hamiltonian(6, "ising", h=0.7).toarray()) @ s.psi0
    for method in ("chebyshev", "eig", "nw"):
        r = ka.propagate(s, 3.0, method, 1e-10)
        assert np.linalg.norm(r.state - exact) < 1e-8, method


def _switched_on(t):
    """Exactly zero before t = 1, smooth (C-infinity) after."""
    return 0.5 * np.sin(3.0 * t) * (np.exp(-1.0 / (t - 1.0)) if t > 1.0 else 0.0)


@pytest.mark.parametrize("method, every", [("cf6_nw", None), ("cf4_nw", 1)])
def test_steps_with_no_krylov_factor(method, every):
    """Diagonal H0 and a field that is exactly zero at first: every CFET factor
    is a phase there, and NW still runs (only the truncation limits tau).

    CF4 measures its truncation every 4 steps by default; the measurement at
    zero field extrapolates to zero while the field switches on, and the error
    ends at 5e-7 (docs/design.md, §10, question 8): hence ``every=1``.
    """
    s = ka.System.spin_chain(5, "ising", f=_switched_on, drive="x")
    ref = _dop853(spin.hamiltonian(5, "ising"), [(spin.field(5, "x"), _switched_on)],
                  s.psi0, 3.0)
    opts = {} if every is None else {"every": every}
    r = ka.propagate(s, 3.0, method, 1e-8, reference=ref, **opts)
    assert r.error < 1e-8
    assert any(m == 0 for m in r.ms)             # steps with no Krylov size


# --- molecules: several dipole components ------------------------------------------

WATER = "O 0 0 0; H 0 -0.757 0.586; H 0 0.757 0.586"


@pytest.fixture(scope="module")
def water():
    pyscf = pytest.importorskip("pyscf")
    return pyscf.gto.M(atom=WATER, basis="sto-3g", verbose=0)


def test_pyscf_field_set_afterwards(water):
    f = ka.gaussian_pulse(0.05, 0.4, 2.0, 4.0)
    late = ka.System.from_pyscf(water, ncore=1, axis="y")
    late.f = f
    now = ka.System.from_pyscf(water, f, ncore=1, axis="y")
    a, b = (ka.propagate(x, 6.0, "cf6_nw", 1e-8) for x in (late, now))
    assert a.cost == b.cost and np.array_equal(a.state, b.state)


def test_pyscf_axis_and_couplings_agree(water):
    f = ka.gaussian_pulse(0.05, 0.4, 2.0, 4.0)
    a = ka.System.from_pyscf(water, f, ncore=1, axis="y")
    b = ka.System.from_pyscf(water, ncore=1, couplings=[("y", f)])
    assert b.K == 2 and b.couplings[0].name == "y"
    assert np.allclose(a.dense("mu"), b.dense("mu"), atol=1e-14)
    ra, rb = (ka.propagate(x, 6.0, "cf6_nw", 1e-8) for x in (a, b))
    assert ra.cost == rb.cost and np.linalg.norm(ra.state - rb.state) < 1e-13


def test_pyscf_three_terms(water):
    fy = ka.gaussian_pulse(0.05, 0.4, 2.0, 4.0)
    fz = ka.gaussian_pulse(0.05, 0.4, 2.0, 4.6)
    s = ka.System.from_pyscf(water, ncore=1, couplings=[("y", fy), ("z", fz)])
    assert s.K == 3
    ref = ka.propagate(s, 6.0, "dop853", 1e-12).state
    H = s.hamiltonian()
    exact = _dop853(H.matrix(0, s.dim), [(s.dense(0), fy), (s.dense(1), fz)], s.psi0, 6.0)
    assert np.linalg.norm(ref - exact) < 1e-9
    r = ka.propagate(s, 6.0, "cf6_nw", 1e-8, every=1, reference=ref)
    assert r.error < 1e-8
    assert r.cost == r.trajectory.calls[0]          # one contract_2e per Krylov vector


def test_pyscf_components_sharing_a_field_are_one_term(water):
    f = ka.gaussian_pulse(0.05, 0.4, 2.0, 4.0)
    pair = ka.System.from_pyscf(water, ncore=1, couplings=[("y", f), ("z", f)])
    diag = ka.System.from_pyscf(water, ncore=1, couplings=[((0, 1, 1), f)])
    assert pair.K == 2 and diag.K == 2
    assert np.allclose(pair.dense("mu"), np.sqrt(2) * diag.dense("mu"), atol=1e-12)
    D = ka.dipole(water, (0, 1, 1))
    assert np.allclose(D, (ka.dipole(water, "y") + ka.dipole(water, "z")) / np.sqrt(2))
