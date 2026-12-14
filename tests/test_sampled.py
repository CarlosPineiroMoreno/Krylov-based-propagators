"""Phase 8: a time-dependent operator A(t) that is not a sum of terms (design §6.4)."""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.linalg import expm

import krylov_adaptive as ka
from krylov_adaptive.controllers.truncation import BCH, Doubling, NextMagnusTerm
from krylov_adaptive.models.chain import build_driven_model, reference_solution
from krylov_adaptive.sampled import gauss_legendre, nodes_for

T = 3.0


def _matrix(op, n):
    return np.column_stack([op(e) for e in np.eye(n, dtype=complex)])


def _moving(n=24):
    """A tight-binding chain with a Gaussian well that moves across it:
    ``V_i(t) = -2 exp(-((i - c(t)) / 2)^2)``, not a finite sum c_k(t) H_k."""
    hop = -np.eye(n, k=1) - np.eye(n, k=-1)
    i = np.arange(n)

    def A(t):
        c = 6.0 + 1.5 * t + 0.8 * np.sin(2.0 * t)
        return hop + np.diag(-2.0 * np.exp(-((i - c) / 2.0) ** 2))
    return A


def _exact(A, psi, t0, t1, tol=1e-13):
    tr = solve_ivp(lambda t, y: -1j * (A(t) @ y), (t0, t1), psi.astype(complex),
                   method="DOP853", rtol=tol, atol=tol)
    return tr.y[:, -1]


@pytest.fixture(scope="module")
def chain():
    s = ka.System.chain(dim=32)
    m = build_driven_model(dim=32)
    return s, m, reference_solution(m, s.psi0, T, 1e-13, 1e-13)


@pytest.fixture(scope="module")
def moving():
    A = _moving()
    s = ka.System.from_function(A)
    return s, A, _exact(A, s.psi0, 0.0, T)


# --- the same physics, separable and as A(t) ---------------------------------------

@pytest.mark.parametrize("method", ["cf4_nw", "cf6_nw", "magnus4w_nw", "magnus6_nw",
                                    "cf6_sd"])
def test_separable_given_as_a_function(chain, method):
    s, m, ref = chain
    H0, mu, f = m.H0.real, m.mu.real, m.f
    for A in (lambda t: H0 + f(t) * mu,                                   # matrix
              lambda t: sp.csr_matrix(H0 + f(t) * mu),                    # sparse
              lambda t, a=None: (lambda v, c=f(t): H0 @ v + c * (mu @ v))):  # operator
        sf = ka.System.from_function(A, psi0=s.psi0)
        r = ka.propagate(sf, T, method, 1e-8, reference=ref)
        assert r.error < 1e-7, (method, str(r))


def test_separable_part_plus_a_function(chain):
    s, m, ref = chain
    H0, mu, f = m.H0.real, m.mu.real, m.f
    sf = ka.System.from_function(lambda t: f(t) * mu, H0=H0, psi0=s.psi0)
    assert sf.K == 2 and sf.driven
    r = ka.propagate(sf, T, "cf6_nw", 1e-8, reference=ref)
    assert r.error < 1e-7, str(r)


def test_dop853_evaluates_A(chain, moving):
    s, m, ref = chain
    sf = ka.System.from_function(lambda t: m.H0.real + m.f(t) * m.mu.real, psi0=s.psi0)
    assert ka.propagate(sf, T, "dop853", 1e-11, reference=ref).error < 1e-8
    sm, A, ref_m = moving
    r = ka.propagate(sm, T, "dop853", 1e-11, reference=ref_m)
    assert r.error < 1e-8 and r.cost > 0


# --- a genuinely non-separable A(t) -----------------------------------------------

@pytest.mark.parametrize("method", ["cf4_nw", "cf6_nw", "cf8_nw", "magnus4w_nw",
                                    "magnus6_nw", "cf4_sd", "cf6_sd", "cf8_sd"])
def test_moving_well_meets_tol(moving, method):
    s, A, ref = moving
    r = ka.propagate(s, T, method, 1e-8, reference=ref)
    assert r.error < 1e-8, str(r)


@pytest.mark.parametrize("method, estimate", [("cf4_nw", BCH()), ("cf6_nw", BCH()),
                                              ("magnus4w_nw", NextMagnusTerm())])
def test_moving_well_with_word_estimates(moving, method, estimate):
    """On request, with p/2 + 1 nodes (and the first step re-measured once tau
    has fallen below half the measured one)."""
    s, A, ref = moving
    r = ka.propagate(s, T, method, 1e-8, reference=ref, truncation=estimate)
    assert r.error < 1e-8, str(r)


def test_word_estimates_refuse_too_many_letters(moving):
    s, A, _ = moving
    with pytest.raises(ValueError, match="too many"):
        ka.propagate(s, 1.0, "cf8_nw", 1e-6, truncation=BCH())


def test_moving_well_as_operator(moving):
    s, A, ref = moving
    so = ka.System.from_function(lambda t: (lambda v, M=A(t): M @ v), psi0=s.psi0)
    for method in ("cf6_nw", "magnus4w_nw"):
        r = ka.propagate(so, T, method, 1e-8, reference=ref)
        assert r.error < 1e-7, str(r)


def test_chebyshev_needs_bounds(moving):
    s, A, ref = moving
    with pytest.raises(ValueError, match="bounds"):
        ka.propagate(s, T, "cf8_cheb", 1e-8)
    sb = ka.System.from_function(A, psi0=s.psi0, bounds=(-4.5, 2.5))
    assert ka.propagate(sb, T, "cf8_cheb", 1e-8, reference=ref).error < 1e-7


@pytest.mark.parametrize("scheme, expected", [("cf4", 4), ("cf6", 6), ("magnus4", 4),
                                              ("magnus6", 6)])
def test_orders_with_fixed_steps(moving, scheme, expected):
    """With p/2 nodes (Fixed: no estimate) the order is kept."""
    s, A, _ = moving
    t_end = 1.0
    ref = _exact(A, s.psi0, 0.0, t_end)
    sch = (ka.CFET(scheme) if scheme.startswith("cf")
           else ka.Magnus(int(scheme[-1])))
    dts = [0.25, 0.125, 0.0625]
    errs = []
    for dt in dts:
        r = ka.propagate(s, t_end, scheme=sch, exponential=ka.Krylov(m_max=24),
                         controller=ka.Fixed(dt, tol_each=1e-15), reference=ref)
        errs.append(r.error)
    slopes = np.diff(np.log(errs)) / np.diff(np.log(dts))
    assert np.all(np.abs(slopes - expected) < 0.6), (scheme, errs, slopes)


# --- nodes, and what the estimate sees ---------------------------------------------

def test_nodes_rule():
    assert nodes_for(6, BCH()) == 4 and nodes_for(6, Doubling()) == 3
    assert nodes_for(4, NextMagnusTerm()) == 3 and nodes_for(8, None) == 4
    with pytest.raises(ValueError):
        nodes_for(None)


def test_controller_sets_the_nodes(moving):
    s, A, _ = moving
    H = s.hamiltonian()
    ka.NW(truncation=BCH()).run(H, s.psi0, 0.5, ka.CFET("cf4"), ka.Krylov(), 1e-6)
    assert H.q == 3                       # words: p/2 + 1
    ka.NW().run(H, s.psi0, 0.5, ka.CFET("cf4"), ka.Krylov(), 1e-6)
    assert H.q == 2                       # the default for A(t) is Doubling: p/2
    # CF6 reads four moments: never fewer nodes, whatever the estimate
    ka.NW(truncation=Doubling()).run(H, s.psi0, 0.5, ka.CFET("cf6"), ka.Krylov(), 1e-6)
    assert H.q == 4
    ka.NW(truncation=Doubling()).run(H, s.psi0, 0.5, ka.Magnus(6), ka.Krylov(), 1e-6)
    assert H.q == 3
    ka.StepDoubling().run(H, s.psi0, 0.5, ka.CFET("cf4"), ka.Krylov(), 1e-6)
    assert H.q == 2
    s2 = ka.System.from_function(A, psi0=s.psi0, nodes=5)
    H2 = s2.hamiltonian()
    ka.NW().run(H2, s2.psi0, 0.5, ka.CFET("cf6"), ka.Krylov(), 1e-6)
    assert H2.q == 5


def test_legendre_letters_interpolate(moving):
    s, A, _ = moving
    H = s.hamiltonian(centre=False)
    H.nodes = H.q = 4
    t, tau = 0.7, 0.3
    Hs = H.on(t, tau)
    n = s.dim
    x, _ = gauss_legendre(4)
    for xl in x:                       # the interpolant is exact at the nodes
        M = sum((1.0 if c is None else c(t + xl * tau)) * _matrix(L, n)
                for c, L in zip(Hs.coefficients, Hs.letters))
        assert np.abs(M - A(t + xl * tau)).max() < 1e-12
    assert Hs.letter_degree == list(range(len(Hs.letters)))
    assert H.on(t, tau) is Hs           # cached: A is not evaluated twice


def test_estimate_needs_one_more_node(moving):
    """BCH against the true one-step error of CF4: with p/2 + 1 nodes the
    estimate follows the error; with p/2 it compares against the wrong Magnus."""
    s, A, _ = moving
    t, tau = 1.0, 0.4
    v = _exact(A, s.psi0, 0.0, t)
    true = None
    ratios = {}
    for q in (2, 3):
        H = s.hamiltonian(centre=False)
        H.nodes = H.q = q
        Hs = H.on(t, tau)
        sch = ka.CFET("cf4")
        exps = sch.exponents(Hs, t, tau)
        x = v
        for e in exps:
            x = expm(-1j * tau * _matrix(e.operator(Hs), s.dim)) @ x
        err = np.linalg.norm(x - _exact(A, v, t, t + tau))
        true = err if true is None else true
        est, _ = BCH().measure(Hs, sch, exps, t, tau, v)
        ratios[q] = est / err
    assert 0.5 < ratios[3] < 2.0, ratios


# --- the review's formulas (Blanes, Casas, Oteo, Ros, Phys. Rep. 470 (2009)) --------

def _random_A(n=5, seed=1):
    rng = np.random.default_rng(seed)
    B = [rng.standard_normal((n, n)) for _ in range(3)]
    B = [(b + b.T) / 2 for b in B]
    return lambda t: B[0] + np.sin(1.3 * t) * B[1] + np.cos(0.7 * t) ** 2 * t * B[2]


def test_cf4_is_review_eq_295():
    A = _random_A()
    s = ka.System.from_function(A, nodes=2)
    H = s.hamiltonian(centre=False)
    H.q = 2
    t, h = 0.3, 0.2
    Hs = H.on(t, h)
    U = np.eye(5, dtype=complex)
    for e in ka.CFET("cf4").exponents(Hs, t, h):
        U = expm(-1j * h * _matrix(e.operator(Hs), 5)) @ U
    c = np.sqrt(3) / 6
    A1, A2 = A(t + (0.5 - c) * h), A(t + (0.5 + c) * h)
    r1, r2 = 0.25 + c, 0.25 - c
    ref = expm(-1j * h * (r2 * A1 + r1 * A2)) @ expm(-1j * h * (r1 * A1 + r2 * A2))
    assert np.abs(U - ref).max() < 1e-12


def test_magnus4_is_review_eq_254():
    A = _random_A()
    s = ka.System.from_function(A, nodes=2)
    H = s.hamiltonian(centre=False)
    H.q = 2
    t, h = 0.3, 0.2
    Hs = H.on(t, h)
    (e,) = ka.Magnus(4).exponents(Hs, t, h)
    omega = -1j * h * _matrix(e.operator(Hs), 5)
    c = np.sqrt(3) / 6
    A1, A2 = -1j * A(t + (0.5 - c) * h), -1j * A(t + (0.5 + c) * h)
    ref = h / 2 * (A1 + A2) - np.sqrt(3) * h ** 2 / 12 * (A1 @ A2 - A2 @ A1)
    assert np.abs(omega - ref).max() < 1e-12


def test_magnus_drops_the_moments_above_its_order():
    """With 3 nodes Magnus(4) keeps the words of L0 and L1 only (order 4) and
    hands the rest to its estimate."""
    A = _random_A()
    s = ka.System.from_function(A)
    H = s.hamiltonian(centre=False)
    H.q = 3
    t, h = 0.3, 0.2
    Hs = H.on(t, h)
    sch = ka.Magnus(4)
    (e,) = sch.exponents(Hs, t, h)
    assert all(2 not in w for w in e.words)
    assert any(2 in w for w in sch.truncation_words(Hs, t, h))


# --- refusals and cost ---------------------------------------------------------------

def test_magnus4_nw_falls_back_to_words(moving, chain):
    """magnus4_nw on what is not H0 + f(t) mu: Magnus 4 with words, as magnus4w_nw."""
    s, A, ref = moving
    r = ka.propagate(s, T, "magnus4_nw", 1e-8, reference=ref)
    w = ka.propagate(s, T, "magnus4w_nw", 1e-8, reference=ref)
    assert r.error < 1e-8 and (r.steps, r.cost) == (w.steps, w.cost)
    sc, m, ref_c = chain                    # the same chain as A(t)
    sf = ka.System.from_function(lambda t: m.H0.real + m.f(t) * m.mu.real, psi0=sc.psi0)
    assert ka.propagate(sf, T, "magnus4_nw", 1e-8, reference=ref_c).error < 1e-7
    with pytest.raises(ValueError):         # the scheme itself still refuses
        ka.propagate(s, T, scheme=ka.MagnusConjugated(), exponential=ka.Krylov(),
                     controller=ka.NW(), tol=1e-8)


@pytest.mark.parametrize("method", ["split4_eig", "trotter2", "split4_dense"])
def test_refused(moving, method):
    s, _, _ = moving
    with pytest.raises(ValueError):
        ka.propagate(s, 1.0, method, 1e-6)


def test_precompute_refused(moving):
    s, _, _ = moving
    with pytest.raises(ValueError, match="precompute"):
        ka.propagate(s, 1.0, "magnus6_nw", 1e-6, precompute=True)


def test_products_counted(moving):
    s, A, _ = moving
    r = ka.propagate(s, 1.0, "cf6_nw", 1e-6)
    tr = r.trajectory
    assert tr.calls == [r.cost] and r.cost > 0
    so = ka.System.from_function(lambda t: (lambda v, M=A(t): M @ v), psi0=s.psi0)
    ro = ka.propagate(so, 1.0, "cf6_sd", 1e-6)
    rm = ka.propagate(s, 1.0, "cf6_sd", 1e-6)
    # an operator applies its q = 4 nodal values per Krylov vector (CF6 reads four
    # moments), a matrix their sum once
    assert abs(ro.steps - rm.steps) <= 1
    assert 3.5 < ro.cost / rm.cost < 4.5


def test_fixed_options(moving):
    s, A, ref = moving
    r = ka.propagate(s, T, "cf6_nw", 1e-8, fixed_dimension=12, reference=ref)
    assert r.error < 1e-6 and set(r.ms) == {12}
    r = ka.propagate(s, T, "cf6_nw", 1e-10, fixed_time_step=0.05, reference=ref)
    assert r.steps == 60 and r.error < 1e-7


def test_magnus4_nw_with_two_fields(chain):
    """K = 3 (two field components) is not H0 + f mu either: words, at tol."""
    s, m, _ = chain
    H0, mu = m.H0.real, m.mu.real
    mu2 = np.diag(np.linspace(-1.0, 1.0, s.dim))
    g = lambda t: 0.3 * np.sin(2.0 * t)                       # noqa: E731
    s2 = ka.System.from_matrices(H0, couplings=[(mu, m.f), (mu2, g)], psi0=s.psi0)
    ref = ka.propagate(s2, T, "dop853", 1e-12).state
    r = ka.propagate(s2, T, "magnus4_nw", 1e-8, reference=ref)
    assert r.error < 1e-7, str(r)
