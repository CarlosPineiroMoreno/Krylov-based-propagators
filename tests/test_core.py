"""The new core, composed by hand: Hamiltonian + CFET + Krylov + NW (docs/design.md)."""

import numpy as np
import pytest

import krylov_adaptive as ka
from krylov_adaptive.models.chain import build_driven_model, initial_state, reference_solution


def _hamiltonian(model, fold=True):
    e = np.linalg.eigvalsh(model.H0)
    shift = 0.5 * (e[0] + e[-1])
    H0, mu = model.H0, model.mu
    terms = [ka.Term(lambda v: H0 @ v, None, "H0", 1.0),
             ka.Term(lambda v: mu @ v, model.f, "mu", 0.0)]
    return ka.Hamiltonian(terms, shift, fold=(lambda a, b: (a * H0 + b * mu).__matmul__)
                          if fold else None)


@pytest.mark.parametrize("scheme", ["cf4", "cf6", "cf8"])
def test_composition_meets_tolerance(scheme):
    model = build_driven_model(dim=48)
    v0 = initial_state(model)
    ref = reference_solution(model, v0, 3.0)
    tr = ka.NW().run(_hamiltonian(model), v0, 3.0, ka.CFET(scheme), ka.Krylov(30), 1e-8)
    assert np.linalg.norm(tr.state - ref) < 1e-8
    assert tr.cost == tr.calls[0] == tr.steps[-1].cost      # products of H0


def test_composition_is_what_propagate_runs():
    s = ka.System.chain(dim=64)
    r = ka.propagate(s, 3.0, "cf6_nw", 1e-8)
    tr = ka.NW().run(s.hamiltonian(), s.psi0, 3.0, ka.CFET("cf6"), ka.Krylov(60), 1e-8)
    assert r.cost == tr.cost and r.steps == len(tr.steps)
    assert np.linalg.norm(r.state - tr.state) <= 1e-14


def test_fold_is_one_product_and_changes_nothing():
    model = build_driven_model(dim=48)
    v0 = initial_state(model)
    runs = [ka.NW().run(_hamiltonian(model, fold), v0, 3.0, ka.CFET("cf6"), ka.Krylov(30), 1e-8)
            for fold in (True, False)]
    assert runs[0].cost == runs[1].cost
    assert np.linalg.norm(runs[0].state - runs[1].state) < 1e-11
    assert runs[0].calls[1] < runs[1].calls[1]        # mu only inside the estimate words


def test_without_truncation_estimate_only_krylov_limits_tau():
    """truncation=None: all of tol to the exponentials; cheaper, and the CFET
    error is then uncontrolled (here still small, the field is weak)."""
    model = build_driven_model(dim=48)
    v0 = initial_state(model)
    H = _hamiltonian(model)
    with_est = ka.NW().run(H, v0, 3.0, ka.CFET("cf6"), ka.Krylov(30), 1e-8)
    without = ka.NW(truncation=None).run(H, v0, 3.0, ka.CFET("cf6"), ka.Krylov(30), 1e-8)
    assert without.per_estimate == 0 and not any(s.measured for s in without.steps)
    assert without.cost < with_est.cost


def test_exponent_cost_matches_counting():
    model = build_driven_model(dim=16)
    v = initial_state(model).astype(complex)
    for fold in (True, False):
        H = _hamiltonian(model, fold)
        e = ka.CFET("cf4").exponents(H, 1.0, 0.1)[0]
        H.reset()
        e.operator(H)(v)
        assert H.cost() == e.cost(H) == 1.0


def test_cfet_rejects_wrong_hamiltonian():
    model = build_driven_model(dim=16)
    H = ka.Hamiltonian([ka.Term(lambda v: model.H0 @ v, None, "H0", 1.0)])
    with pytest.raises(ValueError):
        ka.NW().run(H, initial_state(model), 1.0, ka.CFET("cf6"), ka.Krylov(30), 1e-8)


def test_shift_is_applied_by_the_hamiltonian():
    """Terms and fold are unshifted; letters and combinations carry the shift."""
    model = build_driven_model(dim=16)
    v = initial_state(model).astype(complex)
    a, b = 0.7, -0.3
    for fold in (True, False):
        H = _hamiltonian(model, fold)
        exact = a * (model.H0 @ v - H.shift * v) + b * (model.mu @ v)
        assert H.shift != 0.0
        assert np.allclose(H.combination(a, b)(v), exact, atol=1e-12)
        assert np.allclose(H.letters[0](v), model.H0 @ v - H.shift * v, atol=1e-12)
        assert np.allclose(H.letters[1](v), model.mu @ v, atol=1e-12)


# --- K terms: a circularly polarized laser, H0 + f_x(t) mu_x + f_y(t) mu_y ----------

def _circular(dim=48):
    """``mu_x`` the chain's dipole, ``mu_y`` a Hermitian operator that commutes
    with neither; the field rotates under a Gaussian envelope."""
    model = build_driven_model(dim=dim)
    rng = np.random.default_rng(3)
    M = rng.standard_normal((dim, dim))
    mu_y = (M + M.T) / np.linalg.norm(M + M.T, 2)
    env = lambda t: np.exp(-0.5 * (t - 2.5) ** 2)                  # noqa: E731
    fx = lambda t: env(t) * np.cos(4.0 * (t - 2.5))                 # noqa: E731
    fy = lambda t: env(t) * np.sin(4.0 * (t - 2.5))                 # noqa: E731
    return model.H0, [(model.mu, fx), (mu_y, fy)]


def _hamiltonian_k(H0, fields, fold=True):
    e = np.linalg.eigvalsh(H0)
    terms = [ka.Term(lambda v: H0 @ v, None, "H0", 1.0)]
    terms += [ka.Term(lambda v, m=m: m @ v, f, f"mu{d}", 0.0)
              for d, (m, f) in enumerate(fields)]
    mats = [H0] + [m for m, _ in fields]
    folded = (lambda *w: sum(wk * m for wk, m in zip(w, mats)).__matmul__) if fold else None
    return ka.Hamiltonian(terms, 0.5 * (e[0] + e[-1]), fold=folded)


@pytest.mark.parametrize("fold", [True, False])
@pytest.mark.parametrize("scheme", ["cf4", "cf6"])
def test_circular_polarization_three_terms(scheme, fold):
    from scipy.integrate import solve_ivp
    H0, fields = _circular()
    v0 = np.linalg.eigh(H0)[1][:, 0].astype(complex)

    def rhs(t, y):
        return -1j * (H0 @ y + sum(f(t) * (m @ y) for m, f in fields))
    ref = solve_ivp(rhs, (0.0, 3.0), v0, method="DOP853", rtol=1e-12, atol=1e-12).y[:, -1]

    # every=1: with the default schedule CF6 measures every 20 steps, and this
    # run has ~15, so the one measurement is at t = 0 where the field is off.
    H = _hamiltonian_k(H0, fields, fold)
    tr = ka.NW(every=1).run(H, v0, 3.0, ka.CFET(scheme), ka.Krylov(30), 1e-8)
    assert np.linalg.norm(tr.state - ref) < 1e-8
    assert tr.cost == tr.calls[0]                  # still products of H0 only
    assert any(s.measured for s in tr.steps)


def test_a_field_component_that_is_off_changes_nothing():
    """K = 3 with ``f_y = 0`` is the K = 2 run: same words, steps and cost."""
    model = build_driven_model(dim=48)
    v0 = initial_state(model)
    _, fields = _circular()
    for fold in (True, False):
        two = _hamiltonian_k(model.H0, [(model.mu, model.f)], fold)
        three = _hamiltonian_k(model.H0, [(model.mu, model.f), (fields[1][0], lambda t: 0.0)],
                               fold)
        a, b = (ka.NW().run(H, v0, 3.0, ka.CFET("cf6"), ka.Krylov(30), 1e-8)
                for H in (two, three))
        assert a.cost == b.cost and len(a.steps) == len(b.steps)
        assert np.linalg.norm(a.state - b.state) < 1e-13


def test_bch_words_with_three_letters():
    """The words of ``E`` match ``log(prod exp) - Omega`` computed densely, to
    the first neglected order ``tau^(p+2)``."""
    from scipy.linalg import expm, logm

    from krylov_adaptive.algebra import WordOperator, bch_error_words
    from krylov_adaptive.algebra.dense import magnus_terms
    rng = np.random.default_rng(5)
    mats = []
    for _ in range(3):
        M = rng.standard_normal((6, 6))
        mats.append((M + M.T) / 4)
    coeffs = [None, lambda t: np.cos(3 * t), lambda t: np.sin(2 * t) + 0.5]
    H = ka.Hamiltonian([ka.Term(lambda v, m=m: m @ v, c) for m, c in zip(mats, coeffs)])
    sch = ka.CFET("cf4")
    gaps = []
    for tau in (0.1, 0.05):
        exps = sch.exponents(H, 0.3, tau)
        words = bch_error_words([e.weights for e in exps], coeffs, 0.3, tau, sch.order + 1)
        E_words = WordOperator(words, [m.__matmul__ for m in mats])(np.eye(6, dtype=complex))
        P = np.eye(6, dtype=complex)
        for e in exps:                                     # first acts first
            P = expm(-1j * tau * sum(w * m for w, m in zip(e.weights, mats))) @ P
        omega = sum(magnus_terms(mats, coeffs, 0.3, tau, 8, degree=10))
        gaps.append(np.linalg.norm(E_words - (logm(P) - omega)))
    assert gaps[1] < gaps[0] / 2 ** 5.5                   # ~ tau^6 = tau^(p+2)


# --- phase 2: Magnus on the same core ------------------------------------------------

@pytest.mark.parametrize("method, scheme", [
    ("magnus4_nw", lambda: ka.MagnusConjugated()),
    ("magnus4w_nw", lambda: ka.Magnus(4)),
    ("magnus6_nw", lambda: ka.Magnus(6))])
def test_magnus_composition_is_what_propagate_runs(method, scheme):
    s = ka.System.chain(dim=64)
    r = ka.propagate(s, 3.0, method, 1e-8)
    tr = ka.NW(remeasure=None).run(s.hamiltonian(), s.psi0, 3.0, scheme(), ka.Krylov(60), 1e-8)
    assert r.cost == tr.cost and r.steps == len(tr.steps)
    assert np.linalg.norm(r.state - tr.state) <= 1e-14


@pytest.mark.parametrize("scheme", [lambda: ka.MagnusConjugated(), lambda: ka.Magnus(4),
                                    lambda: ka.Magnus(6)])
def test_magnus_meets_tolerance(scheme):
    model = build_driven_model(dim=48)
    v0 = initial_state(model)
    ref = reference_solution(model, v0, 3.0)
    tr = ka.NW().run(_hamiltonian(model), v0, 3.0, scheme(), ka.Krylov(30), 1e-8)
    assert np.linalg.norm(tr.state - ref) < 1e-8
    assert any(s.measured for s in tr.steps)


def test_conjugated_costs_one_product_per_vector():
    model = build_driven_model(dim=48)
    tr = ka.NW().run(_hamiltonian(model), initial_state(model), 3.0, ka.MagnusConjugated(),
                     ka.Krylov(30), 1e-8)
    assert tr.per_vector == 1.0
    assert tr.calls[1] > 0                     # the Taylor factors apply mu


def test_magnus_words_with_three_terms():
    """Magnus has no K = 2 assumption: circular polarization against DOP853."""
    from scipy.integrate import solve_ivp
    H0, fields = _circular()
    v0 = np.linalg.eigh(H0)[1][:, 0].astype(complex)

    def rhs(t, y):
        return -1j * (H0 @ y + sum(f(t) * (m @ y) for m, f in fields))
    ref = solve_ivp(rhs, (0.0, 3.0), v0, method="DOP853", rtol=1e-12, atol=1e-12).y[:, -1]
    tr = ka.NW(every=1).run(_hamiltonian_k(H0, fields), v0, 3.0, ka.Magnus(4),
                            ka.Krylov(30), 1e-8)
    assert np.linalg.norm(tr.state - ref) < 1e-8


def test_magnus_conjugated_needs_two_terms():
    H0, fields = _circular(dim=16)
    with pytest.raises(ValueError):
        ka.NW().run(_hamiltonian_k(H0, fields), np.eye(16)[0] + 0j, 1.0,
                    ka.MagnusConjugated(), ka.Krylov(30), 1e-8)


def test_magnus_orders():
    assert [ka.Magnus(p).order for p in (2, 4, 6, 8)] == [2, 4, 6, 8]
    assert [ka.Magnus(p).n_terms for p in (2, 4, 6, 8)] == [1, 2, 4, 6]
    assert ka.Magnus(terms=3).order == 4
    with pytest.raises(ValueError):
        ka.Magnus(5)


# --- phase 3: step doubling and Chebyshev on the same core ---------------------------

@pytest.mark.parametrize("method, exponential", [
    ("cf4_sd", lambda: ka.Krylov(60)), ("cf6_sd", lambda: ka.Krylov(60)),
    ("cf8_cheb", lambda: ka.Chebyshev())])
def test_doubling_composition_is_what_propagate_runs(method, exponential):
    s = ka.System.chain(dim=64)
    r = ka.propagate(s, 3.0, method, 1e-8)
    tr = ka.StepDoubling().run(s.hamiltonian(centre=False), s.psi0, 3.0,
                               ka.CFET(method[:3]), exponential(), 1e-8)
    assert r.cost == tr.cost and r.steps == len(tr.steps)
    assert np.linalg.norm(r.state - tr.state) <= 1e-14


@pytest.mark.parametrize("centre", [True, False])
@pytest.mark.parametrize("exponential", [lambda: ka.Krylov(60), lambda: ka.Chebyshev()])
def test_doubling_meets_tolerance(exponential, centre):
    s = ka.System.chain(dim=64)
    ref = ka.reference_state(s, 3.0)
    tr = ka.StepDoubling().run(s.hamiltonian(centre=centre), s.psi0, 3.0, ka.CFET("cf6"),
                               exponential(), 1e-8)
    assert np.linalg.norm(tr.state - ref) < 1e-8


def test_doubling_with_magnus_and_three_terms():
    """Step doubling takes any scheme: Magnus-4 conjugated, and CF6 with K = 3."""
    model = build_driven_model(dim=48)
    v0 = initial_state(model)
    ref = reference_solution(model, v0, 3.0)
    tr = ka.StepDoubling().run(_hamiltonian(model), v0, 3.0, ka.MagnusConjugated(),
                               ka.Krylov(30), 1e-8)
    assert np.linalg.norm(tr.state - ref) < 1e-8

    from scipy.integrate import solve_ivp
    H0, fields = _circular()
    v0 = np.linalg.eigh(H0)[1][:, 0].astype(complex)

    def rhs(t, y):
        return -1j * (H0 @ y + sum(f(t) * (m @ y) for m, f in fields))
    ref = solve_ivp(rhs, (0.0, 3.0), v0, method="DOP853", rtol=1e-12, atol=1e-12).y[:, -1]
    tr = ka.StepDoubling().run(_hamiltonian_k(H0, fields), v0, 3.0, ka.CFET("cf6"),
                               ka.Krylov(30), 1e-8)
    assert np.linalg.norm(tr.state - ref) < 1e-8


def test_chebyshev_bounds_follow_the_shift():
    s = ka.System.chain(dim=32)
    a, b = 0.7, 0.3
    lo0, hi0 = s.hamiltonian(centre=False).bounds_of(a, b)
    H = s.hamiltonian()
    lo, hi = H.bounds_of(a, b)
    assert np.isclose(lo, lo0 - a * H.shift) and np.isclose(hi, hi0 - a * H.shift)


def test_fixed_step():
    model = build_driven_model(dim=48)
    v0 = initial_state(model)
    ref = reference_solution(model, v0, 3.0)
    tr = ka.Fixed(0.05).run(_hamiltonian(model), v0, 3.0, ka.CFET("cf6"), ka.Krylov(30))
    assert len(tr.steps) == 60
    assert np.linalg.norm(tr.state - ref) < 1e-8


# --- phase 4: splittings, Dense, time-independent H ----------------------------------

@pytest.mark.parametrize("method, name", [("trotter1", "lie"), ("trotter2", "strang")])
def test_trotter_is_splitting_dense_fixed(method, name):
    """trotter* runs in the eigenbasis of H0 (H0 factors are phases); the same
    splitting in the original basis (Dense for both terms) agrees to round-off."""
    from krylov_adaptive.models.representations import eigenbasis
    s = ka.System.chain(dim=64)
    r = ka.propagate(s, 3.0, method, 0.05)
    H, into, out = eigenbasis(s)
    tr = ka.Fixed(0.05).run(H, into(s.psi0), 3.0, ka.Splitting(name), ka.Dense())
    assert r.cost == r.steps == len(tr.steps) == 60
    assert np.linalg.norm(r.state - out(tr.state)) <= 1e-14
    plain = ka.Fixed(0.05).run(s.hamiltonian(centre=False), s.psi0, 3.0, ka.Splitting(name),
                               ka.Dense())
    assert np.linalg.norm(r.state - plain.state) <= 1e-12


def test_strang_is_second_order():
    s = ka.System.chain(dim=32)
    ref = ka.reference_state(s, 2.0, verbose=False)
    e = [np.linalg.norm(ka.propagate(s, 2.0, "trotter2", dt).state - ref) for dt in (0.02, 0.01)]
    assert 3.5 < e[0] / e[1] < 4.5


def _free(dim=40, seed=1):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((dim, dim))
    return ka.System.from_matrices((A + A.T) / 2, psi0=rng.standard_normal(dim))


def test_time_independent_methods_agree():
    from scipy.linalg import expm
    s = _free()
    exact = expm(-2j * s.dense("H0")) @ s.psi0
    assert ka.propagate(s, 2.0).method == "chebyshev"               # the default
    for m in ("chebyshev", "eig", "nw", "phipm"):
        assert np.linalg.norm(ka.propagate(s, 2.0, m, 1e-10).state - exact) < 1e-9, m
    assert ka.propagate(s, 2.0, "eig").cost == 0


@pytest.mark.parametrize("method", ["chebyshev", "eig"])
def test_output_times(method):
    from scipy.linalg import expm
    s = _free()
    times = [0.5, 1.2, 2.0]
    r = ka.propagate(s, 2.0, method, 1e-10, times=times)
    for t, v in zip(times, r.states):
        assert np.linalg.norm(v - expm(-1j * t * s.dense("H0")) @ s.psi0) < 1e-9
    assert np.allclose(r.taus, np.diff([0.0] + times))


@pytest.mark.parametrize("method", ["chebyshev", "eig"])
def test_imaginary_time_finds_the_ground_state(method):
    s = _free()
    e, V = np.linalg.eigh(s.dense("H0"))
    r = ka.propagate(s, 30.0, method, 1e-12, factor=-1)
    assert abs(abs(np.vdot(V[:, 0], r.state)) - 1) < 1e-8
    assert abs(np.linalg.norm(r.state) - 1) < 1e-12


def test_custom_composition_through_propagate():
    s = ka.System.chain(dim=64)
    ref = ka.reference_state(s, 3.0, verbose=False)
    r = ka.propagate(s, 3.0, scheme=ka.MagnusConjugated(), exponential=ka.Krylov(30),
                     controller=ka.StepDoubling(), tol=1e-8, reference=ref)
    assert r.method == "custom" and r.error < 1e-8
    with pytest.raises(ValueError):
        ka.propagate(s, 3.0, "cf6_nw", scheme=ka.CFET("cf6"))


def test_exact_needs_a_time_independent_h():
    s = ka.System.chain(dim=16)
    with pytest.raises(ValueError):
        ka.Single().run(s.hamiltonian(), s.psi0, 1.0, ka.Exact(), ka.Chebyshev(), 1e-8)
    with pytest.raises(ValueError):
        ka.propagate(s, 1.0, "chebyshev")


# --- phase 5: Arnoldi, non-Hermitian H, Doubling, Magnus precompute, measured weights --

def test_arnoldi_is_lanczos_on_hermitian_input():
    rng = np.random.default_rng(5)
    A = rng.standard_normal((60, 60)) + 1j * rng.standard_normal((60, 60))
    A = A + A.conj().T
    v = rng.standard_normal(60) + 0j
    lan = ka.KrylovBasis(A.__matmul__, v, 20).get(20)
    arn = ka.ArnoldiBasis(A.__matmul__, v, 20).get(20)
    for tau in (0.05, 0.2):
        (x1, e1), (x2, e2) = (ka.sil_step(d, tau) for d in (lan, arn))
        assert np.linalg.norm(x1 - x2) < 1e-12 and np.isclose(e1, e2, rtol=1e-6)

    s = ka.System.chain(dim=64)
    runs = [ka.propagate(s, 3.0, scheme=ka.CFET("cf6"), exponential=ka.Krylov(40, method=m),
                         controller=ka.NW(), tol=1e-8) for m in ("lanczos", "arnoldi")]
    assert runs[0].steps == runs[1].steps and runs[0].cost == runs[1].cost
    assert np.linalg.norm(runs[0].state - runs[1].state) < 1e-11


def test_absorbing_potential_uses_arnoldi_and_keeps_the_norm():
    """``H0 - i W`` is not Hermitian: Krylov picks Arnoldi, nothing renormalizes,
    and Chebyshev refuses."""
    from scipy.integrate import solve_ivp
    m = build_driven_model(dim=48)
    W = np.diag(0.2 * np.linspace(0.0, 1.0, 48) ** 4)
    H0 = m.H0.real - 1j * W
    psi0 = np.linalg.eigh(m.H0.real)[1][:, 0]
    s = ka.System.from_matrices(H0, m.mu.real, m.f, psi0=psi0)
    assert not s.hermitian and not s.hamiltonian().is_hermitian()
    ref = solve_ivp(lambda t, y: -1j * (H0 @ y + m.f(t) * (m.mu.real @ y)), (0.0, 3.0),
                    psi0.astype(complex), method="DOP853", rtol=1e-12, atol=1e-12).y[:, -1]
    assert np.linalg.norm(ref) < 0.99
    for method in ("cf6_nw", "cf4_sd"):
        r = ka.propagate(s, 3.0, method, 1e-8, reference=ref)
        assert r.error < 1e-7, (method, r.error)
    with pytest.raises(ValueError):
        ka.propagate(s, 3.0, "cf8_cheb", 1e-8)


@pytest.mark.parametrize("tau", [0.3, 0.6])
def test_doubling_estimate_agrees_with_bch(tau):
    model = build_driven_model(dim=48)
    H, v = _hamiltonian(model), initial_state(model)
    scheme = ka.CFET("cf6")
    exps = scheme.exponents(H, 2.3, tau)
    bch, _ = ka.BCH().measure(H, scheme, exps, 2.3, tau, v)
    dbl, cost = ka.Doubling().measure(H, scheme, exps, 2.3, tau, v, tol=1e-12,
                                      select=ka.Select(ka.Krylov(40)))
    assert 0.5 < dbl / bch < 2.0 and cost > 0


def test_nw_with_the_doubling_estimate():
    s = ka.System.chain(dim=64)
    ref = ka.reference_state(s, 3.0, verbose=False)
    r = ka.propagate(s, 3.0, "cf6_nw", 1e-8, truncation=ka.Doubling(), reference=ref)
    assert r.error < 1e-8


def test_magnus_precompute_is_magnus():
    s = ka.System.chain(dim=48)
    words, dense = (ka.propagate(s, 3.0, "magnus6_nw", 1e-8, precompute=p)
                    for p in (False, True))
    assert words.steps == dense.steps
    assert np.linalg.norm(words.state - dense.state) < 1e-11
    assert dense.trajectory.per_vector == 1 < words.trajectory.per_vector
    assert dense.cost < words.cost


def test_magnus_precompute_with_three_terms():
    H0, fields = _circular(dim=24)
    s = ka.System.from_matrices(H0, couplings=fields)
    runs = [ka.propagate(s, 3.0, scheme=ka.Magnus(4, precompute=p), exponential=ka.Krylov(30),
                         controller=ka.NW(every=1), tol=1e-8) for p in (False, True)]
    assert np.linalg.norm(runs[0].state - runs[1].state) < 1e-11


def test_measured_weights():
    s = ka.System.n2_cation(ncas=7, pulse="uv")
    H = s.hamiltonian(weights="measured")
    assert H.weights[0] == 1.0 and 0.0 < H.weights[1] < 1.0
    r = ka.propagate(s, 20.0, "cf6_nw", 1e-6, weights="measured")
    assert isinstance(r.cost, float) and r.cost > r.trajectory.calls[0]
