"""Phase 7a: EigenBasis(M), Yoshida splittings, split*_eig, cf6_eig, split4_dense.

docs/design.md, §6.2 and §9.  Small systems: seconds on one core.
"""

import warnings

import numpy as np
import pytest

import krylov_adaptive as ka

T = 3.0


@pytest.fixture(scope="module")
def chain():
    s = ka.System.chain(dim=48)
    ref = ka.propagate(s, T, "dop853", 1e-13).state
    return s, ref


def _fixed(s, name, dt, basis=None):
    return ka.propagate(s, T, scheme=ka.Splitting(name), exponential=ka.Dense(),
                        controller=ka.Fixed(dt), basis=basis or ka.EigenBasis()).state


@pytest.mark.parametrize("name, order, dts", [("strang", 2, (0.04, 0.02)),
                                              ("yoshida4", 4, (0.1, 0.05)),
                                              ("yoshida6", 6, (0.3, 0.15))])
def test_order_of_each_splitting(chain, name, order, dts):
    s, ref = chain
    e = [np.linalg.norm(_fixed(s, name, dt) - ref) for dt in dts]
    assert e[1] > 1e-11                                  # above the reference's error
    assert abs(np.log2(e[0] / e[1]) - order) < 0.4


def test_merged_factors():
    """Adjacent H_0 half steps merge: Yoshida 4 is 7 factors with K = 2, Yoshida 6 is 15."""
    H = ka.System.chain(dim=8).hamiltonian()
    for name, n in (("lie", 2), ("strang", 3), ("yoshida4", 7), ("yoshida6", 15)):
        sp = ka.Splitting(name)
        sp.check(H)
        exps = sp.exponents(H, 0.0, 0.1)
        assert sp.n_exp == len(exps) == n
        assert abs(sum(e.weights[0] for e in exps) - 1.0) < 1e-14        # H0 over one step


def test_strang_unchanged_by_the_compositions(chain):
    """trotter2 is the one-stage composition: same factors as before (regression)."""
    s, _ = chain
    H = s.hamiltonian(centre=False)
    exps = ka.Splitting("strang").exponents(H, 0.3, 0.1)
    f = s.f(0.35)
    assert [e.weights for e in exps] == [(0.5, 0.0), (0.0, f), (0.5, 0.0)]


@pytest.mark.parametrize("method", ["split4_eig", "split6_eig", "cf6_eig", "split4_dense"])
def test_full_basis_meets_tol(chain, method):
    """M = N: the eigenbasis is exact, so the run meets tol like the full-space methods."""
    s, ref = chain
    r = ka.propagate(s, T, method, 1e-8, reference=ref)
    assert r.error < 1e-8
    assert r.cost > 0
    if method != "split4_dense":
        assert r.diagnostics["M"] == r.diagnostics["N"] == s.dim
        assert r.diagnostics["bound"] == 0.0


def test_explicit_M_equal_to_N_is_the_full_basis(chain):
    s, _ = chain
    a = ka.propagate(s, T, "split4_eig", 1e-7)
    b = ka.propagate(s, T, "split4_eig", 1e-7, M=s.dim)
    assert np.array_equal(a.state, b.state) and a.cost == b.cost


def test_dense_products_are_counted(chain):
    """Step doubling: 3 applications of Yoshida 4 per attempt, 3 mu factors each, 2 dense
    products per factor; H0 factors are phases."""
    s, _ = chain
    r = ka.propagate(s, T, "split4_eig", 1e-7, control="sd")
    assert r.cost == 18 * (r.steps + r.rejections)


def test_truncated_basis_bound_holds(chain):
    """M < N: the reported bound is rigorous (>= the actual error up to tol), and it
    shrinks with M."""
    s, ref = chain
    tol = 1e-9
    bounds = []
    for M in (12, 24, 36):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ka.propagate(s, T, "split4_eig", tol, M=M, reference=ref)
        d = r.diagnostics
        assert d["M"] == M and d["N"] == s.dim
        assert 0.0 <= d["outside"] < 1.0
        assert r.error <= d["bound"] + 10 * tol
        bounds.append(d["bound"])
    assert bounds[0] > bounds[1] > bounds[2]


def test_leakage_needs_no_full_vectors():
    """The leakage rate from R equals ||(1 - P) sum_k c_k mu_k V x|| computed in full."""
    s = ka.System.chain(dim=32)
    b = ka.EigenBasis(10).build(s)
    rng = np.random.default_rng(3)
    x = rng.standard_normal(10) + 1j * rng.standard_normal(10)
    E, V = s.eigenstates("H0")
    V = V[:, :10]
    y = s.f(0.7) * (s.dense("mu") @ (V @ x))
    full = np.linalg.norm(y - V @ (V.T @ y))
    c = np.array([s.f(0.7)])
    assert abs(np.linalg.norm(b.R @ np.kron(c, x)) - full) < 1e-12 * full


def test_warning_when_the_basis_is_too_small(chain):
    s, _ = chain
    with pytest.warns(UserWarning, match="increase M"):
        ka.propagate(s, T, "split4_eig", 1e-8, M=6)


def test_convergence_in_M(chain):
    s, ref = chain
    rows = ka.convergence_in_M(s, T, [12, 24, 48], tol=1e-8, reference=ref)
    assert [r["M"] for r in rows] == [12, 24, 48]
    assert rows[0]["change"] > rows[1]["change"] and rows[2]["change"] is None
    assert rows[2]["bound"] == 0.0 and rows[2]["error"] < 1e-8


def test_step_doubling_for_splittings(chain):
    """control='sd': step doubling instead of NW with the Doubling estimate."""
    s, ref = chain
    r = ka.propagate(s, T, "split4_eig", 1e-8, control="sd", reference=ref)
    assert r.error < 1e-8


def test_three_terms_in_the_eigenbasis():
    """K = 3 (circular polarization): both couplings dense in the basis."""
    rng = np.random.default_rng(0)
    n = 30
    A = rng.standard_normal((n, n))
    H0 = np.diag(np.sort(rng.uniform(-2, 2, n)))
    mx, my = (A + A.T) / 8, np.diag(np.ones(n - 1), 1) / 4
    my = my + my.T
    s = ka.System.from_operators(H0, couplings=[(mx, lambda t: 0.4 * np.cos(2 * t)),
                                                (my, lambda t: 0.4 * np.sin(2 * t))],
                                 psi0=np.eye(n)[0])
    ref = ka.propagate(s, T, "dop853", 1e-13).state
    for method in ("split4_eig", "cf6_eig"):
        r = ka.propagate(s, T, method, 1e-8, reference=ref)
        assert r.error < 1e-8, method
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = ka.propagate(s, T, "split4_eig", 1e-9, M=20, reference=ref)
    assert r.error <= r.diagnostics["bound"] + 1e-8


def test_basis_with_custom_pieces(chain):
    s, ref = chain
    r = ka.propagate(s, T, scheme=ka.Splitting("yoshida6"), exponential=ka.Dense(),
                     controller=ka.StepDoubling(), basis=ka.EigenBasis(), tol=1e-9,
                     reference=ref)
    assert r.error < 1e-9 and r.diagnostics is not None
    with pytest.raises(ValueError, match="basis="):
        ka.propagate(s, T, "cf6_nw", basis=ka.EigenBasis())


def test_eigenbasis_needs_M_above_max_dim():
    s = ka.System.chain(dim=48)
    with pytest.raises(ValueError, match="give EigenBasis"):
        ka.EigenBasis(max_dim=40).build(s)


def test_doubling_estimate_below_round_off_reads_zero():
    """With a budget tol tau / t_final under the round-off of the step, the Doubling
    estimate would shrink tau without end; read as 0 it does not."""
    s = ka.System.chain(dim=48)
    r = ka.propagate(s, 400.0, "split4_eig", 1e-13)
    assert r.taus[:-1].min() > 1e-5 and r.steps < 10_000     # (2746 steps; the smallest
    #                                                          tau where the field starts)
