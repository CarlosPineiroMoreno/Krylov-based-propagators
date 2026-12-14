"""The convenience layer: every method by name, on every kind of system."""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.linalg import expm

import krylov_adaptive as ka
from krylov_adaptive.models.chain import build_driven_model, reference_solution

T = 3.0


@pytest.fixture(scope="module")
def chain():
    s = ka.System.chain(dim=32)
    m = build_driven_model(dim=32)
    return s, reference_solution(m, s.psi0, T, 1e-13, 1e-13)


DRIVEN = ["cf4_nw", "cf6_nw", "cf8_nw", "magnus4_nw", "magnus4w_nw", "magnus6_nw",
          "cf4_sd", "cf6_sd", "cf8_sd", "cf8_cheb", "dop853"]


@pytest.mark.parametrize("method", DRIVEN)
def test_every_driven_method_converges(chain, method):
    s, ref = chain
    r = ka.propagate(s, T, method, 1e-10 if method == "dop853" else 1e-8, reference=ref)
    assert r.error < 1e-7, str(r)
    assert r.cost > 0 and r.steps > 0


def test_sparse_and_callables(chain):
    s, ref = chain
    m = build_driven_model(dim=32)
    H0, mu = m.H0.real, m.mu.real
    for sys_ in (ka.System.from_matrices(sp.csr_matrix(H0), sp.csr_matrix(mu), m.f, s.psi0),
                 ka.System.from_operators(lambda v: H0 @ v, lambda v: mu @ v, m.f, s.psi0)):
        assert np.all(np.array(sys_.h0_bounds) * [1, -1] <= np.array(s.h0_bounds) * [1, -1])
        r = ka.propagate(sys_, T, "cf6_nw", 1e-8, reference=ref)
        assert r.error < 1e-7


def test_field_free():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((40, 40))
    H = (A + A.T) / 2
    v = rng.standard_normal(40)
    s = ka.System.from_matrices(H, psi0=v)
    exact = expm(-2j * H) @ s.psi0
    for method in ("nw", "chebyshev", "dop853"):
        assert np.linalg.norm(ka.propagate(s, 2.0, method, 1e-9).state - exact) < 1e-8
    with pytest.raises(ValueError):
        ka.propagate(s, 2.0, "cf6_nw")


def test_compare(chain):
    s, ref = chain
    for workers in (1, 2):
        c = ka.compare(s, T, ["cf6_nw", "cf6_sd"],
                       tols=[1e-5, 1e-7, 1e-9], reference=ref, workers=workers,
                       verbose=False)
        assert len(c.runs) == 6 and not c.failed
        assert all(r.error is not None for r in c.runs)
        text = str(c)
        assert "cf6_nw" in text and "cost at equal" in text
    with pytest.raises(ValueError):
        ka.propagate(s, T, "cf5_nw")


def test_ci_system_matches_the_cation_model():
    """N2+ CAS7 through from_ci_integrals: the same system as n2_cation."""
    from krylov_adaptive.models.molecules import build_n2_cation

    c = build_n2_cation(2.4, "sto-3g", ncas=7)
    f = ka.gaussian_pulse(**ka.N2_PULSES["uv"])
    s = ka.System.from_ci_integrals(c.h1, c.eri, c.ncas, c.nelec, c.psi0, c.mu, f)
    t = 60.0
    r = ka.propagate(s, t, "cf6_nw", 1e-8)
    named = ka.propagate(ka.System.n2_cation(ncas=7, pulse="uv"), t, "cf6_nw", 1e-8)
    assert r.cost == named.cost
    assert np.allclose(r.state, named.state, atol=1e-12)
    ref = ka.reference_state(s, t, verbose=False)
    assert np.linalg.norm(r.state - ref) < 1e-7


def test_h2_from_pyscf_trotter_and_observe():
    """A 4-determinant molecule end to end, and the order of the two splittings."""
    from pyscf import gto
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    s = ka.System.from_pyscf(mol, ka.gaussian_pulse(0.05, 0.9, 10.0, 30.0))
    assert s.dim == 4
    assert abs(ka.populations(s, s.psi0)[0] - 1) < 1e-10
    t = 60.0
    ref = ka.propagate(s, t, "dop853", 1e-12).state
    seen = []
    r = ka.propagate(s, t, "cf6_nw", 1e-9, reference=ref,
                     observe=lambda tt, v: seen.append(tt))
    assert r.error < 1e-8, str(r)
    assert len(seen) == r.steps and abs(seen[-1] - t) < 1e-9
    for method, order in (("trotter1", 1), ("trotter2", 2)):
        e1 = ka.propagate(s, t, method, 0.02, reference=ref).error
        e2 = ka.propagate(s, t, method, 0.01, reference=ref).error
        assert 0.8 * 2 ** order < e1 / e2 < 1.2 * 2 ** order, (method, e1, e2)


# --- fixed_dimension= and fixed_time_step= ------------------------------------------

def _two_level():
    """A two-level system under a circularly polarized field, solved exactly in the
    rotating frame: psi(t) = R(t) exp(-i H_R t) psi0, R(t) = exp(-i w t sz / 2)."""
    from scipy.linalg import expm
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]])
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    w0, om, w = 1.0, 0.2, 0.95
    psi0 = np.array([0, 1], dtype=complex)
    s = ka.System.from_operators(0.5 * w0 * sz, couplings=[
        (sx, lambda t: 0.5 * om * np.cos(w * t)), (sy, lambda t: 0.5 * om * np.sin(w * t))],
        psi0=psi0)
    T = 60.0
    HR = 0.5 * (w0 - w) * sz + 0.5 * om * sx
    return s, T, expm(-0.5j * w * T * sz) @ expm(-1j * HR * T) @ psi0


def test_fixed_dimension_equal_to_the_space():
    """m = dim: the Krylov exponential is exact, only the Magnus truncation is left
    (it used to overflow in the arbiter: a Krylov error of exactly 0)."""
    s, T, ref = _two_level()
    for tol in (1e-4, 1e-8):
        r = ka.propagate(s, T, "magnus4w_nw", tol, reference=ref, fixed_dimension=2)
        assert set(r.ms.tolist()) == {2}
        assert r.error < tol


def test_fixed_dimension_above_the_space_is_clipped():
    s, T, ref = _two_level()
    with pytest.warns(UserWarning, match="above the dimension"):
        r = ka.propagate(s, T, "cf6_nw", 1e-8, reference=ref, fixed_dimension=10)
    assert set(r.ms.tolist()) == {2} and r.error < 1e-8


def test_fixed_dimension_tau_adapts():
    s = ka.System.chain(dim=64)
    ref = ka.propagate(s, 3.0, "dop853", 1e-13).state
    for m in (6, 12):
        r = ka.propagate(s, 3.0, "cf6_nw", 1e-8, reference=ref, fixed_dimension=m)
        assert set(r.ms.tolist()) == {m}
        assert r.error < 1e-8
    r = ka.propagate(s, 3.0, "cf6_sd", 1e-8, reference=ref, fixed_dimension=8)
    assert r.error < 1e-8


def test_fixed_time_step():
    s = ka.System.chain(dim=64)
    ref = ka.propagate(s, 3.0, "dop853", 1e-13).state
    r = ka.propagate(s, 3.0, "cf6_nw", 1e-8, reference=ref, fixed_time_step=0.05)
    assert r.steps == 60 and np.allclose(r.taus, 0.05)
    assert r.error < 1e-8
    both = ka.propagate(s, 3.0, "cf6_nw", reference=ref, fixed_time_step=0.05,
                        fixed_dimension=8)
    assert both.steps == 60 and set(both.ms.tolist()) == {8}
    r = ka.propagate(s, 3.0, "split4_eig", 1e-8, reference=ref, fixed_time_step=0.05)
    assert r.steps == 60 and r.error < 1e-6


def test_fixed_options_refused_where_meaningless():
    s = ka.System.chain(dim=32)
    with pytest.raises(ValueError, match="no Krylov dimension"):
        ka.propagate(s, 1.0, "split4_eig", 1e-6, fixed_dimension=4)
    with pytest.raises(ValueError, match="fixed_dimension"):
        ka.propagate(s, 1.0, "dop853", 1e-6, fixed_time_step=0.1)
