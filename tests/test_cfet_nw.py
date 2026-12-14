"""CFET with (tau, m) by Eq. 24 and the BCH truncation estimate, on the chain."""

import numpy as np
import pytest
from scipy.linalg import expm

import krylov_adaptive as ka
from krylov_adaptive.algebra import bch_error_words
from krylov_adaptive.algebra.dense import magnus_terms
from krylov_adaptive.controllers import Arbiter
from krylov_adaptive.models.chain import build_driven_model, initial_state
from krylov_adaptive.schemes.cfet import SCHEMES, legendre_moments, scheme_rows


def _error_words(coefficients, t0, tau, scheme):
    """``log(prod exp(X_j)) - Omega`` of one CFET step, words up to ``p + 1``."""
    sch = ka.CFET(scheme)
    H = ka.Hamiltonian([ka.Term(None, c) for c in coefficients])
    weights = [e.weights for e in sch.exponents(H, t0, tau)]
    return bch_error_words(weights, coefficients, t0, tau, sch.order + 1)


def _dense(words, mats):
    out = np.zeros_like(mats[0], dtype=complex)
    for w, c in words.items():
        P = np.eye(mats[0].shape[0], dtype=complex)
        for letter in w:
            P = P @ mats[letter]
        out += c * P
    return out


def _cfet_dense(model, scheme, t0, tau):
    rows = scheme_rows(scheme)
    g = legendre_moments(model.f, t0, tau, rows.shape[1])
    U = np.eye(model.dim, dtype=complex)
    for row in rows[::-1]:
        U = expm(-1j * tau * (row[0] * model.H0 + float(row @ g) / tau * model.mu)) @ U
    return U


@pytest.mark.parametrize("scheme,taus", [("cf4", (0.04, 0.02)), ("cf6", (0.1, 0.05))])
def test_estimate_is_the_local_error(scheme, taus):
    """||E v|| is the CFET local error, and it scales as tau^(p+1)."""
    model = build_driven_model(dim=10)
    v = np.random.default_rng(5).standard_normal(10) + 0j
    v /= np.linalg.norm(v)
    t0, p = 2.0, SCHEMES[scheme].order
    est, act = [], []
    for tau in taus:
        exact = expm(sum(magnus_terms([model.H0, model.mu], [None, model.f], t0,
                                      tau, p + 4, degree=p + 6)))
        act.append(np.linalg.norm((_cfet_dense(model, scheme, t0, tau) - exact) @ v))
        E = _error_words([None, model.f], t0, tau, scheme)
        est.append(np.linalg.norm(_dense(E, [model.H0, model.mu]) @ v))
    assert all(0.7 < e / a < 1.4 for e, a in zip(est, act))
    ratio = est[0] / est[1]
    assert 2 ** (p + 0.5) < ratio < 2 ** (p + 1.5)


def test_sil_error_reads_every_dimension():
    """One basis gives the Eq. 9 estimate of every smaller dimension and tau."""
    from krylov_adaptive.exponentials.krylov import KrylovBasis
    from krylov_adaptive.exponentials.krylov import sil_error, sil_step
    model = build_driven_model(dim=48)
    v = initial_state(model)
    basis = KrylovBasis(lambda u: model.H0 @ u + 0.3 * (model.mu @ u), v, 30)
    basis.get(20)
    for j in (4, 9, 20):
        for tau in (0.2, 0.7):
            fresh = KrylovBasis(lambda u: model.H0 @ u + 0.3 * (model.mu @ u), v, 30)
            assert np.isclose(sil_error(basis.get(j), tau),
                              sil_step(fresh.get(j), tau)[1], rtol=1e-6)


def test_profile_cuts_rejections():
    """Sizing m from the bases rejects less than Eq. 22's kappa = 2 model."""
    s = ka.System.chain(dim=128)
    rej = {}
    for profile in (False, True):
        r = ka.propagate(s, 5.0, "cf6_nw", 1e-8, every=10, krylov_profile=profile)
        rej[profile] = r.rejections / r.steps
    assert rej[True] < 0.5 * rej[False]


def test_no_retry_loop():
    """The case that once looped forever: a cap moved by round-off fed q_hat a
    tau change of one ulp, q_hat came out ~1e14, and tau stopped moving."""
    r = ka.propagate(ka.System.chain(dim=128), 5.0, "cf4_nw", 1e-7)
    assert max(st.rejections for st in r.trajectory.steps) < 20



def test_exact_krylov_step_lets_tau_grow():
    """On an invariant subspace (happy breakdown) only the truncation limits tau.
    It used to keep min(tau, cap), which froze tau at its first value on
    small spaces (H2 in STO-3G: 4 determinants)."""
    arb = Arbiter(0.8, 1.2, 2, 60, 7)
    arb.new_step()
    out = arb.decide(1.0, 8, 4, 0.0, 0.0, 0.01, True, 10.0, step_cost=lambda d: d,
                     retry_tau=lambda d: d, retry_m=lambda d: d)
    assert out[0] and out[1] > 1.0


def test_cation_combined_matches_separate_letters():
    """CI vectors: b mu folded into the one-body integrals, one contract_2e."""
    s = ka.System.n2_cation(ncas=7, pulse="uv")
    H = s.hamiltonian()
    rng = np.random.default_rng(0)
    v = rng.standard_normal(s.dim) + 1j * rng.standard_normal(s.dim)
    L0, L1 = H.letters
    for a, b in ((1.0, 0.0), (0.4, 0.05), (-0.2, 0.3)):
        H.reset()
        assert np.allclose(H.combination(a, b)(v), a * L0(v) + b * L1(v), atol=1e-11)
        assert H.calls[0] == 2 and H.calls[1] == 1     # one folded product + the letters
