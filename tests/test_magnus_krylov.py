"""Magnus on words against the dense expansion; the (tau, m) controller on the chain."""

import numpy as np
import pytest

import krylov_adaptive as ka
from krylov_adaptive.algebra import WordOperator, magnus_words
from krylov_adaptive.algebra.dense import magnus_terms
from krylov_adaptive.exponentials.taylor import one_body_exp
from krylov_adaptive.models.chain import (build_driven_model, initial_state,
                                          reference_solution)
from krylov_adaptive.schemes.magnus import _conjugated


def _dense(words, mats):
    dim = mats[0].shape[0]
    out = np.zeros((dim, dim), dtype=complex)
    for w, c in words.items():
        P = np.eye(dim, dtype=complex)
        for letter in w:
            P = P @ mats[letter]
        out += c * P
    return out


def _merge(terms):
    out = {}
    for term in terms:
        for w, c in term.items():
            out[w] = out.get(w, 0.0) + c
    return out


@pytest.mark.parametrize("order", [1, 2, 3, 4, 6])
def test_words_reproduce_dense_magnus(order):
    """Same recursion, same fit: letters replaced by matrices give magnus_terms."""
    model = build_driven_model(dim=10)
    t0, tau, degree = 1.3, 0.4, order + 2
    dense = magnus_terms([model.H0, model.mu], [None, model.f], t0, tau, order,
                         degree=degree)
    words = magnus_words([None, model.f], t0, tau, order, degree=degree)
    for d, w in zip(dense, words):
        diff = np.linalg.norm(_dense(w, [model.H0, model.mu]) - d)
        assert diff <= 1e-11 * np.linalg.norm(d) + 1e-14


def test_trie_and_shift():
    """The trie walk is the dense product; the shift is only a phase."""
    model = build_driven_model(dim=10)
    split = ka.System.from_matrices(model.H0.real, model.mu.real, model.f).hamiltonian()
    tau = 0.3
    words = _merge(magnus_words(split.coefficients, 0.7, tau, 4))
    v = np.random.default_rng(1).standard_normal(10) + 0j
    shifted = WordOperator(words, split.letters)(v)
    exact = _dense(words, [model.H0, model.mu]) @ v
    np.testing.assert_allclose(shifted - 1j * tau * split.shift * v, exact,
                               atol=1e-12)


def test_field_free_is_one_word():
    """No field, no commutators: Omega = -i tau H0 and one product per vector."""
    terms = magnus_words([None, lambda t: 0.0], 0.0, 0.5, 6)
    assert terms[0] == {(0,): -0.5j}
    assert all(not t for t in terms[1:])


def _chain48():
    """The chain's H0 + f mu on its complex matrices, centred on the exact
    spectrum, folded; the start is the ground state of H0."""
    model = build_driven_model(dim=48)
    H0, mu = model.H0, model.mu
    e = np.linalg.eigvalsh(H0)
    H = ka.Hamiltonian([ka.Term(lambda v: H0 @ v, None, "H0", 1.0),
                        ka.Term(lambda v: mu @ v, model.f, "mu", 0.0)],
                       0.5 * float(e[0] + e[-1]),
                       fold=lambda a, b: (a * H0 + b * mu).__matmul__)
    v0 = initial_state(model)
    return H, v0, reference_solution(model, v0, 3.0)


@pytest.mark.parametrize("terms", [2, 4])
def test_controller_meets_tolerance(terms):
    H, v0, ref = _chain48()
    tr = ka.NW(every=1, remeasure=None).run(H, v0, 3.0, ka.Magnus(terms=terms),
                                            ka.Krylov(30), 1e-7)
    assert np.linalg.norm(tr.state - ref) < 1e-7
    # both knobs are live: neither tau nor m sits at its starting value
    assert len({st.m for st in tr.steps}) > 1
    assert len({round(st.tau, 12) for st in tr.steps}) > 1


def test_one_body_exp():
    from scipy.linalg import expm
    model = build_driven_model(dim=12)
    v = np.random.default_rng(3).standard_normal(12) + 0j
    for theta in (0.01j, 0.7j, -3.0j):
        got = one_body_exp(lambda u: model.mu @ u, theta, v)
        np.testing.assert_allclose(got, expm(theta * model.mu) @ v, atol=1e-13)


def test_conjugated_form_is_fourth_order():
    """U exp(-i tau Hbar) U^-1 differs from Magnus to order 8 by O(tau^5)."""
    from scipy.linalg import expm
    model = build_driven_model(dim=12)
    H0, mu, t0 = model.H0, model.mu, 2.0
    errs = []
    for tau in (0.04, 0.02):
        b, theta, _ = _conjugated(magnus_words([None, model.f], t0, tau, 2,
                                               degree=6), tau)
        U = expm(theta * mu)
        approx = U @ expm(-1j * tau * (H0 + b * mu)) @ np.linalg.inv(U)
        exact = expm(sum(magnus_terms([H0, mu], [None, model.f], t0, tau, 8,
                                      degree=10)))
        errs.append(np.linalg.norm(approx - exact, 2))
    assert 20 < errs[0] / errs[1] < 50          # 2^5 = 32


@pytest.mark.parametrize("every", [1, 3])
def test_conjugated_controller_meets_tolerance(every):
    H, v0, ref = _chain48()
    tr = ka.NW(every=every, remeasure=None).run(H, v0, 3.0, ka.MagnusConjugated(),
                                                ka.Krylov(30), 1e-7)
    assert tr.per_vector == 1
    assert np.linalg.norm(tr.state - ref) < 1e-7
