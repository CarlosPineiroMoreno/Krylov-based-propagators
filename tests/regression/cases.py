"""The regression cases: every method, on small systems, through the public API.

Recorded once with the code as it was before the modular rewrite
(``make_snapshot.py``); ``tests/test_regression.py`` checks that every case
still gives the same cost, steps, rejections and final state.  Only the public
API is used (``ka.System``, ``ka.propagate``, ``ka.asil``), so the cases stay
valid while everything underneath changes.

Run single-threaded (``OMP_NUM_THREADS=1``): threaded sums can change the last
bits, and a last-bit change can flip an accept/reject decision.
"""

from functools import cache

import numpy as np

import krylov_adaptive as ka

T_CHAIN, T_N2, T_H2, T_FREE, T_CAS = 5.0, 60.0, 60.0, 2.0, 5.0


@cache
def system(name):
    if name == "chain":
        return ka.System.chain(dim=128)
    if name == "n2cas7":
        return ka.System.n2_cation(ncas=7, pulse="uv")
    if name == "h2":
        from pyscf import gto
        mol = gto.M(atom="H 0 0 -0.37; H 0 0 0.37", basis="sto-3g", verbose=0)
        return ka.System.from_pyscf(mol, ka.gaussian_pulse(0.05, 0.9, 10.0, 30.0))
    if name == "free":
        rng = np.random.default_rng(1)
        A = rng.standard_normal((40, 40))
        return ka.System.from_matrices((A + A.T) / 2, psi0=rng.standard_normal(40))
    if name == "h2o_cas":
        from krylov_adaptive.models.molecules import build_cas_model
        return build_cas_model()           # H2O / 6-31G, CAS(4e, 6o), 225 determinants
    raise KeyError(name)


# Systems built through PySCF: their Hamiltonians change in the last bits
# between PySCF versions, which can flip one accept/reject decision, so they
# are compared only under the PySCF version the snapshot was recorded with.
PYSCF_SYSTEMS = {"n2cas7", "h2", "h2o_cas"}

T_FINAL = {"chain": T_CHAIN, "n2cas7": T_N2, "h2": T_H2, "free": T_FREE, "h2o_cas": T_CAS}

_NW = ("cf4_nw", "cf6_nw", "cf8_nw", "magnus4_nw", "magnus4w_nw", "magnus6_nw")
_SD = ("cf4_sd", "cf6_sd", "cf8_sd")

CASES = (
    [("chain", m, tol) for m in _NW + _SD for tol in (1e-6, 1e-9)]
    + [("chain", "cf8_cheb", 1e-8), ("chain", "dop853", 1e-10),
       ("chain", "trotter1", 0.05), ("chain", "trotter2", 0.05)]
    + [("n2cas7", m, tol) for m in ("cf6_nw", "cf8_nw", "magnus4_nw", "cf6_sd")
       for tol in (1e-7, 1e-9)]
    + [("h2", "cf6_nw", 1e-8), ("h2", "cf4_nw", 1e-8), ("h2", "trotter2", 0.1)]
    + [("free", "nw", 1e-9), ("free", "chebyshev", 1e-9)]
    + [("h2o_cas", "sil", 1e-8), ("h2o_cas", "phipm", 1e-10),
       ("h2o_cas", "phipm_adaptive", 1e-10)]
)


def key(case):
    sys_name, method, tol = case
    return f"{sys_name}|{method}|{tol:g}"


def run(case):
    """``dict(cost, steps, rejections, state)`` for one case."""
    sys_name, method, tol = case
    s, T = system(sys_name), T_FINAL[sys_name]
    if sys_name == "h2o_cas":                       # field-free TD-ASCI comparison (asil)
        count = [0]

        def mv(v):                                  # contract_2e is real-only
            count[0] += 1
            return s.matvec(np.ascontiguousarray(v.real)) + 1j * s.matvec(
                np.ascontiguousarray(v.imag))
        opts = dict(m=8, eps=tol) if method == "sil" else dict(
            m=8 if method == "phipm" else 6, tol=tol)
        tr = ka.asil(mv, s.dipole_state, T, method=method, **opts)
        return dict(cost=count[0], steps=len(tr.steps), rejections=int(tr.rejections),
                    state=np.asarray(tr.states[-1]))
    r = ka.propagate(s, T, method, tol)
    return dict(cost=int(r.cost), steps=int(r.steps), rejections=int(r.rejections),
                state=np.asarray(r.state))
