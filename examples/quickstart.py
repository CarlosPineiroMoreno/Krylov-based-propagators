"""Five ways in, from smallest to largest.  Each block stands alone.

Run with OMP_NUM_THREADS=1 (set below); blocks 2 and 5 use 4 worker processes.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")      # before numpy, for workers > 1

import numpy as np

import krylov_adaptive as ka

print(ka.methods())                                 # every method name and its options

# 1. A ready-made test system: a 64-site chain under a strong pulse.
sys_ = ka.System.chain(dim=64)
r = ka.propagate(sys_, 5.0, "cf6_nw", tol=1e-8)
print(r)                                            # cost, steps, rejections, <m>
print(r.taus[:5], r.ms[:5])                         # the (tau, m) the controller chose

# 2. Several methods against each other, at equal final error.
cmp = ka.compare(sys_, 5.0, ["cf6_nw", "cf6_sd", "magnus4_nw"],
                 tols=[1e-5, 1e-6, 1e-7, 1e-8, 1e-9], workers=4)
print(cmp)                                          # every run + cost at equal error
print(cmp.cost_at(1e-8))
cmp.save("data/quickstart_chain.json")
# cmp.plot(); import matplotlib.pyplot as plt; plt.savefig("chain.pdf")

# 3. Your own matrices (dense, scipy.sparse or LinearOperator); any f(t).
rng = np.random.default_rng(0)
A = rng.standard_normal((200, 200))
H0 = (A + A.T) / 2
mu = np.diag(np.linspace(-1, 1, 200))
f = ka.gaussian_pulse(E0=0.5, omega=2.0, sigma=1.0, t0=2.0)
mine = ka.System.from_matrices(H0, mu, f)           # starts in the ground state of H0
print(ka.propagate(mine, 4.0, "cf6_nw", 1e-8, reference=ka.reference_state(mine, 4.0)))

# 4. A field-free Hamiltonian: "nw" (phipm, adaptive m) or "chebyshev".
free = ka.System.from_matrices(H0, psi0=rng.standard_normal(200))
print(ka.compare(free, 4.0, ["nw", "chebyshev"], tols=[1e-6, 1e-8, 1e-10]))

# 5. A molecule: N2+ STO-3G, 7 active orbitals (735 determinants), UV pulse, 10 fs.
#    ka.System.from_ci_integrals(h1, eri, ncas, nelec, psi0, mu1, f) takes any
#    active space from PySCF the same way.
n2 = ka.System.n2_cation(ncas=7, pulse="uv")
print(ka.compare(n2, 10 * ka.FS, ["cf6_nw", "cf6_sd"], tols=[1e-6, 1e-7, 1e-8], workers=4))
