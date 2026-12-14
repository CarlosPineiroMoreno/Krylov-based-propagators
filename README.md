# Adaptive Krylov propagators for real-time electronic dynamics

> **Students:** start with [`tutorials/README.md`](tutorials/README.md) (installation in
> VS Code, the four functions you need) and the notebook
> [`tutorials/01_h2_laser_pulse.ipynb`](tutorials/01_h2_laser_pulse.ipynb).

`krylov_adaptive` propagates a wave function under

```
i d/dt psi(t) = [ H0 + sum_k f_k(t) mu_k ] psi(t)          (or a time-independent H0)
```

with the step `tau` and the Krylov dimension `m` chosen adaptively. It was built
for two comparisons:

* **field-free**: the a priori step of TD-ASCI [1] against the a posteriori
  controller of Niesen and Wright [2] (`sil`, `phipm`, `phipm_adaptive`);
* **laser-driven**: commutator-free Magnus (CFET) exponentials [3] whose `tau`
  and `m` are chosen together by the cost model of [2], with the time-ordering
  error measured by a BCH estimate, against step doubling [4], Magnus with
  commutators, Chebyshev and Trotter splittings.

Cost is counted in products `H0 v` (sigma-vectors for CI), which is what
dominates for a real active space.

## Quick start

```python
import krylov_adaptive as ka

s = ka.System.chain(dim=64)                        # a ready-made driven test system
r = ka.propagate(s, 5.0, "cf6_nw", tol=1e-8)       # cost, steps, (tau, m) per step
print(r)
cmp = ka.compare(s, 5.0, ["cf6_nw", "cf6_sd", "magnus4_nw"],
                 tols=[1e-6, 1e-7, 1e-8, 1e-9], workers=4)
print(cmp)                                         # every run, and cost at equal error
cmp.plot()
```

`tol` is the global tolerance on the final state. `ka.methods()` lists every
method with its options; [`examples/quickstart.py`](examples/quickstart.py) walks
through the rest.

### Systems

```python
ka.System.from_pyscf(mol, f=pulse, ncas=6, ncore=1, axis="z")   # any closed-shell molecule
ka.System.from_pyscf(mol, couplings=[("x", fx), ("y", fy)])     # several field components
ka.System.n2_cation(basis="sto-3g", ncas=7, pulse="uv")         # N2+ after sudden ionization
ka.System.from_ci_integrals(h1, eri, ncas, nelec, psi0, mu1, f) # any active space
ka.System.from_matrices(H0, mu, f, psi0)                        # dense, sparse, LinearOperator
ka.System.from_operators(H0_mv, couplings=[(mu_mv, f)], psi0=psi0)  # any v -> H v
ka.System.from_function(A, psi0=psi0)                           # any A(t): matrix or operator
ka.System.spin_chain(8, "ising", f=f, drive="x")                # Ising / XXZ / Heisenberg chains
ka.System.chain(dim=64)                                         # synthetic driven chain
```

`f=None` gives a time-independent `H0`. Each `(mu_k, f_k)` is one independent
function of time: a linearly polarized pulse is one term, a circularly polarized
one two. Matrices may be complex. Non-Hermitian `H0` (absorbing potentials) is
propagated with Arnoldi and its norm is kept. Terms are summed into one product
where the model allows it: every CI combination `w_0 H0 + sum w_k mu_k` is one
`contract_2e`, and matrices are summed once per exponential.

`from_function` takes an `H(t)` that is not of that form at all (a moving
potential, a matrix you can only evaluate): `A(t)` returns a matrix or an
operator, alone or added to `H0 + sum f_k mu_k` (`H0=`, `couplings=`). It is
sampled at a few Gauss nodes per step and interpolated there, so CFET, Magnus,
every controller and DOP853 apply; splittings and the eigenbasis do not
(docs/design.md, §6.4).

### Methods

| method | scheme | step and size |
|---|---|---|
| `cf4_nw`, `cf6_nw`, `cf8_nw` | CFET of order 4, 6, 8 | `tau` and `m` by Eq. 24 of [2], truncation capped by the BCH estimate |
| `magnus4_nw` | Magnus order 4 as `U exp(-i tau Hbar) U^-1` (one Krylov space per step) | same |
| `magnus4w_nw`, `magnus6_nw` | Magnus with its commutators, as words in `H0`, `mu` | same |
| `cf4_sd`, `cf6_sd`, `cf8_sd` | CFET | `tau` by step doubling, `m` grown to a tolerance |
| `cf8_cheb` | CFET order 8, Chebyshev exponentials | step doubling (the reference) |
| `trotter1`, `trotter2` | Lie, Strang in the eigenbasis of `H0` | fixed `dt` (small systems) |
| `split4_eig`, `split6_eig` | Yoshida 4, 6 in the eigenbasis of `H0` (all of it, or the `M` lowest states: `M=`) | step doubling, or `control="nw"` |
| `cf6_eig` | CFET order 6 in the eigenbasis of `H0`, Krylov on the `M x M` matrix | as `cf6_nw` |
| `split4_dense` | Yoshida 4, every term diagonalized once (small systems) | step doubling |
| `dop853` | SciPy's Runge-Kutta 8(5,3) | its own |
| `chebyshev`, `eig` | time-independent `H`: one exponential | `times=`, `factor=-1` (imaginary time) |
| `nw` = `phipm_adaptive`, `phipm`, `sil` | time-independent `H`: the comparison of [1] and [2] | adaptive `tau` and `m` / adaptive `tau` / a priori `tau` |

### Building blocks

Every method is a composition of four levels (see [`docs/design.md`](docs/design.md)):
a `Hamiltonian` `H(t) = sum_k c_k(t) H_k`; a **scheme** that approximates one
step by a product of exponentials (`CFET`, `Magnus`, `MagnusConjugated`,
`Splitting`, `Exact`); an **exponential** for each factor (`Krylov` with Lanczos
or Arnoldi, `Chebyshev`, `Taylor`, `Dense`, `Diagonal`); and a **controller**
that chooses the steps (`NW`, `StepDoubling`, `Fixed`, `Single`), with a
truncation estimator (`BCH`, `NextMagnusTerm`, `Doubling`). Any other
combination runs the same way:

```python
ka.propagate(s, 5.0, scheme=ka.CFET("cf6"), exponential=ka.Krylov(30),
             controller=ka.NW(truncation=ka.Doubling()), tol=1e-8)
```

A representation can be added with `basis=ka.EigenBasis(M)`: `H0` is then
diagonal and its factors are phases. With `M` below the dimension, the
tolerance no longer covers the truncation of the basis; the run reports a
rigorous bound on it in `Result.diagnostics` (and warns when it exceeds `tol`),
and `ka.convergence_in_M` repeats a run over several `M`.

## Layout

```
krylov_adaptive/
    system.py, run.py, registry.py   System; propagate / compare; method name -> composition
    hamiltonian.py                   Term, Hamiltonian, Exponent; product counting
    algebra/                         words, Magnus series (words and dense), BCH
    schemes/                         CFET, Magnus, Splitting, Exact
    exponentials/                    Krylov (Lanczos, Arnoldi), Chebyshev, Taylor, Dense, Diagonal
    controllers/                     NW, StepDoubling, Fixed, Single; truncation estimators
    models/                          molecules (PySCF), spin chains, the test chain, eigenbasis
    fieldfree.py                     asil(): sil, phipm, phipm_adaptive (the field-free comparison)
    fields.py                        gaussian_pulse, FS, the N2+ pulses
tests/                               correctness against dense exponentials and DOP853;
                                     tests/regression pins the numbers of every method
tutorials/                           the student guide and notebook
examples/quickstart.py
docs/design.md                       the design, its phases and open questions
```

The basis in `KrylovBasis` is *nested*: growing it from `m` to `m'` costs only
`m' - m` products and truncating it is exact. Both adaptive controllers depend
on this: if changing `m` forced a rebuild, adapting it could never pay for
itself.

Run with `OMP_NUM_THREADS=1` for small active spaces: their sigma-vectors are too
small to spread across threads (on the field-free benchmark a threaded BLAS was
two orders of magnitude slower), and the regression tests only reproduce their
numbers single-threaded.

## Field-free: a priori against a posteriori step

TD-ASCI [1] chooses the step from an *a priori* bound,

```
tau = (eps * m! / ||H_m||)^(1/m)                                    [1, Eq. 14]
```

which depends only on the norm of the projected Hamiltonian. `asil` implements
that criterion alongside the *a posteriori* controller of `phipm` [2], which
estimates the error actually committed from the Lanczos residual and adapts the
step, and in its fully adaptive form the subspace dimension too:

| `method` | wrapper | step `tau` | dimension `m` |
|---|---|---|---|
| `"sil"` | `propagate_sil` | Eq. 14, a priori | fixed |
| `"phipm"` | `propagate_phipm` | residual controller | fixed |
| `"phipm_adaptive"` | `propagate_phipm_adaptive` | residual controller | **adaptive** |

`eps` (Eq. 14) and `tol` (the controller) are separate arguments and passing one
where the other belongs raises, because they are not the same kind of quantity.

```python
from krylov_adaptive import asil
from krylov_adaptive.models.molecules import build_cas_model

model = build_cas_model()                 # H2O/6-31G, CAS(4e,6o), 225 determinants
traj = asil(model.matvec, model.dipole_state, 5.0,
            method="phipm_adaptive", tol=1e-10, m=6)
```

The same runs are `ka.propagate(system, t, "sil" | "phipm" | "nw", tol)` on a
time-independent `System`.

### Why the two criteria are not equivalent

The Krylov approximation is exactly invariant under `H -> H - sigma`: the Lanczos
coefficients are unchanged and the shift factors out as a global phase, so the
true error does not depend on where the zero of energy sits. `||H_m||` *does*
depend on it — for H2O/6-31G it is ~76 Ha against a ~5 Ha spectral width. A
formula whose answer changes under a transformation that leaves the error
untouched is not measuring the error.

The practical consequences:

* `eps` in Eq. 14 is not a tolerance. It is obtained by inverting an asymptotic
  bound, dropping the prefactor and substituting the projected norm, so it sets
  an order of magnitude at best (see `tests/test_propagators.py`).
* The criterion is blind to the state. Starting from an eigenvector, where the
  propagation is exact for any step, it prescribes the same cost as for a
  generic state.

The residual-based estimate has neither problem: it vanishes on an invariant
subspace and, evaluated on the centred spectrum, tracks the true error closely.

### Results

H2O/6-31G, CAS(4e,6o), `t_final = 50` a.u., fixed `N_Krylov = 8` for the first
two schemes. Cost is counted in floating-point operations by Eq. 23 of Ref. [2],

    m N_A  +  m^2 n  +  M(H_m) (m+1)^3

with `N_A = nnz(H) = 5885` measured on this system, alongside the bare
sigma-vector count the two are usually compared with.

| method | matvecs at error 1e-9 | | operations | |
|---|---|---|---|---|
| `sil` — a priori, Eq. 14 | 1904 | — | 1.72e7 | — |
| `phipm` — adaptive `tau` | 1321 | 1.4x | 1.21e7 | 1.4x |
| `phipm_adaptive` — adaptive `tau` and `m` | 418 | 4.6x | 5.94e6 | 2.9x |

The second speed-up comes from the controller abandoning `m = 8` for `m ~ 11-15`,
crossing `t_final` in ten to fifty steps depending on the tolerance.

The two columns disagree because counting sigma-vectors is the `N_A -> infinity`
limit of Eq. 23: it discards orthogonalisation (`m^2 n`, since `lanczos`
reorthogonalises fully, which is Ref. [2]'s Arnoldi line rather than its Lanczos
one) and the exponential of the projected matrix (`(m+1)^3`). Both grow with the
subspace dimension, so both fall hardest on the scheme that buys its speed by
enlarging it — at `m = 15` the small exponential alone is 30% of a step. The
sigma-vector count is not wrong, it is optimistic: it is the right measure in the
limit where `N_A/n` is large, which is where a serious active space lives.

`m_max` is the parameter to watch, because it does double duty: it caps the
subspace, and Eq. 17 is evaluated at `ceil(m_max/2)`, so it also fixes the
initial step. It therefore sets how much room the Eq. 24 arbitration has. At
`m_max = 15` the subspace is scarce and the arbitration is live — `tau` wins 111
of the 220 arbitrations across the sweep, against 109 for `m` (an accepted step
arbitrates too, so those are not the 80 rejections). Raising it removes the
competition and inflates the speed-up: 13.5x at `m_max = 30`, and 75x at the 100
Ref. [2] hardcodes, where the whole propagation collapses into a single step and
`m` never comes under pressure at all.

The advantage of the fixed-`m` variant is itself `m`-dependent, and it shrinks as
`m` grows: 2.0x at `m = 6`, 1.5x at `m = 8`, 1.3x at `m = 10`, 1.2x at `m = 12`.
The a priori bound is simply better calibrated at larger `m`. That is also why
`N_Krylov = 8` is used here rather than a smaller value: against a deliberately
poor fixed dimension the adaptive scheme looks far better than it deserves — at
`m = 4` the same comparison reports a factor of 289.

Imaginary-time propagation is the same argument without the construction: as
`exp(-tau H)` converges onto the ground state the state *becomes* an eigenvector,
so the residual collapses on its own. Converging the energy to 1e-13 Ha costs
1.28e7 operations a priori, 3.13e6 adapting `tau` and 2.24e6 adapting both — 4.1x
and 5.7x, wider than in real time. The fully adaptive controller stretches its
step from 0.17 to 18 — a factor of a hundred — as the residual falls from 1.0 to
1.5e-8, and crosses the whole propagation in twelve steps.

Approaching an invariant subspace (`v ∝ v_0 + eta w`, `w ⊥ v_0`), the a priori
criterion spends 2.9e7 operations regardless of `eta`, while the fully adaptive
scheme stays below 1.4e7 throughout. The two residual-based curves cross between
`eta = 1e-5` and `1e-6`, where adapting `tau` alone becomes the cheaper option: on
an almost invariant subspace the extra dimension no longer pays for its own cubic
term.

### Deviations from the published algorithms

* The error estimate and the initial step (Eq. 17) are evaluated on the
  **centred** spectrum rather than the raw one. This does not change the
  approximation, only the quality of the estimate, which is otherwise dominated
  by the arbitrary energy offset.
* The cost model of Eqs. 23–24 is reduced to `C(tau, m) = ceil((t_end - t)/tau) * m`,
  appropriate when the sigma-vector dominates and the `(m+1)`-dimensional
  exponential is negligible.
* All three schemes share one Lanczos implementation (`KrylovBasis`), so a cost
  difference between them is the step criterion and nothing else.
* Algorithm 4 of Ref. [2] is followed in full: the heuristic order `q_hat`
  (Eq. 19) and the convergence rate `kappa` (Eq. 21) are *estimated* once two
  attempts are available within a step, reused from the previous rejection when
  they are not, and only then fall back on the defaults `m/4` and `2`.
* The step-size and dimension limits, and where they are applied, follow
  Algorithm 3 exactly: both candidates are computed on every attempt and clamped
  at the end of it, accepted or rejected.  An accepted step therefore updates
  `m` too, and since `omega < gamma` there, Eq. 22 returns a *smaller* `m` -- that
  is how the dimension comes back down.  `tau` may shrink by 5 and grow by 2 when
  `m` is free, by 5 when it is pinned, as in the two routines Ref. [2] ships.
* The factor of ten in Eq. 17 is dropped. Ref. [2] multiplies the expokit
  initial-step estimate by ten — "we increase the rather conservative estimate by
  an order of magnitude" — and `phipm.m` carries it literally as
  `(10/Anorm)*(...)^(1/mmid)`. It is a bare heuristic: the argument behind it, that
  a rejected step costs no sigma-vectors because the Krylov basis does not depend
  on `tau`, justifies starting optimistically but not that particular size. Without
  it the controller climbs from `tau = 0.11` at the factor-of-two ceiling of
  Algorithm 3, four steps to reach its operating range. The price is about 10% for
  the fully adaptive scheme at `Tol = 1e-10` (737 -> 814 sigma-vectors, 30 -> 41
  rejections) and slightly negative at `1e-6`, so little rides on it either way.
* `m_max` does double duty, as it does in Ref. [2]: it caps the subspace, and
  Eq. 17 is evaluated at `ceil(m_max/2)`, so it also sets the initial step. It is
  a parameter here, defaulting to 15, rather than the hardcoded 100.
* Two formulas are taken from the reference implementation rather than from the
  printed paper, because the printed versions are not self-consistent:
  Eq. 19 appears as `log(tau/tau_old) / log(eps/eps_old) - 1`, which evaluates to
  `1/(q+1) - 1` instead of `q`; and Eq. 20's exponent `1/(q_hat+1)` disagrees
  with Eq. 18, under which `omega ~ tau^q_hat` and driving `omega` to `gamma`
  needs `1/q_hat`. Using the printed forms costs a rejection on essentially
  every step (150 against 12 on the benchmark below) because `tau` is nudged too
  gently to converge.
* Eq. 17 is evaluated at `m_ave = (m + m_max) / 2`, the order Ref. [2] specifies.
  Using the input `m` instead is tempting and wrong: the Stirling factor grows
  super-exponentially, so `tau_0` — and with it the dimension the controller
  settles on — would inherit the seed. On this benchmark that made the whole
  propagation cost anything from 648 to 20 sigma-vectors depending on where `m`
  started.

Ref. [1] writes the Krylov dimension `p` and Ref. [2] writes it `m`; this package
follows `m` throughout, since the adaptive-dimension machinery is from Ref. [2].

## Installation

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev,notebook]"
.venv/bin/python -m ipykernel install --user \
    --name krylov-adaptive --display-name "Python (krylov-adaptive)"
```

Python 3.11+, NumPy, SciPy, PySCF **>= 2.10** (earlier releases reject complex CI
vectors in `contract_2e`, failing with a bare `AssertionError` inside the
propagation loop). Tests: `OMP_NUM_THREADS=1 pytest`.

## References

1. A. Shee, Z. Huang, M. Head-Gordon, K. B. Whaley,
   *Real-time propagation of adaptive sampling selected configuration interaction wave functions*,
   J. Chem. Phys. **162**, 124105 (2025). DOI: 10.1063/5.0249348
2. J. Niesen, W. M. Wright, *Algorithm 919: A Krylov subspace algorithm for evaluating
   the φ-functions appearing in exponential integrators*,
   ACM Trans. Math. Softw. **38**, 22 (2012). arXiv:0907.4631
3. A. Alvermann, H. Fehske, *High-order commutator-free exponential time-propagation
   of driven quantum systems*, J. Comput. Phys. **230**, 5930 (2011).
4. K. Kormann, S. Holmgren, H. O. Karlsson, *Global error control of the
   time-propagation for the Schrödinger equation with a time-dependent Hamiltonian*,
   J. Sci. Comput. **55**, 525 (2013).
