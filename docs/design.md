# Design: a modular rewrite of `krylov_adaptive`

Status: phases 0–8 implemented (§9; phase 8: time-dependent operators, §6.4);
7b optional.

## 1. Goals and non-goals

**Goals**

1. **One propagation loop**, built from interchangeable pieces. Today
   `propagate_cfet_nw`, `propagate_magnus_nw` and `propagate_adaptive` are three
   copies of the same loop, each mixing scheme, exponential and step control.
2. **General Hamiltonians**, `H(t) = Σ_k c_k(t) H_k`, with any number `K` of
   terms. The immediate case is a dipole field along x, y and z; multipole terms
   come later. **Any model, not only molecules**: spin chains, lattice models,
   anything given as a matrix or a matvec (§4.1, "Any model"). Nothing below the
   model layer knows about PySCF.
3. **Each factor computed the cheapest exact way.** A factor that only involves
   an operator diagonal in the current representation is a phase per component;
   one-body operators can be made diagonal by choosing the orbitals (§6.1).
4. **An honest cost model.** Count products per operator, weight them by what
   they cost, and let the controller decide with the same weights.
5. **Separate code from research.** The repository holds the package, tests,
   tutorials and examples. The manuscript, data, study scripts, SLURM jobs and
   notes live in `research/`, which git ignores.
6. **Same numbers.** Every method that exists today gives the same `H0 v`
   count, the same steps and the same final state (to round-off) after the
   rewrite.

**Non-goals (for now)**

- MPI, GPU, or a faster sigma-vector. The H·v product stays PySCF's `contract_2e`.
- New propagation algorithms beyond those listed in §8. The design leaves room
  for them (§10).
- Any change to the student-facing API (`ka.System`, `ka.propagate`,
  `ka.compare`, method names).

## 2. The four levels

```
Level 0  REPRESENTATION  the basis the state lives in              §4.0
            │               full CI, molecular orbitals (as today)
            │               full CI, eigenorbitals of μ  → μ is diagonal
            │               M lowest eigenstates of H0   → H0 is diagonal
            │               plain matrices (dense / sparse)
            │
Level 1  CONTROLLER      U(T, 0) = Π_k U(t_k + τ_k, t_k)        which τ_k (and m)?
            │
Level 2  SCHEME          U(t + τ, t) ≈ Π_j exp(B_j)             which exponents B_j?
            │               Magnus:    one factor, B = Ω^[n]
            │               CFET:      s factors, B_j = −iτ Σ_k w_jk H_k
            │               Splitting: factors of ONE term each, B = −iτ γ c̄_k H_k
            │                          (Lie, Strang, Yoshida 4/6, Blanes–Moan)
            │
Level 3  EXPONENTIAL     exp(B_j) v, chosen PER FACTOR            how?
                            Krylov (Lanczos / Arnoldi)   any operator
                            Chebyshev                     any operator, with bounds
                            Diagonal                      operator diagonal here: phases, O(N)
                            Dense                         operator fixed through the run, N <= 4000
                            Taylor                        small exponent of a cheap operator
```

The levels are independent except for one rule: **a factor's exponential
depends on its operator and on the representation.** In a splitting every
factor involves one term only; if that term is diagonal in the representation
the factor costs a phase per component, otherwise Krylov (or Dense) does it.

The error of one step has two parts, and each is estimated by the level it
comes from:

- **Truncation** (level 2): how far `Π exp(B_j)` is from the exact propagator.
  It is estimated by a `TruncationEstimator` (§4.5).
- **Exponential** (level 3): how far the computed `exp(B_j) v` is from the
  exact one, e.g. the Lanczos residual.

The controller (level 1) receives both estimates and the cost of each option,
and decides.

## 3. Repository layout

```
krylov-adaptive/                      git repository (code only)
├── krylov_adaptive/
│   ├── __init__.py                   public API (unchanged names)
│   ├── system.py                     System, Coupling: constructors (from_operators: arrays,
│   │                                     sparse, LinearOperator, callables), dense helpers
│   ├── run.py                        propagate, compare, reference_state, Result, Comparison
│   ├── registry.py                   method name -> (Scheme, Exponential, Controller)
│   ├── hamiltonian.py                Hamiltonian, Term, cost counting (§4.1, §5)
│   ├── fields.py                     gaussian_pulse, FS, unit helpers
│   ├── algebra/
│   │   ├── words.py                  words, WordOperator (trie), base-K graded algebra
│   │   ├── magnus.py                 Magnus series as words (any K, any order)
│   │   ├── dense.py                  Magnus series on matrices (the reference)
│   │   └── bch.py                    log(Π exp(X_j)) − Ω as words
│   ├── schemes/
│   │   ├── cfet.py                   CF4 / CF6 / CF8 tables, Legendre moments
│   │   ├── magnus.py                 Magnus with commutators; Magnus-4 conjugated (K = 2)
│   │   └── splitting.py              Lie, Strang, Yoshida 4/6, Blanes–Moan; time-dependent
│   │                                     coefficients by Legendre moments of c_k
│   ├── exponentials/
│   │   ├── krylov.py                 Lanczos / Arnoldi, nested basis, error estimates
│   │   ├── chebyshev.py              Chebyshev expansion
│   │   ├── diagonal.py               operator diagonal in the representation: phases
│   │   ├── dense.py                  diagonalize each term once, cache (small systems)
│   │   ├── taylor.py                 cheap one-body exponentials
│   │   └── select.py                 per-factor choice (§4.4)
│   ├── controllers/
│   │   ├── nw.py                     Niesen-Wright, Eq. 24 arbiter (τ and m together)
│   │   ├── truncation.py             BCH / Doubling / next-Magnus-term estimators (embedded: §10)
│   │   ├── doubling.py               step doubling (whole error)
│   │   ├── fixed.py                  fixed dt
│   │   └── single.py                 one step over the interval (time-independent H)
│   ├── fieldfree.py                  SIL (TD-ASCI Eq. 14), phipm, phipm adaptive (manuscript)
│   └── models/
│       ├── molecules.py              PySCF: CI sigma-vector, dipole / multipole operators,
│       │                             from_pyscf, N2+ after sudden ionization
│       ├── representations.py        MO basis, μ-eigenorbital basis, H0 eigenbasis (M states)
│       ├── spin.py                   Ising / Heisenberg / XXZ chains, driven or not
│       └── chain.py                  synthetic driven chain (tests, examples)
├── tests/
├── tutorials/
├── examples/
├── docs/design.md                    this file
├── README.md, pyproject.toml, LICENSE
└── research/                         IGNORED by git (see below)
```

`research/` holds `manuscript/`, `data/`, `scripts/`, `slurm/`, `notebooks/`
(manuscript notebooks), `Papers/` and notes. Scripts import the package like any
user (`import krylov_adaptive as ka`). On curie and on the LUIS cluster the copy
keeps the same layout: `PYTHONPATH=.:research/scripts`, and `research/slurm/env.sh`.

**Git.** The GitHub history is rewritten once, at the end (§9, phase 6), so that
the repository has only ever contained code. The full history stays in the local
copy.

## 4. Interfaces

Signatures are the contract; bodies are sketches.

### 4.0 Representation

```python
class Representation:
    """The basis of the state vector, and how each term acts in it."""
    def hamiltonian(self) -> Hamiltonian          # the terms, acting in this basis
    def diagonal(self, k) -> ndarray | None        # eigenvalues if term k is diagonal here
    def to_basis(self, psi_mo) -> ndarray          # once, at the start
    def from_basis(self, psi) -> ndarray           # once, at the end (and for observables)
```

| representation | what is diagonal | cost of H0 v | valid for |
|---|---|---|---|
| `MOBasis` (today) | nothing | one `contract_2e` | any CI model |
| `DipoleOrbitalBasis(axis)` | μ along `axis`: phase `Σ_{p occ} d_p` per determinant | one `contract_2e` (integrals rotated once) | **full CI in the active space only** (the space must be invariant under orbital rotations); one of several non-commuting one-body terms at a time |
| `EigenBasis(M=None)` | H0. Default `M=None` means M = N: dense `eigh`, no truncation (allowed up to `max_dim`, default 10 000; above it, an error asks for an explicit M). `M < N`: the M lowest states (dense for `dim <= 4000`, else `eigsh` on the H0 operator; a model Davidson later) | free (phases); μ is a dense M × M matrix, diagonalized once | M = N: always. M < N: dynamics confined to the M states (§6.2) |
| `Matrices` | nothing (or what the user diagonalizes) | user's matvec | synthetic models |

### 4.1 Hamiltonian

```python
@dataclass
class Term:
    op: Operator              # v -> H_k v (complex in, complex out)
    coeff: Callable | None    # c_k(t); None = the constant 1
    name: str                 # "H0", "mu_x", "Q_xz", ...
    hermitian: bool = True
    weight: float = 0.0       # cost of one product, in units of the main H0 v (§5)

class Hamiltonian:
    """H(t) = Σ_k c_k(t) H_k."""
    terms: list[Term]
    shift: float              # subtracted BY the Hamiltonian from the constant term (terms and fold are given unshifted)
    calls: list[int]          # products applied, per term

    def combination(self, w: Sequence[float]) -> Operator:
        """Σ_k w_k H_k as ONE product when the model can fold it (CI: one
        contract_2e with h1 = Σ w_k h1_k), else term by term.  Counted as one
        product of the most expensive term involved."""

    def at(self, t) -> Operator           # H(t), for the initial step
    def letters(self) -> list[Operator]   # each H_k alone, counted (for words)
    def cost(self) -> float               # Σ_k weight_k * calls_k
    def is_hermitian(self) -> bool        # all terms Hermitian and all c_k real
```

A model provides `combination` natively when its terms share one sigma-vector
routine. For molecules every term (H0, μ_x, μ_y, μ_z, quadrupoles, ...) is a
one- plus two-body operator, so any combination is one `contract_2e`.

**Any model.** The loop only sees `Term.op`, a map `v -> H_k v` on complex
vectors. A Hamiltonian can be built from anything that gives one:

```python
ka.System.from_operators(
    H0,                          # the constant term
    couplings=[(V, f)],          # (operator, coefficient c_k(t)) or (operator, c_k, name)
    psi0=psi0,                   # default: ground state of H0
    hermitian=None,              # H0: checked for matrices, assumed for callables; False -> Arnoldi
    fold=None,                   # optional: (w_0, ..., w_K) -> one matvec, if the model can fold
)
```

(`mu, f` instead of `couplings` is the K = 2 shorthand; `from_matrices` is the
same constructor.)

Each operator may be a NumPy array, a SciPy sparse matrix or `LinearOperator`,
or a plain callable `v -> H v`. Rules for the adapters:

- **Complex vectors in, complex out.** Matrices may be complex (spin models with
  σ_y, magnetic fields). A routine that only accepts real input (PySCF
  `contract_2e`) is wrapped by its model, which splits real and imaginary parts.
- **Folding.** Matrices fold automatically (`Σ w_k H_k` as one sparse matrix,
  built once per exponential). A callable folds only if the model passes `fold`.
- **Spectral bounds** (Chebyshev, Ritz shift) are exact for dense matrices up to
  4000, else from a short Lanczos run on the operator itself (Arnoldi, real
  parts, for a non-Hermitian one: centring only), so no model has to provide
  them.
- **Diagonal terms.** A sparse matrix with nothing off its diagonal is declared
  diagonal automatically. A model may declare a term diagonal (`diagonal=d`); the
  `Diagonal()` exponential then applies it as phases.

Spin models are a natural test bed: the driven transverse-field Ising chain
`H(t) = Σ J σ^z_i σ^z_{i+1} + h(t) Σ σ^x_i` is exactly `H0 + f(t) μ` (K = 2),
`Σ σ^z σ^z` is diagonal in the computational basis and `Σ σ^x` is diagonal
after one single-site rotation (the spin analogue of §6.1). `models/spin.py`
builds Ising / Heisenberg / XXZ chains as sparse matrices, for tests and examples.

### 4.2 Exponent

```python
@dataclass
class Exponent:
    """B = −i τ A (or θ A), with A built from the terms."""
    weights: tuple[float, ...] | None       # linear: A = Σ_k w_k H_k (folded by the model)
    words: dict | None                      # or A = scale · Σ_w c_w H_{w1} H_{w2} ...
    scale: complex = 1.0                    # Magnus: words hold Ω, scale = 1/(−iτ)
    kind: str = "krylov"                    # or "cheap": one-body, applied by Taylor
    theta: complex | None = None            # cheap factors: exp(θ A) with θ given

    def is_linear(self) -> bool
    def operator(self, H) -> Operator       # A as a matvec (folded if linear)
    def cost(self, H) -> float              # products per application of A
```

`A` does not contain τ, so a Krylov basis of `A` is reused for any τ
(this is what the NW arbiter needs, §4.6).

### 4.3 Scheme (level 2)

```python
class Scheme:
    order: int                                # p: local error O(τ^(p+1))
    def exponents(self, H, t, tau) -> list[Exponent]   # applied first to last
    def step(self, H, t, tau, v, exponential) -> (vector, StepInfo)
```

| scheme | exponents | constraints |
|---|---|---|
| `CFET("cf4" / "cf6" / "cf8")` | s linear exponents, `A_j = Σ_k (row_j · g_k / τ) H_k` with `g_k` the Legendre moments of `c_k` | any K |
| `Magnus(order)` | one exponent, `Ω^[n] / (−iτ)` as words | any K; cost grows fast with K and order |
| `Magnus(order, precompute=True)` | the same Ω, but each word's operator `C_w` (products and commutators of the `H_k`) formed **once** as a matrix; per step `Ω = Σ_w c_w(t, τ) C_w` is folded into one matrix | dense models only (`dim` up to a few thousand: spin chains, the test chain); one product per Krylov vector, like CFET, with one exponential per step instead of s. Memory: one dense matrix per word, up to K + K² + … + Kⁿ |
| `MagnusConjugated()` | `exp(θμ) exp(−iτ H̄) exp(−θμ)` (cheap, Krylov, cheap) | K = 2, μ one-body |
| `Splitting(name)` | factors of one term each: `"lie"` (order 1), `"strang"` (2), `"yoshida4"`, `"yoshida6"`, `"blanes_moan4"`, ... Time-dependent coefficients enter as averages of `c_k` over each sub-step (Legendre moments) | any K; Trotter 1 / 2 are `"lie"` / `"strang"` |
| `Exact()` | one exponent, `H` | field-free only |

### 4.4 Exponential (level 3)

```python
class Exponential:
    def build(self, A: Operator, v) -> Approximation

class Approximation:
    def result(self, m: int, tau: float) -> vector        # exp(−iτA) v at dimension m
    def error(self, m: int, tau: float) -> float          # a posteriori estimate, no new products
    def extend(self, m: int) -> None                      # grow the basis (nested)
    built: int                                            # vectors built so far
    breakdown: bool                                       # invariant subspace found
```

| exponential | parameters | notes |
|---|---|---|
| `Krylov(method="auto", m_max=60)` | `"lanczos"`, `"arnoldi"`, `"auto"` | auto: Lanczos if `H.is_hermitian()`, else Arnoldi. Small exponential by `eigh` (tridiagonal) or `expm` (Hessenberg). Same nested basis and NW error estimate for both. |
| `Chebyshev()` | spectral bounds from the Hamiltonian (`Hamiltonian(bounds=)`, `exponent.bounds(H)`; `System` gives Weyl bounds) | the degree follows τ and the tolerance (`to_tolerance`); no `m` for NW |
| `Diagonal()` | — | the factor's term is diagonal in the representation: `exp(−iτ c d) ⊙ v`, O(N), exact, no products |
| `Dense()` | — | diagonalizes each **term** once (cached); only for factors of one fixed term (splittings); `dim <= 4000` |
| `Taylor()` | — | for `kind="cheap"` exponents only |

**Per-factor choice.** A method gives one exponential per kind of factor; the
default rule is

```python
Select(diagonal=Diagonal(), cheap=Taylor(), default=Krylov())
# a factor of one term that is diagonal here -> Diagonal
# a "cheap" factor (one-body, small)          -> Taylor
# anything else                               -> Krylov (or Dense, if requested)
```

The NW controller only arbitrates `m` for the Krylov factors; `Diagonal`,
`Dense` and `Taylor` factors are exact (or tolerance-driven) and add no `m`
to choose.

### 4.5 Truncation estimator

```python
class TruncationEstimator:
    def measure(self, H, scheme, t, tau, v, exponential) -> float
        """Truncation error of ONE step of size tau from v."""
```

The controller measures every `every` steps (and whenever τ has doubled since
the last measurement), stores `C = err / τ^(p+1)` and extrapolates in between.

| estimator | what it measures | products per measurement (CF6) | depends on K |
|---|---|---|---|
| `BCH()` | leading term of `log(Π exp(B_j)) − Ω`, as words applied to v | ~125 for K = 2 | yes, ~K^(p+1) |
| `Doubling(inner=1e-2)` | `‖U_τ v − U_τ/2 U_τ/2 v‖ / (1 − 2^−p)`, each factor to `inner` × the step's truncation budget / s | ~3 s m (~150) | no |
| `NextMagnusTerm()` | `‖(Ω_{n+1} + Ω_{n+2}) v‖`, for `Magnus` | depends on order | yes |
| `Embedded(lower)` | difference to a lower-order scheme (future, §10) | ~s_low m | no |

`BCH` works with K letters since phase 1: word indices are base K
(`algebra/words.py`) and each factor's degree-1 part is its K weights. Measured
cost per measurement with K = 3 (chain-48, circular polarization, in `H0`
products): CF4 ~120, CF6 ~640–1090, CF8 ~4300–9700. The estimate itself is
accurate (within 3 % of the true one-step error). For K > 2 with CF8 its cost
dominates; `Doubling` is the alternative (`NW(truncation=Doubling())`, or
`truncation=` as a method option). Measured against `BCH` on chain-48, CF6:
within a factor 2 at τ = 0.3 and 0.6.

### 4.6 Controller (level 1)

```python
class Controller:
    def run(self, H, v0, t_final, scheme, exponential, tol, *, observe=None) -> Trajectory
```

| controller | decides | parameters |
|---|---|---|
| `NW(...)` | τ and m together by Eq. 24; truncation caps τ | `gamma=0.8, delta=1.2, every=None` (the scheme's own: CF4 4, CF6 20, CF8 10, Magnus 4), `truncation=` the scheme's own (`CFET`: `BCH()`, `Magnus*`: `NextMagnusTerm()`; `None`: off), `remeasure=2.0` (re-measure once τ exceeds 2 × the τ of the last measurement; `None`: never — the `magnus*_nw` methods use `None`, as the manuscript numbers were made that way; on chain-128 it changes ±1 measurement and <1 % of the cost), `magnus_share=0.5, krylov_profile=True, m=8, m_min=2, tau0=None`. `m_max` belongs to the exponential (`Krylov(m_max=60)`), and NW reads it from there |
| `StepDoubling(...)` | τ from the whole error of one step vs two half steps; each factor to `inner_safety · tol_step / s` (`to_tolerance`: Krylov grows m from `m_init`, Chebyshev sets its degree) | `m_init=2, dt0=None, safety=0.8, dt_min=1e-10, inner_safety=1e-2, keep_states=False`; the cap is the exponential's `m_max`. `cf*_sd` and `cf8_cheb` run it on `system.hamiltonian(centre=False)`, as the manuscript numbers were made (centred also meets tol) |
| `Fixed(dt)` | nothing; each factor to `tol_each` | `dt, tol_each=1e-12, m_init=2` (done in phase 3) |
| `Single()` | one step over the whole interval (or between output times); only with `Exact()` and an exponential that reaches `tol` at any τ (Chebyshev, Diagonal) | — |

`NW` requires an exponential whose `Approximation` answers `error(m, tau)` for
any `m <= built` without new products (Krylov does; Chebyshev only for its degree).

**`m` exists only for Krylov factors.** The controller asks each factor's
exponential whether it has a tunable size:

| exponential | tunable size | what NW does with it |
|---|---|---|
| `Krylov` | `m` (basis dimension) | arbitrates τ and m together (Eq. 24) |
| `Chebyshev` | degree, set by the tolerance for the given τ | τ only; the degree follows |
| `Taylor` | number of terms, set by the tolerance | τ only |
| `Diagonal`, `Dense` | none (exact) | τ only |

When no factor is Krylov (e.g. `split4_eig`: H0 diagonal, μ dense), there is no
`m` and no Krylov error: NW reduces to a τ controller driven by the truncation
estimate alone, `τ_new = τ (γ / ω_trunc)^(1/p)`. The same `NW` object covers
both cases; nothing has to be configured.

**Magnus convergence bound.** The Magnus series converges if
`θ = ∫_t^{t+τ} ‖H(s) − σ‖ ds < π` (sufficient, not necessary). Every
controller computes `θ` per step from the spectral bounds it already has
(`θ ≈ τ a_H0 + ‖μ̃‖ ∫|f|`, with `a_H0` the half-width of the centred H0 and `μ̃`
the centred μ) and records it in `StepRecord.theta`; the run reports the
fraction of steps with `θ > π`. `NW(magnus_guard=True)` turns it into a hard
cap, `τ <= τ_π`. Off by default: on N2+ the accepted steps exceed it at loose
tolerances while the measured errors stay within tolerance.

### 4.7 Trajectory

```python
@dataclass
class StepRecord:
    t: float; tau: float; m: int
    err_exp: float; err_trunc: float
    rejections: int; measured: bool
    cost: float                       # cumulative, in the cost model's units

@dataclass
class Trajectory:
    state: ndarray
    steps: list[StepRecord]
    decisions: list                   # every attempt, for diagnostics (optional)
    calls: dict[str, int]             # products per term name
    cost: float
    wall: float
```

`Result` (public) keeps its fields: `state, cost, steps, rejections, wall,
taus, ms, error`. `cost` stays "products of H0" by default, so all existing
numbers are unchanged.

## 5. Cost model

- Every product is counted per term (`Hamiltonian.calls`), plus wall time.
- `cost = Σ_k weight_k · calls_k`. Weights:
  - default `{H0: 1, every other term: 0}`, which is the current count;
  - `weights="measured"`: one product of each term is timed at start-up;
  - optional orthogonalization term `m · N` (Niesen-Wright Eq. 23).
- The NW arbiter prices `τ` and `m` options with this same cost, so its
  decisions follow what each system actually pays.
- Reports give both numbers: H0 products (machine independent) and wall time.
- Trotter with `Dense()` does no H0 products; it is compared by steps and wall time.
- In `EigenBasis(M)` (`*_eig`, `split4_dense`, `basis=`) the cost is in dense
  `M × M` products: a coupling product (Krylov, words) weighs 1, an H0 product
  (`M` phases) `1/M`, and each `Dense` factor adds 2 (`Hamiltonian.dense_products`).

## 6. K terms and multipoles

```python
s = ka.System.from_pyscf(mol, couplings=[
        ("x", fx),                            # an axis,
        ((1, 1, 0), fxy),                     # a polarization vector (normalized),
        (ka.dipole(mol, "z", origin=R0), fz), # or an AO matrix
        # later: (ka.quadrupole(mol, "xz", origin=R0), gxz), ...
    ])
```

- Dipole components from `int1e_r`, quadrupoles from `int1e_rr`, octupoles from
  `int1e_rrr`, all in the active space, length gauge.
- `origin`: `ka.dipole(mol, e, origin=None)` takes the molecule's common origin
  (0 unless set). For a dipole in a fixed-N CI space the origin only adds a
  multiple of the identity (a global phase), so the default keeps the
  numbers of `axis=` identical; quadrupoles will need it explicit.
- `f=` with a single field along `axis=` keeps working (K = 2), so the tutorial
  and the README do not change.
- K counts independent functions of time, not dipole components: a field
  polarized along `e` is ONE term `f(t) (e · μ)` (K = 2); circular or elliptic
  polarization is K = 3; pulses with different polarizations up to K = 4.
  `from_pyscf` sums entries that share the same `f` object into one term.
- `System.couplings` is the list of `Coupling(op, f, name, bounds, hermitian,
  diagonal)`; `system.mu`, `system.f` are the first one's (old scripts); assigning
  them after construction (`h2.f = pulse`) creates, updates or drops the first
  coupling and clears the cached matrices, and
  `dense(i)` / `eigenstates(i)` take a coupling's index or name. The
  eigenbasis representation (trotter) handles any K.
- With all terms one-body, `combination` folds them into one `contract_2e`:
  a CFET exponent costs one product whatever K is.
- Estimators: `BCH` for K = 2; for K > 2 measure its cost first, `Doubling`
  otherwise. `MagnusConjugated` raises for K > 2.

### 6.1 Making one-body terms diagonal

A one-body operator `μ = Σ_pq μ_pq a†_p a_q` with orbital matrix `μ = U d U†`
is diagonal in the determinants of the rotated orbitals `U`:
`μ |D⟩ = (Σ_{p occ} d_p) |D⟩`. So in a full-CI active space:

1. rotate the integrals once: `h1 → U† h1 U`, `eri → (U ⊗ U)† eri (U ⊗ U)`;
2. rotate ψ0 once (`pyscf.fci.addons.transform_ci`);
3. every μ factor is now a phase per determinant, O(N), exact;
   H0 v is still one `contract_2e`, at the same cost as before;
4. rotate the state back at the end (or compute observables in the new basis).

This is what makes splittings competitive at any size: per step, only the H0
factors cost products. It needs the CI space to be invariant under orbital
rotations (full CI in the active space: yes; selected CI as in TD-ASCI: no).
Only one of several non-commuting one-body terms (μ_x, μ_y, μ_z, quadrupoles)
can be diagonal at a time; the others go to `Krylov` or `Taylor`.

### 6.2 The eigenbasis `EigenBasis(M=None)`

H0 is two-body, so no orbital rotation makes it diagonal; its many-body
eigenstates do. By default the whole space is diagonalized (M = N, exact); a
smaller M truncates it.

**Measured on N2+ STO-3G** (3920 determinants, UV pulse, 10 fs;
`research/scripts/yoshida_eigbasis_test.py`):

- *Truncation does not work for sudden ionization.* ψ0 is spread over the
  cation spectrum: the lowest 800 states hold 96.9 % of it, 1600 hold 99.8 %.
  Propagating in M = 1600 states still ends with an error of 0.11; only M = N
  converges.
- *M = N with Yoshida 4 works and is order 4* (error 1.0e-3 · dt⁴, clean), but
  each step costs 6 dense products (19 ms, about 35 H·v): at equal error it is
  9–20 times slower than CF6 + NW (e.g. 3.6e-8: ~105 s against 7.5 s), and
  about 18 times faster than Strang.
- So the eigenbasis pays off for small spaces, for many propagations that
  reuse it, and for dynamics that stay in few states (ground-state start,
  weak resonant pulse). It is not the method for large CI spaces.

**Set-up, once.** Davidson for the M lowest states of H0 (`E_i`, `V_i`), then
`μ_ij = ⟨i|μ|j⟩` (M `contract_1e` products), then `μ = W d W†` (M³). Each
coupling term `μ_x, μ_y, ...` gives its own M × M matrix.

**Propagation.** Everything is M-dimensional and dense: H0 factors are phases
`e^(−iτE_i)`, μ factors are `W e^(−iτ c d) W†` (2 M² per factor), and no
`contract_2e` is needed. The cost per step depends on M, not on N.

**Reuse.** The basis depends only on H0 and the coupling operators, not on the
pulse: a scan over frequencies, intensities or delays pays the set-up once.

**What `tol` does not control: the truncation of the basis.** Three diagnostics,
reported with every run (`Result.diagnostics`):

1. *Initial weight outside the basis*: `1 − Σ_i |⟨i|ψ0⟩|²`, before propagating
   (`outside`); the run starts from the normalized projection, at distance
   `start_error` from ψ0.
2. *Leakage during the run*: H0 does not couple the basis to its complement,
   only the couplings do, so (Galerkin) `‖ψ(T) − V x(T)‖ <= start_error +
   ∫ ‖(1 − P) Σ_k c_k(t) μ_k V x(t)‖ dt`, a rigorous bound (`bound`). The
   integrand is `‖R (c_1 x, …, c_K x)‖`, with `R` the triangular factor of the
   QR of `[(1 − P) μ_1 V, …, (1 − P) μ_K V]` (formed once with the set-up):
   `(K M)²` per evaluation, nothing of size N. Trapezoidal rule over the
   accepted steps (`leak_every=1`); a warning when `bound > tol`. On the
   48-state chain it is 1.3–4 times the actual error.
3. *Convergence in M*: `ka.convergence_in_M(system, T, Ms)` repeats the run
   for each M and reports how much the final state moves to the next M.

**Cost of the set-up.** Davidson needs tens of H·v per root and stores M × N
numbers: for N2+ 6-31G (392 040 determinants), M = 100 is thousands of H·v
(about one CF6 + NW propagation) and ~300 MB; M = 1000 is ~3 GB. Worth it when
the basis is reused, or when few states take part.

**Strong or off-resonant pulses** populate many states; then M must grow and
the full-space methods (`cf6_nw`) remain the reference.

### 6.3 Time-independent H

With `H(t) = H0` (K = 1, no couplings) there is no propagator to approximate:
`exp(−iHt)` is exact, the scheme is `Exact()` (one factor, no truncation
error), and the whole problem is the exponential acting on a vector. It is the
simplest case of the same four levels, not a separate module.

**Default: Chebyshev over the whole interval.** One step of length `T`
(controller `Single()`), degree fixed a priori from the spectral bounds and
`tol`: about `ΔE·T/2 + O(log 1/tol)` products, three stored vectors, no
orthogonalization. Measured (2026-11-14, `research/data/chebyshev_*.json`):
for field-free real time it beats every Krylov scheme; on N2+ 6-31G the best
Krylov (`phipm_adaptive`, `m_max = 60`) costs 3.5×, with `m_max = 15` ~10×.

| method | scheme / exponential / controller | when |
|---|---|---|
| `chebyshev` (**default**) | `Exact()` / `Chebyshev(tol)` / `Single()`; at each requested output time, a new expansion over the interval since the previous one | large systems; final state or sparse output times |
| `eig` | `Exact()` / `Diagonal()` in `EigenBasis()` (M = N) / `Single()` | small systems; many output times (each is `V e^(−iEt) V† ψ`, no products) |
| `nw` = `phipm_adaptive` | `Exact()` / `Krylov()` / `NW(truncation=None)` | starts close to an eigenstate (Lanczos adapts to the spectral width of the vector, Chebyshev pays for the whole spectrum); no reliable bounds |
| `sil`, `phipm` | TD-ASCI Eq. 14 / NW with fixed `m` | the manuscript's comparison |

Chebyshev needs spectral bounds `[E_min, E_max]`: a few tens of Lanczos products
once per Hamiltonian (cached on `H`), padded by a safety margin. An
overestimate raises the cost proportionally; an underestimate breaks the
expansion, so the bounds are padded, never tightened.

**Imaginary time** `exp(−τH)` is the same machinery with the factor `−1` in
place of `−i` (`factor=` argument): Chebyshev (`Single()`, with the Bessel I
coefficients), `eig`, or `asil` (`nw`, `phipm`, `sil`); the ground state itself
is better obtained by Davidson/Lanczos directly. With a real factor the
exponentials return the vector up to a positive scale (the scale `exp(τ|E_lo|)`
would overflow) and `Single` normalizes; Chebyshev's `tol` is then relative to
`exp(−τ E_lo)`, the largest amplitude the bounds allow.

**Output times.** `times=[t1, t2, ...]`: Chebyshev restarts at each `t_i` (the
cost adds one `log(1/tol)` term per interval); Krylov + NW clips the step at
each `t_i`; `eig` evaluates each directly.

The manuscript methods (`sil`, `phipm`, `phipm_adaptive`) are in the
regression snapshot. If the common loop does not reproduce them exactly
(`fieldfree.py` uses Algorithm 4 details that the driven NW controller does
not), they stay as they are behind the same API (§10, question 2).

### 6.4 A time-dependent operator that is not a sum of terms (phase 8)

Everything above assumes `H(t) = Σ_k c_k(t) H_k` with constant `H_k` and
scalar `c_k`. Some models do not have that form: a potential that moves,
`V(x − x₀(t))`, a basis that rotates, or a matrix the user can only evaluate,
`t ↦ A(t)`. Phase 8 accepts such an operator, alone or added to the usual
terms:

```python
s = ka.System.from_function(A, psi0=None, H0=None, couplings=None,
                            hermitian=None, bounds=None, nodes=None)
# A(t): ndarray / sparse matrix ("matrix form"),
#       or LinearOperator / callable v -> A(t) v ("matvec form")
# H(t) = [H0 + Σ f_k(t) mu_k] + A(t)
```

**Reduction to the separable form, step by step.** On the step `[t, t + τ]`
the operator is evaluated at `q` Gauss–Legendre nodes `t_l = t + x_l τ`
(weights `w_l`, `Σ w_l = 1`) and replaced by its interpolant

    A(t + xτ) ≈ Σ_{n<q} P_n(x) L_n,     L_n = (2n+1) Σ_l w_l P_n(x_l) A(t_l),

with `P_n` the shifted Legendre polynomials. Within the step this is
`Σ_n c_n(s) L_n` with constant `L_n` and scalar coefficients: a `Hamiltonian`
like any other, valid for that step. `H.on(t, τ)` builds it; for a separable
`H` it returns `H` itself, so nothing changes there. CFET (the moments of
`P_n` are trivial), `Magnus` (words in the `L_n`: the commutators
`[A(t_i), A(t_j)]` come out as words), the estimators, Krylov and the NW
profile run unchanged on it. The controllers call `H.on(t, τ)` once per
attempt and use that object for the whole attempt (`exponents`, operators,
truncation measurement); the step-doubling half steps and the `Doubling`
estimator call it again for their own intervals. Nothing is hidden state: a
rejected attempt cannot mix letters of another.

This is the construction of Iserles and Nørsett and of Blanes, Casas and
Ros (review: Blanes, Casas, Oteo, Ros, Phys. Rep. 470, 151 (2009), §5.4):
there the `α_i = h^i A^{(i-1)}(t_½)/(i-1)!` generate a graded free Lie
algebra, an integrator of order `2s` needs `α_1 … α_s` only, and those come
from the first `s` moments, i.e. from `s` Gauss nodes (their Eqs. 245–250;
our `L_n` are the same moments in the Legendre basis). Our `cf4` with
quadrature moments is their Eq. 295 (two exponentials, `ρ = ¼ ± √3/6`);
`Magnus(4)` on two nodes is their Eq. 254. What the review does not cover is
error control ("variable step size techniques can be easily implemented"):
the estimators, the joint choice of `τ` and `m` and the global tolerance are
the part that is new here.

**How many nodes.** With the first `q` moments exact, the Magnus series of the
interpolant differs from the true one by `O(τ^(2q+1))`. For the *method*,
`q = p/2` keeps order `p` (the review's choice). For the *estimate* it is not
enough: `BCH` and `NextMagnusTerm` compare the scheme with the Magnus series
of the interpolant, not of `A`, so an interpolation error of the same order
`τ^(p+1)` would be invisible to them. Hence

| truncation estimate | nodes per step `q` |
|---|---|
| `BCH()`, `NextMagnusTerm()` (words) | `p/2 + 1` (interpolation error `O(τ^(p+3))`) |
| `Doubling()` (**the default for `A(t)`**), step doubling, none | `p/2` (the estimate sees the whole error) |

and never fewer than the moments the scheme reads (`CFET.moments`: 2, 4, 4 for
CF4, CF6, CF8). CF6:5Opt reads four: with three nodes it keeps order 6, but its
error is ~50× larger (moving well below), so CF6 always gets four. `nodes=` on
the system overrides the rule. The controller sets it
(`H.configure(scheme, truncation)`).

Measured (moving well, 24 sites, one CF6 step of τ = 0.3 from the exact state,
exact exponentials): `BCH` with four nodes gives estimate / true error
0.6–1.1; with three nodes, 0.01 (it compares against the wrong Magnus series);
`Doubling` 1.00.

**Default estimate for `A(t)`: `Doubling`.** The word estimates have as many
letters as nodes and grow like `K^(p+1)` (BCH for CF8 with five letters, `5^9`
coefficients per degree, took 35 GB before it was capped: `MAX_GRADED` in
`algebra/bch.py` now refuses it). In wall time `Doubling` won every case on the
moving well (tol 1e-6 to 1e-10, all at tol): CF4 3×, Magnus 4 1.4×, CF6 ~60×,
Magnus 6 6–12×. `truncation=BCH()` / `NextMagnusTerm()` still work on request.

**Re-measuring when τ falls.** NW extrapolates `C τ^(p+1)` from the last
measurement. On `A(t)` the first attempt (`tau_initial`) was far too long; it
was rejected, and the estimate extrapolated down to the τ finally taken
underestimated ~100× — that one step carried the whole global error (4× tol for
CF6, 30× for CF8). With `A(t)` NW therefore also re-measures once τ falls below
half the measured one (`remeasure_down=2`); for separable H it stays off, so
the manuscript numbers do not move (open question 8).

**Which basis for the letters.**

- *Matrix form:* the Legendre letters, scaled, `L̃_n = L_n / s_n` with
  coefficient `s_n P_n` and `s_n = ‖L_n‖_F / ‖L_0‖_F`, so that the size of a
  word sits in its coefficient and the word pruning means something (`L_n`
  carries `τ^n ∂_t^n A`; the coefficients `P_n` alone are all of order one).
  A letter with `s_n` below round-off is dropped (a part of `A` constant in
  time). Any combination `Σ w_n L̃_n` is formed as one matrix: one product
  per Krylov vector.
- *Matvec form:* the nodal values `A(t_l)` themselves, with the Lagrange
  coefficients `ℓ_l(x) = Σ_n (2n+1) w_l P_n(x_l) P_n(x)`: one letter
  application is one product (a Legendre letter would be `q`), and a
  combination is `Σ_l β_l A(t_l) v`, `q` products.

**Magnus with more nodes than the order needs.** With `q = p/2 + 1` the scheme
itself drops the words that contain a Legendre letter of degree `≥ p/2`, which
leaves the Magnus series of the first `p/2` moments (order `p`, as in the
review); those words go to the truncation estimate with `Ω_{n+1} + Ω_{n+2}`.
CFET needs nothing: a scheme with `c` moment columns ignores letters of degree
`≥ c`. Magnus of order 6 can be written with three commutators (review,
Eq. 251). Measured: with three Legendre letters the word trie of `magnus6`
costs ~150 products per Krylov vector (moving well, ~1100 products per step at
m ≈ 7), against ~37 for the nested form by hand count; CF6 with `Doubling`
costs ~55 per step there. The nested form is not implemented (open question 11).

**Shift.** The centre of the spectrum is subtracted from `H0` when there is
one; otherwise from the interpolant: from `L_0` (Legendre) or from every
`A(t_l)` (nodal; `Σ ℓ_l = 1`). The centre comes from `bounds=` (an enclosure
valid for all `t`) or from `A(0)`.

**Cost.** One product of `A(t)` has weight 1, like `H0`; `q` evaluations of
`A` per attempt are counted apart (`H.evaluations`), and repeated requests for
the same interval are cached. Matrix form: one product per Krylov vector of a
linear exponent; matvec form: `q`.

**What does not apply** (refused with a message): splittings and the
eigenbasis (`split*`, `trotter*`, `*_eig`: they need `H0` and fixed
couplings), `Magnus(precompute=True)` (it keeps word products across steps,
and the letters change every step), Chebyshev without `bounds=`.
`MagnusConjugated` needs `H0 + f μ`; the method `magnus4_nw` then runs
`Magnus(4)` with words instead (the same Ω, as `magnus4w_nw`). `dop853` evaluates `A(t)` directly.
Out of scope for phase 8, possible later: splittings of `A(t) + B(t)` with
each part easy to exponentiate (review Eqs. 297–304, GS6-4 / MN6-4; e.g.
`T + V(x − x₀(t))` on a grid), and a per-step interaction picture
`exp((s − t) A(t_½))` for highly oscillatory problems (review §5.8.1).

## 7. Lanczos or Arnoldi

`Krylov(method=...)`; `"auto"` picks Lanczos for Hermitian `A` (every term it
involves has `Term.hermitian`; `Exponent.is_hermitian`) and Arnoldi otherwise
(absorbing potentials). The current Lanczos already reorthogonalizes fully, so
Arnoldi (classical Gram-Schmidt twice) costs the same. Both expose the same
`Approximation`, the same nested basis and Eq. 9 estimate; on Hermitian input
they agree to round-off (same steps, states within 1e-11 on chain-64).

With a non-Hermitian H the controllers do not renormalize (the norm is the
physics), the initial NW step comes from Arnoldi, and `Chebyshev`, `Dense`
(`hermitian_only`) and `MagnusConjugated` refuse it. Complex coefficients
`c_k(t)` are not supported yet: the CFET moments are real.

## 8. Method registry

Every name that exists today maps to a combination. Names stay as they are.

| name | scheme | exponential | controller |
|---|---|---|---|
| `cf4_nw`, `cf6_nw`, `cf8_nw` | `CFET(p)` | `Krylov()` | `NW(every=4 / 20 / 10, truncation=BCH())` |
| `magnus4_nw` | `MagnusConjugated()`; `Magnus(4)` when H is not `H0 + f(t) μ` (several fields, sampled `A(t)`, non-Hermitian) | `Krylov()` + `Taylor()` | `NW(every=4, truncation=NextMagnusTerm())` |
| `magnus4w_nw`, `magnus6_nw` | `Magnus(4 / 6)` | `Krylov()` | `NW(every=4, truncation=NextMagnusTerm())` |
| `cf4_sd`, `cf6_sd`, `cf8_sd` | `CFET(p)` | `Krylov()` | `StepDoubling()` |
| `cf8_cheb` | `CFET("cf8")` | `Chebyshev()` | `StepDoubling()` |
| `trotter1`, `trotter2` | `Splitting("lie" / "strang")` in the eigenbasis of H0 | H0 factors `Diagonal()`, μ factors `Dense()` | `Fixed(dt)` |
| **new** `split4_nw`, `split6_nw` | `Splitting("yoshida4" / "yoshida6")` in `DipoleOrbitalBasis` | H0 factors `Krylov()`, μ factors `Diagonal()` | `NW(truncation=Doubling())` |
| `split4_dense` | `Splitting("yoshida4")` | `Dense()` | `StepDoubling()` (adaptive τ, no `m`); `control="nw"`: `NW(truncation=Doubling())` |
| `split4_eig`, `split6_eig` | `Splitting("yoshida4" / "yoshida6")` in `EigenBasis(M)` | H0 factors `Diagonal()`, μ factors `Dense()` | `StepDoubling()`, or `control="nw"`: `NW(truncation=Doubling())`, `every=4` |
| `cf6_eig` | `CFET("cf6")` in `EigenBasis(M)` | `Krylov()` on M × M | `NW()` |
| `dop853` | — | — | scipy `solve_ivp` (outside the three levels) |
| `chebyshev` (default for time-independent H), `eig` | `Exact()` (§6.3); `eig` in the eigenbasis of H0 | `Chebyshev()` / `Diagonal()` | `Single(times, factor)` |
| `nw` = `phipm_adaptive`, `phipm`, `sil` | — | — | `fieldfree.asil` (TD-ASCI comparison, unchanged; `factor=` passes through) |

New combinations need no new code, e.g. `ka.propagate(s, T, scheme=CFET("cf6"),
exponential=Krylov(30), controller=StepDoubling(), tol=1e-8)` (phase 4), or
`exponential=Krylov(method="arnoldi")`, `controller=NW(truncation=Doubling())`
(phase 5).

## 9. Phases

Each phase ends with the full test suite and the regression check passing on curie.

| phase | content | check |
|---|---|---|
| 0 | Regression snapshot **before any change**: for chain-128, N2+ CAS7 and H2, every method at 2–3 tolerances, store `cost, steps, rejections, state`. Move research files to `research/` (ignored); update curie / LUIS paths. | snapshot stored; scripts still run |
| 1 | `Hamiltonian`, `Krylov` (Lanczos), `CFET`, `NW` + `BCH` → `cf*_nw`; K general in the core (base-K algebra, `combination(*w)`, `fold(*w)`, CFET moments per coefficient) | identical to snapshot; K = 3 against DOP853, BCH words against dense `logm`, an off field component equals K = 2 |
| 2 | `Magnus`, `MagnusConjugated`, `Taylor`, `NextMagnusTerm`, `Select` → `magnus*_nw`; NW handles non-tunable factors (no `m`, no error; those before the first Krylov factor applied once per τ) | identical; Magnus with K = 3 against DOP853 |
| 3 | `StepDoubling`, `Fixed`, `Chebyshev` → `cf*_sd`, `cf8_cheb`; `Hamiltonian(bounds=)`; `to_tolerance` on Krylov, Taylor, Chebyshev | identical (with `OMP_NUM_THREADS=1`: threaded `contract_2e` changes the last bits) |
| 4 | `Splitting` (Lie, Strang), `Dense`, `Diagonal`, the H0 eigenbasis with M = N (`models/representations.py`) → `trotter*` (2 dense products per step, as before); `registry.py`, `run.py`, `system.py`, `fields.py`, `fieldfree.py`, `models/`; time-independent H (§6.3: `Exact()`, `Single(times, factor)`, Chebyshev default, `eig`, `sil`, `phipm`, `times=`, `factor=`); `propagate(scheme=, exponential=, controller=)`; old modules deleted, their entry points in `legacy.py`, imports of tests / research scripts / notebooks redirected | identical; tutorial runs; every research import resolves |
| 5 | `Magnus(precompute=True)` for dense models (§4.3); K general in the models: `Coupling`, `couplings=` in `from_operators` / `from_matrices` / `from_ci_integrals` / `from_pyscf`, `ka.dipole`; `from_operators` (arrays, sparse, LinearOperator, callables, complex; automatic fold and diagonal detection); `models/spin.py`, `System.spin_chain`; `Doubling` estimator; Arnoldi (`Krylov(method=)`, non-Hermitian H); `weights="measured"`; NW steps with no Krylov factor | K = 2 unchanged (regression identical); `tests/test_models.py` and phase-5 tests in `test_core.py` (170 tests pass). Precompute on the driven Ising chain (h = 0.5, n = 8, 10): see below |
| 6 | Research scripts rewritten on the new API (`ka.propagate`, controllers directly), `legacy.py` and the old `SplitHamiltonian` aliases deleted, tests off `legacy`; `system.f = ...` after construction syncs `couplings[0]` (a lone `mu` keeps a fold); README rewritten, tutorials; `pyproject` packages only `krylov_adaptive*`; rewrite GitHub history and push | 168 tests pass, regression identical; tutorial 01 and `examples/quickstart.py` run; old and new research scripts give identical numbers (`quick_td_bench`: same σ / steps, errors differ only through the reference, ~1e-11); history rewrite pending the user's go-ahead |
| 7a | `EigenBasis(M)` (`M=None`: all of H0's eigenstates, exact; `M < N`: the M lowest) with its three diagnostics (`Result.diagnostics`: start error, rigorous leakage bound, `ka.convergence_in_M`); `Splitting("yoshida4" / "yoshida6")` (Strang compositions, coefficients at each stage's midpoint, adjacent H0 factors merged, zero-field factors left out); `split4_eig`, `split6_eig`, `cf6_eig`, `split4_dense`; `basis=` in `propagate`; dense products counted (`Hamiltonian.dense_products`); the `Doubling` estimate reads differences below round-off as 0 (else NW's τ collapses under tight tol), NW stops if τ < 1e-12 T | 188 tests pass, regression identical. Measured orders 2.0 / 4.0 / 5.8–6.0 (chain-48, `Fixed`); M = N meets tol like the full-space methods; the bound holds (1.3–4 × the actual error on chain-48). N2+ (UV, 10 fs): see below |
| 8 | A time-dependent operator that is not a sum of terms (§6.4): `System.from_function`, `SampledHamiltonian` with `H.on(t, τ)` (Gauss nodes, Legendre letters for matrices, nodal letters for matvecs), `H.configure` (nodes by estimator), controllers and `Doubling` call `H.on`; `Magnus` splits off the letters above its order; `dop853` evaluates `A(t)` | 232 tests pass (39 in `tests/test_sampled.py`), regression identical; the same physics given separably and as `A(t)` (matrix, sparse, operator) meets tol; orders 4 / 6 / 4 / 6 with `Fixed`; BCH estimate / true error 0.6–1.1 with `p/2 + 1` nodes, 0.01 with `p/2`; `cf4` = review Eq. 295, `Magnus(4)` = Eq. 254; moving well against DOP853: see below |
| 7b | **Optional.** `DipoleOrbitalBasis` (μ diagonal by rotated orbitals, full space, no truncation) → `split4_nw`, `split6_nw` | same states as `MOBasis` |

"Identical" means the same `cost`, `steps` and `rejections`, and
`‖state − state_snapshot‖ <= 1e-12`.

**Phase 5 measurement: `Magnus(precompute=True)` on a driven Ising chain**
(`J Σ zz + 0.5 Σ x + f(t) Σ x`, Gaussian pulse E0 = 1, ω = 3, T = 5, curie,
4 threads). Products of H0 at tol 1e-6 / 1e-8 / 1e-10, n = 10 (dim 1024):

| method | cost | wall (s) |
|---|---|---|
| `cf6_nw` | 1418 / 2816 / 5356 | 0.12 / 0.22 / 0.42 |
| `magnus6_nw` (words) | 8544 / 16925 / 34904 | 0.53 / 1.06 / 2.20 |
| `magnus6_nw`, precompute | 1518 / 3166 / 6670 | 3.1 / 6.3 / 13.1 |
| `magnus4_nw` (conjugated) | 2234 / 6898 / 21729 | 0.32 / 1.01 / 3.12 |

Precompute cuts the products 5.5× and takes the same steps, but stays
1.1–1.25× above CF6 in products. In wall time it loses here: the chain is
sparse (a product costs ~nnz), while each precomputed step forms and applies
a dense `dim²` matrix. It pays off only where a product of H is itself dense
(dense models, `dim` of a few hundred: n = 8 is even with words). CF6 + NW
stays the method of choice.

**Phase 7a measurement: the eigenbasis on N2+** (UV pulse, 10 fs = 413 a.u.,
curie, 4 threads; `research/scripts/eigenbasis_n2.py`, `data/eigenbasis_n2_*.json`;
reference `cf6_nw` at 1e-11, checked against `split6_eig` at 1e-10: 6–7e-10).

*Truncated basis* (`split4_eig`, tol 1e-9): the final error falls slowly with M
and only M = N converges, as in the quick test. The bound is always above the
error (by 5–15×), so it flags the truncation correctly.

| M / N | CAS7 (N = 735): error / bound | STO-3G (N = 3920): error / bound |
|---|---|---|
| 0.05 | 0.87 / 6.4 | 1.2 / 6.3 |
| 0.2 | 0.41 / 2.8 | 0.40 / 4.9 |
| 0.4 | 0.079 / 1.7 | 0.15 / 1.8 |
| 0.8 | 0.015 / 0.29 | 7.5e-3 / 0.11 |
| 1 | 7.4e-10 / 0 | 7.7e-10 / 0 |

*M = N against the full space* (final error, wall time):

| method | CAS7 | STO-3G |
|---|---|---|
| `cf6_nw` tol 1e-7 / 1e-8 | 9.1e-10, 9.3 s / 1.4e-10, 12.9 s | 1.8e-9, 10.4 s / 3.8e-10, 14.4 s |
| `cf6_eig` tol 1e-7 / 1e-8 | 9.0e-10, 7.6 s / 7.7e-11, 10.8 s | 1.6e-9, 63 s / 3.8e-10, 88 s |
| `split6_eig` (NW) tol 1e-8 | 2.4e-9, 10.0 s | 2.3e-9, 101 s |
| `split6_eig` (SD) tol 1e-7 | 1.8e-10, 11.3 s | 4.1e-10, 131 s |
| `split4_eig` (NW) tol 1e-8 | 9.7e-10, 18.9 s | 1.1e-9, 320 s |

`cf6_eig` takes the same steps as `cf6_nw` (the same algorithm in another
basis). On CAS7 a dense 735² product costs about a `contract_2e` and all are
within 2× of each other; on STO-3G a dense 3920² product costs ~6 of them and
`cf6_nw` is 6–9× faster than any eigenbasis method (the quick test said 9–20×
for Yoshida 4). Yoshida 6 needs ~3× less time than Yoshida 4 at equal error.
NW with the `Doubling` estimate lands near tol; step doubling lands 5–50×
below it, and at equal final error the two cost about the same. CAS7 timings
were taken under load from other jobs (±50 %). Conclusion as before: the
eigenbasis is for small spaces or for many propagations that reuse it; CF6 + NW
stays the method for CI spaces of thousands of determinants.

**Phase 8 measurement: a sampled `A(t)`** (tight-binding chain of 24 sites
with a Gaussian well that moves, `V_i(t) = −2 exp(−((i − c(t))/2)²)`,
`c(t) = 6 + 1.5 t + 0.8 sin 2t`, T = 3, curie, 1 thread; reference DOP853
1e-13). Final error / wall time:

| method (default estimate: `Doubling`) | tol 1e-6 | tol 1e-8 | tol 1e-10 |
|---|---|---|---|
| `cf4_nw` | 4.5e-8, 0.06 s | 3.6e-10, 0.16 s | 3.9e-12, 0.48 s |
| `cf6_nw` | 3.6e-8, 0.03 s | 6.1e-10, 0.05 s | 6.6e-11, 0.09 s |
| `cf8_nw` | 3.2e-8, 0.07 s | 3.3e-9, 0.09 s | 1.8e-11, 0.16 s |
| `magnus4w_nw` | 1.4e-7, 0.06 s | 1.3e-9, 0.16 s | 1.3e-11, 0.49 s |
| `magnus6_nw` | 3.3e-7, 0.12 s | 2.7e-9, 0.23 s | 2.2e-11, 0.46 s |
| `cf6_nw`, `truncation=BCH()` (4 nodes) | 9.1e-8, 3.2 s | 6.9e-10, 5.9 s | — |

The same physics given separably (`H0 + f(t) μ`, chain-32) and as `A(t)`
(matrix, sparse, operator) meets tol with every method of the table and with
`cf6_sd`. Orders with `Fixed` steps: 4, 6, 4, 6 for `cf4`, `cf6`, `magnus4`,
`magnus6` (`p/2` nodes, CF6 four). `cf4` with two nodes equals the review's
Eq. 295 and `Magnus(4)` its Eq. 254 to 1e-12 (`tests/test_sampled.py`).
CF6 + `Doubling` stays the method of choice; for an operator given as a matvec
each Krylov vector costs `q` products (four for CF6) instead of one.

## 10. Open questions

1. **Embedded CFET pairs.** A lower-order scheme that shares exponentials with
   CF6 would give a truncation estimate almost for free. None is known to us;
   it could be a thesis contribution.
2. **Field-free inside the same loop.** `phipm` is `Exact()` + `Krylov()` +
   `NW(truncation=None)`, but `fieldfree.py` implements Algorithm 4 details
   (estimated `q̂` and `κ`) that the driven arbiter does not. Merge only if the
   manuscript numbers stay identical.
3. **NW with Chebyshev.** Needs an `error(degree, tau)` profile; not planned.
4. **Error floor of `cf6_nw`** at ~4e-11–1e-10 on 6-31G (step doubling reaches
   8e-12). To investigate after the rewrite, with the new diagnostics.
5. **Thread scaling** of `contract_2e` on the cluster (1–32 threads): measure,
   then document a recommended setting.
6. **High-order splittings for `H0 + f(t) μ`.** Composing time-symmetric Strang
   steps (Yoshida) keeps the order for time-dependent coefficients; the
   optimized non-autonomous splittings (Blanes, Casas, Murua) need their own
   coefficient tables. Yoshida 4 and 6 are in (phase 7a); Yoshida 6 is ~3×
   faster than Yoshida 4 on N2+. Optimized ones only if the eigenbasis route
   becomes interesting for larger spaces.
7. **`EigenBasis(M)`: how large M.** How M must grow with the pulse
   (frequency, intensity), and whether M can be grown during the run (add
   Davidson roots when leakage rises) instead of fixed in advance. The bound
   of §6.2 is rigorous but 5–15× pessimistic on N2+; for sudden ionization no
   M < N works (phase 7a), so this matters for ground-state starts.
8. **Measurement schedule of the truncation estimate.** `every` counts steps,
   so a short run (CF6: ~15 steps at tol 1e-8 on chain-48 with a circular
   field) is measured once, at t = 0 where the field is off, and the
   extrapolated `C τ^(p+1)` then underestimates the error under the pulse
   (5e-8 for tol 1e-8; 2.6e-9 with `every=1`). Re-measure also when the
   field has changed since the last measurement (e.g. the moments `g(c_k)`
   relative to those at the measurement), or count time instead of steps.
   Worst case: a field that is exactly zero at first (spin chain, phase 5
   tests). The measurement at zero field gives `C = 0`, and CF4 (`every=4`)
   ends at 5e-7 for tol 1e-8 while the field switches on; `every=1` gives
   it to tol.
9. **Velocity gauge and non-dipole couplings** (momentum, magnetic terms): the
   `Term` interface allows them; no model builds them yet.
10. **Splittings at tight tolerances.** `split6_eig` with NW misses tol by
   2.7× at 1e-9 and 6× at 1e-10 on CAS7 (T = 413 a.u.): the budget per step,
   `tol τ / T`, is then a few times the round-off of a 15-factor step, which
   the `Doubling` estimate reads as 0. Step doubling meets tol there but runs
   out of steps with Yoshida 4 at 1e-9. A floor relative to the budget
   (local tolerance instead of `tol τ / T`) would address both.
11. **Magnus 6 for a sampled `A(t)` with the minimum of commutators.** The
   review's Eq. 251 needs three nested commutators of `α_1, α_2, α_3`;
   applied to a vector that is ~37 products against ~150 for the word trie
   with three general letters. It needs an exponent applied as a nested
   expression (not a word sum). Worth it only if Magnus 6 is wanted for
   `A(t)`: CF6 with `Doubling` is already ~20× cheaper there.
12. **Re-measuring when τ falls, for separable H too.** Phase 8 found that a
   first attempt far too long makes the extrapolated truncation estimate
   ~100× too small for the step finally taken (§6.4). NW re-measures on a fall
   for `A(t)` only; whether to do it for separable H (the manuscript numbers
   would change slightly) is open.

