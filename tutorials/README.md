# Student guide: real-time electron dynamics with `krylov_adaptive`

This package propagates a molecule's electronic wave function in time under a
laser pulse,

    i d/dt psi(t) = [ H0 + f(t) mu ] psi(t)

where `H0` is the molecular Hamiltonian (full CI in an active space),
`mu` is the dipole operator, and `f(t)` is the laser field.

Everything you need is four functions. You do not have to know how the
propagators work inside.

The tutorials are notebooks:

1. [`01_h2_laser_pulse.ipynb`](01_h2_laser_pulse.ipynb): H2 driven from its
   ground state to an excited state by a laser.
2. [`02_eigenbasis_and_splittings.ipynb`](02_eigenbasis_and_splittings.ipynb):
   LiH propagated in the eigenstates of `H0`, with splitting methods of order 2, 4
   and 6; keeping only the M lowest states, and how to tell when that is not
   enough (N2+ after sudden ionization). Takes about a minute.

---

## 1. Installation (VS Code)

PySCF only runs on **Linux or macOS**. On Windows, install
[WSL](https://learn.microsoft.com/windows/wsl/install), open VS Code with the
**WSL** extension, and do everything below inside WSL.

1. Install VS Code with the **Python** and **Jupyter** extensions.
2. Get the repository from your instructor. Then, in a terminal inside the repository folder:

   ```bash
   python3 -m venv .venv                     # Python 3.11 or newer
   .venv/bin/pip install -e ".[notebook]"
   ```

3. Open `tutorials/01_h2_laser_pulse.ipynb` in VS Code. Click **Select Kernel**
   (top right) → **Python Environments** → `.venv`.
4. Run the first cell. If `import krylov_adaptive` works, you are set.

---

## 2. The four functions

```python
import krylov_adaptive as ka

system = ka.System.from_pyscf(mol, f=pulse)      # 1. describe the problem
result = ka.propagate(system, T, "cf6_nw", 1e-8) # 2. propagate from t = 0 to T
p      = ka.populations(system, result.state)    # 3. look at the result
ref    = ka.reference_state(system, T)           # 4. a very accurate psi(T), to measure errors
```

### `ka.System`: the problem

A `System` holds `H0`, `mu`, the field `f(t)` and the initial state `psi0`.

| how | when |
|---|---|
| `ka.System.from_pyscf(mol, f=None, ncas=None, ncore=0, axis="z")` | any closed-shell molecule. Full CI in `ncas` orbitals above `ncore` frozen ones (default: all orbitals). Starts in the ground state. The field points along `axis`. |
| `ka.System.n2_cation(basis="sto-3g", ncas=7, pulse="uv")` | N2+ right after ionization: the hole moves between the two atoms (charge migration). |
| `ka.System.from_matrices(H0, mu, f, psi0)` | your own matrices: NumPy or SciPy sparse. |
| `ka.System.from_pyscf(mol, couplings=[("x", fx), ("y", fy)])` | a field with several components, e.g. circular polarization: one `(axis, f)` per independent function of time. |
| `ka.System.chain(dim=64)` | a small test model. |
| `ka.System.from_function(A, psi0=None)` | any `H(t)` given as a function: `A(t)` returns a matrix (or an operator `v -> A(t) v`). Use it when `H(t)` is not `H0 + f(t) mu`, e.g. a potential that moves. Runs with `cf*_nw`, `magnus*w_nw`, `magnus6_nw`, `cf*_sd`, `dop853`. |

Useful attributes and methods:

- `system.dim`: number of determinants. Check it before propagating; see "Limits" below.
- `system.psi0`: the initial state. You can replace it with any vector.
- `system.f`: the field. You can set it after building, e.g. `system.f = ka.gaussian_pulse(...)`.
- `system.eigenstates("H0")`: returns `(E, V)`, the energies and eigenvectors of `H0`.
- `system.dense("mu")`: the dipole matrix.

### Laser pulses

```python
f = ka.gaussian_pulse(E0=0.03, omega=0.95, sigma=40.0, t0=160.0)
# f(t) = E0 * exp(-(t - t0)^2 / (2 sigma^2)) * cos(omega (t - t0))
```

`f` is a plain Python function of `t`, so any `def f(t): ...` works too.

**Units are atomic units everywhere:**
- energy: hartree;
- time: 1 a.u. = 0.0242 fs, and `ka.FS` = 41.34 a.u. per femtosecond;
- field: 1 a.u. = 5.14e11 V/m.

### `ka.propagate`: running

```python
r = ka.propagate(system, T, method="cf6_nw", tol=1e-8)
```

The result `r` contains:

| field | meaning |
|---|---|
| `r.state` | psi(T) |
| `r.steps` | number of time steps taken |
| `r.taus` | the length of every step |
| `r.cost` | number of `H0 v` products (the expensive operation) |
| `r.wall` | seconds it took |
| `r.error` | `‖psi(T) − reference‖`, only if you passed `reference=ref` |
| `r.diagnostics` | `*_eig` methods only: a guaranteed bound on the error of keeping `M` states (Tutorial 2) |

`print(r)` shows a one-line summary.

**Which method?**

| method | use it for |
|---|---|
| `"cf6_nw"` | **the default.** You give a tolerance `tol`, and it chooses the time step (and Krylov size) by itself. Smaller `tol` gives a more accurate and slower run; `1e-6` to `1e-10` are sensible. |
| `"cf4_nw"`, `"cf8_nw"` | the same idea at 4th and 8th order. |
| `"trotter1"`, `"trotter2"` | the classic split-operator methods (1st and 2nd order). **Here `tol` is the fixed time step `dt`**, chosen by you. They need dense matrices, so `dim <= 4000`. |
| `"dop853"` | a general-purpose ODE solver (SciPy). Slow, independent check. |
| `"cf6_sd"` | CF6 with classic step doubling, for comparisons. |
| `"split6_eig"`, `"split4_eig"` | splittings of order 6 and 4 in the eigenstates of `H0` (`dim <= 10000`). `M=40` keeps only the 40 lowest states: much faster, but check `r.diagnostics` (Tutorial 2). |
| `"cf6_eig"` | `cf6_nw` in the eigenstates of `H0`; also takes `M=`. |

`ka.methods()` lists all of them with their options.

**Fixing the step or the Krylov size.** The adaptive methods choose both by
themselves. To fix one of them (for example, to study its effect):

```python
ka.propagate(system, T, "cf6_nw", 1e-8, fixed_dimension=10)     # m = 10 always, tau adaptive
ka.propagate(system, T, "cf6_nw", 1e-8, fixed_time_step=0.05)   # tau = 0.05, m adaptive
ka.propagate(system, T, "cf6_nw", fixed_time_step=0.05, fixed_dimension=10)  # nothing adaptive
```

`fixed_dimension` cannot exceed `system.dim`: at `m = dim` the Krylov exponential
is exact (a larger value is reduced to `dim`, with a warning).

### Following the dynamics during the run

Pass `observe=` a function. It is called after every step with the time and the
current state:

```python
times, pops = [0.0], [ka.populations(system, system.psi0)]

def record(t, psi):
    times.append(t)
    pops.append(ka.populations(system, psi))

r = ka.propagate(system, T, "cf6_nw", 1e-8, observe=record)
```

`ka.populations(system, psi)` returns `|<k|psi>|^2` for every eigenstate `k` of
`H0`, from lowest to highest. The same pattern gives any other observable,
for example the dipole moment `np.vdot(psi, system.mu(psi)).real`.

`observe` works with every method except `dop853`, `nw`, `phipm` and `sil`.

### Measuring the error and comparing methods

```python
ref = ka.reference_state(system, T)              # converged to ~1e-10
r = ka.propagate(system, T, "cf6_nw", 1e-8, reference=ref)
print(r.error)

c = ka.compare(system, T, ["cf6_nw", "cf6_sd"], tols=[1e-6, 1e-7, 1e-8, 1e-9])
print(c)          # every run, and the cost of each method at equal error
c.plot()          # error vs cost
```

Note that for `trotter*` the cost counts steps, not `H0 v` products, and for the
`*_eig` methods it counts dense matrix products. Compare
Trotter with the others by number of steps or by `r.wall`.

---

## 3. Limits and tips

- **Size.** `dim` grows very fast with the number of orbitals and electrons:
  - H2 / STO-3G: 4 determinants.
  - LiH / STO-3G: 225.
  - N2+ / STO-3G: 3920.

  Up to a few thousand, everything runs in seconds to minutes. `populations`,
  `eigenstates`, `dense` and Trotter build dense matrices, so they need
  `dim <= 4000`. For bigger systems use `ncas=` to reduce the active space.
- **Energies** exclude the nuclear repulsion and the frozen-core energy. Only
  differences matter for the dynamics.
- **The `mu` axis** is the one of `from_pyscf(..., axis=)`. Place the molecule
  along it, e.g. `"H 0 0 -0.37; H 0 0 0.37"` for `axis="z"`.
- **Resonance.** To excite state `k` from the ground state, use
  `omega = E[k] - E[0]`. The laser only reaches `k` if the transition dipole
  `<0|mu|k>` is not zero (tutorial 1 shows how to check).
- **Too slow?** Loosen `tol`, shorten `T`, or reduce `ncas`.
