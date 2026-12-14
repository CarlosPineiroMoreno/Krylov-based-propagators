"""CASCI model systems, built with PySCF.

Provides the pieces the propagators need: a sigma-vector function, the initial
state ``mu_x |Psi_0>`` used for dipole autocorrelation functions, and -- for small
active spaces only -- the dense Hamiltonian, so that propagations can be checked
against ``scipy.linalg.expm``.
"""

from dataclasses import dataclass
from collections.abc import Callable, Sequence

import numpy as np
from pyscf import fci, gto, mcscf, scf

# Equilibrium geometry of water, the validation system of Ref. [1] (HOH ~ 104.5 deg).
WATER_GEOMETRY = [["O", (0.0, 0.0, 0.0)],
                  ["H", (0.0, -0.7570, 0.5860)],
                  ["H", (0.0, 0.7570, 0.5860)]]


@dataclass
class CASModel:
    """A CASCI Hamiltonian exposed as a sigma-vector."""

    matvec: Callable[[np.ndarray], np.ndarray]
    dim: int
    e_casci: float
    dipole_state: np.ndarray          # normalised mu_x |Psi_0>
    dipole_norm: float                # || mu_x |Psi_0> ||
    n_alpha_strings: int

    def dense_hamiltonian(self) -> np.ndarray:
        """Build H explicitly by applying the sigma-vector to each basis vector.

        Only for reference solutions on small active spaces -- the cost is
        ``dim`` sigma-vectors and ``dim**2`` complex storage.
        """
        H = np.zeros((self.dim, self.dim), dtype=np.complex128)
        for i in range(self.dim):
            e_i = np.zeros(self.dim)
            e_i[i] = 1.0
            H[:, i] = self.matvec(e_i)
        return H


def build_cas_model(geometry: Sequence = WATER_GEOMETRY,
                    basis: str = "6-31g",
                    ncas: int = 6,
                    nelecas: tuple[int, int] = (4, 4),
                    unit: str = "Angstrom",
                    charge: int = 0,
                    spin: int = 0,
                    dipole_component: int = 0) -> CASModel:
    """Run RHF + CASCI and return the pieces needed for propagation.

    ``dipole_component`` selects x/y/z (0/1/2) for the initial state, following
    Eq. 20 of Ref. [1]: ``m(0) = mu |Psi_0>``.

    Note that PySCF's ``contract_2e`` only accepts complex CI vectors from
    version 2.10 onwards; earlier releases raise a bare ``AssertionError``.
    """
    mol = gto.M(atom=list(geometry), basis=basis, unit=unit,
                charge=charge, spin=spin, verbose=0)
    mf = scf.RHF(mol).run()

    ncore = (mol.nelectron - sum(nelecas)) // 2
    casci = mcscf.CASCI(mf, ncas, nelecas)
    e_casci, _, fcivec, _, _ = casci.kernel()

    h1e, ecore = casci.get_h1eff()
    # Absorb the one-body part into the two-body tensor: PySCF's convention for
    # contract_2e, which then applies the full Hamiltonian in one call.
    h2e = fci.direct_spin1.absorb_h1e(h1e, casci.get_h2eff(), ncas, nelecas, 0.5)

    na = fci.cistring.num_strings(ncas, nelecas[0])
    nb = fci.cistring.num_strings(ncas, nelecas[1])
    dim = na * nb

    def real_matvec(x: np.ndarray) -> np.ndarray:
        hc = fci.direct_spin1.contract_2e(h2e, x.reshape(na, nb), ncas, nelecas)
        return hc.reshape(-1) + ecore * x

    def matvec(civec_flat: np.ndarray) -> np.ndarray:
        # contract_2e takes float64 only; H is real, so a complex vector is
        # applied as its real and imaginary parts.
        if np.iscomplexobj(civec_flat):
            return (real_matvec(np.ascontiguousarray(civec_flat.real))
                    + 1j * real_matvec(np.ascontiguousarray(civec_flat.imag)))
        return real_matvec(civec_flat)

    mo_active = mf.mo_coeff[:, ncore:ncore + ncas]
    dip_ao = mol.intor("int1e_r", comp=3)
    dip_mo = np.einsum("pi,xpq,qj->xij", mo_active, dip_ao, mo_active)
    m0 = fci.direct_spin1.contract_1e(
        np.asarray(dip_mo[dipole_component], dtype=np.float64),
        np.asarray(fcivec, dtype=np.float64), ncas, nelecas).reshape(-1)
    norm = float(np.linalg.norm(m0))

    return CASModel(matvec=matvec, dim=dim, e_casci=float(e_casci),
                    dipole_state=(m0 / norm).astype(np.complex128),
                    dipole_norm=norm, n_alpha_strings=na)


@dataclass
class CationModel:
    """Sudden-ionization start and the cation Hamiltonian it evolves under."""

    matvec: Callable[[np.ndarray], np.ndarray]
    dim: int
    psi0: np.ndarray                  # real, normalised
    e_neutral: float                  # total FCI energy of the neutral
    label: str
    # Active-space integrals, kept so a field can be added: H(t) = H + f(t) mu.
    h1: np.ndarray
    eri: np.ndarray
    mu: np.ndarray                    # -<p|z|q>, electronic dipole along the bond
    ncas: int
    nelec: tuple[int, int]            # of the cation


def dipole(mol, direction="z", origin=None) -> np.ndarray:
    """The electronic dipole ``-e . r`` along ``direction`` as an AO-basis matrix.

    ``direction``: ``"x"``, ``"y"``, ``"z"`` or a vector (normalized here).
    ``origin``: the origin of ``r`` (default the molecule's common origin,
    ``(0, 0, 0)`` unless set).  In a fixed-electron-number CI space a dipole's
    origin only adds a multiple of the identity -- a global phase -- but
    quadrupoles and higher multipoles depend on it (docs/design.md, §6).
    """
    if isinstance(direction, str):
        e = np.zeros(3)
        e["xyz".index(direction)] = 1.0
    else:
        e = np.asarray(direction, dtype=float)
        e = e / np.linalg.norm(e)
    if origin is None:
        r = mol.intor("int1e_r")
    else:
        with mol.with_common_orig(origin):
            r = mol.intor("int1e_r")
    return -np.einsum("x,xpq->pq", e, r)


def ci_matvec(h1: np.ndarray, eri: np.ndarray, ncas: int,
              nelec: tuple[int, int]) -> Callable[[np.ndarray], np.ndarray]:
    """``v -> H v`` for the one- plus two-body ``H`` in one ``contract_2e`` call."""
    h2 = fci.direct_spin1.absorb_h1e(h1, eri, ncas, nelec, 0.5)
    nb = fci.cistring.num_strings(ncas, nelec[1])

    def matvec(v: np.ndarray) -> np.ndarray:
        # Split by hand: PySCF 2.11 (curie's) asserts on complex CI vectors.
        if np.iscomplexobj(v):
            return matvec(np.ascontiguousarray(v.real)) + 1j * matvec(
                np.ascontiguousarray(v.imag))
        return fci.direct_spin1.contract_2e(h2, v.reshape(-1, nb), ncas,
                                            nelec).reshape(-1)
    return matvec


def build_n2_cation(R: float = 2.4, basis: str = "sto-3g",
                    ncas: int | None = None) -> CationModel:
    """Stretched N2+ after sudden removal of a beta electron.

    The charge-migration model of the stabilizer-states project
    (``no_basis_scan.setup``, ``neutral_fci`` and ``ionize`` there), rebuilt so
    the comparison does not depend on files that live on the cluster: RHF at
    bond length ``R`` with the irrep occupation of equilibrium, 1s frozen, exact
    singlet neutral, and a hole ``(3sg +/- 2su)/sqrt 2`` whose sign localises it
    on the nucleus at ``z = +R/2``.  ``ncas=None`` keeps every orbital above the
    core (STO-3G); 6-31G uses the lowest 12.

    The core energy is left out of ``matvec``, as there: it is a global phase.
    """
    import itertools
    from pyscf import ao2mo, symm

    geom = lambda r: f"N 0 0 {r / 2}; N 0 0 {-r / 2}"
    mol0 = gto.M(atom=geom(1.098), basis=basis, symmetry="D2h", verbose=0)
    mf0 = scf.RHF(mol0).run(conv_tol=1e-10, max_cycle=200)
    mol = gto.M(atom=geom(R), basis=basis, symmetry="D2h", verbose=0)
    mf = scf.RHF(mol)
    mf.irrep_nelec = dict(mf0.get_irrep_nelec())
    mf.run(conv_tol=1e-10, max_cycle=200)

    ncore = 2
    mo = mf.mo_coeff
    ncas = mo.shape[1] - ncore if ncas is None else ncas
    nel = mol.nelectron - 2 * ncore
    nelec, nelec_c = (nel // 2, nel // 2), (nel // 2, nel // 2 - 1)
    mc = mcscf.CASCI(mf, ncas, nel)
    h1, ecore = mc.get_h1eff(mo)
    eri = ao2mo.restore(1, mc.get_h2eff(mo), ncas)

    orbsym = list(symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, mo)
                  [ncore:ncore + ncas])
    C = mo[:, ncore:ncore + ncas]
    S = mol.intor("int1e_ovlp")
    a0, a1 = mol.aoslice_by_atom()[0][2:]
    P = np.zeros(S.shape[0])
    P[a0:a1] = 1
    Mt = C.T @ (S * P[None, :]) @ C
    Mt = (Mt + Mt.T) / 2
    occ = list(range(nelec[0]))[::-1]
    holes = [next(p for p in occ if orbsym[p] == ir) for ir in ("Ag", "B1u")]
    cands = [np.array((1,) + sg) / np.sqrt(len(holes))
             for sg in itertools.product((1, -1), repeat=len(holes) - 1)]
    coef = max(cands, key=lambda c: c @ Mt[np.ix_(holes, holes)] @ c)

    solver = fci.addons.fix_spin_(fci.direct_spin1.FCI(), ss=0, shift=0.5)
    solver.conv_tol, solver.max_cycle = 1e-10, 500
    e_neutral, c0 = solver.kernel(h1, eri, ncas, nelec, ecore=ecore)

    w = sum(cq * fci.addons.des_b(c0, ncas, nelec, q) for q, cq in zip(holes, coef))
    w = np.asarray(w).ravel()
    w /= np.linalg.norm(w)
    psi0 = w * np.sign(w[np.argmax(np.abs(w))])

    mu = -(C.T @ mol.intor("int1e_r")[2] @ C)

    return CationModel(matvec=ci_matvec(h1, eri, ncas, nelec_c), dim=psi0.size,
                       psi0=psi0, e_neutral=float(e_neutral),
                       label=f"N2+ {basis.upper()} R={R}", h1=h1, eri=eri,
                       mu=(mu + mu.T) / 2, ncas=ncas, nelec=nelec_c)


class DrivenCation:
    """``H(t) = H + f(t) mu`` for a :class:`CationModel`, length gauge.

    Exposes the interface of :class:`~krylov_adaptive.driven.DrivenModel` that
    the CFET propagators use.  ``a H + b mu`` is still a one- plus two-body
    operator, so ``b mu`` is folded into the one-body part and each product
    costs exactly one ``contract_2e`` -- the same price as the field-free H.
    """

    def __init__(self, cation: CationModel, f: Callable[[float], float],
                 h_bounds: tuple[float, float]):
        self.c, self.f, self.count = cation, f, 0
        self.dim = cation.dim
        self.h_bounds = h_bounds
        # A one-body operator's extreme many-body eigenvalues are sums of its
        # extreme orbital eigenvalues, one per electron of each spin: exact.
        w = np.linalg.eigvalsh(cation.mu)
        na, nb = cation.nelec
        self.mu_bounds = (w[:na].sum() + w[:nb].sum(),
                          w[::-1][:na].sum() + w[::-1][:nb].sum())

    def reset(self) -> None:
        self.count = 0

    def effective_matvec(self, a: float, b: float) -> Callable:
        mv = ci_matvec(a * self.c.h1 + b * self.c.mu, a * self.c.eri,
                       self.c.ncas, self.c.nelec)

        def counted(v):
            self.count += 1
            return mv(v)
        return counted

    def bounds(self, a: float, b: float) -> tuple[float, float]:
        """Enclosure of the spectrum of ``a H + b mu`` (Weyl), for Chebyshev."""
        h = sorted((a * self.h_bounds[0], a * self.h_bounds[1]))
        m = sorted((b * self.mu_bounds[0], b * self.mu_bounds[1]))
        return h[0] + m[0], h[1] + m[1]
