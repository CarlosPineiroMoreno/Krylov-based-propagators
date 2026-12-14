"""Spin-1/2 chains as sparse matrices, for tests and examples (docs/design.md, §4.1).

The driven transverse-field Ising chain ``H(t) = J sum z_i z_{i+1} + f(t) sum
x_i`` is exactly ``H0 + f(t) mu`` (K = 2) with ``H0`` diagonal in the
computational basis; ``sum y_i`` is a complex Hermitian coupling, and the
Dzyaloshinskii-Moriya term a complex Hermitian ``H0``.  Site 0 is the leftmost
factor of the Kronecker products; ``|up> = (1, 0)``, ``sigma^z |up> = |up>``.

    s = ka.System.spin_chain(8, "ising", f=lambda t: np.sin(t), drive="x")
"""

import numpy as np
import scipy.sparse as sp

__all__ = ["bond", "field", "hamiltonian", "pauli", "product_state"]

_PAULI = {"x": np.array([[0, 1], [1, 0]], dtype=complex),
          "y": np.array([[0, -1j], [1j, 0]]),
          "z": np.array([[1, 0], [0, -1]], dtype=complex)}


def _real_if_possible(A):
    A = sp.csr_matrix(A)
    if A.nnz == 0 or not np.abs(A.data.imag).any():
        return sp.csr_matrix(A.real)
    return A


def pauli(n: int, site: int, axis: str) -> sp.csr_matrix:
    """``sigma^axis`` on ``site`` of ``n`` (complex)."""
    left, right = sp.identity(2 ** site, format="csr"), sp.identity(2 ** (n - site - 1),
                                                                     format="csr")
    return sp.csr_matrix(sp.kron(left, sp.kron(_PAULI[axis], right)))


def field(n: int, axis: str, h: float = 1.0) -> sp.csr_matrix:
    """``h sum_i sigma^axis_i``."""
    return _real_if_possible(h * sum(pauli(n, i, axis) for i in range(n)))


def bond(n: int, axes: str, J: float = 1.0, periodic: bool = False) -> sp.csr_matrix:
    """``J sum_i sigma^a_i sigma^b_{i+1}`` for ``axes = "ab"`` (nearest neighbours)."""
    a, b = axes
    pairs = [(i, i + 1) for i in range(n - 1)] + ([(n - 1, 0)] if periodic and n > 2 else [])
    return _real_if_possible(J * sum(pauli(n, i, a) @ pauli(n, j, b) for i, j in pairs))


def hamiltonian(n: int, model: str = "ising", *, J: float = 1.0, h: float = 0.0,
                g: float = 0.0, delta: float = 1.0, dm: float = 0.0,
                periodic: bool = False) -> sp.csr_matrix:
    """``H0`` of a chain.

    ``"ising"``: ``J sum zz + h sum x + g sum z``.  ``"xxz"``: ``J sum (xx + yy
    + delta zz)``; ``"heisenberg"`` is ``delta = 1``.  ``dm=D`` adds ``D sum
    (x_i y_{i+1} - y_i x_{i+1})`` (complex Hermitian).
    """
    if model == "ising":
        H = bond(n, "zz", J, periodic)
        if h:
            H = H + field(n, "x", h)
        if g:
            H = H + field(n, "z", g)
    elif model in ("xxz", "heisenberg"):
        d = 1.0 if model == "heisenberg" else delta
        H = bond(n, "xx", J, periodic) + bond(n, "yy", J, periodic) + bond(n, "zz", J * d,
                                                                           periodic)
    else:
        raise ValueError(f"unknown spin model {model!r}: ising, xxz, heisenberg")
    if dm:
        H = H + bond(n, "xy", dm, periodic) - bond(n, "yx", dm, periodic)
    H = _real_if_possible(H)
    H.eliminate_zeros()
    return H


def product_state(n: int, kind: str = "up") -> np.ndarray:
    """``"up"``, ``"down"``, ``"neel"`` (up, down, up, ...) or ``"x"`` (all ``+x``)."""
    v = np.zeros(2 ** n)
    if kind == "up":
        v[0] = 1.0
    elif kind == "down":
        v[-1] = 1.0
    elif kind == "neel":
        v[sum(2 ** (n - 1 - i) for i in range(1, n, 2))] = 1.0
    elif kind == "x":
        v[:] = 2.0 ** (-n / 2)
    else:
        raise ValueError(f"unknown product state {kind!r}: up, down, neel, x")
    return v
