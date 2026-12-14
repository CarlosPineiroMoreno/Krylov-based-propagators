"""Models: what H(t) is (docs/design.md, §3).

:mod:`.chain` is the synthetic driven chain of the tests; :mod:`.spin` builds
spin-1/2 chains as sparse matrices; :mod:`.molecules` builds CI Hamiltonians
with PySCF (imported only when used); :mod:`.representations` changes the basis
the vector lives in.
"""


def dipole(mol, direction="z", origin=None):
    """The electronic dipole along ``direction`` as an AO matrix
    (:func:`.molecules.dipole`; imports PySCF)."""
    from .molecules import dipole as _dipole
    return _dipole(mol, direction, origin)
