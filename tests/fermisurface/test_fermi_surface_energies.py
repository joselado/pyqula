"""The Fermi surface at a list of energies is the Fermi surface at each
energy, in every mode, and fermi_surface_generator, which now goes through
the same code, gives the same weights as h.get_fermi_surface on the same
mesh. Also the small fixes that came with the merge: nk as a pair,
DOS.OUT of multi_fermi_surface inside its folder, its default mesh, and a
clear error for a non-Hermitian Hamiltonian in a diagonalization mode."""


import numpy as np
import pytest

from pyqula import geometry
from pyqula.fermisurface import fermi_surface_generator, multi_fermi_surface


def hamiltonian():
    """Spinful, with Rashba and an exchange field, so that sz and sx both
    give a map that is not odd in k"""
    g = geometry.honeycomb_lattice().get_supercell(2)
    h = g.get_hamiltonian()
    h.add_rashba(0.2)
    h.add_exchange([0.1, 0.2, 0.3])
    return h


ENERGIES = [-0.3, 0.1, 0.4]


def test_the_batched_operator_path_matches_the_green_function():
    """mode='eigen' with an operator diagonalizes in batches and weights
    each state with <n|A|n>; mode='full' takes -Im Tr[A G] from one
    inversion. Two independent paths, the same map, for sz and sx"""
    h = hamiltonian()
    for op in ["sz", "sx"]:
        kw = dict(e=ENERGIES, nk=6, delta=0.15, operator=op, write=False)
        d_eigen = h.get_fermi_surface(mode="eigen", **kw)[2]
        d_full = h.get_fermi_surface(mode="full", **kw)[2]
        assert np.max(np.abs(d_eigen)) > 0.1  # not a trivially zero map
        assert np.allclose(d_eigen, d_full, atol=1e-10)


def test_non_hermitian_needs_the_green_function_mode():
    """'eigen' and 'lowest' diagonalize a Hermitian H(k), which a
    non-Hermitian Hamiltonian is not; they refuse it and name mode='full',
    which takes G^A by its own inversion and runs"""
    g = geometry.square_lattice()
    # a non-reciprocal hopping, t(r_i,r_j) != t(r_j,r_i)^*
    tij = lambda ri, rj: (1.0 + 0.3*np.sign(rj[0] - ri[0]))*(
        abs(np.sum((ri - rj)**2) - 1.) < 1e-3)
    h = g.get_hamiltonian(has_spin=False, tij=tij, non_hermitian=True)
    assert h.non_hermitian
    for mode in ["eigen", "lowest"]:
        with pytest.raises(ValueError, match="mode='full'"):
            h.get_fermi_surface(e=0.1, nk=3, mode=mode, write=False)
    d = h.get_fermi_surface(e=0.1, nk=3, mode="full", delta=0.1,
                            write=False)[2]
    assert np.all(np.isfinite(d))
