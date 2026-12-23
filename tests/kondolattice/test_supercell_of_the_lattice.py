"""A Kondo or Anderson lattice keeps the pairs of conduction and localized
sites of the cell it was built on. In a supercell of it only the moments of one
cell would hybridize, a gapless state in place of the Kondo insulator, so the
supercell is refused, and so is a cell of the same size with other lattice
vectors or with the sites in another order. The supercell of the conduction
electrons is the way to write the larger cell, and it has the energy of the
unit cell.
"""

import numpy as np
import pytest

from pyqula import geometry
from pyqula.andersonlattice import AndersonLatticeHamiltonian
from pyqula.kondolattice import KondoLatticeHamiltonian


def test_the_larger_cell_is_built_from_the_conduction_electrons():
    hc = geometry.chain().get_hamiltonian()
    kwargs = dict(J=3., filling=0.5, T=0.05, mf=(0.5, 0.),
                  return_total_energy=True)
    h1, e1 = KondoLatticeHamiltonian(hc).get_mean_field_hamiltonian(
        nk=20, **kwargs)
    hs = KondoLatticeHamiltonian(hc.get_supercell(2))
    h2, e2 = hs.get_mean_field_hamiltonian(nk=10, **kwargs)
    assert np.min(np.abs(h2.hybridization)) > 1.  # every moment hybridizes
    assert abs(e2/2 - e1) < 1e-5
    assert h1.get_supercell(1).geometry.r.shape == h1.geometry.r.shape
    for h in (h1, KondoLatticeHamiltonian(hc), AndersonLatticeHamiltonian(hc)):
        for n in (2, [[2]]):
            with pytest.raises(NotImplementedError):
                h.get_supercell(n)
        with pytest.raises(NotImplementedError):
            h.set_finite_system(n=2)


@pytest.mark.parametrize("lattice", [KondoLatticeHamiltonian,
                                     AndersonLatticeHamiltonian])
def test_another_cell_of_the_same_size(lattice):
    h = lattice(geometry.honeycomb_lattice().get_hamiltonian())
    for n in ([[1, 0], [0, 1]], [[1, 1], [0, 1]]): # c0, f0, c1, f1
        with pytest.raises(NotImplementedError):
            h.get_supercell(n)
    for n in (1, (1, 1)): # the cell itself
        r = h.get_supercell(n).geometry.r
        assert np.allclose(r - r[0], h.geometry.r - h.geometry.r[0])
