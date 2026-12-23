"""The crystal field of a site counts every neighbor within rcut, so it is a
property of the lattice and cannot depend on the unit cell we use to write
it: on a supercell every site must get the value of the unit cell.

The first test takes a cell long along a1 and short along a2, which needs a
different range of cells along the two directions. The second takes the
default rcut=6, a shell of neighbors of the honeycomb lattice: every site of
the pristine supercell has the same surroundings, so the crystal field is zero
and bulkedge_function calls every site bulk.
"""

import numpy as np
import pytest

from pyqula import geometry
from pyqula.crystalfield import bulkedge_function, cf_potential


@pytest.mark.parametrize("mode", ["full"])
def test_crystal_field_same_on_a_long_supercell(mode):
    g = geometry.square_lattice()
    v0 = cf_potential(g, rcut=6.3, vc=1.0, mode=mode)
    gs = g.get_supercell((12, 1))
    vs = cf_potential(gs, rcut=6.3, vc=1.0, mode=mode)
    assert len(vs) == 12
    assert np.max(np.abs(vs - v0[0])) < 1e-10


def test_equivalent_sites_have_no_crystal_field():
    g = geometry.honeycomb_lattice().get_supercell(3)
    h = g.get_hamiltonian(has_spin=False)
    h.add_crystal_field(0.2) # default rcut=6, on a shell of neighbors
    onsite = h.get_dense().intra.diagonal()
    assert np.max(np.abs(onsite)) < 1e-10
    f = bulkedge_function(g, vbulk=0., vedge=1.)
    assert np.max(np.abs([f(r) for r in g.r])) < 1e-10
