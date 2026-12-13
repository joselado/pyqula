import numpy as np

from pyqula import geometry
from pyqula import klist


def test_chern_on_a_rectangular_kmesh():
    """The Chern number on a kmesh with a different number of points along
    each direction is the one of nk=[n1,n2]: the plaquettes close on the
    mesh and the sum is the integer of Fukui-Hatsugai-Suzuki"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.15)
    h.add_sublattice_imbalance(0.1)
    c = h.get_chern(nk=[12, 8], write=False)
    assert np.isclose(c, 1., atol=1e-6)
    ck = h.get_chern(kmesh=klist.kmesh(2, nk=[12, 8]), write=False)
    assert np.isclose(ck, c, atol=1e-6)
