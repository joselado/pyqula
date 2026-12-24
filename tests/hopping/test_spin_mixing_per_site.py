import numpy as np

from pyqula import geometry


def test_spin_mixing_of_a_site_does_not_depend_on_the_cell():
    """Every site of the honeycomb lattice has three Rashba bonds of modulus
    0.2, and an in-plane field of 0.1 adds one onsite term"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_rashba(0.2)
    h.add_zeeman([0.06, 0.08, 0.3])
    for hi in (h, h.get_supercell(2)):
        assert np.allclose(hi.extract("hopping_spin_mixing"), 3*0.2**2)
        assert np.allclose(hi.extract("spin_mixing"), 3*0.2**2 + 0.1**2)
