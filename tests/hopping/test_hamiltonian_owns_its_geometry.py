"""The matrices and the positions of a Hamiltonian belong together. A change of
the geometry it was built from, done afterwards, moves neither, so a term added
later is built on the positions of the matrices: the Haldane gap of the
honeycomb lattice is 9 t2 also when the lattice given is strained in between.
"""

from pyqula import geometry


def test_a_later_change_of_the_geometry_does_not_reach_h():
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    g.add_strain(0.2)
    h.add_haldane(0.05)
    assert abs(h.get_gap() - 0.45) < 1e-6
