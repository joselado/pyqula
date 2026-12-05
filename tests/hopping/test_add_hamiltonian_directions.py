import numpy as np

from pyqula import geometry

# add_hamiltonian looped over the directions the *target* already had, so
# any lattice direction present only in the Hamiltonian being added was
# dropped, silently: adding a second-neighbour hopping to a first-neighbour
# chain left it bit-identical.


def second_neighbor(r1, r2):
    """Hopping matrix connecting sites two lattice constants apart"""
    m = np.zeros((len(r1), len(r2)), dtype=np.complex128)
    for i in range(len(r1)):
        for j in range(len(r2)):
            if 1.9 < np.linalg.norm(r1[i] - r2[j]) < 2.1:
                m[i, j] = 0.5
    return m


def test_it_matches_the_hamiltonian_sum():
    """Hamiltonian addition (algebratk/hamiltonianalgebra) merges the two
    multihopping dictionaries correctly, so it is an in-repo reference for
    what add_hamiltonian must produce."""
    g = geometry.chain()
    h0 = g.get_hamiltonian()
    h = h0.copy()
    h.add_hopping_matrix(second_neighbor, nc=3)
    ref = h0 + g.get_hamiltonian(mgenerator=second_neighbor,
                                 is_multicell=True, nc=3)
    (k1, e1) = h.get_bands(nk=30, write=False)
    (k2, e2) = ref.get_bands(nk=30, write=False)
    assert np.max(np.abs(np.sort(e1) - np.sort(e2))) < 1e-10
