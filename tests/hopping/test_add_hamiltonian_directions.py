import numpy as np
import pytest

from pyqula import geometry
from pyqula.multihopping import MultiHopping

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


def test_the_sum_of_two_hilbert_spaces_is_refused():
    """The 1x1 cell of a spinless chain was broadcast by numpy into every
    entry of the spinful matrix, the spin-flip ones included, with no error:
    the bands of the sum were 0.44 and 2.03 at k=0.2, against 0.74 and 1.74
    for twice the hopping with the exchange."""
    g = geometry.chain()
    h = g.get_hamiltonian(has_spin=True)
    h.add_exchange([0., 0., 0.5])
    with pytest.raises(ValueError):
        g.get_hamiltonian(has_spin=False) + h


def test_a_hopping_written_on_one_cell_only_is_refused():
    """The chain with a second-neighbor hopping t2 has the band
    2 cos(k) + 2 t2 cos(2k), which needs the hopping to -2 as well as the one
    to 2. With one of them missing H(k) is not Hermitian, and the Hermitian
    solver would read a part of it"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    d = h.get_hopping_dict()
    d[(2, 0, 0)] = np.array([[0.3+0j]])
    with pytest.raises(ValueError):
        h.set_multihopping(MultiHopping(d))
    d[(-2, 0, 0)] = np.array([[0.3+0j]])
    h.set_multihopping(MultiHopping(d))
    e = h.get_bands(kpath=[[0.1, 0., 0.]], write=False)[1]
    k = 0.2*np.pi
    assert np.allclose(e, 2*np.cos(k) + 0.6*np.cos(2*k), rtol=0, atol=1e-10)
