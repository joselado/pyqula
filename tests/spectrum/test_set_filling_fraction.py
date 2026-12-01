"""set_filling at a filling between two whole numbers of states.

The Fermi level goes on the level that holds the fraction and h keeps
the filling, so the readouts fill that level in part: on the 12 states of
a small island set_filling(0.3) then get_filling() gives 0.3, where it
used to give the rounded 4/12. A whole count keeps the cut of before, bit
for bit.
"""
import numpy as np
import pytest

from pyqula import geometry, islands
from pyqula.filling import eigenvalues, get_fermi_energy


def _island():
    g = islands.get_geometry(name="honeycomb", n=1.2, nedges=3)
    h = g.get_hamiltonian()
    h.add_exchange([0.1, -0.2, 0.3])
    return h


def test_the_island_keeps_a_fractional_filling():
    h = _island()
    h.set_filling(0.3)
    assert h.filling==0.3
    assert abs(h.get_filling() - 0.3) < 1e-12 # at T=0, the step
    assert abs(h.get_filling(T=1e-3) - 0.3) < 1e-12
    dm = h.get_density_matrix()
    assert abs(np.trace(dm).real - 3.6) < 1e-10


@pytest.mark.parametrize("filling", [0.3123, 0.27])
def test_a_metal_keeps_a_fractional_filling(filling):
    """A spinful square lattice on a 10x10 mesh, 200 states, at a count
    between two whole numbers"""
    h = geometry.square_lattice().get_hamiltonian()
    h.add_exchange([0., 0., 0.3])
    h.set_filling(filling, nk=10)
    assert abs(h.get_filling(nk=10) - filling) < 1e-12


@pytest.mark.parametrize("filling", [0.25, 0.3, 0.5, 0.71])
def test_a_whole_count_keeps_the_cut_of_before(filling):
    """200 states times these fillings are whole numbers: the Fermi level
    is the midpoint of the rounded search, bit for bit"""
    h0 = geometry.square_lattice().get_hamiltonian()
    h0.add_exchange([0., 0.1, 0.3])
    ef = get_fermi_energy(eigenvalues(h0, nk=10), filling)
    h = h0.copy(); h.set_filling(filling, nk=10)
    ref = h0.copy(); ref.shift_fermi(-ef)
    assert np.array_equal(h.intra, ref.intra)


def test_a_changed_hamiltonian_forgets_the_filling():
    """set_filling on a Hamiltonian that carries a filling, then a second
    set_filling at another one: the last one wins"""
    h = _island()
    h.set_filling(0.3)
    h.set_filling(0.45)
    assert h.filling==0.45
    assert abs(h.get_filling() - 0.45) < 1e-12
