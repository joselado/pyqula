"""set_filling at a filling between two whole numbers of states.

The Fermi level goes on the level that holds the fraction and h keeps
the filling, so the readouts fill that level in part: on the 12 states of
a small island set_filling(0.3) then get_filling() gives 0.3, where it
used to give the rounded 4/12. A whole count keeps the cut of before, bit
for bit.
"""
import pytest

from pyqula import geometry


@pytest.mark.parametrize("filling", [0.3123])
def test_a_metal_keeps_a_fractional_filling(filling):
    """A spinful square lattice on a 10x10 mesh, 200 states, at a count
    between two whole numbers"""
    h = geometry.square_lattice().get_hamiltonian()
    h.add_exchange([0., 0., 0.3])
    h.set_filling(filling, nk=10)
    assert abs(h.get_filling(nk=10) - filling) < 1e-12
