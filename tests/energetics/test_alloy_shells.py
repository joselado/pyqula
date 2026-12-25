"""The energy of an alloy counts the neighbors of every shell."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.energeticstk.alloytk import Alloy


@pytest.mark.parametrize("lattice, z1, z2, decimals", [
    (geometry.honeycomb_lattice, 3, 6, None),
    (geometry.square_lattice, 4, 4, None),
    (geometry.honeycomb_lattice, 3, 6, 3)]) # positions as in a file
def test_energy_per_site_is_the_number_of_neighbors(lattice, z1, z2, decimals):
    """With the same coupling for every pair of species, 1 between first
    neighbors and 100 between second neighbors, the energy per site is
    z1 + 100 z2, with z1 and z2 the number of neighbors of each shell"""
    a = Alloy(lattice())
    a.supercell(3)
    if decimals is not None:
        a.r, a.a1, a.a2 = [np.round(x, decimals) for x in (a.r, a.a1, a.a2)]
        a.setup_distances()
    J = {(i, j, shell): v for i in range(2) for j in range(2)
         for (shell, v) in ((1, 1.), (2, 100.))}
    a.nspecie = 2
    a.setup_interaction(J)
    assert abs(a.get_energy()/a.n - (z1 + 100.*z2)) < 1e-8
