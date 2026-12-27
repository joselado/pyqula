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
    a.setup_interaction(J)
    assert abs(a.get_energy()/a.n - (z1 + 100.*z2)) < 1e-8


def test_the_energy_does_not_depend_on_the_cell():
    """The triangular lattice has 6, 6, 6 and 12 neighbors in its first four
    shells, also in the cell of a single site, whose neighbors all sit in
    other cells. An interaction with more shells than there are within the
    cutoff distance is refused"""
    for n in (1, 2):
        a = Alloy(geometry.triangular_lattice())
        a.supercell(n)
        for (shell, z) in enumerate((6, 6, 6, 12)):
            J = np.zeros((shell + 1, 1, 1))
            J[-1] = 1.
            a.setup_interaction(J)
            assert abs(a.get_energy()/a.n - z) < 1e-8
        d2 = a.ds[2]**2  # the third shell, with a function of the distance
        a.setup_interaction(lambda x, i, j: float(abs(x - d2) < 1e-3))
        assert abs(a.get_energy()/a.n - 6.) < 1e-8
        a.setup_interaction(np.ones((len(a.ds) + 1, 1, 1)))
        with pytest.raises(ValueError):
            a.get_energy()


def test_the_table_holds_every_species():
    """Three species in stripes on the triangular lattice, with an energy
    for the pairs of the first two only, set before the species are: each
    bond counts twice, as in the sum over pairs done by hand. An array for
    two species is refused"""
    a = Alloy(geometry.triangular_lattice())
    a.supercell(3)
    J = {(0, 0, 1): 1., (0, 1, 1): 3., (1, 1, 1): 7.}
    a.setup_interaction(J)
    a.set_species([0, 1, 2]*3)
    table = np.zeros((3, 3))
    table[:2, :2] = [[1., 3.], [3., 7.]]
    e = 0.
    for i in range(a.n):
        for j in range(a.n):
            for n in range(-2, 3):
                for m in range(-2, 3):
                    d = a.r[i] - a.r[j] - n*a.a1 - m*a.a2
                    if abs(np.linalg.norm(d) - 1.) < 1e-6:
                        e += table[a.specie[i], a.specie[j]]
    assert e > 0. and abs(a.get_energy() - e) < 1e-8
    a.setup_interaction(table[:2, :2])
    with pytest.raises(ValueError):
        a.get_energy()
