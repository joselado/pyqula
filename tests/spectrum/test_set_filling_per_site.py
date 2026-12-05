"""h.set_filling() with one filling per site.

A per-site array used to go down the lattice-averaged route, which adds
the array to a float and raised TypeError, and even with average=False the
range guard converted the whole array with float() and raised as well. The
per-site solver it should reach already existed. Each filling keeps the
scalar convention, the fraction of the states of that site that are
occupied, so the occupancy per site is filling*2 when spinful."""
import numpy as np
import pytest
from pyqula import geometry


def _island(has_spin):
    g = geometry.chain().supercell(4)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=has_spin)
    if has_spin: h.add_exchange([0.3, 0.5, 0.2])
    return h


@pytest.mark.parametrize("has_spin", [True])
def test_island_reaches_every_site_filling(has_spin):
    h = _island(has_spin)
    f = np.array([0.3, 0.6, 0.45, 0.7])
    h.set_filling(f)
    nper = 2 if has_spin else 1
    # the solver works with the same broadening, so compare with it
    occ = h.get_vev(delta=1e-2)/nper
    assert np.max(np.abs(occ - f)) < 1e-4
