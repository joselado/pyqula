"""topology.chern(integration="qtci"): the Berry curvature summed over a
2^R x 2^R mesh on its quantics tensor cross interpolation, against the
integer and against the sum over the whole mesh, for small gaps, where the
curvature is a sharp peak at each valley."""
import random

import pytest

from pyqula import geometry, topology


@pytest.mark.parametrize("nk", [64, 128])
def test_small_gap_haldane_gives_the_integer(nk):
    """Spinful Haldane model with t2=0.05, C=2. The peaks of the two
    valleys have the same sign."""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_haldane(0.05)
    c = topology.chern(h, integration="qtci", nk=nk, write=False)
    assert abs(c - 2.) < 1e-3


def test_metal_with_a_small_pocket_equals_the_sum_over_the_mesh():
    """With a pocket at one valley the sum is not an integer, and it must not
    be refused as an unresolved insulator"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.05)
    h.add_sublattice_imbalance(4.5*0.05 - 0.05) # the gap at one valley is 0.1
    h.add_onsite(-0.1)
    (c, grid) = [topology.chern(h, integration=i, nk=64, write=False)
                 for i in ("qtci", "grid")]
    assert 0.5 < grid < 0.9
    assert abs(c - grid) < 1e-2


def test_valley_number_equals_the_sum_over_the_same_mesh():
    """Honeycomb lattice with a mass 0.05 and the valley operator. The
    search of the interpolation starts from random points, and a valley that
    it misses would change the result by about 1/2, so two seeds are used."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.05)
    grid = topology.chern(h, operator="valley", nk=128, write=False)
    assert abs(grid) > 0.9
    for seed in range(2):
        random.seed(seed)
        c = topology.chern(h, integration="qtci", operator="valley", nk=128,
                           write=False)
        assert abs(c - grid) < 1e-3
