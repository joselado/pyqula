"""g.get_sublattice() two-colors the first-neighbor bonds of the cell. It
used to loop forever on a cell in two parts or with a bond length other
than one, and to return a coloring with equal neighbors on a lattice that
is not bipartite."""
import numpy as np
import pytest

from pyqula import geometry


def bonds(g, tol=1e-1):
    """In-cell pairs at unit distance, the bonds the coloring uses"""
    r = np.array(g.r)
    d2 = np.sum((r[:, None, :] - r[None, :, :])**2, axis=2)
    i, j = np.nonzero(np.triu((d2 > 1. - tol) & (d2 < 1. + tol)))
    return i, j


def colored(g):
    g.get_sublattice()
    return np.array(g.sublattice)


def test_bonds_join_opposite_colors_and_seed_does_not_matter():
    gs = [geometry.chain().get_supercell(6),
          geometry.square_lattice().get_supercell(4),
          geometry.honeycomb_lattice().get_supercell(3),
          geometry.cubic_lattice().get_supercell(2)]
    for g in gs:
        s = []
        for seed in range(3):
            np.random.seed(seed)
            s.append(colored(g))
        i, j = bonds(g)
        assert len(i) > 0
        assert np.all(s[0][i] == -s[0][j])
        for si in s[1:]: assert np.all(si == s[0]) # no random sign


def test_the_honeycomb_coloring_is_the_builder_one():
    g = geometry.honeycomb_lattice().get_supercell(3)
    s0 = np.array(g.sublattice)
    assert np.all(colored(g) == s0)


def test_a_cell_in_two_parts_colors_each_part():
    """A bilayer whose layers no bond joins: each layer gets the coloring
    of the single layer"""
    g1 = geometry.square_lattice().get_supercell(2)
    g = g1.copy()
    r2 = np.array(g1.r) + np.array([0., 0., 3.])
    g.r = np.concatenate([np.array(g1.r), r2])
    g.r2xyz()
    s = colored(g)
    s1 = colored(g1)
    n = len(g1.r)
    for part in [s[:n], s[n:]]:
        assert np.all(part == s1) or np.all(part == -s1)


def test_a_lattice_with_another_bond_length_is_refused():
    """A lattice of bond 1.42 has no unit bonds, so nothing to color"""
    g = geometry.square_lattice().get_supercell(2)
    g2 = g.copy()
    g2.r = 1.42*np.array(g.r)
    g2.r2xyz()
    with pytest.raises(ValueError, match="no such neighbor"):
        g2.get_sublattice()


def test_a_lattice_that_is_not_bipartite_is_refused():
    g = geometry.triangular_lattice().get_supercell(2)
    with pytest.raises(ValueError, match="bipartite"):
        g.get_sublattice()
