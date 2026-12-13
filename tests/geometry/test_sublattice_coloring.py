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


def test_a_lattice_that_is_not_bipartite_is_refused():
    g = geometry.triangular_lattice().get_supercell(2)
    with pytest.raises(ValueError, match="bipartite"):
        g.get_sublattice()


@pytest.mark.parametrize("make", [geometry.square_lattice_bipartite,
                                  lambda: geometry.bisquare_ribbon(2)])
def test_factory_sublattice_of_the_square_cell_is_bipartite(make):
    """The sublattice that the factory sets joins opposite signs on every
    first-neighbor bond, the images included, so a staggered potential or
    an antiferromagnetic guess is the Neel pattern and not a stripe"""
    g = make()
    s = np.array(g.sublattice)
    r = np.array(g.r)
    vs = [np.zeros(3)]
    if g.dimensionality >= 1:
        vs = [n1*np.array(g.a1) for n1 in (-1, 0, 1)]
    if g.dimensionality == 2:
        vs = [v + n2*np.array(g.a2) for v in vs for n2 in (-1, 0, 1)]
    nb = 0
    for v in vs:
        d2 = np.sum((r[:, None, :] - r[None, :, :] - v)**2, axis=2)
        i, j = np.nonzero(np.abs(d2 - 1.) < 1e-6)
        nb += len(i)
        assert np.all(s[i]*s[j] == -1)
    assert nb == 4*len(r) if g.dimensionality == 2 else nb > 0
