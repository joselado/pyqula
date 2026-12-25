import numpy as np
import pytest
from scipy.spatial.distance import pdist

from pyqula import geometry


def _shells_by_brute_force(g, n):
    """Oracle: the n smallest distinct distances among every pair of sites
    of the same supercell neighbor_distances uses"""
    nsuper = max([n//len(g.r) + 3, 3])
    r = np.array(g.supercell(nsuper).r)
    d = np.unique(np.round(pdist(r), 6))
    return d[d > 0.][0:n]


def _geometries():
    g = geometry.square_lattice().get_supercell(4)
    g.dimensionality = 0
    return [g, geometry.chain(), geometry.honeycomb_lattice(),
            geometry.triangular_lattice(), geometry.kagome_lattice(),
            geometry.cubic_lattice(), geometry.diamond_lattice()]


@pytest.mark.parametrize("n", [4])
def test_neighbor_shells_match_every_pair(n):
    """neighbor_distances finds the shells with a KD-tree inside a growing
    radius, linear in the number of sites, where it used to fill the
    distance of every pair (28 s at 10,000 sites, an 80 GB array at
    100,000); the shells are the same as those of every pair, and there
    are as many as were asked for"""
    for g in _geometries():
        out = g.neighbor_distances(n=n)
        assert np.array_equal(out, _shells_by_brute_force(g, n))
        assert len(out) == n


def test_neighbor_shells_of_a_skewed_cell():
    """The shells of a lattice do not depend on the lattice vectors chosen
    for it: the square lattice with a2 = (n,1), and the cubic one with a2 and
    a3 skewed too"""
    for n in (6, 10):
        g = geometry.square_lattice().get_supercell(
                [[1, 0, 0], [n, 1, 0], [0, 0, 1]])
        for num in (2, 4):
            assert np.allclose(g.neighbor_distances(n=num),
                               np.sqrt([1., 2., 4., 5.])[:num], atol=1e-5)
    g = geometry.cubic_lattice()
    (a1, a2, a3) = (g.a1, g.a2, g.a3)
    g.a2, g.a3 = a2 + 6*a1, a3 + 5*a1 + 7*a2
    assert np.allclose(g.neighbor_distances(n=4), np.sqrt([1., 2., 3., 4.]),
                       atol=1e-5)


def test_neighbor_shells_do_not_depend_on_how_the_sites_are_written():
    """A site of the honeycomb lattice written three cells away, and a flat
    cell whose first shells are all along its short vector"""
    g = geometry.honeycomb_lattice()
    r = np.array(g.r)
    r[1] = r[1] + 3*g.a1
    g.x, g.y, g.z = r.T
    g.xyz2r()
    assert np.allclose(g.neighbor_distances(n=3), np.sqrt([1., 3., 4.]),
                       atol=1e-5)
    g = geometry.square_lattice().get_supercell([1, 4])
    g.a1 = 0.1*g.a1
    g.xyz2r()
    assert np.allclose(g.neighbor_distances(n=4), [0.1, 0.2, 0.3, 0.4],
                       atol=1e-5)


def _orbitals(g, m):
    """The same atoms with m orbitals each, as m sites at one position"""
    g = g.copy()
    g.x, g.y, g.z = [np.repeat(np.array(x), m) for x in (g.x, g.y, g.z)]
    g.has_sublattice, g.sublattice = False, None
    g.xyz2r()
    return g


def test_the_atoms_of_a_flake_do_not_depend_on_its_orbitals():
    """The dangling atoms that a flake loses, and the edge atoms of
    edge_potential, are the same with one or with two orbitals per atom"""
    from pyqula import islands, potentials
    g = geometry.honeycomb_lattice()
    one = islands.get_geometry(geo=g, n=2.3, nedges=5)
    two = islands.get_geometry(geo=_orbitals(g, 2), n=2.3, nedges=5)
    assert len(two.r) == 2*len(one.r)
    f = geometry.square_lattice().get_supercell([3, 3])
    f.dimensionality = 0
    edge = np.max(np.abs(f.r - f.r[4]), axis=1) > 0.5 # all but the center
    for m in (1, 2):
        v = potentials.edge_potential(_orbitals(f, m))
        assert np.allclose([v(r) for r in f.r], 1.*edge)
