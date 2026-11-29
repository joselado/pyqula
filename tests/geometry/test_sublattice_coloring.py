"""g.get_sublattice() two-colors the first-neighbor bonds of the cell. It
used to loop forever on a cell in two parts or with a bond length other
than one, and to return a coloring with equal neighbors on a lattice that
is not bipartite."""
import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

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


def lattice_bonds(g, tol=1e-1, n=2):
    """Every bond (i,j,R) of the cell, also to the neighboring cells R"""
    r = np.array(g.r)
    vs = [g.a1, g.a2, g.a3][:g.dimensionality]
    out = []
    for ns in np.ndindex(*([2*n+1]*len(vs))):
        R = sum([(k-n)*v for (k, v) in zip(ns, vs)], np.zeros(3))
        d2 = np.sum((r[:, None, :] - r[None, :, :] - R)**2, axis=2)
        i, j = np.nonzero((d2 > 1. - tol) & (d2 < 1. + tol))
        out += [(a, b, any(k != n for k in ns)) for (a, b) in zip(i, j)]
    return out


def split_cell(g, order):
    """The same lattice with the upper half of the sites along a1 moved by
    a1, so that the cell splits into parts no bond inside it joins, and the
    sites put in the given order"""
    r = np.array(g.r)
    vs = np.array([g.a1, g.a2, g.a3][:g.dimensionality])
    f = r@np.linalg.pinv(vs)
    r[f[:, 0] > (np.min(f[:, 0]) + np.max(f[:, 0]))/2.] += g.a1
    g2 = g.copy()
    g2.r = r[order]
    g2.r2xyz()
    g2.has_sublattice = False
    return g2


@pytest.mark.parametrize("g", [geometry.chain().get_supercell(4),
                               geometry.square_lattice().get_supercell(4),
                               geometry.honeycomb_lattice().get_supercell(4),
                               geometry.cubic_lattice().get_supercell(2)])
def test_parts_joined_across_the_boundary_get_the_lattice_coloring(g):
    """A cell in two parts that only the bonds to the neighboring cells
    join. Each part used to get its own sign, so half of the bonds across
    the boundary joined equal colors; now every bond of the infinite
    lattice joins opposite colors, and the coloring is the one of the
    unsplit cell"""
    s0 = colored(g)
    for seed in range(4):
        order = np.random.RandomState(seed).permutation(len(g.r))
        g2 = split_cell(g, order)
        i, j = bonds(g2)
        A = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(order),)*2)
        assert connected_components(A, directed=False)[0] > 1 # split
        s = colored(g2)
        bs = lattice_bonds(g2)
        assert any(across for (a, b, across) in bs)
        for (a, b, across) in bs: assert s[a]*s[b] == -1
        assert s[0] == 1 # the first site sets the global sign
        assert np.all(s == s0[order]) or np.all(s == -s0[order])


def test_a_site_bonded_only_across_the_boundary_is_colored():
    """The square lattice with a two-site cell whose sites are not first
    neighbors inside the cell: the coloring is the parity of x+y"""
    g = geometry.square_lattice()
    g.a1 = np.array([1., 1., 0.])
    g.a2 = np.array([1., -1., 0.])
    g.r = np.array([[0., 0., 0.], [2., 1., 0.]])
    g.r2xyz()
    assert colored(g).tolist() == [1, -1]
    g.dimensionality = 0 # without the lattice vectors, nothing to bond
    with pytest.raises(ValueError, match="no such neighbor"):
        g.get_sublattice()


def test_a_frustrated_cell_keeps_the_coloring_inside_it():
    """A supercell of odd period does not fit the two-coloring: bonds to
    the neighboring cells join equal colors whatever the signs. A
    connected cell is colored as before, and parts of a split cell keep
    their own sign"""
    for g in [geometry.chain().get_supercell(3),
              geometry.square_lattice().get_supercell(3)]:
        s = colored(g)
        i, j = bonds(g)
        assert np.all(s[i] == -s[j])
        assert s[0] == 1
    g = split_cell(geometry.chain().get_supercell(3), [0, 1, 2])
    assert colored(g).tolist() == [1, -1, 1]


def test_a_finite_geometry_in_two_parts_keeps_one_sign_per_part():
    """Without lattice vectors nothing fixes the relative sign of two
    parts, and each one has its first site on +1"""
    g1 = geometry.chain().get_supercell(4)
    g1.dimensionality = 0
    g = g1.copy()
    g.r = np.concatenate([np.array(g1.r)[[1, 0, 2, 3]],
                          np.array(g1.r) + np.array([0., 0., 3.])])
    g.r2xyz()
    assert colored(g).tolist() == [1, -1, -1, 1] + [1, -1, 1, -1]
