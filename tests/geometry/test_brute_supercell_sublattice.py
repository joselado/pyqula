"""The brute-force supercell keeps the sublattice of each replicated site,
as the fill mode does, also for a lattice that is not bipartite"""
import itertools
import numpy as np
import pytest
from scipy.spatial import cKDTree
from pyqula import geometry, supercell


def first_neighbor_bonds(g):
    """Pairs (i,j) of sites at distance 1, with j in this cell or in a
    neighboring one"""
    shifts = [i*g.a1 + j*g.a2 for (i, j) in itertools.product([-2, -1, 0, 1, 2], repeat=2)]
    images = np.vstack([g.r + s for s in shifts])
    pairs = cKDTree(g.r).query_ball_tree(cKDTree(images), 1.01)
    return [(i, j % len(g.r)) for i, js in enumerate(pairs) for j in js
            if np.linalg.norm(g.r[i] - images[j]) > 0.99]


@pytest.mark.parametrize("builder,nsub", [(geometry.kagome_lattice, 3),
                                          (geometry.honeycomb_lattice, 2)])
@pytest.mark.parametrize("mode", ["fill", "brute"])
def test_supercell_sublattice_follows_the_lattice(builder, nsub, mode):
    g = builder()
    m = [[1, 0, 0], [1, 2, 0], [0, 0, 1]]
    gs = supercell.non_orthogonal_supercell(g, m, mode=mode)
    sl = np.array(gs.sublattice)
    assert len(sl) == 2*len(g.r)
    # the same number of sites on each sublattice, as in the unit cell
    assert np.unique(sl, return_counts=True)[1].tolist() == [2]*nsub
    # on both lattices a first-neighbor bond joins two sublattices
    bonds = first_neighbor_bonds(gs)
    assert len(bonds) == 2*len(g.r)*(4 if nsub == 3 else 3)
    assert all(sl[i] != sl[j] for (i, j) in bonds)
