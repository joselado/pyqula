import numpy as np

from pyqula import geometry
from pyqula.multicell import close_enough, close_enough_bruteforce
from pyqula.neighbor import find_first_neighbor, find_first_neighbor_bruteforce


def _as_set(pairs):
    return set((int(i), int(j)) for i, j in pairs)


def test_kdtree_neighbor_search_matches_bruteforce():
    """find_first_neighbor's KD-tree search must find exactly the same
    (i,j) first-neighbor pairs as the O(N^2) brute-force reference, for
    both r1==r2 and r1!=r2 (as used for the tx/ty/inter shifted-cell
    hoppings), across several lattices. close_enough's KD-tree must agree
    with its brute-force reference for nearby and far-apart shifted-cell
    position sets (the case that used to force the reference's full,
    non-early-exiting scan), and for the empty-input edge case."""
    cases = []
    g = geometry.honeycomb_lattice().get_supercell(6)
    cases.append(("honeycomb_super", g.r, g.r))
    g = geometry.kagome_lattice().get_supercell(4)
    cases.append(("kagome_super", g.r, g.r))
    g = geometry.triangular_lattice().get_supercell(5)
    cases.append(("triangular_super", g.r, g.r))
    g = geometry.honeycomb_lattice().get_supercell(5)
    r2 = [ir + g.a1 for ir in g.r]
    cases.append(("honeycomb_shifted", g.r, r2))
    g = geometry.chain()
    cases.append(("single_atom_no_neighbors", g.r, g.r))

    for name, r1, r2 in cases:
        a = find_first_neighbor(r1, r2)
        b = find_first_neighbor_bruteforce(r1, r2)
        assert _as_set(a) == _as_set(b), name

    g = geometry.honeycomb_lattice().get_supercell(6)
    r1 = g.r
    for i in range(-2, 3):
        for j in range(-2, 3):
            rtmp = np.array([ir + i * g.a1 + j * g.a2 for ir in g.r])
            a = close_enough(r1, rtmp, rcut=2.1)
            b = close_enough_bruteforce(r1, rtmp, rcut=2.1)
            assert a == b, (i, j)

    empty = np.zeros((0, 3))
    assert close_enough(empty, r1, rcut=2.1) == False
    assert close_enough(r1, empty, rcut=2.1) == False
