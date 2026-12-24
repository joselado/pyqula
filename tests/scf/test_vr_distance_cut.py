"""A distance-dependent interaction Vr(r1,r2) must keep whole distance
shells, so that it has the point-group symmetry of the lattice.

The multicell builder behind get_hamiltonian(tij=Vr) keeps a whole lattice
cell as soon as one of its pairs is within its range, so on its own it
returned every pair below 5 plus an uneven fringe beyond it: on the
honeycomb lattice 4 of the 6 pairs at distance 5 and 4 of the 12 at 5.29,
which breaks the three-fold rotation. specialhopping.distance_cut_interaction
keeps every pair up to rcut and none beyond it, and every mean-field, RPA
and BSE entry point that takes Vr builds it that way. A finite (0d) system
has no fringe, so there every pair is kept, as before."""
import numpy as np
import pytest

from pyqula import geometry, meanfield, specialhopping


def _coulomb(r1, r2):
    return 0.6 / np.sqrt((r1 - r2).dot(r1 - r2) + 0.25)


def _shells(g, v, shift=1):
    """{distance: [values]} of every nonzero pair of a {direction: matrix}
    interaction, reading every shift-th row and column (2 for a spinful
    one, whose four spin blocks carry the same value); the onsite diagonal
    is skipped"""
    out = dict()
    for d, m in v.items():
        R = d[0] * g.a1 + d[1] * g.a2 + d[2] * g.a3
        m = np.array(m)
        n = m.shape[0] // shift
        for i in range(n):
            for j in range(n):
                dist = np.linalg.norm(g.r[j] + R - g.r[i])
                if dist < 1e-6: continue
                val = m[shift * i, shift * j]
                if abs(val) > 1e-12:
                    out.setdefault(round(dist, 5), []).append(val)
    return out


def _shell_sizes(g, rmax, ncells=12):
    """Number of pairs of sites at each distance up to rmax, counted by
    brute force over a region of cells far larger than rmax"""
    sizes = dict()
    for i1 in range(-ncells, ncells + 1):
        for i2 in range(-ncells, ncells + 1):
            R = i1 * g.a1 + i2 * g.a2
            for i in range(len(g.r)):
                for j in range(len(g.r)):
                    dist = np.linalg.norm(g.r[j] + R - g.r[i])
                    if 1e-6 < dist < rmax + 1e-6:
                        key = round(dist, 5)
                        sizes[key] = sizes.get(key, 0) + 1
    return sizes


def _assert_whole_shells(g, v, rcut, shift):
    shells = _shells(g, v, shift=shift)
    assert {d: len(x) for d, x in shells.items()} == _shell_sizes(g, rcut)
    for d, vals in shells.items():  # the value depends on the distance alone
        assert np.max(np.abs(np.array(vals) - vals[0])) < 1e-12


@pytest.mark.parametrize("rcut", [7.5])
def test_the_builders_keep_whole_distance_shells(rcut):
    """The density-density interaction of the mean field (VJinteraction)
    built from Vr up to rcut"""
    from pyqula.scftk.spinspin import _build_density_v
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=True).get_multicell().get_dense()
    _assert_whole_shells(g, _build_density_v(h, Vr=_coulomb, rcut=rcut),
                         rcut, 2)


def test_keldysh_potential_is_the_same_on_equivalent_bonds():
    """The first neighbors of a lattice are at distance 1 up to rounding,
    0.9999999999999999 for some of them, and the same holds for a shell
    exactly at the range of the potential. meanfield.keldysh must give all
    the bonds of a shell the closed form of Phys. Rev. B 84, 085406."""
    v0, alpha = 0.7, 1.3
    vr = meanfield.keldysh(v0=v0, alpha=alpha, rcut=2.)
    for (g, shells) in [(geometry.honeycomb_lattice(), {1.: 3, 3**.5: 6, 2.: 3}),
            (geometry.kagome_lattice(), {1.: 4, 3**.5: 4, 2.: 6})]:
        v = specialhopping.distance_cut_interaction(g, vr)
        out = _shells(g, v)
        assert set(out) == {round(r, 5) for r in shells}
        for r, nb in shells.items():
            exact = -v0/alpha*(np.log(r/(r+alpha))
                    + (0.5772-np.log(2))*np.exp(-r/alpha))
            assert len(out[round(r, 5)]) == nb*len(g.r)
            assert np.max(np.abs(np.array(out[round(r, 5)]) - exact)) < 1e-10
