import numpy as np

from pyqula import geometry
from pyqula import kekule


def test_hexagon_centers_match_every_pair_in_order():
    """hexagon_centers takes the pairs at distance 2 from a KD-tree instead
    of the n x n array of every pair (80 GB at 100,000 sites); the centers
    are the same and come in the same order, which matters since the
    Kekule registry is grown from the first of them"""
    g = geometry.honeycomb_lattice().get_supercell(5)
    r = np.array(g.r)
    d2 = np.sum((r[:, None, :] - r[None, :, :])**2, axis=-1)
    ii, jj = np.where((d2 > 3.9) & (d2 < 4.1))
    expected = (r[ii] + r[jj])/2.
    assert np.array_equal(kekule.hexagon_centers(r), expected)


def test_the_kekule_gap_is_the_same_in_a_sheared_cell():
    """The 3x3 cell with a2 -> a2 + 3 a1 is the same crystal, so the Kekule
    order opens the same gap 2t at Gamma, with one strong bond per site"""
    t = 0.2
    g = geometry.honeycomb_lattice().get_supercell(3)
    g.a2 = g.a2 + 3*g.a1
    g.get_fractional()
    h = g.get_hamiltonian(has_spin=False)
    h.add_kekule(t)
    e = np.linalg.eigvalsh(np.array(h.get_hk_gen()([0.,0.,0.])))
    assert abs(np.min(np.abs(e))-t)<1e-8
