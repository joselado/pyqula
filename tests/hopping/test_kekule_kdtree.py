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
