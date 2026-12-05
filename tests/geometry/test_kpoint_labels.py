import numpy as np

from pyqula import geometry
from pyqula.kpointstk import labels


def test_the_two_hexagonal_corners_are_opposite():
    """K' is defined as -K, and that relation is what makes a G-K-M-K'-G
    path close; it is the one label built by recursion"""
    g = geometry.honeycomb_lattice()
    k = np.array(labels.label2k(g, "K"))
    kp = np.array(labels.label2k(g, "K'"))
    assert np.max(np.abs(k + kp)) < 1e-12
    assert np.max(np.abs(k)) > 1e-3 # not the trivial k=0 solution
