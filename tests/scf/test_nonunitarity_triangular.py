import numpy as np

from pyqula import geometry


def test_up_up_pairing_non_unitarity_points_along_z():
    """Sign/convention check for the spin-triplet non-unitarity vector.

    The convention is q = i*(d x d^*), fixed by Delta Delta^dag =
    |d|^2 + q.sigma with Delta = i*(d.sigma)*sigma_y, so q is the spin
    moment of the Cooper pairs. A d-vector proportional to (1,i,0) is a
    pure up-up pairing, whose pairs carry spin +z; the opposite ordering
    of the cross product, i*(d^* x d), would return -q and report the
    pairs as spin-down."""
    g = geometry.chain()
    h = g.get_hamiltonian()
    h.setup_nambu_spinor()
    h.add_pairing(delta=0.3, mode="pwave", d=[1., 1j, 0.])
    q = h.get_dvector_non_unitarity(nk=20)[0]
    assert q[2] > 0.  # pairs are up-up, so q is along +z
    assert np.allclose(q[0:2], 0., atol=1e-8)  # and has no in-plane part
