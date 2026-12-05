import numpy as np

from pyqula.multihopping import MultiHopping

# The dagger of the block at R lives at -R. get_dagger used to look up the
# partner at -R and drop the block when it was absent, so a MultiHopping
# with a lone (1,0,0) block had an empty dagger.


def _lone_block():
    m = np.random.random((3, 3)) + 1j*np.random.random((3, 3))
    return m, MultiHopping({(1, 0, 0): m})


def test_a_lone_block_has_its_dagger_at_minus_R():
    m, mh = _lone_block()
    d = mh.get_dagger().get_dict()
    assert set(d) == {(-1, 0, 0)}
    assert np.max(np.abs(d[(-1, 0, 0)] - np.conjugate(m.T))) < 1e-14
