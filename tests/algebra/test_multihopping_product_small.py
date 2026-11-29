import numpy as np
import pytest
from scipy.sparse import csc_matrix

from pyqula import geometry
from pyqula.multihopping import MultiHopping


def _bloch(d, k):
    """Bloch matrix sum_R M_R exp(i 2 pi k.R) of a hopping dictionary"""
    out = 0.
    for R, m in d.items():
        m = m.toarray() if hasattr(m, "toarray") else np.asarray(m)
        out = out + m*np.exp(2j*np.pi*np.dot(k, R))
    return out


@pytest.mark.parametrize("sparse", [False, True])
def test_product_of_small_hoppings_is_kept(sparse):
    """(a h)*(a h) is a^2 (h*h) for a small a, it was dropped below 1e-6"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    d = h.get_multihopping().get_dict()
    if sparse: d = {R: csc_matrix(m) for (R, m) in d.items()}
    else: d = {R: np.asarray(m.toarray() if hasattr(m, "toarray") else m)
               for (R, m) in d.items()}
    a = 1e-4
    mh = MultiHopping(d)
    small = ((a*mh)*(a*mh)).get_dict()
    full = (mh*mh).get_dict()
    assert set(small) == set(full)
    k = np.array([0.13, 0.37, 0.])
    hk = _bloch(d, k)
    assert np.allclose(_bloch(full, k), hk@hk, atol=1e-12)
    assert np.allclose(_bloch(small, k), a**2*(hk@hk), atol=1e-20)


def test_product_that_vanishes_is_dropped():
    """a product that is zero up to rounding does not add a block"""
    m1 = np.array([[1., 0.], [0., 0.]])
    m2 = np.array([[0., 0.], [0., 1.]])
    d1 = {(0, 0, 0): m1}
    d2 = {(1, 0, 0): m2}
    out = (MultiHopping(d1)*MultiHopping(d2)).get_dict()
    assert (1, 0, 0) not in out
