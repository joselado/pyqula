import numpy as np

from pyqula import geometry


def test_orbital_moment_of_a_ring_of_six_sites():
    """A flux B A through a ring of six sites, in flux quanta, shifts its
    angular momentum m, E_m = 2 cos(2 pi (m + B A)/6), with A the area of
    the hexagon of side 1. The moment -dE_m/dB is 0 for the levels m=0 and
    m=3 and +-2 sin(pi/3) 2 pi A/6 for the two states of m=+-1 and of m=+-2"""
    g = geometry.chain(6)
    g.dimensionality = 0
    phi = 2*np.pi*np.arange(6)/6.
    g.r = np.array([np.cos(phi), np.sin(phi), 0.*phi]).T
    g.r2xyz()
    h = g.get_hamiltonian(has_spin=False)
    (k, e, m) = h.get_bands(operator="angularmomenta", write=False)
    e, m = e[np.argsort(e)], m[np.argsort(e)]
    assert np.allclose(e, [-2., -1., -1., 1., 1., 2.])
    m0 = 2*np.sin(np.pi/3)*2*np.pi*(3*np.sqrt(3)/2)/6
    assert np.allclose(m[[0, 5]], 0., atol=1e-5)
    assert np.allclose(np.sort(m[1:3]), [-m0, m0], atol=1e-5)
    assert np.allclose(np.sort(m[3:5]), [-m0, m0], atol=1e-5)
