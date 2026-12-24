"""The continuum LDOS of an island with few sites."""
import numpy as np

from pyqula import geometry
from pyqula import ldos


def test_ldosr_of_an_island_smaller_than_the_default_neighbors():
    """The LDOS at a point of a 6-site island with a complex hopping is the
    sum over the eigenstates of a Lorentzian times the density averaged
    with exp(-d/rs) over every site, by hand with the default nn"""
    g = geometry.honeycomb_lattice().get_supercell((1, 3))
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True)
    h.add_rashba(0.3)
    h.add_exchange([0.1, 0.2, 0.3])
    assert len(g.r) == 6
    (es, rs, delta) = (np.linspace(-3., 3., 31), 0.7, 0.1)
    r = g.r[2]+np.array([0.2, 0.1, 0.])
    (e, d) = ldos.ldosr_generator(h, es=es, rs=rs, delta=delta)(r)
    ws = np.exp(-np.linalg.norm(g.r-r, axis=1)/rs)
    ws = np.repeat(ws/np.sum(ws), 2) # the two spins of each site
    (e0, vs) = np.linalg.eigh(np.array(h.intra))
    lor = (delta/np.pi)/((es[:, None]-e0[None, :])**2+delta**2)
    assert np.allclose(d, lor@(ws@np.abs(vs)**2), atol=1e-10)
