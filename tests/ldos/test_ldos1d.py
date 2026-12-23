import numpy as np

from pyqula import geometry
from pyqula import ldos


def test_ldos1d_of_the_chain_is_the_analytic_one():
    """The local density of states of the infinite chain at E inside the
    band is 1/(pi sqrt(4 - E^2)), the normalization of h.get_ldos"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    d = ldos.ldos1d(h, e=0.5, delta=1e-5, write=False)
    assert abs(d[0] - 1./(np.pi*np.sqrt(4.-0.25))) < 1e-4
