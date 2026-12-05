"""The dI/dV of a 2D junction is the average over the transverse momentum
k of the dI/dV of the 1D junctions ht.generate(k). The k-integration modes
of ht.didv must agree with that average taken by hand."""
import numpy as np

from pyqula import geometry
from pyqula import heterostructures


E = 0.5


def _junction():
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    hr = h.copy()
    hr.add_onsite(0.4) # two different leads
    ht = heterostructures.build(h, hr)
    ht.set_coupling(0.7)
    return ht


def _mean_by_hand(ht, nk):
    ks = np.linspace(0., 1., nk, endpoint=False) # periodic mesh
    return np.mean([ht.generate(k).didv(energy=E) for k in ks])


def test_quad_agrees_with_a_dense_k_average():
    ht = _junction()
    a = ht.didv(energy=E, imode="quad")
    b = _mean_by_hand(ht, 200)
    assert np.isclose(a, b, rtol=3e-2)
