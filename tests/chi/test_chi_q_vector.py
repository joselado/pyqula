"""The momentum q of chiAB_q given with fewer than three components.

The k-mesh of the grid is made of 3-vectors, so a q of two components
failed to broadcast in k+q, and a single number was added to every
component of k. integration="triangle" reads the missing components as
zero. Both routes now read q the same way."""
import numpy as np

from pyqula import geometry
from pyqula.chitk import chiAB


def _h():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite(-0.6)
    h.add_sublattice_imbalance(0.2)
    return h


KW = dict(nk=12, energies=[0., 0.7], delta=0.2, T=0.2, mode="matrix")


def test_a_q_of_two_components_is_the_q_of_three():
    h = _h()
    ref = np.array(chiAB.chiAB_q(h, q=[0.2, 0.1, 0.], **KW)[1])
    out = np.array(chiAB.chiAB_q(h, q=[0.2, 0.1], **KW)[1])
    assert np.max(np.abs(out-ref)) < 1e-14*np.max(np.abs(ref))


def test_a_single_number_is_the_first_component():
    """as integration="triangle" reads it, and not q along every axis"""
    h = _h()
    ref = np.array(chiAB.chiAB_q(h, q=[0.2, 0., 0.], **KW)[1])
    out = np.array(chiAB.chiAB_q(h, q=0.2, **KW)[1])
    assert np.max(np.abs(out-ref)) < 1e-14*np.max(np.abs(ref))
    diag = np.array(chiAB.chiAB_q(h, q=[0.2, 0.2, 0.], **KW)[1])
    assert np.max(np.abs(diag-ref)) > 1e-3*np.max(np.abs(ref))
