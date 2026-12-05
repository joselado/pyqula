import numpy as np
import pytest

from pyqula import geometry, heterostructures


def _junction(has_spin, coupling):
    g = geometry.chain()
    lead = g.get_hamiltonian(has_spin=has_spin)
    lead.add_swave(0.0)  # Nambu basis, no pairing
    ht = heterostructures.build(lead, lead)
    ht.set_coupling(coupling)
    return ht


def test_spinful_nambu_junction_follows_the_tunnelling_law():
    """A weakly coupled junction is in the tunnelling limit, where the
    conductance goes as the square of the hopping across the barrier, so
    halving the coupling quarters dI/dV."""
    cs = np.array([0.005, 0.010, 0.020])
    gs = np.array([_junction(True, c).didv(energy=0.2) for c in cs])
    assert np.all(gs > 0.)
    ratios = gs[1:]/gs[:-1]
    assert np.allclose(ratios, 4.0, rtol=0.05)  # G ~ t^2
