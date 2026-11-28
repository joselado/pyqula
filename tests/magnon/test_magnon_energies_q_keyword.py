"""h.get_magnon_energies takes the momentum as q=, as the spin-wave model
sm.get_magnon_energies(q=) does. The old Q= raises a TypeError that names
q=, since 28 November 2026."""
import numpy as np
import pytest

from pyqula import geometry


def _neel_honeycomb():
    """a gapped antiferromagnet, as in test_channels.py"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    return h.get_mean_field_hamiltonian(U=3.0, filling=0.5, mf="antiferro",
            nk=6, tol=1e-10)


def test_q_is_the_momentum_and_Q_is_refused():
    h = _neel_honeycomb()
    q = [0.2, 0.1, 0.]
    e_new = h.get_magnon_energies(nk=6, q=q)
    # the momentum is really used: q=0.2 is not q=0
    e0 = h.get_magnon_energies(nk=6)
    assert not np.allclose(np.sort(e0.real), np.sort(e_new.real))
    with pytest.raises(TypeError, match="Q=, which was renamed q="):
        h.get_magnon_energies(nk=6, Q=q)
