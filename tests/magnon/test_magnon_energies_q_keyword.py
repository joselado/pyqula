"""h.get_magnon_energies takes the momentum as q=, as the spin-wave model
sm.get_magnon_energies(q=) does. The old Q= is a deprecated alias: it gives
the same energies, it warns, and passing both raises TypeError."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.keywords import PyqulaDeprecationWarning


def _neel_honeycomb():
    """a gapped antiferromagnet, as in test_channels.py"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    return h.get_mean_field_hamiltonian(U=3.0, filling=0.5, mf="antiferro",
            nk=6, tol=1e-10)


def test_q_and_the_old_Q_give_the_same_magnons():
    h = _neel_honeycomb()
    q = [0.2, 0.1, 0.]
    e_new = h.get_magnon_energies(nk=6, q=q)
    with pytest.warns(PyqulaDeprecationWarning, match="Q="):
        e_old = h.get_magnon_energies(nk=6, Q=q)
    assert np.allclose(e_new, e_old)
    # the momentum is really used: q=0.2 is not q=0
    e0 = h.get_magnon_energies(nk=6)
    assert not np.allclose(np.sort(e0.real), np.sort(e_new.real))
    with pytest.raises(TypeError, match="both"):
        h.get_magnon_energies(nk=6, q=q, Q=q)
