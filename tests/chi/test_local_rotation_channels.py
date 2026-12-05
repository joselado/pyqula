"""The local spin rotations refuse an exchange they would put in the wrong frame.

align_magnetism and generate_spin_spiral rotate the spin of each site by
an angle of its own. That turns S_i.S_j into S_i.R_i^T R_j S_j, which is
not of the x/y/z form of the channels in h.Vchannels for any exchange
between different sites, even an isotropic one, so both refuse a
Hamiltonian that records one, and leave it untouched. An onsite interaction
is rotated by the same R on both spins, so an isotropic one is kept: a
Hubbard U, recorded in the density channel, still rotates, and so does a
Hamiltonian with no interaction at all.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.meanfield import VJinteraction

NK = 6


def _j1_chain():
    g = geometry.chain().get_supercell(2)
    g.get_sublattice()
    return VJinteraction(g.get_hamiltonian(), filling=0.5, mf="antiferro",
                         nk=NK, tol=1e-10, U=2.0, J1=1.0).hamiltonian


def _bands(h):
    return np.sort(h.get_bands(nk=20, write=False)[1])


ROTATIONS = {"generate_spin_spiral": lambda h: h.generate_spin_spiral(
                 vector=[0., 0., 1.], qspiral=[0.2, 0., 0.])}


@pytest.mark.parametrize("name", sorted(ROTATIONS))
def test_an_exchange_between_sites_is_refused(name):
    h = _j1_chain()
    e0 = _bands(h)
    with pytest.raises(ValueError, match="between different sites"):
        ROTATIONS[name](h)
    assert np.max(np.abs(_bands(h) - e0)) < 1e-12 # nothing was touched
    h.V, h.Vchannels = None, None # the remedy the message names
    ROTATIONS[name](h)
