"""The BSE refuses what it cannot do before it does any work, and does not
return a quietly different answer from the one asked for.

Each case here used to be one of two things: an error raised only after
the expensive part had run (the diagonalization of the mesh, the screened
interaction), or a result that silently differed from the request (the
number of exciton bands, the kernel of a complex interaction).
"""
import numpy as np
import pytest

from testutils import gapped_ionic_chain
from pyqula import geometry
from pyqula.bsetk.interaction import density_interaction, bare_interaction


def test_a_complex_density_interaction_is_refused():
    """W(-Q) is taken as conj(W(Q)) throughout the kernel, which holds for
    the real W(d) of every density-density interaction and would be
    silently wrong at finite Q for a complex one"""
    h = gapped_ionic_chain()
    W = density_interaction(h, U=1.0, V1=0.5)
    W[(1, 0, 0)] = W[(1, 0, 0)]*(1. + 0.1j)
    with pytest.raises(ValueError, match="real"):
        bare_interaction(h, V=W)


def test_every_route_takes_an_exchange_that_flips_the_spins_or_refuses_it():
    """h.V holds only the z part of J S_i.S_j. The dense solver, whose
    kernel tests/magnon/test_exchange_rung.py checks, sums the three spin
    channels, and so do the iterative solver and the Chebyshev optics. The
    screening and the quantics solver take one density-density matrix, and
    refuse, since h.V alone gives other energies"""
    g = geometry.chain().get_supercell(2)
    g.get_sublattice()
    h = g.get_hamiltonian()
    h.add_exchange([[0.2, 0.3, 0.4], [-0.2, -0.3, -0.4]])  # off every axis
    h = h.get_mean_field_hamiltonian(U=2.0, J1=1.0, filling=0.5,
                                     mf="antiferro", nk=12, mix=0.3)
    es = h.get_exciton_energies(nk=12, Q=[0.2, 0., 0.], tda=True)
    es1 = h.get_exciton_energies(nk=12, Q=[0.2, 0., 0.], tda=True,
                                 solver="iterative", neig=3)
    assert np.max(np.abs(es[0:3] - es1)) < 1e-10
    s, s1 = [h.get_excitonic_optical_conductivity(energies=[2., 3.], nk=12,
             method=method)[1] for method in ("dense", "kpm")]
    assert np.max(np.abs(s - s1)) < 1e-6*np.max(np.abs(s))
    for kw in (dict(screening="rpa"), dict(solver="qtt", tda=True)):
        with pytest.raises(NotImplementedError, match="exchange"):
            h.get_exciton_energies(nk=4, **kw)
    W = density_interaction(h, U=2.0)  # given by the user, it is taken
    assert len(h.get_exciton_energies(nk=4, V=W, screening="rpa")) > 0
