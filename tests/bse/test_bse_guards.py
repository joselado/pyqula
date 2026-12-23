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


def test_an_exchange_that_flips_the_spins_is_refused():
    """h.V holds only the z part of J S_i.S_j, so an exciton kernel from it
    is not the derivative of the mean field: the energies depended on the
    direction of the moment, 1.103 along z and 0 along x at Q=0. The Ising
    part alone is a density-density interaction, and is taken"""
    g = geometry.chain().get_supercell(2)
    g.get_sublattice()

    def neel(**kwargs):
        return g.get_hamiltonian().get_mean_field_hamiltonian(
            U=2.0, filling=0.5, mf="antiferro", nk=4, mix=0.3, **kwargs)
    h = neel(J1=1.0)
    for f in (h.get_exciton_energies,
              lambda nk: h.get_excitonic_optical_conductivity(
                  energies=[3.], nk=nk, method="kpm")):
        with pytest.raises(NotImplementedError, match="exchange"):
            f(nk=4)
    W = density_interaction(h, U=2.0)  # given by the user, it is taken
    assert len(h.get_exciton_energies(nk=4, V=W)) > 0
    # the free transitions take no interaction, so any mean field has them
    es = np.array([np.linalg.eigvalsh(h.get_hk_gen()(k))
                   for k in h.geometry.get_kmesh(nk=4)])
    free = np.sort((es[:, 2:, None] - es[:, None, :2]).ravel())
    ex = np.real(h.get_exciton_energies(nk=4, kernel="none"))
    assert np.max(np.abs(np.sort(ex) - free)) < 1e-10
    assert len(neel(J1z=1.0).get_exciton_energies(nk=4)) > 0
