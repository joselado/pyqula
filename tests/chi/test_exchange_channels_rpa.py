"""The spin RPA on a neighbor-shell EXCHANGE interaction.

For a long time this was refused along with everything else non-onsite,
and the reason given was that the vertex could not be trusted. That reason
was too broad. The mean field for an isotropic J is not Ising-like at all:
scftk.spinspin's SCF decouples the x and y channels as well, by rotating
the density matrix into the frame where that axis is the computational z
(see _run_anisotropic_scf), so the converged state is a genuinely
SU(2)-symmetric Hartree-Fock one. What was missing was only a vertex to
match it, and h.V could not supply one -- an isotropic J1 and an
anisotropic J1z leave exactly the same z-channel matrix there.

The SCF now records the three channels separately in h.Vchannels, the
vertex is built per channel (chitk.spinchi._channel_spin_U), and the two
cases are both correct and distinguishable. The test that this is right is
the Goldstone theorem: the RPA kernel must be singular at q=0, w=0.

That vertex is still only the site-separable part of an exchange between
different sites: the Fock rung of the bonds lives on the electron-hole pair
index, so the public entry points now sum such an interaction in the pair
basis (chitk.pairchi), and the vertex itself is exercised here directly.
A neighbor-shell DENSITY-DENSITY interaction, whose spin response is that
rung and nothing else, goes the same way, see
test_density_density_goes_through_the_pair_basis below.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.chitk.rpa import (_chi_ops_matrix_vectorized,
                               build_ops_projectors, interaction_at_q)
from pyqula.chitk.spinchi import _full_spin_operators, _full_spin_U
from pyqula.meanfield import VJinteraction

NK = 6


def _kernel_min_eigenvalue(h, nk=NK, delta=1e-4, q=(0., 0., 0.)):
    """Smallest eigenvalue of the RPA kernel 1 - V*chi0(q,w=0). Zero at
    q=0 is the Goldstone mode."""
    Ss = _full_spin_operators(h)
    V = _full_spin_U(h)
    pAs, pBs = build_ops_projectors(h, Ss)
    q = list(q)
    _, chis = _chi_ops_matrix_vectorized(h, ops=Ss, pAs=pAs, pBs=pBs, q=q,
                                          energies=np.array([0.0]),
                                          delta=delta, nk=nk)
    Vq = interaction_at_q(V, h, q)
    K = np.identity(Vq.shape[0], dtype=np.complex128) - Vq@chis[0]
    return np.min(np.abs(np.linalg.eigvals(K)))


def _neel(nk=NK, **kw):
    g = geometry.honeycomb_lattice()
    scf = VJinteraction(g.get_hamiltonian(), filling=0.5, mf="antiferro",
                         nk=nk, tol=1e-10, mix=0.3, maxiter=3000, **kw)
    return scf.hamiltonian


@pytest.mark.slow
def test_isotropic_exchange_keeps_its_goldstone_mode():
    """The measurement that justifies letting exchange through the gate.
    The controls are what make it a statement about the Goldstone mode
    rather than about a small number: the same kernel at finite q, and on
    a non-magnetic reference carrying the same interaction, are order
    one."""
    h = _neel(J1=3.0)
    assert abs(h.get_vev("sz")[0]) > 0.1
    assert _kernel_min_eigenvalue(h) < 1e-6
    assert _kernel_min_eigenvalue(h, q=(0.1, 0., 0.)) > 1e-2
    bare = geometry.honeycomb_lattice().get_hamiltonian()
    bare.V, bare.Vchannels = h.V, h.Vchannels
    assert _kernel_min_eigenvalue(bare) > 1e-2


def test_an_anisotropic_exchange_gives_a_different_vertex_than_an_isotropic_one():
    """The reason h.V alone was not enough: J1=1 and J1z=1 leave the same
    z-channel matrix in it, and only the per-channel vertex tells them
    apart. The isotropic one must be proportional to the identity in the
    spin-channel index, the anisotropic one must not."""
    def vertex(**kw):
        h = _neel(nk=3, **kw)
        d = sorted(h.Vchannels["x"].keys())[-1]  # some neighbor-shell key
        return _full_spin_U(h)[d]
    n = 2  # sites per cell
    iso = vertex(J1=1.0)
    aniso = vertex(J1z=1.0)
    blocks_iso = [iso[i*n:(i+1)*n, i*n:(i+1)*n] for i in range(3)]
    blocks_ani = [aniso[i*n:(i+1)*n, i*n:(i+1)*n] for i in range(3)]
    assert np.allclose(blocks_iso[0], blocks_iso[2])  # x channel == z channel
    assert not np.allclose(blocks_ani[0], blocks_ani[2])  # x is empty, z is not
    assert np.max(np.abs(blocks_ani[0])) < 1e-12
