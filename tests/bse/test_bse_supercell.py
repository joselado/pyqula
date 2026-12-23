"""Supercell folding. The same physical system described with a unit cell
of n base cells and nk/n k-points must give exactly the same excitons as
the base cell does, collected over every center-of-mass momentum that
folds onto Q=0. This is the test of the momentum bookkeeping: the direct
kernel's W(k-k') dependence and the finite-Q machinery are reached through
a completely different set of momentum differences in the two
descriptions, so an error in either shows up as a mismatch.

It is also the test that separates onsite from extended interactions -- an
error in which momentum the antiresonant exchange block is evaluated at is
invisible for a pure Hubbard U (where W(Q) is momentum independent) and
only shows up once V1 is switched on."""
import numpy as np
import pytest

from testutils import gapped_ionic_chain
from pyqula.bsetk.interaction import density_interaction

NK = 8


def _spectrum(nsuper, nk, Q, U, V1, kernel):
    h = gapped_ionic_chain(nsuper=nsuper)
    W = density_interaction(h, U=U, V1=V1)
    b = h.get_bse(V=W, Q=Q, nk=nk, kernel=kernel)
    return np.sort(b.get_energies().real)


def _folded_reference(nsuper, U, V1, kernel):
    """The base-cell excitons at every Q with nsuper*Q = 0 modulo 1"""
    qs = [i / nsuper for i in range(nsuper)]
    return np.sort(np.concatenate(
        [_spectrum(1, NK, [q, 0., 0.], U, V1, kernel) for q in qs]))


@pytest.mark.parametrize("U,V1", [(1.0, 0.4)])
@pytest.mark.parametrize("nsuper", [4])
def test_supercell_folding(U, V1, nsuper):
    sup = _spectrum(nsuper, NK // nsuper, [0., 0., 0.], U, V1, "full")
    ref = _folded_reference(nsuper, U, V1, "full")
    assert len(sup) == len(ref)
    assert np.max(np.abs(sup - ref)) < 1e-9


@pytest.mark.parametrize("M", [2, [[2, 0, 0], [0, 1, 0], [0, 0, 1]]])
def test_supercell_of_a_mean_field_keeps_its_interaction(M):
    """A supercell of a converged mean field is the same state, so it must
    carry the same interaction, h.V and the exchange channels h.Vchannels,
    written on its own orbitals. Then its Q=0 magnons and excitons on a
    mesh of N/2 points are the unit-cell ones at Q=0 and Q=1/2 on N
    points. A Neel chain with U and a first-neighbor exchange J1 has an
    interaction that crosses the cell, so a wrong scatter of the
    inter-cell blocks shows up too; the supercell used to keep the 4x4
    interaction of the unit cell next to its 8x8 Hamiltonian. The excitons
    take a density-density interaction, so their chain has the Ising part
    of the exchange, J1z, in place of J1"""
    from pyqula import geometry
    from pyqula.bsetk import spinflip
    from pyqula.meanfield import VJinteraction
    g = geometry.chain().get_supercell(2)
    g.get_sublattice()
    N = 6

    def neel(**kwargs):
        h = VJinteraction(g.get_hamiltonian(), U=1.0, filling=0.5,
                          mf="antiferro", nk=N, tol=1e-12, mix=0.3,
                          maxiter=3000, **kwargs).hamiltonian
        return h, h.get_supercell(M)
    h, hs = neel(J1=1.0)
    qs = [[0., 0., 0.], [0.5, 0., 0.]]
    ref = np.sort(np.concatenate(
        [spinflip.magnon_energies(h, nk=N, q=q).real for q in qs]))
    sup = np.sort(spinflip.magnon_energies(hs, nk=N//2).real)
    assert len(sup) == len(ref)
    assert np.max(np.abs(sup - ref)) < 1e-8 # the Goldstone mode is 1e-10
    h, hs = neel(J1z=1.0)
    ref = np.sort(np.concatenate(
        [np.real(h.get_exciton_energies(nk=N, Q=q)) for q in qs]))
    sup = np.sort(np.real(hs.get_exciton_energies(nk=N//2)))
    assert len(sup) == len(ref)
    assert np.max(np.abs(sup - ref)) < 1e-9
