"""Weights of the states of a non-Hermitian Hamiltonian inside a degenerate
level, where the diagonalization returns vectors that are not orthogonal.

A uniform loss moves every energy by the same imaginary number and leaves
the eigenvectors, so the Hermitian crystal is the reference."""
import numpy as np

from pyqula import geometry


def _lossy(n):
    """The honeycomb n x n supercell, with and without a uniform loss"""
    g = geometry.honeycomb_lattice().get_supercell(n)
    h0 = g.get_hamiltonian(has_spin=False)
    h = g.get_hamiltonian(has_spin=False, non_hermitian=True)
    h.add_onsite(-0.1j)
    return h0, h


def test_the_ldos_of_a_uniform_loss_is_the_hermitian_one():
    """At a real energy only Re E_n enters, so each site has the LDOS of the
    crystal without loss, -Im G/pi, the same on every site"""
    h0, h = _lossy(3)
    e, delta, nk = 1., 0.05, 6
    hk, n = h0.get_hk_gen(), h0.intra.shape[0]
    ref = 0.
    for i in range(nk):
        for j in range(nk):
            m = np.array(hk([i/nk, j/nk, 0.]))
            G = np.linalg.inv((e + 1j*delta)*np.identity(n) - m)
            ref = ref - np.diag(G).imag/np.pi/nk**2
    d = h.get_ldos(e=e, delta=delta, nk=nk, nrep=1, write=False)[2]
    assert np.allclose(d, ref, rtol=1e-8)


def test_the_weight_of_a_level_with_num_bands_is_its_trace():
    """The projector on one cell of the 4x4 supercell, summed over the 9-fold
    levels at E=1 and E=-1 of Gamma, is the trace of the projector on the
    level, 9 of its states over 16 cells"""
    _, h = _lossy(4)
    P = np.zeros(h.intra.shape)
    P[0, 0] = P[1, 1] = 1. # the two sites of the first cell
    (_, es, w) = h.get_bands(kpath=[[0., 0., 0.]], operator=P, num_bands=20,
                             central_energy=0.31, write=False)
    for e in (1., -1.):
        level = np.abs(es - (e - 0.1j)) < 1e-6
        assert np.sum(level) == 9
        assert abs(np.sum(w[level]) - 9/16) < 1e-8


def test_the_ipr_ldos_keeps_the_pairs_e_and_its_conjugate_apart():
    """Two sites with a gain and a loss gamma above the hopping t between
    them: E = +-i sqrt(gamma^2 - t^2) are two levels with the same real part.
    The right eigenvectors are (t, E - i gamma), by hand"""
    gamma, delta, k = 2.5, 0.05, [0.1, 0., 0.]
    g = geometry.chain().get_supercell(2)
    h = g.get_hamiltonian(has_spin=False, non_hermitian=True)
    h.add_onsite(lambda r: 1j*gamma*(1. if r[0] < np.mean(g.r[:, 0]) else -1.))
    t = 2.*np.cos(np.pi*k[0]) # |1 + exp(2 pi i k)|
    ref = 0.
    for s in (1., -1.):
        E = 1j*s*np.sqrt(gamma**2 - t**2)
        rho = np.abs([t, E - 1j*gamma])**2
        ref = ref + (rho/np.sum(rho))**2/(np.pi*delta)
    d = h.get_ldos(e=0., delta=delta, ks=[k], nrep=1, operator="ipr",
                   write=False)[2]
    assert np.allclose(d, ref, rtol=1e-8)
