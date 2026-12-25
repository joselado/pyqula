"""The response from the density of states alone, chitk/pmchi.py."""
import numpy as np
import pytest

from pyqula import chi, geometry


def pair_sum(e, nk, ws, delta):
    """The sum over all pairs of the states e of a mesh of nk k-points, with
    matrix elements one and the states below zero occupied"""
    f = (e < 0.)*1.
    return np.array([np.sum((f[:, None] - f[None, :])
        / (e[:, None] - e[None, :] - w + 1j*delta)) for w in ws])/nk**2


def test_response_from_the_dos_is_the_momentum_average_of_the_lindhard_sum():
    """With one orbital per cell every matrix element of the density is a
    phase, so the convolution of the density of states with itself is the
    Lindhard response averaged over q, a double sum over k and k'. The
    chain has a second-neighbor hopping and is away from half filling. The
    answer at one energy does not depend on which other energies are asked,
    neither on their number nor on their window."""
    t2, mu, delta, nk = 0.3, 0.4, 0.1, 300
    h = geometry.chain().get_hamiltonian(has_spin=False, tij=[1., t2])
    h.add_onsite(mu)
    k = 2*np.pi*np.arange(nk)/nk
    e = mu + 2*np.cos(k) + 2*t2*np.cos(2*k)
    es = np.linspace(-1., 1., 21)
    exact = pair_sum(e, nk, es, delta)
    (_, c) = chi.pmchi(h, energies=es, delta=delta, nk=nk)
    assert np.max(np.abs(exact)) > 0.25
    assert np.max(np.abs(c - exact)) < 2e-4
    (_, c1) = chi.pmchi(h, energies=[es[3], 6.], delta=delta, nk=nk)
    assert abs(c1[0] - c[3]) < 1e-12


def test_a_flat_band_next_to_the_fermi_level_is_empty_or_full():
    """The flat band of the Lieb lattice lies a fifth of delta above the
    Fermi level. It is empty, and its broadening does not put a part of it
    below, which would respond at low energy. The bands of the lattice are
    mu and mu +- 2 sqrt(cos^2(kx/2) + cos^2(ky/2)) for a hopping of one."""
    mu, delta, nk = 0.02, 0.1, 12
    h = geometry.lieb_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite(mu)
    c2 = np.cos(np.pi*np.arange(nk)/nk)**2
    d = 2*np.sqrt(c2[:, None] + c2[None, :]).ravel()
    e = mu + np.concatenate([-d, 0.*d, d])
    ws = np.linspace(-1.5, 1.5, 7)
    exact = pair_sum(e, nk**2, ws, delta)
    (_, c) = chi.pmchi(h, energies=ws, delta=delta, nk=nk)
    assert np.max(np.abs(c - exact)) < 1e-3*np.max(np.abs(exact))


def test_a_nambu_hamiltonian_is_refused():
    """The levels of the Nambu Hamiltonian are the electrons and the holes,
    so the sum over them gives four times the response of the same state"""
    h = geometry.chain().get_hamiltonian()
    h.setup_nambu_spinor()
    with pytest.raises(NotImplementedError, match="Nambu"):
        chi.pmchi(h, energies=[0.], delta=0.1, nk=10)
