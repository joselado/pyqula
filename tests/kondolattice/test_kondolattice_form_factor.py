import numpy as np
import pytest
from scipy.optimize import brentq

from pyqula import algebra, geometry
from pyqula.kondolattice import KondoLatticeHamiltonian

# A Kondo coupling with a form factor: the moment m is coupled to one
# combination of conduction orbitals, psi_m = sum_b phi_b c_b, with one
# field V_m, the hopping V_m phi_b on every bond. The case here is the
# p-wave Kondo chain of Alexandrov and Coleman, arXiv:1403.6819,
# psi_m = (c_{m+1} - c_{m-1})/sqrt(2), whose hybridization
# V phi(k) = i sqrt(2) V sin(k) is odd in k. The paper writes the Kondo
# term as J' (psi^dag sigma psi).S and the loop takes J = 2 J'.

JP = 1.5 # J' in units of the hopping
NK = 400
T = 2e-3


def pwave(rc, rm):
    """(c_{m+1} - c_{m-1})/sqrt(2): the two neighbors, with opposite signs"""
    d = rc[0] - rm[0]
    return np.sign(d)/np.sqrt(2.) if abs(abs(d) - 1.0) < 1e-6 else 0.0


@pytest.fixture(scope="module")
def hchain():
    hc = geometry.chain().get_hamiltonian(has_spin=True)
    h = KondoLatticeHamiltonian(hc)
    return h.get_mean_field_hamiltonian(J=2*JP, form_factor=pwave, fermi=0.0,
            nk=NK, T=T, mf=(1.0, 0.0), tol=1e-9, maxiter=5000,
            return_total_energy=True)


def test_loop_is_the_gap_equation_of_the_channel(hchain):
    """At half filling the two bands are eps/2 -+ sqrt((eps/2)^2 +
    |V phi(k)|^2), and the field of the channel solves
    1/J' = 1/Nk sum_k |phi(k)|^2/sqrt((eps_k/2)^2 + V^2 |phi(k)|^2), the gap
    equation of the onsite model with the form factor in it. The grand
    potential is the one of these two bands plus 2|V|^2/J, one constant
    per moment and not one per bond."""
    h, omega = hchain
    k = 2*np.pi*np.arange(NK)/NK
    eps, phi2 = 2*np.cos(k), 2*np.sin(k)**2
    V = brentq(lambda v: 1./JP - np.mean(phi2/np.sqrt((eps/2)**2 + v*v*phi2)),
               1e-3, 10.)
    assert len(h.hybridization) == 1 and len(h.kondo_bonds) == 2
    assert abs(abs(h.hybridization[0]) - V) < 1e-3*V # the smearing T
    assert abs(h.local_occupation[0] - 1.0) < 1e-8
    # the two bonds carry the field with opposite signs
    hop = h.get_multihopping().get_dict()
    right, left = hop[(1, 0, 0)][2, 0], hop[(-1, 0, 0)][2, 0]
    assert abs(right) > 0.5 and abs(right + left) < 1e-12
    # the grand potential of the two bands, with the field of the loop
    v2 = abs(h.hybridization[0])**2
    E = np.sqrt((eps/2)**2 + v2*phi2)
    bands = np.concatenate([eps/2 - E, eps/2 + E])
    ref = -2*T*np.sum(np.logaddexp(0., -bands/T))/NK + 2*v2/(2*JP)
    assert abs(omega - ref) < 1e-6


def test_composite_fermion_of_the_channel_obeys_its_equation_of_motion(hchain):
    """The Kondo term gives i d/dt c_k = eps_k c_k + conj(phi(k)) (3J'/2) F_k
    with F = (2/3)(sigma.S) psi the composite fermion of the channel, so
    G_cc = g_c + g_c |phi(k)|^2 (3J'/2)^2 G_FF g_c exactly. The mean field
    obeys it with F = (2 conj(V)/(3J')) f and V the field of the channel:
    the element of a bond, V phi_b, would miss it by |phi_b|^2."""
    h = hchain[0]
    kred, delta = 0.21, 0.05
    energies = np.linspace(-4., 4., 9)
    ks, es, G = h.get_composite_spectral_function(kpath=[[kred, 0., 0.]],
            energies=energies, delta=delta, J=2*JP, green=True)
    eps = 2*np.cos(2*np.pi*kred)
    gc = 1./(energies + 1j*delta - eps)
    phi2 = 2*np.sin(2*np.pi*kred)**2
    ref = gc + gc*phi2*(1.5*JP)**2*G["FF"][0]*gc
    assert np.max(np.abs(G["FF"][0])) > 0.01
    assert np.allclose(G["cc"][0], ref, atol=1e-10)


def test_grand_potential_counts_the_electrons_of_a_doped_open_chain():
    """fermi= holds the chemical potential mu, which dopes a finite chain,
    where the mu of filling= is pinned at the flat f level. The grand
    potential is stationary in the fields and in lam at the converged
    point, so its derivative in mu is minus the number of electrons, the
    conduction ones plus one per moment. Here on an open chain of six
    sites with the p-wave form factor, with holes."""
    g = geometry.chain().get_supercell(6)
    g.dimensionality = 0
    h = KondoLatticeHamiltonian(g.get_hamiltonian(has_spin=True))
    mu, d = -1.0, 0.02
    def loop(fermi):
        return h.get_mean_field_hamiltonian(J=2*JP, form_factor=pwave,
                fermi=fermi, T=2e-2, mf=(1.0, 0.0), tol=1e-9, maxiter=40000,
                return_total_energy=True)
    h0 = loop(mu)[0]
    nc = np.sum(h0.conduction_occupation)
    assert 0.1 < 6.0 - nc < 2.0 # holes, and not a whole band of them
    dw = (loop(mu + d)[1] - loop(mu - d)[1])/(2*d)
    assert abs(dw + nc + 6.0) < 1e-3, (dw, nc)


def test_width_of_the_orbitals_is_the_inverse_of_the_open_matrix(hchain):
    """With a width on the orbitals the Green function is the inverse of
    w + i delta - H(k) + i Gamma. It is built from the modes of
    H(k) - i Gamma, which is not Hermitian, here in a field with two spin
    directions, with different widths on c and f."""
    h = hchain[0].copy()
    h.add_zeeman(lambda r: [0.2, 0., 0.1] if r[2] > 0.5 else [0., 0.1, -0.1])
    kred, delta, gc, gf = [0.21, 0., 0.], 0.03, 0.08, 0.3
    energies = np.linspace(-3., 3., 7)
    ks, es, G = h.get_composite_spectral_function(kpath=[kred],
            energies=energies, delta=delta, gamma_c=gc, gamma_f=gf,
            green=True)
    hk = np.asarray(algebra.todense(h.get_hk_gen()(kred)))
    width = np.diag([gc, gc, gf, gf])
    for iw, w in enumerate(energies):
        Gm = np.linalg.inv((w + 1j*delta)*np.identity(4) - hk + 1j*width)
        assert abs(G["cc"][0, iw] - (Gm[0, 0] + Gm[1, 1])/2.) < 1e-10
        assert abs(G["FF"][0, iw] - (Gm[2, 2] + Gm[3, 3])/2.) < 1e-10
        assert abs(G["cF"][0, iw] - (Gm[0, 2] + Gm[1, 3])/2.) < 1e-10
        assert abs(G["Fc"][0, iw] - (Gm[2, 0] + Gm[3, 1])/2.) < 1e-10
