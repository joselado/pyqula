"""Slave-rotor mean field of the Anderson lattice
(scftk/andersonlattice.py, kondotk/rotorspectrum.py), on the chain with
one f orbital per site."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.andersonlattice import AndersonLatticeHamiltonian
from pyqula.kondolattice import KondoLatticeHamiltonian

T, NK = 1e-2, 60


def chain(cls=AndersonLatticeHamiltonian):
    return cls(geometry.chain().get_hamiltonian(has_spin=True))


def test_atomic_limit_has_the_exact_hubbard_peaks():
    """Without hybridization and with one electron in the orbital the f
    spectrum is the exact atomic one: two poles at ef - U/2 and ef + U/2
    with weight 1/2 each, which the decoupled spinon and rotor give at
    T << U (Eq. rhod_at of arXiv:cond-mat/0404334). An ef away from zero
    fixes the sign of the multiplier of the rotor."""
    U, ef, delta = 4.0, 1.0, 1e-2
    h2 = chain().get_mean_field_hamiltonian(U=U, V=0.0, ef=ef, nk=10, T=T)
    es = np.linspace(-5., 5., 5001)
    ks, es, A = h2.get_composite_spectral_function(nk=3, energies=es,
            delta=delta)
    ff, de = A["ff"][0], es[1] - es[0]
    for e0 in (ef - U/2, ef + U/2):
        near = np.abs(es - e0) < 0.5 # the peak, 50 times delta
        weight = np.sum(ff[near])*de # a Lorentzian, 1 - 2 delta/(pi 0.5)
        assert abs(weight - 0.5*(1 - 2*delta/(np.pi*0.5))) < 1e-3
        assert abs(es[near][np.argmax(ff[near])] - e0) < de
    assert np.max(ff[np.abs(es - ef) < 1.0]) < 1e-2 # nothing in between


def test_f_spectral_weight_is_one_with_z_in_the_heavy_band():
    """With a hybridization the f spectral function stays positive and
    integrates to one at every k, since e^{i theta} is unitary, and the
    part that does not depend on k, the Hubbard bands, holds 1 - Z."""
    delta, W = 2e-2, 30.0
    h2 = chain().get_mean_field_hamiltonian(U=4.0, V=0.8, nk=NK, T=T)
    Z = h2.quasiparticle_weight[0]
    assert 0.05 < Z < 0.5 # a heavy band and Hubbard bands, both
    es = np.linspace(-W, W, 12001)
    ks, es, A = h2.get_composite_spectral_function(nk=7, energies=es,
            delta=delta)
    de = es[1] - es[0]
    tail = 2*delta/(np.pi*W) # the Lorentzian weight outside the window
    assert np.min(A["ff"]) > -1e-10
    assert np.allclose(np.sum(A["ff"], axis=1)*de, 1 - tail, atol=2e-4)
    assert np.allclose(np.sum(A["cc"], axis=1)*de, 1 - tail, atol=2e-4)
    inc = np.sum(A["ff_incoherent"][0])*de
    assert abs(inc - (1 - Z)) < 2e-3


def test_large_u_goes_to_the_kondo_lattice_with_j_8t2_over_u():
    """At large U the hybridization of the spinons, t conj(X), goes to the
    field V of the Kondo lattice mean field with J = 8 t^2/U, the
    Schrieffer-Wolff coupling of the symmetric Anderson model in the
    convention of the Kondo loop. We take a hybridization with a form
    factor, t phi with phi = (c_{j+1} - c_{j-1})/sqrt(2), against the Kondo
    loop with the same form factor. The corrections are of order |A/U|^2,
    which at fixed J goes as 1/U, so the error halves when U doubles."""
    def phi(rc, rm):
        d = rc[0] - rm[0]
        return np.sign(d)/np.sqrt(2.) if abs(abs(d) - 1.0) < 1e-6 else 0.0
    J, nk = 3.0, 100
    hK = chain(KondoLatticeHamiltonian).get_mean_field_hamiltonian(J=J,
            form_factor=phi, fermi=0.0, nk=nk, T=T, mf=(1.0, 0.0), tol=1e-8)
    VK = abs(hK.hybridization[0])
    err = []
    for U in (40.0, 80.0):
        t = np.sqrt(J*U/8.)
        h2 = chain().get_mean_field_hamiltonian(U=U, V=lambda rc, rm:
                t*phi(rc, rm), nk=nk, T=T, tol=1e-8)
        err.append(abs(t*h2.rotor[0])/VK - 1.0)
    assert abs(err[1]) < 0.06
    assert 0.4 < err[1]/err[0] < 0.6


def test_held_number_and_the_free_energy_with_an_f_hopping():
    """The loop that holds a number of electrons and the loop at the
    chemical potential that it finds give the same state, and the grand
    potential at a fixed chemical potential is stationary in every field
    and multiplier, so its derivative in mu is minus the number of
    electrons. An f hopping tff enters the spinons and the rotors of both
    of its ends, and the derivative of the grand potential in tff is the
    expectation value of the hopping, 2 Re Z <s^dag_0 s_1> summed over the
    spin, which fails if the rotors or the constant of the decoupling miss
    the f hopping."""
    h = chain()
    kw = dict(U=4.0, V=0.8, tff=0.3, nk=NK, T=T, tol=1e-9)
    N = 1.8 # electrons per cell, c and f, below half filling
    hN = h.get_mean_field_hamiltonian(electrons=N, **kw)
    mu = hN.fermi
    h0 = h.get_mean_field_hamiltonian(fermi=mu, **kw)
    assert abs(h0.electrons - N) < 1e-6
    assert np.allclose(h0.rotor, hN.rotor, atol=1e-6)
    def omega(**change):
        return h.get_mean_field_hamiltonian(return_total_energy=True,
                **{**kw, "fermi": mu, **change})[1]
    eps = 1e-3
    assert abs((omega(fermi=mu+eps) - omega(fermi=mu-eps))/(2*eps) + N) < 1e-4
    dm = h0.get_density_matrix(nk=NK, T=T, ds=[(1, 0, 0)])[(1, 0, 0)]
    hop = 2*np.real(abs(h0.rotor[0])**2*(dm[2, 2] + dm[3, 3])) # f of site 1
    eps = 1e-4
    assert abs((omega(tff=0.3+eps) - omega(tff=0.3-eps))/(2*eps) - hop) < 1e-6


def test_mott_transition_of_the_f_hubbard_chain():
    """Without hybridization and with an f hopping 1 the f orbitals are a
    Hubbard chain, and the single-site rotor gives its Mott transition
    where X vanishes. At T = 0 the field of a uniform rotor is
    A = e_kin conj(X), with e_kin = -4/pi the kinetic energy per site of
    the half-filled chain, and the perturbative rotor X = -4 conj(A)/U
    gives U_c = 4 |e_kin| = 16/pi. Z goes to zero linearly at U_c, so the
    line through two points close to it crosses zero there."""
    Uc, us = 16/np.pi, (0.9, 0.95)
    Z = [chain().get_mean_field_hamiltonian(U=x*Uc, V=0.0, tff=1.0, nk=400,
        T=1e-3, tol=1e-9).quasiparticle_weight[0] for x in us]
    zero = us[0] - Z[0]*(us[1] - us[0])/(Z[1] - Z[0])
    assert 0.03 < Z[1] < Z[0] < 0.2
    assert abs(zero - 1.0) < 0.01, zero


def test_chemical_potential_with_decoupled_orbitals_does_not_depend_on_the_seed():
    """Without hybridization every spinon is decoupled: its level sits at
    the chemical potential and holds one fermion there, wherever that is,
    up to the tails exp(-U/2T) of the rotor, so the orbitals say nothing
    about it and the conduction electrons fix it. Twelve electrons on the
    open chain of six sites put six of them in the chain, whose gap is
    particle-hole symmetric, so the chemical potential is the middle of
    the gap, zero, from any seed of lam, and the Hubbard poles at
    ef + lam - mu +- U/2 are at +-U/2."""
    g = geometry.chain().get_supercell(6)
    g.dimensionality = 0
    h = AndersonLatticeHamiltonian(g.get_hamiltonian(has_spin=True))
    for lam in (1.0, -1.0):
        h2 = h.get_mean_field_hamiltonian(U=4.0, V=0.0, T=5e-3, tol=1e-8,
                mf=(1.0, lam), electrons=12)
        assert abs(h2.fermi) < 1e-9, (lam, h2.fermi)


def test_a_seed_keeps_the_phase_of_the_rotor():
    """The phase of X is a gauge: turning the spinon and the rotor of an
    orbital together by e^{i a} turns X by e^{i a} and changes nothing
    else. So a seed with a phase converges to the solution of the real
    seed times that phase, with the same Z and energy, which fails if the
    acceleration of the loop turns X on the way, or if a conjugation of X
    is missing in the hybridization or in the f hopping."""
    kw = dict(U=4.0, V=0.8, tff=0.3, nk=NK, T=T, tol=1e-9, electrons=1.8)
    h1, E1 = chain().get_mean_field_hamiltonian(mf=(1.0, 0.0),
            return_total_energy=True, **kw)
    h2, E2 = chain().get_mean_field_hamiltonian(mf=(np.exp(0.7j), 0.0),
            return_total_energy=True, **kw)
    assert h1.rotor[0].real > 0.0 and abs(h1.rotor[0].imag) < 1e-9
    assert abs(h2.rotor[0] - np.exp(0.7j)*h1.rotor[0]) < 1e-6
    assert abs(E1 - E2) < 1e-9


def test_width_of_the_hubbard_poles_is_the_golden_rule():
    """An empty or doubly occupied orbital decays into the conduction
    electrons of either spin, so a Hubbard pole at the energy E has the
    half width Gamma(E) = 2 pi sum_k |v_k|^2 delta(E - e_k) of the channel
    of the orbital, and zero outside the band. On the chain with a Peierls
    phase p, e_k = 2 cos(k + p), and the hybridization
    t0 + i t1 (c_{j+1} - c_{j-1})/sqrt(2), v_k = t0 - sqrt(2) t1 sin k, so
    Gamma(E) = sum_{k = +-a - p} v_k^2/(2 sin a) with 2 cos a = E. The two
    k-points of the shell have different weights, which fails if the
    directions R and -R of the bonds are swapped."""
    from pyqula.kondotk.rotorspectrum import hubbard_widths
    from pyqula.multihopping import MultiHopping
    p, t0, t1 = 0.3, 0.5, 0.6
    hc = geometry.chain().get_hamiltonian(has_spin=True)
    m = hc.get_dict()
    hc.set_multihopping(MultiHopping({(0, 0, 0): m[(0, 0, 0)],
        (1, 0, 0): m[(1, 0, 0)]*np.exp(1j*p),
        (-1, 0, 0): m[(-1, 0, 0)]*np.exp(-1j*p)}))
    assert abs(hc.get_hk_gen()([0.1, 0., 0.])[0, 0] - 2*np.cos(0.2*np.pi + p)) \
            < 1e-12 # the band e_k = 2 cos(k + p)
    def V(rc, rm):
        d = rc[0] - rm[0]
        if abs(d) < 1e-3: return t0
        return 1j*t1*np.sign(d)/np.sqrt(2) if abs(abs(d) - 1) < 1e-3 else 0.0
    h2 = AndersonLatticeHamiltonian(hc).get_mean_field_hamiltonian(U=4.0, V=V,
            rcut=1.1, nk=NK, T=T)
    E = np.array([-1.5, -0.5, 0.5, 1.5, 2.5])
    G = hubbard_widths(h2, h2._kondo_pairs, [0], 0.02, np.zeros(1))[0](
            E - h2.fermi) # the bands of h2 are measured from mu
    a = np.arccos(E[:4]/2)
    v2 = lambda k: (t0 - np.sqrt(2)*t1*np.sin(k))**2
    exact = (v2(a - p) + v2(-a - p))/(2*np.sin(a))
    assert np.allclose(G[:4], exact, rtol=2e-3), (G, exact)
    assert G[4] < 1e-8 # outside the band
    # the sum rule: the integral of Gamma is pi times the norm of the
    # channel, 2 pi (t0^2 + t1^2) with the two spins
    Es = np.linspace(-2.5, 2.5, 5001)
    G = hubbard_widths(h2, h2._kondo_pairs, [0], 0.02, np.zeros(1),
            span=(-2.5, 2.5))[0](Es - h2.fermi)
    assert abs(np.sum(G)*(Es[1] - Es[0])/(2*np.pi*(t0**2 + t1**2)) - 1) < 1e-3


def test_width_of_the_hubbard_poles_with_a_small_mass():
    """A staggered onsite energy m of the chain opens a gap at the crossing of
    its two folded bands, which is a point of the mesh. The states of this
    point are polarized by any m, but the widths of the two orbitals of the
    cell differ by 4 V^2 m/(E sqrt(4 - E^2)), linear in m."""
    from pyqula.kondotk.rotorspectrum import hubbard_widths
    V, E = 0.3, np.array([0.2, 1.0])
    def slope(m):
        hc = geometry.chain().get_supercell(2).get_hamiltonian(has_spin=True)
        hc.add_onsite(lambda r: m if r[0] < 0 else -m)
        h2 = AndersonLatticeHamiltonian(hc).get_mean_field_hamiltonian(U=0.0,
                V=V, nk=8, T=0.1, fermi=0.3)
        G = hubbard_widths(h2, h2._kondo_pairs, [0, 1], 0.05, np.zeros(2))
        return (G[0](E - h2.fermi) - G[1](E - h2.fermi))/m
    small, large = slope(1e-6), slope(1e-2)
    assert np.allclose(small, large, rtol=1e-2), (small, large)
    assert abs(small[1]*np.sqrt(3.)/(4*V**2) - 1) < 1e-2


def test_width_of_the_hubbard_poles_of_a_finite_system():
    """A finite system has no continuum, so a width gamma_c of its
    conduction orbitals, a substrate, is what gives the Hubbard poles a
    width, from the resolvent of the conduction electrons. In the middle
    of a long open chain it is the one of the periodic chain with the same
    gamma_c, since the ends are many decay lengths v/gamma_c away."""
    from pyqula.kondotk.rotorspectrum import hubbard_widths
    t, gc, E = 0.8, 0.2, np.array([-1.0, 0.0, 0.7, 2.5])
    g = geometry.chain().get_supercell(200)
    g.dimensionality = 0
    open_chain = AndersonLatticeHamiltonian(g.get_hamiltonian(has_spin=True))
    h0 = open_chain.get_mean_field_hamiltonian(U=0.0, V=t, T=T)
    G0 = hubbard_widths(h0, h0._kondo_pairs, [100], 0.02, np.full(200, gc))[0]
    h1 = chain().get_mean_field_hamiltonian(U=0.0, V=t, nk=NK, T=T)
    G1 = hubbard_widths(h1, h1._kondo_pairs, [0], 0.005, np.full(1, gc),
            span=(-3., 3.))[0]
    assert np.allclose(G0(E), G1(E), rtol=2e-3), (G0(E), G1(E))


def test_residues_of_the_hubbard_poles():
    """The poles of the Hubbard bands carry the weight of the f electron
    that is not in the heavy band, 1 - Z per spin, and their occupied part,
    the removal of an electron with its spinon below the Fermi level, is
    (1 - Z) n_f: an identity of the residues that holds at any T and does
    not depend on the width of the poles."""
    from scipy.special import expit
    from pyqula.kondotk.rotorspectrum import incoherent_poles
    h2 = chain().get_mean_field_hamiltonian(U=4.0, V=0.8, nk=40, T=0.02,
            electrons=1.9, tol=1e-10) # Z of the poles is the one to tol
    p, r = incoherent_poles(h2, h2._kondo_pairs, [0], True, np.zeros(1))[0]
    Z, nf = h2.quasiparticle_weight[0], h2.f_occupation[0]
    assert abs(np.sum(r.real) - 2*(1 - Z)) < 1e-8
    assert abs(np.sum(r.real*expit(-p.real/h2.temperature)) - (1 - Z)*nf) \
            < 1e-8


def test_the_loop_on_a_converged_atomic_state_is_refused():
    """In the atomic state the conduction electrons are the free chain at the
    chemical potential mu. The loop on that converged state would add mu, ef
    and the multiplier a second time, the chain at 2 mu, so it is refused,
    and the restart from the lattice stays at the state."""
    mu, nk, kw = -0.6, 20, dict(U=3.0, V=0.3, T=0.05, tol=1e-8)
    h2 = chain().get_mean_field_hamiltonian(fermi=mu, nk=nk, mf=(0., 0.), **kw)
    e = 2*np.cos(2*np.pi*np.arange(nk)/nk)
    n = 2*np.mean(1/(1 + np.exp((e - mu)/kw["T"])))
    assert abs(h2.conduction_electrons - n) < 1e-6
    with pytest.raises(ValueError, match="converged"):
        h2.get_mean_field_hamiltonian(fermi=mu, nk=nk, mf=(0., 0.), **kw)
    h3 = chain().get_mean_field_hamiltonian(fermi=mu, nk=nk,
            mf=(h2.rotor, h2.constraint_lambda), **kw)
    assert abs(h3.electrons - h2.electrons) < 1e-6
