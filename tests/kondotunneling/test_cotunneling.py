import numpy as np
import pytest

from pyqula import geometry
from pyqula.kondolattice import KondoLatticeHamiltonian

# Cotunneling STM spectrum of the Kondo lattice mean field: the tip tunnels
# into psi = tc c + tf f, and dI/dV = tc^2 N_cc + tf^2 N_ff + 2 tc tf N_cf
# (Maltseva, Dzero and Coleman, arXiv:0910.1138; Figgins and Morr,
# arXiv:1001.4530). Every test checks an invariant of that construction
# against an independent route, not a recorded number.

DELTA = 0.02
(NK_MOD, T_MOD) = (50, 2e-2) # mesh and smearing of the modulated chain


def _chain_kondo(natoms=1, onsite=None):
    g = geometry.chain()
    if natoms > 1: g = g.get_supercell(natoms)
    hc = g.get_hamiltonian(has_spin=True)
    if onsite is not None: hc.add_onsite(onsite)
    return KondoLatticeHamiltonian(hc)


@pytest.fixture(scope="module")
def hchain():
    """Converged hybridized chain, primitive cell"""
    h = _chain_kondo()
    return h.get_mean_field_hamiltonian(J=1.5, filling=0.15, nk=100,
            mf=([0.3+0j], [0.0]), tol=1e-8, maxiter=3000)


def _onsites(h):
    """Conduction center and f level of a one-pair chain, from the
    converged Hamiltonian (measured from the chemical potential)"""
    return h.intra[0, 0].real, h.intra[2, 2].real


def test_uniform_lattice_matches_the_closed_formula(hchain):
    """G_psi(k,w) = (tc + tf V/(w-lam))^2/(w-eps_k-V^2/(w-lam)) of
    arXiv:0910.1138, plus the bare f pole tf^2/(w-lam), summed over k and
    over the two spins, at zero temperature of the tip"""
    nk = 200
    tc, tf = 1.0, 0.3
    V = hchain.hybridization[0].real
    e0, lam = _onsites(hchain)
    e, d = hchain.get_cotunneling_didv(tc=tc, tf=tf, nk=nk, delta=DELTA,
            emax=5.0, ne=201, T=0.0)
    w = e+1j*DELTA
    ks = 2*np.pi*np.arange(nk)/nk
    G = np.mean([(tc+tf*V/(w-lam))**2/(w-e0-2*np.cos(k)-V**2/(w-lam))
            for k in ks], axis=0)+tf**2/(w-lam)
    assert np.allclose(d[0], -2*G.imag/np.pi, atol=1e-10)


def test_sum_rules(hchain):
    """Each spin of c and of f carries one state: the integrals of the cc
    and ff parts are 2 for the two spins (up to the Lorentzian tails)"""
    e, d, parts = hchain.get_cotunneling_didv(tc=1.0, tf=1.0, nk=100,
            delta=0.02, emax=40.0, ne=8001, return_parts=True)
    de = e[1]-e[0]
    assert abs(np.sum(parts["cc"][0])*de-2.0) < 0.05
    assert abs(np.sum(parts["ff"][0])*de-2.0) < 0.05


def test_thermal_broadening_is_the_fermi_window(hchain):
    """dI/dV at temperature T is the T=0 spectrum averaged with -df/dw,
    evaluated here by brute force at the interior energies"""
    T = 0.1
    kw = dict(tc=1.0, tf=0.2, nk=80, delta=0.05)
    e = np.linspace(-3.0, 3.0, 601)
    e0, dT = hchain.get_cotunneling_didv(energies=e, T=T, **kw)
    e0, d0 = hchain.get_cotunneling_didv(energies=e, T=0.0, **kw)
    de = e[1]-e[0]
    for i in (150, 300, 450):
        x = e-e[i]
        win = 1.0/(4*T*np.cosh(x/(2*T))**2)
        assert abs(np.sum(win*d0[0])*de-dT[0, i]) < 2e-3*d0[0].max()


@pytest.fixture(scope="module")
def hmod():
    """Converged chain of two inequivalent sites: a staggered onsite energy
    gives each its own hybridization"""
    h = _chain_kondo(2, onsite=lambda r: 0.4*np.sin(np.pi*r[0]))
    return h.get_mean_field_hamiltonian(J=1.5, filling=0.15, nk=NK_MOD,
            T=T_MOD, mf=([0.3+0j, 0.3+0j], [0.0, 0.0]), tol=1e-7,
            maxiter=3000)


def test_J_gives_the_amplitude_of_the_spin_flip_operator(hmod):
    """With J given, tf is the amplitude of (sigma.S)c. The loop has the
    exchange H_I = (J/2) S.(c^dag sigma c) (J = 2J', fixed by the gap
    equation and by the exact atom in test_composite_spectral_function), so
    [c, H_I] = (J/2) (sigma.S)c, and in the mean field [c, H_I] is the c-f
    element of the Hamiltonian times f. So (sigma.S)c = (2/J) H_cf f. In
    this onsite model the composite fermion F = (2/3) (sigma.S)c of
    compositespectrum is the same operator by an independent route; with
    bonds to other sites it would be the one of the conduction site. The
    two sites have different V, so each one has to take its own"""
    from pyqula.kondotk import cotunneling, compositespectrum
    J = 1.5
    pairs = hmod._kondo_pairs
    assert abs(hmod.hybridization[0]-hmod.hybridization[1]) > 1e-2
    zF = compositespectrum.composite_amplitude(hmod, pairs, J)
    hm = np.asarray(hmod.intra)
    for (s, (ci, fi)) in enumerate(pairs):
        amp = cotunneling._tf_per_site(1.0, J, hmod, [s])[0]
        for spin in (0, 1): # [c_s, H] = sum_b H[c_s, b] c_b
            assert abs(amp-2*hm[2*ci+spin, 2*fi+spin]/J) < 1e-12
        assert abs(amp-1.5*zF[s]) < 1e-12
    kw = dict(tc=1.0, nk=40, delta=DELTA, emax=3.0, ne=61)
    e, da = hmod.get_cotunneling_didv(tf=0.7, J=J, **kw)
    for s in range(len(pairs)):
        e, db = hmod.get_cotunneling_didv(tf=0.7*1.5*zF[s], site=s, **kw)
        assert np.allclose(da[s], db, atol=1e-12)


def test_J_spectrum_does_not_depend_on_the_phase_of_the_f_fermion(hmod):
    """f_j -> e^{i phi_j} f_j changes the phase of V_j and nothing that can
    be measured. With J= the tip couples to (sigma.S)c, where the phase of
    f does not enter, so the spectrum has to stay the same, and it does
    because the f amplitude follows conj(V_j). The self-consistent loop
    always comes back with a real V, so the phases are put in by hand, and
    the new V is read from the Hamiltonian"""
    from pyqula.kondotk import pairs as pairstk
    from pyqula.multihopping import MultiHopping
    pairs = hmod._kondo_pairs
    u = np.ones(hmod.intra.shape[0], dtype=np.complex128)
    for ((ci, fi), phi) in zip(pairs, [0.7, -1.9]):
        u[[2*fi, 2*fi+1]] = np.exp(1j*phi)
    hg = hmod.copy() # every hopping matrix m becomes u m u^dagger
    hg.set_multihopping(MultiHopping({d: u[:, None]*np.asarray(m)
            *np.conjugate(u)[None, :] for (d, m)
            in hmod.get_multihopping().get_dict().items()}))
    hg.hybridization = pairstk.pair_hybridization(hg, pairs)
    assert np.max(np.abs(hg.hybridization.imag)) > 0.05
    kw = dict(tc=1.0, tf=0.7, J=1.5, nk=40, delta=DELTA, emax=3.0, ne=61,
            return_parts=True)
    e, d0, p0 = hmod.get_cotunneling_didv(**kw)
    e, dg, pg = hg.get_cotunneling_didv(**kw)
    assert np.max(np.abs(p0["cf"])) > 0.1 # the interference is there
    assert np.allclose(dg, d0, atol=1e-10)
    assert np.allclose(pg["cf"], p0["cf"], atol=1e-10)
