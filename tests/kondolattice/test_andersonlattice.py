"""Slave-rotor mean field of the Anderson lattice
(scftk/andersonlattice.py, kondotk/rotorspectrum.py), on the chain with
one f orbital per site."""
import numpy as np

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


def test_held_number_and_the_free_energy():
    """The loop that holds a number of electrons and the loop at the
    chemical potential that it finds give the same state, and the grand
    potential at a fixed chemical potential is stationary in every field
    and multiplier, so its derivative in mu is minus the number of
    electrons."""
    h = chain()
    kw = dict(U=4.0, V=0.8, nk=NK, T=T, tol=1e-9)
    N = 1.8 # electrons per cell, c and f, below half filling
    hN = h.get_mean_field_hamiltonian(electrons=N, **kw)
    mu = hN.fermi
    h0 = h.get_mean_field_hamiltonian(fermi=mu, **kw)
    assert abs(h0.electrons - N) < 1e-6
    assert np.allclose(h0.rotor, hN.rotor, atol=1e-6)
    eps = 1e-3
    Ep = h.get_mean_field_hamiltonian(fermi=mu+eps, return_total_energy=True,
            **kw)[1]
    Em = h.get_mean_field_hamiltonian(fermi=mu-eps, return_total_energy=True,
            **kw)[1]
    assert abs((Ep - Em)/(2*eps) + N) < 1e-4
