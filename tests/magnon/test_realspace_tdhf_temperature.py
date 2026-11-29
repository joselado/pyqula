"""The real-space time-dependent Hartree-Fock (bsetk/realspace.py) at a
finite temperature.

At T>0 the density matrix is rho0 = f(H), with f the Fermi function at the
Fermi level zero. The response space is spanned by |a><b| with f_a != f_b,
and the drive [B, rho0] lies in it, so with no truncation the operator
needs no projection. The particle-hole projection P X Q + Q X P assumes an
idempotent rho0 and is refused at T>0. What is checked here:

  - with no truncation, the thermal response is the one of the pair-basis
    ladder of chitk/pairchi.py at the same temperature, which shares no
    code with it, on a metallic spiral (with the weight pairchi gives the
    degenerate pairs switched off) and on a collinear ferromagnet (as it
    is);
  - the error of the truncated response of a metal at T>0 falls with the
    radius;
  - a mean field converged at T has its Goldstone mode in the operator of
    the same T, and not in the operator of another T;
  - the KPM density matrix at T is the exact one;
  - the default T=0 is the projector of before;
  - the refusal names the accepted combination.

The convergence with the truncation radius in a metal is measured in
future_development/method_combinations.md, candidate 2, "Finite
temperature and metals".
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.meanfield import VJinteraction
from pyqula.chitk import pairchi
from pyqula.bsetk.realspace import TruncatedTDHF


def _magnetic_ring(n=12, T=0.05, U=3.0, filling=0.2, tilt=True):
    """A metallic magnetic ring converged at temperature T, with a weak
    random onsite energy so that no two levels are degenerate, rotated off
    its axes. From the ferromagnetic guess the loop ends in a spin spiral
    (site moments of 0.1, a total moment of 1e-2 at T=0.1), so the state
    is not collinear even before the rotation"""
    g = geometry.chain().get_supercell(n)
    h0 = g.get_hamiltonian()
    h0.add_onsite(0.05*np.random.default_rng(1).standard_normal(n))
    mf = h0.copy()
    mf.add_exchange([0., 0., 0.5]) # on the guess only
    h = VJinteraction(h0, filling=filling, mf=mf, nk=1, mix=0.3, tol=1e-12,
            maxiter=5000, T=T, U=U).hamiltonian
    if tilt: h.global_spin_rotation(vector=[1., 0.3, 0.], angle=0.37)
    return h


@pytest.mark.parametrize("T", [0.05, 0.1])
def test_the_thermal_operator_is_the_pair_basis_ladder(T, monkeypatch):
    """chi_{S^- S^+}(q, w) against the pair-basis ladder. pairchi gives
    each degenerate pair of states, among them every state with itself,
    the weight i delta f', which stands for the intraband continuum of a
    k-mesh. The equation of motion of an isolated system has no such term
    (a diagonal X_aa does not move), so it is switched off here. With it,
    the two differ by 5e-3 of the peak at w=0.1 and T=0.05, and by 4e-4
    above w=1"""
    h = _magnetic_ring(T=T)
    E = TruncatedTDHF(h, project=False, T=T)
    q = [2*np.pi*2/E.nsites, 0., 0.]
    es = np.linspace(0.1, 3., 30)
    chi = E.spin_response(q=q, energies=es, delta=0.1)
    monkeypatch.setattr(pairchi, "_fermi_derivative",
            lambda f, T: np.zeros(len(f)))
    Sm = np.array([[0., 0.], [1., 0.]], dtype=np.complex128)
    # pairchi puts the pole of a transition e_a - e_b at -w
    _, R = pairchi.pair_chi_rpa(h, q=[0., 0., 0.], energies=-es, delta=0.1,
            nk=1, T=T, ops=[Sm], opsB=[Sm.T.copy()])
    ph = np.exp(1j*E.positions@np.array(q))
    ref = np.einsum("i,wij,j->w", np.conj(ph), R, ph)
    assert np.max(np.abs(chi - ref)) < 1e-6*np.max(np.abs(ref))


def test_the_thermal_collinear_ferromagnet_is_the_unchanged_ladder():
    """A saturated ferromagnetic ring, collinear along z. S^+ has no element
    between a state and itself, so the i delta f' weight of pairchi does
    not enter chi_{S^- S^+}, and the ladder is compared as it is (measured
    1.2e-9 of the peak)"""
    T = 0.1
    g = geometry.chain().get_supercell(20)
    h0 = g.get_hamiltonian()
    mf = h0.copy()
    mf.add_exchange([0., 0., 0.5]) # on the guess only
    h = VJinteraction(h0, filling=5/40., mf=mf, nk=1, mix=0.3, tol=1e-11,
            maxiter=5000, T=T, U=3.0).hamiltonian
    E = TruncatedTDHF(h, project=False, T=T)
    q = [2*np.pi*2/20, 0., 0.]
    es = np.linspace(0.1, 3., 10)
    chi = E.spin_response(q=q, energies=es, delta=0.1)
    Sm = np.array([[0., 0.], [1., 0.]], dtype=np.complex128)
    _, R = pairchi.pair_chi_rpa(h, q=[0., 0., 0.], energies=-es, delta=0.1,
            nk=1, T=T, ops=[Sm], opsB=[Sm.T.copy()])
    ph = np.exp(1j*E.positions@np.array(q))
    ref = np.einsum("i,wij,j->w", np.conj(ph), R, ph)
    assert np.max(np.abs(chi - ref)) < 1e-6*np.max(np.abs(ref))


def test_the_goldstone_mode_is_at_the_temperature_of_the_mean_field():
    h = _magnetic_ring(T=0.1)
    assert TruncatedTDHF(h, project=False, T=0.1).goldstone_residual() < 1e-9
    other = TruncatedTDHF(h, project=False, T=0.05).goldstone_residual()
    assert other > 1e-3 # measured 2.2e-2


def test_the_thermal_response_of_a_metal_converges_with_the_radius():
    """A paramagnetic metal, where rho0 decays as a power law at T=0. At
    T>0 it decays over v_F/(pi T), and the error of the truncated response
    at low frequency, where the particle-hole continuum is, decays with a
    rate that adds pi T/v_F to a part set by the broadening (measured on an
    80-site ring in future_development/method_combinations.md). Here, on 40
    sites at T=0.2 and delta=0.2, it is 0.60, 5.4e-2 and 4.8e-3 at 3, 6
    and 9 hops"""
    T, delta = 0.2, 0.2
    g = geometry.chain().get_supercell(40)
    h0 = g.get_hamiltonian()
    h = VJinteraction(h0, filling=18/80., mf=h0.copy(), nk=1, mix=0.3,
            tol=1e-11, maxiter=3000, T=T, U=2.0).hamiltonian
    q = [2*np.pi*2/40, 0., 0.]
    es = np.linspace(0., 0.5, 11)
    E = TruncatedTDHF(h, project=False, T=T)
    ref = E.spin_response(q=q, energies=es, delta=delta)
    err = []
    for R in (3, 6, 9):
        chi = TruncatedTDHF(h, radius=R, project=False, T=T).spin_response(
                q=q, energies=es, delta=delta, scale=E.scale)
        err.append(np.max(np.abs(chi - ref))/np.max(np.abs(ref)))
    assert err[1] < err[0]/5. and err[2] < err[1]/5.
    assert err[2] < 1e-2


def test_the_kpm_density_matrix_at_finite_temperature_is_the_exact_one():
    """The tilted state has a rho0 that is not symmetric, so a transpose
    of the KPM entries would show (it would be off by 0.2). The Jackson
    kernel smooths the Fermi function, and the error falls as 1/npol^2:
    measured 8.6e-4, 2.2e-4, 5.7e-5 and 1.4e-5 at npol 150 to 1200"""
    h = _magnetic_ring(T=0.1)
    E = TruncatedTDHF(h, radius=3, project=False, T=0.1)
    assert abs(E.rho - E.rho.T).max() > 0.1
    err = [abs(TruncatedTDHF(h, radius=3, project=False, T=0.1, rho="kpm",
            npol=npol).rho - E.rho).max() for npol in (300, 600)]
    assert err[0] < 5e-4
    assert err[1] < err[0]/3.


def test_zero_temperature_is_the_projector_on_the_occupied_states():
    # 5 electrons of 24 states, a whole number: at filling=0.2 the ring
    # holds 4.8, and the level at the Fermi energy is partly occupied
    h = _magnetic_ring(T=1e-7, filling=5/24)
    D = TruncatedTDHF(h)
    Z = TruncatedTDHF(h, T=0)
    e, C = np.linalg.eigh(D.H.toarray())
    Co = C[:, e < 0.]
    assert np.array_equal(D.rho.toarray(), Z.rho.toarray())
    assert np.array_equal(D.rho.toarray(), Co@Co.conj().T)
    # and a small temperature in a state with a level gap gives it back
    S = TruncatedTDHF(h, project=False, T=1e-3)
    assert D.gap > 0.1
    assert abs(S.rho - D.rho).max() < 1e-12


def test_the_projection_at_finite_temperature_is_refused():
    h = _magnetic_ring(T=0.1)
    with pytest.raises(ValueError, match="pass project=False"):
        TruncatedTDHF(h, T=0.1, project=True)
    with pytest.raises(ValueError, match="zero or positive"):
        TruncatedTDHF(h, project=False, T=-0.1)


def test_the_default_projection_follows_the_temperature():
    """project=None projects at T=0 and not at T>0, so a thermal operator
    is built with the defaults; asking for the projection at T>0 is still
    refused"""
    g = geometry.chain().get_supercell(10)
    g.get_sublattice()
    h = VJinteraction(g.get_hamiltonian(), filling=0.5, mf="antiferro",
            nk=1, tol=1e-12, mix=0.3, maxiter=3000, U=4.0).hamiltonian
    assert TruncatedTDHF(h, radius=2).project
    assert not TruncatedTDHF(h, radius=2, T=0.1).project
    with pytest.raises(ValueError, match="project=False"):
        TruncatedTDHF(h, radius=2, T=0.1, project=True)
