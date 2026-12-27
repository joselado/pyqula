import numpy as np
import pytest

from pyqula import geometry, meanfield
from pyqula.scftk.densitydensity import Vinteraction
from pyqula.superconductivity import get_eh_sector


def test_nambu_band_energy_matches_the_normal_state():
    """A Nambu (BdG) description of a state with NO pairing describes the
    same state as the normal-state Hamiltonian it was built from, so it
    must have the same total energy.

    Summing the BdG spectrum below the Fermi level is not that energy:
    H = (1/2) Psi^dag H_BdG Psi + (1/2) Tr h, so sum_{E<0} E_BdG =
    2*E_normal - Tr h. The invariant asserted here is the equality of the
    two descriptions, not either side of that identity."""
    for gf in [geometry.chain, geometry.honeycomb_lattice]:
        for mu in (0.0, 0.7):
            h = gf().get_hamiltonian()
            h.shift_fermi(-mu)
            hn = h.copy()
            hn.setup_nambu_spinor() # the same state, in the Nambu basis
            assert abs(h.get_total_energy(nk=20)
                       - hn.get_total_energy(nk=20)) < 1e-8


@pytest.mark.parametrize("integration", ["ed", "triangle"])
def test_a_nambu_loop_without_pairing_is_the_normal_loop(integration):
    """At T>0 a normal loop holds the requested charge exactly, here 38.4
    electrons on the mesh. The same loop in the Nambu basis, whose pairing
    is zero, is the same state, so it has the same Fermi level and the same
    total energy. A Nambu loop sums the points of the mesh with both
    integrations, so the reference is the normal loop of "ed", and the
    state without the Nambu spinor keeps that sum"""
    kw = dict(U=1.0, V1=0.3, filling=0.3, nk=8, T=0.1, mf="ferro", tol=1e-9)
    h = geometry.square_lattice().get_hamiltonian()
    n = Vinteraction(h, **kw)
    h.setup_nambu_spinor()
    b = Vinteraction(h, integration=integration, **kw)
    assert abs(b.total_energy - n.total_energy) < 1e-8
    assert abs(b.hamiltonian.fermi - n.hamiltonian.fermi) < 1e-8
    e = b.hamiltonian.get_total_energy()
    b.hamiltonian.remove_nambu()
    assert abs(b.hamiltonian.get_total_energy() - e) < 1e-8


# The pairing part of the interaction energy. The band energy of a BdG
# mean-field Hamiltonian counts the whole interaction energy twice, the
# anomalous part included, and scf.total_energy used to subtract only the
# normal (Hartree-Fock) half of that double counting. The checks below do
# not rely on the formula being right in its own terms: the chain compares
# with the BCS value |Delta|^2/|U|, the generic system with the variational
# stationarity of the mean-field energy, which a wrong prefactor on the
# pairing term turns into a first-order slope.

from pyqula import superconductivity as sc
from pyqula.scftk.densitydensity import (get_mf, get_dc_energy,
        electron_dimension)
from pyqula.scftk.superscf import get_dc_energy_anomalous


def test_attractive_hubbard_chain_gives_the_bcs_pairing_energy(tmp_path,
                                                               monkeypatch):
    """Onsite U<0 on a chain: the pairing field is Delta = U <c_dn c_up>,
    so the pairing energy is U|<c_dn c_up>|^2 = -|Delta|^2/|U| per site and
    its double counting +|Delta|^2/|U|"""
    monkeypatch.chdir(tmp_path)
    U = -2.0
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(0.3)
    h.setup_nambu_spinor()
    s = meanfield.Vinteraction(h, U=U, filling=0.4, nk=20, mf="swave",
            mix=0.5, tol=1e-11, maxiter=3000, load_mf=False, verbose=0)
    hs = s.hamiltonian
    delta = np.abs(sc.get_eh_sector(np.array(hs.intra), i=0, j=1)).max()
    assert delta > 0.1  # the premise: a paired state
    dm = hs.get_density_matrix(ds=[(0,0,0)] + list(s.v.keys()), nk=20)
    dca = get_dc_energy_anomalous(get_mf(s.v, dm, has_eh=True), dm)
    assert abs(dca - delta**2/abs(U)) < 1e-8
    dme = {k: sc.get_eh_sector(m, i=0, j=0) for (k, m) in dm.items()}
    etot = (hs.get_total_energy(nk=20)
            + hs.fermi*electron_dimension(hs)*0.4
            + get_dc_energy(s.v, dme) + delta**2/abs(U))
    assert abs(s.total_energy - etot) < 1e-8


def test_exchange_pairing_energy_obeys_hellmann_feynman(tmp_path,
                                                        monkeypatch):
    """The same check through the public API, for pairing induced by an
    antiferromagnetic exchange alone (the rotated x/y channels of
    Jinteraction). At fixed mu, with H = H0 + lambda*H_int, the slope of
    the grand potential at lambda=1 is the interaction energy, which is the
    band energy minus the grand potential. Without the pairing double
    counting the two differ by 1e-2 here; with it by roughly 1e-7, the
    eps^2 error of the finite difference."""
    monkeypatch.chdir(tmp_path)
    h = geometry.bichain().get_hamiltonian()
    h.turn_nambu()
    def run(lam, **kwargs):
        return meanfield.Jinteraction(h.copy(), J1x=2.0*lam, J1y=2.0*lam,
                J1z=2.0*lam, nk=20, mix=0.15, maxiter=20000, verbose=0,
                **kwargs)
    guess = h.copy()
    guess.add_swave(0.1*np.exp(0.7j))
    s = run(1.0, mf=guess, filling=0.3, tol=1e-9)
    hs, mu = s.hamiltonian, s.hamiltonian.fermi
    s1 = run(1.0, mf=hs, fermi=mu, tol=1e-12)
    delta = np.abs(get_eh_sector(np.array(s1.hamiltonian.intra),
                                 i=0, j=1)).max()
    assert delta > 0.03  # the premise: exchange-driven pairing
    eint = s1.hamiltonian.get_total_energy(nk=20) - s1.total_energy
    eps = 1e-3
    op = run(1.0+eps, mf=hs, fermi=mu, tol=1e-12).total_energy
    om = run(1.0-eps, mf=hs, fermi=mu, tol=1e-12).total_energy
    assert abs((op-om)/(2*eps) - eint) < 1e-5


def test_kpm_density_matrix_carries_the_pairing_energy(tmp_path,
                                                       monkeypatch):
    """The KPM backend computes only the entries of the density matrix the
    mean field reads, which for the anomalous part is the (0,1) block. The
    pairing double counting must come out of that sparse matrix the same as
    out of the full one; reading the (1,0) block as well, which the sparse
    matrix leaves at zero, loses part of it."""
    monkeypatch.chdir(tmp_path)
    h = geometry.chain().get_hamiltonian()
    h.add_rashba(0.2)
    h.add_onsite(0.2)
    h.setup_nambu_spinor()
    s = meanfield.Vinteraction_kpm(h, U=-2.5, V1=-0.8, filling=0.4, nk=10,
            mf="swave", mix=0.5, tol=1e-5, maxiter=500, verbose=0,
            npol=200, check_convergence=False)
    # the KPM loop of a Nambu h at a filling keeps the Fermi level of the
    # normal state, so it misses the charge of the paired state (0.772 for
    # 0.8) and is not converged (scftk/convergence.py); its density matrix
    # is still the one whose double counting this test reads
    assert s.held_by == "kpm_nambu" and s.residual < 1e-5
    full = s.hamiltonian.get_density_matrix(
            ds=[(0,0,0)] + list(s.v.keys()), nk=10)
    sparse = get_dc_energy_anomalous(get_mf(s.v, s.dm, has_eh=True), s.dm)
    exact = get_dc_energy_anomalous(get_mf(s.v, full, has_eh=True), full)
    assert exact > 0.1  # the premise: a paired state
    assert abs(sparse - exact) < 1e-4
