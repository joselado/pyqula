"""The total energy of a mean field whose decoupling is only part of the
Hartree-Fock(-Bogoliubov) one: a term switched off by compute_dd or
compute_normal, or a channel projected away by a named constraint while
h0 keeps it (a Zeeman field with no_magnetism, a pairing with no_SC).
The energy is E_band - <MF>/2 with MF the mean field the loop used, which
is the energy functional of that decoupling at the converged density
matrix. Before, the tails subtracted the double counting of the full
decoupling, which put the energy off by the removed term (7.08 for
compute_dd=False, 0.43 for no_magnetism in a field of 0.5, 0.16 for no_SC
with a pairing of 0.3 in h0, on the 6-site chain below).

The oracles need no stored number: Hellmann-Feynman in a scale of the
onsite potential (the slope of a stationary energy is <dH0/dlam>), the
analytic grand potential of the pairing-only Hubbard dimer, and the
constrained functional written by hand from the eigenvectors."""
import numpy as np
import pytest

from pyqula import geometry, meanfield
from pyqula.superconductivity import get_eh_sector

POT = np.array([0.12, -0.08, 0.15, -0.20, 0.05, 0.10]) # onsite energies


def _chain(lam=1.0, field=0.0, nambu=False, swave=0.0):
    """The open 6-site spinful chain with the onsite energies lam*POT"""
    g = geometry.chain().get_supercell(6)
    g.set_finite()
    h = g.get_hamiltonian(has_spin=True)
    x0 = g.r[0][0]
    h.add_onsite(lambda r: lam*POT[int(round(r[0]-x0))])
    if field: h.add_exchange([0., 0., field])
    if nambu:
        h.setup_nambu_spinor()
        if swave: h.add_swave(swave)
    return h


def _site_occupations(scf):
    """<n_i> summed over spin, from the electron block of the density
    matrix of the loop"""
    m = np.asarray(scf.dm[(0, 0, 0)])
    if scf.hamiltonian.has_eh: m = get_eh_sector(m, i=0, j=0)
    n = np.real(np.diag(m))
    return n[0::2]+n[1::2]


def _hellmann_feynman(run, x=1e-3):
    """dE/dlam by central difference against <dH0/dlam> = sum_i POT_i n_i
    in the converged state at lam=1"""
    e = [run(1.+s).total_energy for s in (-x, x)]
    slope = (e[1]-e[0])/(2*x)
    return slope, np.dot(POT, _site_occupations(run(1.)))


@pytest.mark.parametrize("engine,extra", [("Vinteraction", {}),
        ("Vinteraction_kpm", {"npol": 800})])
def test_flag_off_energy_obeys_hellmann_feynman(engine, extra):
    """Fock-only decoupling (compute_dd=False) of U and V1 at a fixed mu in
    the gap, so the energy is the grand potential, from exact
    diagonalization and from the KPM density matrix. The reported energy
    was -15.310 in both, against the Fock functional -8.233"""
    def run(lam):
        np.random.seed(1)
        return getattr(meanfield, engine)(_chain(lam), U=2.0, V1=0.8,
                fermi=0.05, nk=1, tol=1e-11, maxiter=20000, mix=0.5,
                mf="ferro", compute_dd=False, verbose=0, write=False,
                **extra)
    slope, hf = _hellmann_feynman(run)
    assert abs(slope-hf) < 1e-6


def test_pairing_only_dimer_grand_potential():
    """Hubbard dimer (t=1) at mu=0 with only the pairing decoupling
    (compute_normal=False). With Delta the gap, the grand potential is
    -2 sqrt(1+Delta^2) + 2 Delta^2/|U|, stationary at sqrt(1+Delta^2) =
    |U|/2, where it is -|U|/2 - 2/|U|. The reported energy was off by the
    Hartree energy, -U/2"""
    g = geometry.chain().get_supercell(2)
    g.set_finite()
    h = g.get_hamiltonian(has_spin=True)
    h.setup_nambu_spinor()
    U = -3.0
    scf = meanfield.Vinteraction(h, U=U, fermi=0., nk=1, tol=1e-11,
            maxiter=20000, mix=0.5, mf="swave", compute_normal=False,
            verbose=0, write=False)
    assert abs(scf.total_energy-(-abs(U)/2.-2./abs(U))) < 1e-8


@pytest.mark.parametrize("engine", ["Vinteraction", "VJinteraction"])
def test_no_magnetism_in_a_field_is_the_constrained_functional(engine):
    """A Zeeman field of 0.5 in h0 and no_magnetism on the Hubbard mean
    field: the decoupling keeps the charge channel only, whose functional
    is <H0> + U sum_i (n_i/2)^2, written here from the occupied
    eigenvectors of the converged Hamiltonian. The reported energy was
    2 E_c - <H>, 0.43 above it"""
    U = 2.0
    h0 = _chain(field=0.5)
    scf = getattr(meanfield, engine)(h0.copy(), U=U,
            constraints=["no_magnetism"], filling=0.5, nk=1, tol=1e-11,
            maxiter=20000, mf="ferro", verbose=0, write=False)
    e, u = np.linalg.eigh(np.asarray(scf.hamiltonian.intra))
    uo = u[:, :6] # six electrons in twelve spin-orbitals
    dm = (uo@uo.conj().T).T # dm[a,b] = <c^dag_a c_b>
    n = np.real(np.diag(dm))
    ni = n[0::2]+n[1::2]
    ec = np.sum(np.asarray(h0.intra)*dm).real + U*np.sum((ni/2.)**2)
    assert abs(scf.total_energy-ec) < 1e-8


@pytest.mark.parametrize("engine", ["Vinteraction", "VJinteraction"])
def test_no_sc_with_pairing_in_h0_obeys_hellmann_feynman(engine):
    """A pairing of 0.3 in h0 and no_SC on the attractive Hubbard mean
    field at a fixed mu, so the energy is the grand potential and its
    slope in the onsite scale is <dH0/dlam>. It was 0.0020 against 0.0095"""
    def run(lam):
        np.random.seed(1) # the same guess for the three runs
        return getattr(meanfield, engine)(_chain(lam, nambu=True, swave=0.3),
                U=-1.0, constraints=["no_SC"], fermi=-0.6, nk=1, tol=1e-11,
                maxiter=20000, mix=0.5, verbose=0, write=False)
    slope, hf = _hellmann_feynman(run)
    assert abs(slope-hf) < 1e-6


@pytest.mark.parametrize("engine", ["Vinteraction", "VJinteraction"])
def test_no_net_moment_with_a_site_dependent_u_obeys_hellmann_feynman(engine):
    """no_net_moment with a U that changes from site to site, in a Zeeman
    field of 1: the net moment is removed from the density matrix before
    the mean field is built, as well as from the mean field, so the loop
    finds the stationary point of the interaction energy of the projected
    density matrix and its slope in the onsite scale is <dH0/dlam>. When
    only the mean field was projected, the slope missed by 1.9e-3"""
    g = geometry.chain().get_supercell(6)
    x0 = g.r[0][0]
    u = np.array([2.0, 1.2, 2.6, 1.5, 2.2, 1.0])
    def run(lam):
        return getattr(meanfield, engine)(_chain(lam, field=1.0),
                U=lambda r: u[int(round(r[0]-x0))],
                constraints=["no_net_moment"], filling=0.5, nk=1,
                tol=1e-11, maxiter=20000, mf="ferro", verbose=0, write=False)
    slope, hf = _hellmann_feynman(run)
    assert abs(slope-hf) < 1e-6
