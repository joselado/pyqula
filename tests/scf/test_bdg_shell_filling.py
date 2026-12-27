"""The partly filled shell of a gapless Bogoliubov-de Gennes state
(scftk.superscf.ShellFilling). In a state with no gap on the mesh the
paired charge is a staircase in mu, and the requested charge falls inside
a jump, so no Fermi level holds it. The density matrices of "ed" and of
the triangle then fill the shell of levels at zero energy in part, at a
chemical potential shifted inside the shell, so that the charge is
exactly the requested one. A state whose shell is not filled, a gapped
one or one whose charge is held already, does not change. At T>0 the Fermi
level of a state without pairing holds the charge already, so the shell is
what holds it at T=0."""
import numpy as np
import pytest

from pyqula import geometry, algebra
from pyqula.htk import eigenvectors
from pyqula.scftk import superscf
from pyqula.spectrum import bdg_start
from pyqula.scftk.densitydensity import Vinteraction, get_dm
from pyqula.superconductivity import get_eh_sector

NK = 16
FILLING = 0.3


def _h0(zeeman=0.):
    h = geometry.square_lattice().get_hamiltonian(has_spin=True)
    if zeeman: h.add_zeeman([0., 0., zeeman])
    h.setup_nambu_spinor()
    return h


def _swave(zeeman=0., U=-2., nk=NK, **kw):
    """The s-wave state from U at filling 0.3; with a Zeeman field 0.3 and
    U=-2 the pairing dies and the state is the normal one, with no gap"""
    np.random.seed(1)
    return Vinteraction(_h0(zeeman), U=U, filling=FILLING, mf="swave",
            nk=nk, solver="broyden_mixing", tol=1e-10, load_mf=False,
            write=False, verbose=0, **kw)


@pytest.fixture(scope="module")
def zeeman():
    return {(i, T): _swave(0.3, integration=i, T=T)
            for (i, T) in [("ed", 1e-7), ("triangle", 1e-7),
                           ("triangle", 1e-3)]}


def _shell(h):
    """The shell of the BdG Fermi level of h at the filling, with the
    compressibility of its normal state"""
    fl = superscf.BdGFermiLevel(h, FILLING,
            lambda hh, f: hh.get_fermi4filling(f, nk=NK, T=1e-7))
    fl.shell.kappa = fl.compressibility(h)
    return fl.shell


def _onsite(h):
    return {(0, 0, 0): np.zeros((2, 2))}


def _missing(scf, T):
    """The converged Hamiltonian with its Fermi level moved by T/5, so that
    it misses its charge and the shell has to be filled"""
    h = scf.hamiltonian.copy()
    h.shift_fermi(0.2*T)
    return h


def _at_the_star(scf):
    """The converged Hamiltonian at the Fermi level of T=0, on the star that
    holds the fraction of the charge"""
    h = scf.hamiltonian.copy()
    h.shift_fermi(-bdg_start(h, FILLING, nk=NK, T=0.))
    return h


@pytest.mark.parametrize("T", [1e-7])
def test_the_gapless_state_holds_the_charge_with_ed_and_the_triangle(zeeman,
        T):
    """The charge falls inside a star of levels, 1.6e-3 electrons per cell
    away from the nearest whole star, and both integrations hold it, with
    the same energy and the same Fermi level"""
    n0 = 2*FILLING # electrons per cell
    ed, tri = zeeman[("ed", T)], zeeman[("triangle", T)]
    for scf in (ed, tri):
        assert scf.converged
        assert abs(scf.charge_error) < 1e-10
        assert abs(superscf.get_charge_bdg(scf.dm)-n0) < 1e-10
        assert superscf.pairing_amplitude(scf.hamiltonian) < 1e-8 # normal
        # the Hamiltonian the loop returns holds the charge by itself
        dm = get_dm(scf.hamiltonian, _onsite(scf.hamiltonian), nk=NK, T=T,
                integration="ed")
        assert abs(superscf.get_charge_bdg(dm)-n0) < 1e-8
    assert abs(ed.total_energy-tri.total_energy) < 1e-10
    assert abs(ed.hamiltonian.fermi-tri.hamiltonian.fermi) < 1e-8


@pytest.mark.parametrize("T", [1e-3])
@pytest.mark.parametrize("integration", ["triangle"])
def test_the_energy_of_the_fill_is_the_change_of_its_density_matrix(zeeman,
        T, integration):
    """The fill adds to the step band energy the change it makes, (1/2)
    Tr H (rho_filled - rho) per cell summed over the hoppings of H, with
    rho the density matrix of exact diagonalization before the fill (also
    for the triangle, which is rebuilt on those occupations when it
    fills), here at T=1e-3, where the Fermi-Dirac weight is not a step on
    many levels. A density matrix that is not filled adds exactly zero"""
    def check(h, filled):
        hd = {d: np.array(algebra.todense(m))
                for (d, m) in h.get_dict().items()}
        v = {d: np.zeros((2, 2)) for d in hd}
        shell = _shell(h)
        dm = get_dm(h, v, nk=NK, T=T, integration=integration, shell=shell)
        if filled is not None: assert shell.fired == filled
        if not shell.fired:
            assert shell.correction == 0.
            return
        dm0 = get_dm(h, v, nk=NK, T=T, integration="ed")
        change = sum(np.sum(hd[d]*(dm[d]-dm0[d])) for d in hd).real/2.
        assert abs(change-shell.correction) < 1e-12
        assert abs(shell.correction) > 0. # it does something
    check(_missing(zeeman[(integration, T)], T), True)
    # the Hamiltonian the loop returns holds the charge by itself to 1e-8,
    # and is filled or not depending on the last digits
    check(zeeman[(integration, T)].hamiltonian, None)


@pytest.mark.parametrize("T", [1e-7])
@pytest.mark.parametrize("integration", ["ed"])
def test_the_energy_is_continuous_across_a_whole_charge(integration, T):
    """At filling 154/512 the requested charge is a whole number of states
    of the mesh, and 1e-7 electrons per cell below a star is filled in
    part. The energy has to move by mu dN between the two. This is a
    relation of T=0: at T>0 the band energy is the one of a step at the
    Fermi level, which moves with it by the charge between the step and
    the Fermi-Dirac weight"""
    out = []
    for filling in (154./512., 154./512.-5e-8):
        np.random.seed(1)
        scf = Vinteraction(_h0(0.3), U=-2., filling=filling, mf="swave",
                nk=NK, solver="broyden_mixing", tol=1e-10, T=T,
                integration=integration, load_mf=False, write=False,
                verbose=0)
        assert scf.converged and abs(scf.charge_error) < 1e-11
        out.append(scf)
    a, b = out
    dN = -1e-7 # electrons per cell, two electron states per cell
    mu = (a.hamiltonian.fermi+b.hamiltonian.fermi)/2.
    assert abs((b.total_energy-a.total_energy)-mu*dN) < 1e-10


def _rotated(diagonalize, mixed, seed=2):
    """A diagonalization that mixes every degenerate multiplet at zero
    energy with a random unitary, which is as valid an eigenbasis; mixed
    counts the multiplets"""
    rng = np.random.default_rng(seed)
    def rotated(hks, **kw):
        es, U = diagonalize(hks, **kw)
        U = np.array(U)
        for ik in range(len(es)):
            s = np.nonzero(np.abs(es[ik]) < 1e-6)[0]
            if len(s) < 2: continue
            assert np.ptp(es[ik][s]) < 1e-12 # one multiplet
            q, r = np.linalg.qr(rng.normal(size=(len(s), len(s)))
                    + 1j*rng.normal(size=(len(s), len(s))))
            U[ik][:, s] = U[ik][:, s]@q
            mixed.append(len(s))
        return es, U
    return rotated


@pytest.mark.parametrize("T", [0.])
@pytest.mark.parametrize("integration", ["triangle"])
def test_the_filled_density_matrix_is_hermitian_and_basis_free(zeeman,
        integration, T, monkeypatch):
    """At the converged gapless state a star of 8 k-points sits at zero
    energy, with its electron and hole levels degenerate at each k. The
    filled density matrix is Hermitian, particle-hole symmetric, and the
    same whatever eigenbasis the diagonalization picks inside the shell,
    here at T=0, where the smearing of the shell is a floor of 1e-11 and
    the rounding of the degenerate energies would decide the filling. A
    uniform filling of the multiplet with f would not be particle-hole
    symmetric, since the multiplet holds the electron level and its hole
    partner"""
    h = _at_the_star(zeeman[(integration, 1e-7)])
    def filled():
        shell = _shell(h)
        dm = get_dm(h, _onsite(h), nk=NK, T=T, integration=integration,
                shell=shell)[(0, 0, 0)]
        assert shell.fired and 0. < shell.fraction < 1.
        assert abs(superscf.get_charge_bdg({(0, 0, 0): dm})-2*FILLING) < 1e-12
        return dm
    dm = filled()
    assert np.max(np.abs(dm-dm.conj().T)) < 1e-14
    # particle-hole: the hole occupations of a site are 1 minus the
    # electron ones of the other spin, (c_dn^dag, -c_up^dag)
    ee = get_eh_sector(dm, i=0, j=0).diagonal().real
    hh = get_eh_sector(dm, i=1, j=1).diagonal().real
    other = ee.reshape(-1, 2)[:, ::-1].ravel() # the other spin, site by site
    assert np.max(np.abs(hh-(1.-other))) < 1e-12
    mixed = []
    monkeypatch.setattr(eigenvectors, "parallel_diagonalization",
            _rotated(eigenvectors.parallel_diagonalization, mixed))
    assert np.max(np.abs(filled()-dm)) < 1e-12
    assert len(mixed) >= 8 # the star, one multiplet per k-point
