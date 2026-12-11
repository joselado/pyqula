import numpy as np
import pytest

from pyqula import algebra, geometry
from pyqula.htk import eigenvectors
from pyqula.kondolattice import KondoLatticeHamiltonian
from pyqula.scftk import kondolattice as engine
from pyqula.scftk.convergence import MeanFieldConvergenceError

# conduction_electrons= holds the number of conduction electrons of the
# Kondo lattice mean field, and the loop finds the chemical potential:
# for the fields of each iteration, the level lam of every moment and mu
# are the ones at which every moment holds one fermion and the system
# holds the number. This is how a finite system is doped by a number of
# electrons, where the chemical potential of filling= is pinned at the
# flat f level. The case here is the open p-wave Kondo chain of
# tests/kondolattice/test_kondolattice_form_factor.py with six sites and
# one hole and a half, a number that needs a level filled in part, and
# the periodic chain, a metal. Then the chemical potential inside a gap,
# which is the exact one at the temperature of the loop: on a plaquette
# whose gap has edges of different degeneracy, on a periodic insulator
# with the k-mesh in pieces, and with free moments, which say nothing
# about it. The last two are the search of the multipliers itself: its
# Hessian, and a search that fails.

JP = 1.5 # J' in units of the hopping
T = 2e-2
NSITES = 6
NC = 4.5 # conduction electrons


def pwave(rc, rm):
    """(c_{m+1} - c_{m-1})/sqrt(2): the two neighbors, with opposite signs"""
    d = rc[0] - rm[0]
    return np.sign(d)/np.sqrt(2.) if abs(abs(d) - 1.0) < 1e-6 else 0.0


@pytest.fixture(scope="module")
def chain():
    g = geometry.chain().get_supercell(NSITES)
    g.dimensionality = 0
    return KondoLatticeHamiltonian(g.get_hamiltonian(has_spin=True))


def loop(h, **kwargs):
    return h.get_mean_field_hamiltonian(J=2*JP, form_factor=pwave, T=T,
            mf=(1.0, 0.0), tol=1e-8, maxiter=40000, return_total_energy=True,
            **kwargs)


def test_held_number_of_conduction_electrons_of_a_doped_open_chain(chain):
    """The state has the number that was asked for, counted from the
    levels of the Hamiltonian that comes back and not by the loop, with
    one fermion on every moment. It is the state that the loop gives at
    the chemical potential it reports, from the same seed. Its energy is
    the free energy F = Omega + mu N, whose derivative in the number of
    electrons is the chemical potential."""
    h, free = loop(chain, conduction_electrons=NC)
    # the occupations of the levels at the temperature of the loop
    es, ws = np.linalg.eigh(np.asarray(algebra.todense(h.intra)))
    orbital = (np.abs(ws)**2)@(1./(1. + np.exp(es/T)))
    site = orbital[0::2] + orbital[1::2] # the conduction sites, then f
    assert abs(np.sum(site[:NSITES]) - NC) < 1e-7
    assert np.max(np.abs(site[NSITES:] - 1.0)) < 1e-7
    assert abs(h.conduction_electrons - NC) < 1e-7
    assert np.max(np.abs(h.hybridization)) > 1.0 # the hybridized state
    # the loop at the chemical potential found
    h2, omega = loop(chain, fermi=h.fermi)
    assert abs(h2.conduction_electrons - NC) < 1e-6
    assert np.max(np.abs(np.abs(h2.hybridization)
                         - np.abs(h.hybridization))) < 1e-6
    assert abs(free - (omega + h.fermi*(NC + NSITES))) < 1e-6
    # dF/dN = mu, as dOmega/dmu = -N at a fixed chemical potential
    d = 0.02
    dfree = (loop(chain, conduction_electrons=NC + d)[1]
             - loop(chain, conduction_electrons=NC - d)[1])/(2*d)
    assert abs(dfree - h.fermi) < 1e-4, (dfree, h.fermi)


def test_number_and_chemical_potential_are_not_held_together(chain):
    """fermi= holds the chemical potential and conduction_electrons= finds
    it, so the two together ask for two different states, and one of them
    would be dropped without notice."""
    with pytest.raises(ValueError):
        loop(chain, conduction_electrons=NC, fermi=-1.0)


def test_chemical_potential_inside_a_gap_is_where_the_tails_balance():
    """Two electrons on a plaquette of four sites with an onsite J put the
    chemical potential inside a gap of the levels, where the count changes
    only by the tails exp(-gap/T) of the Fermi function and is held to tol
    in a whole window. The chemical potential is the exact one at T, where
    the tail of the particles above balances the tail of the holes below.
    The gap has four states at its lower edge and two at its upper edge,
    so that point is (T/2) ln(4/2) above the middle of the gap, from any
    seed of lam, at a temperature where exp(-gap/2T) is below the smallest
    float."""
    g = geometry.square_lattice().get_supercell(2)
    g.dimensionality = 0
    h0 = KondoLatticeHamiltonian(g.get_hamiltonian(has_spin=True))
    Tlow = 1e-4
    mus = []
    for lam in (0.0, 1.0):
        h = h0.get_mean_field_hamiltonian(J=3.0, T=Tlow, tol=1e-8,
                mf=(1.0, lam), conduction_electrons=2)
        es = np.linalg.eigvalsh(np.asarray(algebra.todense(h.intra)))
        eh, ep = es[es < 0].max(), es[es >= 0].min() # measured from mu
        gh = np.sum(np.abs(es - eh) < 1e-7)
        gp = np.sum(np.abs(es - ep) < 1e-7)
        assert (gh, gp) == (4, 2)
        assert ep - eh > 1500*Tlow # the tails underflow
        off = -0.5*(eh + ep) - 0.5*Tlow*np.log(gh/gp)
        assert abs(off) < 1e-9, (lam, off, -0.5*(eh + ep))
        mus.append(h.fermi)
    assert abs(mus[0] - mus[1]) < 1e-9, mus


def test_chemical_potential_of_an_insulator_with_the_mesh_in_pieces(
        monkeypatch):
    """The periodic chain with a second-neighbor hopping and one electron
    per site is an insulator that is not particle-hole symmetric, so the
    chemical potential inside its gap is the exact solution of the count
    of the whole k-mesh. The loop diagonalizes the mesh one piece at a
    time (htk.eigenvectors.bloch_chunks), and the 40 k-points in pieces
    of 13 give the chemical potential of the mesh in one piece."""
    h0 = KondoLatticeHamiltonian(geometry.chain().get_hamiltonian(
            has_spin=True, tij=[1.0, 0.3]))
    def run():
        return h0.get_mean_field_hamiltonian(J=3.0, T=5e-3, nk=40, tol=1e-8,
                mf=(1.0, 0.5), conduction_electrons=1.0)
    whole = run()
    n = whole.intra.shape[0] # 13 matrices of n x n entries per piece
    monkeypatch.setattr(eigenvectors, "cpu_chunk_elements", 13*n*n)
    pieces = run()
    assert abs(whole.fermi - pieces.fermi) < 1e-10, (whole.fermi,
            pieces.fermi)


def test_chemical_potential_with_free_moments_does_not_depend_on_the_seed(
        chain):
    """With every field zero the moments are free: the level of each one
    sits at the chemical potential and holds one fermion there, wherever
    that is, so the moments say nothing about it. The conduction electrons
    fix it. Six of them on the open chain of six sites put it in the gap
    of the chain, which is particle-hole symmetric, so it is the middle of
    the gap, zero, from any seed of lam, and lam is there too."""
    for lam in (1.0, -1.0):
        h = chain.get_mean_field_hamiltonian(J=3.0, T=5e-3, tol=1e-8,
                mf=(0.0, lam), conduction_electrons=NSITES)
        assert np.max(np.abs(h.hybridization)) == 0.0
        assert abs(h.fermi) < 1e-9, (lam, h.fermi)
        assert np.max(np.abs(h.constraint_lambda - h.fermi)) < 1e-9


def test_hessian_of_the_multipliers_against_finite_differences():
    """The Newton search of lam and mu uses the Hessian of the function
    whose gradient is the occupations minus their targets
    (constraint_function). It is the derivative of that gradient, in
    every entry: the response of each moment to the level of another one,
    the row of the chemical potential and its diagonal. The point is a
    metal at T=0.05, where no entry is small."""
    h0 = KondoLatticeHamiltonian(geometry.chain().get_supercell(3)
            .get_hamiltonian(has_spin=True))
    nk, Thigh = 9, 5e-2
    h = h0.get_mean_field_hamiltonian(J=3.0, T=Thigh, nk=nk, tol=1e-6,
            mf=(1.0, 0.0), conduction_electrons=1.8)
    f, ks = h.get_hk_gen(), np.array(h.geometry.get_kmesh(nk=nk))
    forb = np.array([[2*fi, 2*fi+1] for (ci, fi) in h0._kondo_pairs])
    x0 = np.array([0.2, -0.1, 0.3, 0.1]) # lam of the moments, then mu
    def gradient(x):
        levels = engine.constraint_levels(f, ks, forb, x[:-1])
        return engine.constraint_function(levels, x[:-1], x[-1], Thigh,
                1.0, 4.8)[1]
    hess = engine.constraint_hessian(engine.constraint_levels(f, ks, forb,
            x0[:-1]), x0[-1], Thigh)
    d = 1e-5
    numeric = np.array([(gradient(x0 + d*e) - gradient(x0 - d*e))/(2*d)
            for e in np.identity(len(x0))]).T
    assert np.min(np.abs(hess[-1])) > 1e-2 # the row of mu is not small
    assert np.max(np.abs(hess - numeric)) < 1e-6, hess - numeric


def test_search_of_the_multipliers_that_fails_is_refused(chain, monkeypatch):
    """A search that runs out of steps before lam and mu hold the
    occupations to the tol of the loop leaves no state with the number
    that was asked for, so the loop stops and says what held it, and
    does not return the fields of that iteration as a result."""
    monkeypatch.setattr(engine, "NEWTON_STEPS", 1)
    with pytest.raises(MeanFieldConvergenceError) as error:
        chain.get_mean_field_hamiltonian(J=3.0, T=T, tol=1e-8,
                mf=(1.0, 0.7), conduction_electrons=NC)
    scf = error.value.scf
    assert scf.held_by == "multipliers"
    assert scf.multipliers_error >= scf.tol # the occupations it reached


def test_held_number_of_conduction_electrons_of_a_periodic_chain():
    """The same on the periodic chain with an onsite J, a metal: the
    number of conduction electrons per cell and the one fermion of the
    moment, counted from the bands of the returned Hamiltonian on the
    k-mesh of the loop, and the derivative of the free energy in the
    number, which is the chemical potential."""
    NK, N = 40, 0.7
    h0 = KondoLatticeHamiltonian(geometry.chain().get_hamiltonian(
            has_spin=True))
    def run(n):
        return h0.get_mean_field_hamiltonian(J=3.0, T=T, nk=NK, tol=1e-8,
                mf=(1.0, 0.0), conduction_electrons=n,
                return_total_energy=True)
    h, free = run(N)
    hk = h.get_hk_gen()
    orbital = 0.0
    ks = h.geometry.get_kmesh(nk=NK)
    for k in ks: # the bands are measured from the chemical potential
        es, ws = np.linalg.eigh(np.asarray(algebra.todense(hk(k))))
        orbital = orbital + (np.abs(ws)**2)@(1./(1. + np.exp(es/T)))
    site = (orbital[0::2] + orbital[1::2])/len(ks) # conduction, then f
    assert abs(site[0] - N) < 1e-7
    assert abs(site[1] - 1.0) < 1e-7
    assert np.max(np.abs(h.hybridization)) > 1.0 # the hybridized state
    d = 0.01
    dfree = (run(N + d)[1] - run(N - d)[1])/(2*d)
    assert abs(dfree - h.fermi) < 1e-4, (dfree, h.fermi)
