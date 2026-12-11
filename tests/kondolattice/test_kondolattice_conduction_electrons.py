import numpy as np
import pytest

from pyqula import algebra, geometry
from pyqula.kondolattice import KondoLatticeHamiltonian

# conduction_electrons= holds the number of conduction electrons of the
# Kondo lattice mean field, and the loop finds the chemical potential:
# for the fields of each iteration, the level lam of every moment and mu
# are the ones at which every moment holds one fermion and the system
# holds the number. This is how a finite system is doped by a number of
# electrons, where the chemical potential of filling= is pinned at the
# flat f level. The case here is the open p-wave Kondo chain of
# tests/kondolattice/test_kondolattice_form_factor.py with six sites and
# one hole and a half, a number that needs a level filled in part, the
# same chain at half filling with the chemical potential in a gap, and
# the periodic chain, a metal.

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


def test_chemical_potential_inside_a_gap_does_not_depend_on_the_seed(chain):
    """Six electrons on the open chain of six sites with an onsite J put
    the chemical potential inside a gap of the levels, where the count
    changes only by the tails exp(-gap/T) of the Fermi function and is
    held to tol in a whole window. The chemical potential is the exact one
    at T, where the tails of the particles above and of the holes below
    balance, so it is the same from any seed of lam, and for this chain,
    which is particle-hole symmetric at half filling, it is the middle of
    the gap, zero."""
    mus = [chain.get_mean_field_hamiltonian(J=3.0, T=5e-3, tol=1e-8,
            mf=(1.0, lam), conduction_electrons=NSITES).fermi
            for lam in (0.0, 1.0)]
    assert abs(mus[0] - mus[1]) < 1e-8, mus
    assert abs(mus[1]) < 1e-8, mus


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
