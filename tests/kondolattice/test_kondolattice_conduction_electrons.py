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
# one hole and a half, a number that needs a level filled in part.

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
