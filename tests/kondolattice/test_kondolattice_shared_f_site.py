import numpy as np

from pyqula import geometry
from pyqula.kondolattice import KondoLatticeHamiltonian
from pyqula.scftk.kondolattice import kondo_lattice_mean_field

# A moment coupled to the two neighbors of its site can be written in two
# ways: one Kondo pair (c_m, f_m) per moment with a coupling J(rc, rm) on
# the two neighbors of rm, or two pairs (c_{m+1}, f_m) and (c_{m-1}, f_m)
# that share the f site, with a coupling only at rc = rm of each pair. The
# bonds and their fields are the same, and the moment is one in both, so
# the state is the same. With a held number of electrons this checks that
# the constraint, lam and the f fermions are counted once per moment: per
# pair, the second way would hold twice the f fermions, an extra electron
# per moment in the conduction band.

JP = 1.5 # J' in units of the hopping
T = 2e-2
N = 6 # moments on the ring
NC = 4.5 # conduction electrons, away from half filling


def ring():
    """A ring of N conduction sites at distance 1, each with its f site"""
    g = geometry.chain().get_supercell(N)
    g.dimensionality = 0
    phi = 2*np.pi*np.arange(N)/N
    g.r = np.array([np.cos(phi), np.sin(phi), 0*phi]).T/(2*np.sin(np.pi/N))
    g.r2xyz()
    return KondoLatticeHamiltonian(g.get_hamiltonian(has_spin=True))


def test_moment_shared_by_two_pairs_is_one_moment():
    h0 = ring()
    def neighbors(rc, rm): # J' on the two neighbors of the moment
        return JP if abs(np.linalg.norm(rc - rm) - 1.0) < 1e-6 else 0.0
    def onsite(rc, rm): # J' on the conduction site of the pair
        return JP if np.linalg.norm(rc - rm) < 1e-6 else 0.0
    one = [(m, N + m) for m in range(N)]
    two = [p for m in range(N)
           for p in (((m + 1) % N, N + m), ((m - 1) % N, N + m))]
    kw = dict(T=T, mf=(1.0, 0.0), tol=1e-8, conduction_electrons=NC)
    a = kondo_lattice_mean_field(h0, one, J=neighbors, **kw)
    b = kondo_lattice_mean_field(h0, two, J=onsite, **kw)
    assert a.converged and b.converged
    assert len(a.kondo_bonds) == len(b.kondo_bonds) == 2*N
    assert abs(a.hamiltonian.fermi - b.hamiltonian.fermi) < 1e-8
    assert abs(a.total_energy - b.total_energy) < 1e-8
    assert np.max(np.abs(np.sort(np.abs(a.hybridization))
                         - np.sort(np.abs(b.hybridization)))) < 1e-7
    assert np.min(np.abs(a.hybridization)) > 0.1 # the hybridized state
    assert b.local_occupation.shape == b.constraint_lambda.shape == (N,)
    assert np.max(np.abs(b.local_occupation - 1.0)) < 1e-7
    assert np.max(np.abs(a.local_occupation - b.local_occupation)) < 1e-7
    assert abs(b.conduction_electrons - NC) < 1e-7
