"""The Fermi search and the density matrix of one triangle mean-field
iteration share their mesh (dmtk.simplexdm._last_search). The loop finds
the Fermi level of h and asks for the density matrix of h shifted by it,
which has the same eigenvectors and the band energies shifted by a
constant. A search that keeps its mesh hands its band energies, its
eigenvectors and its simplices to the next density matrix, which is the
same to rounding as one computed from scratch, and only for a Hamiltonian
that is the searched one plus a constant times the identity, on the same
mesh. The record is taken by the next density matrix in any case, so
nothing is held past one iteration."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.dmtk import simplexdm
from pyqula.htk import eigenvectors

NK = 24
FILLING = 0.3


def _metal(t2=0.2):
    """a two-band metal with first and second neighbors"""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False, tij=[1., t2])
    h.add_sublattice_imbalance(0.3)
    return h


def _ds(h):
    return [(0, 0, 0)]+[tuple(d) for d in h.get_dict() if tuple(d) != (0, 0, 0)]


def _fresh(h, T):
    """the density matrix with no record of a search"""
    simplexdm._last_search = None
    return simplexdm.get_dm(h, _ds(h), nk=NK, T=T, counted=True)


def _close(a, b, tol=1e-12):
    return max(np.max(np.abs(a[d]-b[d])) for d in a) <= tol


@pytest.mark.parametrize("T", [1e-3])
def test_the_density_matrix_reuses_the_search_of_a_shifted_hamiltonian(T):
    """With the eigenvectors kept the density matrix needs no
    diagonalization, where a fresh call needs one pass, and it is the
    density matrix of a fresh call"""
    h = _metal()
    mu = simplexdm.get_fermi4filling(h, FILLING, nk=NK, T=T, keep_mesh=True)
    assert simplexdm._last_search is not None
    h.shift_fermi(-mu)
    dm, ndiag = simplexdm.get_dm(h, _ds(h), nk=NK, T=T, counted=True)
    assert simplexdm._last_search is None # taken
    ref, nref = _fresh(h, T)
    assert ndiag == 0
    assert nref == NK**2
    assert _close(dm, ref)
    # and the charge is the requested one
    assert abs(np.trace(dm[(0, 0, 0)]).real-FILLING*2) < 1e-11


def test_another_hamiltonian_or_mesh_starts_from_scratch():
    h = _metal()
    simplexdm.get_fermi4filling(h, FILLING, nk=NK, keep_mesh=True)
    other = h.copy()
    other.add_sublattice_imbalance(0.1) # not a constant shift
    dm, ndiag = simplexdm.get_dm(other, _ds(other), nk=NK, counted=True)
    assert ndiag == NK**2 and simplexdm._last_search is None
    assert _close(dm, _fresh(other, 0.)[0], tol=0.)
    # nor is a change of the hoppings alone, with the same onsite matrix
    simplexdm.get_fermi4filling(h, FILLING, nk=NK, keep_mesh=True)
    hop = _metal(t2=0.25)
    assert np.array_equal(hop.intra, h.intra)
    dm, ndiag = simplexdm.get_dm(hop, _ds(hop), nk=NK, counted=True)
    assert ndiag == NK**2 and simplexdm._last_search is None
    assert _close(dm, _fresh(hop, 0.)[0], tol=0.)
    simplexdm.get_fermi4filling(h, FILLING, nk=NK, keep_mesh=True)
    dm, ndiag = simplexdm.get_dm(h, _ds(h), nk=NK+2, counted=True)
    assert ndiag == (NK+2)**2 and simplexdm._last_search is None
    # a search that is not asked to keep its mesh keeps nothing
    simplexdm.get_fermi4filling(h, FILLING, nk=NK)
    assert simplexdm._last_search is None
