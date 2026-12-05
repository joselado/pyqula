"""KPM always works on a sparse Hamiltonian, built from a sparse copy. These
tests check that the KPM routines leave a dense Hamiltonian of the caller
dense, as it was, and that the KPM DOS of a dense and of a sparse
Hamiltonian agree."""
import numpy as np
from pyqula import geometry, islands, dos


def test_the_kpm_routines_leave_the_hamiltonian_dense():
    h0 = islands.get_geometry(name="honeycomb", n=2, nedges=6, rot=0.).get_hamiltonian()
    assert not h0.is_sparse
    dos.dos0d_kpm(h0, npol=50, write=False)
    dos.dos0d_sites(h0, sites=[0], npol=50, write=False)
    assert not h0.is_sparse
    h1 = geometry.chain().get_supercell(3).get_hamiltonian()
    dos.dos1d_sites(h1, sites=[0], nk=4, npol=50, write=False)
    assert not h1.is_sparse
    h2 = geometry.honeycomb_lattice().get_hamiltonian()
    h2.get_dos(mode="KPM", nk=3, write=False)
    assert not h2.is_sparse


def test_dense_and_sparse_hamiltonians_give_the_same_kpm_dos():
    h = geometry.square_lattice().get_supercell(3).get_hamiltonian()
    h.add_rashba(0.2)
    hs = h.copy()
    hs.turn_sparse()
    es = np.linspace(-2., 2., 9)
    np.random.seed(1)
    (x1, y1) = h.get_dos(mode="KPM", nk=3, energies=es, write=False)
    np.random.seed(1)
    (x2, y2) = hs.get_dos(mode="KPM", nk=3, energies=es, write=False)
    assert np.max(np.abs(y1-y2)) < 1e-10*max(1., np.max(np.abs(y1)))
