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


def test_the_default_kmesh_keeps_the_density_of_kpoints_per_site():
    from pyqula.dos import default_kpm_nk
    assert default_kpm_nk(geometry.honeycomb_lattice().get_hamiltonian()) == 100
    assert default_kpm_nk(geometry.kagome_lattice().get_hamiltonian()) == 100
    h = geometry.honeycomb_lattice().get_supercell(30).get_hamiltonian(has_spin=False)
    assert default_kpm_nk(h) == 5 # ceil(100*sqrt(4/1800))
    h = geometry.chain().get_supercell(100).get_hamiltonian(has_spin=False)
    assert default_kpm_nk(h) == 4 # ceil(100*4/100)


def test_a_supercell_at_the_default_kmesh_gives_the_dos_per_site():
    es = np.linspace(-2.5, 2.5, 26)
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.3)
    np.random.seed(1)
    (x, y0) = h.get_dos(mode="KPM", energies=es, delta=0.05, nk=40, write=False)
    hs = geometry.honeycomb_lattice().get_supercell(6).get_hamiltonian(has_spin=False)
    hs.add_sublattice_imbalance(0.3)
    np.random.seed(2)
    (x, y) = hs.get_dos(mode="KPM", energies=es, delta=0.05, write=False)
    y0 = y0/len(h.geometry.r) ; y = y/len(hs.geometry.r)
    # the stochastic trace of the two leaves a noise of a few percent
    assert np.max(np.abs(y-y0)) < 0.15*np.max(y0)


def test_the_kpm_ldos_routes_scale_their_default_kmesh():
    from pyqula.dos import default_kpm_nk
    h = geometry.honeycomb_lattice().get_supercell(30).get_hamiltonian(has_spin=False)
    assert default_kpm_nk(h, base=10) == 1 # ceil(10*sqrt(4/1800))
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    assert default_kpm_nk(h, base=10) == 10
