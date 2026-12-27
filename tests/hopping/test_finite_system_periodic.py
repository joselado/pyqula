import numpy as np
import pytest

from pyqula import geometry


def _spectrum(h):
    m = h.intra
    if hasattr(m, "todense"):
        m = m.todense()
    return np.sort(np.linalg.eigvalsh(np.array(m)))


def test_periodic_ring_has_the_exact_ring_spectrum():
    """set_finite_system zeroed h.dimensionality two lines before the
    `if periodic:` block tested it, so both branches were false by
    construction and periodic=True silently returned an open cluster.
    A 6-site ring of unit hoppings has eigenvalues 2cos(2 pi n/6)."""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    ring = h.set_finite_system(n=6, periodic=True)
    exact = np.sort(2. * np.cos(2. * np.pi * np.arange(6) / 6.))
    assert np.max(np.abs(_spectrum(ring) - exact)) < 1e-8


@pytest.mark.parametrize("lattice,n,tij", [
    ("diamond_lattice", (2, 3, 2), None),
    ("cubic_lattice", 2, [1., 0.3]),
    ("chain", 3, [1., 0.3, 0.2, 0.1])])
def test_periodic_cluster_has_the_bands_of_the_k_mesh(lattice, n, tij):
    """The cluster of n1 x n2 x n3 cells closed on itself has the energies of
    the crystal at the k-points (i1/n1, i2/n2, i3/n3), in 3D and also when a
    hopping goes around the cluster. Rashba and a tilted field make the
    hoppings complex and mix the spins"""
    g = getattr(geometry, lattice)()
    h = g.get_hamiltonian(tij=tij)
    h.add_rashba(0.3)
    h.add_zeeman([0.1, 0.2, 0.3])
    hk = h.get_hk_gen()
    ns = [n]*g.dimensionality if np.ndim(n) == 0 else list(n)
    ns = ns + [1]*(3 - len(ns))
    exact = np.concatenate([np.linalg.eigvalsh(np.array(hk(
        np.array(i)/np.array(ns)))) for i in np.ndindex(*ns)])
    e = _spectrum(h.set_finite_system(n=n, periodic=True))
    assert np.max(np.abs(e - np.sort(exact))) < 1e-10


def test_a_cluster_of_a_3d_lattice_has_no_hopping_left():
    """The cluster of 2x2x2 sites of the cubic lattice is a finite system:
    the sum of three open dimers, with no cells to hop to, also after a
    change of basis of the matrices"""
    h = geometry.cubic_lattice().get_hamiltonian(has_spin=False)
    h = h.set_finite_system(n=2)
    h.turn_spinful()
    assert list(h.get_dict()) == [(0, 0, 0)]
    e = np.linalg.eigvalsh(h.get_dense().intra)
    exact = [a + b + c for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    assert np.max(np.abs(e - np.sort(np.repeat(exact, 2)))) < 1e-10


def test_an_open_cluster_shorter_than_the_hopping():
    """Two sites of a chain with hoppings up to the third neighbor keep the
    first one only"""
    h = geometry.chain().get_hamiltonian(tij=[1., 0.3, 0.2], has_spin=False)
    e = _spectrum(h.set_finite_system(n=2))
    assert np.max(np.abs(e - [-1., 1.])) < 1e-10


def test_a_geometry_does_not_close_on_itself():
    """A geometry has no bonds, so set_finite(periodic=True) would give the
    open cluster: it is refused"""
    g = geometry.square_lattice().get_supercell(4)
    with pytest.raises(NotImplementedError):
        g.set_finite(periodic=True)
