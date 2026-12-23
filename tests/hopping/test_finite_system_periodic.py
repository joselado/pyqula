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


def test_three_dimensional_periodic_is_refused():
    """Rather than silently returning an open cluster."""
    h = geometry.cubic_lattice().get_hamiltonian(has_spin=False)
    with pytest.raises(NotImplementedError):
        h.set_finite_system(n=2, periodic=True)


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
