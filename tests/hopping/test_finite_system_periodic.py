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
