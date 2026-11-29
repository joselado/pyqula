"""Lattice factories that raised with their own defaults or with reasonable
inputs, until 29 November 2026. The record is in
future_development/internal_consistency.md, section "The factories that
raised". Each test checks an invariant of the object built: the number of
sites, the lattice vectors, or the spectrum of its Hamiltonian."""
import numpy as np
import pytest

from pyqula import geometry


def distinct_sites(g):
    """number of distinct positions, to 1e-6"""
    return len(np.unique(np.round(np.array(g.r), 6), axis=0))


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_sierpinski_default_is_the_gasket(n):
    """the default mode is the triangular gasket: 3**n distinct sites, each
    with the two other corners of its smallest triangle at distance one,
    inside a triangle of side 2**n-1"""
    g = geometry.sierpinski(n=n)
    assert g.dimensionality == 0
    assert len(g.r) == 3**n
    assert distinct_sites(g) == 3**n
    r = np.array(g.r)
    d = np.linalg.norm(r[:, None, :] - r[None, :, :], axis=2)
    nn = np.sum(np.abs(d - 1.) < 1e-6, axis=1)
    assert nn.min() >= 2
    assert np.max(d) < 2**n - 1 + 1e-6


def test_sierpinski_default_equals_triangular_mode():
    g0 = geometry.sierpinski(n=3)
    g1 = geometry.sierpinski(n=3, mode="triangular")
    assert np.allclose(g0.r, g1.r)


def test_sierpinski_unknown_mode_names_it():
    with pytest.raises(ValueError, match="'triangle'"):
        geometry.sierpinski(mode="triangle")
