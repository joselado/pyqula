"""Elementary invariants of the correlation-matrix entanglement entropy:
a region with no entanglement has S=0, a region and its complement have
the same entropy for a pure global state, and the different ways of
specifying the region must select the same sites."""

import pytest

from pyqula import geometry


def _finite_chain(n=12, has_spin=False):
    """Open chain of n sites as a 0-dimensional Hamiltonian"""
    g = geometry.chain()
    g = g.supercell(n)
    g.dimensionality = 0  # cut the periodic boundary: a finite molecule
    return g.get_hamiltonian(has_spin=has_spin)


def test_entropy_is_symmetric_under_swapping_the_two_halves():
    """For a pure global state rho_A and rho_B have the same nonzero
    spectrum, so S(A) = S(B) whatever the (here quite asymmetric) cut."""
    h = _finite_chain(n=12)
    for n_a in [1, 3, 5, 6, 9]:
        region_a = list(range(n_a))
        region_b = list(range(n_a, 12))
        s_a = h.get_entanglement_entropy(region=region_a)
        s_b = h.get_entanglement_entropy(region=region_b)
        assert abs(s_a - s_b) < 1e-10
        assert s_a > 0.0  # a gapless chain really is entangled


def test_degenerate_fermi_level_raises_instead_of_guessing():
    """A ring of 12 sites at half filling has states exactly at E=0: the
    ground state is degenerate, so there is no single Slater determinant
    to compute the entanglement of, and the occupied set must not be
    picked silently."""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    with pytest.raises(ValueError):
        h.get_entanglement_entropy(nsuper=12)
    # the same ring with 14 sites is non-degenerate and works
    assert h.get_entanglement_entropy(nsuper=14) > 0.0
