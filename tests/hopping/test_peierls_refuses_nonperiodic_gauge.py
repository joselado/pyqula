"""h.add_peierls(B) refuses a field whose gauge is not periodic on the
lattice of the Hamiltonian.

The phase of a bond is 2 pi B y Delta x in the Landau gauge. The Bloch sum
repeats the bonds of one cell in every cell, so the field is the one asked
for only when translating a bond by a lattice vector a changes its phase by
a whole number of flux quanta, B a_y Delta x. When it does not, H(k) is not
Hermitian, or it has the wrong flux at the boundary of the cell (the square
lattice, whose bonds that cross the a2 boundary are vertical)."""
import numpy as np
import pytest

from pyqula import geometry


def _hk(h, k):
    m = h.get_hk_gen()(k)
    return m.toarray() if hasattr(m, "toarray") else np.asarray(m)


@pytest.mark.parametrize("lattice,L,nphi", [
    ("square_lattice", 12, 2), ("square_lattice", 12, 6),
    ("honeycomb_lattice", 6, 1), ("honeycomb_lattice", 6, 18)])
def test_a_flux_that_breaks_the_condition_is_refused(lattice, L, nphi):
    g = getattr(geometry, lattice)().get_supercell(L)
    area = abs(np.cross(g.a1, g.a2)[2])
    for gauge in ("Landau", "symmetric"):
        h = g.get_hamiltonian(has_spin=False)
        with pytest.raises(ValueError, match="not periodic"):
            h.add_peierls(nphi/area, gauge=gauge)


@pytest.mark.parametrize("lattice,L,nphi", [
    ("square_lattice", 12, 12), ("square_lattice", 12, 24),
    ("honeycomb_lattice", 6, 36), ("honeycomb_lattice", 6, 72)])
def test_a_flux_that_meets_the_condition_gives_a_hermitian_hk(lattice, L, nphi):
    """the condition: a total flux multiple of L on the L x L square
    supercell, and of 6L on the L x L honeycomb one"""
    g = getattr(geometry, lattice)().get_supercell(L)
    area = abs(np.cross(g.a1, g.a2)[2])
    h = g.get_hamiltonian(has_spin=False)
    h.add_peierls(nphi/area)
    hk = _hk(h, [0.13, 0.37, 0.])
    assert np.max(np.abs(hk - hk.conj().T)) < 1e-12


def test_any_field_is_accepted_on_a_ribbon_and_an_island():
    """a ribbon along x has a1_y = 0, and an island has no lattice vector"""
    for g in (geometry.honeycomb_zigzag_ribbon(10),
              geometry.square_ribbon(8)):
        h = g.get_hamiltonian(has_spin=False)
        h.add_peierls(0.0371)
        hk = _hk(h, [0.21, 0., 0.])
        assert np.max(np.abs(hk - hk.conj().T)) < 1e-12
    g = geometry.honeycomb_lattice().get_supercell(3)
    g.set_finite()
    h = g.get_hamiltonian(has_spin=False)
    h.add_peierls(0.0371)
    assert np.max(np.abs(h.intra - np.conj(h.intra).T)) < 1e-12


def test_an_inplane_field_on_a_flat_lattice_is_accepted():
    """an in-plane field gives a phase proportional to z, which a lattice
    vector in the plane does not change"""
    g = geometry.honeycomb_lattice().get_supercell(2)
    h = g.get_hamiltonian(has_spin=False)
    h.add_inplane_bfield(b=0.13, phi=0.2)
