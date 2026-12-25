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


@pytest.mark.parametrize("lattice,L,nphi", [("honeycomb_lattice", 6, 1)])
def test_a_flux_that_breaks_the_condition_is_refused(lattice, L, nphi):
    g = getattr(geometry, lattice)().get_supercell(L)
    area = abs(np.cross(g.a1, g.a2)[2])
    for gauge in ("Landau", "symmetric"):
        h = g.get_hamiltonian(has_spin=False)
        with pytest.raises(ValueError, match="not periodic"):
            h.add_peierls(nphi/area, gauge=gauge)


def test_a_hopping_term_goes_before_the_field():
    """A Haldane term added before the field carries its Peierls phase, so
    the spectrum of a flake does not depend on the origin of the gauge.
    Added after the field it would have no phase, and the flux through the
    triangles of its bonds would depend on their position, so it is refused"""
    energies = []
    for dy in (0., 3.):
        g = geometry.honeycomb_lattice().get_supercell(3)
        g.dimensionality = 0
        g.y = g.y + dy
        g.xyz2r()
        h = g.get_hamiltonian(has_spin=False)
        h0 = h.copy()
        h.add_haldane(0.1)
        h.add_peierls(0.03)
        energies.append(np.linalg.eigvalsh(np.array(h.intra)))
        h0.add_peierls(0.03)
        with pytest.raises(ValueError, match="before the field"):
            h0.add_haldane(0.1)
    assert np.max(np.abs(energies[0] - energies[1])) < 1e-10
