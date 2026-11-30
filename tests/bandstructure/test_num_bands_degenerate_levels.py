"""A partial diagonalization returns the levels nearest to the shift, also
when they are degenerate.

ARPACK starts from one vector, and a Krylov space grown from one vector
holds each distinct eigenvalue once in exact arithmetic: the other copies of
a degenerate level come only through rounding, and at a loose tolerance the
solver stopped before they did. get_bands(num_bands=) then returned levels
further from the shift in the place of the missing copies, 0.2 to 1.0 off on
spinful supercells at symmetric k-points, with no error.

The onsite shift of 0.37 puts the shift of the diagonalization (zero
energy) on no level and away from the symmetric point of the spectrum, so
that "the num_bands levels nearest to zero" is defined: without it the
levels at +e and -e tie, and a comparison with a sorted reference fails on a
right answer."""

import numpy as np
import pytest

from pyqula import geometry


def spinful_supercell(lattice, n):
    g = getattr(geometry, lattice)().get_supercell(n)
    h = g.get_hamiltonian(has_spin=True)
    h.add_onsite(0.37)
    return h


def nearest_levels(es, nb, e0=0.):
    es = np.array(es)
    return np.sort(es[np.argsort(np.abs(es - e0))[:nb]])


cases = [("honeycomb_lattice", 9, 12, [0., 0., 0.]),
         ("honeycomb_lattice", 9, 12, [1. / 3., 1. / 3., 0.]),
         ("triangular_lattice", 6, 14, [0., 0., 0.]),
         ("triangular_lattice", 6, 14, [0.5, 0., 0.]),
         ("square_lattice", 8, 12, [0., 0., 0.]),
         ("square_lattice", 8, 12, [0.5, 0., 0.]),
         ("square_lattice", 8, 12, [0.11, 0.23, 0.])]


@pytest.mark.parametrize("lattice,n,nb,k", cases)
def test_num_bands_returns_the_nearest_levels(lattice, n, nb, k):
    h = spinful_supercell(lattice, n)
    (k1, e1) = h.get_bands(kpath=[k], write=False)
    (k2, e2) = h.get_bands(kpath=[k], num_bands=nb, write=False)
    assert len(e2) == nb
    assert np.allclose(np.sort(e2), nearest_levels(e1, nb), atol=1e-8)
