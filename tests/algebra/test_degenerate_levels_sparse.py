"""The sparse diagonalizations near a shift return whole sets of the levels
asked for, also when the levels are degenerate.

The two selections pyqula uses: the states nearest to a shift on both
sides (algebra.smalleig, behind the waves, the DOS, the gap and the Fermi
surface), and the states just below it (the occupied states of the sparse
topology routines). An occupied manifold with a copy missing gives a wrong
invariant. The matrices are those of
tests/bandstructure/test_num_bands_degenerate_levels.py: spinful supercells
with an onsite shift of 0.37, so that the shift is on no level."""

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from pyqula import geometry, algebra
from pyqula.topologytk import occstates


def spinful_hk(lattice, n, k):
    g = getattr(geometry, lattice)().get_supercell(n)
    h = g.get_hamiltonian(has_spin=True)
    h.add_onsite(0.37)
    return h.get_hk_gen(), np.asarray(algebra.todense(h.get_hk_gen()(k)))


cases = [("honeycomb_lattice", 9, 12, [0., 0., 0.]),
         ("triangular_lattice", 6, 14, [0., 0., 0.]),
         ("square_lattice", 8, 12, [0.5, 0., 0.]),
         ("square_lattice", 8, 12, [0.11, 0.23, 0.])]


@pytest.mark.parametrize("lattice,n,nb,k", cases)
def test_smalleig_returns_the_nearest_levels(lattice, n, nb, k):
    hkgen, m = spinful_hk(lattice, n, k)
    es = np.linalg.eigvalsh(m)
    ref = np.sort(es[np.argsort(np.abs(es))[:nb]])
    e = algebra.smalleig(csc_matrix(m), numw=nb)
    assert np.allclose(np.sort(e), ref, atol=1e-8)
    e, v = algebra.smalleig(csc_matrix(m), numw=nb, evecs=True)
    assert np.allclose(np.sort(e), ref, atol=1e-8)
    assert np.allclose(v @ np.conjugate(v.T), np.identity(nb), atol=1e-8)


@pytest.mark.parametrize("lattice,n,nb,k", cases)
def test_occupied_states_are_the_states_just_below_zero(lattice, n, nb, k):
    """occupied_states with max_waves asks for the max_waves states just
    below zero energy and keeps those below zero"""
    hkgen, m = spinful_hk(lattice, n, k)
    es = np.linalg.eigvalsh(m)
    ref = np.sort(es[es < 0.])[::-1][:nb]  # the nb highest occupied levels
    wfs = occstates.occupied_states(hkgen, k, max_waves=nb)
    assert wfs.shape == (nb, m.shape[0])
    v = np.conjugate(wfs)  # the rows are the bra vectors <v|
    e = np.sort(np.real(np.einsum("ij,jk,ik->i", np.conjugate(v), m, v)))
    assert np.allclose(e[::-1], ref, atol=1e-8)
