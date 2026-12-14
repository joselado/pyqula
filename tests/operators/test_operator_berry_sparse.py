"""The spin Berry curvature operator gives the same values on a sparse
Hamiltonian, every supercell included, as on the dense one: the sparse
route applies sz to B w, whose real expectation value is the one of the
Hermitian part (sz B + B sz)/2 of the dense route (it raised TypeError).
An in-plane exchange breaks the conservation of sz, so the operator does
not commute with B."""
import numpy as np

from pyqula import geometry


def test_sparse_and_dense_spin_berry_agree():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.1)
    h.add_exchange([0.05, 0., 0.])
    hs = h.copy()
    hs.turn_sparse()
    k = [[0.3, 0.3, 0.]]
    d = h.get_bands(kpath=k, operator="szberry", write=False)[2]
    s = hs.get_bands(kpath=k, operator="szberry", write=False)[2]
    assert np.max(np.abs(d)) > 1. # a real signal
    assert np.max(np.abs(np.sort(d) - np.sort(s))) < 1e-8
