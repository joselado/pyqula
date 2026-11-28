"""add_peierls keeps the storage of the Hamiltonian it modifies.

The phase used to come back as a dense numpy.matrix on every matrix, so a
Hamiltonian built with is_sparse=True was dense after the field while
h.is_sparse stayed True, and a KPM calculation in a field could not reach
the sizes it is meant for. The phase itself does not depend on the storage,
so the sparse and the dense Hamiltonian in the same field have the same
Bloch Hamiltonian.
"""
import numpy as np
from scipy.sparse import issparse
from pyqula import geometry


def _ribbon(is_sparse, has_spin=False):
    g = geometry.honeycomb_zigzag_ribbon(6)
    h = g.get_hamiltonian(has_spin=has_spin, is_sparse=is_sparse)
    h.add_peierls(0.05)
    return h


def _matrices(h):
    return [h.intra] + [t.m for t in h.hopping]


def test_a_sparse_hamiltonian_stays_sparse():
    h = _ribbon(is_sparse=True)
    assert h.is_sparse
    assert all(issparse(m) for m in _matrices(h))


def test_a_dense_hamiltonian_stays_an_array():
    h = _ribbon(is_sparse=False)
    assert all(type(m) is np.ndarray for m in _matrices(h))


def test_sparse_and_dense_give_the_same_bloch_hamiltonian():
    for has_spin in [False, True]:
        hs = _ribbon(is_sparse=True, has_spin=has_spin)
        hd = _ribbon(is_sparse=False, has_spin=has_spin)
        fs, fd = hs.get_hk_gen(), hd.get_hk_gen()
        for k in [0.0, 0.13, 0.5]:
            ms, md = fs([k, 0., 0.]), fd([k, 0., 0.])
            ms = ms.toarray() if issparse(ms) else np.asarray(ms)
            assert np.max(np.abs(ms - np.asarray(md))) < 1e-14
