"""g.get_hamiltonian() picks a sparse storage by itself when the matrix is
larger than limits.densedimension, and an explicit is_sparse wins"""

import numpy as np
import pytest
from scipy.sparse import issparse

from pyqula import geometry, limits


@pytest.fixture
def small_limit(monkeypatch):
    monkeypatch.setattr(limits, "densedimension", 100)


def flake(nsites):
    g = geometry.chain().get_supercell(nsites)
    g.set_finite()
    return g


def test_large_matrix_is_sparse_and_small_is_dense(small_limit):
    assert not issparse(flake(80).get_hamiltonian(has_spin=False).intra)
    assert issparse(flake(120).get_hamiltonian(has_spin=False).intra)
    # spin doubles the dimension, so 60 sites with spin are 120 orbitals
    assert issparse(flake(60).get_hamiltonian(has_spin=True).intra)


def test_explicit_choice_wins(small_limit):
    h = flake(120).get_hamiltonian(has_spin=False, is_sparse=False)
    assert not issparse(h.intra) and not h.is_sparse
    h = flake(20).get_hamiltonian(has_spin=False, is_sparse=True)
    assert issparse(h.intra) and h.is_sparse


def test_sparse_and_dense_are_the_same_matrix(small_limit):
    g = flake(120)
    hs = g.get_hamiltonian(has_spin=True)
    hd = g.get_hamiltonian(has_spin=True, is_sparse=False)
    assert hs.is_sparse
    assert np.allclose(hs.intra.toarray(), np.array(hd.intra))
