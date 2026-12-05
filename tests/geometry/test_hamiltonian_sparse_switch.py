"""g.get_hamiltonian() picks a sparse storage by itself when the matrix is
larger than limits.densedimension, and an explicit is_sparse wins"""

import numpy as np
import pytest

from pyqula import geometry, limits


@pytest.fixture
def small_limit(monkeypatch):
    monkeypatch.setattr(limits, "densedimension", 100)


def flake(nsites):
    g = geometry.chain().get_supercell(nsites)
    g.set_finite()
    return g


def test_sparse_and_dense_are_the_same_matrix(small_limit):
    g = flake(120)
    hs = g.get_hamiltonian(has_spin=True)
    hd = g.get_hamiltonian(has_spin=True, is_sparse=False)
    assert hs.is_sparse
    assert np.allclose(hs.intra.toarray(), np.array(hd.intra))
