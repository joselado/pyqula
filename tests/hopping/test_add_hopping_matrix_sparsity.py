"""add_hopping_matrix (and add_kekule through it) built the extra term with
the default sparsity of get_hamiltonian, so on a Hamiltonian forced sparse
below limits.densedimension the merged hoppings mixed sparse and dense
blocks while is_sparse stayed True."""
import numpy as np
import scipy.sparse as sp

from pyqula import geometry
from pyqula import algebra


def test_add_kekule_keeps_the_sparsity_and_the_bands():
    g = geometry.honeycomb_lattice().get_supercell(3)
    hs = g.get_hamiltonian(is_sparse=True)
    hd = g.get_hamiltonian(is_sparse=False)
    for h in [hs,hd]: h.add_kekule(0.1)
    assert hs.is_sparse and not hd.is_sparse
    for m in hs.get_dict().values(): assert sp.issparse(m)
    for m in hd.get_dict().values(): assert not sp.issparse(m)
    for k in [[0.,0.,0.],[0.13,0.31,0.]]:
        es = np.linalg.eigvalsh(np.array(algebra.todense(hs.get_hk_gen()(k))))
        ed = np.linalg.eigvalsh(np.array(algebra.todense(hd.get_hk_gen()(k))))
        assert np.max(np.abs(es-ed)) < 1e-10
