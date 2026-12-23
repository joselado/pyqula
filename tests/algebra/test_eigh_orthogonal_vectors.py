import numpy as np

from pyqula import algebra, geometry


def test_filling_every_state_puts_one_electron_in_each_orbital():
    """The eigenvectors of a level with many copies are orthogonal, so with
    every state occupied each orbital holds exactly one electron. The folded
    honeycomb bands at Gamma have levels with many copies, where the default
    LAPACK driver of scipy can return one state twice and miss another"""
    h = geometry.honeycomb_lattice().get_supercell(16).get_hamiltonian(
            has_spin=True,is_sparse=False)
    m = np.array(h.get_hk_gen()([0.,0.,0.]))
    es,vs = algebra.eigh(m)
    assert np.max(np.abs(vs@np.conj(vs.T)-np.eye(len(es)))) < 1e-10
    assert np.max(np.abs(m@vs-vs*es)) < 1e-10
