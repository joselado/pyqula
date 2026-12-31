import numpy as np

from pyqula import geometry, operators


def test_the_two_sublattice_blocks_add_up_to_the_hamiltonian():
    """The first-neighbor hopping from one sublattice to the other squares to
    zero, and with its adjoint it is the whole H(k) at every k"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    (hk, sk) = (h.get_hk_gen(), operators.get_sigma_minus(h))
    for k in ([0., 0., 0.], [0.1, 0.23, 0.]):
        s = np.array(sk(k))
        assert np.allclose(s@s, 0.)
        assert np.allclose(s + np.conjugate(s.T), hk(k))
