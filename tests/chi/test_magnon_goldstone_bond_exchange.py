import numpy as np

from pyqula.chitk.spinchi import V2U_matrix, V2K_matrix


def test_v2k_matrix_captures_same_spin_component_v2u_matrix_drops():
    """For a matrix built the way scftk.spinspin._build_v encodes
    a direct Sz_i Sz_j bond term (+1/4 same-spin, -1/4 cross-spin), V2K_matrix
    must recover the full bond coefficient, while V2U_matrix (cross-spin
    only) recovers only half of it -- this asymmetry is the root cause fixed
    here (see V2K_matrix's docstring)."""
    N = 2
    b = 2.0  # raw _build_v-style bond amplitude between orbitals 0 and 1
    V = np.zeros((2*N, 2*N), dtype=np.complex128)
    V[0, 2] = b/4.; V[1, 3] = b/4.    # up-up, down-down (orbital 0 <-> 1)
    V[0, 3] = -b/4.; V[1, 2] = -b/4.  # up-down, down-up
    K = V2K_matrix(V)
    U = V2U_matrix(V)
    assert np.isclose(K[0, 1], b)
    assert np.isclose(U[0, 1], -b/2.)  # only half of K, and opposite sign
