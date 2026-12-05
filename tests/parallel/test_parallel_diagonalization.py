import numpy as np
import numba

from pyqula import algebra
from pyqula.htk.eigenvectors import parallel_diagonalization


def _random_hermitian_batch(n, nh, complex_valued=True):
    mats = []
    for _ in range(nh):
        m = np.random.random((n, n))
        if complex_valued:
            m = m + 1j * np.random.random((n, n))
        m = m + np.conjugate(m).T
        mats.append(m)
    return np.array(mats)


def test_parallel_diagonalization_matches_serial_eigh_complex():
    """The numba-prange batch diagonalization must agree with the
    ordinary (serial) algebra.eigh, matrix by matrix, for complex
    Hermitian input -- the case densitymatrix.full_dm_accumulate uses."""
    mats = _random_hermitian_batch(n=12, nh=6, complex_valued=True)
    es_p, vs_p = parallel_diagonalization(mats)
    for i, m in enumerate(mats):
        es_s, vs_s = algebra.eigh(m)
        order = np.argsort(es_s)
        assert np.max(np.abs(np.sort(es_p[i]) - es_s[order])) < 1e-8
        # eigenvectors can differ by a phase; compare |<v_p|v_s>| == 1
        for j in range(len(order)):
            v_s = vs_s[:, order[j]]
            v_p = vs_p[i][:, np.argsort(es_p[i])[j]]
            overlap = np.abs(np.vdot(v_s, v_p))
            assert abs(overlap - 1.0) < 1e-6
