import numba
import numpy as np

from pyqula import parallel
from pyqula.htk.eigenvectors import parallel_diagonalization


def test_disabled_results_match_enabled_results():
    """Disabling parallelism must change only how results are computed,
    not the results themselves -- mirrors the existing
    test_parallel_diagonalization_independent_of_thread_count."""
    mats = np.random.random((6, 8, 8)) + 1j * np.random.random((6, 8, 8))
    mats = mats + np.conjugate(np.transpose(mats, (0, 2, 1)))
    default_threads = numba.get_num_threads()
    try:
        parallel.set_enabled(True)
        es_enabled, _ = parallel_diagonalization(mats)
        parallel.set_enabled(False)
        es_disabled, _ = parallel_diagonalization(mats)
    finally:
        parallel.set_enabled(True)
        numba.set_num_threads(default_threads)
    diff = np.abs(np.sort(es_enabled, axis=1) - np.sort(es_disabled, axis=1))
    assert np.max(diff) < 1e-8
