import numpy as np

from pyqula import geometry
from pyqula.htk.eigenvectors import hk_matrix_batch
from pyqula.densitymatrix import full_dm_accumulate


def _dense_and_sparse():
    """A small Hamiltonian and a sparse copy of it, both built the same
    way -- used to check the numba-prange batching in htk/eigenvectors.py,
    bandstructure.py, fermisurfacetk/singlefs.py, ldos.py, spectrum.py,
    filling.py, fermisurface.py, and densitymatrix.py all go through
    hk_matrix_batch (which densifies each k-point matrix via
    algebra.todense before stacking), so a sparse Hamiltonian never
    reaches numba's dense eigh as a scipy sparse matrix -- previously a
    TypeError: must be real number, not csc_matrix."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    h.add_zeeman([0., 0., 0.3])
    hs = h.copy()
    hs.turn_sparse()
    return h, hs


def test_get_bands_default_path_does_not_crash_on_sparse():
    h, hs = _dense_and_sparse()
    _, e_dense = h.get_bands(nk=4, write=False)
    _, e_sparse = hs.get_bands(nk=4, write=False)
    assert np.allclose(np.sort(e_dense), np.sort(e_sparse))


def test_full_dm_accumulate_does_not_crash_on_sparse():
    h, hs = _dense_and_sparse()
    dm_dense = full_dm_accumulate(h, nk=4)
    dm_sparse = full_dm_accumulate(hs, nk=4)
    assert np.allclose(dm_dense, dm_sparse)
