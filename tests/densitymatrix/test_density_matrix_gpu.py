"""The GPU path of the full density matrix.

Under pyqula.gpu.set_gpu(True), densitymatrix.full_dm_accumulate hands the
whole calculation to dmtk/fulldmjax.py -- Bloch sum, diagonalization,
occupations and the k-sum all on the device -- instead of bringing every
k-point's eigenvectors back to the host to contract them there. It must
return exactly what the numba route returns.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.densitymatrix import full_dm_accumulate
from pyqula.htk import eigenvectors as ev
from testutils import gpu_backend

DIRECTIONS = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]


def _system(nsuper=4):
    """Wide enough to clear gpu_min_dimension, so the switch dispatches"""
    h = geometry.honeycomb_lattice().supercell(nsuper).get_hamiltonian()
    h.turn_spinful()
    h.add_exchange([0., 0., 0.2]) # a non-trivial spin structure to reproduce
    assert h.intra.shape[0] >= ev.gpu_min_dimension
    return h


def test_the_per_direction_density_matrices_match_the_numba_ones():
    """The directed density matrices carry the Bloch phase of the hopping
    direction, which uses all three components of k while the Bloch sum
    itself uses only the periodic ones -- a split the device path has to
    make the same way"""
    pytest.importorskip("jax")
    h = _system()
    cpu = full_dm_accumulate(h, nk=6, fermi=0.1, delta=1e-3, ds=DIRECTIONS)
    with gpu_backend():
        got = full_dm_accumulate(h, nk=6, fermi=0.1, delta=1e-3, ds=DIRECTIONS)
    assert set(got) == set(cpu) # same dictionary keys
    for d in cpu:
        assert np.max(np.abs(got[d] - cpu[d])) < 1e-12*np.max(np.abs(cpu[d]))
