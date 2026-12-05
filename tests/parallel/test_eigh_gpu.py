"""The GPU path of the batched dense diagonalization.

htk/eigenvectors.py's peigh/peigvalsh dispatch to htk/eigenvectorsjax.py
under pyqula.gpu.set_gpu(True), and must return exactly what the numba
kernels return: float64 eigenvalues, complex128 eigenvectors, same shapes.
"""
import numpy as np
import pytest

from pyqula.htk import eigenvectors as ev
from testutils import gpu_backend


def _hermitian_batch(nb, n, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((nb, n, n)) + 1j*rng.standard_normal((nb, n, n))
    return (a + np.conj(np.transpose(a, (0, 2, 1))))/2


@pytest.mark.parametrize("nb,n", [(4, 40)])
def test_the_device_eigenvalues_match_the_numba_ones(nb, n):
    pytest.importorskip("jax")
    hks = _hermitian_batch(nb, n)
    cpu = ev.peigvalsh(hks)
    with gpu_backend():
        got = ev.peigvalsh(hks)
    assert got.shape == cpu.shape and got.dtype == np.float64
    assert np.max(np.abs(np.sort(got, axis=1) - np.sort(cpu, axis=1))) < 1e-10


def test_the_device_eigenvectors_diagonalize_the_input():
    """Eigenvectors are only defined up to a phase (and up to a rotation
    within a degenerate subspace), so check the eigenvalue equation rather
    than the vectors themselves"""
    pytest.importorskip("jax")
    hks = _hermitian_batch(3, 48)
    with gpu_backend():
        es, ws = ev.peigh(hks)
    assert es.dtype == np.float64 and ws.dtype == np.complex128
    residual = np.einsum('kij,kjn->kin', hks, ws) - ws*es[:, None, :]
    assert np.max(np.abs(residual)) < 1e-10
