"""The fused Bloch-build-and-diagonalize path.

htk/eigenvectors.py's peigh_bloch/peigvalsh_bloch take a Bloch generator
and a k-mesh instead of a finished stack of matrices. On the CPU they are
hk_matrix_batch followed by the numba kernels, unchanged. Under
pyqula.gpu.set_gpu(True) they hand the hopping matrices to the device and
do the Bloch sum there, so the host never builds the (nk,n,n) stack and
never transfers it -- the numbers must come out the same either way.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.htk import eigenvectors as ev
from pyqula.klist import kmesh
from testutils import gpu_backend


def _system(nsuper=6, spinful=True):
    """At the default size, a Hamiltonian wide enough to clear
    gpu_min_dimension, so that the switch actually dispatches"""
    g = geometry.honeycomb_lattice().supercell(nsuper)
    h = g.get_hamiltonian()
    if spinful: h.turn_spinful()
    return h


def _reference(h, ks):
    """What the call sites used to write out by hand"""
    from pyqula.htk.eigenvectors import hk_matrix_batch
    return hk_matrix_batch(h.get_hk_gen(), ks)


@pytest.mark.parametrize("nsuper", [4])
def test_the_device_eigenvalues_match_the_host_built_ones(nsuper):
    pytest.importorskip("jax")
    h = _system(nsuper=nsuper)
    assert h.intra.shape[0] >= ev.gpu_min_dimension # so it really dispatches
    ks = kmesh(h.dimensionality, nk=6)
    cpu = ev.peigvalsh(_reference(h, ks))
    with gpu_backend():
        got = ev.peigvalsh_bloch(h.get_hk_gen(), ks)
    assert got.shape == cpu.shape and got.dtype == np.float64
    assert np.max(np.abs(got - cpu)) < 1e-10


def test_the_device_eigenvectors_diagonalize_the_host_built_hamiltonian():
    """Eigenvectors are defined only up to a phase, so check that they
    diagonalize the SAME H(k) the host would have built -- which also
    checks that the device's Bloch sum agrees with the numba one"""
    pytest.importorskip("jax")
    h = _system()
    ks = kmesh(h.dimensionality, nk=4)
    hks = _reference(h, ks)
    with gpu_backend():
        es, ws = ev.peigh_bloch(h.get_hk_gen(), ks)
    assert es.dtype == np.float64 and ws.dtype == np.complex128
    residual = np.einsum('kij,kjn->kin', hks, ws) - ws*es[:, None, :]
    assert np.max(np.abs(residual)) < 1e-10
