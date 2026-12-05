import numpy as np
import pytest

from testutils import gpu_backend
from pyqula.kpmtk.kpmnumba import kpm_moments_batch, kpm_moments_A_batch


def _random_hermitian_and_vectors(n, nvec, complex_input, seed):
    rng = np.random.RandomState(seed)
    if complex_input:
        m = rng.random((n, n)) + 1j*rng.random((n, n))
        vs = rng.random((nvec, n)) + 1j*rng.random((nvec, n))
    else:
        m = rng.random((n, n))
        vs = rng.random((nvec, n))
    m = m + np.conjugate(m).T
    m = m/np.max(np.abs(np.linalg.eigvalsh(m)))/1.1  # rescale into (-1,1)
    vs = vs/np.sqrt(np.sum(np.conjugate(vs)*vs, axis=1))[:, None]
    return m, vs


@pytest.mark.parametrize("complex_input", [True])
@pytest.mark.parametrize("kpm_prec,tol", [("double", 1e-8)])
def test_jax_batched_moments_match_numba_cpu_batch(complex_input, kpm_prec, tol):
    """The batched JAX GPU path (kpm_moments_batch_gpu, dispatched via
    jax.lax.map in fixed-size chunks) must agree with the batched numba
    CPU path, for complex input in double precision -- this is
    the GPU-less-machine correctness check for the previously-unfinished
    batched GPU branch of kpm_moments_batch (it used to loop in Python over
    the single-vector GPU kernel instead)."""
    pytest.importorskip("jax")
    m, vs = _random_hermitian_and_vectors(15, 5, complex_input, seed=10)
    mus_cpu = kpm_moments_batch(vs, m, n=20, kpm_prec=kpm_prec)
    with gpu_backend():
        mus_gpu = kpm_moments_batch(vs, m, n=20, kpm_prec=kpm_prec)
    assert np.max(np.abs(mus_cpu - mus_gpu)) < tol


@pytest.mark.parametrize("complex_input", [True])
@pytest.mark.parametrize("kpm_prec,tol", [("double", 1e-8)])
def test_jax_batched_momentsA_match_numba_cpu_batch(complex_input, kpm_prec, tol):
    """Same check as above, for the operator-weighted batched moments
    (kpm_moments_A_batch / kpm_momentsA_batch_gpu), which previously had no
    GPU path at all (the GPU branch raised ValueError)."""
    pytest.importorskip("jax")
    rng = np.random.RandomState(11)
    m, vs = _random_hermitian_and_vectors(15, 5, complex_input, seed=12)
    if complex_input:
        A = rng.random((15, 15)) + 1j*rng.random((15, 15))
    else:
        A = rng.random((15, 15))
    A = A + np.conjugate(A).T
    mus_cpu = kpm_moments_A_batch(vs, m, A, n=20, kpm_prec=kpm_prec)
    with gpu_backend():
        mus_gpu = kpm_moments_A_batch(vs, m, A, n=20, kpm_prec=kpm_prec)
    assert np.max(np.abs(mus_cpu - mus_gpu)) < tol
