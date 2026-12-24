import numpy as np

from pyqula import kpm


def _random_hermitian_and_operator(n, seed):
    rng = np.random.RandomState(seed)
    m = rng.random((n, n)) + 1j*rng.random((n, n))
    m = m + np.conjugate(m).T
    m = m/np.max(np.abs(np.linalg.eigvalsh(m)))/1.1  # rescale into (-1,1)
    A = rng.random((n, n)) + 1j*rng.random((n, n))
    A = A + np.conjugate(A).T  # Hermitian operator, e.g. a spin projector
    return m, A


def test_full_trace_A_in_chunks_is_the_exact_trace(monkeypatch):
    """full_trace_A sends the site vectors in chunks of at most
    _TRACE_CHUNK entries, so that its memory is linear in the dimension.
    With chunks of 4 vectors for 13 sites (the last chunk holds one), its
    moments are still the exact Tr[T_i(m) A]/nd, here for an operator A
    that is not Hermitian"""
    n = 13
    m, A = _random_hermitian_and_operator(n, seed=8)
    A = A + 0.3j*np.triu(np.ones((n, n)))  # not Hermitian
    npol = 9
    ts = [np.identity(n), m]  # Chebyshev matrices T_i(m)
    for i in range(2, npol): ts.append(2.*m@ts[-1] - ts[-2])
    mus_exact = np.array([np.trace(t@A) for t in ts])/n
    monkeypatch.setattr(kpm, "_TRACE_CHUNK", 4*n)  # 4 vectors per chunk
    mus = kpm.full_trace_A(m, n=npol, A=A)
    assert np.max(np.abs(mus - mus_exact)) < 1e-10


def test_a_single_moment_is_the_expectation_value_of_the_operator():
    """The zeroth moment is <v|A|v>, also when it is the only one asked
    for, for every one of many vectors shared among the threads"""
    m, A = _random_hermitian_and_operator(200, seed=9)
    vs = np.random.RandomState(10).random((64, 200)) + 0j
    mus = kpm.get_moments_A_batch(vs, m, A, n=1)
    exact = np.sum(np.conjugate(vs)*(A@vs.T).T, axis=1)
    assert np.allclose(mus[:, 0], exact, rtol=1e-10)
