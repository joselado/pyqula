"""Forked pool workers inherit the parent's numpy random state, so every
worker used to draw the *same* random numbers: a stochastic quantity
averaged through pcall did not average independently when cores>1, and the
serial and parallel backends disagreed."""
import numpy as np

from pyqula import parallel


def _random_matrix():
    import scipy.sparse as sp
    rs = np.random.RandomState(1)  # independent of the stream under test
    m = sp.random(200, 200, density=0.02, format="csc", random_state=rs)
    return (m + m.getH())/20.


_M = _random_matrix()


def _kpm_moment(i):
    """A stochastic estimator of a fixed number: KPM's random_trace draws
    random vectors, so repeated calls scatter around the true moment."""
    from pyqula import kpm
    return kpm.random_trace(_M, ntries=4, n=20)[3].real


def test_a_stochastic_estimator_averages_independently():
    """KPM's random_trace is the motivating case: eight independent
    estimates of the same moment, spread over the pool."""
    fun = _kpm_moment
    ref = None
    try:
        for n in (1, 4):
            parallel.set_cores(n)
            np.random.seed(3)
            out = np.array(parallel.pcall(fun, range(8)))
            assert len(set(np.round(out, 12))) == 8, (n, out)
            assert np.std(out) > 1e-6  # genuinely stochastic, not a constant
            if ref is None: ref = out
            assert np.allclose(out, ref)
    finally:
        parallel.set_cores(1)
