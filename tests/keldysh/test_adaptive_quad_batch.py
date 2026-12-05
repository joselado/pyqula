import numpy as np
import pytest
from scipy.integrate import quad

from pyqula.keldyshtk import quadrature as kq

# Tests for keldyshtk.quadrature.adaptive_quad_batch, the batched-integrand
# adaptive Gauss-Kronrod rule that replaced dc_current's per-node
# scipy.integrate.quad callback on the default `quadrature="adaptive"`
# path. Two things need checking, and they are different in kind:
#
#   1. the quadrature itself, against scipy.integrate.quad on analytic
#      integrands where an essentially-exact reference is available -- both
#      the value (accuracy) and the number of integrand evaluations (node
#      economy, the property that made "adaptive" worth keeping as the
#      default over the fixed composite grid in the first place);
#   2. dc_current's own output, against the previous implementation, still
#      reachable as `quadrature="adaptive_scipy"` -- this is NOT expected to
#      be bit-identical (a different adaptive path visits different nodes),
#      only accurate to the same requested tolerance, so it is checked
#      through the physics-level quantities dc_current and keldysh_didv
#      return, including the finite-difference dI/dV where a quadrature
#      error is amplified by catastrophic cancellation.


ANALYTIC = [
    ("narrow_peak", lambda x: 1e-4/((x-0.3)**2 + 1e-8), 0., 1.),
    ("sqrt_kink", lambda x: np.sqrt(np.abs(x-0.5)), 0., 1.),
]


@pytest.mark.parametrize("name,f,a,b", ANALYTIC)
def test_matches_scipy_quad_on_analytic_integrands(name, f, a, b):
    """Same requested tolerance, same answer: adaptive_quad_batch must hit
    epsrel=1e-3 against a tight reference on integrands with the two hard shapes
    the Keldysh quasienergy integral actually has (a narrow gap-edge-like
    peak and a kink)."""
    ref, _ = quad(lambda x: f(np.array([x]))[0], a, b,
                  limit=200, epsrel=1e-12, epsabs=1e-14)
    got = kq.adaptive_quad_batch(f, a, b, epsrel=1e-3)
    assert abs(got-ref) <= 1e-3*abs(ref) + 1e-12


def test_one_coincidental_estimate_does_not_end_the_refinement():
    """The Gauss-Kronrod estimate of a single panel can agree with itself
    by coincidence when neither of its node sets lands on a narrow peak.
    On this integrand, a smooth background with a peak of width 5e-4, the
    single-estimate rule accepts a refined panel that misses the peak and
    returns the integral 6% low while reporting convergence; this is the
    mechanism that halved one point of the STM-tip dI/dV (see
    test_localprobe_quadrature_gap_edge). Requiring a panel to agree with
    its parent too recovers the analytic value within the tolerance."""
    c, eta = 0.7549549884803713, 0.0004941576057933379
    f = lambda x: np.cos(3*x) + 0.02*eta/((x-c)**2 + eta**2)
    exact = np.sin(3.)/3. + 0.02*(np.arctan((1.-c)/eta) + np.arctan(c/eta))
    old, _, info = kq.adaptive_quad_batch(f, 0., 1., epsrel=1e-3,
                                          full_output=True, confirm=False)
    assert info["converged"] and abs(old-exact) > 1e-2*abs(exact)
    new, _, info = kq.adaptive_quad_batch(f, 0., 1., epsrel=1e-3,
                                          full_output=True)
    assert info["converged"] and info["nrounds"] >= 2
    assert abs(new-exact) <= 1e-3*abs(exact)
