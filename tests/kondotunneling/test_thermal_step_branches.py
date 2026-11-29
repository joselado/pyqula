"""The two series branches of kondotk.thermal.theta against its closed form.

theta(x) = 1/2 + (sinh x - x)/(2 (cosh x - 1)) is evaluated by a Taylor
series near zero and by an exponential tail far from it. The tail was
1 - (x+1) e^{-x}, 5% off on the negative side where the asymptotic form is
1 - (x-1) e^{-x}, and the cubic coefficient of the series was 1/360
instead of 1/180.

The references are cancellation-free rewritings of the same closed form,
so that a float64 comparison can tell the branches apart:

    theta(-a) = (a - 1 + e^{-a}) e^{-a} / (1 - e^{-a})^2      (a > 0)
    theta(x)  = 1/2 + (sinh x - x) / (4 sinh^2(x/2))

with sinh x - x summed as its power series.
"""
import math

import numpy as np

from pyqula.kondotk.thermal import theta


def test_tail_has_full_relative_precision_far_below_zero():
    a = np.array([40.001, 45., 60., 100., 300.])
    ref = (a - 1 + np.exp(-a))*np.exp(-a)/(1 - np.exp(-a))**2
    assert np.max(np.abs(theta(-a)/ref - 1.)) < 1e-12
    assert np.all(theta(-a) + theta(a) == 1.)


def test_series_near_zero_matches_the_closed_form():
    x = np.array([-9.9e-5, -5e-5, -1e-6, 1e-6, 5e-5, 9.9e-5])
    sinh_minus_x = sum(x**(2*k + 1)/math.factorial(2*k + 1)
                       for k in range(1, 6))
    ref = 0.5 + sinh_minus_x/(4*np.sinh(x/2)**2)
    assert np.max(np.abs(theta(x) - ref)) < 3e-16


def test_closed_form_keeps_full_precision_just_above_the_series():
    """Between 1e-4 and 1 the closed form lost 1e-12 to the cancellation in
    sinh x - x; the step is now within rounding of the series reference
    there, and continuous at |x| = 1 where the closed form takes over."""
    x = np.concatenate([np.geomspace(1e-4, 1., 400), -np.geomspace(1e-4, 1., 400)])
    sinh_minus_x = sum(x**(2*k + 1)/math.factorial(2*k + 1)
                       for k in range(1, 14))
    ref = 0.5 + sinh_minus_x/(4*np.sinh(x/2)**2)
    assert np.max(np.abs(theta(x) - ref)) < 3e-16
    # the slope at x = 1 is about 0.15, so no jump at the switch
    eps = 1e-12
    jump = theta(np.array([1. + eps]))[0] - theta(np.array([1.]))[0]
    assert 0. <= jump < 0.2*eps
    assert np.all(np.diff(theta(np.geomspace(1e-5, 40., 5000))) >= 0)
