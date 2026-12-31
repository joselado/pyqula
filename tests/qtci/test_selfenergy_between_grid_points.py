import numpy as np
import pytest

from pyqula.aaatk.selfenergy_aaa import SelfenergyAAA
from pyqula.qtcitk.selfenergy_qtci import SelfenergyQTCI


@pytest.mark.parametrize("unit", [1., 1e-11])
def test_the_interpolated_selfenergy_follows_the_energy_between_grid_points(
        unit):
    """1/(E+i*delta), the sharpest feature that a broadening delta allows,
    on a grid of step s: a linear interpolation between grid points is at
    most s^2/8*max|f''| = (s/delta)^2/(4*delta) away, in any unit of energy.
    The rational fit has that pole, so it is at its tolerance"""
    delta = 0.05
    f = lambda e: np.array([[1./(e/unit+1j*delta)]])
    window = (1, -0.5*unit, 0.5*unit, delta*unit)
    s = SelfenergyQTCI(f, *window, margin=4, tolerance=1e-8)
    step = 1./(2**s.bits-1)
    es = np.random.default_rng(0).uniform(-0.5, 0.5, 200)*unit
    err = max(abs(s(e)[0, 0]-f(e)[0, 0]) for e in es)
    assert err < 1.1*(step/delta)**2/(4*delta)
    s = SelfenergyAAA(f, *window, tolerance=1e-3)
    assert max(abs(s(e)[0, 0]/f(e)[0, 0]-1.) for e in es) < 1e-3
