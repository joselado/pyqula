import numpy as np

from pyqula.qtcitk.selfenergy_qtci import SelfenergyQTCI


def test_the_interpolated_selfenergy_follows_the_energy_between_grid_points():
    """1/(E+i*delta), the sharpest feature that a broadening delta allows,
    on a grid of step s: a linear interpolation between grid points is at
    most s^2/8*max|f''| = (s/delta)^2/(4*delta) away"""
    delta = 0.05
    f = lambda e: np.array([[1./(e+1j*delta)]])
    s = SelfenergyQTCI(f, 1, -0.5, 0.5, delta, margin=4, tolerance=1e-8)
    step = 1./(2**s.bits-1)
    es = np.random.default_rng(0).uniform(-0.5, 0.5, 200)
    err = max(abs(s(e)[0, 0]-f(e)[0, 0]) for e in es)
    assert err < 1.1*(step/delta)**2/(4*delta)
