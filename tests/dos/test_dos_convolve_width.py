"""dos.convolve broadens a DOS with a Lorentzian of half width delta, in
the units of the energies. It used to broaden with delta/2."""
import numpy as np
import pytest

from pyqula import dos


@pytest.mark.parametrize("delta", [0.2, 0.5])
def test_half_width_of_a_broadened_spike(delta):
    x = np.linspace(-5., 5., 1001)
    y = np.zeros(len(x))
    y[len(x)//2] = 1. # a unit spike at x=0
    yout = dos.convolve(x, y, delta=delta)
    above = x[yout >= np.max(yout)/2.] # inside the half maximum
    hwhm = (np.max(above) - np.min(above))/2.
    dx = x[1] - x[0]
    assert abs(hwhm - delta) < 2*dx
