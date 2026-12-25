import numpy as np
import pytest

from pyqula.convolution import temperature_convolution


def test_a_narrow_peak_keeps_its_weight():
    """A peak much narrower than the temperature becomes -df/de times its
    area, A/(4T cosh^2((x-x0)/2T)), at every energy, in any order of the
    energies"""
    T, w, x0 = 0.1, 0.01, 0.137
    x = np.linspace(-1., 1., 801)
    y = np.exp(-((x-x0)/w)**2)
    ref = w*np.sqrt(np.pi)/(4*T*np.cosh((x-x0)/(2*T))**2)
    out = temperature_convolution(x, y, temp=T)[1]
    assert np.max(np.abs(out/ref - 1.)) < 5e-3 # O((w/T)^2)
    xd, outd = temperature_convolution(x[::-1], y[::-1], temp=T)
    assert np.array_equal(xd, x[::-1])
    assert np.max(np.abs(outd[::-1] - out)) < 1e-12


def test_a_step_gives_the_fermi_function_in_both_orders():
    """The thermal average of a step is the Fermi function, also at the ends
    of the window, where the curve keeps its last value"""
    T = 0.1
    x = np.linspace(-1., 1., 2001)
    y = (x > 0.)*1.
    for s in (1, -1):
        out = temperature_convolution(x[::s], y[::s], temp=T)[1][::s]
        assert np.max(np.abs(out - 1./(1.+np.exp(-(x-5e-4)/T)))) < 1e-5


def test_a_repeated_energy_is_refused():
    with pytest.raises(ValueError):
        temperature_convolution([0., 1., 1.], [0., 1., 2.], temp=0.1)
