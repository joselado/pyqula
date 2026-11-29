"""At finite temperature the dI/dV of a normal junction is its zero
temperature dI/dV convolved with the thermal kernel -df/dE. For a pristine
chain the zero temperature conductance is one inside the band, |E|<2, and
zero outside, so at the band edge the thermal dI/dV is the Fermi function
f(E-2) itself."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import heterostructures
from pyqula.transporttk.fermidirac import fermidirac


TEMP = 0.05


@pytest.mark.parametrize("energy", [1.9, 1.95, 2.05, 2.1])
def test_band_edge_is_a_fermi_function(energy):
    h = geometry.chain().get_hamiltonian(has_spin=False)
    ht = heterostructures.build(h, h)
    ht.delta = 1e-6
    assert np.isclose(ht.didv(energy=1.5), 1.0, rtol=1e-6) # the step
    assert np.isclose(ht.didv(energy=2.5), 0.0, atol=1e-6)
    g = ht.didv(energy=energy, temp=TEMP)
    assert np.isclose(g, fermidirac(energy-2.0, temp=TEMP), atol=1e-5)
