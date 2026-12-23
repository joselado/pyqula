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


@pytest.mark.parametrize("energy", [1.95])
def test_band_edge_is_a_fermi_function(energy):
    h = geometry.chain().get_hamiltonian(has_spin=False)
    ht = heterostructures.build(h, h)
    ht.delta = 1e-6
    assert np.isclose(ht.didv(energy=1.5), 1.0, rtol=1e-6) # the step
    assert np.isclose(ht.didv(energy=2.5), 0.0, atol=1e-6)
    g = ht.didv(energy=energy, temp=TEMP)
    assert np.isclose(g, fermidirac(energy-2.0, temp=TEMP), atol=1e-5)


def test_a_narrow_level_is_a_breit_wigner_resonance():
    """A level at E0 joined to two chains by weak hoppings v conducts in a
    window Gamma = 2 v^2 sqrt(1-E0^2/4), far below the temperature, and the
    thermal dI/dV at resonance is pi Gamma/(4 T). The thermal integral saw
    no node inside the level and returned -1.7e-8 instead of 1.55e-4."""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    hc = h.copy()
    hc.add_onsite(0.3)
    ht = heterostructures.build(h, h, central=[hc])
    ht.delta = 1e-12
    ht.set_coupling(1e-6) # v^2
    gamma = 2e-6*np.sqrt(1.-0.3**2/4.)
    g = ht.didv(energy=0.3, temp=0.01)
    assert np.isclose(g, np.pi*gamma/(4*0.01), rtol=1e-3)
