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


@pytest.mark.parametrize("v2", [1e-6, 1e-10])
def test_a_narrow_level_is_a_breit_wigner_resonance(v2):
    """A level at E0 joined to two chains by weak hoppings v conducts in a
    window Gamma = 2 v^2 sqrt(1-E0^2/4), far below the temperature, and the
    thermal dI/dV at resonance is pi Gamma/(4 T). The thermal integral saw
    no node inside the level and returned -1.7e-8 instead of 1.55e-4. For
    v^2 = 1e-10 the tail of the level is below the roundoff of N - Tr r^dag r,
    and only a conductance with all its digits leads to the level."""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    hc = h.copy()
    hc.add_onsite(0.3)
    ht = heterostructures.build(h, h, central=[hc])
    ht.delta = 1e-6*v2
    ht.set_coupling(v2)
    gamma = 2*v2*np.sqrt(1.-0.3**2/4.)
    g = ht.didv(energy=0.3, temp=0.01)
    assert np.isclose(g, np.pi*gamma/(4*0.01), rtol=1e-3)


def test_a_level_between_the_nodes_of_the_thermal_average():
    """A level at E0 joined to one site of a chain by a hopping t' blocks
    the open channel in a window of width t'^2/v around E0: the
    transmission is v^2 x^2/(v^2 x^2 + t'^4), with x = E-E0 and
    v^2 = 4-E^2. At this bias the window falls between the first nodes of
    the thermal integral."""
    tp, e0, temp, V = 0.05, 0.1, 0.02, 0.046
    g = geometry.chain().get_supercell(2)
    g.dimensionality = 0
    hc = g.get_hamiltonian(has_spin=False)
    hc.intra = np.array([[0., tp], [tp, e0]], dtype=complex)
    ht = hc.get_central_heterostructure(0, 0)
    ht.delta = 1e-9
    # a mesh refined at the level, with the thermal weight integrated exactly
    es = np.concatenate([e0 + tp**2*np.sinh(np.linspace(-12, 12, 6001)),
                         V + temp*np.linspace(-20, 20, 6001)])
    es = np.unique(es[np.abs(es-V) <= 20*temp])
    v2, x2 = 4.-es**2, (es-e0)**2
    T = v2*x2/(v2*x2 + tp**4)
    f = np.tanh((es-V)/(2*temp))/2.
    exact = np.sum((T[1:]+T[:-1])/2.*np.diff(f))
    assert np.isclose(ht.didv(energy=V, temp=temp), exact, rtol=1e-4)
