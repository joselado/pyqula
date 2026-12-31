"""A conductance does not depend on the unit of energy. When every energy of
a junction is multiplied by the same number (hoppings, gaps, voltage), the
default broadenings of the leads and of the tip have to follow, otherwise a
Hamiltonian written in eV or in meV gives another conductance than the same
one in units of the hopping."""
import numpy as np

from pyqula import geometry, heterostructures, multiterminal
from pyqula.transporttk.localprobe import LocalProbe


def _in_gap(s):
    """Conductances inside the gap of an s-wave chain, with energies in
    units of 1/s: through a junction, through the default tip of a probe,
    and the power of the coupling in the conductance of the probe"""
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(0.3)
    h.add_swave(0.1)
    ht = heterostructures.build(geometry.chain().get_hamiltonian()*s, h*s)
    ht.set_coupling(0.3)
    e = 0.05*s
    return np.array([ht.didv(energy=e),
        LocalProbe(h*s, T=0.2).didv(energy=e),
        LocalProbe(h*s, T=0.05).get_kappa(energy=e)])


def test_conductance_does_not_depend_on_the_unit_of_energy():
    g = _in_gap(1.)
    assert np.all(g > 1e-3) # Andreev reflection in the gap
    assert abs(g[2]-2.) < 1e-2 # and two electrons per tunneling event
    for s in [1e-3, 1e3]: assert np.allclose(_in_gap(s), g, rtol=1e-3)


def test_default_broadening_does_not_fill_a_small_gap():
    """In a gap of 1e-3 hoppings there is no density of states, neither in
    the lead nor in the central cell of the junction"""
    gap = 1e-3
    h = geometry.chain().get_hamiltonian()
    h.add_swave(gap)
    ht = heterostructures.build(h, h)
    for dos in [lambda e: ht.get_dos(energy=e), lambda e: -np.trace(
            heterostructures.get_surface_green(ht, energy=e)[0]).imag]:
        assert 0. < dos(0.5*gap) < 2e-2*dos(1.5*gap)


def test_transmission_of_a_device_with_a_small_hopping():
    """One impurity of energy U in a chain of hopping t transmits
    1/(1+U^2/(4t^2-E^2)), here in a device whose hopping is 1e-3"""
    t, U, E = 1e-3, 0.7e-3, 0.5e-3
    def cell(x):
        g = geometry.chain()
        g.r = np.array([[x, 0., 0.]])
        g.r2xyz()
        return g
    d = multiterminal.Device()
    d.biterminal(left_g=cell(-1.), central_g=cell(0.), right_g=cell(1.),
            fun=lambda a, b: t if 0.7 < (a-b)@(a-b) < 1.3 else 0.)
    d.intra[0, 0] += U
    exact = 1./(1.+U**2/(4*t**2-E**2))
    assert abs(d.transmission(energy=E)[0]-exact) < 1e-3


def _floquet_currents(s):
    """Floquet-Keldysh current between two superconductors at a voltage of
    the order of their gaps, without and with a cell between them"""
    h = geometry.chain().get_hamiltonian()
    h.add_swave(0.3)
    h1 = h.copy()
    h1.add_onsite(0.1)
    def current(**kwargs):
        ht = heterostructures.build(h1*s, h*s, **kwargs)
        ht.set_coupling(0.5)
        return ht.get_dc_current(0.25*s, delta=1e-3*s, fixed_nmax=4,
                                 selfenergy_method="direct")/s
    return np.array([current(), current(central=[h1*s])])


def test_floquet_current_does_not_depend_on_the_unit_of_energy():
    assert np.allclose(_floquet_currents(1e-9), _floquet_currents(1.),
                       rtol=1e-4)
