"""The thermal current of a junction between two superconductors at a small
voltage V is carried by the quasiparticles above the gap, so the Floquet
sidebands, n*V, have to reach them."""
import warnings
import numpy as np

from pyqula import geometry, heterostructures
from pyqula.keldyshtk.current import dc_current


def _surface_dos(ht, lead, es):
    """-Im g of the up electron at the end of a lead"""
    m = np.asarray([ht.left_intra, ht.right_intra][lead])
    s = ht.get_selfenergy_batch(es, lead=lead, delta=ht.delta, pristine=True)
    ez = (es + 1j*ht.delta)[:, None, None]*np.eye(4)
    return -np.linalg.inv(ez - m - np.asarray(s))[:, 0, 0].imag


def _tunnel_current(ht, c, V, T):
    """The current of two spins at second order in the coupling c, from the
    densities of states of the two leads, with no sidebands"""
    es = np.linspace(-2.3, 2.3, 40001)
    f = lambda e: 0.5*(1. - np.tanh(e/2./T))
    y = _surface_dos(ht, 0, es)*_surface_dos(ht, 1, es+V)*(f(es) - f(es+V))
    return 8.*c**2*np.sum(y)*(es[1] - es[0])


def test_the_thermal_conductance_at_zero_bias_is_the_tunnel_one():
    """Two gaps, 0.1 and 0.04, at a temperature of 0.05. The gap plus a few
    temperatures is more than a hundred times the step of the derivative"""
    c, T, dv = 0.02, 0.05, 0.004
    hs = []
    for d in (0.1, 0.04):
        h = geometry.chain().get_hamiltonian()
        h.add_onsite(0.3)
        h.add_swave(d)
        hs.append(h)
    ht = heterostructures.build(*hs)
    ht.set_coupling(c)
    ht.delta = 1e-3
    G = ht.didv(energy=0., temp=T, dv=dv)
    ref = (_tunnel_current(ht, c, dv, T) - _tunnel_current(ht, c, -dv, T))/2/dv
    assert abs(G - ref) < 1e-2*ref


def test_a_thermal_current_through_zero_voltage():
    """The current between two equal leads is odd in the voltage, also in an
    array whose middle voltage is zero only to rounding"""
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(0.3)
    h.add_swave(0.1)
    ht = heterostructures.build(h, h.copy())
    ht.set_coupling(0.3)
    vs = np.arange(-0.3, 0.31, 0.1)
    assert 0. < abs(vs[3]) < 1e-15
    cs = ht.get_iv_curve(vs, temperature=0.05)
    assert cs[3] == 0.
    assert np.allclose(cs, -cs[::-1], rtol=0., atol=3e-3*np.max(cs))


def test_the_energy_integral_does_not_depend_on_the_first_sidebands():
    """At a temperature far below the gap the first sidebands do not reach the
    gap edges, and the integrand looks smooth. The integral at the last number
    of sidebands is the one of a call with this number alone"""
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(0.3)
    h.add_swave(0.1)
    ht = heterostructures.build(h, h.copy())
    ht.set_coupling(1.)
    ht.delta = 1e-6
    with warnings.catch_warnings(): # the cap of the sidebands is reached
        warnings.simplefilter("ignore")
        I, n = dc_current(ht, 0.002, temperature=0.002, return_nmax=True)
    assert n*0.002 < 0.1 # below the gap
    ref = dc_current(ht, 0.002, temperature=0.002, fixed_nmax=n)
    assert abs(I - ref) < 1e-2*abs(ref)
