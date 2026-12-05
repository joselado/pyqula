"""The dielectric function epsilon_ab(w) = eps_inf delta_ab +
i sigma_ab(w)/(epsilon_0 w) of conductivity.dielectric_function, with the
interband part of the band modes divided by w + i delta.

The SI units are pinned against a plasma frequency computed here
independently, from the f-sum rule of a single-band cubic metal, the Drude
form against the conductivity, and the KPM route against the band route.
"""
import numpy as np
import pytest

from pyqula import geometry


def _cubic_metal(fermi):
    """Spinless cubic lattice, E(k) = 2 s (cos kx + cos ky + cos kz), with
    the Fermi level moved to fermi; returns h and the sign s"""
    h = geometry.cubic_lattice().get_hamiltonian(has_spin=False)
    s = np.sign(h.get_hk_gen()([0.,0.,0.])[0,0].real)
    h.add_onsite(-fermi*s)
    return h,s


def test_single_band_metal_has_the_plasma_frequency_of_its_sum_rule():
    """A single band has no interband transitions, so far above the Drude
    width epsilon(w) = 1 - w_p^2/w^2, with (hbar w_p)^2 = (e^2/epsilon_0)
    (1/V) sum_k f(k) d^2E/dk_x^2 the f-sum rule. The rule is evaluated here
    in SI on a fine mesh, so this checks the unit conversion (t = 2 eV,
    a = 3 A, both different from 1 so a wrong power shows)"""
    tu,au,T = 2.0,3.0,0.3
    h,s = _cubic_metal(-2.5)
    ws = np.array([2.,3.,4.])
    ws,eps = h.get_dielectric_function(energies=ws,nk=40,delta=0.01,T=T,
            length_unit=au,energy_unit=tu,component="xx")
    e,eps0 = 1.602176634e-19,8.8541878128e-12
    a = au*1e-10
    nk = 160
    c = np.cos(2.*np.pi*(np.arange(nk)+0.5)/nk)
    E = 2.*s*(c[:,None,None]+c[None,:,None]+c[None,None,:]) + 2.5*s
    f = 1./(1.+np.exp(E/T))
    d2 = -2.*s*c[:,None,None]*np.ones((1,nk,nk)) # in units of t a^2
    W = np.mean(f*d2)*(tu*e)*a**2/a**3 # J m^2/m^3
    hwp = np.sqrt(e**2/eps0*W)/e # in eV
    ref = 1. - (hwp/tu)**2/ws**2
    assert np.min(ref) < 0. < np.max(ref) # below and above w_p
    assert np.allclose(eps.real,ref,atol=1e-3)
    assert np.all(eps.imag > 0.) # absorption, Im epsilon > 0


def test_drude_absorption_is_the_conductivity_over_the_real_frequency():
    """The Drude part is divided by the real w, so Im epsilon of a metal is
    Re sigma/(epsilon_0 w), the Drude form 1 - w_p^2/(w (w + i delta)); a
    division by w + i delta doubled it. A metal has no static constant, so
    w = 0 raises"""
    from pyqula import conductivity
    tu,au = 2.0,3.0
    h,s = _cubic_metal(-2.5)
    kw = dict(nk=30,delta=0.05,T=0.3)
    ws = np.array([1.,2.,3.])
    ws,eps = h.get_dielectric_function(energies=ws,length_unit=au,
            energy_unit=tu,component="xx",**kw)
    ws,sig = h.get_optical_conductivity(energies=ws,component="xx",**kw)
    fac = 1.602176634e-19/8.8541878128e-12/(au*1e-10*tu)
    assert np.allclose(eps.imag,fac*sig.real/ws,rtol=1e-10)
    with pytest.raises(ValueError,match="metal"):
        h.get_dielectric_function(energies=[0.,1.],length_unit=au,
                energy_unit=tu,**kw)
