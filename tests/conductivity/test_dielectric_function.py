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


def test_chern_insulator_does_not_absorb_below_the_gap():
    """Below the gap the Hall conductivity of a Chern insulator is the real
    constant -C e^2/h, so epsilon_xy = i sigma_xy/(epsilon_0 w) is purely
    imaginary and neither circular polarization is absorbed: the
    anti-Hermitian part of epsilon vanishes up to the Lorentzian tails of
    the interband lines, of order delta. It diverges at w = 0, where only
    the diagonal components have a static limit"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.2) # gap of 1.8
    C = h.get_chern(nk=10)
    assert abs(abs(C)-1.)<1e-3 # not a vacuous zero
    au,tu,d,w = 1.45,2.3,2.3,0.2
    kw = dict(length_unit=au,energy_unit=tu,thickness=d,nk=24)
    eps = h.get_dielectric_function(energies=[w],**kw)[1][0]
    fac = 1.602176634e-19/8.8541878128e-12/(au*1e-10*tu*d)
    ref = -1j*fac*C/(2.*np.pi)/w
    assert abs(eps[0,1]-ref)<0.03*abs(ref) # sigma_H(w) grows with w^2
    loss = np.linalg.eigvalsh((eps-eps.conj().T)/2j)
    assert np.max(np.abs(loss))<0.03*abs(ref)
    with pytest.raises(ValueError,match="Hall"):
        h.get_dielectric_function(energies=[0.],component="xy",**kw)
    static = h.get_dielectric_function(energies=[0.],component="xx",**kw)[1]
    assert abs(static[0].imag)<1e-10 and static[0].real>1.


def test_static_constant_of_a_component_without_hall_conductivity():
    """Haldane layers coupled by a tilted hopping have a Hall conductivity
    only in the plane, so at w = 0 epsilon_xy diverges, while epsilon_xz is
    the real limit of its values at small frequency"""
    g = geometry.honeycomb_lattice()
    g.dimensionality = 3
    g.a3 = np.array([0.,0.,1.5])
    g.r2xyz()
    def tij(a,b):
        d = a-b
        if abs(d@d-1.)<1e-3: return 1.
        tilted = abs(d@d-3.25)<1e-3 and abs(d[1])<1e-3 and d[0]*d[2]>0.
        return 0.3 if tilted else 0.
    h = g.get_hamiltonian(has_spin=False,tij=tij)
    h.add_haldane(0.25) # gap of 1.4
    kw = dict(nk=6,T=0.01,delta=0.01)
    e0 = h.get_dielectric_function(energies=[0.],component="xz",**kw)[1][0]
    e1 = h.get_dielectric_function(energies=[0.05],component="xz",**kw)[1][0]
    assert abs(e0)>0.1 # not a vacuous zero
    assert abs(e0-e1)<1e-2*abs(e0)
    with pytest.raises(ValueError,match="Hall"):
        h.get_dielectric_function(energies=[0.],component="xy",**kw)


def test_semimetal_has_no_static_constant():
    """The two bands of the honeycomb lattice touch at K, which is not a
    point of the mesh nk=20, and w = 0 has to raise there too, also at
    a temperature below the level spacing of the mesh, where no thermal
    carrier shows the metal"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    for T in [0.02,1e-3]:
        with pytest.raises(ValueError,match="metal"):
            h.get_dielectric_function(energies=[0.],component="xx",nk=20,
                    delta=0.02,T=T,thickness=2.3)


def test_dirac_points_about_to_merge_have_no_static_constant():
    """With one of the three bonds of the honeycomb lattice at 1.99t the two
    Dirac points are close to each other and not yet merged, so this is a
    semimetal. The middle point between them is on the mesh, its gap is
    0.02t, and there is no slope that leads from it to the nodes"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_strain(lambda dr: 1.99 if abs(dr[1])<1e-6 else 1.,
            mode="directional")
    with pytest.raises(ValueError,match="metal"):
        h.get_dielectric_function(energies=[0.],component="xx",nk=20,
                delta=0.02,T=1e-3,thickness=2.3)
