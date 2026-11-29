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


def test_kpm_dielectric_function_matches_the_band_calculation():
    """The KPM conductivity of a small cell with the exact trace follows the
    band calculation to a few percent (test_kpm_conductivity.py), and the
    dielectric function inherits it, real and imaginary parts, here for a
    gapped 2D layer with a thickness"""
    rng = np.random.default_rng(1)
    g = geometry.honeycomb_lattice().get_supercell(3)
    h = g.get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.5)
    h.intra = h.intra + np.diag(0.3*(rng.random(len(g.r))-0.5))
    ws = np.linspace(0.4,4.,19)
    kw = dict(energies=ws,nk=2,T=0.05,delta=0.05,thickness=2.5,
            length_unit=1.42,energy_unit=2.7,component="xx")
    ws,e0 = h.get_dielectric_function(**kw)
    ws,e1 = h.get_dielectric_function(integration="kpm",kernel="lorentz",
            trace="exact",**kw)
    scale = np.max(np.abs(e0-1.))
    assert np.max(np.abs(e0.imag)) > 0.3*scale # a real absorption signal
    # the band sigma is analytic at w + i delta and the KPM sigma causal on
    # the real axis with broadened occupations: for epsilon the two
    # broadenings differ at order (delta/w)|epsilon - 1|, 0.7 of 14 at the
    # peak at w = 1, on top of the kernel line shape (measured 1.2 there)
    assert np.max(np.abs(e1-e0)) < 0.1*scale
    # an insulator below the gap: no absorption and Re epsilon > 1
    # (the Lorentzian tail of the gap edge leaves 4% of the peak at w=0.4)
    assert e0[0].real > 1. and abs(e0[0].imag) < 0.06*scale
    # below the gap the KPM sigma, a function of the real w, divided by w:
    # no negative absorption (it was -1.1 at w = 0.1 divided by w + i delta),
    # and Re epsilon within the line-shape difference of the two routes
    ws = np.array([0.1,0.2,0.3])
    kw["energies"] = ws
    ws,e0 = h.get_dielectric_function(**kw)
    ws,e1 = h.get_dielectric_function(integration="kpm",kernel="lorentz",
            trace="exact",**kw)
    assert np.all(e1.imag > -1e-2*e1.real)
    assert np.all(np.abs(e1.real-e0.real) < 0.1*e0.real)
    with pytest.raises(ValueError,match="real frequency"):
        h.get_dielectric_function(integration="kpm",**dict(kw,energies=[0.]))


def test_static_dielectric_constant_of_an_insulator_is_finite_and_real():
    """With the interband part divided by w + i delta the dielectric
    function of an insulator has a finite limit at w = 0, real by time
    reversal, and it is reached smoothly; Im epsilon vanishes there instead
    of growing as 1/w from the Lorentzian tails of the interband lines (it
    was 1.7 at w = 0.05 for this gap of 2t with the real w alone). The
    thermal Drude weight of the gap at T = delta is negligible and dropped"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(1.0) # gap of 2
    ws = np.array([0.,0.02,0.05])
    ws,eps = h.get_dielectric_function(energies=ws,nk=40,delta=0.1,T=0.02,
            thickness=2.3,length_unit=1.45,energy_unit=2.3,component="xx")
    assert eps[0].real > 1.
    assert abs(eps[0].imag) < 1e-8*abs(eps[0])
    assert np.all(np.abs(eps.imag) < 0.02*eps[0].real)
    assert abs(eps[1]-eps[0]) < 1e-2*abs(eps[0])


def test_kpm_error_bar_of_the_dielectric_function():
    """With return_error=True the error bar is the one of sigma times
    1/(epsilon_0 w), positive where the random vectors scatter"""
    h = geometry.honeycomb_lattice().get_supercell(2).get_hamiltonian(
            has_spin=False)
    h.add_sublattice_imbalance(0.5)
    ws,eps,err = h.get_dielectric_function(energies=[1.,2.,3.],
            integration="kpm",ntries=4,seed=1,thickness=3.,
            component="xx",return_error=True)
    assert eps.shape == err.shape == (3,)
    assert np.all(err >= 0.) and np.max(err) > 0.


def test_dielectric_function_arguments_are_checked():
    h2 = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    with pytest.raises(ValueError,match="thickness"):
        h2.get_dielectric_function(energies=[1.])
    with pytest.raises(ValueError,match="positive"):
        h2.get_dielectric_function(energies=[1.],thickness=-1.)
    with pytest.raises(ValueError,match="return_error"):
        h2.get_dielectric_function(energies=[1.],thickness=3.,
                return_error=True)
    with pytest.raises(ValueError,match="delta must be positive"):
        h2.get_dielectric_function(energies=[1.],thickness=3.,delta=0.)
    h3,s = _cubic_metal(-2.5)
    with pytest.raises(ValueError,match="only"):
        h3.get_dielectric_function(energies=[1.],thickness=3.)
    h1 = geometry.chain().get_hamiltonian(has_spin=False)
    with pytest.raises(NotImplementedError,match="volume"):
        h1.get_dielectric_function(energies=[1.])


@pytest.mark.parametrize("window",[None,dict(nv=2,nc=2)])
def test_band_parts_from_one_diagonalization(window,monkeypatch):
    """In the band modes the interband and intraband parts are divided by
    different frequencies. They differ only in the occupation weights, so
    the grid integration takes both from one diagonalization of the mesh:
    epsilon is the same as built from two separate calls of
    optical_conductivity, one per part, and without a band window the
    bands of every k-point are asked for once only"""
    from pyqula import conductivity
    from pyqula.conductivitytk import kubo, shg
    g = geometry.honeycomb_lattice().get_supercell(2)
    h = g.get_hamiltonian(has_spin=True)
    h.add_rashba(0.2)
    h.add_exchange([0.,0.,0.3])
    h.add_sublattice_imbalance(0.2)
    h.shift_fermi(0.4) # a metal, so that the Drude part is finite
    ws = np.array([0.5,1.,2.,3.])
    kw = dict(nk=8,delta=0.1,T=0.1)
    if window is not None: kw.update(window)
    s1 = conductivity.optical_conductivity(h,energies=ws,intraband=False,
            **kw)[1]
    s0 = conductivity.optical_conductivity(h,energies=ws,interband=False,
            **kw)[1]
    assert np.max(np.abs(s0)) > 1e-3*np.max(np.abs(s1)) # both parts enter
    fac = shg._e_over_eps0/(1e-10*1.)/2.
    w = ws[:,None,None]
    ref = np.eye(3) + 1j*fac*s1/(w+0.1j) + 1j*fac*s0/w
    asked = [] # k-points of every call for bands and velocities
    bands = kubo._bands_and_velocities
    def recorded(h,ks,**kwargs):
        asked.append(len(ks))
        return bands(h,ks,**kwargs)
    monkeypatch.setattr(kubo,"_bands_and_velocities",recorded)
    eps = conductivity.dielectric_function(h,energies=ws,thickness=2.,**kw)[1]
    assert np.max(np.abs(eps-ref)) < 1e-12*np.max(np.abs(ref))
    if window is None: assert sum(asked)==8*8 # one pass over the mesh


def test_unknown_integration_lists_every_accepted_name():
    """dielectric_function accepts every integration of
    optical_conductivity, kpm included, and its error says so"""
    from pyqula import conductivity
    h = geometry.honeycomb_lattice().get_hamiltonian()
    with pytest.raises(ValueError) as err:
        conductivity.dielectric_function(h,thickness=1.,nk=2,
                integration="foo")
    for name in conductivity.get_integration_names():
        assert name in str(err.value)
