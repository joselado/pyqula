"""The default temperature of the response routines, one per family.

T=None means T=delta in the routines that take a broadening (the Kubo
family), temperaturetk.defaults.FERMI_SURFACE_T in the dc Fermi-surface
routines and zero in the Fermi-sea ones. Each routine must give with T=None
exactly what it gives with the family default written out, and two routes
to the same quantity must agree when neither is given a temperature. Before
28 November 2026 the nonlinear Drude conductivity defaulted to T=0.01, the
other dc routines to 0.05 and the KPM sum-rule weight to 0, so the two-route
checks at the end failed at the defaults.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import strain
from pyqula import conductivity
from pyqula import spectrum
from pyqula.conductivitytk import kpmkubo
from pyqula.conductivitytk import kubo
from pyqula.conductivitytk import nonlineardc
from pyqula.conductivitytk import nonlineardcfit
from pyqula.specialhamiltoniantk import xwave
from pyqula.topologytk import anomaloushall
from pyqula.temperaturetk import defaults
from pyqula.temperaturetk.defaults import FERMI_SURFACE_T

DELTA = 0.07 # a broadening equal to no other default


def _metal(has_spin=False):
    """Doped honeycomb lattice with a mass, uniaxial strain and a Haldane
    term: inversion, time reversal and C3 are broken, so every response
    below is finite, and the Fermi level crosses a band, so the
    temperature matters"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)
    h.add_sublattice_imbalance(0.4)
    strain.uniaxial_strain(h,d=np.array([1.,0.4,0.]),s=0.1)
    h.add_haldane(0.07)
    if has_spin: h.add_exchange([0.,0.,0.3])
    h.shift_fermi(-0.8)
    return h


def _fwave_zeeman(mu=-4.,B=0.3):
    """f-wave magnet with a Zeeman field: spin is conserved and each spin
    band lacks inversion, so the second-order Drude term is finite in the
    charge channel"""
    h = xwave.xwave_magnet(wave="f",J=0.3,t=-1.)
    h.add_zeeman([0.,0.,B])
    h.shift_fermi(-mu)
    return h


def _same(a,b):
    """Exactly the same output, for arrays, scalars and dicts of them"""
    if isinstance(a,dict):
        assert set(a)==set(b)
        for key in a: _same(a[key],b[key])
        return
    if isinstance(a,tuple):
        for (x,y) in zip(a,b): _same(x,y)
        return
    assert np.array_equal(np.asarray(a),np.asarray(b))


def _differ(a,b):
    """The two outputs are not the same: the temperature matters, so a
    test that compares them is not trivially true"""
    if isinstance(a,dict): a,b = a[sorted(a)[0]],b[sorted(b)[0]]
    if isinstance(a,tuple): a,b = a[-1],b[-1]
    a,b = np.asarray(a),np.asarray(b)
    assert np.max(np.abs(a-b))>1e-6*np.max(np.abs(a))


# the Kubo family: T=None is T=delta
KUBO = {
    "optical": lambda h,**kw: conductivity.optical_conductivity(h,
            energies=[0.5,1.5],nk=6,**kw),
    "shg": lambda h,**kw: conductivity.shg_conductivity(h,
            energies=[0.5,1.5],nk=6,components="xxx",**kw),
    "nonlinear": lambda h,**kw: conductivity.nonlinear_conductivity(h,
            order=2,energies=[0.5],frequencies=(1,-1),nk=6,
            components="xxy",**kw),
    "injection": lambda h,**kw: conductivity.injection_current(h,
            energies=[0.5,1.5],nk=6,components="xxy",**kw),
    "shift": lambda h,**kw: conductivity.shift_current(h,
            energies=[0.5,1.5],nk=6,components="xxy",**kw),
    "kpm_optical": lambda h,**kw: kpmkubo.optical_conductivity(h,
            energies=[0.5,1.5],nk=3,trace="exact",**kw),
    "kpm_dc": lambda h,**kw: kpmkubo.dc_conductivity(h,fermi=[0.,0.3],
            nk=3,trace="exact",**kw),
}


@pytest.mark.parametrize("name",list(KUBO))
def test_kubo_family_defaults_to_delta(name):
    f = KUBO[name]
    h = _metal()
    out = f(h,delta=DELTA)
    _same(out,f(h,delta=DELTA,T=None))
    _same(out,f(h,delta=DELTA,T=defaults.kubo_temperature(None,DELTA)))
    _same(out,f(h,delta=DELTA,T=DELTA))
    _differ(out,f(h,delta=DELTA,T=3.*DELTA))


# the Fermi-surface family: T=None is FERMI_SURFACE_T
FERMI_SURFACE = {
    "drude_weight": (_metal,lambda h,**kw: conductivity.drude_weight(h,
            nk=6,**kw)),
    "sum_rule_weight": (_metal,lambda h,**kw:
            conductivity.sum_rule_weight(h,nk=6,**kw)),
    "kpm_sum_rule_weight": (_metal,lambda h,**kw:
            kpmkubo.sum_rule_weight(h,nk=3,trace="exact",**kw)),
    "berry_curvature_dipole": (_metal,lambda h,**kw:
            conductivity.berry_curvature_dipole(h,nk=12,**kw)),
    "nonlinear_dc": (_metal,lambda h,**kw:
            conductivity.nonlinear_dc_conductivity(h,nk=12,
            components="xyy",**kw)),
    "nonlinear_dc_method": (_metal,lambda h,**kw:
            h.get_nonlinear_dc_conductivity(nk=12,components="xyy",
            term="drude",**kw)),
    "laurent": (_metal,lambda h,**kw: nonlineardcfit.laurent_coefficients(h,
            nk=8,components="xyy",npoints=8,**kw)),
    "nonlinear_drude": (_fwave_zeeman,lambda h,**kw:
            conductivity.nonlinear_drude_conductivity(h,field="xx",
            current="y",nk=24,**kw)),
    "nonlinear_drude_components": (_fwave_zeeman,lambda h,**kw:
            conductivity.nonlinear_drude_components(h,2,nk=24,**kw)),
    "nonlinear_drude_orders": (_fwave_zeeman,lambda h,**kw:
            conductivity.nonlinear_drude_orders(h,lmax=2,nk=24,**kw)),
    "fermi_volume": (_fwave_zeeman,lambda h,**kw:
            conductivity.fermi_volume(h,nk=24,**kw)),
}


@pytest.mark.parametrize("name",list(FERMI_SURFACE))
def test_fermi_surface_family_shares_one_default(name):
    build,f = FERMI_SURFACE[name]
    h = build()
    out = f(h)
    _same(out,f(h,T=None))
    _same(out,f(h,T=FERMI_SURFACE_T))
    _same(out,f(h,T=defaults.fermi_surface_temperature(None)))
    _differ(out,f(h,T=2.*FERMI_SURFACE_T))


def test_the_dc_routines_still_refuse_a_zero_temperature():
    """T=None is the shared default now, but an explicit T=0 is still
    refused: the weight -df/dE vanishes on every point of the mesh"""
    h = _metal()
    for f in [conductivity.nonlinear_dc_conductivity,
              conductivity.berry_curvature_dipole]:
        with pytest.raises(ValueError,match="Fermi-surface"):
            f(h,T=0.,nk=4)


# the Fermi-sea family: T=None is zero, the step
def test_fermi_sea_family_defaults_to_the_step():
    h = _metal()
    fermis = np.array([-0.2,0.,0.2])
    s = anomaloushall.anomalous_hall_conductivity(h,fermi=fermis,nk=12)
    _same(s,anomaloushall.anomalous_hall_conductivity(h,fermi=fermis,nk=12,
            T=None))
    _same(s,anomaloushall.anomalous_hall_conductivity(h,fermi=fermis,nk=12,
            T=0.))
    _same(s,h.get_anomalous_hall_conductivity(fermi=fermis,nk=12))
    _differ(s,anomaloushall.anomalous_hall_conductivity(h,fermi=fermis,
            nk=12,T=0.2))
    mu = spectrum.get_fermi4filling(h,0.3,nk=8)
    assert mu==spectrum.get_fermi4filling(h,0.3,nk=8,T=None)
    assert mu==spectrum.get_fermi4filling(h,0.3,nk=8,T=0.)
    assert mu==h.get_fermi4filling(0.3,nk=8)


# two routes to one quantity, both at their defaults

def test_drude_weight_and_sum_rule_are_at_one_temperature():
    """The f-sum rule splits the diamagnetic weight into the Drude weight
    and the interband weight. With no temperature given, the band and the
    KPM sum-rule weights are the same number (to 4e-5 with 1000
    polynomials, while the old KPM default T=0 was 1.6e-2 away), and the
    Drude weight is the T=0.05 one"""
    h = _metal()
    W0 = conductivity.sum_rule_weight(h,nk=3)
    W1 = kpmkubo.sum_rule_weight(h,nk=3,trace="exact",npol=1000)
    assert np.max(np.abs(W0))>1e-2
    assert np.max(np.abs(W0-W1))<2e-4*np.max(np.abs(W0))
    D0 = kubo.drude_weight(h,nk=6)
    _same(D0,conductivity.drude_weight(h,nk=6,T=0.05))


def test_nonlinear_drude_is_the_drude_term_of_the_dc_conductivity():
    """At l = 2, omega = 0 and in the charge channel the nonlinear Drude
    conductivity (a Fermi-sea sum of the third band derivative) is the
    Drude term of the nonlinear dc conductivity (a Fermi-surface sum of
    the velocity and the inverse mass), with no temperature given to
    either. The two forms share nothing but the band structure, and agree
    to the aliasing of the mesh: 2e-8 of the largest component at nk=480,
    where the old defaults, 0.01 against 0.05, differed by 1.1e-3"""
    h = _fwave_zeeman(mu=-3.)
    tau,nk = 1.3,480
    comps = ["xxx","xyy"]
    s = nonlineardc.nonlinear_dc_conductivity(h,term="drude",tau=tau,nk=nk,
            channel="charge",components=comps)
    scale = max(abs(s[c]) for c in comps)
    assert scale>1e-3
    for c in comps:
        ref = conductivity.nonlinear_drude_conductivity(h,field=c[1:],
                current=c[0],channel="charge",nk=nk,tau=tau)
        assert abs(s[c]-ref)<1e-6*scale
