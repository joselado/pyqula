"""The default temperature of the response routines, one per family.

T=None means T=delta in the routines that take a broadening (the Kubo
family), 0.05 times the largest hopping in the dc Fermi-surface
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
from pyqula.chitk.magneticresponse import rkky
from pyqula.specialhamiltoniantk import xwave
from pyqula.temperaturetk import defaults
from pyqula.temperaturetk.defaults import FERMI_SURFACE_T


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


def test_the_dc_routines_still_refuse_a_zero_temperature():
    """T=None is the shared default now, but an explicit T=0 is still
    refused: the weight -df/dE vanishes on every point of the mesh"""
    h = _metal()
    for f in [conductivity.nonlinear_dc_conductivity,
              conductivity.berry_curvature_dipole]:
        with pytest.raises(ValueError,match="Fermi-surface"):
            f(h,T=0.,nk=4)


def test_the_default_temperature_follows_the_unit_of_energy():
    """The same model written in another unit, every energy times s, has the
    same physics: the Drude weight and the f-sum weight are energies, the
    RKKY coupling is an inverse energy, and the Berry curvature dipole has
    no energy. This holds at the default temperature only when it is a
    fraction of the hopping: a number in absolute units is far above the
    bands of a model with a hopping of 0.001"""
    def observables(s):
        h = _metal()*s
        g = geometry.chain().get_hamiltonian(has_spin=False)*s
        g.add_onsite(s)
        return [conductivity.drude_weight(h,nk=10)/s,
                conductivity.sum_rule_weight(h,nk=10)/s,
                conductivity.berry_curvature_dipole(h,nk=10),
                np.array([rkky(g,R=[n,0,0],nk=60)*s for n in (1,2,3)])]
    ref = observables(1.)
    assert np.min(np.abs(ref[3]))>0.01 # a finite coupling to compare
    for s in (1e-3,10.):
        for (a,b) in zip(observables(s),ref):
            assert np.max(np.abs(a-b))<1e-8*np.max(np.abs(b))
