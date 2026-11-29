"""The nonlinear conductivities skip the components with an index on an
axis where the cell has no bond (z in a planar 2D cell, y and z in a
straight chain), whose response is exactly zero. The result must be the
one of the full calculation: the same keys in the same order, the
skipped components exactly zero and the others unchanged. A buckled cell
has bonds along z, so nothing is skipped there and its z components are
finite."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import conductivity
from pyqula.conductivitytk import kubo, photocurrent


def _planar():
    """Spinful honeycomb with Rashba, exchange and a staggered mass: no
    inversion, no time reversal, every in-plane component finite"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_rashba(0.2)
    h.add_exchange([0.,0.,0.3])
    h.add_sublattice_imbalance(0.3)
    return h


def _planar_spinless():
    """Gapped honeycomb with a Haldane term, nondegenerate everywhere"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.3)
    h.add_haldane(0.1)
    return h


def _buckled():
    """Honeycomb with the B site lifted along z, as in silicene"""
    g = geometry.honeycomb_lattice()
    g.r[1] = g.r[1] + np.array([0.,0.,0.3])
    g.r2xyz()
    def tij(r1,r2): # first neighbours of the buckled cell
        d = np.linalg.norm(r1-r2)
        return 1. if 0.9<d<1.2 else 0.
    h = g.get_hamiltonian(has_spin=False,tij=tij)
    h.add_sublattice_imbalance(0.4)
    return h


def test_flat_axes_follow_the_bonds():
    assert kubo.flat_axes(_planar())==[2]
    assert kubo.flat_axes(geometry.chain().get_hamiltonian())==[1,2]
    assert kubo.flat_axes(geometry.cubic_lattice().get_hamiltonian())==[]
    assert kubo.flat_axes(_buckled())==[]


_es = np.array([0.5,1.2,2.5])
_routes = {
    "shg grid": lambda h,c: conductivity.shg_conductivity(h,energies=_es,
            nk=6,components=c)[1],
    "shg length": lambda h,c: conductivity.shg_conductivity(h,energies=_es,
            nk=6,T=0.,gauge="length",components=c)[1],
    "shg triangle": lambda h,c: conductivity.shg_conductivity(h,
            energies=_es,nk=4,integration="triangle",components=c)[1],
    "third order": lambda h,c: conductivity.nonlinear_conductivity(h,
            order=3,energies=_es,nk=4,components=c)[1],
    "injection": lambda h,c: photocurrent.injection_current(h,energies=_es,
            nk=6,components=c)[1],
    "shift": lambda h,c: photocurrent.shift_current(h,energies=_es,nk=6,
            components=c)[1],
    }


def _components(route):
    if route=="third order": return ["xxxx","xyyx","zxxx","xxzy","yyyy"]
    return ["xxx","xyz","yxy","zzz","xzx","yyy"]


@pytest.mark.parametrize("route",list(_routes))
def test_skipped_components_are_those_of_the_full_calculation(route,
        monkeypatch):
    # the length gauge needs a nondegenerate spectrum, so no spin there
    h = _planar_spinless() if route=="shg length" else _planar()
    comps = _components(route)
    out = _routes[route](h,comps)
    monkeypatch.setattr(kubo,"flat_axes",lambda h: []) # skip nothing
    ref = _routes[route](h,comps)
    assert list(out)==list(ref)==comps
    big = max(np.max(np.abs(ref[c])) for c in comps)
    assert big>0.
    for c in comps:
        assert out[c].shape==ref[c].shape==_es.shape
        assert out[c].dtype==ref[c].dtype
        if "z" in c: # exactly zero, in both
            assert np.all(out[c]==0.) and np.all(ref[c]==0.)
        else: assert np.max(np.abs(out[c]-ref[c])) <= 1e-12*big


@pytest.mark.parametrize("route",["shg grid","third order","injection",
        "shift"])
def test_a_single_flat_component_is_zero(route):
    """When every requested component is skipped nothing is computed, and
    a single component string still gives one array"""
    comp = "zzzz" if route=="third order" else "zzz"
    out = _routes[route](_planar(),comp)
    assert isinstance(out,np.ndarray) and out.shape==_es.shape
    assert np.all(out==0.)


def test_buckled_cell_keeps_its_z_components(monkeypatch):
    """The buckled cell has bonds along z, so its z components are
    computed, and they are not small"""
    h = _buckled()
    comps = ["zzz","zxx","xxz","yyy","xxy"]
    out = _routes["shg grid"](h,comps)
    zmax = max(np.max(np.abs(out[c])) for c in comps if "z" in c)
    assert zmax > 1e-2*max(np.max(np.abs(out[c])) for c in comps)
    monkeypatch.setattr(kubo,"flat_axes",lambda h: [2]) # wrongly flat
    wrong = _routes["shg grid"](h,comps)
    assert np.all(wrong["zzz"]==0.) # what a skip keyed on the lattice gives
