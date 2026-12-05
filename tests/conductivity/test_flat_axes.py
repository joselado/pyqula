"""The nonlinear conductivities skip the components with an index on an
axis where the cell has no bond (z in a planar 2D cell, y and z in a
straight chain), whose response is exactly zero. The result must be the
one of the full calculation: the same keys in the same order, the
skipped components exactly zero and the others unchanged. The check
runs on the third-order conductivity."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import conductivity
from pyqula.conductivitytk import kubo


def _planar():
    """Spinful honeycomb with Rashba, exchange and a staggered mass: no
    inversion, no time reversal, every in-plane component finite"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_rashba(0.2)
    h.add_exchange([0.,0.,0.3])
    h.add_sublattice_imbalance(0.3)
    return h


_es = np.array([0.5,1.2,2.5])
_routes = {
    "third order": lambda h,c: conductivity.nonlinear_conductivity(h,
            order=3,energies=_es,nk=4,components=c)[1],
    }


def _components(route):
    return ["xxxx","xyyx","zxxx","xxzy","yyyy"]


@pytest.mark.parametrize("route",list(_routes))
def test_skipped_components_are_those_of_the_full_calculation(route,
        monkeypatch):
    h = _planar()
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
