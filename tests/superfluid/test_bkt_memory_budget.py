"""superfluid_weight_function keeps the temperature-independent Kubo
ingredients of the mesh only within the budget memory= (GB), and
recomputes the other k-points at each temperature. The budget is a
memory choice, so D(T) and the BKT temperature must not depend on it."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.sctk import superfluidweight as sw
from pyqula.kpointstk.kmesh import kmesh


def _honeycomb_swave():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_onsite(-0.4)
    h.add_swave(0.3)
    return h


def _count_ingredients(monkeypatch):
    """Wrap _kubo_ingredients with a counter of its calls"""
    calls = [0]
    original = sw._kubo_ingredients
    def counted(ops, k):
        calls[0] += 1
        return original(ops, k)
    monkeypatch.setattr(sw, "_kubo_ingredients", counted)
    return calls


def _memory(fraction, h, nk):
    """A budget in GB holding about this fraction of the nk x nk mesh"""
    n = h.intra.shape[0] # the BdG dimension
    return fraction*nk*nk*sw._ingredient_bytes(n, 2)/1e9


@pytest.mark.parametrize("fraction", [0.5, 0.])
def test_the_weight_does_not_depend_on_the_memory_budget(monkeypatch,
        fraction):
    h = _honeycomb_swave()
    nk = 6
    ks = kmesh(2, nk=nk)
    calls = _count_ingredients(monkeypatch)
    D = sw.superfluid_weight_function(h, ks=ks)
    assert calls[0] == len(ks) # the whole mesh is cached
    calls[0] = 0
    Dlow = sw.superfluid_weight_function(h, ks=ks,
            memory=_memory(fraction, h, nk))
    ncache = calls[0]
    assert ncache < len(ks) # only part of the mesh, or none, is cached
    for T in [0., 0.02, 0.07, 0.3]:
        ref = D(T)
        assert np.max(np.abs(Dlow(T)-ref)) < 1e-12*max(1., np.max(np.abs(ref)))
    # each call of Dlow diagonalizes again the k-points left out
    assert calls[0] == ncache + 4*(len(ks)-ncache)


@pytest.mark.parametrize("fraction", [0.5, 0.])
def test_the_bkt_temperature_does_not_depend_on_the_memory_budget(
        monkeypatch, fraction):
    """through the public method, which forwards memory= down"""
    h = _honeycomb_swave()
    nk = 6
    tb = h.get_bkt_temperature(nk=nk)
    calls = _count_ingredients(monkeypatch)
    tblow = h.get_bkt_temperature(nk=nk, memory=_memory(fraction, h, nk))
    assert calls[0] > nk*nk # the low-memory path did run
    assert tb > 0.
    assert abs(tblow-tb) < 1e-12*tb


def test_a_negative_memory_budget_is_refused():
    with pytest.raises(ValueError, match="memory"):
        sw.superfluid_weight_function(_honeycomb_swave(), nk=2, memory=-1.)
