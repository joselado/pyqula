"""The surface Green's functions of the leads are kept between calls
(transporttk.selfenergy.surface_green), keyed on the content of the lead
matrices. A loop over realizations of the central region then reuses them.

The oracle is the calculation with the cache off: the cache must give the
same numbers, must see a lead modified in place, and must stay within its
byte limit."""
import numpy as np
import pytest

from pyqula import geometry, heterostructures
from pyqula.transporttk import selfenergy


@pytest.fixture(autouse=True)
def _fresh_cache():
    """Every test starts and ends with an empty cache and the defaults"""
    old = (selfenergy.use_lead_cache, selfenergy.lead_cache_bytes)
    selfenergy.clear_lead_cache()
    yield
    selfenergy.set_lead_cache(*old)
    selfenergy.clear_lead_cache()


def _junction(seed):
    """A spinful ribbon junction with a disordered central region"""
    g = geometry.honeycomb_armchair_ribbon(3)
    h = g.get_hamiltonian(has_spin=True)
    h.add_rashba(0.2)
    rng = np.random.default_rng(seed)
    central = []
    for i in range(3):
        hc = h.copy()
        w = rng.random(len(g.r)) - 0.5
        hc.add_onsite(lambda r: w[np.argmin(np.sum((g.r - r)**2, axis=1))])
        central.append(hc)
    return heterostructures.build(h, h, central=central)


ENERGIES = [-0.8, 0.3, 1.1]


def _conductances(seeds):
    out = []
    for s in seeds:
        ht = _junction(s)
        out.append([ht.didv(energy=e) for e in ENERGIES]
                   + [ht.landauer(e) for e in ENERGIES])
    return np.array(out)


def test_cache_gives_the_conductance_without_cache():
    selfenergy.set_lead_cache(False)
    ref = _conductances([1, 2, 3])
    selfenergy.set_lead_cache(True)
    new = _conductances([1, 2, 3]) # the second and third reuse the leads
    assert len(selfenergy._lead_cache) > 0
    assert np.allclose(new, ref, rtol=1e-12, atol=1e-14)


def test_a_lead_modified_in_place_is_not_taken_from_the_cache():
    ht = _junction(1)
    s0 = ht.get_selfenergy(0.3, lead=0)
    ht.left_intra = ht.left_intra + 0.4*np.identity(ht.left_intra.shape[0])
    s1 = ht.get_selfenergy(0.3, lead=0)
    selfenergy.set_lead_cache(False)
    ref = ht.get_selfenergy(0.3, lead=0)
    assert np.max(np.abs(s1 - s0)) > 1e-3
    assert np.allclose(s1, ref, rtol=1e-12, atol=1e-14)


def test_the_cache_keeps_within_its_limit():
    ht = _junction(1)
    n = ht.left_intra.shape[0]
    nbytes = 16*n*n # one complex surface Green's function
    selfenergy.set_lead_cache(True, max_bytes=2.5*nbytes)
    for e in np.linspace(-1., 1., 6):
        ht.get_selfenergy(e, lead=0)
    assert len(selfenergy._lead_cache) == 2
    assert selfenergy._lead_cache_nbytes[0] <= 2.5*nbytes


def test_turning_the_cache_off_empties_it():
    _junction(1).get_selfenergy(0.3, lead=0)
    assert len(selfenergy._lead_cache) > 0
    selfenergy.set_lead_cache(False)
    assert len(selfenergy._lead_cache) == 0
