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


def _counting(monkeypatch):
    """Count the decimations that surface_green runs"""
    calls = []
    real = selfenergy.green_renormalization
    def counted(*args, **kwargs):
        calls.append(kwargs.get("energy"))
        return real(*args, **kwargs)
    monkeypatch.setattr(selfenergy, "green_renormalization", counted)
    return calls


def _lead():
    h = geometry.honeycomb_armchair_ribbon(3).get_hamiltonian(has_spin=True)
    h = h.get_no_multicell()
    return h.intra, h.inter


def _cap(entries):
    n = _lead()[0].shape[0]
    selfenergy.set_lead_cache(True, max_bytes=(entries+0.5)*16*n*n)


def test_a_loop_replaces_what_a_sweep_left(monkeypatch):
    """Entries of a sweep that is not repeated are never hit, so a loop
    that comes after it takes their place from its second pass on, and
    from its third pass on it does not decimate"""
    intra, inter = _lead()
    _cap(3)
    for e in [-1.5, -1.2, -0.9]: # a sweep, never repeated
        selfenergy.surface_green(intra, inter, energy=e)
    calls = _counting(monkeypatch)
    loop = [0.1, 0.4, 0.7]
    for p in range(3):
        for e in loop:
            selfenergy.surface_green(intra, inter, energy=e)
    assert calls == loop + loop # the third pass is all hits
    assert len(selfenergy._lead_cache) == 3


def test_a_loop_bigger_than_the_cache_keeps_its_first_part(monkeypatch):
    """Evicting the oldest entries would evict each one just before the
    loop comes back to it. What is kept in the first pass stays, as long
    as it is hit"""
    intra, inter = _lead()
    _cap(3)
    calls = _counting(monkeypatch)
    loop = [0.1, 0.3, 0.5, 0.7, 0.9]
    for p in range(4):
        for e in loop:
            selfenergy.surface_green(intra, inter, energy=e)
    assert calls == loop + 3*loop[3:]
    assert selfenergy._lead_cache_nbytes[0] <= selfenergy.lead_cache_bytes


def test_the_square_roots_of_gamma_are_reused(monkeypatch):
    """A second junction with the same leads takes the square roots of the
    two Gamma matrices from the cache, and gives the same didv bit for bit"""
    from pyqula import algebra
    calls = []
    real = algebra.sqrtm
    monkeypatch.setattr(algebra, "sqrtm", lambda m: calls.append(1) or real(m))
    a = [_junction(1).didv(energy=e) for e in ENERGIES]
    n = len(calls)
    b = [_junction(2).didv(energy=e) for e in ENERGIES]
    c = [_junction(1).didv(energy=e) for e in ENERGIES]
    assert n == 2*len(ENERGIES)
    assert len(calls) == n # no new square root
    # kept apart from the lead Green's functions, with a budget of their own
    assert len(selfenergy._sqrt_cache) == 2*len(ENERGIES)
    assert all(len(k) == 5 for k in selfenergy._lead_cache)
    assert a == c
    selfenergy.set_lead_cache(False)
    assert [_junction(1).didv(energy=e) for e in ENERGIES] == a
