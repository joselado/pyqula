"""The two branches of kappa (transporttk.kappa.generate_HT) must be the
junction itself and the same junction without pairing.

generate_HT used to rebuild a Heterostructure from its two leads only, so
the central region, a barrier, extra_delta_* and the central.py junction
were dropped, and get_kappa of any junction was the kappa of the bare
contact (future_development/bug_audit_10.md, finding 1)."""
import numpy as np
import pytest

from pyqula import geometry, heterostructures
from pyqula.transporttk import kappa as kmod
from pyqula.transporttk.central import get_central_heterostructure

E, C = 0.05, 0.3 # energy and coupling of the comparisons


def _chain(D=0., onsite=0.):
    h = geometry.chain().get_hamiltonian()
    if onsite: h.add_onsite(onsite)
    h.add_swave(D) # Nambu, with or without pairing
    return h


def _didv(ht, c=C, e=E, **kwargs):
    ht.set_coupling(c) # on the object: the copy of a 2D junction does not
                       # carry its coupling to the k-slices
    return ht.didv(energy=e, **kwargs)


def _junctions(D):
    """The junctions of the record, with pairing D on the right lead"""
    hN, hS, hB = _chain(), _chain(D), _chain(onsite=1.5)
    out = {}
    out["bare"] = heterostructures.build(hN, hS)
    out["barrier"] = heterostructures.build(hN, hS, central=[hB])
    out["three barriers"] = heterostructures.build(hN, hS, central=[hB, hB, hB])
    out["extra_delta"] = heterostructures.build(hN, hS)
    out["extra_delta"].extra_delta_right = 1e-2
    g0 = geometry.chain().supercell(6); g0.dimensionality = 0
    hc = g0.get_hamiltonian(); hc.add_onsite(0.5)
    out["central.py"] = get_central_heterostructure(hc, right=_chain(D))
    for ht in out.values(): ht.delta = 1e-5
    return out


@pytest.mark.parametrize("name", ["bare", "barrier", "three barriers",
                                  "extra_delta", "central.py"])
def test_the_two_branches_are_the_junction_with_and_without_pairing(name):
    ht = _junctions(0.1)[name]
    normal = _junctions(0.)[name] # the same junction, built without pairing
    sc_branch = kmod.generate_HT(ht, SC=True)
    normal_branch = kmod.generate_HT(ht, SC=False)
    assert np.isclose(_didv(sc_branch), _didv(ht), rtol=1e-10)
    assert np.isclose(_didv(normal_branch), _didv(normal), rtol=1e-10)


def test_the_barrier_changes_kappa():
    hts = _junctions(0.1)
    ks = [hts[name].get_kappa(energy=0., T=0.3)
          for name in ["bare", "barrier", "three barriers"]]
    assert abs(ks[0]-ks[1]) > 1e-2 and abs(ks[0]-ks[2]) > 1e-2, ks


def test_2d_junction_keeps_its_coupling_and_drops_its_pairing():
    """The k-slices of a 2D junction must follow the coupling set on the
    branch, and the normal branch must have no pairing in any of them."""
    g = geometry.square_lattice()
    def h2d(D):
        h = g.get_hamiltonian(); h.add_onsite(1.); h.add_swave(D)
        return h
    ht = heterostructures.build(h2d(0.), h2d(0.1))
    normal = heterostructures.build(h2d(0.), h2d(0.))
    kw = dict(imode="grid", nk=4)
    sc_branch = kmod.generate_HT(ht, SC=True)
    normal_branch = kmod.generate_HT(ht, SC=False)
    for c in [0.2, 0.4]:
        assert np.isclose(_didv(sc_branch, c=c, **kw), _didv(ht, c=c, **kw),
                          rtol=1e-10)
        assert np.isclose(_didv(normal_branch, c=c, **kw),
                          _didv(normal, c=c, **kw), rtol=1e-10)
    assert not np.isclose(_didv(sc_branch, c=0.2, **kw),
                          _didv(sc_branch, c=0.4, **kw))


def test_a_junction_with_a_lead_selfenergy_function_is_refused():
    """The 1D lead to 2D superconductor junction carries its 2D lead as a
    selfenergy function, from which the pairing cannot be removed: kappa
    raises instead of being the kappa of another junction."""
    h2 = geometry.square_lattice().get_hamiltonian()
    h2.add_onsite(1.); h2.add_swave(0.1)
    ht = heterostructures.build(_chain(), h2)
    with pytest.raises(NotImplementedError, match="get_selfenergy"):
        kmod.generate_HT(ht, SC=False)
    with pytest.raises(NotImplementedError, match="get_selfenergy"):
        ht.get_kappa(energy=0.05, T=0.3)


def test_the_superconducting_branch_keeps_a_selfenergy_function():
    """A selfenergy set on the object is part of the junction, and the
    superconducting branch, a copy of the junction, keeps it."""
    ht = _junctions(0.1)["bare"]
    plain = _didv(ht)
    own = ht.get_selfenergy # the selfenergy of the leads, halved
    ht.get_selfenergy = lambda energy, **kwargs: 0.5*own(energy, **kwargs)
    assert not np.isclose(_didv(ht), plain)
    assert np.isclose(_didv(kmod.generate_HT(ht, SC=True)), _didv(ht),
                      rtol=1e-10)
