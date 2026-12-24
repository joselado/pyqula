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

E, C = 0.05, 0.3 # energy and coupling of the comparisons


def _chain(D=0., onsite=0.):
    h = geometry.chain().get_hamiltonian()
    if onsite: h.add_onsite(onsite)
    h.add_swave(D) # Nambu, with or without pairing
    return h


def _didv(ht, c=C, e=E, **kwargs):
    ht.set_coupling(c)
    return ht.didv(energy=e, **kwargs)


def _junctions(D):
    """A junction of the record, three barriers between a normal lead and
    a lead with pairing D"""
    hN, hS, hB = _chain(), _chain(D), _chain(onsite=1.5)
    out = {}
    out["three barriers"] = heterostructures.build(hN, hS, central=[hB, hB, hB])
    for ht in out.values(): ht.delta = 1e-5
    return out


@pytest.mark.parametrize("name", ["three barriers"])
def test_the_two_branches_are_the_junction_with_and_without_pairing(name):
    ht = _junctions(0.1)[name]
    normal = _junctions(0.)[name] # the same junction, built without pairing
    sc_branch = kmod.generate_HT(ht, SC=True)
    normal_branch = kmod.generate_HT(ht, SC=False)
    assert np.isclose(_didv(sc_branch), _didv(ht), rtol=1e-10)
    assert np.isclose(_didv(normal_branch), _didv(normal), rtol=1e-10)


def test_the_branches_of_a_1d_lead_on_a_2d_superconductor():
    """Deep in the gap the transport is Andreev reflection, with twice the
    exponent of the normal junction in the tunneling regime, at the
    default broadening, whose quasiparticle current gave 1.25. Above the
    gap one electron is transferred"""
    def junction(D):
        h2 = geometry.square_lattice().get_hamiltonian()
        h2.add_onsite(1.); h2.add_swave(D)
        ht = heterostructures.build(_chain(), h2)
        return ht
    ht = junction(0.4)
    normal_branch = kmod.generate_HT(ht, SC=False)
    assert np.isclose(_didv(normal_branch), _didv(junction(0.)), rtol=1e-10)
    assert np.isclose(ht.get_kappa(energy=0.05), 2., atol=2e-3)
    assert np.isclose(ht.get_kappa(energy=0.6), 1., atol=2e-3)


def test_the_pairing_of_a_selfenergy_set_on_the_junction_is_not_removed():
    """The normal branch would keep the superconducting selfenergy, and
    kappa was 1.0000006 instead of 2.0004"""
    ht = heterostructures.build(_chain(), _chain(0.2))
    get = ht.copy().get_selfenergy
    ht.get_selfenergy = lambda energy, **kwargs: get(energy, **kwargs)
    with pytest.raises(NotImplementedError, match="get_selfenergy"):
        ht.get_kappa(energy=0.05)
