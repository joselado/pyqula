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
