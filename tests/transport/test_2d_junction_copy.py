"""A copy of a 2D junction is a junction of its own: its coupling and its
broadening reach its 1D junctions ht.generate(k), and not those of the
junction it was copied from.

The 1D junction at each k used to come from a function stored on the
object that read the coupling of the junction it was built for, and a
deepcopy keeps a function as it is, so set_coupling on a copy had no
effect (future_development/bug_audit_10.md, finding 1)."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import heterostructures


E = 0.5
KW = dict(energy=E, imode="grid", nk=4)


def _junction(c):
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    hr = h.copy()
    hr.add_onsite(0.4) # two different leads
    ht = heterostructures.build(h, hr)
    ht.set_coupling(c)
    return ht


def test_set_coupling_on_the_copy_changes_only_the_copy():
    ht = _junction(0.7)
    g0 = ht.didv(**KW)
    cp = ht.copy()
    cp.set_coupling(0.2)
    assert np.isclose(cp.didv(**KW), _junction(0.2).didv(**KW), rtol=1e-10)
    assert np.isclose(ht.didv(**KW), g0, rtol=1e-10) # the original is unchanged
    assert abs(cp.didv(**KW) - g0) > 1e-2 # and the coupling matters here


def test_the_copy_keeps_its_coupling_when_the_original_changes():
    ht = _junction(0.7)
    cp = ht.copy()
    g0 = cp.didv(**KW)
    assert np.isclose(g0, ht.didv(**KW), rtol=1e-10) # same coupling, same G
    ht.set_coupling(0.2)
    assert np.isclose(cp.didv(**KW), g0, rtol=1e-10)


def test_the_broadening_of_with_delta_reaches_every_k():
    ht = _junction(0.7)
    for k in [0., 0.3]:
        assert ht.with_delta(1e-2).generate(k).delta == 1e-2
        assert ht.generate(k).delta == ht.delta


def test_generate_needs_a_2d_junction():
    h = geometry.chain().get_hamiltonian(has_spin=False)
    ht = heterostructures.build(h, h)
    with pytest.raises(ValueError, match="2d junction"):
        ht.generate(0.)
