"""A junction whose central part is replaced by the one of another."""
import pytest

from pyqula import geometry, heterostructures


@pytest.mark.parametrize("lattice, kwargs", [
    (geometry.chain, {}), (geometry.square_lattice, {"nk": 10})])
def test_a_replaced_center_is_the_junction_built_with_it(lattice, kwargs):
    """A barrier of two cells in the place of one clean cell, and of one in
    the place of two, give the conductance of the junction built that way"""
    h = lattice().get_hamiltonian()
    hb = h.copy()
    hb.add_onsite(0.7)
    def build(central):
        return heterostructures.build(h, h, central=central)
    for (old, new) in (([h], [hb, hb]), ([hb, hb], [hb])):
        ht = build(old)
        ht.replace_center(build(new))
        g = build(new).didv(energy=0.3, **kwargs)
        assert abs(ht.didv(energy=0.3, **kwargs) - g) < 1e-8
        assert abs(build(old).didv(energy=0.3, **kwargs) - g) > 1e-3


def test_a_replaced_center_brings_its_own_coupling():
    """In two dimensions the weak coupling between the central cells comes
    with the new center"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    weak = heterostructures.build(h, h, central=[h, h],
                                  coupling=lambda i, j: 0.3)
    ht = heterostructures.build(h, h, central=[h, h])
    ht.replace_center(weak)
    g = weak.didv(energy=0.3, nk=6)
    assert abs(ht.didv(energy=0.3, nk=6) - g) < 1e-8
    assert g < 0.3 # 0.83 without the weak coupling
