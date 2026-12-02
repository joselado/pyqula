"""h.get_no_multicell() checks that the non-multicell form holds every
hopping of h. The check compares the hoppings directly
(multicell.no_multicell_mismatch) instead of rebuilding the multicell form
and subtracting the two. The oracle is that round trip."""
import numpy as np
import pytest

from pyqula import geometry, multicell


def _round_trip(h, h1):
    """The norm of the old check"""
    return (h.get_multihopping() - h1.get_multicell().get_multihopping()).norm()


def _hamiltonians():
    h = geometry.honeycomb_armchair_ribbon(3).get_hamiltonian(has_spin=True)
    h.add_rashba(0.2)
    h.add_exchange([0.1, 0.2, 0.3])
    yield h # dense, 1d
    yield h.get_supercell(3) # sparse, 1d
    h2 = geometry.triangular_lattice().get_hamiltonian()
    h2.add_onsite(lambda r: 0.3*np.sin(r[0]))
    yield h2 # 2d
    yield geometry.chain().get_hamiltonian().get_supercell(1) # one orbital


@pytest.mark.parametrize("h", list(_hamiltonians()))
def test_the_mismatch_is_zero_and_the_bands_are_kept(h):
    h = h.get_multicell()
    h1 = h.get_no_multicell()
    assert multicell.no_multicell_mismatch(h, h1) < 1e-12
    assert _round_trip(h, h1) < 1e-12
    k = [0.17, 0.31, 0.]
    a = h.get_hk_gen()(k)
    b = h1.get_hk_gen()(k)
    a = a.toarray() if hasattr(a, "toarray") else np.asarray(a)
    b = b.toarray() if hasattr(b, "toarray") else np.asarray(b)
    assert np.allclose(a, b, atol=1e-12)


def test_a_hopping_whose_opposite_is_not_its_dagger_is_refused():
    """A non-reciprocal hopping has no non-multicell form, which only
    stores one of the two directions"""
    h = geometry.chain().get_hamiltonian().get_supercell(2)
    h = h.get_multicell()
    for t in h.hopping:
        if tuple(t.dir) == (-1, 0, 0):
            t.m = 1.7*t.m # no longer the dagger of the (1,0,0) one
    h1 = multicell.turn_no_multicell(h)
    mismatch = multicell.no_multicell_mismatch(h, h1)
    assert mismatch > 1e-3
    assert np.isclose(mismatch, _round_trip(h, h1), rtol=1e-12)
    with pytest.raises(ValueError, match="non-multicell form"):
        h.get_no_multicell()
