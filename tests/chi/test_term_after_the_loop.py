"""A dressed response belongs to the state of a mean-field loop, so a term
added after the loop is refused and a change of basis is not"""
import numpy as np
import pytest
from pyqula import geometry

LOOP = dict(U=4., filling=0.5, nk=6, mf="antiferro", tol=1e-8)
Q0 = dict(qpath=[[0., 0., 0.]])


def _loop(mass=0.):
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_sublattice_imbalance(mass)
    return h.get_mean_field_hamiltonian(**LOOP)


def _goldstone(h, method="tdhf"):
    return np.min(np.abs(h.get_magnon_bands(method=method, **Q0)[1]))


@pytest.mark.parametrize("method", ["tdhf", "pair", "rpa"])
def test_a_mass_added_after_the_loop_is_refused(method):
    """The mass keeps the rotation symmetry of the spin, so the magnon at q=0
    is at zero. With the mass added after the loop it was at 1.26"""
    if method != "rpa": assert _goldstone(_loop(mass=1.), method) < 0.02
    h = _loop()
    h.add_sublattice_imbalance(1.)
    with pytest.raises(ValueError, match="changed after its mean-field"):
        h.get_magnon_bands(method=method, **Q0)
    assert np.all(np.isfinite(h.get_bands()[1])) # what needs no loop goes on


def test_the_same_state_in_another_form_keeps_its_goldstone_mode():
    """A rotation of the spin, a supercell, a shift inside the gap and
    another unit of energy are the state of the loop. A shift out of the gap
    and the average of two loops are not"""
    h = _loop()
    r, s = h.copy(), h.copy()
    r.global_spin_rotation(vector=[1., 0.3, 0.], angle=0.37)
    s.add_onsite(0.2)
    for h1 in (r, s, h.get_supercell(2), 2.*h, 2.*h - h, r.get_supercell(2)):
        assert _goldstone(h1) < 0.02
    out = h.copy()
    out.add_onsite(2.)
    for h1 in (out, 0.5*(h + _loop(mass=1.))):
        with pytest.raises(ValueError, match="changed after its mean-field"):
            h1.get_magnon_bands(method="tdhf", **Q0)
