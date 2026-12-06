"""The bulk and surface operators of a flake are measured from its center.
get_bulk centered the geometry in place and took the radii from the
positions read before, so an off-center flake gave another operator, a
second call another one again, and the caller's sites moved."""
import numpy as np

from pyqula import geometry
from pyqula import algebra


def flake(shift):
    g = geometry.square_lattice().get_supercell(8)
    g.dimensionality = 0
    g.r = np.array(g.r) + np.array(shift)
    g.r2xyz()
    return g.get_hamiltonian(has_spin=False)


def bulk(h):
    return np.array(algebra.todense(h.get_operator("bulk").get_matrix()))


def test_the_bulk_of_a_flake_does_not_depend_on_where_it_sits():
    h0 = flake([0.,0.,0.]) # centered at the origin
    h0.geometry.center()
    b0 = bulk(h0)
    assert 0. < np.trace(b0).real < b0.shape[0] # some sites, not all
    for shift in [[5.,0.,0.],[-2.,3.,1.]]:
        h = flake(shift)
        r = np.array(h.geometry.r)
        b1 = bulk(h)
        b2 = bulk(h) # a second call on the same Hamiltonian
        assert np.max(np.abs(np.array(h.geometry.r)-r))==0. # not moved
        assert np.max(np.abs(b1-b0))<1e-12
        assert np.max(np.abs(b2-b0))<1e-12


def test_a_ribbon_two_rows_wide_has_no_bulk():
    """Both rows sit at an edge, so the bulk projector would be on no state
    and its DOS silently zero; it is refused, and the surface operator is
    every site"""
    import pytest
    from pyqula import ribbon
    g = ribbon.bulk2ribbon(geometry.square_lattice(), n=2)
    h = g.get_hamiltonian(has_spin=False)
    with pytest.raises(ValueError):
        h.get_operator("bulk")
    s = np.real(algebra.todense(h.get_operator("surface").get_matrix()))
    assert np.allclose(s, np.identity(s.shape[0]))
