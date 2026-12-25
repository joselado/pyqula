import numpy as np
import pytest

from pyqula import geometry


def _honeycomb(has_spin=False):
    return geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)


@pytest.mark.parametrize("name", ["ipr"])
def test_fermi_surface_full_mode_agrees_with_eigen(name):
    """With linear=True the full (Green's function) mode applied the
    operator to the Green's function: ipr gave 100487 instead of 51.5"""
    h = _honeycomb()
    out = [h.get_fermi_surface(e=0.5, nk=8, delta=0.2, operator=name,
                               mode=mode, write=False)[-1]
           for mode in ["eigen", "full"]]
    assert np.allclose(out[0], out[1])


def test_nonlinear_operator_refuses_a_matrix():
    """The kdos in Green's function mode times "ipr" was 300 times too
    large, with no error"""
    h = _honeycomb()
    with pytest.raises(ValueError, match="not linear"):
        h.get_kdos_bands(operator="ipr", mode="green", delta=0.2, nk=3,
                         energies=np.linspace(-1, 1, 3), write=False)
    op = h.get_operator("ipr")
    w = np.ones(h.intra.shape[0])/np.sqrt(h.intra.shape[0])
    assert np.allclose(op(w), np.sum(np.abs(w)**4)*w)  # one state is fine


@pytest.mark.parametrize("g,coordinate", [
    (geometry.honeycomb_lattice(), "z coordinate")])
def test_bulk_of_a_system_with_no_width_raises(g, coordinate):
    """A monolayer has no extent along z: the bulk operator divided by
    zero, made every site bulk and the edge zero"""
    h = g.get_hamiltonian()
    for name in ["bulk", "edge"]:
        with pytest.raises(ValueError, match=coordinate):
            h.get_operator(name)


def test_bulk_and_edge_of_a_ribbon():
    h = geometry.honeycomb_zigzag_ribbon(6).get_hamiltonian()
    b = h.get_operator("bulk").get_matrix().toarray()
    e = h.get_operator("edge").get_matrix().toarray()
    assert np.allclose(b + e, np.identity(h.intra.shape[0]))
    assert 0 < np.trace(e).real < h.intra.shape[0]


def test_the_edge_is_the_outer_tenth_of_the_width():
    """In a kagome ribbon one side has more sites than the other, so the
    mean of the heights is not the middle of the width. A square ribbon has
    a mirror, also with 21 and 31 rows, where a row sits exactly at a tenth"""
    def edge(g):
        h = g.get_hamiltonian(has_spin=False)
        d = (g.y - np.min(g.y))/np.ptp(g.y)
        return d, h.get_operator("edge").get_matrix().diagonal().real
    for n in (5, 10):
        d, e = edge(geometry.kagome_ribbon(n))
        assert np.allclose(e, (d < 0.1) | (d > 0.9))
    for n in (21, 31):
        d, e = edge(geometry.square_ribbon(n))
        e = e[np.argsort(d)]
        assert np.allclose(e, e[::-1])
