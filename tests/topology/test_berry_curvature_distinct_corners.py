"""On the default map of h.get_berry_curvature the plaquettes of
neighbouring momenta share corners: four per corner on a square window, two
on the window of the honeycomb lattice, whose mesh is not along the reduced
axes. berry_curvature_distinct_corners diagonalizes each distinct corner
once. The Wilson loop of a plaquette does not depend on the basis of the
occupied states at its corners, so the map must be the one of
berry_curvature_mesh, which diagonalizes the four corners of every
plaquette on their own, to rounding, in an insulator and in a metal, where
both routes put a zero in the same plaquettes."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.topologytk import berry
from pyqula.topologytk.berry import (berry_curvature_mesh,
        berry_curvature_distinct_corners)


def _haldane(lattice, onsite):
    """Spinful Haldane model: every band is twice degenerate, and with an
    onsite shift it is a metal"""
    g = getattr(geometry, lattice)()
    h = g.get_hamiltonian(has_spin=True)
    h.add_haldane(0.1)
    h.add_sublattice_imbalance(0.05)
    h.add_onsite(onsite)
    return h


def _maps(h, nk, monkeypatch):
    """The map of h.get_berry_curvature, the four-corner map at the same
    momenta, and the number of corners diagonalized for the first"""
    count = [0]
    peigh = berry.peigh_bloch
    def counting_peigh(f, ks, **kwargs): # count the diagonalized corners
        count[0] += len(ks)
        return peigh(f, ks, **kwargs)
    monkeypatch.setattr(berry, "peigh_bloch", counting_peigh)
    kx, ky, new = h.get_berry_curvature(nk=nk, write=False)
    monkeypatch.setattr(berry, "peigh_bloch", peigh)
    R = np.array(h.geometry.get_k2K())
    ks = np.array([R@np.array([x, y, 0.]) for (x, y) in zip(kx, ky)])
    old = berry_curvature_mesh(h, ks, dk=1./(2*nk))
    return old, new, count[0]


@pytest.mark.parametrize("lattice,shared",
        [("honeycomb_lattice", 2), ("honeycomb_lattice_square_cell", 4)])
@pytest.mark.parametrize("nk", [9, 10])
@pytest.mark.parametrize("onsite", [0., 0.8])
def test_same_map_and_chern_number(lattice, shared, nk, onsite, monkeypatch):
    h = _haldane(lattice, onsite)
    old, new, ndiag = _maps(h, nk, monkeypatch)
    # each corner diagonalized once: about 4/shared per plaquette, plus the
    # edge of the window, instead of 4
    assert ndiag < 4*nk*nk*(1./shared + 1./nk) + 1
    area = 1./(2*nk)**2*4. # the flux of a plaquette is b times its area
    assert np.max(np.abs(old - new))*area < 1e-12
    assert np.max(np.abs(old)) > 1e-1 # a real test, not zeros
    assert abs(np.mean(old) - np.mean(new))/(2*np.pi) < 1e-12 # Chern number
    assert np.array_equal(old == 0., new == 0.) # the same zeroed plaquettes
    if onsite != 0.: assert np.sum(old == 0.) > 0 # the metal does zero some


def test_off_grid_momenta_take_the_four_corner_route():
    """A dk that does not close the plaquettes on the mesh leaves no corner
    shared, and the result is berry_curvature_mesh itself"""
    h = _haldane("honeycomb_lattice", 0.)
    ks = np.random.default_rng(3).random((20, 3))
    a = berry_curvature_distinct_corners(h, ks, dk=0.013)
    b = berry_curvature_mesh(h, ks, dk=0.013)
    assert np.array_equal(a, b)
