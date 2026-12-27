import numpy as np
import pytest

from pyqula import geometry, topology


def _haldane():
    """Spinful Haldane model, Chern number 2"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_haldane(0.2)
    return h


def test_mean_of_the_map_is_the_chern_number():
    """The plaquettes of the map tile its window, a whole number of zones, so
    the mean over 2 pi is the Chern number also with a gap of 0.01 and a coarse
    mesh. The window of the honeycomb lattice is a rectangle with two zones,
    and its sides are not along the reciprocal lattice vectors"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.05)
    h.add_sublattice_imbalance(4.5*0.05 - 0.005) # the gap at one valley is 0.01
    for kw in (dict(nk=20), dict(nk=21), dict(nk=[20, 30]),
               dict(nk=20, nsuper=2), dict(nk=20, reciprocal=False)):
        b = h.get_berry_curvature(write=False, **kw)[2]
        assert abs(np.mean(b)/(2*np.pi) - 1.) < 1e-8
    # a window with six zones of a supercell
    h = geometry.honeycomb_lattice().get_supercell((1, 3)
                                                   ).get_hamiltonian(has_spin=False)
    h.add_haldane(0.05)
    b = h.get_berry_curvature(nk=12, write=False)[2]
    assert abs(np.mean(b)/(2*np.pi) - 1.) < 1e-8
    # and the one of a spin sector
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_kane_mele(0.05)
    for (s, c) in ((1., 1.), (-1., -1.)):
        b = topology.get_berry_curvature_operator_sector(h, operator="sz",
                sector=s, nk=10, write=False)[2]
        assert abs(np.mean(b)/(2*np.pi) - c) < 1e-8


def test_map_is_the_kubo_curvature():
    """With a large gap and a fine mesh the flux of a plaquette over its area
    is the Kubo curvature at its center, and the skewed axes of the window do
    not change its units or its sign"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    (x, y, b) = h.get_berry_curvature(nk=50, write=False)
    (x, y, k) = h.get_berry_curvature(nk=50, mode="Green", write=False)
    assert np.max(np.abs(b - k)) < 0.06*np.max(np.abs(k))


def test_path_curvature_equals_map():
    """The curvature along a path through points of the map is the map's
    value at those points, for the Haldane model"""
    h = _haldane()
    nk = 20
    dk = 1./(2*nk)
    (kx, ky, b) = h.get_berry_curvature(nk=nk, dk=dk, write=False)
    ii = [int(np.argmax(b)), int(np.argmin(np.abs(b))), 7, 123]
    kpath = [[kx[i], ky[i], 0.] for i in ii] # Cartesian momenta of the map
    (ik, bp) = h.get_berry_curvature_path(kpath=kpath, dk=dk,
                                          reciprocal=True, write=False)
    assert len(ik) == len(ii)
    assert np.max(np.abs(bp - b[ii])) < 1e-8*np.max(np.abs(b))


def test_green_curvature_refuses_a_window():
    """A window below the spectrum holds no state, so its curvature is zero.
    The Green's function curvature takes every state below zero energy, so
    it refuses the window"""
    h = _haldane()
    kw = dict(nk=4, window=[-50., -40.], write=False)
    assert np.max(np.abs(h.get_berry_curvature(**kw)[2])) == 0.
    for f in (h.get_berry_curvature, h.get_berry_curvature_path):
        for green in (dict(mode="Green"), dict(operator="sz")):
            with pytest.raises(ValueError, match="window"):
                f(**kw, **green)


def test_sector_refuses_a_window():
    """A spin sector is the one of the states below zero energy. A window
    above the spectrum holds no state, and the sector would still give the
    curvature of its occupied states, so the two are not combined"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_kane_mele(0.1)
    kw = dict(operator=h.get_operator("sz"), nk=4, write=False)
    f = topology.get_berry_curvature_operator_sector
    assert np.max(np.abs(f(h, **kw)[2])) > 1.
    with pytest.raises(ValueError, match="window"):
        f(h, window=(5., 6.), **kw)
