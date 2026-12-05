import numpy as np
import pytest

from pyqula import geometry


def _haldane():
    """Spinful Haldane model, Chern number 2"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_haldane(0.2)
    return h


@pytest.mark.parametrize("model", [_haldane])
def test_mean_of_default_map_is_chern(model):
    """The mean of the default map over its window, divided by 2 pi, is the
    Chern number, on the honeycomb lattice, with two zones in the window"""
    h = model()
    C = h.get_chern(nk=40)
    assert abs(C - round(C)) < 1e-6 and round(C) != 0
    (kx, ky, b) = h.get_berry_curvature(nk=40, write=False)
    assert len(b) == 40*40
    assert abs(np.mean(b)/(2*np.pi) - C) < 1e-4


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
