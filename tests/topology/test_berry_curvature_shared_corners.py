"""On the default mesh of mesh_chern the plaquettes share their corners, so
berry_curvature_shared_corners diagonalizes each corner once. The Wilson
loop of a plaquette does not depend on the basis of the occupied states at
its corners, so the flux of every plaquette must be the one of
berry_curvature_mesh, which diagonalizes the four corners of each
plaquette on their own, to rounding. This holds in a degenerate occupied
manifold, where the two routes get different bases from eigh, and in a
metal, where both put a zero in the same plaquettes."""
import numpy as np
import pytest

from pyqula import geometry, klist, topology
from pyqula.topologytk.berry import (berry_curvature_mesh,
        berry_curvature_shared_corners)


def _haldane():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    h.add_sublattice_imbalance(0.05)
    return h


def _spinful_supercell(onsite):
    """Spinful Haldane on a 2x2 supercell: every band is twice degenerate,
    and with an onsite shift it is a metal"""
    g = geometry.honeycomb_lattice().get_supercell(2)
    h = g.get_hamiltonian(has_spin=True)
    h.add_haldane(0.1)
    h.add_onsite(onsite)
    return h


def _fluxes(h, nk):
    """The flux of every plaquette, from both routes"""
    dk = [1./(2*nk[0]), 1./(2*nk[1])]
    area = 4.*dk[0]*dk[1]
    ks = klist.kmesh(2, nk=nk)
    old = berry_curvature_mesh(h, ks, dk=dk)*area
    new = berry_curvature_shared_corners(h, nk)*area
    return old, new


@pytest.mark.parametrize("nk", [[7, 5], [5, 7], [6, 6]])
def test_same_flux_on_a_rectangular_mesh(nk):
    """A sublattice imbalance and n1 != n2 break the symmetries that could
    hide a swap of k1 and k2 in the order of the output"""
    old, new = _fluxes(_haldane(), nk)
    assert np.max(np.abs(old - new)) < 1e-10
    assert np.max(np.abs(old)) > 1e-3 # a real test, not zeros


@pytest.mark.parametrize("onsite", [0., 0.8])
def test_same_flux_in_a_degenerate_manifold(onsite):
    old, new = _fluxes(_spinful_supercell(onsite), [6, 6])
    assert np.max(np.abs(old - new)) < 1e-10
    assert np.array_equal(old == 0., new == 0.) # the same zeroed plaquettes
    if onsite != 0.: assert np.sum(old == 0.) > 0 # the metal does zero some


def test_mesh_chern_takes_the_shared_corners():
    """mesh_chern with the default mesh and dk gives the Chern number of
    the four-corner route, which it takes for an explicit kmesh"""
    h = _haldane()
    nk = 8
    c = topology.mesh_chern(h, nk=nk, write=False)
    c0 = topology.mesh_chern(h, kmesh=klist.kmesh(2, nk=nk), write=False)
    assert abs(c - 1.) < 1e-10
    assert abs(c - c0) < 1e-10
