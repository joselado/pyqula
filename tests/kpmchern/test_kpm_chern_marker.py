"""Local Chern marker from the KPM projector (topologytk/kpmchern.py)

The marker of a site is built from the projector entries inside a ball of
radius hops around it, with positions relative to the site. Two errors
separate it from the dense Bianco-Resta marker of real_space_chern: the
ball, which the local marker of the exact projector already has, and the
Chebyshev expansion of the projector. Each one is held to its own
reference, the ball to the dense marker and the expansion to the local
marker of the exact projector on the same balls.

Measured on the Haldane flake below (984 sites, t2=0.1, bulk gap 0.9, the 84
sites within a quarter of its radius as the bulk): the largest bulk error
of the ball is 0.30, 0.12, 0.049, 0.020, 0.0079 and 0.0012 at radius 2, 3,
4, 5, 6 and 8, a factor of about 2.5 per hop, and the KPM marker differs
from the exact projector on the same balls of radius 4 by 0.39, 0.020,
2.1e-3, 2.6e-4, 4.2e-5 and 1.4e-5 at npol 10, 25, 50, 100, 200 and 400
(kpm_radius 8), and by 6.8e-3, 7.0e-4 and 3.1e-5 at kpm_radius 2, 4 and
12 (npol 200). The tolerances sit about a factor of two above those.
"""
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from pyqula import islands
from pyqula import topology
from pyqula import densitymatrix
from pyqula.kpmtk import truncation
from pyqula.topologytk import kpmchern
from pyqula.topologytk.realspace import site_areas


def _flake(t2=0.1, mass=0., n=12, spin=False):
    g = islands.get_geometry(name="honeycomb", n=n, nedges=4, rot=0.0,
            clean=False)
    h = g.get_hamiltonian(has_spin=spin)
    if t2 and not spin: h.add_haldane(t2)
    if t2 and spin: h.add_kane_mele(t2)
    if mass: h.add_sublattice_imbalance(mass)
    return h


def _core(r):
    """The sites within a quarter of the radius of the flake"""
    d2 = np.sum(np.array(r)**2, axis=1)
    return d2 < d2.max()/16.


def _exact_local(h, radius, operator=None):
    """The local marker of every site from the exact projector, restricted
    to the same balls as the KPM one"""
    m = h.get_hk_gen()([0., 0., 0.])
    P = csr_matrix(densitymatrix.occupied_projector(m).T)
    nsites = len(h.geometry.r)
    adj = truncation.site_graph([csr_matrix(h.intra)], nsites)
    op = None
    if operator is not None: op = csr_matrix(operator.get_matrix())
    c = kpmchern.local_markers(P, kpmchern._reach(adj, radius),
            np.array(h.geometry.r)[:, 0:2], m.shape[0]//nsites, op=op)
    return c/site_areas(h.geometry)


@pytest.fixture(scope="module")
def haldane():
    h = _flake()
    r, c0 = topology.real_space_chern(h, write=False)
    return h, r, c0


@pytest.fixture(scope="module")
def radius4(haldane):
    """The KPM marker at radius 4 and the exact projector on the same balls"""
    h, r, c0 = haldane
    return h.get_kpm_chern_marker(radius=4)[1], _exact_local(h, 4)


def test_whole_flake_is_the_dense_marker():
    """With the exact projector and balls that cover the flake, the local
    marker is the dense one to roundoff, which pins its sign and its
    prefactor; with operator=sz too, since sz commutes with the Kane-Mele
    Hamiltonian (with Rashba coupling it does not, and the dense marker
    then depends on the origin of the positions)"""
    h = _flake(n=4)
    _, c0 = topology.real_space_chern(h, write=False)
    assert np.allclose(_exact_local(h, 60), c0, atol=1e-10)
    h = _flake(n=4, spin=True)
    sz = h.get_operator("sz")
    _, c0 = topology.real_space_chern(h, operator=sz, write=False)
    assert np.abs(c0).max() > 1. # far from zero
    assert np.allclose(_exact_local(h, 60, operator=sz), c0, atol=1e-10)


def test_expansion_matches_exact_projector(haldane, radius4):
    """At a fixed radius the KPM marker tends to the one of the exact
    projector as the number of polynomials and the truncation grow"""
    h, r, c0 = haldane
    core = _core(r)
    ref = radius4[1]
    err = [np.abs(h.get_kpm_chern_marker(radius=4, npol=npol,
        kpm_radius=12)[1] - ref)[core].max() for npol in (50, 200)]
    assert err[0] < 5e-3 and err[1] < 1e-4
    assert np.abs(radius4[0] - ref)[core].max() < 1.5e-3 # kpm_radius 4


def test_agrees_with_dense_in_the_bulk(haldane):
    h, r, c0 = haldane
    core = _core(r)
    _, c = topology.real_space_chern(h, write=False, mode="kpm", radius=6)
    assert abs(np.mean(c0[core]) - 1.) < 1e-3
    assert np.abs(c - c0)[core].max() < 0.016


def test_trivial_mass():
    """A sublattice mass above 4.5*t2 (0.45 here; add_haldane(t2) has the
    second-neighbor amplitude (sqrt(3)/2)*t2, so the gap is 9*t2) closes
    and reopens the gap, and the bulk marker goes to zero"""
    h = _flake(t2=0.1, mass=0.9)
    r, c0 = topology.real_space_chern(h, write=False)
    _, c = h.get_kpm_chern_marker(radius=4, npol=100)
    core = _core(r)
    assert np.abs(c0[core]).max() < 1e-3
    assert np.abs(c[core]).max() < 0.04
