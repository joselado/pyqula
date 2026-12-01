"""real_space_chern(operator=) refuses an operator that does not commute with H.

The marker weighted by an operator is the Chern number of the sectors of
the operator only when the operator is conserved. On a Kane-Mele flake sz
commutes with H, the two spin blocks are two Haldane flakes, and the
marker weighted by sz is the marker of the up block minus that of the down
block, computed here with plain numpy from the blocks of the matrix. With a
Rashba coupling sz is not conserved, and both the dense and the KPM marker
refuse it. An operator built from H with roundoff, tanh(H) from its
eigenvectors, passes the check by orders of magnitude.
"""
import numpy as np
import pytest

from pyqula import islands
from pyqula import topology
from pyqula.operators import Operator
from pyqula.topologytk.realspace import site_areas, require_commuting, \
        COMMUTATOR_TOL


def _dense(m):
    return m.toarray() if hasattr(m, "toarray") else np.asarray(m)


def _flake(rashba=0.):
    g = islands.get_geometry(name="honeycomb", n=4, nedges=4, rot=0.0,
            clean=False)
    h = g.get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.1)
    if rashba: h.add_rashba(rashba)
    return h


def _block_marker(H, x, y):
    """Bianco-Resta marker of each orbital of a block, times the area"""
    e, U = np.linalg.eigh(H)
    assert np.min(np.abs(e)) > 1e-6 # the states below zero are well defined
    Uo = U[:, e < 0]
    P = Uo@Uo.conj().T
    A, B = P@np.diag(x)@P, P@np.diag(y)@P
    return 2*np.pi*np.diag(A@B - B@A).imag


def test_sz_marker_is_the_difference_of_the_spin_blocks():
    h = _flake()
    H = _dense(h.get_hk_gen()([0., 0., 0.]))
    up, dn = slice(0, None, 2), slice(1, None, 2)
    assert np.max(np.abs(H[up, dn])) == 0. # sz is conserved
    r = np.array(h.geometry.r)
    cu = _block_marker(H[up, up], r[:, 0], r[:, 1])
    cd = _block_marker(H[dn, dn], r[:, 0], r[:, 1])
    ref = (cu - cd)/site_areas(h.geometry)
    (_, c) = topology.real_space_chern(h, operator=h.get_operator("sz"),
            write=False)
    assert np.max(np.abs(ref)) > 1. # far from zero
    assert np.max(np.abs(c - ref)) < 1e-10
    # the KPM marker takes the same operator
    (_, ck) = topology.real_space_chern(h, operator=h.get_operator("sz"),
            write=False, mode="kpm", radius=2, npol=50)
    assert np.all(np.isfinite(ck))


@pytest.mark.parametrize("rashba", [0.1, 1e-6])
def test_sz_with_rashba_is_refused(rashba):
    h = _flake(rashba)
    sz = h.get_operator("sz")
    with pytest.raises(ValueError, match="does not commute"):
        topology.real_space_chern(h, operator=sz, write=False)
    with pytest.raises(ValueError, match="does not commute"):
        topology.real_space_chern(h, operator=sz, write=False, mode="kpm",
                radius=2, npol=50)
    with pytest.raises(ValueError, match="does not commute"):
        h.get_kpm_chern_marker(operator=sz, radius=2, npol=50)


def test_an_operator_built_from_h_passes_by_orders_of_magnitude():
    H = _dense(_flake().get_hk_gen()([0., 0., 0.]))
    e, U = np.linalg.eigh(H)
    F = U@np.diag(np.tanh(e))@U.conj().T # commutes with H up to roundoff
    ratio = np.linalg.norm(H@F - F@H)/(np.linalg.norm(H)
            *np.max(np.sum(np.abs(F), axis=1)))
    assert ratio < COMMUTATOR_TOL*1e-4, ratio
    require_commuting(H, F) # does not raise
    (_, c) = topology.real_space_chern(_flake(), operator=Operator(F),
            write=False)
    assert np.all(np.isfinite(c))
