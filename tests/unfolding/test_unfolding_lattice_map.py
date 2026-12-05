"""The unfolding map of a supercell that carries no record of how it was
built, and of a supercell of a supercell.

Without a record the map used to be guessed as a diagonal supercell, and on
the det-5 cell [[2,1,0],[-1,2,0],[0,0,1]] of the honeycomb lattice the
guess diag(2,3,1) matched every site, so the weights came out 3.85 and 0.64
instead of 5 and 0, with no error. The map is now read from the lattice
vectors, A = M A0, and the positions. A supercell of a supercell keeps its
record with respect to the first cell, so it unfolds to it.

The invariant in every test: at a kpoint of the primitive zone, the states
of the supercell with the primitive energies carry the weight N_c, the
number of primitive cells in the supercell, and all the others carry none.
"""

import numpy as np
import pytest

from pyqula import geometry
from pyqula.unfolding import get_supercell_map

MN = np.array([[2, 1, 0], [-1, 2, 0], [0, 0, 1]])  # det 5
K0 = np.array([0.21, 0.13, 0.])  # generic kpoint, primitive reduced units


def _unfolded(h, Mtot, **kwargs):
    """Energies and unfolded weights of h at the primitive kpoint K0"""
    op = h.get_operator("unfold", **kwargs)
    kS = np.array(Mtot) @ K0
    hk = h.get_hk_gen()(kS)
    hk = hk.toarray() if hasattr(hk, "toarray") else np.array(hk)
    es, ws = np.linalg.eigh(hk)
    return es, op.expectation_columns(ws, k=kS)


def _check_weights(es, w, nc, h0):
    """Weight nc on the primitive energies, zero elsewhere"""
    e0 = np.linalg.eigvalsh(np.array(h0.get_hk_gen()(K0)))
    on = w > nc / 2.
    assert np.allclose(w[on], nc, atol=1e-8)
    assert np.allclose(w[~on], 0., atol=1e-8)
    assert np.allclose(np.sort(es[on]), np.sort(e0), atol=1e-8)


def test_nondiagonal_supercell_without_record():
    """The map from the lattice vectors gives the builder's M, the same
    primitive sites, and replicas that differ by one global vector"""
    g0 = geometry.honeycomb_lattice()
    gs = g0.get_supercell(MN.tolist(), store_primal=True)
    rep, pri = gs.supercell_replica.copy(), gs.supercell_primal_index.copy()
    gs.supercell_replica = None  # as a geometry read from a file
    M, rep2, pri2 = get_supercell_map(gs, g0)
    assert np.array_equal(M, MN)
    assert np.array_equal(pri2, pri)
    assert np.all(rep2 - rep == (rep2 - rep)[0])
    es, w = _unfolded(gs.get_hamiltonian(), MN)
    _check_weights(es, w, 5, g0.get_hamiltonian())


def test_nondiagonal_supercell_with_vacancy_without_record():
    """A removed site leaves the weights of the record unchanged"""
    g0 = geometry.honeycomb_lattice()
    gv = g0.get_supercell(MN.tolist(), store_primal=True).remove([0])
    _, w1 = _unfolded(gv.get_hamiltonian(), MN)
    gv.supercell_replica = None
    _, w2 = _unfolded(gv.get_hamiltonian(), MN)
    assert np.allclose(w1, w2, atol=1e-10)


@pytest.mark.parametrize("store_primal", [False, True])
def test_supercell_of_a_supercell_unfolds_to_the_first_cell(store_primal):
    g0 = geometry.honeycomb_lattice()
    g1 = g0.get_supercell(2, store_primal=True)
    g2 = g1.get_supercell(MN.tolist(), store_primal=store_primal)
    assert len(g2.primal_geometry.r) == len(g0.r)
    es, w = _unfolded(g2.get_hamiltonian(), MN @ np.diag([2, 2, 1]))
    _check_weights(es, w, 20, g0.get_hamiltonian())


def test_supercell_of_a_supercell_with_explicit_primitive_cell():
    """With no primal geometry stored, g0 passed by hand"""
    g0 = geometry.honeycomb_lattice()
    g2 = g0.get_supercell(2).get_supercell(MN.tolist())
    es, w = _unfolded(g2.get_hamiltonian(), MN @ np.diag([2, 2, 1]), g0=g0)
    _check_weights(es, w, 20, g0.get_hamiltonian())


def test_hamiltonian_supercell_of_a_supercell():
    """h.get_supercell(M) of a supercell Hamiltonian unfolds to the first
    cell too"""
    g0 = geometry.honeycomb_lattice()
    h1 = g0.get_supercell(2, store_primal=True).get_hamiltonian()
    h2 = h1.get_supercell(MN.tolist())
    es, w = _unfolded(h2, MN @ np.diag([2, 2, 1]))
    _check_weights(es, w, 20, g0.get_hamiltonian())


def test_not_a_supercell_is_refused():
    """Lattice vectors that are not integer combinations of g0's"""
    g0 = geometry.honeycomb_lattice()
    g = geometry.square_lattice()
    with pytest.raises(ValueError, match="not integer combinations"):
        get_supercell_map(g, g0)
