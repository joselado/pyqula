"""An operator whose function acts on every column of a block (a matrix,
the unfolding projector) gives the expectation values of all the
eigenvectors of a kpoint in one call, and of every degenerate level in one
call. The invariant: the same numbers as state by state, which is what an
operator with columns=False does, a function given by the user included."""

import numpy as np

from pyqula import geometry, operators


def _unfold_pair():
    g0 = geometry.honeycomb_lattice()
    h = g0.get_supercell(3, store_primal=True).get_hamiltonian()
    h.add_rashba(0.2)  # spinful, so every level is a Kramers doublet
    op = h.get_operator("unfold")
    one = operators.Operator(op)
    one.columns = False  # the same projector, state by state
    return h, op, one


def test_batched_unfolded_bands_match_state_by_state():
    h, op, one = _unfold_pair()
    kpath = h.geometry.get_unfolded_kpath(nk=12)
    b1 = h.get_bands(operator=op, kpath=kpath, write=False)
    b2 = h.get_bands(operator=one, kpath=kpath, write=False)
    assert np.allclose(b1, b2, atol=1e-10)
    assert abs(np.max(b1[2]) - 9.) < 1e-8  # the full weight N_c=9


def test_a_sparse_operator_plus_a_dense_one_acts_on_a_state():
    """(A+B)w = Aw + Bw, a state, with A sparse and B dense"""
    h = geometry.chain().get_supercell(3).get_hamiltonian()
    a, b = h.get_operator("sz"), h.get_operator(np.diag(np.arange(6.)))
    w = np.random.default_rng(0).random(6)
    out = (a + b)(w)
    assert np.shape(out) == (6,)
    assert np.max(np.abs(out - a(w) - b(w))) < 1e-12
