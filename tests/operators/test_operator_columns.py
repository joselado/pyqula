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


def test_batched_unfolded_fermi_surface_matches_state_by_state():
    h, op, one = _unfold_pair()
    kw = dict(nk=6, e=0.5, delta=0.2, write=False)
    m1 = h.get_fermi_surface(operator=op, **kw)
    m2 = h.get_fermi_surface(operator=one, **kw)
    for (a, b) in zip(m1, m2):
        assert np.allclose(np.array(a), np.array(b), atol=1e-10)
    assert np.max(np.abs(np.array(m1[-1]))) > 0.  # some weight


def test_user_function_is_applied_state_by_state():
    """A function written for one state, w*v with a vector w of site
    weights, would scale the columns of a square block instead of its
    rows; it is applied to one state at a time"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    w = np.array([1., 3.])
    op = operators.Operator(lambda v, k=None: w*v)
    assert not op.columns
    (k, e, c) = h.get_bands(operator=op, nk=6, write=False)
    m = operators.Operator(np.diag(w))
    (k2, e2, c2) = h.get_bands(operator=m, nk=6, write=False)
    assert np.allclose(c, c2, atol=1e-10)
