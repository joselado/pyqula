import numpy as np

from pyqula import geometry, spectrum


def _zeeman_honeycomb():
    """A gapped, spin-split honeycomb model: the occupied and the empty
    state at a given k carry OPPOSITE <sz>, so an operator expectation
    taken from the wrong one of the two is a sign flip, not a small
    numerical difference."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    h.add_zeeman([0., 0., 0.25])
    h.add_rashba(0.2)
    return h


def test_ev2d_agrees_between_sparse_and_dense(tmp_path, monkeypatch):
    """ev2d sums an operator over EVERY occupied state, so its answer
    cannot depend on how the Hamiltonian happens to be stored. The sparse
    branch referred to an undefined `nindex` and had never run."""
    monkeypatch.chdir(tmp_path)
    h = _zeeman_honeycomb()
    hs = h.copy()
    hs.turn_sparse()
    op = h.get_operator("sz")
    spectrum.ev2d(h, nk=4, operator=[op])
    dense = np.genfromtxt("EV2D.OUT")
    spectrum.ev2d(hs, nk=4, operator=[op])
    sparse = np.genfromtxt("EV2D.OUT")
    assert np.max(np.abs(dense-sparse)) < 1e-8
