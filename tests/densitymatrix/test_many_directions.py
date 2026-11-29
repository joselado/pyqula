"""The density matrix of several hopping directions at once. Each k-point
gives its occupied projector P_k once, and the matrix of the direction d is
the sum over k of exp(2 pi i k.d) P_k. It must be the matrix that one
direction at a time gives, where the phase enters the kernel of each
k-point instead."""
import numpy as np

from pyqula import geometry
from pyqula.densitymatrix import (full_dm_accumulate,
        full_dm_accumulate_sparse)


DIRECTIONS = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (1, -1, 0),
        (2, 1, 0)]


def _hamiltonian():
    g = geometry.honeycomb_lattice().get_supercell(2)
    h = g.get_hamiltonian(has_spin=True)
    h.add_rashba(0.3) # complex hoppings, so the phases matter
    h.add_exchange([0.1, 0.2, 0.3])
    h.add_sublattice_imbalance(0.2)
    return h


def test_many_directions_agree_with_one_direction_at_a_time():
    h = _hamiltonian()
    together = full_dm_accumulate(h, nk=5, ds=DIRECTIONS, batch_size=7)
    assert list(together) == DIRECTIONS
    for d in DIRECTIONS:
        alone = full_dm_accumulate(h, nk=5, ds=[d], batch_size=7)[d]
        assert np.max(np.abs(together[d]-alone)) < 1e-12
    # and the onsite matrix is the one without directions
    m0 = full_dm_accumulate(h, nk=5)
    assert np.max(np.abs(together[(0, 0, 0)]-m0)) < 1e-12


def test_the_dense_directions_of_the_sparse_route_agree():
    """full_dm_accumulate_sparse computes every entry of a direction with
    many requested entries; two or more such directions share the
    projectors of each k-point"""
    h = _hamiltonian()
    n = h.intra.shape[0]
    rows, cols = np.nonzero(np.ones((n, n)))
    pairs = {d: (rows, cols) for d in DIRECTIONS}
    pairs[(3, 0, 0)] = (np.array([0, 1]), np.array([2, 0])) # a sparse one
    out = full_dm_accumulate_sparse(h, pairs, nk=5, batch_size=7)
    for d in pairs:
        alone = full_dm_accumulate(h, nk=5, ds=[d], batch_size=7)[d]
        r, c = pairs[d]
        assert np.max(np.abs(out[d][r, c]-alone[r, c])) < 1e-12
