"""The gap of h.get_gap() does not depend on whether the Hamiltonian is
stored dense or sparse.

The case is a honeycomb 3x3 supercell with a sublattice imbalance 0.5 and
an onsite energy 0.3, so the bands are 0.3 +- sqrt(0.25 + |f(k)|^2): the
valence top is at -0.2, the conduction bottom at 0.8 and the gap is 1.0,
with zero energy off the middle of the gap. The sparse path once looked
only at the three states nearest to zero, which at some k are all valence
states, and took the missing conduction state there as a band edge at 0.
"""

import numpy as np

from pyqula import geometry


def test_sparse_and_dense_gap_agree():
    g = geometry.honeycomb_lattice().get_supercell(3)
    h = g.get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.5)
    h.add_onsite(0.3)
    hs = h.copy()
    hs.turn_sparse()
    assert hs.is_sparse and not h.is_sparse
    gd = h.get_gap()
    gs = hs.get_gap()
    assert abs(gd - 1.0) < 1e-6  # the analytic gap
    assert abs(gs - gd) < 1e-6


def test_gap_refuses_when_one_side_is_empty():
    """With every state above zero energy (a two-site chain with onsite 5)
    the valence edge does not exist, and the dense path once returned the
    distance of the lowest state to zero as a gap. Both paths refuse"""
    import pytest
    g = geometry.chain().get_supercell(2)
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(5.)
    hs = h.copy()
    hs.turn_sparse()
    for hi in (h, hs):
        with pytest.raises(ValueError):
            hi.get_gap()
