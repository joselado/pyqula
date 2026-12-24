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
import pytest

from pyqula import algebra, gap, geometry
from pyqula.algebratk import krylov


@pytest.fixture
def sparse_walk(monkeypatch):
    """Search the edges of a small sparse Hamiltonian as those of a large one,
    from the states nearest to zero"""
    monkeypatch.setattr(gap, "dense_dimension", 0)
    monkeypatch.setattr(krylov, "default_solver", "arpack")


def test_sparse_and_dense_gap_agree(sparse_walk):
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


def test_gap_refuses_when_one_side_is_empty(sparse_walk):
    """With every state above zero energy (a two-site chain with onsite 5)
    the valence edge does not exist, and the dense path once returned the
    distance of the lowest state to zero as a gap. Both paths refuse"""
    g = geometry.chain().get_supercell(2)
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(5.)
    hs = h.copy()
    hs.turn_sparse()
    for hi in (h, hs):
        with pytest.raises(ValueError):
            hi.get_gap()


def test_a_small_pocket_closes_the_gap(sparse_walk):
    """A band that crosses zero in a pocket of 0.03 % of the zone, 0.003
    deep, at a generic k makes a metal, and the gap is zero. In the gap
    between the bands at the same parameters it is 0.4811. The state nearest
    to zero on one side jumps to the next band outside of the pocket, and a
    search on that energy returned 0.484 for the metal"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_sublattice_imbalance(0.5)
    h.add_rashba(0.3)
    h.add_zeeman([0.3, 0.05, 0.1])
    assert abs(h.get_gap() - 0.48106531) < 1e-6
    he, hh = h.copy(), h.copy()
    he.add_onsite(-0.21864365199320154)  # an electron pocket
    hh.add_onsite(0.2684216582916662)  # a hole pocket
    k = [0.2953, 0.2948]  # the electron pocket, three states below zero
    es = np.linalg.eigvalsh(algebra.todense(he.get_hk_gen()(k)))
    assert np.sum(es < 0.) == 3
    hs = he.copy()
    hs.turn_sparse()
    for hi in (he, hh, hs):
        assert hi.get_gap() < 1e-6
    # the local search is right by band index, which a sparse one has not
    assert he.get_gap(robust=False) < 1e-6
    with pytest.raises(NotImplementedError):
        hs.get_gap(robust=False)


def test_a_level_at_zero_closes_the_gap(sparse_walk):
    """The open chain of three sites has levels at -sqrt(2), 0 and sqrt(2).
    The one at the Fermi level comes out at -8e-17, and the dense path once
    skipped it and returned 1.414 as the gap"""
    g = geometry.chain().get_supercell(3)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False)
    hs = h.copy()
    hs.turn_sparse()
    for hi in (h, hs):
        assert hi.get_gap() < 1e-10
