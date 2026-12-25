import numpy as np
import pytest

from pyqula import geometry
from pyqula import topology


def _z2(soc, mass, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # topology.z2_invariant writes *.OUT files to cwd
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    h.add_kane_mele(soc)
    if mass != 0.:
        h.add_sublattice_imbalance(mass)
    return topology.z2_invariant(h, nk=20, nt=20)


def test_z2_kane_mele_transition_at_analytic_critical_mass(tmp_path, monkeypatch):
    """The Kane-Mele model is Z2 topological for a sublattice mass below the
    known analytic critical value m_c = 3*sqrt(3)*lambda_SOC, and trivial
    above it."""
    soc = 0.05
    mc = 3 * np.sqrt(3) * soc
    z2_below = _z2(soc, 0.5 * mc, tmp_path, monkeypatch)
    z2_above = _z2(soc, 1.5 * mc, tmp_path, monkeypatch)
    assert z2_below != z2_above


def test_small_gaps_at_the_default_mesh():
    """A staggered potential without spin-orbit coupling is a trivial
    insulator however small its gap is, and with it the index changes at
    m = 4.5*l, where the gap at K closes"""
    for (l, m, z2) in [(0., 0.01, 1), (0.002, 0.015, 1), (0.005, 0.01, -1)]:
        h = geometry.honeycomb_lattice().get_hamiltonian()
        h.add_kane_mele(l)
        h.add_sublattice_imbalance(m)
        assert topology.z2_invariant(h, write=False) == z2


def test_z2_needs_kramers_pairs():
    """Without Kramers pairs the parity of the flow depends on the cell, so
    a spinless crystal and a magnetic one have a Chern number and no Z2"""
    h = geometry.honeycomb_lattice().get_supercell((2, 1)).get_hamiltonian(
        has_spin=False)
    h.add_onsite([0.1, 0.4, -0.4, 0.])
    h.set_filling(0.5)
    assert abs(h.get_topological_invariant(write=False)) < 1e-6
    hm = geometry.honeycomb_lattice().get_hamiltonian()
    hm.add_kane_mele(0.05)
    hm.add_exchange([0., 0., 0.05])
    for h0 in (h, hm):
        with pytest.raises(ValueError, match="time-reversal"):
            topology.z2_invariant(h0, write=False)
