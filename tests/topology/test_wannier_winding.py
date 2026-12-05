"""Chern number and Z2 invariant from the winding of the hybrid Wannier
centers, the signed number of times they cross a fixed line over the whole
Brillouin zone, or its parity over half of it (topology.wannier_winding).

The Chern branch used to raise, with the crossing count behind it marked as
wrong, and z2_wannier_centers dropped full=True, so the full flow was never
returned. The Z2 used to count crossings of the largest gap between the
centers instead, and with several occupied bands the answer changed with the
resolution. The Chern number is checked against the plaquette sum of
mesh_chern, an independent evaluation of the same integer, and both
invariants against the fact that a supercell describes the same system."""
import pytest

from pyqula import geometry
from pyqula import topology


def _haldane(t2, has_spin):
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)
    h.add_haldane(t2)
    return h


def _topological_superconductor():
    h = geometry.square_lattice().get_hamiltonian()
    h.add_rashba(0.5)
    h.add_zeeman([0., 0., 0.6])
    h.add_onsite(-3.5)
    h.add_swave(0.3)
    return h


CASES = {
    "topological superconductor": _topological_superconductor,
}


@pytest.mark.parametrize("name", list(CASES))
def test_wannier_winding_matches_the_plaquette_chern(name, tmp_path,
                                                     monkeypatch):
    monkeypatch.chdir(tmp_path)  # both routes write *.OUT files to cwd
    h = CASES[name]()
    cw = h.get_chern(integration="wannier", nk=20, nt=60)
    cg = h.get_chern(nk=30)
    assert isinstance(cw, int)
    assert abs(cg - round(cg)) < 1e-6
    assert cw == round(cg)


@pytest.mark.parametrize("n,nk", [(2, 60)])
def test_z2_does_not_depend_on_the_unit_cell(n, nk, tmp_path, monkeypatch):
    """A supercell of the Kane-Mele model is the same quantum spin Hall
    insulator, with the same single helical pair at each edge. The
    largest-gap count returned +1 for n=2 at nk=nt=60 and for n=3 at
    nk=nt=100 (and -1 for n=3 at 60)."""
    monkeypatch.chdir(tmp_path)
    g = geometry.honeycomb_lattice().get_supercell(n)
    h = g.get_hamiltonian()
    h.add_kane_mele(0.1)
    assert topology.z2_invariant(h, nk=nk, nt=nk) == -1


def test_z2_is_the_parity_of_the_half_zone_winding(tmp_path, monkeypatch):
    """The crossing count over half of the zone is an integer whose parity
    is the invariant, in both phases of the Kane-Mele model"""
    monkeypatch.chdir(tmp_path)
    for mass, z2 in [(0., -1), (1.0, 1)]:
        h = geometry.honeycomb_lattice().get_hamiltonian()
        h.add_kane_mele(0.05)
        h.add_sublattice_imbalance(mass)
        w = topology.wannier_winding(h, nk=40, nt=40, full=False)
        assert (-1)**abs(w) == z2
        assert topology.z2_wannier_winding(h, nk=40, nt=40) == z2


def test_a_metal_has_no_wannier_flow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    h = _haldane(0.1, False)
    h.shift_fermi(2.5)  # the Fermi energy inside the upper band
    with pytest.raises(ValueError, match="number of occupied states"):
        h.get_chern(integration="wannier", nk=10, nt=10)
