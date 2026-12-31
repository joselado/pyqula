"""The topological invariants of an insulator need a direct gap above the
occupied bands over the whole Brillouin zone.

When two bands touch at a point that the calculation does not visit, a Chern
number on plaquettes, a winding of Wannier centers and a symmetry indicator are
still integers, and they change with the mesh or contradict a symmetry. These
states are refused, and an insulator with a small gap is not. Touching points
with a known position: the K points of the honeycomb lattice, the nodes of a
d-wave superconductor on its Fermi surface, the nodal lines of the diamond
lattice, and the transition of the Kane-Mele model at a sublattice imbalance
m = 3 sqrt(3) lambda, 0.45 for add_soc(0.1)."""

import numpy as np
import pytest

from testutils import with_semiconductor
from pyqula import geometry, topology
from pyqula.multihopping import MultiHopping
from pyqula.topologytk.directgap import smallest_direct_gap
from pyqula.topologytk.topologicalsector import split_chern


def _honeycomb(has_spin=False):
    return geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)


def _nodal_dwave():
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(-1.)
    h.add_pairing(delta=0.4, mode="nodal_dwave")
    return h


def _diamond(s):
    h = geometry.diamond_lattice_minimal().get_hamiltonian()
    h.intra = s*h.intra
    return h


def _haldane(t2, mu=0.):
    h = _honeycomb()
    h.add_haldane(t2)
    h.add_onsite(mu)
    return h


@pytest.mark.parametrize("build", [_honeycomb, _nodal_dwave])
def test_touching_bands_have_no_chern_number(build):
    """At nk=10, 20, 21 and 40 the d-wave gave 1, -2, 0 and 0, and graphene
    also changed with nk, where the time reversal of both asks for zero"""
    h = build()
    for unit in (1., 1e-4):
        for nk in (10, 20, 21, 40):
            with pytest.raises(ValueError): (unit*h).get_chern(nk=nk)
    for integration in ("wannier", "qtci"):
        with pytest.raises(ValueError): h.get_chern(integration=integration)


def test_a_small_gap_keeps_its_chern_number():
    """A Haldane coupling t2 opens a gap 9 t2 with the Chern number 1, also in
    another unit of energy and with the bands folded by a supercell"""
    for gap in (1e-2, 1e-3):
        h = _haldane(gap/9.)
        c = h.get_chern(write=False)
        assert abs(abs(c) - 1.) < 1e-8
        for h1 in (1e-3*h, 1e3*h, h.get_supercell(3), h.get_supercell((2, 1))):
            assert abs(h1.get_chern(write=False) - c) < 1e-8
    # a metal, with a pocket that the mesh sees, is not quantized
    c = _haldane(0.05, mu=0.7).get_chern(nk=40, write=False)
    assert 0.05 < abs(c) < 0.95


def test_two_gaps_folded_onto_the_same_plaquette():
    """In a 3 x 3 cell the two valleys fold onto Gamma. With a gap of 1e-3 the
    flux of each one is almost pi inside one plaquette of the default mesh,
    and the integer came out as 0"""
    for has_spin in (False, True):
        h = _honeycomb(has_spin=has_spin)
        h.add_haldane(1e-3/9.)
        c = h.get_supercell(3).get_chern(write=False)
        assert abs(abs(c) - (2. if has_spin else 1.)) < 1e-8


def _rashba_superconductor(D, B, mu=3., rashba=0.3):
    """Square lattice with a Rashba coupling, an exchange field B and an
    s-wave pairing D"""
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(mu)
    h.add_zeeman([0, 0, B])
    h.add_rashba(rashba)
    h.add_swave(D)
    return h


def _chern_of_the_superconductor(D, B, mu=3.):
    """Its Chern number: the gap closes only at Gamma, X, Y and M, where the
    Rashba field vanishes, and each of them with the normal level below
    sqrt(B^2-D^2) in modulus adds the winding of the field around it"""
    levels = [(4., 1), (0., -1), (0., -1), (-4., 1)]
    return sum(w for (e, w) in levels if B**2 > (e+mu)**2 + D**2)


def test_a_gap_at_the_center_of_a_plaquette():
    """The gap of the superconductor is small at M, which is the center of a
    plaquette when nk is even. The four corners are then related by the
    fourfold rotation, and their overlaps do not show the curvature inside"""
    for (D, B) in ((0.3, 0.9), (0.3, 1.0), (0.05, 1.0), (0.3, 1.1)):
        h = _rashba_superconductor(D, B)
        c = _chern_of_the_superconductor(D, B)
        for nk in (10, 11):
            assert abs(h.get_chern(nk=nk, write=False) - c) < 1e-8
        assert topology.wannier_winding(h, nk=30, nt=30, write=False) == c
    # a minimum at Gamma that a mesh of 10 points does not see, inside a
    # Fermi line with a lower gap
    (D, B, mu) = (0.15, 0.33, -3.6)
    h = _rashba_superconductor(D, B, mu)
    c = _chern_of_the_superconductor(D, B, mu)
    assert abs(h.get_chern(write=False) - c) < 1e-8
    # a small gap at M next to the Fermi line around it, and two different
    # numbers of points per direction
    (D, B, mu) = (0.08, 0.2016, 3.8076)
    h = _rashba_superconductor(D, B, mu, rashba=0.032)
    c = _chern_of_the_superconductor(D, B, mu)
    for nk in ([14, 29], [20, 45]):
        assert abs(h.get_chern(nk=nk, write=False) - c) < 1e-8
    # and the bands that touch at M, for B equal to D and the level at zero
    h = _rashba_superconductor(0.2, 0.2, 4.)
    for nk in (10, 29, [20, 45]):
        with pytest.raises(ValueError, match="gap"):
            h.get_chern(nk=nk, write=False)


def _with_levels(h, e):
    """The Hamiltonian h next to two decoupled levels at the energies +-e"""
    n = h.intra.shape[0]
    g = geometry.square_lattice().get_supercell((n+2, 1))
    out = g.get_hamiltonian(has_spin=False)
    d = {R: np.pad(np.array(m, dtype=complex), (0, 2))
         for (R, m) in h.get_multihopping().get_dict().items()}
    d[(0, 0, 0)][n:, n:] = np.diag([e, -e])
    out.set_multihopping(MultiHopping(d))
    return out


def test_a_small_gap_behind_flat_levels():
    """With two flat levels closer to the Fermi energy the direct gap is the
    same at every momentum, and it does not tell where the bands behind them
    have their small gap, or where they touch"""
    for (B, nk) in ((1.0, 10), (1.1, 11)):
        h = _with_levels(_rashba_superconductor(0.3, B), 0.02)
        c = _chern_of_the_superconductor(0.3, B)
        assert abs(h.get_chern(nk=nk, write=False) - c) < 1e-8
        assert h.get_chern(integration="wannier", nk=20, nt=20,
                           write=False) == c
    h = _with_levels(_honeycomb(), 0.02) # Dirac points behind the levels
    h.set_multihopping(MultiHopping({ # away from the points of a mesh
        R: m*np.exp(-2j*np.pi*(0.123*R[0]+0.271*R[1]))
        for (R, m) in h.get_multihopping().get_dict().items()}))
    with pytest.raises(ValueError): h.get_chern(nk=10, write=False)


def test_a_gap_at_the_center_of_a_plaquette_of_a_sector():
    """Two decoupled superconductors in one Hamiltonian, one of them
    topological. Each sector and the split between them keep their numbers"""
    parts = [_rashba_superconductor(0.3, B) for B in (0.9, 1.1)]
    h = geometry.square_lattice().get_supercell((8, 1)).get_hamiltonian(
        has_spin=False)
    dicts = [p.get_multihopping().get_dict() for p in parts]
    zero = np.zeros((4, 4))
    h.set_multihopping(MultiHopping({R: np.block(
        [[np.array(dicts[0][R]), zero], [zero, np.array(dicts[1][R])]])
        for R in dicts[0]}))
    op = np.diag([1.]*4 + [-1.]*4)
    for (s, c) in ((1., 0), (-1., 1)):
        x = topology.get_chern_operator_sector(h, operator=op, sector=s,
                                               write=False)
        assert abs(x - c) < 1e-8
    assert abs(split_chern(h, operator=op, nk=10, write=False) + 0.5) < 1e-8


def test_the_other_routes_resolve_a_small_gap():
    """The Wannier flow and the spin sectors keep the invariant of the
    Kane-Mele model up to its transition: the gap at one valley is 2e-4 for a
    sublattice imbalance just below 0.45, and it closes and opens again just
    above it"""
    for (m, c) in ((0.4499, 1), (0.4501, 0)):
        h = _haldane(0.1)
        h.add_sublattice_imbalance(m)
        assert abs(h.get_chern(integration="wannier", write=False)) == c
        h = _honeycomb(has_spin=True)
        h.add_kane_mele(0.1)
        h.add_sublattice_imbalance(m)
        assert abs(abs(h.get_spin_chern(nk=10, write=False)) - c) < 1e-8
        assert topology.z2_invariant(h, nk=20, nt=20, write=False) == 1-2*c


def test_a_gapless_chain_has_no_invariant():
    """A chain of two sites with equal bonds closes its gap at k=1/2, which
    is not a point of a mesh with an odd nk"""
    h = geometry.bichain().get_hamiltonian(has_spin=False)
    with pytest.raises(ValueError): topology.berry_phase(h, nk=21)
    with pytest.raises(ValueError): topology.winding_number(h, nk=21)


def test_symmetry_labels_do_not_make_an_insulator():
    """Without spin-orbit coupling graphene has Dirac points and the diamond
    lattice nodal lines, up to a bond three times the others, where it
    becomes a trivial insulator"""
    with pytest.raises(ValueError): _honeycomb(has_spin=True).get_parity_z2()
    h = _diamond(1.5)
    with pytest.raises(ValueError): h.get_parity_z2()
    with pytest.raises(ValueError): h.get_z4_indicator()
    with pytest.raises(ValueError): h.get_topological_invariant(nk=10, nt=10)
    assert _diamond(3.5).get_parity_z2() == (0, (0, 0, 0))


def test_the_gap_of_the_kane_mele_model():
    """The touching at K, (1/3,1/3), is not on the 26 x 26 mesh. It is found
    also next to a decoupled layer with a small gap at Gamma, 0.1, which holds
    the lowest gaps of the mesh"""
    def kane_mele(m):
        h = geometry.honeycomb_lattice().get_hamiltonian(tij=[1., 0.])
        h.add_soc(0.1)
        h.add_sublattice_imbalance(m)
        return h
    for f in (lambda h: h, lambda h: with_semiconductor(h, 0.1, 0.03)):
        h = f(kane_mele(0.45))
        nocc = h.intra.shape[0]//2
        assert smallest_direct_gap(h, nocc, below=1e-7)[0] < 1e-7
        with pytest.raises(ValueError): h.get_topological_invariant()
        # gap 0.02, on the topological side, in a unit where it is 2e-8
        h = f(kane_mele(0.44))
        gap = smallest_direct_gap(h, nocc, below=0.02-1e-6)[0]
        assert abs(gap - 0.02) < 1e-5
        assert (1e-6*h).get_topological_invariant() == -1


def test_a_small_pairing_does_not_hide_the_nodes():
    """With a small d-wave pairing the gap is a narrow valley along the Fermi
    line, and no point of the mesh is a valley of the gap close to a node.
    At nk=20 this superconductor had the Chern number 2, and its time reversal
    asks for zero"""
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(-2.2)
    h.add_pairing(delta=0.003, mode="nodal_dwave")
    for nk in (10, 20, 21):
        with pytest.raises(ValueError): h.get_chern(nk=nk)


def test_all_the_routes_give_the_same_number():
    """The grid, a mesh given by hand and the spin sectors agree at a gap of
    1e-3 folded in a 3 x 3 cell, where a mesh of 10 x 10 points folds the flux"""
    from pyqula import klist
    from pyqula.topologytk.topologicalsector import (
        get_chern_operator_sector, get_chern_operator_sign_sector)
    h = _honeycomb()
    h.add_haldane(1e-3/9.)
    h = h.get_supercell(3)
    c = h.get_chern(write=False)
    kmesh = klist.kmesh(2, nk=10)
    assert abs(h.get_chern(kmesh=kmesh, write=False) - c) < 1e-8
    h = _honeycomb(has_spin=True)
    h.add_kane_mele(1e-3/9.) # the Haldane model for each spin
    h = h.get_supercell(3)
    for get in (get_chern_operator_sector, get_chern_operator_sign_sector):
        up, dn = [get(h, "sz", s, nk=10, write=False) for s in (1, -1)]
        assert abs(abs(up) - 1.) < 1e-8 and abs(up + dn) < 1e-8
    # and without a gap no route gives a number
    h = _honeycomb(has_spin=True)
    with pytest.raises(ValueError): h.get_chern(kmesh=kmesh)
    for get in (get_chern_operator_sector, get_chern_operator_sign_sector):
        with pytest.raises(ValueError): get(h, "sz", 1, nk=10)


def test_a_flat_band_at_the_fermi_energy_is_not_occupied():
    """The flat band of the Lieb lattice stays at zero energy with a Haldane
    coupling, so there is no occupied subspace, and the sum over the mesh was
    0.12. With the Fermi energy in the gap above or below it there is one"""
    h = geometry.lieb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    for integration in ("grid", "qtci", "wannier"):
        with pytest.raises(ValueError): h.get_chern(integration=integration)
    cs = []
    for mu in (0.2, -0.2):
        h1 = h.copy()
        h1.add_onsite(mu)
        cs.append(h1.get_chern(write=False))
    assert np.allclose(np.abs(cs), 1.) # the flat band carries no Chern number
    assert abs(cs[0] - cs[1]) < 1e-8


def test_a_weyl_semimetal_has_no_chern_vector():
    """Two Weyl points at (0.2,0.3,+-1/4), away from the planes k_i = 0 where
    the vector is computed. The Chern number of a plane is 1 between them and
    0 outside, so it is not one integer of the crystal, and a mass that removes
    them makes an insulator, whose vector is defined"""
    from pyqula import multihopping
    s0, sx, sy, sz = [np.array(m, dtype=complex) for m in (
        [[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]],
        [[1, 0], [0, -1]])]
    def weyl(m):
        """sin(k1) sx + sin(k2) sy + (m - cos(k1) - cos(k2) - cos(k3)) sz, with
        k1 and k2 measured from 0.2 and 0.3"""
        h = geometry.cubic_lattice().get_supercell((1, 1, 2)).get_hamiltonian(
            has_spin=False, is_multicell=True)
        ts = {(0, 0, 0): m*sz, (1, 0, 0): -1j*sx/2-sz/2,
              (0, 1, 0): -1j*sy/2-sz/2, (0, 0, 1): -sz/2}
        for d in [d for d in ts if any(d)]:
            ts[d] = ts[d]*np.exp(-2j*np.pi*np.dot(d, [0.2, 0.3, 0.]))
            ts[tuple(-i for i in d)] = ts[d].conj().T
        h.set_multihopping(multihopping.MultiHopping(ts))
        return h
    h = weyl(2.)
    c = [topology.wannier_winding(h, nk=10, nt=10, full=True, kfix=k)
         for k in (0.05, 0.45)]
    assert sorted(np.abs(c)) == [0, 1] # one plane is still an insulator
    with pytest.raises(ValueError): topology.chern_vector(h, nk=10, nt=10)
    assert topology.chern_vector(weyl(4.), nk=10, nt=10) == (0, 0, 0)


def test_states_with_two_real_components_have_no_chern_number():
    """H = (cos k1 + 0.2 cos k2 + 1 - m) sz + sin k1 sy has the gap 2(m-0.2)
    and states with two real components, so its Berry curvature is zero. The
    phase of a closed loop of states is then exactly 0 or pi, and the sign that
    rounding gives to pi changed the Chern number to 1 or 2"""
    from pyqula import klist, multihopping
    s0, sy, sz = np.eye(2), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1.])
    def coplanar(m, has_spin=False):
        h = geometry.square_lattice().get_supercell((2, 1)).get_hamiltonian(
            has_spin=has_spin, is_multicell=True)
        ts = {(0, 0, 0): (1-m)*sz, (1, 0, 0): sz/2-1j*sy/2, (0, 1, 0): 0.1*sz}
        for d in [d for d in ts if any(d)]:
            ts[tuple(-i for i in d)] = ts[d].conj().T
        if has_spin: ts = {d: np.kron(t, s0) for (d, t) in ts.items()}
        h.set_multihopping(multihopping.MultiHopping(ts))
        return h
    for m in (0.205, 0.21, 0.23, 0.3, 0.5, 0.9, 1.5, 1.79, 1.795):
        h = coplanar(m)
        for nk in (6, 10, 11, 20):
            assert abs(h.get_chern(nk=nk, write=False)) < 1e-8
        kmesh = klist.kmesh(2, nk=10)
        assert abs(h.get_chern(kmesh=kmesh, write=False)) < 1e-8
        assert h.get_chern(integration="wannier", nk=16, nt=16,
                           write=False) == 0
        h = coplanar(m, has_spin=True) # with time reversal
        assert topology.z2_invariant(h, nk=16, nt=16, write=False) == 1
    # a stack of Chern layers: two components on the planes k1=0 and k2=0
    sx = np.array([[0, 1], [1, 0]])
    for m in (0.205, 0.21):
        h = geometry.cubic_lattice().get_supercell((2, 1, 1)).get_hamiltonian(
            has_spin=False, is_multicell=True)
        ts = {(0, 0, 0): -m*sz, (1, 0, 0): sz/2-1j*sx/2,
              (0, 1, 0): sz/2-1j*sy/2, (0, 0, 1): 0.1*sz}
        for d in [d for d in ts if any(d)]:
            ts[tuple(-i for i in d)] = ts[d].conj().T
        h.set_multihopping(multihopping.MultiHopping(ts))
        c = topology.chern_vector(h, nk=20, nt=20)
        assert c[:2] == (0, 0) and abs(c[2]) == 1


def test_green_chern_number_of_an_operator_needs_a_gap_where_it_has_weight():
    """Two decoupled honeycomb layers, written as the two spins, one a Chern
    insulator and the other one gapless. The Chern number weighted with the
    projector on the insulator is defined, and with the one on the gapless
    layer it is not, as in the plaquettes of that layer alone"""
    h = _honeycomb(has_spin=True)
    h1 = _honeycomb()
    h1.add_haldane(0.1)
    (gapped, gapless) = [x.get_multihopping().get_dict()
                         for x in (h1, _honeycomb())]
    zero = np.zeros((2, 2))
    d = {}
    for key in gapped:
        m = np.zeros((4, 4), dtype=np.complex128)
        for (i, x) in enumerate((gapped, gapless)):
            mi = x.get(key, zero)
            m[i::2, i::2] = mi.toarray() if hasattr(mi, "toarray") else mi
        d[key] = m
    h.set_multihopping(MultiHopping(d))
    kw = dict(mode="Green", nk=14, write=False)
    c = h.get_chern(operator=np.diag([1., 0., 1., 0.]), **kw)
    assert abs(c - 1.) < 1e-2
    for operator in (np.diag([0., 1., 0., 1.]), None):
        with pytest.raises(topology.GapClosedError):
            h.get_chern(operator=operator, **kw)
