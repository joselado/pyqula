"""Wannier functions that obey a symmetry group exactly, and the quartic
spread (wanniertk/symmetricgauge.py, arXiv:2612.38492)"""
from types import SimpleNamespace

import numpy as np
import pytest

from pyqula import geometry
from pyqula.multihopping import MultiHopping
from pyqula.symmetrytk import pointgroup as pg
from pyqula.wanniertk import symmetricgauge, wannierpy
from pyqula.wanniertk import wannierize as wz

THETA = pg.time_reversal_operation()
SY = np.array([[0, -1j], [1j, 0]])
C3 = np.array([[-0.5, -np.sqrt(3) / 2, 0], [np.sqrt(3) / 2, -0.5, 0], [0, 0, 1]])
MIRROR = np.diag([1., -1., 1.])


def kane_mele(mass):
    """Honeycomb lattice with spin-orbit coupling: a Z2 insulator for a mass of
    0.1 and a trivial one for 0.5, with the electrons on the second site"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_kane_mele(-0.06 * 2 / np.sqrt(3))
    h.add_onsite([mass, -mass])
    return h


def c3v(center):
    return [pg.SymmetryOperation(C3, center=center), pg.SymmetryOperation(MIRROR, center=center)]


def hexagon(h):
    """Center of a hexagon, where C3 takes the sites to other cells"""
    return h.geometry.r[0] - np.array([1., 0., 0.])


def pair_on(site):
    """The two spins of one site of a two-site cell, as trial vectors"""
    return np.eye(4)[:, 2 * site:2 * site + 2]


def bloch_functions(hw, k):
    """W(k) from the real-space Wannier functions"""
    return sum(c * np.exp(-2j * np.pi * np.dot(R, k[:len(R)]))
               for R, c in hw.wannier_functions.items())


def constraint_error(h, hw, ops, nk, D):
    """Error of P_g W(k) = W(k') D_g for functions on one site that the
    operations map to a site of the same cell or of another one, D(c,k') the
    matrix of the compiled operation c"""
    error = 0.
    for op in ops:
        c = pg.compile_symmetry(h, op)
        for i, j in [(0, 0), (1, 0), (1, 2), (nk - 1, 1)]:
            k = np.array([i / nk, j / nk, 0.])
            moved = c.apply(k, bloch_functions(hw, k))
            image = c.k_image(k)
            error = max(error, np.max(np.abs(moved - bloch_functions(hw, image) @ D(c, image))))
    return error


def kramers_overlap(hw):
    """|<w_1|Theta w_2>|, one when the two functions are a Kramers pair"""
    theta = np.kron(np.eye(2), -1j * SY)
    return abs(sum(np.vdot(c[:, 0], theta @ c[:, 1].conj())
                   for c in hw.wannier_functions.values()))


def test_time_reversal_operation():
    h = geometry.chain().get_hamiltonian()
    h.add_rashba(0.4)
    assert pg.compile_symmetry(h, THETA) is not None
    h.add_zeeman([0.1, 0.2, 0.3])
    assert pg.compile_symmetry(h, THETA) is None
    h = kane_mele(0.5)
    group = pg.close_group(h, c3v(hexagon(h)) + [THETA])
    assert len(group) == 12
    assert sum(c.antiunitary for c in group) == 6


def test_trivial_pair_obeys_the_group_at_a_stationary_point_of_the_free_spread(monkeypatch):
    """In the trivial phase the symmetric functions are a stationary point of the
    free spread, so the engine reaches the same spread when it starts from the
    symmetric orbitals only. The free minimum is a bit lower, without the
    symmetry (0.8442 instead of 0.8448)"""
    h = kane_mele(0.5)
    ops = c3v(hexagon(h)) + [THETA]
    hw = h.get_wannier_hamiltonian(bands=[0, 1], nk=6, symmetries=ops,
                                   symmetric_functions=True)
    free = h.get_wannier_hamiltonian(bands=[0, 1], nk=6)
    monkeypatch.setattr(wz, "_NUM_RANDOM_STARTS", 0)
    stationary = h.get_wannier_hamiltonian(bands=[0, 1], nk=6)
    assert hw.wannier_converged
    assert abs(hw.wannier_spread_total - stationary.wannier_spread_total) < 1e-6
    assert 0 < hw.wannier_spread_total - free.wannier_spread_total < 1e-2
    def D(c, image): # the spin rotation, and the cell to which the site goes
        spin = c.apply(np.zeros(3), np.eye(4))[2:, 2:] # without phases at Gamma
        return spin * np.exp(-2j * np.pi * np.dot(image[:2], c.shift[1]))
    assert constraint_error(h, hw, ops, 6, D) < 1e-8


def test_constrained_minimum_is_the_one_of_the_engine():
    """In the Z2 phase the time-reversal symmetric minimum is not the free one.
    The minimizer of the Wannier90 engine, with its gradient averaged over time
    reversal, reaches the same spread from a point near this minimum"""
    nk = 6
    h = kane_mele(0.1)
    kw = dict(bands=[0, 1], nk=nk, trial_vectors=pair_on(0))
    hw = h.get_wannier_hamiltonian(symmetries=[THETA], symmetric_functions=True, cutoff=0., **kw)
    grid, lattice = wz._mp_grid(h, nk), wz._real_lattice(h)
    kpts = wz._monkhorst_pack(grid)
    minus = wz._negative_k_index(kpts)
    J = -1j * SY # Theta takes the pair (up,down) to itself with this matrix
    def average(X): # X(-k) = J conj(X(k)) J^dagger
        X = np.moveaxis(X, 2, 0)
        return np.moveaxis((X + J @ X[minus].conj() @ J.conj().T) / 2, 0, 2)
    rng = np.random.default_rng(0)
    step = 0.05 * average(rng.normal(size=(2, 2, nk ** 2)) + 1j * rng.normal(size=(2, 2, nk ** 2)))
    step = np.moveaxis(step - np.conj(np.swapaxes(step, 0, 1)), 2, 0)
    W = np.array([bloch_functions(hw, k) for k in kpts.T]) @ symmetricgauge._exponential(step)
    names, positions = ["X"] * 4, wz._orbital_positions_frac(h, 4)
    setup = wannierpy.setup("pair", grid, kpts, lattice, 4, names, positions @ lattice,
                            win_keywords={"num_wann": 2, "num_iter": 200}, backend="python")
    wz._drop_padded_self_neighbours(setup, 2)
    f = h.get_hk_gen()
    M, e, C, _ = wz._build_overlaps(f, 4, kpts, setup.nnlist, setup.nncell, 2, positions, [0, 1])
    A = np.einsum("omk,kon->mnk", C.conj(), W)
    engine = wannierpy.run("pair", setup, grid, kpts, lattice, names, positions @ lattice, M, A, e,
                           backend="python", project_gradient=average)
    assert engine.spread_total == pytest.approx(hw.wannier_spread_total, abs=1e-5)


def test_quartic_spread_of_a_kramers_pair_diverges_in_the_z2_phase():
    """In the Z2 phase there are no localized Kramers pairs: the quartic
    spread grows as the number of k-points. Without the symmetry it converges,
    to functions that are not a Kramers pair"""
    def quartic(mass, nk, **kwargs):
        return kane_mele(mass).get_wannier_hamiltonian(
            bands=[0, 1], nk=nk, functional="quartic", **kwargs)
    symmetric = dict(symmetries=[THETA], symmetric_functions=True)
    z2 = [quartic(0.1, nk, trial_vectors=pair_on(0), **symmetric) for nk in (6, 12)]
    assert z2[1].wannier_quartic_spread > 3 * z2[0].wannier_quartic_spread
    # below the one of the functions with the smallest spread, from the same start
    spread = kane_mele(0.1).get_wannier_hamiltonian(
        bands=[0, 1], nk=6, trial_vectors=pair_on(0), **symmetric)
    assert z2[0].wannier_quartic_spread < spread.wannier_quartic_spread - 0.1
    assert abs(kramers_overlap(z2[1]) - 1) < 1e-8
    trivial = quartic(0.5, 12, **symmetric)
    assert trivial.wannier_quartic_spread < 0.2 * z2[1].wannier_quartic_spread
    # spin along x on one site and along -x on the other
    broken = np.array([[1, 1, 0, 0], [0, 0, 1, -1]]).T / np.sqrt(2)
    free = quartic(0.1, 12, trial_vectors=broken)
    assert free.wannier_quartic_spread < 0.5 * z2[1].wannier_quartic_spread
    assert kramers_overlap(free) < 0.9


def test_feasibility_when_the_mesh_misses_the_obstruction():
    """The representations at K allow a pair on the site with the electrons
    and not on the other one, and nk=4 has no K point. In the lattice with
    inversion the pair at the hexagon center is excluded at Gamma"""
    h = kane_mele(0.5)
    kw = dict(bands=[0, 1], nk=4, symmetric_functions=True)
    ops = c3v(hexagon(h)) + [THETA]
    with pytest.raises(ValueError, match="0.333333"):
        h.get_wannier_hamiltonian(symmetries=ops, target_centres=[h.geometry.r[0]], **kw)
    hw = h.get_wannier_hamiltonian(symmetries=ops, target_centres=[h.geometry.r[1]], **kw)
    assert np.allclose(hw.wannier_centres, h.geometry.r[1], atol=1e-6)
    h = kane_mele(0.)
    ops = c3v(hexagon(h)) + [pg.SymmetryOperation(-np.eye(3), center=hexagon(h))]
    with pytest.raises(ValueError, match="0.0, 0.0, 0.0"):
        h.get_wannier_hamiltonian(symmetries=ops, target_centres=[hexagon(h)], **kw)


def test_the_orbitals_of_a_chain_are_always_allowed():
    """The functions of the full set of bands are the orbitals, so every chain
    with inversion symmetric onsite energies allows them. A single random map
    in the rank test refuses some of these chains by accident"""
    for seed in (9, 21, 22, 84):
        h = geometry.chain().get_supercell(8).get_hamiltonian(has_spin=False)
        v = np.random.default_rng(seed).normal(size=8)
        h.add_onsite(v + v[::-1])
        inversion = pg.SymmetryOperation(-np.eye(3), center=np.mean(h.geometry.r, axis=0))
        hw = h.get_wannier_hamiltonian(bands=[0, 7], nk=12, symmetries=[inversion, THETA],
                                       symmetric_functions=True, trial_vectors=np.eye(8))
        assert abs(hw.wannier_spread_total) < 1e-8


def test_centre_in_another_cell_gives_the_same_functions_there():
    h = kane_mele(0.5)
    kw = dict(bands=[0, 1], nk=4, symmetric_functions=True, symmetries=c3v(hexagon(h)) + [THETA])
    moved = h.geometry.r[1] + 12 * h.geometry.a1 # three times the supercell of the mesh
    here = h.get_wannier_hamiltonian(target_centres=[h.geometry.r[1]], **kw)
    there = h.get_wannier_hamiltonian(target_centres=[moved], **kw)
    assert np.allclose(there.wannier_centres, moved, atol=1e-8)
    for R, c in here.wannier_functions.items():
        assert np.allclose(there.wannier_functions[R], c, atol=1e-8)


def test_centres_and_spread_when_the_symmetry_makes_an_overlap_negative():
    """A pair at the center of a hexagon of the kagome lattice, for two bands
    that do not come from orbitals there: C2 makes some of the overlaps real and negative,
    whose phase, pi or -pi, is given by the rounding, and for nk=6 some are zero"""
    h = geometry.kagome_lattice().get_hamiltonian()
    h.add_kane_mele(0.1)
    center = np.array([1., 1. / np.sqrt(3.), 0.])
    ops = c3v(center) + [pg.SymmetryOperation(np.diag([-1., -1., 1.]), center=center), THETA]
    kw = dict(bands=[4, 5], symmetries=ops, symmetric_functions=True, target_centres=[center])
    spreads = []
    for shift in (0., 1e-14): # rounding of the positions
        with pytest.warns(UserWarning, match="not reliable"):
            hw = h.get_wannier_hamiltonian(nk=5, **{**kw, "target_centres": [center + shift]})
        assert np.allclose(hw.wannier_centres, center, atol=1e-10)
        spreads.append(hw.wannier_spread_total)
    assert abs(spreads[0] - spreads[1]) < 1e-8
    with np.errstate(all="raise", under="ignore"):
        hw = h.get_wannier_hamiltonian(nk=6, num_starts=1, functional="quartic", **kw)
    assert np.isfinite(hw.wannier_quartic_spread)


@pytest.mark.parametrize("strong_bond_in_the_cell", [True, False])
def test_dimerized_chain_has_its_function_on_the_strong_bond(strong_bond_in_the_cell):
    t1, t2 = (-1., -0.6) if strong_bond_in_the_cell else (-0.6, -1.)
    h = geometry.bichain().get_hamiltonian(has_spin=False).get_multicell()
    lower = np.array([[0, 0], [t2, 0]], dtype=complex)
    h.set_multihopping(MultiHopping({
        (0, 0, 0): np.array([[0, t1], [t1, 0]], dtype=complex), (1, 0, 0): lower,
        (-1, 0, 0): lower.T}))
    center = np.mean(h.geometry.r, axis=0)
    bonds = [center, center + h.geometry.a1 / 2]
    if not strong_bond_in_the_cell: bonds = bonds[::-1]
    kw = dict(bands=[0, 0], nk=8, symmetric_functions=True,
              symmetries=[pg.SymmetryOperation(-np.eye(3), center=center)])
    hw = h.get_wannier_hamiltonian(target_centres=[bonds[0]], **kw)
    assert np.allclose(hw.wannier_centres, bonds[0], atol=1e-8)
    with pytest.raises(ValueError):
        h.get_wannier_hamiltonian(target_centres=[bonds[1]], **kw)


def test_all_the_bands_of_the_kagome_lattice_on_the_smallest_mesh():
    """The functions of the full set of bands are the orbitals, so with the
    hoppings on the closest images two k-points per direction are enough for
    the first-neighbor model, at every momentum"""
    h = geometry.kagome_lattice().get_hamiltonian(has_spin=False)
    hw = h.get_wannier_hamiltonian(bands=[0, 2], nk=2, symmetries="auto",
                                   symmetric_functions=True)
    f, fw = h.get_hk_gen(), hw.get_hk_gen()
    for k in np.random.default_rng(0).random((4, 3)) * [1, 1, 0]:
        assert np.max(np.abs(f(k) - fw(k))) < 1e-10


def test_hamiltonian_has_the_symmetry_between_the_mesh_points():
    """Hoppings with a longer range than the mesh resolves: the Wannier
    Hamiltonian is not the original one between the mesh points, but it has
    its symmetries. The operations take sites to other cells"""
    h = geometry.honeycomb_lattice().get_hamiltonian(tij=[1., 0.4, 0.3, 0.2])
    h.add_onsite([0.5, -0.5])
    h.add_rashba(0.2)
    ops = c3v(hexagon(h)) + [THETA]
    hw = h.get_wannier_hamiltonian(bands=[0, 3], nk=2, symmetries=ops, symmetric_functions=True)
    f, fw = h.get_hk_gen(), hw.get_hk_gen()
    rng = np.random.default_rng(0)
    difference = 0.
    for c in hw.wannier_symmetries: # the functions are the orbitals
        k = rng.random(3) * [1, 1, 0]
        P, image = c.orbital_operator(k)
        H = np.asarray(fw(k))
        difference = max(difference, np.max(np.abs(H - f(k))))
        assert np.max(np.abs(fw(image) - P @ (H.conj() if c.antiunitary else H) @ P.conj().T)) < 1e-10
    assert difference > 1e-2


def test_one_symmetric_function_of_graphene_with_a_frozen_window():
    """The spread minimized over the gauge and over the subspace together is
    not above the one of the two consecutive minimizations of the engine"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    site = h.geometry.r[0]
    ops = c3v(site) + [THETA]
    kw = dict(bands=[0, 1], num_wann=1, nk=6, trial_vectors=np.eye(2)[:, :1], cutoff=0.)
    hw = h.get_wannier_hamiltonian(dis_froz_max=-1.2, symmetries=ops,
                                   symmetric_functions=True, **kw)
    engine = h.get_wannier_hamiltonian(dis_froz_max=-1.2, **kw)
    assert hw.wannier_spread_total < engine.wannier_spread_total + 1e-6
    def D(c, image): # one scalar function on a site that stays where it is
        return np.exp(-2j * np.pi * np.dot(image[:2], c.shift[0])) * np.eye(1)
    assert constraint_error(h, hw, ops, 6, D) < 1e-8
    f, fw = h.get_hk_gen(), hw.get_hk_gen()
    frozen = 0
    for k in [(i / 6, j / 6, 0.) for i in range(6) for j in range(6)]:
        e = np.linalg.eigvalsh(f(k))[0]
        if e < -1.2:
            frozen += 1
            assert abs(np.asarray(fw(k))[0, 0] - e) < 1e-10
    assert frozen > 0
    # the edge is the level at M, and the rounding would freeze some of the three
    with pytest.raises(ValueError, match="cut a degenerate group"):
        h.get_wannier_hamiltonian(dis_froz_max=-1.0, symmetries=ops,
                                  symmetric_functions=True, **kw)


def test_gradient_of_the_quartic_spread():
    """Against finite differences, for a generic step on a ring of k-points"""
    rng = np.random.default_rng(1)
    random = lambda *shape: rng.normal(size=shape) + 1j * rng.normal(size=shape)
    nk, b = 5, 2 * np.pi / 5
    index = np.arange(nk)
    mesh = SimpleNamespace(
        b=np.array([[b, 0, 0], [-b, 0, 0]]), weights=np.full(2, 1 / (2 * b ** 2)),
        neighbours=np.array([np.roll(index, -1), np.roll(index, 1)]),
        overlaps=np.eye(3) + 0.2 * random(2, nk, 3, 3))
    U = np.linalg.qr(np.eye(3, 2) + 0.3 * random(nk, 3, 2))[0]
    U = U * np.sign(np.einsum("kii->ki", U[:, :2]).real)[:, None, :] # smooth in k
    dU = random(nk, 3, 2)
    centres = np.zeros((2, 3))
    value = lambda s: symmetricgauge.localization(mesh, U + s * dU, centres, "quartic")[0]
    G = symmetricgauge.localization(mesh, U, centres, "quartic")[1]
    assert (value(1e-5) - value(-1e-5)) / 2e-5 == pytest.approx(np.vdot(G, dU).real, rel=1e-6)
