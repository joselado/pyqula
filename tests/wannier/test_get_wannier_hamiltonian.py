import numpy as np
import pytest

from pyqula import geometry, islands
from pyqula.hamiltonians import Hamiltonian
from pyqula.klist import kmesh
from pyqula.multihopping import MultiHopping


def _max_band_diff(h_ref, h_wann, band_indices, ks, dim):
    """Compare h_wann's full spectrum against h_ref's band_indices-selected
    spectrum, at every k in ks (fractional, dim components used)."""
    f_ref = h_ref.get_hk_gen()
    f_wann = h_wann.get_hk_gen()
    maxdiff = 0.0
    for k in ks:
        k3 = np.zeros(3)
        k3[:dim] = np.asarray(k)[:dim]
        e_ref = np.sort(np.linalg.eigvalsh(f_ref(k3)))[list(band_indices)]
        e_wann = np.sort(np.linalg.eigvalsh(f_wann(k3)))
        maxdiff = max(maxdiff, float(np.max(np.abs(e_wann - e_ref))))
    return maxdiff


def test_ladder_lowest_band_reproduces_spectrum_exactly():
    """The symmetric ladder's lowest band is an exact, k-independent
    bonding combination (see wannierpy's examples/pyqula_ladder.py) --
    a genuine physical zero-spread case, useful as a tight correctness
    check: with cutoff=0 (keep every real-space hopping so the Fourier
    reconstruction is exact, not just approximately truncated) the
    Wannierized single-band Hamiltonian must reproduce the original
    lowest band to numerical precision at every mesh k-point."""
    g = geometry.ladder()
    h = g.get_hamiltonian(has_spin=False)
    h1 = h.get_wannier_hamiltonian(bands=[0, 0], nk=16, cutoff=0.0)

    assert h1.intra.shape == (1, 1)
    assert h1.wannier_spread_total < 1e-6

    ks = kmesh(1, nk=16)
    maxdiff = _max_band_diff(h, h1, [0], ks, dim=1)
    assert maxdiff < 1e-8


def test_gapped_honeycomb_valence_band_reproduces_spectrum():
    """A genuinely non-trivial case (dispersive valence band, no
    algebraic degeneracy to trivialize the result): a staggered
    honeycomb lattice (sublattice potential opens a gap) wannierized on
    its single valence band must reproduce that band on the
    wannierization mesh to high accuracy."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite([0.8, -0.8])

    h1 = h.get_wannier_hamiltonian(bands=[0, 0], nk=12, cutoff=0.0)
    assert h1.intra.shape == (1, 1)

    ks = kmesh(2, nk=12)
    maxdiff = _max_band_diff(h, h1, [0], ks, dim=2)
    assert maxdiff < 1e-4


def test_explicit_band_range_selects_requested_band():
    """bands=[1,1] (the upper/antibonding band of the ladder, not the
    default lowest-band choice) must wannierize *that* band, not band 0."""
    g = geometry.ladder()
    h = g.get_hamiltonian(has_spin=False)
    h1 = h.get_wannier_hamiltonian(bands=[1, 1], nk=16, cutoff=0.0)

    assert h1.wannier_band_indices == [1]
    ks = kmesh(1, nk=16)
    maxdiff = _max_band_diff(h, h1, [1], ks, dim=1)
    assert maxdiff < 1e-8


def test_wannier_functions_reproduce_hamiltonian_at_every_mesh_kpoint():
    """wannier_functions[R][o,n] is the amplitude of Wannier function n
    (translated to cell R) on orbital o of the *original* Hamiltonian h,
    in h's own orbital basis. Physically this means W(k) := sum_R
    wannier_functions[R] * exp(-i*2*pi*R.k) must be an isometry from h's
    orbital space into the Wannierized Hamiltonian's, related to it by
    W(k)^dagger @ h(k) @ W(k) == h1(k) exactly at every mesh k-point --
    the k-space statement of <w_n,0|h|w_n',R> == h1's own hopping[R].
    (The exp(-i*2*pi*R.k) sign -- rather than the H(k)=sum_R h_R
    exp(+i*2*pi*R.k) convention used for ordinary hopping matrices --
    is the fix for issue #30: wannier_functions[R] is a direct
    substitution of pyqula's own Bloch convention |k,o> = (1/sqrt(N))
    sum_R exp(+i*2*pi*k.R)|R,o> into the Wannier-function definition, not
    a Fourier-series coefficient, so it inverts with the opposite sign.)"""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite([0.8, -0.8])
    h1 = h.get_wannier_hamiltonian(bands=[0, 0], nk=12, cutoff=0.0)

    hk_gen = h.get_hk_gen()
    hk_gen1 = h1.get_hk_gen()
    ks = kmesh(2, nk=12)
    maxerr = 0.0
    for kfrac in ks:
        k3 = np.zeros(3); k3[:2] = kfrac[:2]
        Wk = sum(m * np.exp(-1j * 2 * np.pi * np.dot(R, kfrac))
                 for R, m in h1.wannier_functions.items())
        lhs = Wk.conj().T @ hk_gen(k3) @ Wk
        rhs = hk_gen1(k3)
        maxerr = max(maxerr, float(np.max(np.abs(lhs - rhs))))
    assert maxerr < 1e-8


def _bdg_chain():
    g = geometry.chain(2)
    h = g.get_hamiltonian(has_spin=True)
    h.add_rashba(0.2)
    h.add_swave(0.3)
    return h


def test_bdg_full_manifold_is_particle_hole_symmetric_and_exact():
    """Regression test for a real bug: the electron-hole operator induced
    on the CG-converged Wannier gauge is generally *not* the naive
    band-index flip n -> num_orbitals-1-n that _enforce_particle_hole_symmetry
    used to assume (confirmed by direct construction: the two differ by
    O(1), not a small correction) -- the code now recovers the actual
    induced operator from the converged gauge instead. Full manifold
    (num_wann==num_orbitals) is the cleanest check: the raw, unsymmetrized
    reconstruction is always exact regardless of gauge, so any deviation
    here after particle-hole enforcement traces directly to the operator
    used, not to CG non-convergence or a legitimate band-selection issue."""
    h = _bdg_chain()
    n = h.intra.shape[0]
    h1 = h.get_wannier_hamiltonian(bands=[0, n - 1], nk=12, num_iter=3000, conv_tol=1e-12)

    C_wan = h1.wannier_particle_hole_operator
    assert np.max(np.abs(C_wan.conj().T @ C_wan - np.eye(n))) < 1e-8

    for m in h1.get_multihopping().get_dict().values():
        assert np.max(np.abs(C_wan @ np.conj(m) @ np.linalg.inv(C_wan) + m)) < 1e-8

    # With a genuinely covariant gauge, _enforce_particle_hole_symmetry's
    # averaging is a no-op (see its counterpart's docstring), so the
    # reconstruction stays essentially exact -- not just "small enough to
    # pass a loose bound" as it was before the identity-seed default fix.
    ks = kmesh(1, nk=12)
    assert _max_band_diff(h, h1, list(range(n)), ks, dim=1) < 1e-4


def test_bdg_band_selection_across_a_degenerate_multiplet_raises():
    """bands=[3,4] straddles two spin-degenerate multiplets of this model
    (bands {2,3} and {4,5} are each degenerate, so slicing out just {3,4}
    picks an arbitrary, non-covariant 1D cut through each) -- there is no
    well-defined electron-hole operator on that selection, and the code
    must say so rather than silently returning a wrong Hamiltonian (which
    is what it used to do before this check was added). This is the
    *pointwise* failure mode: the induced operator isn't even unitary at a
    single k, caught before the mesh-wide constancy check below runs."""
    h = _bdg_chain()
    with pytest.raises(ValueError, match="not unitary"):
        h.get_wannier_hamiltonian(bands=[3, 4], nk=12, num_iter=2000, conv_tol=1e-12)


def _nambu_lattice(g, onsite):
    """Generic Nambu model: Rashba, a tilted exchange and a finite pairing."""
    h = g.get_hamiltonian()
    h.add_rashba(0.3)
    h.add_exchange([0.1, 0.05, 0.3])
    h.add_onsite(onsite)
    h.add_swave(0.3)
    return h


def _electron_hole_violation(h1):
    """Largest element of C conj(h_R) C^-1 + h_R over the hoppings h_R"""
    C = h1.wannier_particle_hole_operator
    return max(np.max(np.abs(C @ np.conj(m) @ C.conj().T + m))
               for m in h1.get_multihopping().get_dict().values())


def test_low_energy_nambu_bands_keep_the_electron_hole_symmetry():
    """The four bands around zero energy of an ionic honeycomb superconductor,
    out of eight. The Wannier Hamiltonian has the exact energies at the mesh
    points and one electron-hole operator for all its hoppings, and between
    the mesh points its spectrum is still symmetric, E(k) = -E(-k)."""
    h = _nambu_lattice(geometry.honeycomb_lattice(), [1.0, -1.0])
    h1 = h.get_wannier_hamiltonian(bands=[2, 5], nk=6, cutoff=0.0)
    ks = kmesh(2, nk=6)
    assert _max_band_diff(h, h1, [2, 3, 4, 5], ks, dim=2) < 1e-10
    assert _electron_hole_violation(h1) < 1e-10
    hk = h1.get_hk_gen()
    k = np.array([0.137, 0.291, 0.0])
    assert np.allclose(np.linalg.eigvalsh(hk(k)), -np.linalg.eigvalsh(hk(-k))[::-1], atol=1e-10)


@pytest.mark.parametrize("lattice, onsite", [("square", 3.0), ("triangular", 4.0)])
def test_nambu_wannier_functions_do_not_depend_on_the_starting_pair(lattice, onsite):
    """The two bands around zero energy of a superconductor with one site,
    out of four. The default start, the pair of orbitals 1 and 2, the same pair
    rotated, and the other electron-hole pair reach the same minimal spread, with
    the exact energies at the mesh points and one electron-hole operator for all
    the hoppings.
    On the square lattice a small overlap at the start makes the path sensitive
    to the rounding, and on the triangular one the pair of orbitals 1 and 2
    leads to a saddle point, 0.5581 instead of 0.5499."""
    g = getattr(geometry, lattice + "_lattice")()
    h = _nambu_lattice(g, onsite)
    rotated = np.eye(4)[:, [1, 2]] @ np.array([[0.8, 0.6j], [0.6j, 0.8]])
    hw = [h.get_wannier_hamiltonian(bands=[1, 2], nk=8, cutoff=0.0, trial_vectors=t)
          for t in (None, rotated, np.eye(4)[:, [0, 3]])]
    ks = kmesh(2, nk=8)
    for h1 in hw:
        assert abs(h1.wannier_spread_total - hw[0].wannier_spread_total) < 1e-4
        assert _max_band_diff(h, h1, [1, 2], ks, dim=2) < 1e-6
        assert _electron_hole_violation(h1) < 1e-10


def test_default_start_does_not_stop_at_a_saddle_point():
    """The four lowest bands of a spinful kagome lattice with a higher onsite
    energy on one site. The Wannier functions that start from the orbitals
    have a symmetry that the minimum does not have, and from them alone the
    spread stops at 0.7547. The default start and one from rotated orbitals
    reach the same spread, 0.7459."""
    h = geometry.kagome_lattice().get_hamiltonian()
    h.add_rashba(0.3)
    h.add_exchange([0.1, 0.0, 0.3])
    h.add_onsite([3.0, 0.0, 0.0])
    rng = np.random.default_rng(1)
    rotation = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    spreads = [h.get_wannier_hamiltonian(bands=[0, 3], nk=6, trial_vectors=t).wannier_spread_total
               for t in (None, np.eye(6)[:, 2:] @ rotation)]
    assert abs(spreads[0] - spreads[1]) < 1e-4
    assert spreads[0] < 0.75


def test_spread_is_not_above_the_one_from_the_trial_vectors_alone():
    """A triangular superconductor whose lowest band pair has almost no gap to
    the others, on a coarse mesh. The five starts stop where the phase of a small
    overlap jumps, at a spread of 0.8 or more, and the engine goes up from there.
    From the trial vectors alone the engine reaches 0.57, and this one is returned."""
    h = geometry.triangular_lattice().get_hamiltonian()
    h.add_onsite(-1.47)
    h.add_rashba(0.38)
    h.add_exchange([-0.83, 0.40, -0.98])
    h.add_swave(0.73)
    h1 = h.get_wannier_hamiltonian(bands=[1, 2], nk=6, cutoff=0.0)
    assert h1.wannier_spread_total < 0.6
    assert _electron_hole_violation(h1) < 1e-10


def test_split_nambu_clusters_hold_both_partners():
    """auto_split_clusters on a superconductor: every cluster holds the bands
    at E and their partners at -E, so the recombined Hamiltonian is electron-hole
    symmetric and has the exact energies at the mesh points. Without iterations
    the starting functions of the separate clusters are already the better ones
    between the mesh points, so the split is used."""
    h = _nambu_lattice(geometry.chain(4), [1.2, -1.2, 2.2, -1.3])
    n = h.intra.shape[0]
    h1 = h.get_wannier_hamiltonian(bands=[2, 13], nk=8, cutoff=0.0, num_iter=0,
                                   auto_split_clusters=True, cluster_rel_tol=0.03)
    assert len(h1.wannier_clusters) > 1, "the split was not used"
    assert all(sorted(n - 1 - b for b in c) == c for c in h1.wannier_clusters)
    assert _max_band_diff(h, h1, list(range(2, 14)), kmesh(1, nk=8), dim=1) < 1e-10
    assert _electron_hole_violation(h1) < 1e-10


def test_trial_vectors_are_shared_between_the_split_clusters():
    """Two gapped bands of a three-site chain, each on its own site. The trial
    vectors are given in the wrong order, and each band has to take the one on
    its own site: the result is the one of the default start."""
    h = geometry.chain(3).get_hamiltonian(has_spin=False)
    h.add_onsite([-1.3, 1.45, 0.17])
    kw = dict(bands=[0, 1], nk=10, auto_split_clusters=True, cluster_rel_tol=0.03)
    trial_vectors = np.eye(3)[:, [2, 0]]
    h1 = h.get_wannier_hamiltonian(trial_vectors=trial_vectors, num_iter=0, **kw)
    h2 = h.get_wannier_hamiltonian(**kw)
    assert h1.wannier_clusters == h2.wannier_clusters == [[0], [1]]
    weight = [sum(np.abs(m[:, n]) ** 2 for m in h1.wannier_functions.values()) for n in range(2)]
    assert np.argmax(weight[0]) == 0 and np.argmax(weight[1]) == 2
    assert _max_band_diff(h, h1, [0, 1], kmesh(1, nk=10), dim=1) < 1e-5


def test_trial_vectors_are_shared_in_electron_hole_pairs():
    """A superconducting chain of three sites where the first and the last
    one are equal by inversion, so that their orbitals have the same weight in
    every cluster of bands. The trial vectors are pairs of electron-hole
    partners in a mixed order. A cluster that takes the partners of two
    different pairs has no electron-hole symmetric Wannier functions, so each
    pair has to go whole into one cluster. Then the recombined Hamiltonian is
    electron-hole symmetric and has the exact energies at the mesh points."""
    h = geometry.chain(3).get_hamiltonian()
    h.add_exchange([0.2, 0.1, 1.2])
    h.add_onsite([-0.7, 2.0, -0.7])
    h.add_swave(0.3)
    trial_vectors = np.eye(12)[:, [2, 9, 3, 8, 11, 0, 10, 1]]
    h1 = h.get_wannier_hamiltonian(bands=[2, 9], nk=6, cutoff=0.0, num_iter=0,
                                   trial_vectors=trial_vectors,
                                   auto_split_clusters=True, cluster_rel_tol=0.03)
    assert len(h1.wannier_clusters) > 1, "the split was not used"
    assert _max_band_diff(h, h1, list(range(2, 10)), kmesh(1, nk=6), dim=1) < 1e-10
    assert _electron_hole_violation(h1) < 1e-10


def _wrap_finite_as_fake_1d(h0, boxsize=1000.0):
    """The standard "Gamma-point-only Wannier functions of a finite
    system" trick: wrap a dimensionality=0 (molecular/island) Hamiltonian
    as dimensionality=1 with a huge lattice vector (periodic images never
    couple) and a single intracell hopping equal to the original intra
    matrix, then Wannierize with nk=1."""
    g2 = h0.geometry.copy()
    g2.dimensionality = 1
    g2.a1 = np.array([boxsize, 0.0, 0.0])
    h = Hamiltonian(g2)
    h.has_spin = h0.has_spin
    h.has_eh = getattr(h0, "has_eh", False)
    h.is_sparse = False
    h.is_multicell = True
    h.set_multihopping(MultiHopping({(0, 0, 0): np.array(h0.intra)}))
    return h


def test_bdg_island_via_gamma_point_trick_reproduces_spectrum_exactly():
    """Regression test for a real bug: islands.get_geometry's construction
    pipeline (supercell -> polygon cut -> remove_unibonded) leaves a stale
    geometry.frac_r array cached from an intermediate, larger supercell
    even after sculpt.remove/remove_sites correctly reset has_fractional
    to False (that flag reset doesn't erase the old array, and
    _particle_hole_operator read frac_r directly without checking the
    flag first, unlike every other frac_r access in this module) --
    causing a spurious "got num_orbitals=112 for 81 sites" NotImplementedError
    on a 28-site island's Nambu Hamiltonian (112 == 4*28, but frac_r's
    stale length was 81, an intermediate pre-cut supercell size). Fixed by
    using geometry.r (always current) for the site count instead, and by
    having sculpt.remove/remove_sites delete the stale frac_r array
    outright rather than just flagging it stale.

    With nk=1 there is one mesh k-point, its own partner under k -> -k."""
    g = islands.get_geometry(name="triangular", n=1.4, nedges=3)
    h0 = g.get_hamiltonian(has_spin=True)
    h0.add_rashba(0.2)
    h0.add_zeeman([0.15, 0.05, 0.2])
    h0.add_swave(0.3)
    n = h0.intra.shape[0]
    h = _wrap_finite_as_fake_1d(h0)

    mid = n // 2
    hwan = h.get_wannier_hamiltonian(bands=[mid - 1, mid], nk=1, num_iter=1000)

    e_ref = np.sort(np.linalg.eigvalsh(h0.intra))[[mid - 1, mid]]
    e_wan = np.sort(np.linalg.eigvalsh(hwan.intra))
    assert np.max(np.abs(e_ref - e_wan)) < 1e-8


def test_backfolded_supercell_bands_respect_marzari_vanderbilt_lower_bound():
    """Regression test for a real bug (GitHub issue #29): the position
    regauging (``phase``/``wrap_phase`` in ``_build_overlaps``) that
    converts pyqula's periodic-gauge eigenvector *coefficients* into
    Wannier90's "convention I" had the wrong sign. Converting the *basis
    vectors* from periodic gauge to convention I multiplies them by
    ``exp(+i2*pi*k.tau)`` -- but a coefficient picks up the *opposite*
    phase from the basis vector it multiplies (writing the same state as
    ``sum_b c_b|b>_perio = sum_b c'_b|b>_conv1`` and substituting
    ``|b>_perio = exp(-i2*pi*k.tau_b)|b>_conv1`` gives
    ``c'_b = c_b * exp(-i2*pi*k.tau_b)``), and ``C_full`` stores
    coefficients, not basis vectors. The wrong sign left the CG
    minimizing against corrupted overlap data -- innocuous-looking for
    many simple/symmetric geometries (where it happens to have no
    effect), but for a general geometry it silently inflated the
    converged spread, sometimes enormously (4x+ the true value in the
    case that exposed it: a band group with an internal exact
    degeneracy/touching point, e.g. a backfolded band in a supercell).

    Test: Wannierize a single isolated (gapped) band in a small "primitive"
    cell (spread S0, no ambiguity -- single band, nothing to get wrong
    about internal degeneracies), then a 3x supercell of the same
    geometry's bottom 3 (backfolded copies of that same band, touching at
    two points in the BZ). Marzari-Vanderbilt theory guarantees the
    gauge-invariant spread is a lower bound for *any* valid gauge of that
    3-band manifold -- and 3 copies of the single-band Wannier function,
    each merely translated (translation doesn't change a function's own
    spread), is one such valid gauge, with total spread exactly 3*S0. So
    the supercell's converged total spread must not exceed 3*S0 (up to
    normal CG/mesh convergence slack) -- and, since translation symmetry
    relates the 3 backfolded copies, their *individual* spreads should
    come out close to equal too, not wildly lopsided."""
    g = geometry.square_ribbon(3)
    g0 = g.get_supercell(3)
    g1 = g0.remove(g0.closest_index([0., 0., 0.]))  # isolated "defect" band
    g2 = g1.get_supercell(3)  # defect repeated 3x -> bands [0,1,2] touch

    h1 = g1.get_hamiltonian(has_spin=False)
    h2 = g2.get_hamiltonian(has_spin=False)

    hwan1 = h1.get_wannier_hamiltonian(bands=[0, 0], nk=16, num_iter=200)
    S0 = hwan1.wannier_spreads[0]

    hwan2 = h2.get_wannier_hamiltonian(bands=[0, 2], nk=12, num_iter=300)
    bound = 3 * S0
    assert hwan2.wannier_spread_total < 1.5 * bound  # generous CG/mesh slack
    spreads = hwan2.wannier_spreads
    assert np.max(spreads) / np.min(spreads) < 1.5  # roughly equal, not lopsided


def test_ladder_centres_sit_on_the_legs_and_follow_a_transverse_field():
    """The full manifold of a two-leg ladder with different onsite
    energies on the two legs gives Wannier functions that are the two
    orbitals, so the centres must sit on the legs, at the y of the
    orbitals, although y is not a periodic direction. The returned
    Hamiltonian then responds to a transverse electric field, an onsite
    energy linear in y, exactly as the original one does."""
    g = geometry.square_ribbon(2)
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(lambda r: 1.0 if r[1] > 0 else 0.0)
    hw = h.get_wannier_hamiltonian(bands=[0, 1], nk=8, cutoff=0.0)

    assert np.allclose(np.sort(hw.wannier_centres[:, 1]), np.sort(g.r[:, 1]), atol=1e-8)
    assert np.allclose(hw.geometry.r, hw.wannier_centres)

    field = lambda r: 0.2 * r[1]
    hE, hwE = h.copy(), hw.copy()
    hE.add_onsite(field)
    hwE.add_onsite(field)
    ks = [[x, 0.0, 0.0] for x in np.linspace(0.0, 1.0, 41)]
    assert _max_band_diff(hE, hwE, [0, 1], ks, dim=1) < 1e-8


def test_a_mesh_much_denser_along_one_direction():
    """The two lattice vectors of the honeycomb lattice are equivalent, so a
    24x2 and a 2x24 mesh give the same spread, and the energies are exact at the
    mesh points."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite([0.8, -0.8])
    h1, h2 = (h.get_wannier_hamiltonian(bands=[0, 0], nk=nk, cutoff=0.0) for nk in ([24, 2], [2, 24]))
    ks = [np.array([i / 24, j / 2, 0.0]) for i in range(24) for j in range(2)]
    assert _max_band_diff(h, h1, [0], ks, dim=2) < 1e-10
    assert abs(h1.wannier_spread_total - h2.wannier_spread_total) < 1e-7


def test_the_error_between_the_mesh_points_is_announced():
    """The energies on the mesh are exact for any mesh. Three pairs of BdG
    bands of a chain that come close to the rest need a mesh finer than
    nk=8, and the result says so"""
    g = geometry.chain(3)
    h = g.get_hamiltonian()
    h.add_rashba(0.3)
    h.add_exchange([0.1, 0.05, 0.3])
    h.add_onsite(np.array([1.3, -1.2, 0.1]))
    h.add_swave(0.3)
    with pytest.warns(UserWarning, match="between the points of the mesh"):
        coarse = h.get_wannier_hamiltonian(bands=[3, 8], nk=8)
    fine = h.get_wannier_hamiltonian(bands=[3, 8], nk=20)
    ks = [[(i+0.5)/20] for i in range(20)]
    error = _max_band_diff(h, fine, range(3, 9), ks, 1)
    assert abs(fine.wannier_interpolation_error - error) < 1e-8
    assert fine.wannier_interpolation_error \
        < 0.1*coarse.wannier_interpolation_error


def test_the_error_between_the_mesh_points_is_the_largest_one():
    """A small mass opens the Dirac points in one corner of the zone, and
    the error of the lower band is concentrated there, so every point
    halfway of a 24x24 mesh counts"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite([0.01, -0.01])
    hw = h.get_wannier_hamiltonian(bands=[0, 0], nk=24)
    ks = [[(i+0.5)/24, (j+0.5)/24, 0.] for i in range(24) for j in range(24)]
    error = _max_band_diff(h, hw, [0], ks, 2)
    assert error > 0.01
    assert abs(hw.wannier_interpolation_error - error) < 1e-8


def test_a_mesh_whose_spread_has_no_minimum_is_refused():
    """With 1, 30 and 2 k-points along the directions of diamond, or 2, 10 and
    10, the finite differences have negative weights and the minimization
    would end at a negative spread. The small negative weight of a uniform mesh
    in a triclinic cell does no harm: the bands converge with the mesh"""
    h = geometry.diamond_lattice_minimal().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(1.)
    for nk in ([1,30,2],[2,10,10]):
        with pytest.raises(ValueError,match="no minimum"):
            h.get_wannier_hamiltonian(bands=[0,0],nk=nk)
    g = geometry.diamond_lattice_minimal()
    a = np.array([[1.133,0.14,-0.121],[0.18,1.095,-0.182],[-0.238,0.207,1.321]])
    g.a1,g.a2,g.a3 = a
    g.r = np.array([[0.,0.,0.],[.45,.5,.55]])@a
    g.r2xyz()
    def tij(r1,r2):
        d = np.linalg.norm(r1-r2)
        return -np.exp(-3*(d-.8)) if 1e-3<d<1.6 else 0.
    h = g.get_hamiltonian(has_spin=False,tij=tij)
    h.add_sublattice_imbalance(2.)
    ks = np.random.RandomState(1).random((60,3))
    wannier = [h.get_wannier_hamiltonian(bands=[0,0],nk=nk) for nk in (4,6)]
    errors = [_max_band_diff(h,hw,[0],ks,3) for hw in wannier]
    assert min(hw.wannier_spread_total for hw in wannier) > 0.05
    assert errors[1] < 0.02 < errors[0] < 0.1


def test_the_wannier_functions_do_not_depend_on_the_unit_of_energy():
    """In a unit of energy 1e6 times larger the hoppings are 1e6 times
    smaller, and the Wannier functions of the valence band are the same. The
    onsite energy of one adds a rigid shift of the levels."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite([0.8, -0.8])
    h_small = 1e-6 * h
    h_small.add_onsite(1.0)
    hw, hw_small = (x.get_wannier_hamiltonian(bands=[0, 0], nk=6) for x in (h, h_small))
    assert abs(hw.wannier_spread_total - hw_small.wannier_spread_total) < 1e-6
    for R, m in hw.wannier_functions.items():
        assert np.allclose(hw_small.wannier_functions[R], m, atol=1e-6)
    f, f_small = hw.get_hk_gen(), hw_small.get_hk_gen()
    for k in ([0., 0., 0.], [1. / 3., 1. / 6., 0.], [0.13, 0.27, 0.]):
        e, e_small = (np.linalg.eigvalsh(x(k))[0] for x in (f, f_small))
        assert abs((e_small - 1.0) / 1e-6 - e) < 1e-5


def test_a_removed_site_does_not_change_the_hoppings_between_the_others():
    """A site with a very large onsite energy is a vacancy. With all the
    bands the Wannier Hamiltonian is the original one, also when the hoppings
    are much smaller than the energy of the vacancy and than one."""
    g = geometry.honeycomb_lattice().get_supercell(2)
    s = 3e-7 # unit of energy of the hoppings
    h = s * g.get_hamiltonian(has_spin=False, tij=[1.0, 0.3])
    h.add_onsite([0., 0., 0., 1., 0., 0., 0., 0.])
    hw = h.get_wannier_hamiltonian(bands=[0, 7], nk=4)
    for k in ([0.25, 0.5, 0.], [0.13, 0.27, 0.]):
        e, ew = (np.linalg.eigvalsh(x.get_hk_gen()(k))[:7] / s for x in (h, hw))
        assert np.max(np.abs(e - ew)) < 1e-5
