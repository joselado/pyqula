"""algebra.partial_eigh, the one entry point of the partial
diagonalizations of a Hermitian matrix: whole degenerate levels for any
start vector, the completeness check, and the edges (a shift on a level, k
next to the dimension).

The matrices are spinful supercells with an onsite shift of 0.37, so that
the shift is on no level and no two levels tie at the same distance from
it; the reference is the dense diagonalization of the same matrix."""

import warnings

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from pyqula import geometry, algebra
from pyqula.algebratk import krylov


@pytest.fixture(autouse=True)
def sparse_solver(monkeypatch):
    """ARPACK for these small matrices too, where the default is dense"""
    monkeypatch.setattr(krylov, "default_solver", "arpack")


def supercell(lattice, n, k, onsite=0.37):
    g = getattr(geometry, lattice)().get_supercell(n)
    h = g.get_hamiltonian(has_spin=True)
    h.add_onsite(onsite)
    return csc_matrix(h.get_hk_gen()(k))


def reference(m, k, which, sigma=0.):
    es = np.linalg.eigvalsh(m.toarray())
    key = krylov.selections[which].key(es, sigma, 100.)
    return np.sort(es[np.argsort(-key, kind="stable")[:k]])


@pytest.mark.parametrize("lattice,n,k,kp,which", [
    ("honeycomb_lattice", 9, 12, [0., 0., 0.], "nearest"),  # 8-fold, 4-fold
    ("triangular_lattice", 6, 14, [0., 0., 0.], "below")])  # 14 of 30-fold
def test_whole_levels_for_every_start_vector(lattice, n, k, kp, which):
    m = supercell(lattice, n, kp)
    ref = reference(m, k, which)
    for seed in range(10):
        v0 = np.random.RandomState(seed).randn(m.shape[0])
        e, v = algebra.partial_eigh(m, k, sigma=0., which=which, v0=v0)
        assert np.allclose(e, ref, atol=1e-8)
        assert np.allclose(np.conjugate(v.T) @ v, np.identity(k), atol=1e-8)
        assert np.allclose(m @ v, v * e[None, :], atol=1e-8)


@pytest.mark.parametrize("which", ["nearest", "below", "above"])
def test_every_selection_matches_the_dense_diagonalization(which):
    m = supercell("square_lattice", 8, [0.11, 0.23, 0.])
    sigma = 0. if krylov.selections[which].shift else None
    e = algebra.partial_eigh(m, 10, sigma=sigma, which=which,
                             return_eigenvectors=False)
    assert np.allclose(e, reference(m, 10, which), atol=1e-8)
    assert np.all(np.diff(e) >= 0.)  # ascending


@pytest.mark.parametrize("which", ["nearest"])
def test_the_check_flags_a_missing_copy_and_passes_a_whole_set(which):
    """ARPACK at the tolerance pyqula used to use misses copies of the
    4-fold and 8-fold levels; the check sees it, and does not flag the
    right set of the dense diagonalization"""
    m = supercell("honeycomb_lattice", 9, [0., 0., 0.])
    k, sel = 12, krylov.selections[which]
    lu = krylov._Factorization(m, 0., krylov._scale(m))
    ref = reference(m, k, which)
    es, vs = algebra.arpack_eigh(m, k=k, which=sel.arpack, sigma=0., tol=1e-5)
    assert np.max(np.abs(es - ref)) > 1e-3  # wrong, as it used to be
    assert krylov._missing_state(m, es, vs, k, sel, 0., lu,
                                 krylov._scale(m), seed=1) is not None
    es, vs = np.linalg.eigh(m.toarray())
    key = sel.key(es, 0., 100.)
    keep = np.sort(np.argsort(-key, kind="stable")[:k])
    assert krylov._missing_state(m, es[keep], vs[:, keep], k, sel, 0., lu,
                                 krylov._scale(m), seed=1) is None


def test_a_shift_exactly_on_a_level_is_moved():
    """A zero pivot (an exactly singular H - sigma) used to raise inside
    scipy; the shift is now always moved, see the test below for a level on
    it up to rounding"""
    m = csc_matrix(np.diag(np.arange(-20., 21.)))  # a level at 0
    e = algebra.partial_eigh(m, 5, sigma=0., return_eigenvectors=False)
    assert np.allclose(np.sort(np.abs(e)), [0., 1., 1., 2., 2.])
    e = algebra.partial_eigh(m, 3, sigma=0., which="below",
                             return_eigenvectors=False)
    assert np.allclose(e, [-2., -1., 0.])


def test_a_shift_on_a_level_up_to_rounding():
    """An onsite energy added as 0.1 and then 0.2 puts the 8-fold level at
    0.30000000000000004: with sigma=0.3 the pivot is not zero, and before
    the shift was always moved ARPACK raised or returned the level split
    by the sign of its rounding. The states below the shift count the
    level on the shift, as the moved shift of the solver counts it"""
    g = geometry.honeycomb_lattice().get_supercell(6)
    h = g.get_hamiltonian(has_spin=True)
    h.add_onsite(0.1)
    h.add_onsite(0.2)
    m = csc_matrix(h.get_hk_gen()([0., 0., 0.]))
    for k in (4, 12):
        e = algebra.partial_eigh(m, k, sigma=0.3, which="below",
                                 solver="arpack", return_eigenvectors=False)
        assert np.allclose(e, reference(m, k, "below", 0.3 + 1e-6), atol=1e-8)


def test_a_level_split_into_close_copies_and_a_level_across_the_shift():
    """Near a point of symmetry a level splits into copies 1e-8 apart. With
    k cutting the copies, ARPACK at its machine precision did not converge
    in 10000 restarts: six copies of the metallic honeycomb 3x3 supercell
    (a Krylov space of 4 vectors for one state), and thirty of the
    triangular 6x6 supercell (also with a space of 20 vectors). With a
    level just below the shift of "above", 1e-11 to 1e-10 away, the
    rounding of the solve along it was the size of the margin of the
    check, which then did not converge and warned. With a level 1e-15
    below the moved shift of "above" the check raised for a state that is
    not there, as in bug audit 12.
    A real matrix went to the real driver of ARPACK, which with the shift
    on a 4-fold level returned vectors that span no invariant subspace.
    The states are those of the dense diagonalization, with no warning,
    from the ARPACK path"""
    g = geometry.honeycomb_lattice().get_supercell(3)
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(0.3)  # a metal
    metal = h.get_hk_gen()
    g = geometry.triangular_lattice().get_supercell(6)
    tri = g.get_hamiltonian(has_spin=True).get_hk_gen()
    cases = [(csc_matrix(metal([1e-9, 0., 0.])), 1, -0.9, "nearest"),
             (csc_matrix(tri([1e-9, 2e-9, 0.])), 1, -1.97, "nearest")]
    h = geometry.honeycomb_lattice().get_supercell(6).get_hamiltonian(
        has_spin=False)
    h.add_onsite(0.3)
    m = csc_matrix(h.get_hk_gen()([0.08, 0.05, 0.]))
    e0 = min(np.linalg.eigvalsh(m.toarray()), key=abs)
    for d in (2e-11, 5e-11, 1e-10, 2e-10):  # a level d below zero
        cases.append((csc_matrix(m - (e0 + d) * np.identity(m.shape[0])),
                      4, 0., "above"))
    moved = krylov.shift_move * krylov._scale(m)  # the shift of "above"
    for (d, k) in ((1e-15, 4), (2e-15, 1)):  # a level d below it
        cases.append((csc_matrix(m - (e0 + moved + d) *
                                 np.identity(m.shape[0])), k, 0., "above"))
    g = geometry.square_lattice().get_supercell(6)  # a real matrix, with
    h = g.get_hamiltonian(has_spin=False)  # the shift on a 4-fold level
    m = csc_matrix(csc_matrix(h.get_hk_gen()([0., 0., 0.])).real)
    cases.append((m, 5, 1., "below"))
    for (m, k, sigma, which) in cases:
        ref = algebra.partial_eigh(m, k, sigma=sigma, which=which,
                                   solver="dense", return_eigenvectors=False)
        applies = krylov._stats["check_applies"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            e = algebra.partial_eigh(m, k, sigma=sigma, which=which,
                                     return_eigenvectors=False)
        assert krylov._stats["check_applies"] > applies  # ARPACK and check
        assert np.allclose(e, ref, atol=1e-10, rtol=0.)


@pytest.mark.parametrize("solver", ["arpack", "block"])
def test_the_states_around_a_level_on_the_shift(solver):
    """The energy sigma=1 is on a level of 30 copies of the honeycomb 6x6
    supercell at Gamma, and of 66 of the 12x12 one. The solve multiplies the
    level by 1e12, and its rounding left the vectors of the other states
    with a residual of 1e-4 of |m|; the block solver did not end when k cut
    the level. Every state returned is an eigenstate, and its energy is one
    of the dense diagonalization"""
    for (n, k, which) in [(6, 40, "below"), (12, 60, "nearest")]:
        m = supercell("honeycomb_lattice", n, [0., 0., 0.], onsite=0.)
        e, v = algebra.partial_eigh(m, k, sigma=1., which=which,
                                    solver=solver)
        ref = reference(m, k, which, sigma=1. + 1e-6)
        assert np.allclose(e, ref, atol=1e-10, rtol=0.)
        assert np.max(np.abs(m @ v - v * e[None, :])) < 1e-8
        assert np.allclose(np.conjugate(v.T) @ v, np.identity(k), atol=1e-10)


@pytest.mark.parametrize("solver", ["arpack", "block"])
@pytest.mark.parametrize("real", [True, False])
def test_a_split_level_that_k_cuts(solver, real):
    """A level of 30 copies split by 1e-7, with the shift inside it, as a
    flat band with a weak disorder at the Fermi energy. The states asked for
    are the ones of the level nearest to the shift, and each energy is the
    one of its own vector, both to much less than the splitting"""
    rng = np.random.default_rng(4)
    es = np.concatenate([0.3 + 1e-7*rng.uniform(-1., 1., 30),
                         rng.uniform(-2., 2., 110)])
    x = rng.normal(size=(140, 140))
    if not real:
        x = x + 1j*rng.normal(size=(140, 140))
    q = np.linalg.qr(x)[0]
    m = (q*es)@np.conjugate(q.T)
    m = csc_matrix((m + np.conjugate(m.T))/2.)
    for which in ("nearest", "above"):
        e, v = algebra.partial_eigh(m, 5, sigma=0.3, which=which,
                                    solver=solver)
        assert np.allclose(e, reference(m, 5, which, 0.3), atol=1e-12, rtol=0.)
        ev = np.real(np.sum(np.conjugate(v)*(m @ v), axis=0))
        assert np.allclose(ev, e, atol=1e-12, rtol=0.)


def test_a_real_matrix_gets_real_orthonormal_vectors():
    """The eigenvectors of a real symmetric matrix come back real and
    orthonormal. The honeycomb 6x6 supercell at Gamma has a level of 15
    copies at -1. With the shift on it up to rounding, as a shift taken
    from a computed spectrum is, the levels far from the shift lose
    precision and their copies come back split by more than 1e-10 of |m|.
    The real vectors were made level by level with that threshold, so each
    copy was made real alone and two copies could give the same vector: the
    overlap matrix was 0.35 away from the identity. The levels are those of
    the complex matrix"""
    g = geometry.honeycomb_lattice().get_supercell(6)
    h = g.get_hamiltonian(has_spin=False)
    m = csc_matrix(csc_matrix(h.get_hk_gen()([0., 0., 0.])).real)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the check may not converge here
        for (sigma, k) in [(-1.0000000000000009, 42),
                           (-0.9999999999999998, 51)]:
            (e, v) = algebra.partial_eigh(m, k, sigma=sigma, which="above")
            ec = algebra.partial_eigh(m.astype(complex), k, sigma=sigma,
                                      which="above",
                                      return_eigenvectors=False)
            assert not np.iscomplexobj(v)
            assert np.allclose(v.T @ v, np.identity(k), atol=1e-9)
            assert np.allclose(e, ec, atol=1e-6)


def test_the_block_solver_with_the_shift_on_a_level_returns_levels():
    """The honeycomb 3x3 supercell at Gamma has four states at zero, the
    folded Dirac points, and the next levels at +-sqrt(3). The 8 states
    nearest to zero are the four zeros and four states at distance sqrt(3),
    whatever the sign that the tie takes. The block solver, whose basis is
    the whole space here, locked its pairs with no residual test and
    returned -0.151, which is not a level"""
    g = geometry.honeycomb_lattice().get_supercell(3)
    h = g.get_hamiltonian(has_spin=False)
    (k, e) = h.get_bands(num_bands=8, solver="block", kpath=[[0., 0., 0.]],
                         write=False)
    ref = [0.]*4 + [np.sqrt(3.)]*4
    assert np.allclose(np.sort(np.abs(e)), ref, atol=1e-8)


def test_eigs_returns_the_nearest_levels_with_a_loss():
    """The non-Hermitian eigs with the same settings: a honeycomb supercell
    with a uniform loss, where eigs at tol=1e-8 missed copies"""
    m = supercell("honeycomb_lattice", 9, [0., 0., 0.])
    m = csc_matrix(m - 0.1j * np.identity(m.shape[0]))
    es = np.linalg.eigvals(m.toarray())
    ref = es[np.argsort(np.abs(es))[:12]]
    e = krylov.eigs(m, 12, sigma=0., return_eigenvectors=False)
    assert np.allclose(np.sort_complex(e), np.sort_complex(ref), atol=1e-8)


# the block solver, solver="block": a thick-restart block Lanczos with
# locking, whose blocks (of 2) are smaller than the levels


def block_solve(m, k, which, sigma=0., **kw):
    """partial_eigh with the block solver, and a proof that it ran: the
    dense diagonalization would pass these tests too"""
    krylov._stats["block_applies"] = 0
    out = algebra.partial_eigh(m, k, sigma=sigma, which=which,
                               solver="block", **kw)
    assert krylov._stats["block_applies"] > 0
    return out


@pytest.mark.parametrize("lattice,n,k,kp,which", [
    ("honeycomb_lattice", 9, 12, [0., 0., 0.], "nearest")])  # 8-fold, 4-fold
def test_block_solver_whole_levels_for_every_start_block(lattice, n, k, kp,
                                                         which, monkeypatch):
    m = supercell(lattice, n, kp)
    ref = reference(m, k, which)
    for seed in range(10):
        monkeypatch.setattr(krylov, "block_seed", seed)
        e, v = block_solve(m, k, which)
        assert np.allclose(e, ref, atol=1e-8)
        assert np.allclose(np.conjugate(v.T) @ v, np.identity(k), atol=1e-8)
        assert np.allclose(m @ v, v * e[None, :], atol=1e-8)
        assert krylov._stats["block_residual"] < 1e-8


@pytest.mark.parametrize("which", ["nearest"])
def test_block_solver_agrees_with_arpack(which):
    """A matrix with no degeneracy but the spin pairs, the nearest states"""
    m = supercell("square_lattice", 8, [0.11, 0.23, 0.])
    sigma = 0. if krylov.selections[which].shift else None
    e1 = block_solve(m, 10, which, sigma=sigma, return_eigenvectors=False)
    e2 = algebra.partial_eigh(m, 10, sigma=sigma, which=which,
                              solver="arpack", return_eigenvectors=False)
    assert np.allclose(e1, e2, atol=1e-8)
