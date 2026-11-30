"""algebra.partial_eigh, the one entry point of the partial
diagonalizations of a Hermitian matrix: whole degenerate levels for any
start vector, the completeness check, and the edges (a shift on a level, k
next to the dimension).

The matrices are spinful supercells with an onsite shift of 0.37, so that
the shift is on no level and no two levels tie at the same distance from
it; the reference is the dense diagonalization of the same matrix."""

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from pyqula import geometry, algebra
from pyqula.algebratk import krylov


def supercell(lattice, n, k, onsite=0.37):
    g = getattr(geometry, lattice)().get_supercell(n)
    h = g.get_hamiltonian(has_spin=True)
    h.add_onsite(onsite)
    return csc_matrix(h.get_hk_gen()(k))


def reference(m, k, which, sigma=0.):
    es = np.linalg.eigvalsh(m.toarray())
    key = krylov.selections[which].key(es, sigma, 100.)
    return np.sort(es[np.argsort(-key, kind="stable")[:k]])


degenerate = [("honeycomb_lattice", 9, 12, [0., 0., 0.]),   # 8-fold, 4-fold
              ("triangular_lattice", 6, 14, [0., 0., 0.]),  # 14 of 30-fold
              ("square_lattice", 8, 12, [0.11, 0.23, 0.])]  # spin pairs


@pytest.mark.parametrize("which", ["nearest", "below"])
@pytest.mark.parametrize("lattice,n,k,kp", degenerate)
def test_whole_levels_for_every_start_vector(lattice, n, k, kp, which):
    m = supercell(lattice, n, kp)
    ref = reference(m, k, which)
    for seed in range(10):
        v0 = np.random.RandomState(seed).randn(m.shape[0])
        e, v = algebra.partial_eigh(m, k, sigma=0., which=which, v0=v0)
        assert np.allclose(e, ref, atol=1e-8)
        assert np.allclose(np.conjugate(v.T) @ v, np.identity(k), atol=1e-8)
        assert np.allclose(m @ v, v * e[None, :], atol=1e-8)


@pytest.mark.parametrize("which", list(krylov.selections))
def test_every_selection_matches_the_dense_diagonalization(which):
    m = supercell("square_lattice", 8, [0.11, 0.23, 0.])
    sigma = 0. if krylov.selections[which].shift else None
    e = algebra.partial_eigh(m, 10, sigma=sigma, which=which,
                             return_eigenvectors=False)
    assert np.allclose(e, reference(m, 10, which), atol=1e-8)
    assert np.all(np.diff(e) >= 0.)  # ascending


@pytest.mark.parametrize("which", ["nearest", "below"])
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


def test_a_shift_on_a_degenerate_level():
    """At Gamma of a 6x6 honeycomb supercell both Dirac points fold, the
    zero level is 8-fold and the shift sits on it, so the factorization is
    singular to rounding:
    the levels still come whole and the check raises no false alarm"""
    m = supercell("honeycomb_lattice", 6, [0., 0., 0.], onsite=0.)
    es = np.linalg.eigvalsh(m.toarray())
    assert np.sum(np.abs(es) < 1e-10) >= 4  # a level on the shift
    for k in (4, 12):
        e = algebra.partial_eigh(m, k, sigma=0., return_eigenvectors=False)
        ref = np.sort(es[np.argsort(np.abs(es))[:k]])
        # the levels at +e and -e tie, so compare the distances to zero
        assert np.allclose(np.sort(np.abs(e)), np.sort(np.abs(ref)),
                           atol=1e-8)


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


def reference_on_level(m, k, which, sigma):
    """The reference with a level on the shift counted on the side
    wanted, as the moved shift of the solvers counts it"""
    return reference(m, k, which, sigma - 1e-6 if which == "above"
                     else sigma + 1e-6)


@pytest.mark.parametrize("solver", ["arpack", "dense"])
@pytest.mark.parametrize("which", ["nearest", "below", "above"])
def test_a_shift_on_a_level_up_to_rounding(solver, which):
    """An onsite energy added as 0.1 and then 0.2 puts the 8-fold level at
    0.30000000000000004: with sigma=0.3 the pivot is not zero, and before
    the shift was always moved ARPACK raised or returned the level split
    by the sign of its rounding. Nearest takes k=8, the level alone, since
    the levels around it are at the same distance on both sides"""
    g = geometry.honeycomb_lattice().get_supercell(6)
    h = g.get_hamiltonian(has_spin=True)
    h.add_onsite(0.1)
    h.add_onsite(0.2)
    m = csc_matrix(h.get_hk_gen()([0., 0., 0.]))
    for k in ((4, 8) if which == "nearest" else (4, 12)):
        e = algebra.partial_eigh(m, k, sigma=0.3, which=which, solver=solver,
                                 return_eigenvectors=False)
        assert np.allclose(e, reference_on_level(m, k, which, 0.3), atol=1e-8)


def test_levels_of_many_copies_on_the_shift_up_to_rounding():
    """Random Hermitian matrices with levels of 30, 12 and 8 copies, the
    shift on each of them, k smaller and larger than the level"""
    rng = np.random.RandomState(5)
    for trial in range(2):
        mults = [30, 12, 8, 5, 3, 1, 1, 2]
        vals = np.round(rng.uniform(-2.5, 2.5, len(mults)), 3)
        lev = np.concatenate([np.repeat(vals, mults), rng.uniform(-3, 3, 40)])
        n = len(lev)
        u = np.linalg.qr(rng.randn(n, n) + 1j * rng.randn(n, n))[0]
        m = csc_matrix(u @ np.diag(lev) @ np.conjugate(u.T))
        for sigma in vals[:3]:
            for k in (4, 14, 34):
                for which in ("nearest", "below", "above"):
                    e = algebra.partial_eigh(m, k, sigma=sigma, which=which,
                                             return_eigenvectors=False)
                    assert np.allclose(e, reference_on_level(m, k, which,
                                                             sigma), atol=1e-8)


def test_k_next_to_the_dimension():
    """k = n-2 is the largest ARPACK can take for a complex matrix, and k of
    n-1 or n goes to the dense diagonalization"""
    m = supercell("square_lattice", 2, [0.11, 0.23, 0.])  # n = 8, complex
    n = m.shape[0]
    for k in (n - 2, n - 1, n):
        e, v = algebra.partial_eigh(m, k, sigma=0.)
        assert np.allclose(e, reference(m, k, "nearest"), atol=1e-8)
        assert v.shape == (n, k)


def test_unknown_options_list_the_accepted_ones():
    m = supercell("square_lattice", 2, [0., 0., 0.])
    with pytest.raises(ValueError, match="'nearest', 'below'"):
        algebra.partial_eigh(m, 2, sigma=0., which="LM")
    with pytest.raises(ValueError, match="'arpack', 'block', 'dense'"):
        algebra.partial_eigh(m, 2, sigma=0., solver="lanczos")
    with pytest.raises(ValueError, match="needs a shift"):
        algebra.partial_eigh(m, 2, which="nearest")
    with pytest.raises(ValueError, match="takes no shift"):
        algebra.partial_eigh(m, 2, sigma=0., which="lowest")
    e = algebra.partial_eigh(m, 2, sigma=0., which="Nearest", solver="ARPACK",
                             return_eigenvectors=False)  # case ignored
    assert len(e) == 2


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


@pytest.mark.parametrize("which", ["nearest", "below"])
@pytest.mark.parametrize("lattice,n,k,kp", degenerate)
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


@pytest.mark.parametrize("which", list(krylov.selections))
def test_block_solver_agrees_with_arpack(which):
    """A matrix with no degeneracy but the spin pairs, every selection"""
    m = supercell("square_lattice", 8, [0.11, 0.23, 0.])
    sigma = 0. if krylov.selections[which].shift else None
    e1 = block_solve(m, 10, which, sigma=sigma, return_eigenvectors=False)
    e2 = algebra.partial_eigh(m, 10, sigma=sigma, which=which,
                              solver="arpack", return_eigenvectors=False)
    assert np.allclose(e1, e2, atol=1e-8)


@pytest.mark.parametrize("solver", ["arpack", pytest.param("block",
    marks=pytest.mark.xfail(strict=False, raises=krylov.PartialDiagonalizationError,
        reason="the opt-in block solver with the shift on a level is a known "
        "limit (krylov_eigensolver.md, 'A level on the shift up to rounding'): "
        "it raises, with the outcome depending on rounding (numpy, BLAS, threads)"))])
@pytest.mark.parametrize("which", ["nearest", "below", "above"])
def test_a_shift_on_an_8_fold_level_on_each_side(solver, which):
    """The zero level of the 6x6 honeycomb supercell at Gamma, with the
    shift on it: the computed solve is far from Hermitian inside the level,
    and the level counts as on the side asked for"""
    m = supercell("honeycomb_lattice", 6, [0., 0., 0.], onsite=0.)
    es = np.linalg.eigvalsh(m.toarray())
    es = np.where(np.abs(es) < 1e-10, 0., es)
    if which == "nearest":
        ref = np.sort(es[np.argsort(np.abs(es), kind="stable")[:12]])
    elif which == "below":
        ref = np.sort(es[es <= 0.])[::-1][:12][::-1]
    else:
        ref = np.sort(es[es >= 0.])[:12]
    e = algebra.partial_eigh(m, 12, sigma=0., which=which, solver=solver,
                             return_eigenvectors=False)
    e = np.where(np.abs(e) < 1e-10, 0., e)
    if which == "nearest":  # the levels at +1 and -1 tie
        assert np.allclose(np.sort(np.abs(e)), np.sort(np.abs(ref)), atol=1e-8)
    else:
        assert np.allclose(e, ref, atol=1e-8)


def test_block_solver_with_a_shift_exactly_on_a_level():
    m = csc_matrix(np.diag(np.arange(-20., 21.)))
    e = block_solve(m, 3, "below", return_eigenvectors=False)
    assert np.allclose(e, [-2., -1., 0.])
    e = block_solve(m, 3, "above", return_eigenvectors=False)
    assert np.allclose(e, [0., 1., 2.])


def test_block_solver_keeps_its_probe_with_the_check_off(monkeypatch):
    """The probe is part of the block solver: set_check(False) switches off
    the check of ARPACK only. Without the probe a block of 2 returned the
    wrong set on the 8-fold level in most runs"""
    monkeypatch.setattr(krylov, "check_enabled", False)
    m = supercell("honeycomb_lattice", 9, [0., 0., 0.])
    for which in ("nearest", "below"):
        ref = reference(m, 12, which)
        for seed in range(5):
            monkeypatch.setattr(krylov, "block_seed", 100 + seed)
            e = block_solve(m, 12, which, return_eigenvectors=False)
            assert np.allclose(e, ref, atol=1e-8)


def test_block_solver_on_small_matrices_with_ties(monkeypatch):
    """A basis as large as the space left after the locks: random
    Hermitian matrices of dimension 12 to 60 with many degenerate levels"""
    rng = np.random.RandomState(3)
    for n in range(12, 61, 4):
        u = np.linalg.qr(rng.randn(n, n) + 1j * rng.randn(n, n))[0]
        levels = np.round(2. * rng.randn(n), 1) + 0.013  # many ties
        m = csc_matrix(u @ np.diag(levels) @ np.conjugate(u.T))
        for k in (3, 6, 10):
            for which in ("nearest", "below", "above"):
                monkeypatch.setattr(krylov, "block_seed", n + k)
                e = block_solve(m, k, which, return_eigenvectors=False)
                assert np.allclose(e, reference(m, k, which), atol=1e-8)
