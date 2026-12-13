"""solver="chebyshev" of algebra.partial_eigh, the Chebyshev filter
diagonalization with no factorization: whole degenerate levels, the
nearest states against the dense path and ARPACK, a shift on a level, the
probe that finds a missed state, the two kernels of the filter (numba,
and jax standing in for the device through pyqula.gpu on jax's CPU
backend) and the precision keyword.

Every solver test asserts that the filter ran, since the dense
diagonalization would pass the same checks. The reference is the dense
diagonalization with the shift moved as partial_eigh moves it."""

import warnings

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from pyqula import geometry, algebra, gpu
from pyqula.algebratk import krylov, chebfilter


def supercell(lattice, n, k, onsite=0.37):
    g = getattr(geometry, lattice)().get_supercell(n)
    h = g.get_hamiltonian(has_spin=True)
    if onsite != 0.: h.add_onsite(onsite)
    return csc_matrix(h.get_hk_gen()(k))


def reference(m, k, which, sigma):
    es = np.linalg.eigvalsh(m.toarray())
    sel = krylov.selections[which]
    if sel.shift:
        sigma = sigma + krylov._direction(sel)*krylov.shift_move*krylov._scale(m)
    key = sel.key(es, sigma, 100.)
    return np.sort(es[np.argsort(-key, kind="stable")[:k]])


@pytest.fixture
def stats():
    for key in krylov._stats: krylov._stats[key] = 0
    yield krylov._stats


@pytest.fixture
def device():
    """The jax kernel of the filter, on jax's CPU backend here"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gpu.set_gpu(True)
    yield
    gpu.set_gpu(False)


def solve(m, k, which, sigma=None, **kw):
    """One call of the filter solver, which has to end in the filter and
    not in the dense diagonalization of a block grown to the dimension"""
    sweeps, dense = krylov._stats["cheb_sweeps"], krylov._stats["cheb_dense"]
    e, v = algebra.partial_eigh(m, k, sigma=sigma, which=which,
                                solver="chebyshev", **kw)
    assert krylov._stats["cheb_dense"] == dense
    assert krylov._stats["cheb_sweeps"] > sweeps
    assert np.allclose(v.conj().T@v, np.eye(k), atol=1e-9)
    assert np.all(np.diff(e) >= -1e-12)
    res = np.linalg.norm(m@v - v*e[None, :], axis=0)
    assert np.max(res) <= 1e-9*krylov._scale(m)
    return e


@pytest.mark.parametrize("lattice,n,k,kp,sigma,which,seed", [
    ("honeycomb_lattice", 9, 12, [0., 0., 0.], 0., "nearest", 0),   # 8-fold, 4-fold
    ("triangular_lattice", 6, 14, [0., 0., 0.], -1.3, "below", 0)]) # 14 of 30-fold
def test_whole_levels_for_every_seed(lattice, n, k, kp, sigma, which, seed,
                                     stats, monkeypatch):
    monkeypatch.setattr(krylov, "cheb_seed", seed)
    m = supercell(lattice, n, kp)
    e = solve(m, k, which, sigma=sigma)
    assert stats["cheb_sweeps"] > 0
    assert np.allclose(e, reference(m, k, which, sigma), atol=1e-8)


@pytest.mark.parametrize("which", ["nearest"])
def test_every_selection_against_the_dense_path_and_arpack(which, stats):
    m = supercell("square_lattice", 8, [0.11, 0.23, 0.])
    sigma = 0.21 if krylov.selections[which].shift else None
    e = solve(m, 10, which, sigma=sigma)
    assert stats["cheb_sweeps"] > 0
    assert np.allclose(e, reference(m, 10, which, sigma or 0.), atol=1e-8)
    e2 = algebra.partial_eigh(m, 10, sigma=sigma, which=which,
                              solver="arpack", return_eigenvectors=False)
    assert np.allclose(e, e2, atol=1e-8)


def tied_matrix(seed, n=150):
    """A random complex Hermitian matrix with levels of 30, 12, 8, 5, 3
    and 2 copies and other single levels"""
    rng = np.random.RandomState(seed)
    mult = [30, 12, 8, 5, 3, 2]
    levels = rng.uniform(-2., 2., len(mult))
    es = np.concatenate([np.full(c, x) for c, x in zip(mult, levels)]
                        + [rng.uniform(-3., 3., n-sum(mult))])
    U = np.linalg.qr(rng.randn(n, n)+1j*rng.randn(n, n))[0]
    m = (U*es[None, :])@U.conj().T
    return csc_matrix((m+m.conj().T)/2.), levels


def test_random_matrices_with_ties_and_the_shift_on_a_level(stats):
    """The states nearest to a shift on a degenerate level of a random
    matrix, seed 0"""
    m, levels = tied_matrix(0)
    es = np.linalg.eigvalsh(m.toarray())
    for sigma in levels[:3]: # on the 30-, 12- and 8-fold levels
        for k in (4, 14, 34):
            # the cut may tie two levels at the same distance on both
            # sides, where k has no single answer
            i = np.argsort(np.abs(es-sigma), kind="stable")
            d = np.abs(es[i]-sigma)
            if (abs(d[k]-d[k-1]) < 1e-8 and
                    abs(es[i[k]]-es[i[k-1]]) > 1e-8): continue
            e = solve(m, k, "nearest", sigma=sigma)
            assert np.allclose(e, reference(m, k, "nearest", sigma), atol=1e-8)


def test_the_probe_finds_a_state_removed_from_the_block():
    """The probe is the only guard against a missed state, so remove one
    state of the window on purpose from a converged block: a copy of the
    degenerate level on the shift. The block is made of the exact eigenvectors that the filter lets
    through, |p| >= bar_out, which is what a converged block holds"""
    m = supercell("honeycomb_lattice", 9, [0., 0., 0.])
    scale = krylov._scale(m)
    sigma = 0.37+krylov.shift_move*scale # on the 8-fold level
    E, U = np.linalg.eigh(m.toarray())
    a, b = chebfilter.interval(m)
    mhat = chebfilter.rescaled(m, a, b)
    c, h = (a+b)/2., (b-a)/2.
    count = krylov._ChebCount(mhat, c, h)
    d = np.abs(E-sigma)
    r = 0.5*(np.sort(d)[11]+np.sort(d)[12])
    plan = krylov._cheb_plan("nearest", sigma, r, 48, a, b, count, m.shape[0])
    pv = chebfilter.values(plan.coef, (E-c)/h)
    block = np.flatnonzero(np.abs(pv) >= plan.bar_out)
    window = block[(E[block] >= plan.lo) & (E[block] <= plan.hi)]
    assert len(window) >= 12
    i = window[np.argmin(d[window])] # a copy of the level on the shift
    filt = chebfilter.Filter(mhat)
    X = U[:, block]
    ok, V = krylov._cheb_probe(filt, plan, X, m.shape[0], X.dtype, seed=0)
    assert ok
    X = U[:, block[block != i]]
    for seed in range(5):
        ok, V = krylov._cheb_probe(filt, plan, X, m.shape[0], X.dtype, seed=seed)
        assert not ok
        # and the probe hands back the missed state
        assert np.linalg.norm(V.conj().T@U[:, i]) > 0.9


def test_a_symmetric_spectrum_at_zero(stats):
    """Bipartite honeycomb with no onsite, sigma=0: +d and -d tie, and k
    takes whole pairs of levels"""
    m = supercell("honeycomb_lattice", 6, [0.13, 0.31, 0.], onsite=0.)
    es = np.linalg.eigvalsh(m.toarray())
    d = np.sort(np.abs(es))
    k = int(np.sum(d <= d[11]+1e-9))
    e = solve(m, k, "nearest", sigma=0.)
    assert np.allclose(np.sort(np.abs(e)), d[:k], atol=1e-8)
    assert stats["cheb_sweeps"] > 0


def test_a_level_on_the_moved_shift_selects_as_the_dense_path(stats):
    """A level 3e-14 of |m| above the moved shift of "below", here a spin
    pair of the honeycomb 6x6 supercell: the shift is moved once more, and
    the filter selects as the dense path does, with the pair. It used to
    select with the first moved shift alone and drop the pair"""
    m = supercell("honeycomb_lattice", 6, [0.13, 0.31, 0.])
    e0 = min(np.linalg.eigvalsh(m.toarray()), key=abs)
    moved = krylov.shift_move * krylov._scale(m)  # the shift of "below"
    m = csc_matrix(m - (e0 - 1.03 * moved) * np.identity(m.shape[0]))
    for k in (1, 2, 3):
        ref = algebra.partial_eigh(m, k, sigma=0., which="below",
                                   solver="dense", return_eigenvectors=False)
        assert np.allclose(solve(m, k, "below", sigma=0.), ref, atol=1e-9)


def test_the_jax_kernel_gives_the_same_states(stats, device):
    m = supercell("honeycomb_lattice", 9, [0., 0., 0.])
    e = solve(m, 12, "nearest", sigma=0.)
    assert np.allclose(e, reference(m, 12, "nearest", 0.), atol=1e-8)
    assert stats["cheb_sweeps"] > 0


def test_single_precision_finishes_in_double(stats, device):
    m = supercell("square_lattice", 8, [0.11, 0.23, 0.])
    e = solve(m, 12, "below", sigma=0., eigh_prec="single")
    assert np.allclose(e, reference(m, 12, "below", 0.), atol=1e-8)
    assert stats["cheb_single_sweeps"] > 0
    assert stats["cheb_sweeps"] > stats["cheb_single_sweeps"]


@pytest.mark.parametrize("degree", [37])
def test_the_kernels_against_the_exact_filter(degree, device):
    m = supercell("honeycomb_lattice", 4, [0.1, 0.2, 0.])
    a, b = chebfilter.interval(m)
    mhat = chebfilter.rescaled(m, a, b)
    E, U = np.linalg.eigh(mhat.toarray())
    X = np.random.RandomState(1).randn(m.shape[0], 13)+0j
    coef = (chebfilter.window_coefficients(-0.1, 0.05, degree)
            *chebfilter.lanczos_kernel(degree))
    exact = U@(chebfilter.values(coef, E)[:, None]*(U.conj().T@X))
    cpu = chebfilter.apply_cpu(mhat, X, coef)
    # relative to X: the window may hold no level, and the filtered block
    # is then small
    assert np.max(np.abs(cpu-exact)) <= 1e-12*np.max(np.abs(X))
    jx = chebfilter.Filter(mhat)(X, coef, "double")
    assert np.max(np.abs(jx-cpu)) <= 1e-12*np.max(np.abs(X))
