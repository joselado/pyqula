"""solver="chebyshev" of algebra.partial_eigh, the Chebyshev filter
diagonalization with no factorization: whole degenerate levels for any
seed, every selection, a shift on a level, the probe that finds a missed
state, the two kernels of the filter (numba, and jax standing in for the
device through pyqula.gpu on jax's CPU backend) and the precision keyword.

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
    e, v = algebra.partial_eigh(m, k, sigma=sigma, which=which,
                                solver="chebyshev", **kw)
    n = m.shape[0]
    assert np.allclose(v.conj().T@v, np.eye(k), atol=1e-9)
    assert np.all(np.diff(e) >= -1e-12)
    res = np.linalg.norm(m@v - v*e[None, :], axis=0)
    assert np.max(res) <= 1e-9*krylov._scale(m)
    return e


degenerate = [("honeycomb_lattice", 9, 12, [0., 0., 0.], 0.),    # 8-fold, 4-fold
              ("triangular_lattice", 6, 14, [0., 0., 0.], -1.3), # 14 of 30-fold
              ("square_lattice", 8, 12, [0.11, 0.23, 0.], 0.)]   # spin pairs


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("which", ["nearest", "below"])
@pytest.mark.parametrize("lattice,n,k,kp,sigma", degenerate)
def test_whole_levels_for_every_seed(lattice, n, k, kp, sigma, which, seed,
                                     stats, monkeypatch):
    monkeypatch.setattr(krylov, "cheb_seed", seed)
    m = supercell(lattice, n, kp)
    e = solve(m, k, which, sigma=sigma)
    assert stats["cheb_sweeps"] > 0
    assert np.allclose(e, reference(m, k, which, sigma), atol=1e-8)


@pytest.mark.parametrize("which", list(krylov.selections))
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


@pytest.mark.parametrize("which", ["nearest", "below", "above"])
@pytest.mark.parametrize("seed", [0, 1])
def test_random_matrices_with_ties_and_the_shift_on_a_level(seed, which, stats):
    m, levels = tied_matrix(seed)
    for sigma in levels[:3]: # on the 30-, 12- and 8-fold levels
        for k in (4, 14, 34):
            ref = reference(m, k, which, sigma)
            if which == "nearest": # a larger k may end in a tie of two sides
                es = np.linalg.eigvalsh(m.toarray())
                d = np.sort(np.abs(es-sigma))
                if k < len(d) and abs(d[k]-d[k-1]) < 1e-8: continue
            e = solve(m, k, which, sigma=sigma)
            assert np.allclose(e, ref, atol=1e-8)
    assert stats["cheb_sweeps"] > 0


def test_a_level_larger_than_the_block(stats, monkeypatch):
    """4 states of the 30-fold level with a block of 8 vectors"""
    monkeypatch.setattr(krylov, "cheb_minblock", 8)
    monkeypatch.setattr(krylov, "cheb_ratio", 1)
    m = supercell("triangular_lattice", 6, [0., 0., 0.])
    es = np.linalg.eigvalsh(m.toarray())
    level = es[np.argmin(np.abs(es+1.3))]
    e = solve(m, 4, "nearest", sigma=level)
    assert np.allclose(e, level, atol=1e-8)
    assert stats["cheb_sweeps"] > 0


@pytest.mark.parametrize("drop", ["copy", "edge"])
def test_the_probe_finds_a_state_removed_from_the_answer(drop):
    """The probe is the only guard against a missed state, so remove one
    converged state on purpose: a copy of a degenerate level, and the
    state of the window farthest from the shift"""
    m = supercell("honeycomb_lattice", 9, [0., 0., 0.])
    sel = krylov.selections["nearest"]
    scale = krylov._scale(m)
    sigma = 0.+krylov.shift_move*scale
    es, vs = krylov._chebyshev(m, 12, sel, sigma)
    a, b = chebfilter.interval(m)
    mhat = chebfilter.rescaled(m, a, b)
    mu = chebfilter.moments(mhat, krylov.cheb_count_moments,
                            krylov.cheb_count_vectors, 0)
    c, h = (a+b)/2., (b-a)/2.
    count = lambda lo, hi: chebfilter.count(mu, m.shape[0], (lo-c)/h, (hi-c)/h)
    d = np.abs(es-sigma)
    r = 1.01*np.sort(d)[11]
    plan = krylov._cheb_plan("nearest", sigma, r, 48, a, b, count, m.shape[0])
    if drop == "copy": # one copy of the 8-fold level nearest to the shift
        i = np.argmin(d)
    else:
        inside = np.flatnonzero(chebfilter.values(plan.coef, (es-c)/h) >= plan.bar_in)
        i = inside[np.argmax(d[inside])]
    keep = np.arange(len(es)) != i
    filt = chebfilter.Filter(mhat)
    for seed in range(5):
        ok, V = krylov._cheb_probe(filt, plan, m, vs[:, keep], es[keep], 11,
                                   sel, scale, vs.dtype, seed=seed)
        assert not ok
    ok, V = krylov._cheb_probe(filt, plan, m, vs, es, 12, sel, scale,
                               vs.dtype, seed=0)
    assert ok


@pytest.mark.parametrize("which", ["below", "above"])
def test_a_shift_on_a_level_up_to_rounding(which, stats):
    """The onsite energy added as 0.1 and then 0.2 puts the 8-fold level of
    the honeycomb 6x6 supercell at 0.30000000000000004"""
    g = geometry.honeycomb_lattice().get_supercell(6)
    h = g.get_hamiltonian(has_spin=True)
    h.add_onsite(0.1)
    h.add_onsite(0.2)
    m = csc_matrix(h.get_hk_gen()([0., 0., 0.]))
    e = solve(m, 12, which, sigma=0.3)
    assert np.allclose(e, reference(m, 12, which, 0.3), atol=1e-8)
    assert stats["cheb_sweeps"] > 0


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


def test_a_real_symmetric_matrix(stats):
    m = supercell("square_lattice", 10, [0., 0., 0.])
    m = csc_matrix(np.real(m.toarray()))
    e = solve(m, 12, "nearest", sigma=0.21)
    assert np.allclose(e, reference(m, 12, "nearest", 0.21), atol=1e-8)
    assert stats["cheb_sweeps"] > 0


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


def test_the_precision_keyword():
    m = supercell("square_lattice", 8, [0.11, 0.23, 0.])
    with pytest.raises(NotImplementedError, match="eigh_prec"):
        algebra.partial_eigh(m, 4, sigma=0., solver="chebyshev",
                             eigh_prec="single")
    with pytest.raises(ValueError, match="single"):
        algebra.partial_eigh(m, 4, sigma=0., solver="chebyshev",
                             eigh_prec="half")
    with pytest.raises(ValueError, match="chebyshev"):
        algebra.partial_eigh(m, 4, sigma=0., solver="arpack",
                             eigh_prec="double")


def test_a_cap_on_the_windows_raises(monkeypatch):
    monkeypatch.setattr(krylov, "cheb_maxplan", 0)
    m = supercell("square_lattice", 8, [0.11, 0.23, 0.])
    with pytest.raises(krylov.PartialDiagonalizationError, match="windows"):
        algebra.partial_eigh(m, 4, sigma=0., solver="chebyshev")
    # and smalleig falls back to the dense diagonalization with a warning
    monkeypatch.setattr(krylov, "default_solver", "chebyshev")
    with pytest.warns(UserWarning, match="sparse diagonalization failed"):
        e = algebra.smalleig(m, numw=4, e0=0.)
    assert np.allclose(np.sort(e), reference(m, 4, "nearest", 0.), atol=1e-8)


@pytest.mark.parametrize("degree", [37, 300])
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


def test_one_compiled_kernel_per_bucket(device):
    from pyqula.algebratk import chebfilterjax
    m = supercell("honeycomb_lattice", 4, [0.1, 0.2, 0.])
    a, b = chebfilter.interval(m)
    f = chebfilter.Filter(chebfilter.rescaled(m, a, b))
    X = np.random.RandomState(1).randn(m.shape[0], 8)+0j
    f(X, np.ones(70)/70., "double")
    n0 = chebfilterjax._apply_jit._cache_size()
    f(X, np.ones(100)/100., "double") # the same bucket of 128
    assert chebfilterjax._apply_jit._cache_size() == n0


def test_the_count_of_states():
    m = supercell("square_lattice", 10, [0.11, 0.23, 0.])
    a, b = chebfilter.interval(m)
    mhat = chebfilter.rescaled(m, a, b)
    mu = chebfilter.moments(mhat, 2048, 8, 0)
    es = np.linalg.eigvalsh(mhat.toarray())
    for lo, hi in [(-0.3, 0.1), (-0.05, 0.05), (0.2, 0.9)]:
        exact = np.sum((es >= lo) & (es <= hi))
        est = chebfilter.count(mu, m.shape[0], lo, hi)
        # the stochastic error of 8 vectors, about sqrt(exact/8), and the
        # states within the width of the Jackson kernel of either edge
        edge = np.sum((np.abs(es-lo) < 0.01) | (np.abs(es-hi) < 0.01))
        assert abs(est-exact) <= 4.*np.sqrt(max(exact, 1)/8.) + edge + 1.


def test_the_filter_of_a_plan_holds_the_window():
    m = supercell("square_lattice", 10, [0.11, 0.23, 0.])
    a, b = chebfilter.interval(m)
    mhat = chebfilter.rescaled(m, a, b)
    mu = chebfilter.moments(mhat, 2048, 8, 0)
    c, h = (a+b)/2., (b-a)/2.
    count = lambda lo, hi: chebfilter.count(mu, m.shape[0], (lo-c)/h, (hi-c)/h)
    plan = krylov._cheb_plan("nearest", 0.21, 0.3, 48, a, b, count, m.shape[0])
    x = np.linspace((plan.lo-c)/h, (plan.hi-c)/h, 2001)
    p = chebfilter.values(plan.coef, x)
    assert np.min(p) >= plan.bar_in-1e-12
    xs = np.linspace(-1., 1., 20001)
    assert np.max(chebfilter.values(plan.coef, xs)) <= 1.+1e-6
    assert plan.bar_out == krylov.cheb_guard*plan.bar_in
