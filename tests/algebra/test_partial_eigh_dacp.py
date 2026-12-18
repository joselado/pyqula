"""solver="dacp" of algebra.partial_eigh, the dual Chebyshev solver with no
factorization: the exact levels of a cubic lattice, whole degenerate
levels, the states on one side of the shift and at the edge of the spectrum
of a disordered lattice, the check that finds a state removed on purpose,
and the bands and the LDOS of a supercell against the dense route.

Every test asserts that the call did not end in the dense diagonalization,
which would pass the same checks."""

import numpy as np
import pytest
import scipy.sparse as sp

from pyqula import geometry, algebra
from pyqula.algebratk import krylov, dacp


def cubic(L, twist=(0.31, 0.83, 1.37), disorder=0.):
    """First-neighbor hopping on L^3 sites with twisted boundaries, and its
    exact levels, the sum of three cosines (without disorder)"""
    one = sp.identity(L) ; hs, es = [], []
    for t in twist:
        h = sp.diags([np.ones(L-1)]*2, [1, -1]).tolil().astype(complex)
        h[0, L-1], h[L-1, 0] = np.exp(-1j*t), np.exp(1j*t)
        hs.append(h.tocsr())
        es.append(2*np.cos((2*np.pi*np.arange(L)+t)/L))
    m = (sp.kron(sp.kron(hs[0], one), one)+sp.kron(sp.kron(one, hs[1]), one)
         + sp.kron(sp.kron(one, one), hs[2]))
    if disorder > 0.:
        w = np.random.RandomState(1).uniform(-disorder/2, disorder/2, L**3)
        m = m+sp.diags(w)
    e = es[0][:, None, None]+es[1][None, :, None]+es[2][None, None, :]
    return sp.csc_matrix(m), np.sort(e.ravel())


def nearest(es, sigma, k):
    return np.sort(es[np.argsort(np.abs(es-sigma), kind="stable")[:k]])


def solve(m, k, **kw):
    dense = dacp._stats["dense"]
    e, v = algebra.partial_eigh(m, k, solver="dacp", **kw)
    assert dacp._stats["dense"] == dense
    assert np.allclose(v.conj().T@v, np.eye(k), atol=1e-9)
    res = np.linalg.norm(m@v-v*e[None, :], axis=0)
    assert np.max(res) <= 2e-10*krylov._scale(m)
    return e


@pytest.mark.parametrize("k,sigma", [(8, 0.21), (90, 0.21), (30, 4.9)])
def test_exact_levels(k, sigma):
    m, es = cubic(12)
    assert np.allclose(solve(m, k, sigma=sigma), nearest(es, sigma, k),
                       atol=1e-11)


def test_whole_degenerate_levels():
    """Equal twists, levels of many copies, more than the first block"""
    m, es = cubic(14, twist=(0., 0., 0.))
    d = np.sort(np.abs(es-0.9)) # k at the end of a level, not inside it
    k = 60+int(np.argmax(np.diff(d[59:200]) > 1e-8))
    ref = nearest(es, 0.9, k)
    copies = np.max(np.sum(np.abs(ref[:, None]-ref[None, :]) < 1e-9, axis=0))
    assert copies > dacp.maxblock
    assert np.allclose(solve(m, k, sigma=0.9), ref, atol=1e-11)


def test_one_side_and_edge_with_disorder():
    m = cubic(12, twist=(0., 0., 0.), disorder=6.)[0]
    es = np.linalg.eigvalsh(m.toarray())
    k = 25
    assert np.allclose(solve(m, k, sigma=0.4, which="below"),
                       es[es < 0.4][-k:], atol=1e-11)
    assert np.allclose(solve(m, k, sigma=0.4, which="above"),
                       es[es > 0.4][:k], atol=1e-11)
    assert np.allclose(solve(m, k, which="lowest"), es[:k], atol=1e-11)


def test_a_shift_below_the_spectrum_gives_the_lowest_states():
    """The states nearest to a shift far below the spectrum are the lowest
    ones, at the same cost. The window was measured from the shift, so its
    widening saw nothing and the target stayed a sliver at the edge: on the
    open chain of 600 sites, 2.5e5 products with the matrix against 4e3"""
    m = sp.csc_matrix(sp.diags([np.ones(599)]*2, [1, -1]))
    products = dacp._stats["products"]
    low = solve(m, 5, which="lowest")
    cost = dacp._stats["products"] - products
    far = solve(m, 5, sigma=-40.)
    assert np.allclose(far, low, atol=1e-11)
    assert np.allclose(low, 2*np.cos(np.pi*np.arange(600, 595, -1)/601),
                       atol=1e-11)
    assert dacp._stats["products"] - products - cost <= 2 * cost


def test_check_finds_a_removed_state(monkeypatch):
    """The first round loses one state of the target, from the states it
    returns and from its basis, as a copy that the block cannot hold is"""
    m, es = cubic(12)
    run, calls = dacp._rayleigh_ritz, []
    def lossy(*args):
        e, Z, res, Q = run(*args)
        calls.append(1)
        if len(calls) > 1: return e, Z, res, Q
        i = np.argmin(np.abs(e-np.median(e[res < 1e-12])))
        v = Z[:, i:i+1]
        keep = np.arange(len(e)) != i
        Q = np.linalg.qr(Q-v@(v.conj().T@Q))[0]
        Q = Q-v@(v.conj().T@Q)
        return e[keep], Z[:, keep], res[keep], Q
    monkeypatch.setattr(dacp, "_rayleigh_ritz", lossy)
    assert np.allclose(solve(m, 60, sigma=0.21), nearest(es, 0.21, 60),
                       atol=1e-11)
    assert len(calls) > 1


def test_bands_and_ldos_of_a_supercell():
    """A spinful honeycomb supercell with Rashba and an exchange field"""
    h = geometry.honeycomb_lattice().get_supercell(12).get_hamiltonian()
    h.add_rashba(0.2) ; h.add_exchange([0.1, 0., 0.3])
    kpath = [[0.13, 0.27, 0.], [0., 0., 0.]]
    kw = dict(kpath=kpath, num_bands=20, central_energy=0.3, write=False)
    dense = dacp._stats["dense"]
    e = h.get_bands(solver="dacp", **kw)[1].reshape(2, 20)
    for k, ek in zip(kpath, e):
        es = np.linalg.eigvalsh(h.get_hk_gen()(k))
        assert np.allclose(np.sort(np.abs(ek-0.3)),
                           np.sort(np.abs(es-0.3))[:20], atol=1e-10)
    # a generic k-point, with no level cut by the number of states
    kw = dict(e=0.3, delta=0.01, ks=[kpath[0]], num_bands=20, write=False)
    d = h.get_ldos(solver="dacp", **kw)[2]
    assert dacp._stats["dense"] == dense
    assert np.allclose(d, h.get_ldos(**kw)[2], atol=1e-8)
