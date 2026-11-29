"""The two routes of the direct (ladder) block give the same block.

kernel.direct_block_kpoints builds the direct block either with the prange
kernel of direct_block, one matrix element at a time, or with
direct_block_batched, one matrix product per k-point of the rows. Which
one runs depends on how many pairs a k-point holds, and the result must
not. Checked here on random arrays (an empty k-point, unsorted rows,
different row and column sets, a column chunk that cuts a k-point, an
empty block), on the three blocks and the energies of a screened BSE,
with the same number of pairs at every k-point, and on the magnon matrix
of a metallic ferromagnet, whose spin-flip masks give a different number
of pairs at every k-point.
"""
import numpy as np
import pytest

from testutils import gapped_honeycomb
from pyqula import geometry
from pyqula.bsetk import kernel, spinflip
from pyqula.bsetk.interaction import density_interaction
from pyqula.meanfield import VJinteraction


def _random(rng, *shape):
    return rng.normal(size=shape) + 1j*rng.normal(size=shape)


def _both_routes(u1, u2, w1, w2, Wqs, iqk, k1, k2, norm=0.3):
    rows, cols = kernel.nonzero_pattern(Wqs)
    iq = iqk[np.ix_(k1, k2)]
    loop = kernel.direct_block(u1, u2, w1, w2, Wqs, iq, rows, cols, norm)
    batched = kernel.direct_block_batched(u1, u2, w1, w2, Wqs, iqk, k1, k2,
                                          rows, cols, norm)
    return loop, batched


@pytest.mark.parametrize("chunk", [None, 5])
def test_the_batched_block_is_the_loop_on_random_arrays(chunk, monkeypatch):
    rng = np.random.default_rng(7)
    nk, nq, norb = 6, 6, 5
    Wqs = _random(rng, nq, norb, norb)
    iqk = rng.integers(0, nq, size=(nk, nk))
    if chunk is not None:  # a few columns per chunk, cutting the k-points
        monkeypatch.setattr(kernel, "_CHUNK_ENTRIES", chunk*norb*norb)
    # rows: a different number of pairs at every k-point, k-point 3 empty,
    # and the pairs not ordered by k-point
    k1 = np.array([0]*4 + [1] + [2]*7 + [4]*2 + [5]*3)
    k1 = rng.permutation(k1)
    k2 = np.array([0]*3 + [1]*5 + [3]*2 + [5]*6)  # another set of pairs
    n1, n2 = len(k1), len(k2)
    u1, w2 = _random(rng, n1, norb), _random(rng, n1, norb)
    u2, w1 = _random(rng, n2, norb), _random(rng, n2, norb)
    loop, batched = _both_routes(u1, u2, w1, w2, Wqs, iqk, k1, k2)
    assert batched.shape == (n1, n2)
    assert np.max(np.abs(batched - loop)) < 1e-13*np.max(np.abs(loop))
    # an empty set of columns, as a saturated ferromagnet's de-excitations
    e = np.zeros((0, norb))
    loop, batched = _both_routes(u1, e, e, w2, Wqs, iqk, k1, k2[:0])
    assert batched.shape == (n1, 0)


def _force(monkeypatch, route):
    """Every direct block through one route"""
    n = 0 if route == "batched" else 10**9
    monkeypatch.setattr(kernel, "_BATCHED_MIN_PAIRS", n)


def test_the_routes_agree_on_a_screened_bse(monkeypatch):
    """The same number of pairs at every k-point"""
    h = gapped_honeycomb(spinful=True, mass=1.0)
    V = density_interaction(h, U=1.0, Vr=lambda r1, r2: 0.6/np.sqrt(
        (r1 - r2).dot(r1 - r2) + 0.25), rcut=3.)
    blocks, energies = {}, {}
    for route in ("loop", "batched"):
        _force(monkeypatch, route)
        b = h.get_bse(V=V, nk=4, Q=[0.25, 0., 0.], tda=False,
                      screening="rpa")
        blocks[route] = kernel.build_blocks(b.pairs, b.W, Wx=b.Wx)
        energies[route] = b.get_energies()
    for A0, A1 in zip(blocks["loop"], blocks["batched"]):
        assert np.max(np.abs(A1 - A0)) < 1e-13*np.max(np.abs(A0))
    e0, e1 = energies["loop"], energies["batched"]
    assert np.max(np.abs(e1 - e0)) < 1e-10*np.max(np.abs(e0))


def _metallic_ferromagnet(nk):
    """A partially polarized ferromagnetic chain, see
    tests/magnon/test_metal.py"""
    h = geometry.chain().get_hamiltonian()
    mf = h.copy()
    mf.add_exchange([0., 0., 0.5])
    scf = VJinteraction(h, U=3.0, filling=0.3, mf=mf, nk=nk, mix=0.2,
                        tol=1e-10, maxiter=3000)
    return scf.hamiltonian


def test_the_routes_agree_on_a_metallic_magnon(monkeypatch):
    """A different number of pairs at every k-point"""
    nk = 40
    h = _metallic_ferromagnet(nk)
    Q = [0.1, 0., 0.]
    M, energies = {}, {}
    for route in ("loop", "batched"):
        _force(monkeypatch, route)
        p = spinflip.magnon_matrix(h, Q=Q, nk=nk, metal=True)
        M[route] = p.M
        energies[route] = np.linalg.eigvals(p.M)
    counts = np.bincount(p.pb.kindex[p.m1], minlength=nk)
    assert len(set(counts.tolist())) > 1  # not the same at every k-point
    assert np.max(np.abs(M["batched"] - M["loop"])) < \
            1e-13*np.max(np.abs(M["loop"]))
    e0, e1 = energies["loop"], energies["batched"]
    distance = [np.min(np.abs(e0 - e)) for e in e1]  # no ordering needed
    assert np.max(distance) < 1e-10*np.max(np.abs(e0))
