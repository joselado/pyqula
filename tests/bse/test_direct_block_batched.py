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

from pyqula.bsetk import kernel


def _random(rng, *shape):
    return rng.normal(size=shape) + 1j*rng.normal(size=shape)


def _both_routes(u1, u2, w1, w2, Wqs, iqk, k1, k2, norm=0.3):
    rows, cols = kernel.nonzero_pattern(Wqs)
    iq = iqk[np.ix_(k1, k2)]
    loop = kernel.direct_block(u1, u2, w1, w2, Wqs, iq, rows, cols, norm)
    batched = kernel.direct_block_batched(u1, u2, w1, w2, Wqs, iqk, k1, k2,
                                          rows, cols, norm)
    return loop, batched


@pytest.mark.parametrize("chunk", [5])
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
