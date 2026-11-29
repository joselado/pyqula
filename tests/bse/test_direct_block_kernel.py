"""The direct (ladder) block of the BSE against the sum written out.

kernel.direct_block computes

    out[m,n] = norm sum_ab conj(u1[m,a]) u2[n,a] W_q(m,n)[a,b]
                           conj(w1[n,b]) w2[m,b]

over the non-zero entries of W only, with the row factors, the column
factors and the values of W each built once and the columns in chunks.
The reference here is the same sum done with einsum over every (a,b),
for a dense W (as an RPA-screened one is), for a sparse one whose zeros
the kernel skips, for rows and columns of different lengths (the
coupling block), and with a chunk of a few columns.
"""
import numpy as np
import pytest

from pyqula.bsetk import kernel


def _random(rng, *shape):
    return rng.normal(size=shape) + 1j*rng.normal(size=shape)


def _reference(u1, u2, w1, w2, Wqs, iq, norm):
    Wmn = Wqs[iq]  # (n1,n2,norb,norb)
    return norm*np.einsum("ma,na,mnab,nb,mb->mn", u1.conj(), u2, Wmn,
                          w1.conj(), w2)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("chunk", [None, 3])
def test_the_direct_block_is_the_sum(sparse, chunk, monkeypatch):
    rng = np.random.default_rng(3)
    n1, n2, norb, nq = 13, 9, 6, 4
    u1, w2 = _random(rng, n1, norb), _random(rng, n1, norb)
    u2, w1 = _random(rng, n2, norb), _random(rng, n2, norb)
    Wqs = _random(rng, nq, norb, norb)
    if sparse:  # a pattern the same at every q, as for a real-space W
        Wqs[:, rng.random((norb, norb)) < 0.6] = 0.
    iq = rng.integers(0, nq, size=(n1, n2))
    rows, cols = kernel.nonzero_pattern(Wqs)
    assert (len(rows) < norb*norb) == sparse
    if chunk is not None:  # a few columns per chunk
        monkeypatch.setattr(kernel, "_CHUNK_ENTRIES", chunk*len(rows))
    got = kernel.direct_block(u1, u2, w1, w2, Wqs, iq, rows, cols, 0.25)
    ref = _reference(u1, u2, w1, w2, Wqs, iq, 0.25)
    assert got.shape == (n1, n2)
    assert np.max(np.abs(got - ref)) < 1e-12*np.max(np.abs(ref))
