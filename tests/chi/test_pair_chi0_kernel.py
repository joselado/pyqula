"""The CPU kernel of the pair-basis response against a direct sum.

chitk.pairchi._accumulate gathers the band pairs with a nonzero factor and
does one matrix product per frequency. The reference below is the sum
written as it reads,

    chi0[P,P',w] = 1/Nk sum_k sum_nm fac_nm M_P conj(M_P')/(de_nm - w + i d)

one band pair at a time, with M_P = conj(u1[n,iP]) u2[m,jP] phase_P and
the degenerate pair rule of pairchi.pair_factors. The system is a
non-collinear metal (Rashba and an in-plane exchange field) with pairs
between different sites and cells, so every M_P is nonzero and the Bloch
phase matters; q=0 puts degenerate pairs in, and the chunked path is run
with a chunk smaller than one k-point.
"""
import numpy as np
import pytest

from pyqula import algebra
from pyqula import geometry
from pyqula.chitk import pairchi

NK = 3
ENERGIES = np.array([-0.4, 0., 0.3, 1.1])
DELTA = 0.05


def _system():
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()  # spinful
    h.add_rashba(0.3)
    h.add_exchange([0.3, 0.1, 0.2])
    h.add_onsite(0.2)  # a metal
    hd = h.get_multicell().get_dense()
    norb = hd.intra.shape[0]
    pairs = []
    for d, m in hd.get_multihopping().get_dict().items():
        d = tuple(int(x) for x in d)
        m = np.abs(np.array(m))
        for a in range(norb):
            for b in range(norb):
                if m[a, b] > 1e-8 or (a//2 == b//2 and d == (0, 0, 0)):
                    pairs.append((a, b, d))
    return h, sorted(set(pairs))


def _direct_sum(h, pairs, q, T):
    hd = h.get_multicell().get_dense()
    hk = hd.get_hk_gen()
    g = hd.geometry
    q = np.array(q, dtype=np.float64)
    iP = np.array([p[0] for p in pairs])
    jP = np.array([p[1] for p in pairs])
    ks = g.get_kmesh(nk=NK)
    chi0 = np.zeros((len(pairs), len(pairs), len(ENERGIES)),
                    dtype=np.complex128)
    for k in ks:
        k = np.array(k, dtype=np.float64)
        e1, w1 = algebra.eigh(hk(k))
        e2, w2 = algebra.eigh(hk(k + q))
        phase = np.array([g.bloch_phase(p[2], k + q) for p in pairs])
        f1 = pairchi._occupations(e1, T)
        f2 = pairchi._occupations(e2, T)
        fac, de = pairchi.pair_factors(e1, e2, f1, f2,
                                       pairchi._fermi_derivative(f1, T),
                                       DELTA)
        for n in range(len(e1)):
            for m in range(len(e2)):
                M = np.conj(w1[iP, n])*w2[jP, m]*phase
                MM = M[:, None]*np.conj(M)[None, :]
                for iw, w in enumerate(ENERGIES):
                    chi0[:, :, iw] += fac[n, m]/(de[n, m] - w + 1j*DELTA)*MM
    return chi0/len(ks)


@pytest.mark.parametrize("q", [[0., 0., 0.], [0.17, 0.08, 0.]])
@pytest.mark.parametrize("T", [None, 0.1])
@pytest.mark.parametrize("chunk", [None, 7])
def test_the_kernel_is_the_direct_sum(q, T, chunk, monkeypatch):
    h, pairs = _system()
    if chunk is not None:  # a few band pairs per chunk
        monkeypatch.setattr(pairchi, "_CHUNK_ENTRIES", chunk*len(pairs))
    got = pairchi.pair_chi0(h, pairs, q=q, energies=ENERGIES, delta=DELTA,
                            nk=NK, T=T)
    ref = _direct_sum(h, pairs, q, T)
    assert got.shape == ref.shape
    assert got.flags["C_CONTIGUOUS"]
    assert np.max(np.abs(ref)) > 0.05  # not zero against zero
    assert np.max(np.abs(got - ref)) < 1e-13
