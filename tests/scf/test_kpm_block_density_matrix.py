"""The block Chebyshev recursion behind the KPM mean field
(kpmtk/pairmomentsjax.py).

It replaced one numba recursion per density-matrix pair and per k-point
with one recursion on a block of every starting column, all k-points at
once, on the CPU or the GPU, in single or double precision. The oracles are
the per-pair numba kernel it replaced and numba's batched trace, which
share no code with it, and the precision of the recursion, which must not
move the density matrix by more than its roundoff.
"""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from pyqula import geometry
from pyqula.kpmtk import densitymatrix_kpm as D
from pyqula.kpmtk import pairmomentsjax
from pyqula.kpmtk.kpmnumba import kpm_moments_ij


def _noncollinear_chain():
    """Two sites, spinful, with Rashba coupling and a canted exchange
    field, so every spin block of H(k) is complex and occupied. With
    first-neighbor hopping only, the hopping block of H(k) vanishes at
    k=1/4, where the CSR form of H(k) drops it, which the ELL pattern has
    to survive"""
    h = geometry.chain().get_supercell(2).get_hamiltonian()
    h.add_rashba(0.3)
    h.add_exchange([[0.4, 0.1, 0.2], [-0.2, 0.3, 0.1]])
    h.shift_fermi(0.4)
    return h


def _scaled_hks(h, nk):
    hk = h.get_hk_gen()
    ks = [list(k) for k in h.geometry.get_kmesh(nk=nk)]
    scale = D._estimate_kpm_scale(hk, ks)
    return [csr_matrix(hk(k))/scale for k in ks]


def test_pair_values_match_the_per_pair_numba_recursion():
    """Every pair, every k: the block recursion contracted with arbitrary
    coefficients equals the same contraction of the moments the old
    per-pair kernel computes on its own"""
    ms = _scaled_hks(_noncollinear_chain(), nk=4)
    n = ms[0].shape[0]
    rng = np.random.default_rng(1)
    pairs = [(i, j) for i in range(n) for j in range(i, n)]
    coef = rng.normal(size=60)
    vals, mumax = pairmomentsjax.pair_values(ms, pairs, coef)
    for ik, m in enumerate(ms):
        for p, (i, j) in enumerate(pairs):
            # kpm_moments_ij(m,i=a,j=b) gives <e_b|T_n|e_a>
            mus = kpm_moments_ij(m, i=j, j=i, n=30)
            assert abs(vals[ik, p] - coef @ mus) < 1e-12
    assert mumax <= 1. + 1e-12


def _bdg_density_matrices(kpm_prec):
    h = geometry.triangular_lattice().get_hamiltonian()
    h.add_rashba(0.3)
    h.add_exchange([0.2, 0.1, 0.])
    h.setup_nambu_spinor()
    h.add_swave(0.15)
    h.shift_fermi(0.5)
    n = h.intra.shape[0]//2
    v = {(0, 0, 0): np.zeros((n, n), dtype=np.complex128)}
    v[(0, 0, 0)][0, 1] = -2.
    needed = D.required_elements_eh(v)
    dm = D.get_dm_kpm(h, v, nk=6, npol=300, kpm_prec=kpm_prec)[(0, 0, 0)]
    return dm, needed


def test_single_precision_moves_the_density_matrix_by_roundoff_only():
    """Pairing, spin-flip and occupation entries of a Nambu Hamiltonian:
    the complex64 recursion agrees with complex128 far below the KPM
    truncation error (about 1e-8 against 1e-3 at this npol)"""
    dd, needed = _bdg_density_matrices("double")
    ds, _ = _bdg_density_matrices("single")
    assert max(abs(dd[i, j]) for (_, i, j) in needed) > 0.05
    assert max(abs(dd[i, j] - ds[i, j]) for (_, i, j) in needed) < 1e-6


def _hubbard_island(rashba):
    """A spinful square island, complex with Rashba coupling and real
    without it, scaled into [-1,1], and the pairs of an onsite Hubbard
    interaction plus a first-neighbor one along x"""
    g = geometry.square_lattice().get_supercell(5)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True, is_sparse=True)
    if rashba: h.add_rashba(0.3)
    h.add_exchange([0., 0., 0.3])
    ms = _scaled_hks(h, nk=1)
    s = np.arange(ms[0].shape[0]//2)
    pairs = np.concatenate([np.stack([2*s, 2*s], 1),
        np.stack([2*s+1, 2*s+1], 1), np.stack([2*s, 2*s+1], 1),
        np.stack([2*s, 2*s+2], 1)[:-1]])
    return ms, pairs


@pytest.mark.parametrize("budget,rashba,kpm_prec", [(None, 0.3, "double"),
                                                     (2*50*1, 0.3, "single")])
def test_the_numba_recursion_agrees_with_the_jax_one(budget, rashba, kpm_prec,
        monkeypatch):
    """The CPU kernel (pairmomentsnumba) against the device one
    (pairmomentsjax), which share no code: a complex H, blocks that are
    doubled, read on the rows, and a mixture of both when the budget
    splits the starting columns, in both precisions. The whole
    island is one block small enough to run its rows in one thread; the
    split blocks run them on all the threads"""
    from pyqula.kpmtk import pairmomentsnumba
    ms, pairs = _hubbard_island(rashba)
    coef = np.random.default_rng(2).normal(size=80)
    ref, _ = pairmomentsjax.pair_values(ms, pairs, coef, kpm_prec="double")
    if budget is not None:
        monkeypatch.setattr(pairmomentsnumba, "_MAX_BLOCK", budget)
        monkeypatch.setattr(pairmomentsnumba, "_MIN_COLUMNS", 1)
        monkeypatch.setattr(pairmomentsnumba, "_SERIAL_BLOCK", 0)
    vals, mumax = pairmomentsnumba.pair_values(ms, pairs, coef,
            kpm_prec=kpm_prec)
    tol = 1e-12 if kpm_prec == "double" else 1e-4
    assert np.max(np.abs(vals - ref)) < tol
    assert mumax <= 1. + 1e-6
