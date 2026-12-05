import numpy as np
from scipy.linalg import eigh

from pyqula import geometry


def test_unfolding_defective_honeycomb_supercell_scales():
    """Same invariant as above, but for a 2-atom primal cell, to also
    exercise the multi-atom-per-primal-cell branch of the mapping."""
    g0 = geometry.honeycomb_lattice()
    g = g0.get_supercell([3, 3], store_primal=True)
    h = g.get_hamiltonian(has_spin=False)
    kpath = g.get_kpath() * 3
    (ks, es, ds) = h.get_bands(operator="unfold", kpath=kpath)
    total_full = np.sum(ds)

    g2 = g0.get_supercell([3, 3], store_primal=True)
    g2 = g2.remove([2, 5])
    h2 = g2.get_hamiltonian(has_spin=False)
    (ks2, es2, ds2) = h2.get_bands(operator="unfold", kpath=kpath)
    total_defect = np.sum(ds2)

    ratio = len(g2.r) / len(g.r)
    assert np.isclose(total_defect, total_full * ratio, atol=1e-6)


def test_unfolding_non_diagonal_supercell_matches_direct_diagonalization():
    """Direct correctness check for the k-remapping used by the
    non-diagonal-M unfolding path (bloch_phase_matrix's
    k_primal = Minv@k_super). The two tests above are blind to a
    wrong Minv (e.g. using M instead of its inverse): one only keeps
    the n=(0,0,0) replica, where every phase factor is exp(i*0)=1
    regardless of Minv/M, and the other only checks a weight-sum
    invariant that doesn't depend on how k is reparametrized.

    Here we independently brute-force enumerate, for a fixed
    supercell k-point, every primal k-point k0=Minv@(k_super+j) (j
    integer) that folds onto it -- there must be exactly N=|det(M)|
    distinct ones (mod the primal reciprocal lattice) -- and check
    that a) the union of h0's eigenvalues at those points exactly
    reproduces the supercell spectrum at k_super (pure Bloch-folding
    identity, independent of the unfolding operator itself), and b)
    the "unfold" operator assigns full weight (N, the number of primal
    replicas in the supercell) to exactly the supercell eigenstates
    whose energy matches h0's spectrum at the j=0 representative
    k0=Minv@k_super, and ~0 weight to the rest (which come from the
    other N-1 folded primal k-points). This M has det(M)=2 and the
    primal cell has n0=2 orbitals, so the two constants happen to
    coincide here; test_unfolding_projector.py separates them."""
    g0 = geometry.honeycomb_lattice()
    M = np.array([[2, 1, 0], [0, 1, 0], [0, 0, 1]])  # non-diagonal, det=2
    Minv = np.linalg.inv(M.astype(float))
    g = g0.get_supercell(M, store_primal=True)
    h = g.get_hamiltonian(has_spin=False)
    h0 = g0.get_hamiltonian(has_spin=False)

    from pyqula.unfolding import bloch_projector
    op = bloch_projector(h)

    k_super = np.array([0.37, 0.81, 0.])
    Hk = h.get_hk_gen()(k_super)
    Es, Vs = eigh(Hk)

    # brute-force enumerate the N distinct primal k-points folding onto k_super
    N = int(round(abs(np.linalg.det(M))))
    cands = []
    for j0 in range(-4, 5):
        for j1 in range(-4, 5):
            j = np.array([j0, j1, 0.])
            cands.append((Minv @ (k_super + j)) % 1.0)
    uniq = []
    for c in cands:
        if not any(np.allclose(c, u, atol=1e-8) for u in uniq):
            uniq.append(c)
    assert len(uniq) == N

    hk0 = h0.get_hk_gen()
    primal_energies = np.sort(np.concatenate([eigh(hk0(k0))[0] for k0 in uniq]))
    assert np.allclose(np.sort(Es), primal_energies, atol=1e-8)

    k0_ref = Minv @ k_super  # the j=0 representative
    ref_energies = eigh(hk0(k0_ref))[0]
    for i in range(Vs.shape[1]):
        v = Vs[:, i]
        w = np.abs(op.m(v, k_super).dot(np.conjugate(v)))
        if np.any(np.isclose(Es[i], ref_energies, atol=1e-8)):
            assert np.isclose(w, N, atol=1e-6)
        else:
            assert np.isclose(w, 0.0, atol=1e-6)
