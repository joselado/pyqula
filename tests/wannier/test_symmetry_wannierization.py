import numpy as np

from pyqula import geometry
from pyqula.symmetrytk import pointgroup
from pyqula.wanniertk import wannierize as wz


def test_auto_symmetries_full_manifold_reproduces_spectrum():
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    hwan = h.get_wannier_hamiltonian(bands=[0, 1], nk=8, num_iter=200, symmetries="auto",
                                      trial_vectors=np.eye(2, dtype=complex))
    assert hasattr(hwan, "wannier_symmetries")
    assert any(c.op.name == "E" for c in hwan.wannier_symmetries)

    hk_ref, hk_wan = h.get_hk_gen(), hwan.get_hk_gen()
    rng = np.random.default_rng(0)
    for _ in range(6):
        k = np.zeros(3); k[:2] = rng.random(2)
        e_ref = np.sort(np.linalg.eigvalsh(hk_ref(k)))
        e_wan = np.sort(np.linalg.eigvalsh(hk_wan(k)))
        assert np.max(np.abs(e_ref - e_wan)) < 1e-6


def test_group_averaging_is_exactly_covariant_on_synthetic_data():
    """White-box check of the actual math in _enforce_point_group_symmetry:
    build a deliberately non-covariant per-k gauge (true eigenvectors of a
    genuine invariant 2-band subspace, rotated by an independent random
    unitary at every mesh k-point -- i.e. exactly the kind of gauge an
    unconstrained CG run could converge to) and confirm the group-averaged
    result satisfies D(R,k) H(k) D(R,k)^dagger == H(k_dst) to machine
    precision for every non-identity element."""
    g = geometry.chain(n=4)
    h = g.get_hamiltonian(has_spin=False)
    h.intra += np.diag([0.8, -0.8, -0.8, 0.8])  # inversion-symmetric gap opener

    inversion = pointgroup.SymmetryOperation(-np.eye(3), name="inversion")
    group = pointgroup.close_group(h, [inversion])
    assert len(group) == 2  # {E, inversion}

    nk = 12
    mp_grid = np.array([nk, 1, 1])
    kpt_latt = wz._monkhorst_pack(mp_grid)
    num_kpts = kpt_latt.shape[1]
    num_orb, band_indices, num_wann = 4, [0, 1], 2

    hk_gen = h.get_hk_gen()
    rng = np.random.default_rng(11)
    W_k_mesh = np.empty((num_orb, num_wann, num_kpts), dtype=complex)
    H_k_mesh = np.empty((num_wann, num_wann, num_kpts), dtype=complex)
    for k in range(num_kpts):
        Hk = np.asarray(hk_gen(kpt_latt[:, k]), dtype=complex)
        _, v = np.linalg.eigh(Hk)
        csel = v[:, band_indices]
        A = rng.standard_normal((num_wann, num_wann)) + 1j * rng.standard_normal((num_wann, num_wann))
        q, _ = np.linalg.qr(A)
        W = csel @ q
        W_k_mesh[:, :, k] = W
        H_k_mesh[:, :, k] = W.conj().T @ Hk @ W

    H_sym = wz._enforce_point_group_symmetry(H_k_mesh, W_k_mesh, kpt_latt, group)

    for compiled in group:
        if compiled.op.name == "E":
            continue
        tgt = wz._symmetry_target_index(compiled, kpt_latt)
        D_all = wz._point_group_wannier_operators(compiled, W_k_mesh, kpt_latt, tgt)
        for k in range(num_kpts):
            D = D_all[:, :, k]
            lhs = H_sym[:, :, tgt[k]]
            rhs = D @ H_sym[:, :, k] @ D.conj().T
            assert np.max(np.abs(lhs - rhs)) < 1e-10


def test_small_mass_of_a_mean_field_state_survives_the_symmetries():
    """A sublattice mass of 5e-4 is the whole gap at K. It breaks the
    operations that exchange the sublattices, so the average over the group
    of the state keeps the gap, in any unit of energy"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_sublattice_imbalance(5e-4)
    h.add_exchange([0., 0., 8.])
    h = h.get_mean_field_hamiltonian(U=0.5, nk=6, filling=0.5, mf="ferro")
    for t in (1., 1e-4):
        hw = (t*h).get_wannier_hamiltonian(bands=[0, 1], nk=9,
                                           symmetries="auto", cutoff=1e-12)
        es = np.linalg.eigvalsh(np.array(hw.get_hk_gen()([1/3, 1/3, 0.])))
        assert np.isclose(es[1] - es[0], 1e-3*t, rtol=1e-3, atol=0.)
