import numpy as np

from pyqula import geometry
from pyqula import meanfield
from pyqula.multihopping import MultiHopping
from pyqula.scftk import spinspin
from pyqula.scftk.spinspin import _sparse_pairs_to_needed
from pyqula.densitymatrix import full_dm_accumulate_sparse
from pyqula.kpmtk.densitymatrix_kpm import _dm_kpm_from_needed

# Regression coverage for VJinteraction's integration="kpm" density-matrix
# path (scftk.spinspin._run_anisotropic_scf's use_kpm branch).
# It reuses _build_sparse_pairs' needed (direction,row,col) positions --
# the exact same ones the "ed" sparse path (densitymatrix.
# full_dm_accumulate_sparse) reads -- but evaluates them through
# kpmtk.densitymatrix_kpm's per-k Chebyshev-moment engine instead of
# diagonalizing H(k), mirroring Vinteraction_kpm/densitydensity_kpm.py.


def _build_vj_matrices(g):
    h0 = g.get_hamiltonian(has_spin=True)
    h1 = h0.get_multicell().get_dense()
    nd = h1.geometry.neighbor_distances()
    vz = spinspin._build_v(h1, -0.3, 0.1, 0.0, None, nd=nd)
    vd = spinspin._build_density_v(h1, 0.3, 0.0, 0.0, 1.0, None, nd=nd)
    vx = spinspin._build_v(h1, 0.05, 0.1, 0.0, None, nd=nd)
    vy = spinspin._build_v(h1, 0.05, 0.1, 0.0, None, nd=nd)
    vz = (MultiHopping(vz) + MultiHopping(vd)).get_dict()
    v_dirs = {d: None for d in (set(vz) | set(vx) | set(vy))}
    n = vz[(0, 0, 0)].shape[0]
    pairs = spinspin._build_sparse_pairs([vz, vx, vy], v_dirs, n)
    return h1, pairs


def test_kpm_density_matrix_matches_ed_sparse_at_requested_positions():
    """_dm_kpm_from_needed, fed the exact same sparse_pairs positions the
    ED sparse path (full_dm_accumulate_sparse) reads, must reproduce them
    on a frozen Hamiltonian -- isolating the KPM backend's own correctness
    from any SCF convergence-path sensitivity (same reasoning as
    tests/scf/test_densitydensity_kpm.py)."""
    g = geometry.honeycomb_lattice().get_supercell(2)
    h1, pairs = _build_vj_matrices(g)
    h1.add_sublattice_imbalance(0.3)  # seed a nontrivial charge pattern
    nk = 4
    dm_ed = full_dm_accumulate_sparse(h1, pairs, nk=nk, delta=1e-6)
    needed = _sparse_pairs_to_needed(pairs)
    dm_kpm = _dm_kpm_from_needed(h1, needed, nk=nk, npol=300, scale=None, T=1e-6)
    for d, (rows, cols) in pairs.items():
        if len(rows) == 0:
            continue
        diff = np.max(np.abs(dm_ed[d][rows, cols] - dm_kpm[d][rows, cols]))
        assert diff < 1e-2, (d, diff)


def test_vjinteraction_kpm_one_step_matches_ed_fixed_point():
    """Rather than running two independent (and independently noisy) SCF
    trajectories to convergence, seed the SCF loop directly at the already
    -converged ED fixed point and take a single step through the KPM
    backend (maxiter=0): the resulting mean field must reproduce that same
    fixed point, isolating the KPM density-matrix backend's own correctness
    from SCF convergence-path sensitivity (same reasoning as
    test_kpm_density_matrix_matches_ed_sparse_at_requested_positions)."""
    g = geometry.chain()
    params = dict(mf="ferroZ", nk=10, mix=0.3, filling=0.2)
    h_ed = g.get_hamiltonian(has_spin=True)
    scf_ed = meanfield.VJinteraction(h_ed, U=5.0, J1z=-1.0,
            tol=1e-6, maxiter=300, **params)
    assert scf_ed.converged

    h_kpm = g.get_hamiltonian(has_spin=True)
    scf_kpm = meanfield.VJinteraction(h_kpm, U=5.0, J1z=-1.0,
            mf=scf_ed.mf, nk=10, filling=0.2, mix=1.0,
            tol=1.0, maxiter=0, integration="kpm", npol=400)
    for d in scf_ed.mf:
        diff = np.max(np.abs(scf_ed.mf[d] - scf_kpm.mf[d]))
        assert diff < 1e-2, (d, diff)
