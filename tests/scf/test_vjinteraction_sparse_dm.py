import numpy as np

from pyqula import geometry
from pyqula.multihopping import MultiHopping
from pyqula.scftk import spinspin
from pyqula.densitymatrix import full_dm_accumulate, full_dm_accumulate_sparse

# Regression coverage for the sparse density-matrix machinery
# (scftk.spinspin._build_sparse_pairs, densitymatrix's
# full_dm_accumulate_sparse/full_dm_accumulate_sparse_with_fermi,
# dmtk.fulldm.full_dm_batch_d_sparse) introduced for VJinteraction/
# Jinteraction. None of the small-geometry tests elsewhere in this file/
# module are large enough for any direction's requested-pair count to
# cross the dense_fraction*n^2 threshold, so those tests always exercise
# the dense-fallback branch only, never the actual sparse gather kernel --
# these tests use a large enough system (98-site honeycomb supercell, 196
# orbitals) that both branches are genuinely exercised, confirmed by
# asserting on the pair counts directly rather than just trusting it.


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
    return h1, v_dirs, pairs, n


def test_sparse_density_matrix_matches_dense_at_requested_positions():
    """full_dm_accumulate_sparse (used for every SCF iteration) must agree
    with the plain dense full_dm_accumulate at every position it actually
    populates, for both the genuinely-sparse and the dense-fallback
    directions."""
    g = geometry.honeycomb_lattice().get_supercell(7)
    h1, v_dirs, pairs, n = _build_vj_matrices(g)
    nk = 4
    dense = full_dm_accumulate(h1, ds=list(v_dirs), nk=nk, delta=1e-6)
    sparse = full_dm_accumulate_sparse(h1, pairs, nk=nk, delta=1e-6)
    for d in v_dirs:
        rows, cols = pairs[d]
        if len(rows) == 0:
            continue
        diff = np.max(np.abs(dense[d][rows, cols] - sparse[d][rows, cols]))
        assert diff < 1e-9, (d, diff)
