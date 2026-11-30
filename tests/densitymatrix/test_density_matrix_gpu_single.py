"""The jax density matrix in single precision stays at float32 rounding.

dmtk/fulldmjax.full_dm_gpu takes prec="single". On an Ampere card jax runs
a float32 product in TF32 unless it is asked for Precision.HIGHEST, and
the density matrix came out 3e-5 off double precision instead of the
1e-7 of float32 rounding. On jax's CPU backend both are float32, so there
the test only pins the bound; on the card it fails without HIGHEST."""
import numpy as np
import pytest

from pyqula import geometry
from testutils import gpu_backend

DIRECTIONS = [(0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (1., -1., 0.)]


@pytest.mark.parametrize("nsuper", [1, 4])
def test_single_precision_density_matrix_is_float32_accurate(nsuper):
    pytest.importorskip("jax")
    from pyqula.dmtk.fulldmjax import full_dm_gpu
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_rashba(0.3)
    h.add_exchange([0.2, 0.1, 0.3])
    h.add_sublattice_imbalance(0.4)
    if nsuper > 1:
        h = h.get_supercell(nsuper)
        h.turn_dense()
        h.turn_multicell()
    ks = np.array(h.geometry.get_kmesh(nk=12))
    ms, dirs = h.get_hk_gen().bloch_data
    with gpu_backend():
        dd = full_dm_gpu(ms, dirs, ks, DIRECTIONS, delta=1e-2, prec="double")
        ds = full_dm_gpu(ms, dirs, ks, DIRECTIONS, delta=1e-2, prec="single")
    dd, ds = dd/len(ks), ds/len(ks)
    assert np.max(np.abs(dd)) > 0.1 # something to compare
    assert np.max(np.abs(ds - dd)) < 2e-6
