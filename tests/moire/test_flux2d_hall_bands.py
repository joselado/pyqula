import numpy as np

from pyqula import geometry
from pyqula import specialhamiltonian


def _hk(h, k):
    m = h.get_hk_gen()(k)
    return m.toarray() if hasattr(m, "toarray") else np.asarray(m)


def test_flux2d_has_two_zero_modes_per_flux_quantum_at_low_flux():
    """the n=0 Landau level of graphene holds one state per flux quantum
    and valley"""
    g = geometry.honeycomb_lattice()
    h = specialhamiltonian.flux2d(g, n=40, m=1)
    e = np.sort(np.abs(np.linalg.eigvalsh(_hk(h, [0.13, 0.37, 0.]))))
    assert e[1] < 1e-6
    assert e[2] > 0.2
