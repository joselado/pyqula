import numpy as np

from pyqula import geometry, algebra
from pyqula.spectrum import total_energy


def test_total_energy_mesh_matches_serial_reference():
    """total_energy's default (mesh, dense, no KPM/num_bands) case is now
    batched through numba prange; check it still agrees with the plain
    per-kpoint loop it replaced."""
    from pyqula.klist import kmesh
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    h.add_zeeman([0., 0., 0.3])
    nk = 6
    new = total_energy(h, nk=nk, mode="mesh")

    f = h.get_hk_gen()
    kp = kmesh(h.dimensionality, nk=nk)
    old = np.mean([np.sum(algebra.eigvalsh(f(k))[algebra.eigvalsh(f(k)) < 0.0]) for k in kp])
    assert abs(new - old) < 1e-8
