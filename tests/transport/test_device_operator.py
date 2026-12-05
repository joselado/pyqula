import sys
from pathlib import Path

import numpy as np

from pyqula import geometry, heterostructures

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _chain_junction():
    h = geometry.chain().get_hamiltonian(has_spin=True)
    h.add_zeeman([0., 0., 0.2])
    return heterostructures.build(h, h)


def test_device_dos_with_a_matrix_operator():
    """sz minus the occupation: the spin-resolved DOS of a polarized chain
    is not zero, and the total is larger than its modulus"""
    ht = _chain_junction()
    (es, d) = ht.get_dos(energies=[0.1, 0.5], delta=1e-2, write=False)
    (es, dz) = ht.get_dos(energies=[0.1, 0.5], operator="sz", delta=1e-2,
                          write=False)
    assert np.all(np.abs(dz) > 1e-3) and np.all(np.abs(dz) < d)
