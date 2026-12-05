import sys
from pathlib import Path

import numpy as np
import pytest

from pyqula import geometry, heterostructures

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_junction_block_sweeps import _junction  # noqa: E402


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


@pytest.mark.parametrize("name", ["ipr", "energy"])
def test_device_quantities_refuse_an_operator_without_a_matrix(name):
    """Operator*G composed the two, and the trace failed on an Operator"""
    ht = _chain_junction()
    with pytest.raises(NotImplementedError, match="one matrix"):
        ht.get_dos(energies=[0.1], operator=name, delta=1e-2, write=False)
    with pytest.raises(NotImplementedError, match="one matrix"):
        _junction().get_ldos(energy=0.3, operator=name, write=False)


def test_junction_ldos_with_sz():
    ht = _junction()
    (x, y, d) = ht.get_ldos(energy=0.3, write=False)
    (x, y, dz) = ht.get_ldos(energy=0.3, operator="sz", write=False)
    assert np.all(np.abs(dz) <= d + 1e-10)
