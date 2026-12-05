"""A Nambu Hamiltonian is always spinful in pyqula. There used to be a
spinless Nambu mode, spinor (c, c^dag) per site, built by add_swave on a
spinless Hamiltonian, while turn_nambu on the same Hamiltonian made it
spinful first; half of the package then had to refuse the spinless one."""
import numpy as np

from pyqula import geometry


def test_add_swave_on_a_spinless_chain_gives_a_spinful_bdg():
    h = geometry.chain().get_hamiltonian(has_spin=False)
    h.add_swave(0.3)
    assert h.has_spin and h.has_eh
    assert h.intra.shape == (4, 4)  # 2 spin x 2 electron-hole, one site
    assert abs(h.get_gap() - 0.6) < 1e-8
