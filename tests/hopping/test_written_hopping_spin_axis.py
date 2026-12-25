"""The hopping written by h.write_hopping does not depend on the spin
quantization axis."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.multihopping import MultiHopping


@pytest.mark.parametrize("mode", ["abs", "real"])
def test_written_hopping_is_invariant_under_a_spin_rotation(mode):
    """A chain with the bond t = 1 + 0.5 sigma_z written in rotated spin
    frames is the same system, so the strength of its bonds is one number,
    sqrt(1+0.25) for the norm of the spin block and 1 for its average"""
    h = geometry.chain().get_hamiltonian().get_multicell()
    t, zero = np.diag([1.5, 0.5]) + 0j, np.zeros((2, 2), dtype=complex)
    h.set_multihopping(MultiHopping({(0, 0, 0): zero, (1, 0, 0): t,
                                     (-1, 0, 0): t.T}))
    ref = {"abs": np.sqrt(1.25), "real": 1.}[mode]
    for angle in (0., 0.3, 0.5, 1.):  # in units of pi, about y
        hr = h.copy()
        hr.global_spin_rotation(vector=[0., 1., 0.], angle=angle)
        hr.write_hopping(name="H.OUT", mode=mode)
        ts = np.genfromtxt("H.OUT")[:, 4]
        assert len(ts) == 4 and np.max(np.abs(ts - ref)) < 1e-3
