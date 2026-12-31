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


def test_the_imbalance_has_the_sign_of_the_larger_spin():
    """The bond t = 1 + 0.5 sigma_z has |t_up|-|t_dn| = 1, and
    t = 1 - 0.5 sigma_z has -1"""
    zero = np.zeros((2, 2), dtype=complex)
    for s in (1., -1.):
        h = geometry.chain().get_hamiltonian().get_multicell()
        t = np.diag([1. + 0.5*s, 1. - 0.5*s]) + 0j
        h.set_multihopping(MultiHopping({(0, 0, 0): zero, (1, 0, 0): t,
                                         (-1, 0, 0): t.T}))
        h.write_hopping(name="H.OUT", spin_imbalance=True)
        assert np.max(np.abs(np.genfromtxt("H.OUT")[:, 4] - s)) < 1e-8
