import numpy as np
import pytest

from pyqula import geometry, meanfield
from pyqula import superconductivity


def _spinless_bdg():
    g = geometry.chain()
    h0 = g.get_hamiltonian(has_spin=False)
    h0.setup_nambu_spinor()
    h = g.get_hamiltonian(has_spin=False)
    h.add_swave(0.3)
    return (h0, h)


def test_a_bdg_built_from_a_spinless_chain_is_classified_as_spinful():
    """A Nambu Hamiltonian is always spinful, so add_swave on a spinless
    chain gives the same spin singlet as on a spinful one, and the
    classifier reads it in the spin x electron-hole basis. It used to build
    a spinless Nambu Hamiltonian that the classifier could only refuse."""
    (h0, h) = _spinless_bdg()
    assert h.check_mode("spinful_nambu")
    out = meanfield.identify_symmetry_breaking(h0, h)
    assert "up-down pairing" in out
    assert "Spin-singlet superconductivity" in out
