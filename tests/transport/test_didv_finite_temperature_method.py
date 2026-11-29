"""A junction between two superconductors picks the Keldysh formalism by
default, and method= selects the formalism explicitly. At finite
temperature the default, an explicit method="keldysh" and the energy sweep
didv_curve are the same calculation and must give the same dI/dV."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import heterostructures


TEMP, E = 0.05, 0.7
KW = dict(nmax_max=6) # few sidebands, to keep the test short


def _sc_junction():
    h = geometry.chain().get_hamiltonian()
    h.add_swave(0.3)
    ht = heterostructures.build(h, h)
    ht.set_coupling(0.3)
    ht.delta = 1e-4
    return ht


@pytest.mark.filterwarnings("ignore:keldysh.dc_current")
def test_default_keldysh_and_curve_agree():
    ht = _sc_junction()
    a = ht.didv(energy=E, temp=TEMP, **KW)
    b = ht.didv(energy=E, temp=TEMP, method="keldysh", **KW)
    c = ht.didv_curve([E], temp=TEMP, use_aaa=False, **KW)
    assert np.isfinite(a)
    assert np.isclose(a, b, rtol=1e-8)
    assert np.isclose(a, c[0], rtol=1e-8)


def test_smatrix_needs_a_normal_lead():
    """The scattering-matrix dI/dV is taken in a normal lead, so with
    two superconducting leads it refuses, at zero and finite temperature"""
    ht = _sc_junction()
    with pytest.raises(ValueError, match="normal"):
        ht.didv(energy=E, method="smatrix")
    with pytest.raises(ValueError, match="normal"):
        ht.didv(energy=E, temp=TEMP, method="smatrix")
