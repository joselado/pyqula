"""heterostructures.build with a central region takes the couplings to the
leads as keywords (scale_left_coupling, left_coupling and their right
twins) and a broadening of the central region (extra_delta_central). They
must act in the same way for one central cell as for several."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import heterostructures
from pyqula import algebra


E = 0.5


def _leads():
    h = geometry.chain().get_hamiltonian(has_spin=False)
    hc = h.copy()
    hc.add_onsite(0.3)
    return h, hc


def _didv(ht):
    ht.delta = 1e-6
    return ht.didv(energy=E)


@pytest.mark.parametrize("ncells", [1, 2])
def test_scaled_coupling_is_the_scale_of_the_junction(ncells):
    """scale_left_coupling=s gives the junction whose left coupling is
    multiplied by s afterwards"""
    h, hc = _leads()
    central = [hc]*ncells
    a = heterostructures.build(h, h, central=central,
                               scale_left_coupling=0.3,
                               scale_right_coupling=0.6)
    b = heterostructures.build(h, h, central=central)
    b.scale_lc, b.scale_rc = 0.3, 0.6
    assert np.isclose(_didv(a), _didv(b), rtol=1e-10)
    c = heterostructures.build(h, h, central=central)
    assert abs(_didv(a) - _didv(c)) > 1e-2


@pytest.mark.parametrize("ncells", [1, 2])
def test_coupling_matrix_is_the_scaled_one(ncells):
    h, hc = _leads()
    central = [hc]*ncells
    hn = h.get_no_multicell()
    a = heterostructures.build(h, h, central=central,
                               left_coupling=0.3*algebra.dagger(hn.inter))
    b = heterostructures.build(h, h, central=central,
                               scale_left_coupling=0.3)
    assert np.isclose(_didv(a), _didv(b), rtol=1e-10)


@pytest.mark.parametrize("ncells", [1, 2])
def test_extra_delta_broadens_the_central_region(ncells):
    """extra_delta_central=x adds i*x to every diagonal block of the
    inverse Green's function that the conductance is computed from"""
    from pyqula.transporttk.smatrix import get_central_gmatrix
    h, hc = _leads()
    ht = heterostructures.build(h, h, central=[hc]*ncells)
    ht.delta = 1e-6
    g0 = get_central_gmatrix(ht, energy=E)
    ht.extra_delta_central = 0.1
    g1 = get_central_gmatrix(ht, energy=E)
    assert len(g0) == len(g1)
    for i in range(len(g0)):
        d = np.array(g1[i][i]) - np.array(g0[i][i])
        assert np.allclose(d, 0.1j*np.identity(d.shape[0]), atol=1e-10)
