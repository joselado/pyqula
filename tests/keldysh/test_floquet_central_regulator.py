"""The regulator of the central blocks of the dense Floquet inversion.

The central blocks carry no broadening (test_floquet_central_broadening.py),
only a regulator i*1e-12 with no lesser part, so that a central state
coupled to nothing is not singular where a quasienergy lands on its level.

Two checks. On a dot between normal leads the regulator changes the current
only at the level of rounding, against the same calculation with it set to
zero. And a state coupled to nothing gives a finite integrand on its level:
in the normal state the spinful Nambu chain splits into two sectors related
by the spin flip, (c_up, c^dag_dn) and (c_dn, -c^dag_up), which carry the
same current. With the second sector of the dot cut from both leads, its
states are coupled to nothing, and the junction carries exactly half the
current of the junction with both sectors coupled, also at the quasienergy
of the level of the cut sector.
"""
import numpy as np
import pytest

from pyqula import algebra
from pyqula import geometry
from pyqula import heterostructures
from pyqula.keldyshtk import current
from pyqula.operators import get_electron, get_hole

LEVEL, V, C, DELTA = 0.05, 0.3, 0.1, 1e-3


def _tauz(h):
    return np.array((get_electron(h) - get_hole(h)).todense())


def _dot(cut=False):
    """A dot at LEVEL between normal chains; cut=True cuts the sector
    (c_dn, -c^dag_up) of the dot from both leads"""
    h = geometry.chain().get_hamiltonian()
    h.turn_nambu()
    hc = h.copy()
    hc.intra = hc.intra + LEVEL*_tauz(h)
    HT = heterostructures.build(h.copy(), h.copy(), central=[hc])
    HT.set_coupling(C)
    HT.delta = DELTA
    if cut:
        sz = np.real(np.diag(algebra.todense(
            h.get_operator("sz").get_matrix())))
        keep = np.diag((sz > 0).astype(float)) # (c_up, c^dag_dn)
        HT.left_coupling = keep@algebra.todense(HT.left_coupling)@keep
        HT.right_coupling = keep@algebra.todense(HT.right_coupling)@keep
    return HT


def _integrand(HT, q, nmax=2):
    tauz = algebra.todense(HT.Hl.get_operator("tauz").get_matrix())
    return current.current_integrand(HT, V, q, nmax,
            np.array(tauz, dtype=np.complex128), delta=DELTA)


def test_the_regulator_does_not_move_the_current(monkeypatch):
    I = _dot().get_dc_current(V, fixed_nmax=3, quadrature="fixed")
    monkeypatch.setattr(current, "_CENTRAL_REGULATOR", 0.)
    I0 = _dot().get_dc_current(V, fixed_nmax=3, quadrature="fixed")
    assert abs(I) > 0.1 # 0.318 against the static reference
    assert abs(I - I0) < 1e-10*abs(I0), (I, I0)


@pytest.mark.parametrize("q", [LEVEL, LEVEL + 1e-13, LEVEL + V/7.])
def test_a_state_coupled_to_nothing_is_not_singular(q):
    """q = LEVEL lands exactly on the level of the cut sector, where the
    inversion was singular without the regulator"""
    half = _integrand(_dot(cut=True), q)
    full = _integrand(_dot(), q)
    assert np.isfinite(half)
    assert abs(full) > 1e-3
    assert abs(half - full/2.) < 1e-9*abs(full), (half, full)
