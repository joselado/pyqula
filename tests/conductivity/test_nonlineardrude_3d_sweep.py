"""The component sweep of the nonlinear Drude conductivity in 3D.

On the cubic lattice with isotropic hopping, a d-wave spin splitting
s J sin k_a sin k_b in the xz plane is the one in the xy plane with y and z
exchanged, and the Gamma-centered mesh is mapped onto itself by that
exchange. So the selection-rule sweep, a maximum over every component of
each order, must give the same numbers for the two magnets, and the xz one
must respond at first order like the xy one.
"""

import numpy as np

from pyqula import geometry
from pyqula import conductivity
from pyqula.multihopping import MultiHopping


def _dwave(a, b, J=0.3):
    """Spinful cubic lattice, hopping -1, onsite 0.5, with the spin
    splitting s J sin k_a sin k_b = s (J/2) [cos(k_a-k_b) - cos(k_a+k_b)]"""
    sz = np.diag([1., -1.]).astype(complex)
    s0 = np.eye(2, dtype=complex)
    h = geometry.cubic_lattice().get_hamiltonian(has_spin=True)
    dd = {(0, 0, 0): 0.5*s0}
    for i in range(3):
        R = np.zeros(3, dtype=int)
        R[i] = 1
        dd[tuple(R)] = -1.*s0
        dd[tuple(-R)] = -1.*s0
    for sign, c in [(-1, J/4.), (1, -J/4.)]: # k_a - k_b, then k_a + k_b
        R = np.zeros(3, dtype=int)
        R[a] = 1
        R[b] = sign
        dd[tuple(R)] = c*sz
        dd[tuple(-R)] = c*sz
    h.set_multihopping(MultiHopping(dd))
    return h


def test_xz_and_xy_dwave_magnets_give_the_same_orders():
    kw = dict(lmax=3, nk=24, T=0.1)
    oxy = conductivity.nonlinear_drude_orders(_dwave(0, 1), **kw)
    oxz = conductivity.nonlinear_drude_orders(_dwave(0, 2), **kw)
    assert oxy[1] > 1e-3 # a d-wave magnet responds at first order
    assert np.allclose(oxz, oxy, rtol=1e-8, atol=1e-12*oxy[1])
