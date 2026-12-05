"""h.get_anomalous_hall_conductivity of 3D crystals, a conductivity per unit
length in units of e^2/h, with the plane chosen by direction=.

The invariants: a stack of decoupled Chern layers with spacing c gives
C/c, and in a metal the 2D result per spacing, exactly on the grid and
exactly with the tetrahedra when the 2D layer is meshed in the basis
(a1,-a2), whose triangles are the projections of the tetrahedra; with an
interlayer hopping the tetrahedra converge at second order to the mean over
kz of the 2D slices; and rotating the crystal moves the result to the
rotated plane.
"""
import numpy as np

from pyqula import geometry
from pyqula import multihopping


def _dense(m):
    return np.array(m.todense()) if hasattr(m, "todense") else np.array(m)


def _haldane(t2=0.1, imbalance=0.2):
    """Spinless Haldane model with a staggered onsite, C=1 at half filling,
    gap from -0.25 to 0.25, a metal at fermi=0.5"""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    h.add_haldane(t2)
    h.add_sublattice_imbalance(imbalance)
    return h


def _mass(tm):
    return np.diag([tm, -tm]).astype(np.complex128)


def _stack(h2, c=2., tm=0.):
    """3D crystal of copies of the 2D h2 stacked along z with spacing c,
    with the interlayer hopping diag(tm,-tm), a mass that depends on kz"""
    h = h2.copy()
    h.geometry.a3 = np.array([0., 0., c])
    h.geometry.dimensionality = 3
    hd = {(R[0], R[1], 0): _dense(m) for R, m in h2.get_hopping_dict().items()}
    if tm != 0.:
        hd[(0, 0, 1)] = _mass(tm)
        hd[(0, 0, -1)] = _mass(tm)
    h.dimensionality = 3
    h.set_multihopping(multihopping.MultiHopping(hd))
    return h


def test_decoupled_chern_layers_give_c_over_the_spacing():
    """In the gap, C/c, the same number as the 2D Chern number per spacing
    to rounding, with the Bloechl term or without it"""
    h2 = _haldane()
    h3 = _stack(h2, c=2.)
    for bloechl in (True, False):
        s2 = h2.get_anomalous_hall_conductivity(nk=24, bloechl=bloechl)
        s3 = h3.get_anomalous_hall_conductivity(nk=24, bloechl=bloechl)
        assert abs(s2-1.) < 1e-2, s2
        assert abs(2.*s3-s2) < 1e-12, (s3, s2)


def test_coupled_insulator_is_quantized():
    """With the kz dependent mass and the Fermi level in the gap, every
    slice has C=1, so sigma_xy = 1/c (to 6e-4 at nk=32, where the gap of
    0.3 is resolved), and nothing flows in the other planes, since Omega_x
    and Omega_y are odd in kz"""
    h3 = _stack(_haldane(), c=2., tm=0.05)
    s = h3.get_anomalous_hall_conductivity(nk=32)
    assert abs(2.*s-1.) < 2e-3, s
    for d in ("yz", "zx"):
        assert abs(h3.get_anomalous_hall_conductivity(nk=12,
                direction=d)) < 1e-12
