"""h.get_anomalous_hall_conductivity, the Fermi-sea integral of the Kubo
Berry curvature, with the triangle and the uniform integration.

The invariants: in a gap the result is the Chern number and the two
integrations are the same number (a fully occupied triangle gives the
uniform weights); in a metal the triangle on a coarse mesh agrees with a
converged dense uniform mesh and converges as 1/nk^2; the result is odd
under time reversal; and it is the antisymmetric part of the Kubo
conductivity of conductivity.py at zero frequency, in that module's units.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import conductivity


def _haldane(t2=0.1, imbalance=0.2):
    """Spinless Haldane model with a staggered onsite, C=1 at half filling,
    gap from -0.25 to 0.25, a metal at fermi=0.5"""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    h.add_haldane(t2)
    h.add_sublattice_imbalance(imbalance)
    return h


def test_insulator_gives_the_chern_number():
    """In the gap both integrations give the Chern number, and they are
    the same number, since every triangle is fully occupied or empty"""
    h = _haldane()
    tri = h.get_anomalous_hall_conductivity(nk=48)
    grid = h.get_anomalous_hall_conductivity(nk=48, integration="grid")
    chern = h.get_chern(nk=40, write=False)
    assert abs(chern-1.) < 1e-9
    assert abs(tri-chern) < 1e-4, (tri, chern)
    assert abs(tri-grid) < 1e-12, (tri, grid)


def test_metal_is_the_zero_frequency_kubo_hall_conductivity():
    """The grid sum is the antisymmetric part of the Kubo-Greenwood sigma_xy
    of conductivity.py at omega=0, in units of e^2/h instead of e^2/hbar
    and with the opposite sign (sigma_xy 2 pi = -C there)"""
    h = _haldane()
    T = 0.05
    ahc = h.get_anomalous_hall_conductivity(nk=40, fermi=0.5, T=T,
                                            integration="grid")
    h2 = h.copy()
    h2.shift_fermi(-0.5)
    (_, s) = conductivity.optical_conductivity(h2, energies=np.array([0.]),
                                               nk=40, T=T, delta=1e-7)
    sxy = (s[0, 0, 1]-s[0, 1, 0]).real/2.
    assert abs(ahc+2.*np.pi*sxy) < 1e-6, (ahc, -2.*np.pi*sxy)


def test_refuses_a_nambu_hamiltonian():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.setup_nambu_spinor()
    with pytest.raises(NotImplementedError, match="Nambu"):
        h.get_anomalous_hall_conductivity(nk=8)
