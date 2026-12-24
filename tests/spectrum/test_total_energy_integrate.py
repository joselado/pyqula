import numpy as np

from pyqula import geometry


def test_integrated_total_energy_is_the_brillouin_zone_mean():
    """The total energy per unit cell is the mean over one Brillouin zone,
    so the adaptive integration gives the analytic -4/pi of the half-filled
    spinful chain and the mesh energy of a square lattice. It used to
    integrate over two zones per direction without dividing, four times
    the mesh value in 2D, and it raised in 1D"""
    h = geometry.chain().get_hamiltonian()
    e1 = h.get_total_energy(mode="integrate", tol=1e-6)
    assert abs(e1-(-4./np.pi)) < 1e-5
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite(0.3)
    emesh = h.get_total_energy(nk=100, mode="mesh")
    eint = h.get_total_energy(mode="integrate", tol=1e-4)
    assert abs(eint-emesh) < 1e-3


def test_integrated_total_energy_in_3d():
    """A diamond insulator with Rashba and a tilted field against its k-mesh,
    which is converged at nk=16 because the bands are smooth"""
    h = geometry.diamond_lattice().get_hamiltonian()
    h.add_sublattice_imbalance(1.)
    h.add_rashba(0.3)
    h.add_zeeman([0.1, 0.2, 0.3])
    e = h.get_total_energy(mode="integrate")
    assert abs(e - h.get_total_energy(nk=16)) < 1e-5
