import numpy as np

from pyqula import geometry
from pyqula.multihopping import MultiHopping


def test_gap_does_not_depend_on_the_origin_of_the_momentum():
    """The hoppings t_n exp(2 pi i phi.n) give the bands at k+phi, so the gap
    stays the one of the honeycomb lattice with a mass m, 2m. For this phi
    the band edge lies at a small negative k"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.2)
    phi = np.array([0.3485, 0.6711, 0.])
    h.set_multihopping(MultiHopping(
        {n: m*np.exp(2j*np.pi*phi.dot(n)) for n, m in h.get_dict().items()}))
    for robust in (True, False):
        assert abs(h.get_gap(robust=robust) - 0.4) < 1e-8


def test_band_edges_of_a_rashba_metal_in_a_field():
    """The spin-split valleys of a triangular lattice with Rashba coupling and
    an in-plane field, against the closed form of the 2x2 bands on a fine
    mesh, for the two edges and two directions of the field"""
    n = 900
    k = np.arange(n)/n
    kx, ky = np.meshgrid(k, k, indexing="ij")
    for (rashba, field, angle) in [(0.22, 0.4, 5.89), (0.5, 0.45, 2.2)]:
        h = geometry.triangular_lattice().get_hamiltonian(tij=[-1.])
        h.add_rashba(rashba)
        h.add_zeeman([field*np.cos(angle), field*np.sin(angle), 0.])
        hk = sum(np.array(m)[:, :, None, None]
                 * np.exp(2j*np.pi*(d[0]*kx + d[1]*ky))
                 for d, m in h.get_dict().items())
        mean = (hk[0, 0] + hk[1, 1]).real/2.
        split = np.sqrt(((hk[0, 0] - hk[1, 1]).real/2.)**2 + abs(hk[0, 1])**2)
        emin, emax = h.get_bandwidth()
        # the mesh sits above the minimum by its curvature, up to 1e-4
        assert -1e-4 < emin - np.min(mean - split) < 1e-10
        assert -1e-10 < emax - np.max(mean + split) < 1e-4
