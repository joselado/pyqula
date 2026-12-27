"""selected_bands2d resolves a degenerate level with its operator, as
get_bands does: on the spin-degenerate honeycomb lattice every band is a
Kramers doublet, and in the basis that sx fixes each state has <sx> = +1
or -1, the same at every k-point whatever basis eigh returns (it gave 0)."""
import numpy as np

from pyqula import geometry
from pyqula import spectrum


def test_doublet_in_the_basis_of_the_operator():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    bands = spectrum.selected_bands2d(h, nindex=[-1, 1], nk=4,
                                      operator="sx", write=False)
    for b in bands:
        assert np.max(np.abs(np.abs(b[:, 3]) - 1.)) < 1e-8
    sx = h.get_bands(kpath=[[0.1, 0.2, 0.]], operator="sx", write=False)[2]
    assert np.max(np.abs(np.abs(sx) - 1.)) < 1e-8 # the same as get_bands


def test_the_bands_of_a_metal_stay_at_their_k_points():
    """The single band of the triangular lattice is above zero in a part of
    the zone and below it in the rest: the two bands counted from zero
    energy share the k-points, and each one holds the energy of its own"""
    h = geometry.triangular_lattice().get_hamiltonian(has_spin=False)
    below, above = spectrum.selected_bands2d(h, nindex=[-1, 1], nk=7,
                                             reciprocal=False, write=False)
    assert np.all(below[:, :2] == above[:, :2])
    hk = h.get_hk_gen()
    e = np.array([np.real(hk([x, y, 0.])[0, 0]) for (x, y) in below[:, :2]])
    assert np.min(e) < -1. and np.max(e) > 1.
    assert np.all(np.isnan(below[:, 2]) == (e > 0.))
    assert np.all(np.isnan(above[:, 2]) == (e <= 0.))
    assert np.allclose(np.fmax(below[:, 2], above[:, 2]), e, atol=1e-8)
