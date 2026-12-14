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
