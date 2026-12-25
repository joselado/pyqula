"""Where the boundary selfenergy of Embedding(h,selfenergy=) sits."""
import numpy as np

from pyqula import geometry, embedding


def test_boundary_selfenergy_is_only_on_the_cut_bonds_of_a_lieb_cell():
    """The Lieb lattice has sites with two and with four neighbors, so the
    number of neighbors alone does not tell the edge. The sites with a bond
    cut are the ones the hoppings between cells reach, and with the
    selfenergy on them the flat band survives in the center"""
    h = geometry.lieb_lattice().get_supercell(5).get_hamiltonian(
        has_spin=False)
    cut = np.zeros(h.intra.shape[0], dtype=bool)
    for (d, m) in h.get_dict().items():
        if tuple(d) != (0, 0, 0):
            cut |= np.sum(np.abs(np.array(m)), axis=1) > 1e-8
    assert 0 < np.sum(cut) < len(cut)/2
    e, delta = 0., 0.02
    G = np.linalg.inv((e + 1j*delta)*np.identity(len(cut)) - np.array(h.intra)
                      + 1j*np.diag(cut))
    d = embedding.Embedding(h, selfenergy=1.).get_ldos(energy=e,
                                                       delta=delta)[2]
    assert np.allclose(d, -np.diag(G).imag/np.pi, rtol=1e-8)
