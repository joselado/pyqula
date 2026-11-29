"""h.get_chern(nk=...) takes nk as one number or one per direction, like
the k-mesh it sums over. A list or an array raised a TypeError, since the
plaquette and the normalization took nk as a number."""
import numpy as np

from pyqula import geometry


def haldane():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_haldane(0.1)
    return h


def test_a_list_of_nk_gives_the_chern_number_of_a_number():
    h = haldane()
    c0 = h.get_chern(nk=12,write=False)
    assert abs(c0-round(c0)) < 1e-6 and round(c0) != 0
    for nk in [[12,12],np.array([12,12])]:
        assert abs(h.get_chern(nk=nk,write=False)-c0) < 1e-10
    # a rectangular mesh: the plaquettes close on the mesh in each
    # direction, so the sum is the same integer
    for nk in [[10,14],[14,10],[8,12]]:
        assert abs(h.get_chern(nk=nk,write=False)-c0) < 1e-10


def test_qtci_takes_a_list_of_nk():
    h = haldane()
    c0 = h.get_chern(nk=8,integration="qtci",write=False)
    c = h.get_chern(nk=[8,8],integration="qtci",write=False)
    assert abs(c-c0) < 1e-12
