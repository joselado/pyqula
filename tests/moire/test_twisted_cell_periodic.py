"""The cell of a twisted multilayer is periodic and right-handed.

A twisted multilayer is built from one commensurate supercell of a layer
(specialgeometry.twisted_layer_cell). A rotated layer is that supercell
turned by the twist angle and folded back into the cell. This is a
periodic layer only for the sense of rotation that the supercell is
commensurate with. With the opposite sense the number of sites is still
right, but the layer has broken bonds at the boundary of the cell. So the
test counts bonds: every site has three first neighbors in its own layer,
in its cell or in a neighboring one.

The lattice vectors are right-handed, a1 x a2 along +z, so h.get_chern()
on a twisted cell has the sign that it has on the primitive cell of a
layer, which is the sign of the Cartesian Hall conductivity."""
import numpy as np
import pytest

from pyqula import geometry, specialgeometry


def neighbors_in_layer(g):
    """number of sites at distance 1 and at the same height, for every
    site, counting the sites of the neighboring cells"""
    r = np.array(g.r, dtype=float)
    a1, a2 = np.array(g.a1, dtype=float), np.array(g.a2, dtype=float)
    n = np.zeros(len(r), dtype=int)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            d = r[:, None, :] - (r[None, :, :] + i*a1 + j*a2)
            same = np.abs(d[:, :, 2]) < 1e-6
            dist = np.linalg.norm(d[:, :, 0:2], axis=2)
            n += np.sum(same & (np.abs(dist - 1.) < 1e-6), axis=1)
    return n


def left_handed_honeycomb():
    """the honeycomb lattice with a1 and a2 exchanged"""
    return geometry.honeycomb_lattice().get_supercell(
            [[0, 1, 0], [1, 0, 0], [0, 0, 1]])


# name: (builder, number of sites); the cell of m0 holds 3 m0^2 + 3 m0 + 1
# unit cells of each honeycomb layer
builders = {
    "bilayer": (lambda: specialgeometry.twisted_bilayer(1), 28),
    "bilayer of a left-handed layer": (
        lambda: specialgeometry.twisted_bilayer(1, g=left_handed_honeycomb()),
        28),
    "generalized": (
        lambda: specialgeometry.generalized_twisted_multilayer(1, rot=[0, 1]),
        28),
    # the first layer rotated: the cell is the one of the unrotated layers
    "double bilayer": (
        lambda: specialgeometry.parse_twisted_multimultilayer(
            [["AB", "BA"], [1, 0]], n=1), 56),
}


@pytest.mark.parametrize("name", list(builders))
def test_twisted_cell_is_periodic_and_right_handed(name):
    build, nsites = builders[name]
    g = build()
    assert len(g.r) == nsites
    assert np.all(neighbors_in_layer(g) == 3)
    l1, l2 = np.linalg.norm(g.a1), np.linalg.norm(g.a2)
    assert abs(l1 - l2) < 1e-8
    assert abs(g.a1 @ g.a2/(l1*l2) - 0.5) < 1e-8 # at 60 degrees
    assert np.cross(g.a1, g.a2)[2] > 0. # right-handed


def test_twisted_bilayer_has_the_chern_number_of_its_layers():
    """Two decoupled Haldane layers (the first-neighbor Hamiltonian has no
    interlayer hopping at this distance): the Chern number is twice the one
    of the primitive honeycomb cell, +2"""
    def haldane(g):
        h = g.get_hamiltonian(has_spin=False)
        h.add_haldane(0.1)
        return h
    c0 = haldane(geometry.honeycomb_lattice()).get_chern(nk=20)
    c = haldane(specialgeometry.twisted_bilayer(1)).get_chern(nk=20)
    assert abs(c0 - 1.) < 1e-6
    assert abs(c - 2*c0) < 1e-6
