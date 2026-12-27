import numpy as np
import pytest

from pyqula import geometry, klist
from pyqula.kpointstk import labels


def test_the_two_hexagonal_corners_are_opposite():
    """K' is defined as -K, and that relation is what makes a G-K-M-K'-G
    path close; it is the one label built by recursion"""
    g = geometry.honeycomb_lattice()
    k = np.array(labels.label2k(g, "K"))
    kp = np.array(labels.label2k(g, "K'"))
    assert np.max(np.abs(k + kp)) < 1e-12
    assert np.max(np.abs(k)) > 1e-3 # not the trivial k=0 solution


def test_K_is_the_dirac_point_or_is_refused():
    """The zone of the [1,2] supercell of graphene is not a hexagon, although
    its lattice vectors are at 60 degrees, so it has no K. In the cells whose
    zone is a hexagon the bands of graphene touch at zero energy at K. The
    buckled honeycomb lattice is a film of diamond, whose third lattice
    vector is tilted, and its zone is the same hexagon"""
    g0 = geometry.honeycomb_lattice()
    with pytest.raises(ValueError):
        labels.label2k(g0.get_supercell([1, 2]), "K")
    for g in (g0, g0.get_supercell([2, 2]),
              geometry.buckled_honeycomb_lattice()):
        h = g.get_hamiltonian(has_spin=False)
        e = h.get_bands(kpath=[labels.label2k(g, "K")], write=False)[1]
        assert np.min(np.abs(e)) < 1e-10
    g0.add_strain(0.05) # unequal lengths, and still the corner of the crystal
    assert np.allclose(labels.label2k(g0, "K"), [-1/3, -1/3, 0.])


def test_every_vertex_is_on_the_path_of_a_long_cell():
    """In the [1,12] cell of the square lattice the segments X-M and Y-G are
    shorter than the spacing of the path, and the path holds its five
    vertices in order"""
    g = geometry.square_lattice().get_supercell([1, 12])
    vs = [[0., 0., 0.], [.5, 0., 0.], [.5, .5, 0.], [0., .5, 0.], [0., 0., 0.]]
    for path in (klist.get_qpath(g, ["G", "X", "M", "Y", "G"], write=False),
                 klist.interpolate_path(g, vs, 6)):
        i = 0
        for v in vs: # in the order of the path
            while np.max(np.abs(path[i] - v)) > 1e-10:
                i += 1 # an IndexError when the vertex is missing
            i += 1
