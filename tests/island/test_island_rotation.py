import numpy as np
import pytest

from pyqula import geometry, islands


@pytest.mark.parametrize("kwargs, order", [
    (dict(name="honeycomb", n=5, nedges=6), 6),
    (dict(name="honeycomb", n=3, nedges=6, rot=0.2), 6),
    (dict(name="triangular", n=4, nedges=3), 3),
    (dict(name="kagome", n=3, nedges=6), 6),
    (dict(name="honeycomb", shape="flower", r=6., nedges=6), 6),
    (dict(name="lieb", shape="flower", r=6., nedges=4), 4),
    (dict(geo=geometry.triangular_lattice().get_supercell((2, 3)), n=4,
        nedges=6), 6),
    (dict(geo=geometry.kagome_lattice().get_supercell((1, 3)),
        shape="flower", r=6., nedges=3), 3)])
def test_an_island_has_the_rotation_that_its_shape_shares_with_the_lattice(
        kwargs, order):
    """A hexagonal flake is cut around a point where the lattice has the
    rotation of the hexagon, and the sites that are exactly on its edges are
    all in or all out. A supercell is the same crystal, although its vectors
    do not rotate into each other. The rotation by 2 pi/order then maps the
    sites onto themselves, and since it commutes with the first-neighbor
    hopping, the states of angular momentum m and -m are degenerate."""
    g = islands.get_geometry(**kwargs)
    r = g.r - np.mean(g.r, axis=0)
    c, s = np.cos(2*np.pi/order), np.sin(2*np.pi/order)
    moved = np.stack([c*r[:, 0] - s*r[:, 1], s*r[:, 0] + c*r[:, 1]], axis=1)
    d = np.linalg.norm(moved[:, None, :] - r[None, :, :2], axis=2)
    image = np.argmin(d, axis=1)
    assert np.max(np.min(d, axis=1)) < 1e-6
    h = np.array(g.get_hamiltonian(has_spin=False).intra)
    e, v = np.linalg.eigh(h)
    p = np.zeros(h.shape)
    p[image, np.arange(len(r))] = 1.  # the rotation of the orbitals
    # number of pairs of states with a complex rotation eigenvalue
    npair = np.sum(np.abs(np.linalg.eigvals(p).imag) > 1e-6)//2
    assert npair > 0
    assert np.sum(np.diff(e) < 1e-8) >= npair


def test_a_hexagonal_graphene_flake_has_6n2_sites():
    """The zigzag hexagon with n hexagons on its side has 6 n^2 sites, for n
    even and odd, whatever cell the lattice is given with."""
    for n in (2, 3, 4, 5, 7):
        g = islands.get_geometry(name="honeycomb", n=n, nedges=6)
        assert len(g.r) == 6*n**2
    g = geometry.honeycomb_lattice().get_supercell((2, 1))
    g = islands.get_geometry(geo=g, n=5, nedges=6)
    assert len(g.r) == 6*5**2


def test_an_island_does_not_depend_on_the_cell_nor_on_a_lattice_shift():
    """a1 and a2-2a1 generate the same triangular lattice as a1 and a2, and
    a shift by a lattice vector leaves the lattice where it was, so the
    island has the same number of sites"""
    g = geometry.triangular_lattice()
    skewed = g.copy()
    skewed.a2 = g.a2 - 2*g.a1
    skewed.get_fractional()
    for kwargs in (dict(n=5, nedges=6), dict(n=5, nedges=3),
                   dict(shape="flower", r=5., nedges=6)):
        n0, n1 = [len(islands.get_geometry(geo=gi.copy(), clean=False,
                                           **kwargs).r) for gi in (g, skewed)]
        assert n0 == n1
    shift = np.array([1e-3, 0., 0.]) # no site on an edge
    n0, n1 = [len(islands.get_geometry(name="triangular", n=2, shift=s).r)
              for s in (shift, shift + 4*g.a1)]
    assert n0 == n1


def test_a_buckled_flower_is_the_flat_one():
    """Seen from above, the buckled honeycomb lattice of the diamond structure
    is the flat one with bonds of length sqrt(8)/3. So the same shape in
    units of that length keeps the same sites, half of them at each height,
    although the sixfold rotation of the buckled lattice exchanges the two
    heights"""
    f = np.sqrt(8)/3
    flat, buckled = [islands.get_geometry(geo=g, shape="flower", nedges=6,
        r=8.*s, dr=s) for (g, s) in ((geometry.honeycomb_lattice(), 1.),
                                     (geometry.buckled_honeycomb_lattice(), f))]
    assert len(buckled.r) == len(flat.r)
    assert np.sum(buckled.z > 0.) == np.sum(buckled.z < 0.)
    d = [np.sort(np.linalg.norm(r[:, :2], axis=1)) for r in
         (flat.r, buckled.r/f)]
    assert np.allclose(d[0], d[1], atol=1e-6)
