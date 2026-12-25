"""Terms and selections that are read off the positions of the sites, for a
position or a direction that falls on the edge of a rounding or of a branch"""
import numpy as np
import pytest

from pyqula import geometry, islands, kekule, potentials, sculpt


def test_kekule_does_not_depend_on_the_origin():
    """Moving every site by the same vector keeps the bands, the hexagon
    centers half way of a grid of 1e-3 included, for both Kekule terms"""
    def levels(shift):
        g = geometry.honeycomb_lattice().get_supercell(3)
        g.shift(np.array(shift))
        out = []
        for chiral in (False, True):
            h = g.get_hamiltonian(has_spin=False)
            if chiral: h.add_chiral_kekule(t1=0.2, t2=0.1j)
            else: h.add_kekule(0.2)
            out.append(np.linalg.eigvalsh(h.get_hk_gen()([0.13, 0.21, 0.])))
        return np.array(out)
    ref = levels([0.37, -0.61, 0.])
    for shift in ([0.0005, 0., 0.], [0., 0., 0.]):
        assert np.max(np.abs(levels(shift) - ref)) < 1e-10


def test_kekule_of_a_layer_that_is_not_flat():
    """Both Kekule terms couple the same bonds as in the flat layer, over a
    flake and over a supercell, for random heights and for a honeycomb with
    its two sublattices at different heights and bonds of length 1, up to
    the step of 1/3 of the diamond structure. A tilted flake as well"""
    def terms(g):
        h = g.get_hamiltonian(has_spin=False)
        k = [0.1, 0.2, 0.]
        out = [h.get_hk_gen()(k)]
        for add in (lambda: h.add_kekule(0.2),
                    lambda: h.add_chiral_kekule(t1=0.2, t2=0.1j)):
            add()
            out.append(h.get_hk_gen()(k))
        return np.diff(out, axis=0)
    def deformed(g, c, dz): # in-plane factor and heights
        g = g.copy()
        g.r = np.array(g.r)*[c, c, 1.] + dz[:, None]*np.array([0., 0., 1.])
        g.a1, g.a2 = c*np.array(g.a1), c*np.array(g.a2)
        g.r2xyz()
        return g
    flake = islands.get_geometry(name="honeycomb", n=6, nedges=6, rot=0.)
    cell = geometry.honeycomb_lattice().get_supercell(3)
    for g in (flake, cell):
        flat = terms(g)
        assert np.min(np.max(np.abs(flat), axis=(1, 2))) > 0.1
        noise = np.random.RandomState(1).uniform(-1., 1., len(g.r))
        layers = [deformed(g, 1., 1e-2*noise)]
        for step in (0.05, 1./3.):
            layers.append(deformed(g, np.sqrt(1 - step**2),
                                   step/2*np.array(g.sublattice)))
        if g is flake: layers.append(deformed(g, 1., 1e-2*g.r[:, 0]))
        for g1 in layers: assert np.allclose(terms(g1), flat)
    # a stack of buckled layers joined by vertical bonds: every site has the
    # two Kekule bonds of its own layer, and none between the layers
    stack = geometry.buckled_honeycomb_lattice(2).get_supercell(3)
    for m in terms(stack):
        assert np.all(np.sum(np.abs(m) > 1e-9, axis=1) == 2)


def test_the_corners_of_a_hexagonal_island():
    """The six corners are at the same distance, the one at 180 degrees too"""
    g = islands.get_geometry(name="honeycomb", n=6, nedges=6, rot=0.)
    d = [np.linalg.norm(g.r[sculpt.get_furthest(g, angle=a)[0]])
         for a in range(0, 360, 60)]
    assert np.allclose(d, d[0])


def test_the_harmonic_skyrmion_covers_the_sphere_once():
    """The texture of a triangular lattice, in a cell of 120 or of 60 degrees,
    has the period of the cell, it never vanishes, and its unit vector covers
    the sphere once per cell, from the solid angles of a mesh of triangles
    that can start anywhere. On a square 6x6 cell the same construction
    vanishes at the middle of the edges, so it is refused"""
    def angle(a, b, c):
        ab, bc, ca = [np.sum(x*y, axis=-1) for (x, y) in ((a, b), (b, c), (c, a))]
        return 2*np.angle(1 + ab + bc + ca
                          + 1j*np.sum(a*np.cross(b, c), axis=-1))
    lattice = geometry.triangular_lattice()  # a1 and a2 at 120 degrees
    g60 = lattice.get_supercell([[6, 0, 0], [6, 6, 0], [0, 0, 1]])
    for (g, start) in ((lattice.get_supercell(6), (0.013, 0.027)),
                       (lattice.get_supercell(6), (0.6, 0.2)),
                       (g60, (0.013, 0.027))):
        p = potentials.commensurate_skyrmion_harmonic(g)
        r0 = np.array([0.31, 0.12, 0.])
        for a in (g.a1, g.a2): assert np.allclose(p(r0 + a), p(r0))
        n = 40
        (x, y) = start
        m = np.array([[p((i + x)/n*g.a1 + (j + y)/n*g.a2) for j in range(n)]
                      for i in range(n)])
        norm = np.linalg.norm(m, axis=2)
        assert np.min(norm) > 0.05
        u = m/norm[:, :, None]
        b, d = np.roll(u, -1, 0), np.roll(u, -1, 1)
        c = np.roll(b, -1, 1)
        q = np.sum(angle(u, b, c) + angle(u, c, d))/(4*np.pi)
        assert abs(q - 1.) < 1e-6
    with pytest.raises(NotImplementedError):
        potentials.commensurate_skyrmion_harmonic(
            geometry.square_lattice().get_supercell(6))
    # and on the triangular 3x3 cell the vortex vanishes on every site
    with pytest.raises(ValueError):
        potentials.commensurate_skyrmion_harmonic(lattice.get_supercell(3))
