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
    """Heights that vary by much less than a bond, over a flake and over a
    supercell, keep every bond of the Kekule order of the flat layer"""
    flake = islands.get_geometry(name="honeycomb", n=6, nedges=6, rot=0.)
    cell = geometry.honeycomb_lattice().get_supercell(3)
    for r in (flake.r, cell.multireplicas(2)):
        flat = kekule.kekule_matrix(r)
        z = np.random.RandomState(1).uniform(-1., 1., len(r))
        for dz in (3e-4*z, 3e-4*r[:, 0]/np.max(r[:, 0])): # noise and a tilt
            r1 = r + dz[:, None]*np.array([0., 0., 1.])
            assert np.allclose(kekule.kekule_matrix(r1), flat)


def test_the_corners_of_a_hexagonal_island():
    """The six corners are at the same distance, the one at 180 degrees too"""
    g = islands.get_geometry(name="honeycomb", n=6, nedges=6, rot=0.)
    d = [np.linalg.norm(g.r[sculpt.get_furthest(g, angle=a)[0]])
         for a in range(0, 360, 60)]
    assert np.allclose(d, d[0])


def test_the_harmonic_skyrmion_covers_the_sphere_once():
    """The texture of a triangular lattice has the period of the cell, it
    never vanishes, and its unit vector covers the sphere once per cell, from
    the solid angles of a mesh of triangles that can start anywhere. On a
    square 6x6 cell the same construction vanishes at the middle of the edges,
    so it is refused"""
    def angle(a, b, c):
        ab, bc, ca = [np.sum(x*y, axis=-1) for (x, y) in ((a, b), (b, c), (c, a))]
        return 2*np.angle(1 + ab + bc + ca
                          + 1j*np.sum(a*np.cross(b, c), axis=-1))
    g = geometry.triangular_lattice().get_supercell(6)
    p = potentials.commensurate_skyrmion_harmonic(g)
    r0 = np.array([0.31, 0.12, 0.])
    for a in (g.a1, g.a2): assert np.allclose(p(r0 + a), p(r0))
    n = 40
    for (x, y) in ((0.013, 0.027), (0.6, 0.2)):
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
