"""`get_supercell` used to return `self` for the no-op cases (nsuper=1,
nsuper=None, a zero-dimensional system), so a caller that mutated the
"supercell" was silently mutating the object it had asked about."""
import numpy as np

from pyqula import geometry


def bandwidth(h):
    (k, e) = h.get_bands()
    return np.max(e) - np.min(e)


def test_a_trivial_supercell_does_not_leak_back_into_the_hamiltonian():
    """The n=1 iteration of a parameter sweep used to hand back the base
    Hamiltonian itself, so the Zeeman field it added stayed there for good."""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    b0 = bandwidth(h)
    for n in [1, 2]:
        hn = h.get_supercell(n)
        assert hn is not h
        hn.add_zeeman([0., 0., 0.5])
    assert abs(bandwidth(h) - b0) < 1e-8, (bandwidth(h), b0)


def test_a_rotation_by_zero_does_not_leak_back_into_the_geometry():
    """A sweep over angles that shifts each rotated geometry leaves the
    original sites where they were, also for the angle zero"""
    g = geometry.honeycomb_lattice()
    r0 = np.array(g.r)
    for angle in (0., 30.):
        g.rotate(angle).shift([1., 0., 0.])
        assert np.max(np.abs(g.r - r0)) < 1e-12, angle
