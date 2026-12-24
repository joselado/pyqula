"""align.most_perp_basis rotates a spin texture, so it keeps its scalar
chirality."""
import numpy as np

from pyqula.classicalspintk.align import most_perp_basis


def test_most_perp_basis_keeps_the_scalar_chirality():
    """A cone of six spins in a generic frame has the same
    S1.(S2 x S3) before and after, for every random start of the minimization,
    and afterwards the axis of the cone is the z axis"""
    phi = 2*np.pi*np.arange(6)/6.
    vs = np.array([np.cos(phi), np.sin(phi), 0.4+0.*phi]).T
    vs = vs/np.sqrt(1.+0.4**2)
    (a, b, c) = (0.7, 1.1, -0.4) # a rotation with three angles
    def rot(i, j, t):
        m = np.identity(3)
        m[i, i] = m[j, j] = np.cos(t)
        m[i, j] = -np.sin(t) ; m[j, i] = np.sin(t)
        return m
    vs = vs@(rot(0, 1, a)@rot(1, 2, b)@rot(0, 1, c)).T
    def chirality(m): return m[0]@np.cross(m[1], m[2])
    assert abs(chirality(vs)) > 0.1
    for i in range(8):
        ms = most_perp_basis(vs)
        assert np.allclose(ms@ms.T, vs@vs.T, atol=1e-10)
        assert abs(chirality(ms)-chirality(vs)) < 1e-10
        assert np.allclose(np.abs(ms[:, 2]), 0.4/np.sqrt(1.16), atol=1e-4)
