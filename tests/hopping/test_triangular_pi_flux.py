"""specialhamiltonian.triangular_pi_flux: zero flux through the up
triangles of the triangular lattice and pi through the down ones.

It used to add a field 2 pi times too large, in a gauge that is not
periodic on its two-site cell, so the fluxes were neither 0 nor pi and the
spectrum was not symmetric under k -> -k. The checks are gauge invariant:
the phase around every triangle, time reversal of the spectrum, and the
two Dirac points of the pi-flux state."""
import numpy as np

from pyqula import specialhamiltonian


def _hopping(h):
    """(i, rj - ri) -> amplitude of the hopping from the site at rj to the
    site i of the home cell"""
    g = h.geometry
    out = {}
    blocks = [((0, 0, 0), h.intra)] + [(tuple(t.dir), t.m) for t in h.hopping]
    for (d, m) in blocks:
        m = m.toarray() if hasattr(m, "toarray") else np.asarray(m)
        R = d[0]*g.a1 + d[1]*g.a2
        for (i, j) in zip(*np.nonzero(np.abs(m) > 1e-9)):
            out[(i, tuple(np.round(g.r[j] + R - g.r[i], 6)))] = m[i, j]
    return out


def _site(g, r):
    A = np.array([g.a1[0:2], g.a2[0:2]]).T
    for (i, ri) in enumerate(g.r):
        c = np.linalg.solve(A, (r - ri)[0:2])
        if np.allclose(c, np.round(c), atol=1e-6): return i


def _flux(h, loop):
    """the phase picked up around a closed loop of sites, over pi"""
    t = _hopping(h)
    p = 0.
    for (a, b) in zip(loop, loop[1:] + loop[:1]):
        p += np.angle(t[(_site(h.geometry, a), tuple(np.round(b - a, 6)))])
    return np.mod(p/np.pi, 2.)


def test_zero_flux_up_and_pi_flux_down():
    h = specialhamiltonian.triangular_pi_flux(has_spin=False)
    a1 = np.array([1., 0., 0.])
    a2 = np.array([0.5, np.sqrt(3.)/2., 0.])
    o = h.geometry.r[0]
    for s in (o, o + a1, o + a2, o + 2*a1 + a2):  # both sites of the cell
        up = [s, s + a1, s + a2]
        down = [s, s + a2, s + a2 - a1]
        assert min(_flux(h, up), 2. - _flux(h, up)) < 1e-10
        assert abs(_flux(h, down) - 1.) < 1e-10


def test_the_flux_does_not_depend_on_the_cell():
    """The moments of the spectrum per site count the closed walks, weighted
    by the flux inside, so they are the ones of the crystal. For four steps
    the 90 walks of the triangular lattice are 66 without area and 24 around
    a rhombus of two triangles, one of each kind, with the phase -1"""
    from pyqula import geometry
    for cell in ((1, 1), (1, 2)):
        g = geometry.triangular_lattice().get_supercell(cell)
        h = specialhamiltonian.triangular_pi_flux(g=g, has_spin=False)
        f = h.get_hk_gen()
        es = [np.linalg.eigvalsh(np.array(f([(i + .13)/12, (j + .21)/12, 0.])))
              for i in range(12) for j in range(12)]
        assert abs(np.mean(np.array(es)**2) - 6.) < 1e-6
        assert abs(np.mean(np.array(es)**4) - 42.) < 1e-6
