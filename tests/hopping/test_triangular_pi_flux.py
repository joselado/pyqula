"""specialhamiltonian.triangular_pi_flux: zero flux through the up
triangles of the triangular lattice and pi through the down ones.

It used to add a field 2 pi times too large, in a gauge that is not
periodic on its two-site cell, so the fluxes were neither 0 nor pi and the
spectrum was not symmetric under k -> -k. The checks are gauge invariant:
the phase around every triangle, time reversal of the spectrum, and the
two Dirac points of the pi-flux state."""
import numpy as np
import pytest

from pyqula import specialhamiltonian


def _hk(h, k):
    m = h.get_hk_gen()(k)
    return m.toarray() if hasattr(m, "toarray") else np.asarray(m)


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


@pytest.mark.parametrize("has_spin", [False, True])
def test_spectrum_is_time_reversal_symmetric(has_spin):
    """0 and pi are their own time reverse, so E(k) = E(-k)"""
    h = specialhamiltonian.triangular_pi_flux(has_spin=has_spin)
    for k in ([0.13, 0.37, 0.], [0.31, -0.22, 0.], [0.07, 0.61, 0.]):
        mk = _hk(h, k)
        assert np.max(np.abs(mk - mk.conj().T)) < 1e-12
        e1 = np.linalg.eigvalsh(mk)
        e2 = np.linalg.eigvalsh(_hk(h, [-x for x in k]))
        assert np.allclose(e1, e2, atol=1e-12)


def test_two_dirac_points_at_zero_energy():
    """the two bands touch at zero energy at two points of the zone of the
    two-site cell, with a linear dispersion around them, and span [-3, 3]"""
    h = specialhamiltonian.triangular_pi_flux(has_spin=False)
    n = 48
    ks = [(i/n, j/n) for i in range(n) for j in range(n)]
    es = np.array([np.linalg.eigvalsh(_hk(h, [a, b, 0.])) for (a, b) in ks])
    gap = es[:, 1] - es[:, 0]
    touching = [ks[i] for i in np.nonzero(gap < 1e-10)[0]]
    assert len(touching) == 2
    for k0 in touching:
        assert np.allclose(es[ks.index(k0)], 0., atol=1e-10)
        g1, g2 = [np.diff(np.linalg.eigvalsh(_hk(h, [k0[0] + dk, k0[1], 0.])))[0]
                  for dk in (1e-3, 2e-3)]
        assert abs(g2/g1 - 2.) < 1e-2  # linear, not quadratic
    assert np.isclose(es.min(), -3.) and np.isclose(es.max(), 3.)
