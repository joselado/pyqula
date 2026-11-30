"""h.add_peierls(B) with a callable B(r), a non-uniform out-of-plane field.

The gauge is built inside: a Landau gauge in the frame of the lattice, from
cumulative integrals of B on a grid of spacing dr, with the flux through a
2D cell split off into the gauge of add_periodic_peierls. These tests hold
it to gauge-invariant facts: a constant field is exactly add_peierls and
add_periodic_peierls, the flux through every plaquette is the integral of B
over it up to order dr^2 (and the error does not grow away from the origin
of the gauge), H(k) is Hermitian, a flux tube in the hole of a ring acts only
through its total flux (Aharonov-Bohm), and on a torus the bands at a k do not
depend on where the field sits.
"""
import numpy as np
import pytest
from scipy.sparse import issparse
from pyqula import geometry

KS = [[0.13, 0.37, 0.], [0.71, 0.29, 0.]]


def _hk(h, k):
    m = h.get_hk_gen()(k)
    return m.toarray() if issparse(m) else np.asarray(m)


def _area(g):
    return abs(g.a1[0]*g.a2[1] - g.a1[1]*g.a2[0])


def _cosine_field(B0, B1, kx, ky):
    """B = B1 + B0 [cos(kx x + 0.3) cos(ky y - 0.7) + 0.8 cos(kx x + 1.1)
    + 0.6 cos(ky y + 0.4)], and its exact integral over the unit square with
    lower left corner (x0,y0). The terms that depend on x only and on y
    only are the ones that need A2 and the zero mean of A on a torus"""
    terms = [(1., kx, 0.3, ky, -0.7), (0.8, kx, 1.1, 0., 0.),
             (0.6, 0., 0., ky, 0.4)]
    def field(r):
        return B1 + B0*sum(c*np.cos(qx*r[0] + px)*np.cos(qy*r[1] + py)
                           for (c, qx, px, qy, py) in terms)
    def integral(q, p, x0):  # of cos(q x + p) over [x0, x0+1]
        if q == 0.: return np.cos(p)
        return (np.sin(q*(x0 + 1) + p) - np.sin(q*x0 + p))/q
    def flux(x0, y0):
        return B1 + B0*sum(c*integral(qx, px, x0)*integral(qy, py, y0)
                           for (c, qx, px, qy, py) in terms)
    return field, flux


def _bound(B0, kx, ky, dr):
    """the scale of the error of a second order scheme on this field"""
    return dr**2*(1. + 0.8 + 0.6)*B0*(kx**2 + ky**2)/6.


def _plaquette_errors(h, flux):
    """For every unit square of the square lattice whose corners are sites,
    the distance of the product of the phases around it from
    exp(-2 pi i flux), in flux quanta, and the distance of its center from
    the origin"""
    g = h.geometry
    vecs = [g.a1, g.a2][0:h.dimensionality]
    def locate(p):  # site index and cell of the point p
        for i, ri in enumerate(g.r):
            dl = np.array([p[0], p[1], 0.]) - ri
            if h.dimensionality == 0: n = []
            else:
                a = np.array([v[0:2] for v in vecs]).T
                n = np.linalg.lstsq(a, dl[0:2], rcond=None)[0]
                if np.max(np.abs(n - np.round(n))) > 1e-8: continue
                n = np.round(n).astype(int)
                dl = dl - sum(ni*v for ni, v in zip(n, vecs))
            if np.linalg.norm(dl) < 1e-8:
                return i, tuple(list(n) + [0]*(3 - len(n)))
        return None
    hops = {tuple(int(x) for x in t.dir): t.m for t in h.hopping}
    def element(p, q):  # hop from the point q to the point p
        (i, ci), (j, cj) = locate(p), locate(q)
        d = tuple(b - a for a, b in zip(ci, cj))
        m = h.intra if d == (0, 0, 0) else hops[d]
        return complex(m[i, j])
    out = []
    xs = np.unique(np.round(g.r[:, 0], 8))
    ys = np.unique(np.round(g.r[:, 1], 8))
    for x0 in xs:
        for y0 in ys:
            loop = [(x0, y0), (x0 + 1, y0), (x0 + 1, y0 + 1), (x0, y0 + 1)]
            if any(locate(p) is None for p in loop): continue
            prod = 1.
            for start, end in zip(loop, loop[1:] + loop[:1]):
                e = element(end, start)
                prod *= e/abs(e)
            err = np.angle(prod*np.exp(2j*np.pi*flux(x0, y0)))/(2*np.pi)
            out.append((np.hypot(x0 + 0.5, y0 + 0.5), abs(err)))
    return np.array(out)


def test_a_constant_field_is_add_peierls():
    island = geometry.honeycomb_lattice().get_supercell(4)
    island.set_finite()
    for g in [island, geometry.honeycomb_zigzag_ribbon(5),
              geometry.square_ribbon(4)]:
        h0 = g.get_hamiltonian(has_spin=False)
        h0.add_peierls(0.037)
        h1 = g.get_hamiltonian(has_spin=False)
        h1.add_peierls(lambda r: 0.037)
        assert np.max(np.abs(_hk(h0, KS[0]) - _hk(h1, KS[0]))) < 1e-12


def test_a_constant_field_on_a_torus_is_add_periodic_peierls():
    """for a1 and a2 in either order, so for both signs of a1 x a2"""
    g = geometry.honeycomb_lattice().get_supercell(3)
    swapped = g.copy()
    swapped.a1, swapped.a2 = g.a2.copy(), g.a1.copy()
    for cell in [g, swapped]:
        for nphi in [1, -2]:
            h0 = cell.get_hamiltonian(has_spin=False)
            h0.add_periodic_peierls(nphi)
            h1 = cell.get_hamiltonian(has_spin=False)
            h1.add_peierls(lambda r: nphi/_area(cell))
            for k in KS:
                assert np.max(np.abs(_hk(h0, k) - _hk(h1, k))) < 1e-12


def test_the_flux_through_every_plaquette_on_an_island():
    """The error falls as dr^2 and is the same far from the origin of the
    gauge as near it"""
    field, flux = _cosine_field(0.05, 0.01, 2*np.pi/7.3, 2*np.pi/5.1)
    g = geometry.square_lattice().get_supercell(16)
    g.set_finite()
    g.center()
    errs = []
    for dr in [0.1, 0.05]:
        h = g.get_hamiltonian(has_spin=False)
        h.add_peierls(field, dr=dr)
        e = _plaquette_errors(h, flux)
        assert len(e) == 15*15
        errs.append(np.max(e[:, 1]))
        near, far = e[e[:, 0] < 4, 1], e[e[:, 0] > 9, 1]
        assert np.max(far) < 2*np.max(near) + 1e-12
    assert errs[0] < _bound(0.05, 2*np.pi/7.3, 2*np.pi/5.1, 0.1)
    assert errs[1] < errs[0]/3.  # second order in dr


def test_the_flux_through_every_plaquette_on_a_ribbon():
    """a field periodic along the ribbon, three sites long"""
    field, flux = _cosine_field(0.06, 0.02, 2*np.pi/3., 2*np.pi/4.3)
    g = geometry.square_ribbon(6).get_supercell(3)
    errs = []
    for dr in [0.1, 0.05]:
        h = g.get_hamiltonian(has_spin=False)
        h.add_peierls(field, dr=dr)
        e = _plaquette_errors(h, flux)
        assert len(e) == 3*5  # the squares that cross the boundary too
        errs.append(np.max(e[:, 1]))
        m = _hk(h, KS[0])
        assert np.max(np.abs(m - m.conj().T)) < 1e-12
    assert errs[0] < _bound(0.06, 2*np.pi/3., 2*np.pi/4.3, 0.1)
    assert errs[1] < errs[0]/3.


@pytest.mark.parametrize("swap", [False, True])
def test_the_flux_through_every_plaquette_on_a_torus(swap):
    """two flux quanta through the cell plus a modulation, with second
    neighbours, at the boundaries and the corner too"""
    L = 8
    field, flux = _cosine_field(0.08, 2./L**2, 2*np.pi*2/L, 2*np.pi/L)
    g = geometry.square_lattice().get_supercell(L)
    if swap: g.a1, g.a2 = g.a2.copy(), g.a1.copy()
    errs = []
    for dr in [0.1, 0.05]:
        h = g.get_hamiltonian(has_spin=False, tij=[1., 0.5])
        h.add_peierls(field, dr=dr)
        e = _plaquette_errors(h, flux)
        assert len(e) == L*L
        errs.append(np.max(e[:, 1]))
        for k in KS:
            m = _hk(h, k)
            assert np.max(np.abs(m - m.conj().T)) < 1e-12
    assert errs[0] < _bound(0.08, 2*np.pi*2/L, 2*np.pi/L, 0.1)
    assert errs[1] < errs[0]/3.


def test_the_flux_through_every_plaquette_on_an_oblique_cell():
    """a sheared supercell of the square lattice, one flux quantum through
    it plus plane waves of its reciprocal lattice"""
    g = geometry.square_lattice().get_supercell([[5, 0], [2, 4]])
    a = np.array([g.a1[0:2], g.a2[0:2]])
    b = 2*np.pi*np.linalg.inv(a).T  # rows b1, b2, with a_i.b_j = 2 pi d_ij
    terms = [(0.03, b[0], 0.3), (0.02, b[1], -0.9), (0.02, b[0] + b[1], 1.4)]
    B1 = 1./_area(g)
    def field(r):
        return B1 + sum(c*np.cos(q@r[0:2] + p) for (c, q, p) in terms)
    def integral(q, x0):  # of exp(i q x) over [x0, x0+1]
        if abs(q) < 1e-12: return np.exp(1j*q*x0)
        return (np.exp(1j*q*(x0 + 1)) - np.exp(1j*q*x0))/(1j*q)
    def flux(x0, y0):
        return B1 + sum(c*np.real(np.exp(1j*p)*integral(q[0], x0)
                                  *integral(q[1], y0)) for (c, q, p) in terms)
    errs = []
    for dr in [0.1, 0.05]:
        h = g.get_hamiltonian(has_spin=False, tij=[1., 0.5])
        h.add_peierls(field, dr=dr)
        e = _plaquette_errors(h, flux)
        assert len(e) >= 20  # some of the 20 squares are visited twice
        errs.append(np.max(e[:, 1]))
        for k in KS:
            m = _hk(h, k)
            assert np.max(np.abs(m - m.conj().T)) < 1e-12
    qmax = max(np.linalg.norm(q) for (c, q, p) in terms)
    assert errs[0] < 0.1**2*0.07*qmax**2/6.
    assert errs[1] < errs[0]/3.


def _modulated_honeycomb_field(g, nphi, B0, shift=np.zeros(3)):
    """nphi flux quanta through the cell of g plus a modulation with the
    periodicity of the cell, displaced by shift"""
    b1 = np.cross(g.a2, [0, 0, 1.])
    b1 = 2*np.pi*b1/np.dot(b1, g.a1)  # reciprocal vector, b1.a1 = 2 pi
    b2 = np.cross([0, 0, 1.], g.a1)
    b2 = 2*np.pi*b2/np.dot(b2, g.a2)
    area = _area(g)
    def field(r):
        x = np.array(r) - shift
        return nphi/area + B0*(np.cos(b1@x + 0.4) + 0.7*np.cos(b2@x - 0.9)
                               + 0.5*np.sin((b1 + b2)@x))
    return field


def test_the_bands_do_not_depend_on_where_the_field_sits():
    """Translating a field with no net flux by a vector of the honeycomb
    lattice permutes the sites of the supercell, and on a torus the gauge
    has zero mean, so the bands at every k are the same"""
    g = geometry.honeycomb_lattice().get_supercell(3)
    p = geometry.honeycomb_lattice()
    a = p.a1 + p.a2  # changes the phase of every Fourier component
    es = []
    for shift in [np.zeros(3), a]:
        h = g.get_hamiltonian(has_spin=False)
        h.add_peierls(_modulated_honeycomb_field(g, 0, 0.1, shift))
        es.append([np.linalg.eigvalsh(_hk(h, k)) for k in KS])
    h0 = g.get_hamiltonian(has_spin=False)
    e0 = [np.linalg.eigvalsh(_hk(h0, k)) for k in KS]
    assert np.max(np.abs(np.array(es[0]) - np.array(e0))) > 1e-2
    assert np.max(np.abs(np.array(es[0]) - np.array(es[1]))) < 1e-4


def test_a_flux_tube_in_the_hole_of_a_ring():
    """A field confined to the hole of a ring acts only through its total
    flux, so one flux quantum is no field at all, and moving the tube inside
    the hole changes nothing"""
    g = geometry.square_lattice().get_supercell(12)
    g.set_finite()
    g.center()
    rad = np.linalg.norm(g.r[:, 0:2], axis=1)
    g = g.get_supercell(1)
    g.r = g.r[rad > 2.6]
    g.set_finite()
    R0 = 2.
    def tube(phi, center):
        c = np.array(center)
        def field(r):  # smooth bump, integral pi R0^2/3
            x2 = np.sum((np.array(r[0:2]) - c)**2)/R0**2
            return 3*phi/(np.pi*R0**2)*(1 - x2)**2 if x2 < 1 else 0.
        return field
    def levels(field):
        h = g.get_hamiltonian(has_spin=False)
        if field is not None: h.add_peierls(field, dr=0.05)
        return np.linalg.eigvalsh(_hk(h, [0., 0., 0.]))
    e0 = levels(None)
    assert np.max(np.abs(levels(tube(1., [0., 0.])) - e0)) < 1e-4
    eh = levels(tube(0.5, [0., 0.]))
    assert np.max(np.abs(eh - e0)) > 1e-2
    assert np.max(np.abs(levels(tube(0.5, [0.4, -0.3])) - eh)) < 1e-4


def test_spin_nambu_and_sparse_storage():
    """The field acts on the orbital part only, the hole block takes the
    conjugate phase, and a sparse Hamiltonian stays sparse"""
    g = geometry.honeycomb_lattice().get_supercell(2)
    field = _modulated_honeycomb_field(g, 1, 0.1)
    before = g.get_hamiltonian(has_spin=False)
    before.add_peierls(field)
    before.turn_spinful()
    after = g.get_hamiltonian(has_spin=True)
    after.add_peierls(field)
    for k in KS:
        assert np.max(np.abs(_hk(before, k) - _hk(after, k))) < 1e-12
    before.turn_nambu()
    after = g.get_hamiltonian(has_spin=True)
    after.turn_nambu()
    after.add_peierls(field)
    for k in KS:
        m1, m2 = _hk(before, k), _hk(after, k)
        assert np.max(np.abs(m2 - m2.conj().T)) < 1e-12
        assert np.max(np.abs(m1 - m2)) < 1e-12
    hs = g.get_hamiltonian(has_spin=False, is_sparse=True)
    hs.add_peierls(field)
    assert issparse(hs.intra) and all(issparse(t.m) for t in hs.hopping)
    hd = g.get_hamiltonian(has_spin=False)
    hd.add_peierls(field)
    for k in KS:
        assert np.max(np.abs(_hk(hs, k) - _hk(hd, k))) < 1e-14


def test_refusals():
    ribbon = geometry.square_ribbon(4)
    with pytest.raises(ValueError, match="not periodic"):  # along a1
        ribbon.get_hamiltonian().add_peierls(lambda r: 0.01*r[0])
    ribbon.get_hamiltonian().add_peierls(lambda r: 0.01*r[1])  # across: fine
    g = geometry.honeycomb_lattice().get_supercell(2)
    with pytest.raises(ValueError, match="not periodic"):
        g.get_hamiltonian().add_peierls(lambda r: 0.01*r[1])
    with pytest.raises(ValueError, match="integer number of flux"):
        g.get_hamiltonian().add_peierls(lambda r: 0.5/_area(g))
    with pytest.raises(TypeError, match="gauge="):
        g.get_hamiltonian().add_peierls(lambda r: 0., gauge="symmetric")
    with pytest.raises(TypeError, match="dr="):
        ribbon.get_hamiltonian().add_peierls(0.01, dr=0.1)
    with pytest.raises(TypeError, match="real number"):
        ribbon.get_hamiltonian().add_peierls(lambda r: "one")
    with pytest.raises(ValueError, match="positive"):
        ribbon.get_hamiltonian().add_peierls(lambda r: 0.01, dr=0.)
    with pytest.raises(NotImplementedError, match="up to 2d"):
        geometry.cubic_lattice().get_hamiltonian().add_peierls(lambda r: 0.)
    hp = ribbon.get_hamiltonian()
    hp.add_swave(0.1)
    with pytest.raises(NotImplementedError, match="pairing"):
        hp.add_peierls(lambda r: 0.01)
