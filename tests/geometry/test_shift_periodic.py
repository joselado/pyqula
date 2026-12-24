"""g.shift(r0) moves the origin of a periodic geometry to r0.

Every site ends at r - r0 up to a lattice vector, inside the unit cell
centered at the new origin. A term that depends on the position, a
potential centered at the origin, then sits where the origin was moved to.
Mode "th" of specialhamiltonian.decorated_triangular uses this to center
its potential on a site."""
import numpy as np

from pyqula import algebra, geometry, specialhamiltonian


def test_shift_moves_the_origin_of_a_periodic_geometry():
    """a shift inside the cell and one that wraps a site, on the honeycomb
    lattice: the sites are at r - r0 up to a lattice vector, with
    fractional coordinates between -1/2 and 1/2"""
    for r0 in ([0.3, 0.1, 0.], [1.2, 0.4, 0.]):
        g = geometry.honeycomb_lattice()
        r = np.array(g.r)
        g.shift(np.array(r0))
        L = np.linalg.inv(np.array([g.a1, g.a2])[:, 0:2])
        moved = (np.array(g.r) - (r - np.array(r0)))[:, 0:2] @ L
        assert np.allclose(moved, np.round(moved), atol=1e-9)
        assert np.allclose(np.array(g.r)[:, 2], r[:, 2] - r0[2])
        frac = np.array(g.r)[:, 0:2] @ L
        assert np.all(np.abs(frac) < 0.5 + 1e-9)
    # no site wraps in the first case, so the positions are r - r0 exactly
    g = geometry.honeycomb_lattice()
    g.shift(np.array([0.3, 0.1, 0.]))
    assert np.allclose(g.r, [[-0.8, -0.1, 0.], [0.2, -0.1, 0.]])


def test_decorated_triangular_th_centers_the_potential_on_a_site():
    """Mode "th": site 2 of the tripartite triangular cell is at the
    origin, on the maximum of the six-fold potential, and the other two
    sites are on its minima and form a honeycomb lattice. Site 2 has the
    onsite energy and the hopping t1, the honeycomb sites have t2. With
    t1=0 the site at the origin decouples at zero energy, and the other
    two give the bands of the honeycomb lattice, t2 +- t2 |f(k)|: -2 t2 and
    4 t2 at Gamma, and the Dirac point at t2 at K"""
    t2 = 0.7
    h = specialhamiltonian.decorated_triangular(t1=0., t2=t2, mode="th")
    r = np.array(h.geometry.r)
    assert np.allclose(r[2], 0.) # the potential is centered on site 2
    assert np.allclose(r[0], -r[1]) # the two honeycomb sites
    assert abs(np.linalg.norm(r[0]) - 1.) < 1e-9
    hk = h.get_hk_gen()
    spectrum = {(0., 0., 0.): [-2*t2, 0., 4*t2],
                (1./3., 2./3., 0.): [0., t2, t2]}
    for k, es in spectrum.items():
        m = np.array(algebra.todense(hk(np.array(k))), dtype=np.complex128)
        assert np.allclose(m, np.conj(m).T)
        assert np.allclose(m[2, :], 0.) # site 2 is decoupled, at zero
        assert np.allclose(np.linalg.eigvalsh(m), es, atol=1e-9)


def test_a_chain_along_z_is_the_chain_along_x():
    """The axes of space permuted, with sites off the axis: the supercell
    has the same bands, with a second-neighbor hopping, and the shift moves
    the sites to the permuted places"""
    g = geometry.bichain()
    g.r = g.r + np.array([[0., 0.1, 0.2], [0., -0.3, 0.]])
    g.r2xyz()
    p = [1, 2, 0] # (x,y,z) -> (y,z,x), so a1 goes along z
    gz = g.copy()
    gz.r = np.array(g.r)[:, p]
    gz.r2xyz()
    gz.a1, gz.a2, gz.a3 = [np.array(a)[p] for a in (g.a1, g.a2, g.a3)]
    out = []
    for gi in (g, gz):
        hs = gi.get_supercell(3).get_hamiltonian(
                has_spin=False, tij=lambda r1, r2: np.exp(-np.linalg.norm(
                    np.array(r1) - np.array(r2))))
        out.append(hs.get_bands(kpath=[[0.1, 0., 0.]], write=False)[1])
    assert np.allclose(out[0], out[1], atol=1e-9)
    r0 = np.array([1.3, 0.2, 0.1])
    g.shift(r0)
    gz.shift(r0[p])
    assert np.allclose(np.array(g.r)[:, p], gz.r, atol=1e-12)
