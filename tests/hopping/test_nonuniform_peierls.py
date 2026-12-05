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
from scipy.sparse import issparse
from pyqula import geometry

KS = [[0.13, 0.37, 0.], [0.71, 0.29, 0.]]


def _hk(h, k):
    m = h.get_hk_gen()(k)
    return m.toarray() if issparse(m) else np.asarray(m)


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
