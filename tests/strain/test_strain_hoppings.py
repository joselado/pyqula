"""Strain multiplies the hoppings. It leaves the onsite terms alone, so it
does not depend on the zero of energy, and the buckling pattern of graphene
has the period of its supercell, as the pseudomagnetic field that it gives."""
import numpy as np

from pyqula import geometry
from pyqula.strain import graphene_buckling


def levels(h, k=(0.13, 0.22, 0.)):
    return np.linalg.eigvalsh(np.array(h.get_dense().get_hk_gen()(k)))


def test_strain_does_not_scale_the_onsite_terms():
    """A potential, an exchange field and an onsite pairing give the same
    levels when they are added before or after the strain"""
    g = geometry.honeycomb_lattice().get_supercell((3, 1))
    q = 2.*np.pi*g.b1

    def strain(h):
        h.add_strain(lambda r: 1. + 0.3*np.cos(q.dot(r)))

    def onsite(h):
        h.add_onsite(0.6)
        h.add_exchange([0.1, 0.2, 0.3])
        h.add_swave(0.2)

    h1 = g.get_hamiltonian()
    h2 = h1.copy()
    strain(h1); onsite(h1)
    onsite(h2); strain(h2)
    assert np.max(np.abs(levels(h1) - levels(h2))) < 1e-10


def buckling(n, dt=0.2):
    g = geometry.honeycomb_lattice().get_supercell(n)
    omega = 2.*np.pi/np.sqrt(g.a1.dot(g.a1))
    return g, graphene_buckling(omega=omega, dt=dt, geometry=g)


def test_buckling_strain_has_the_period_of_the_supercell():
    """Moving the pattern by one lattice vector of the pristine lattice
    changes the strain of every bond of the cell but not the levels, which
    needs a pattern with no jump at the border of the supercell"""
    a = geometry.honeycomb_lattice().a1
    g, pot = buckling(3)
    es = []
    for shift in (0.*a, a):
        h = g.get_hamiltonian(has_spin=False)
        h.add_strain(lambda r, dr: pot(r + shift, dr), mode="non_uniform")
        es.append(levels(h))
    assert np.max(np.abs(es[0] - es[1])) < 1e-10


def test_pseudomagnetic_field_of_the_buckling():
    """At the momentum K the three modulated hoppings dt_j(r) shift the Dirac
    point by a vector A(r), with v.A = sum_j dt_j exp(iK.g_j) and
    v = i sum_j g_j exp(iK.g_j), |v| = 3/2 along each axis. Its curl is the
    pseudomagnetic field, dt*(2 pi |b1|)*(2/3)*sum_j cos(2 pi b_j.r), with
    b_j the three shortest reciprocal vectors of the supercell"""
    dt = 0.2
    g, pot = buckling(4, dt=dt)
    g0 = geometry.honeycomb_lattice()
    bond = g.r[g.get_connections()[0][0]] - g.r[0]
    c, s = np.cos(2.*np.pi/3.), np.sin(2.*np.pi/3.)
    R = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    gs = [bond, R @ bond, R @ R @ bond]
    for x in (1./3., 2./3.):  # K is where the pristine sum vanishes
        K = 2.*np.pi*(g0.b1/3. + x*g0.b2)
        phis = np.array([np.exp(1j*K.dot(gj)) for gj in gs])
        if np.abs(np.sum(phis)) < 1e-8:
            break
    else:
        raise AssertionError("no Dirac point found")
    v = 1j*sum(p*gj[0:2] for p, gj in zip(phis, gs))
    M = np.array([v.real, v.imag])

    def A(r):
        f = sum(p*(pot(r, gj) - 1.) for p, gj in zip(phis, gs))
        return np.linalg.solve(M, [f.real, f.imag])

    def B(r, d=1e-3):
        dx, dy = np.array([d, 0., 0.]), np.array([0., d, 0.])
        return ((A(r + dx) - A(r - dx))[1] - (A(r + dy) - A(r - dy))[0])/(2.*d)

    bs = [b for b in (g.b1, g.b2, g.b1 + g.b2, g.b1 - g.b2)
          if np.abs(np.linalg.norm(b) - np.linalg.norm(g.b1)) < 1e-8]
    assert len(bs) == 3
    B0 = B(0.*bond)
    amplitude = 2.*dt*2.*np.pi*np.linalg.norm(g.b1)
    assert np.abs(np.abs(B0)/amplitude - 1.) < 1e-5
    for r in np.random.RandomState(0).uniform(-10., 10., (10, 3)):
        r[2] = 0.
        ref = B0*sum(np.cos(2.*np.pi*b.dot(r)) for b in bs)/3.
        assert np.abs(B(r) - ref) < 1e-5*amplitude
        assert np.abs(B(r + g.a1) - B(r)) < 1e-5*amplitude
