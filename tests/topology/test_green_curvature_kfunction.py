"""The Green's-function Berry curvature of topologytk/green.py, which every
mode="Green" and operator= route of topology.py goes through: the closed
form of its energy contour (berry_green_mesh), the quadrature
(berry_green_kfunction) and an exact contour integral written here."""
import numpy as np
import pytest

from pyqula import geometry, topology
from pyqula.topologytk import green


def _circle(h, k, operator, n=300):
    """The same trace integrated on a circle in the middle of the gap that
    encloses the occupied levels, with the trapezoidal rule, which
    converges exponentially. No broadening and no eigenvectors enter. With
    an operator H(k) is in the gauge where the Bloch phases come from the
    positions of the sites, U^dagger H U with U = diag(u)"""
    hk, g = h.get_hk_gen(), h.geometry
    x = np.linalg.solve(np.array([g.a1, g.a2])[:, :2].T,
                        np.array(g.r)[:, :2].T).T*(operator is not None)
    def u(q): return np.exp(2j*np.pi*x@q[:2])
    h0, A, B = green.bloch_derivatives(
        lambda q: np.conj(u(q))[:, None]*np.array(hk(q))*u(q), k)
    e = np.linalg.eigvalsh(h0)
    top, low = (e[e < 0.].max() + e[e > 0.].min())/2., e.min() - 1.
    total = 0.
    for t in 2.*np.pi*np.arange(n)/n:
        dz = (top - low)/2.*np.exp(1j*t)
        g = np.linalg.inv((top + low)/2.*np.identity(len(e)) + dz*np.identity(
            len(e)) - h0)
        om = -(g@A@g@B - g@B@g@A)@g
        if operator is not None: # back to the gauge of the operator
            om = operator(u(k)[:, None]*om*np.conj(u(k)), k=k)
        total += np.trace(om)*1j*dz*2.*np.pi/n
    return total.real/(4.*np.pi)


@pytest.mark.parametrize("name", [None, "random"])
def test_closed_form_equals_the_exact_contour(name):
    """A supercell with a Haldane term and a mass, so several levels on each
    side of the gap. The operator is a random Hermitian matrix, which has
    matrix elements between occupied and empty states. Without an operator
    it is also the Wilson-loop curvature, which pins the sign and the
    prefactor."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    h.add_sublattice_imbalance(0.2)
    h = h.get_supercell(2)
    h.turn_dense()
    m = np.random.default_rng(0).normal(size=(2, 8, 8))
    m = m[0] + 1j*m[1]
    operator = name and topology.get_operator(h, m + np.conj(m.T))
    ks = np.random.default_rng(1).random((5, 3))
    ks[:, 2] = 0.
    b = green.berry_green_mesh(h, ks, operator=operator)
    exact = np.array([_circle(h, k, operator) for k in ks])
    assert np.max(np.abs(exact)) > 1.
    tol = 1e-8 if name is None else 1e-6  # finite differences of H and of U
    assert np.max(np.abs(b - exact)) < tol*np.max(np.abs(exact))
    fk = green.berry_green_kfunction(h, delta=1e-6, operator=operator)
    assert np.max(np.abs(b - [fk(k) for k in ks])) < 1e-4*np.max(np.abs(b))
    if name is None:
        w = [topology.berry_curvature(h, k, dk=1e-3) for k in ks]
        assert np.max(np.abs(b - w)) < 1e-4*np.max(np.abs(b))


def test_non_hermitian_operator_gives_its_hermitian_part():
    """A product of two operators that do not commute is not Hermitian.
    The closed form takes the Hermitian part, and so must the energy
    contour, which replaces it where the gap is below 10*delta."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    h.add_sublattice_imbalance(0.3)
    m = np.random.default_rng(0).normal(size=(2, 2, 2))
    m = m[0] + 1j*m[1]
    ks = [[0.3, 0.35, 0.]]
    es = np.linalg.eigvalsh(h.get_hk_gen()(ks[0]))
    def curvature(o, delta):
        o = topology.get_operator(h, o)
        return green.berry_green_mesh(h, ks, operator=o, delta=delta)[0]
    for delta in [1e-6, (es[1] - es[0])/9.]:  # closed form, contour
        c = curvature((m + np.conj(m.T))/2., delta)
        assert abs(c) > 1.
        assert abs(curvature(m, delta) - c) < 1e-6*abs(c)


def _strained(cell, spin):
    """A gapped honeycomb with a different hopping on each of its three
    bonds, and the site B moved by a lattice vector. It is the same crystal
    for any cell"""
    g = geometry.honeycomb_lattice()
    g.r[1] = g.r[1] + cell[0]*g.a1 + cell[1]*g.a2
    g.r2xyz()
    g.get_fractional()

    def tij(r1, r2):
        dr = r1 - r2
        if abs(dr@dr - 1.) > 1e-3: return 0.
        return 1. + 0.4*(abs(dr[0]) < 0.1) + 0.2*(dr[0]*dr[1] > 0.1)
    h = g.get_hamiltonian(has_spin=spin, tij=tij)
    h.add_sublattice_imbalance(0.5)
    if spin:
        h.add_kane_mele(0.05)
        h.add_rashba(0.3)  # sz does not commute with H
    return h


@pytest.mark.parametrize("name", ["valley", "sz"])
def test_weighted_curvature_does_not_depend_on_the_cell(name):
    """The operator-weighted curvature of a crystal, its integral and the
    Berry operator of a band are the same for any choice of the cell each
    site is folded into"""
    k = [[0.13, 0.31, 0.]]
    out = []
    for cell in [(0, 0), (2, 1)]:
        h = _strained(cell, name == "sz")
        c = [h.get_chern(operator=name, nk=6, write=False),
             h.get_chern(operator=name, nk=8, integration="qtci",
                         write=False),
             h.get_berry_curvature_path(kpath=k, operator=name,
                                        write=False)[1][0]]
        c += list(h.get_bands(kpath=k, operator=name + "berry",
                              write=False)[2])
        if name == "sz":  # the Kubo sum of the bands
            sz = h.get_operator("sz")
            c += [topology.spin_chern(h, nk=6, write=False),
                  topology.operator_berry(h, k=k[0], operator=sz)]
        out.append(np.array(c))
    assert np.max(np.abs(out[0][2:])) > 0.1
    assert np.max(np.abs(out[0] - out[1])) < 1e-4
