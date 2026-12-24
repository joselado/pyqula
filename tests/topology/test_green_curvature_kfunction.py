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
    converges exponentially. No broadening and no eigenvectors enter"""
    h0, A, B = green.bloch_derivatives(h.get_hk_gen(), k)
    e = np.linalg.eigvalsh(h0)
    top, low = (e[e < 0.].max() + e[e > 0.].min())/2., e.min() - 1.
    total = 0.
    for t in 2.*np.pi*np.arange(n)/n:
        dz = (top - low)/2.*np.exp(1j*t)
        g = np.linalg.inv((top + low)/2.*np.identity(len(e)) + dz*np.identity(
            len(e)) - h0)
        om = -(g@A@g@B - g@B@g@A)@g
        if operator is not None: om = operator(om, k=k)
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
    assert np.max(np.abs(b - exact)) < 1e-8*np.max(np.abs(exact))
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
