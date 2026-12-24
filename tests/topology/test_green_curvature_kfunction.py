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


@pytest.mark.parametrize("name", [None, "valley"])
def test_closed_form_equals_the_exact_contour(name):
    """A supercell with a Haldane term and a mass, so several levels on each
    side of the gap. The valley operator has matrix elements between
    occupied and empty states. Without an operator it is also the
    Wilson-loop curvature, which pins the sign and the prefactor."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    h.add_sublattice_imbalance(0.2)
    h = h.get_supercell(2)
    h.turn_dense()
    operator = topology.get_operator(h, name)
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
