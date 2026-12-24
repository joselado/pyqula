"""The dc current of a weak link against second-order tunnelling, the
convolution of the densities of states at the end of the two leads. The
current is small by itself, 1e-8 here, so an absolute tolerance of its
quasienergy integral stops the integral, and the check of the voltage step
of the dI/dV, too early."""
import numpy as np

from pyqula import geometry, heterostructures

D, mu, delta = 0.1, 0.3, 1e-3


def _surface_dos(es, onsite):
    """Electron density of states per spin at the end of a superconducting
    chain, by decimation of its 2x2 electron-hole blocks"""
    tz, tx, iden = np.diag([1., -1.]), np.array([[0., 1.], [1., 0.]]), np.eye(2)
    z = (es+1j*delta)[:, None, None]*iden
    bulk = surf = z - onsite*tz - D*tx
    a = b = np.broadcast_to(tz+0j, z.shape)
    for _ in range(17):  # 2**17 cells
        ga, gb = np.linalg.solve(bulk, a), np.linalg.solve(bulk, b)
        surf = surf - a@gb
        bulk = bulk - a@gb - b@ga
        a, b = a@ga, b@gb
    return -np.linalg.inv(surf)[:, 0, 0].imag/np.pi


def _tunnel_current(V, c):
    """Both spins, in units where a perfect channel has a conductance 1"""
    x, w = np.polynomial.legendre.leggauss(8)
    edges = np.linspace(0., V, 401)  # panels narrower than delta
    half = np.diff(edges)[:, None]/2.
    es = ((edges[1:]+edges[:-1])[:, None]/2.+half*x).ravel()
    dos = _surface_dos(es, mu)*_surface_dos(es-V, 0.)
    return 2*(2*np.pi*c)**2*np.dot((half*w).ravel(), dos)


def _junction(c):
    hs = []
    for onsite in (0., mu):
        h = geometry.chain().get_hamiltonian()
        h.add_onsite(onsite)
        h.add_swave(D)
        hs.append(h)
    ht = heterostructures.build(*hs)
    ht.delta = delta
    ht.set_coupling(c)
    return ht


def test_current_and_conductance_of_a_weak_link():
    I = _junction(1e-4).get_dc_current(0.3, fixed_nmax=2)
    I0 = _tunnel_current(0.3, 1e-4)
    assert abs(I-I0) < 2e-3*I0, (I, I0)
    # at V=2 Delta the conductance jumps over the width of the broadening
    G = _junction(1e-3).didv(energy=2*D, delta=delta, fixed_nmax=2)
    dv = delta/10.
    G0 = (_tunnel_current(2*D+dv, 1e-3)-_tunnel_current(2*D-dv, 1e-3))/(2*dv)
    assert abs(G-G0) < 1e-2*G0, (G, G0)
