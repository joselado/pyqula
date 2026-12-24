"""The QPI maps of the clean bands, get_qpi(mode="pm") and
get_qpi(mode="response"), against the sums over the k-mesh that define them,
written by hand. The Hamiltonian has a Rashba coupling and a tilted exchange,
so no symmetry relates k and -k, and the mesh is different in the two
directions."""

import numpy as np

from pyqula import geometry

NK, ENERGY, DELTA = (6, 5), 0.2, 0.3


def _generic_hamiltonian():
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(-1.3)
    h.add_rashba(0.4)
    h.add_exchange([0.3, 0.2, 0.4])
    return h


def _mesh():
    return [(i/NK[0], j/NK[1]) for i in range(NK[0]) for j in range(NK[1])]


def _map(h, **kwargs):
    q, es, qpi = h.get_qpi(nk=NK, energies=[ENERGY], delta=DELTA,
            reciprocal=False, verbose=False, **kwargs)
    return q[:, 0:2], qpi[0]


def _at_minus_q(q, qpi):
    """The map at -q, for the momenta whose opposite is in the window"""
    index = {tuple(np.rint(p*NK).astype(int)): i for i, p in enumerate(q)}
    pairs = [(i, index[(-a, -b)]) for (a, b), i in index.items()
            if (-a, -b) in index]
    i, j = np.array(pairs).T
    return qpi[i], qpi[j]


def test_autocorrelation_is_the_sum_over_the_k_mesh():
    """P(q) = sum_k A(k) A(k+q), with A the spectral weight of an operator,
    over two zones per direction. An autocorrelation is even in q for any
    A, and DOS.OUT is the sum of A over the mesh"""
    h = _generic_hamiltonian()
    hk = h.get_hk_gen()

    def weight(k):
        e, v = np.linalg.eigh(hk([k[0], k[1], 0.]))
        sz = np.abs(v[0])**2 - np.abs(v[1])**2
        return np.sum(sz*DELTA/((ENERGY - e)**2 + DELTA**2))

    q, qpi = _map(h, mode="pm", operator="sz", nsuper=2, write=True)
    assert len(q) == 4*NK[0]*NK[1]
    ref = [sum(weight(k)*weight(k + p) for k in _mesh()) for p in q[::7]]
    assert np.allclose(qpi[::7], ref, rtol=1e-9,
                       atol=1e-9*np.max(np.abs(ref)))
    assert np.allclose(*_at_minus_q(q, qpi), rtol=1e-9)
    dos = np.genfromtxt("DOS.OUT")
    assert np.isclose(dos[1], sum(weight(k) for k in _mesh()))


def test_nesting_function_is_the_double_sum_over_the_k_mesh():
    """R(q), the sum over the pairs of a state below the energy at k+q and
    one above it at k. It is even in q when the bands at k and -k are the
    same, here by time-reversal symmetry"""
    h = _generic_hamiltonian()
    hk = h.get_hk_gen()

    def pairs(p):
        out = 0.
        for k in _mesh():
            below = np.linalg.eigvalsh(hk([k[0] + p[0], k[1] + p[1], 0.]))
            above = np.linalg.eigvalsh(hk([k[0], k[1], 0.]))
            out += sum(DELTA/((a - b)**2 + DELTA**2)
                       for a in below for b in above if a < ENERGY < b)
        return out

    q, qpi = _map(h, mode="response", nsuper=2, write=False)
    assert np.allclose(qpi[::7], [pairs(p) for p in q[::7]], rtol=1e-9)
    ht = geometry.square_lattice().get_hamiltonian()
    ht.add_onsite(-1.3)
    ht.add_rashba(0.4)
    assert np.allclose(*_at_minus_q(*_map(ht, mode="response", nsuper=2,
            write=False)), rtol=1e-9)


def test_map_at_cartesian_momenta_of_an_oblique_lattice():
    """By default the momenta are Cartesian, and in the triangular lattice
    most of them are between the points of the k-mesh. The map there is the
    sum over the mesh of A(k) A(k+q) with A the exact spectral weight at
    k+q, up to an interpolation error quadratic in 1/nk, and it keeps the
    mirror symmetry of the lattice"""
    g = geometry.triangular_lattice()
    h = g.get_hamiltonian(has_spin=False)
    nk, energy, delta = 80, 1.0, 0.4

    def weight(k):
        e = 2*(np.cos(2*np.pi*k[0]) + np.cos(2*np.pi*k[1])
               + np.cos(2*np.pi*(k[0] + k[1])))
        return delta/((energy - e)**2 + delta**2)

    q, es, qpi = h.get_qpi(mode="pm", nk=nk, nsuper=1, energies=[energy],
            delta=delta, write=False)
    # k_i = a_i.q for unit lattice vectors, q in units of 2 pi/a
    kq = q[::7, 0:2]@np.array([g.a1[0:2], g.a2[0:2]]).T
    m = np.arange(nk)/nk
    k = np.array(np.meshgrid(m, m, indexing="ij"))
    ref = np.array([np.sum(weight(k)*weight(k + p[:, None, None]))
                    for p in kq])
    assert np.max(np.abs(qpi[0][::7] - ref)) < 0.02*np.max(ref)
    qpi = qpi[0].reshape(nk, nk)[1:, 1:] # without the edge -1/2
    assert np.allclose(qpi, qpi[::-1], rtol=1e-9)
