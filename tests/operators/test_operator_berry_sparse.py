"""The spin and spin-valley Berry curvature operators give the same values
on a sparse Hamiltonian, every supercell included, as on the dense one
(they raised TypeError). The sparse route has no matrix B: it applies sz
to B w, and the composite V B sz as V(B(sz w)). An in-plane exchange
breaks the conservation of sz, so the operators do not commute with B."""
import numpy as np

from pyqula import geometry


def test_sparse_and_dense_spin_berry_agree():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.1)
    h.add_exchange([0.05, 0., 0.02])
    h.add_sublattice_imbalance(0.07)
    hs = h.copy()
    hs.turn_sparse()
    k = [[0.13, 0.31, 0.]]
    for op in ("szberry", "szvalleyberry"):
        d = h.get_bands(kpath=k, operator=op, write=False)[2]
        s = hs.get_bands(kpath=k, operator=op, write=False)[2]
        assert np.max(np.abs(d)) > 0.1 # a real signal
        assert np.max(np.abs(np.sort(d) - np.sort(s))) < 1e-8


def test_sparse_berry_spectral_function_against_numpy():
    """-Im Tr[O G]/pi with O the Hermitian part of V B sz, written by hand.
    G is not Hermitian, so the other part of V B sz would enter the trace.
    The Rashba coupling and the tilted exchange keep the four levels apart
    and make sz and B not commute. With an operator the derivatives
    of H are the ones at fixed positions of the sites."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.05)
    h.add_rashba(0.1)
    h.add_sublattice_imbalance(0.4)
    h.add_zeeman([0.1, 0., 0.2])
    k, d = np.array([0.13, 0.21, 0.]), 1e-4
    es, delta = np.array([-1.7, -0.3, 0.9, 1.7]), 0.05
    hk = lambda k: np.array(h.get_hk_gen()(k))
    ex, ey = np.array([d, 0., 0.]), np.array([0., d, 0.])
    x = np.repeat(np.linalg.solve(np.array([h.geometry.a1, h.geometry.a2])
        [:, :2].T, np.array(h.geometry.r)[:, :2].T).T, 2, axis=0)

    def derivative(q, fixed):
        """dH along q, with fixed at fixed positions of the sites"""
        def m(p):  # H(k+p), its phases relative to k from the positions
            u = np.exp(2j*np.pi*x@p[:2]*fixed)
            return np.conj(u)[:, None]*hk(k + p)*u
        return (m(q) - m(-q))/(2.*d)
    iden, sz = np.eye(4), np.diag([1., -1., 1., -1.])
    V = np.array(h.get_operator("valley")(np.eye(4), k=k))

    def exact(e, L, R, fixed):
        dx, dy = derivative(ex, fixed), derivative(ey, fixed)
        g = np.linalg.inv((e + 0.1j)*iden - hk(k)) # the operator has 0.1
        A = L@(g@dx@g@dy@g - g@dy@g@dx@g)@R*0.1/(2.*np.pi)
        G = np.linalg.inv((e + 1j*delta)*iden - hk(k))
        return -np.trace((A + A.conj().T)/2.@G).imag/np.pi

    hs = h.copy()
    hs.turn_sparse()
    for (name, L, R) in [("berry", iden, iden), ("szberry", sz, iden),
                         ("szvalleyberry", V, sz)]:
        out = hs.get_kdos_bands(kpath=[k], energies=es, delta=delta,
                                operator=name, mode="green", write=False)[2]
        ref = [exact(e, L, R, name != "berry") for e in es]
        assert np.allclose(out, ref, atol=1e-6)
