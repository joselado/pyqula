"""The static correlators <A_i A_j> - <A_i><A_j> of a superconductor against
the exact ground state in Fock space.

The Hamiltonian is 1/2 Psi^dag H Psi, with the spinor (c_up, c_dn, c_dn^dag,
-c_up^dag) of every site, so on three sites it is a 64x64 matrix. The charge
and the spin are then operators of the electrons alone, with no rule for the
holes, and the anomalous contraction <cc><c^dag c^dag> is there by itself.
"""

import numpy as np

from pyqula import chi, geometry

N = 3 # sites


def _annihilation():
    """c_up and c_dn of every site, by the Jordan-Wigner transformation"""
    a, z = np.array([[0., 1.], [0., 0.]]), np.diag([1., -1.])
    out = []
    for i in range(2*N):
        m = np.eye(1)
        for j in range(2*N):
            m = np.kron(m, z if j < i else (a if j == i else np.eye(2)))
        out.append(m.astype(complex))
    return out


def test_charge_and_spin_correlators_are_those_of_the_exact_ground_state():
    g = geometry.chain().get_supercell(N)
    g.dimensionality = 0
    h = g.get_hamiltonian()
    h.add_rashba(0.4)
    h.add_exchange(lambda r: [0.3, 0.2*r[0], 0.4])
    h.add_onsite(lambda r: 0.5 + 0.2*r[0])
    h.add_pairing(delta=0.3, mode="pwave", d=[0.3, 0.5, 1.])
    h.add_swave(lambda r: 0.4 + 0.2j*r[0])
    c = _annihilation()
    psi = []
    for i in range(N):
        up, dn = c[2*i], c[2*i+1]
        psi += [up, dn, dn.conj().T, -up.conj().T]
    m = np.asarray(h.get_hk_gen()(0))
    H = sum(m[a, b]*psi[a].conj().T@psi[b]
            for a in range(4*N) for b in range(4*N))/2.
    assert np.max(np.abs(H - H.conj().T)) < 1e-12
    e, v = np.linalg.eigh(H)
    assert e[1] - e[0] > 1e-3 # one ground state
    v = v[:, 0]
    pauli = {"charge": np.eye(2), "sx": np.array([[0, 1], [1, 0]])/2.,
             "sy": np.array([[0, -1j], [1j, 0]])/2., "sz": np.diag([1, -1])/2.}
    for name, s in pauli.items():
        A = [sum(s[a, b]*c[2*i+a].conj().T@c[2*i+b]
                 for a in range(2) for b in range(2)) for i in range(N)]
        f = getattr(chi, "static_"+name+"_correlator")
        for (i, j) in [(0, 0), (0, 1), (0, 2), (2, 1)]:
            ref = v.conj()@A[i]@A[j]@v - (v.conj()@A[i]@v)*(v.conj()@A[j]@v)
            assert abs(ref) > 1e-3
            assert abs(f(h, i=i, j=j) - ref) < 1e-8
