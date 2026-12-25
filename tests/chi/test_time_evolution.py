"""The spreading of a local excitation, timeevolution.evolve_local_state."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from pyqula import geometry, timeevolution


@pytest.mark.parametrize("ts", [[0., 0.3], [0., 3., 40.]])
def test_charge_evolution_is_the_wick_correlator_of_the_exact_propagator(ts):
    """The connected density-density correlator of a finite system is the
    product of the propagators of an electron and of a hole,

    <n_j(t) n_i>_c = <c_j^dag(t) c_i> <c_j(t) c_i^dag>,

    built here from the matrix exponential and the projector on the occupied
    states. The ring carries a flux and different onsite energies, so that its
    states are complex. It cannot depend on the largest time asked."""
    n, i = 6, 1
    m = np.zeros((n, n), dtype=complex)
    for j in range(n): m[j, (j+1) % n] = np.exp(0.3j)
    m = m + m.conj().T + np.diag([0.1, 0.4, -0.2, 0., 0.3, -0.5])
    g = geometry.chain().get_supercell(n)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False)
    h.intra = m
    (e, v) = np.linalg.eigh(m)
    occ = (v*(e < 0.)) @ v.conj().T  # projector on the occupied states
    t, out = timeevolution.evolve_local_state(h, i=i, ts=ts, write=False)
    for (ti, o) in zip(t, out):
        u = expm(-1j*m*ti)
        hole = np.conjugate((u @ occ)[:, i])
        electron = (u @ (np.identity(n) - occ))[:, i]
        assert np.max(np.abs(o - np.abs(hole*electron))) < 1e-12


def test_an_electron_evolves_forward_in_time():
    """The density of an electron put on a site, projected on the occupied
    states, against the integration of i dpsi/dt = H psi. The ring has a flux,
    so the motion around it is chiral and the two directions of time differ"""
    n, i = 5, 1
    m = np.zeros((n, n), dtype=complex)
    for j in range(n): m[(j+1) % n, j] = np.exp(0.3j)
    m = m + m.conj().T + np.diag([0.1, 0.4, -0.2, 0., 0.3])
    g = geometry.chain().get_supercell(n)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False)
    h.intra = m
    (e, v) = np.linalg.eigh(m)
    psi0 = (v*(e < 0.)) @ v.conj().T[:, i]
    t, out = timeevolution.evolve_local_state(h, i=i, ts=[0., 1., 4.],
                                              write=False, mode="green")
    exact, back = [np.abs(solve_ivp(lambda _, p: -1j*s*m.dot(p), (0., 4.), psi0,
                   t_eval=t, rtol=1e-10, atol=1e-12).y.T)**2 for s in (1, -1)]
    assert np.max(np.abs(exact - back)) > 0.05
    assert np.max(np.abs(out - exact)) < 1e-8


def _fock_correlator(m, i, ts):
    """<n_o(t) n_i(0)>_c of the spin orbitals o = (up, down) of every site in
    the ground state of the Nambu matrix m, basis (c_up, c_dn, c_dn^dag,
    -c_up^dag), by exact diagonalization in Fock space"""
    ns = len(m)//4
    a, z, c = np.array([[0., 1.], [0., 0.]]), np.diag([1., -1.]), []
    for p in range(2*ns):  # Jordan-Wigner
        o = np.eye(1)
        for q in range(2*ns):
            o = np.kron(o, z if q < p else (a if q == p else np.eye(2)))
        c.append(o)
    psi = []
    for s in range(ns):
        psi += [c[2*s], c[2*s+1], c[2*s+1].T, -c[2*s].T]
    H = sum(0.5*m[p, q]*psi[p].T@psi[q] for (p, q) in np.argwhere(m != 0.))
    (e, u) = np.linalg.eigh(H)
    assert e[1] - e[0] > 0.05  # one ground state
    n = [(u.conj().T@o.T@o@u) for o in c]  # in the basis of the states
    return np.array([[np.sum(n[o][0, 1:]*np.exp(1j*(e[0] - e[1:])*t)
                             *n[i][1:, 0]) for o in range(2*ns)] for t in ts])


def test_charge_evolution_of_a_superconductor_has_the_anomalous_part():
    """The correlator of a superconductor against the exact ground state in
    Fock space, with pairings and fields that mix the two spins. The phase
    of the pairing breaks time reversal, so the two directions of time differ.
    The value of a site is the sum over its spins of the moduli"""
    ts = [0., 0.7, 9.]
    g = geometry.chain().get_supercell(3)
    g.dimensionality = 0
    h = g.get_hamiltonian()
    h.add_onsite(lambda r: 0.3 + 0.2*r[0])
    h.add_rashba(0.5)
    h.add_zeeman([0.3, 0., 0.2])
    h.add_swave(lambda r: (0.4 + 0.2*r[0])*np.exp(1j*r[0]))
    h.add_pairing(mode="pwave", delta=0.3)
    m = np.array(h.get_dense().intra)
    (_, out) = timeevolution.evolve_local_state(h, i=5, ts=ts, write=False)
    exact, back = [np.abs(_fock_correlator(m, 3, s*np.array(ts))).reshape(
        3, 3, 2).sum(axis=2) for s in (1, -1)]  # spin down of the site 1
    assert np.max(np.abs(exact - back)) > 1e-2
    assert np.max(np.abs(out - exact)) < 1e-12
