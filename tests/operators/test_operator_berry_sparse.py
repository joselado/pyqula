"""The spin and spin-valley Berry curvature operators give the same values
on a sparse Hamiltonian, every supercell included, as on the dense one. The
sparse route has no matrix B, it applies B to the states with linear solves.
An in-plane exchange breaks the conservation of sz, so the operators do not
commute with B."""
import numpy as np

from pyqula import geometry, topology


def _derivative(h, k, q):
    """dH along q at k, at fixed positions of the sites, for a spinful h"""
    hk = h.get_hk_gen()
    a = np.array([h.geometry.a1, h.geometry.a2])[:, :2]
    x = np.array(h.geometry.r)[:, :2]@np.linalg.inv(a) # reduced positions
    x = np.repeat(x, 2, axis=0)

    def m(p):  # H(k+p), its phases relative to k from the positions
        u = np.exp(2j*np.pi*x@p[:2])
        return np.conj(u)[:, None]*np.array(hk(k + p))*u
    return (m(q) - m(-q))/(2.*np.linalg.norm(q))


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


def test_berry_spectral_function_against_the_kubo_formula():
    """The curvature of band n for the current jx = (O dxH + dxH O)/2 is
    -Im sum_m (<n|jx|m><m|dyH|n> + <n|dxH|m><m|jy|n>)/(E_n-E_m)^2, the
    antisymmetric part of the response, written here by hand, and the
    spectral function is the sum over the bands of this number over 2 pi
    times the Lorentzian of the band, at the band energies and away from
    them. The Rashba coupling and the tilted exchange keep the four levels
    apart, and sz does not commute with H. The derivatives of H are the ones
    at fixed positions of the sites."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.05)
    h.add_rashba(0.1)
    h.add_sublattice_imbalance(0.4)
    h.add_zeeman([0.1, 0., 0.2])
    k, d = np.array([0.13, 0.21, 0.]), 1e-4
    hk = lambda k: np.array(h.get_hk_gen()(k))
    ex, ey = np.array([d, 0., 0.]), np.array([0., d, 0.])
    iden, sz = np.eye(4), np.diag([1., -1., 1., -1.])
    V = np.array(h.get_operator("valley")(np.eye(4), k=k))
    e, w = np.linalg.eigh(hk(k))
    es, delta = np.append(e, [-1.7, -0.3, 0.9]), 0.05

    def exact(O):
        v = [_derivative(h, k, q) for q in (ex, ey)]
        j = [w.conj().T@(O@m + m@O)@w/2. for m in v]
        v = [w.conj().T@m@w for m in v]
        de = e[:, None] - e[None, :] + np.eye(4)
        b = -np.sum(np.imag(j[0]*v[1].T + v[0]*j[1].T)/de**2
                    *(1. - np.eye(4)), axis=1)
        return b/(2.*np.pi)@(delta/np.pi/((es - e[:, None])**2 + delta**2))

    hs = h.copy()
    hs.turn_sparse()
    for (name, O) in [("berry", iden), ("szberry", sz),
                      ("szvalleyberry", V@sz)]:
        ref = exact(O)
        assert np.max(np.abs(ref)) > 0.1 # a real signal
        for (hi, mode) in [(h, "ED"), (h, "green"), (hs, "green")]:
            out = hi.get_kdos_bands(kpath=[k], energies=es, delta=delta,
                                    operator=name, mode=mode, write=False)[2]
            assert np.allclose(out, ref, rtol=1e-3, atol=1e-4)


def test_the_curvature_of_a_level_leaves_out_its_own_states():
    """At M, with the inversion symmetry broken by the Rashba coupling,
    every level is a Kramers doublet whose two velocities do not commute.
    The curvature of the doublet is the matrix
    i sum_m (<a|vx|m><m|vy|b> - <a|vy|m><m|vx|b>)/(E-E_m)^2 over the states m
    outside the doublet, with the velocities at fixed positions of the
    sites, and its eigenvalues are the values of the two states, with no part
    that grows with a small broadening"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.1)
    h.add_rashba(0.1)
    k, d = np.array([0.5, 0., 0.]), 1e-4
    hk = lambda k: np.array(h.get_hk_gen()(k))
    e, w = np.linalg.eigh(hk(k))
    vx, vy = [w.conj().T@_derivative(h, k, q)@w
              for q in (np.array([d, 0., 0.]), np.array([0., d, 0.]))]
    ref = []
    for (l, m) in [([0, 1], [2, 3]), ([2, 3], [0, 1])]:
        assert abs(e[l[0]] - e[l[1]]) < 1e-8  # a doublet
        u = np.diag(1./(e[l[0]] - e[m])**2)
        o = 1j*(vx[np.ix_(l, m)]@u@vy[np.ix_(m, l)]
                - vy[np.ix_(l, m)]@u@vx[np.ix_(m, l)])/(2.*np.pi)
        ref += list(np.linalg.eigvalsh(o))
    assert np.max(np.abs(ref)) > 0.5  # a real signal
    hs = h.copy()
    hs.turn_sparse()
    for hi in (h, hs):
        out = hi.get_bands(operator="berry", kpath=[k], write=False)[2]
        assert np.allclose(np.sort(out), np.sort(ref), rtol=1e-3)


def test_a_product_with_the_berry_operator_is_taken_at_the_energy_of_the_state():
    """sz and B are Hermitian at the energy of the state, so sz B and B sz
    have the same real part on it, also when the Rashba coupling mixes the
    spins and sz|n> is not an eigenstate. With sz conserved, both are the
    value of sz times the curvature"""
    k = [[0.3, 0.2, 0.]]
    for rashba in (0.1, 0.):
        h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
        h.add_kane_mele(0.1)
        h.add_rashba(rashba)
        h.add_exchange([0., 0., 0.3])
        hs = h.copy()
        hs.turn_sparse()
        value = lambda hi, o: hi.get_bands(operator=o, kpath=k, write=False)[2]
        ref = value(h, h.get_operator("sz")*h.get_operator("berry"))
        assert np.max(np.abs(ref)) > 0.05  # a real signal
        for hi in (h, hs):
            sz, B = hi.get_operator("sz"), hi.get_operator("berry")
            assert np.allclose(value(hi, B*sz), ref, atol=1e-6)
            assert np.allclose(value(hi, (B*sz + sz*B)/2.), ref, atol=1e-6)
        if rashba == 0.:
            b, s = [value(h, h.get_operator(n)) for n in ("berry", "sz")]
            assert np.allclose(ref, b*s, atol=1e-6)


def test_the_spin_curvature_does_not_depend_on_the_lattice_vectors():
    """Three pairs of lattice vectors of area one describe the same honeycomb
    crystal, with a Rashba coupling and a tilted exchange that do not
    conserve sz. At one momentum the spin Berry curvature of each band is one
    number for all of them, the antisymmetric part (T_xy - T_yx)/2 of the
    Cartesian T_ab = -2 Im sum_m <n|j_a|m><m|v_b|n>/(E_n-E_m)^2"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.1)
    h.add_rashba(0.2)
    h.add_sublattice_imbalance(0.3)
    h.add_exchange([0.3, 0.1, 0.2])
    k, d = np.array([0.21, 0.13, 0.]), 1e-4
    a = np.array([h.geometry.a1, h.geometry.a2])[:, :2]
    e, w = np.linalg.eigh(np.array(h.get_hk_gen()(k)))
    sz = np.diag([1., -1., 1., -1.])
    # d/dk_x = (a1x d/dk1 + a2x d/dk2)/2 pi, in reduced momenta
    v = [sum(a[i, x]*_derivative(h, k, d*np.eye(3)[i])
             for i in range(2))/(2.*np.pi) for x in range(2)]
    j = [w.conj().T@(sz@m + m@sz)@w/2. for m in v]
    v = [w.conj().T@m@w for m in v]
    de = (e[:, None] - e[None, :] + np.eye(4))**2
    T = [[-2.*np.sum(np.imag(j[x]*v[y].T)/de*(1. - np.eye(4)), axis=1)
          for y in range(2)] for x in range(2)]
    assert np.max(np.abs(T[0][1] + T[1][0])) > 0.1 # a symmetric part
    zone = (2.*np.pi)**2/abs(np.linalg.det(a))
    ref = (T[0][1] - T[1][0])/2.*zone/(2.*np.pi)
    for M in ([[1, 0], [0, 1]], [[0, 1], [-1, 0]], [[1, -1], [0, 1]]):
        hc = h.get_supercell(M)
        q = np.array(M)@k[:2]
        out = hc.get_bands(kpath=[[*q, 0.]], operator="szberry",
                           write=False)[2]
        b = topology.operator_berry_bands(hc, k=q,
                                          operator=hc.get_operator("sz"))[1]
        assert np.max(np.abs(out - ref)) < 1e-4
        assert np.max(np.abs(b/(2.*np.pi) - ref)) < 1e-4
