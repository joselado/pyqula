"""Linear spin waves with exchange tensors (spinwavestk/lsw.py) of finite
clusters, chains and three-dimensional lattices, against the analytic
magnons of the cubic magnets and the linearized equation of motion of the
classical spins, which knows nothing of the bosons."""

import numpy as np
import pytest

from pyqula import geometry
from pyqula import spinwaves


def first_neighbor(J):
    """The coupling J, a number or a tensor, between first neighbors"""
    return lambda r1, r2: J*(abs(np.linalg.norm(r1-r2)-1.) < 1e-6)


def cubic_sum(g, q):
    """sum_d exp(i k.d) over the six first neighbors of a cubic lattice, at
    the reduced momentum q of the geometry g"""
    d = np.concatenate([np.eye(3), -np.eye(3)])
    n = d@np.linalg.inv(np.array([g.a1, g.a2, g.a3]))
    return np.sum(np.exp(2j*np.pi*(n@np.array(q)))).real


def test_the_cubic_ferromagnet():
    """E(k) = h + |J| S (6 - sum_d cos k.d)"""
    g = geometry.cubic_lattice()
    J, S, h = -0.8, 1.5, 0.2
    sm = spinwaves.SpinModel(g)
    sm.spins = S*np.ones(1)
    sm.add_exchange(first_neighbor(J), rcut=1.1)
    sm.add_field([0., 0., h])
    for q in [[0., 0., 0.], [0.13, 0.29, 0.41]]:
        exact = h - J*S*(6. - cubic_sum(g, q))
        assert abs(sm.get_magnon_energies(q)[0] - exact) < 1e-12


def test_the_neel_antiferromagnet_on_the_cubic_lattice():
    """E(k) = S sqrt((6 Jz)^2 - (Jxy sum_d cos k.d)^2) -+ h, on the cell of
    eight sites, which folds four momenta of the Neel state on each q"""
    g = geometry.cubic_lattice_bipartite()
    Jxy, Jz, S, h = 1., 1.2, 1.5, 0.1
    sm = spinwaves.SpinModel(g)
    sm.spins = S*np.ones(len(g.r))
    sm.add_exchange(first_neighbor(np.diag([Jxy, Jxy, Jz])), rcut=1.1)
    sm.add_field([0., 0., h])
    s = np.round(np.cos(np.pi*np.sum(g.r-g.r[0], axis=1))) # +-1
    neel = np.array([[0., 0., x] for x in s])
    for q in [[0., 0., 0.], [0.13, 0.29, 0.41]]:
        w = np.array([S*np.sqrt((6*Jz)**2 - (Jxy*cubic_sum(g,
            np.array(q)+np.array([0, a, b])))**2)
            for (a, b) in np.ndindex(2, 2)])
        e = sm.get_magnon_energies(q, directions=neel)
        assert np.max(np.abs(e - np.sort(np.concatenate([w-h, w+h])))) < 1e-11


def test_an_open_chain_of_spins():
    """The magnons of an open ferromagnetic chain of N spins are standing
    waves, E_n = h + 2 |J| S (1 - cos(pi n/N))"""
    N, J, S, h = 5, -0.7, 2., 0.3
    g = geometry.chain().get_supercell(N)
    g.dimensionality = 0
    sm = spinwaves.SpinModel(g)
    sm.spins = S*np.ones(N)
    sm.add_exchange(first_neighbor(J), rcut=1.1)
    sm.add_field([0., 0., h])
    exact = h - 2*J*S*(1. - np.cos(np.pi*np.arange(N)/N))
    assert np.max(np.abs(sm.get_magnon_energies() - exact)) < 1e-12


def generic_tensor(r1, r2):
    """An exchange with an anisotropic part, even in the bond, and a
    Dzyaloshinskii-Moriya vector, odd in the bond"""
    d = np.array(r2)-np.array(r1)
    u = d + np.array([0.3, -0.2, 0.5])*np.linalg.norm(d)
    v = -d + np.array([0.3, -0.2, 0.5])*np.linalg.norm(d)
    D = np.array([[0.2, 0.7, -0.1], [0.4, 0.1, 0.3], [-0.6, 0.2, 0.5]])@d
    dm = np.array([[0., D[2], -D[1]], [-D[2], 0., D[0]], [D[1], -D[0], 0.]])
    return np.exp(-np.linalg.norm(d))*(np.eye(3) + 0.4*np.outer(u, u)
            + 0.4*np.outer(v, v) + dm)


@pytest.mark.parametrize("lattice", ["bichain", "diamond_lattice_minimal"])
def test_generic_exchange_against_the_equation_of_motion(lattice):
    """dS_i/dt = S_i x B_i with B_i = h_i - sum_j J_ij S_j, linearized
    around a canted state of two different spins: the positive frequencies
    of m_i exp(i k.r - i w t) are the magnon energies. The field of each
    site is the one that makes the state stationary, B_i = lam n_i"""
    g = getattr(geometry, lattice)()
    rcut, lam = 1.9, 9.
    spins = np.array([1., 1.7])
    n = np.array([[0.3, -0.5, 1.], [0.8, 0.4, -0.2]])
    n = n/np.linalg.norm(n, axis=1)[:, None]
    dim = g.dimensionality
    A = np.array([g.a1, g.a2, g.a3])
    bonds = [] # every pair i, j + R within rcut
    for R in np.ndindex(*[9 if l < dim else 1 for l in range(3)]):
        R = np.array(R) - np.array([4 if l < dim else 0 for l in range(3)])
        for i, j in np.ndindex(2, 2):
            r2 = g.r[j] + R@A
            dist = np.linalg.norm(r2-g.r[i])
            if 1e-6 < dist < rcut:
                bonds.append((i, j, R, generic_tensor(g.r[i], r2)))
    field = lam*n
    for (i, j, R, J) in bonds: field[i] = field[i] + J@n[j]*spins[j]
    sm = spinwaves.SpinModel(g)
    sm.spins = spins
    sm.add_exchange(generic_tensor, rcut=rcut)
    sm.add_field(field)
    def cross(v): # the matrix of m -> v x m
        return np.array([[0., -v[2], v[1]], [v[2], 0., -v[0]],
                         [-v[1], v[0], 0.]])
    def frequencies(q):
        L = np.zeros((6, 6), dtype=np.complex128) # dm/dt = L m
        for i in range(2): L[3*i:3*i+3, 3*i:3*i+3] = -lam*cross(n[i])
        for (i, j, R, J) in bonds:
            L[3*i:3*i+3, 3*j:3*j+3] -= spins[i]*cross(n[i])@J*np.exp(
                    2j*np.pi*np.dot(R[0:dim], q))
        w = np.linalg.eigvals(1j*L)
        assert np.max(np.abs(w.imag)) < 1e-9
        return np.sort(w.real)[-2:]
    q = np.array([0.13, 0.29, 0.41])[0:dim]
    e = sm.get_magnon_energies(q, directions=n)
    assert np.max(np.abs(e - frequencies(q))) < 1e-10
    e2 = sm.get_magnon_energies(-q, directions=n)
    assert np.max(np.abs(e2 - frequencies(-q))) < 1e-10
    assert np.max(np.abs(e - e2)) > 0.03 # the Dzyaloshinskii-Moriya part


def test_the_topology_of_a_plane_is_refused_in_three_dimensions():
    """The Chern number and kappa_xy are sums over a two-dimensional
    Brillouin zone, not over the plane q3=0 of a three-dimensional one"""
    sm = spinwaves.SpinModel(geometry.cubic_lattice())
    sm.add_exchange(first_neighbor(-1.), rcut=1.1)
    sm.add_field([0., 0., 1.])
    with pytest.raises(ValueError, match="two-dimensional"):
        sm.get_magnon_chern()
    with pytest.raises(NotImplementedError, match="two-dimensional"):
        sm.get_magnon_thermal_hall()
