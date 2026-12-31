"""The Kane-Mele and Haldane couplings average the orientation over every
path of a bond.

The coupling of the bond r_i -> r_j is i t s.(d1 x d2), with d1 = r_m - r_i
and d2 = r_j - r_m the two first-neighbor bonds through an intermediate
site r_m. On the honeycomb and the kagome lattices every bond has at most
one such path. On the triangular lattice the bonds at distance 1 and
sqrt(3) have two, with opposite orientations, and the code took the first
one found, so its sign followed the order of the candidates. The
maintainer chose the average over every path: one path on the honeycomb
and the kagome lattices, as before, and zero on the triangular lattice.

The reference below builds the coupling by hand from that definition,
looking for the intermediate sites in a large box of cells, and counts
the paths of every bond: one on the honeycomb and the kagome lattices, so
the average is the path the code found before.
"""

import numpy as np
import pytest
from scipy.linalg import eigh

from pyqula import geometry


_s = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]),
      np.array([[1, 0], [0, -1]])]


def dense(m):
    return np.array(m.todense()) if hasattr(m, "todense") else np.array(m)


def reference(g, t, k, spinful, ncell=3):
    """The Kane-Mele (spinful) or Haldane (spinless) coupling at the
    momentum k, i t (d1 x d2) averaged over the paths, between every site
    of the cell 0 and every site of the cell R closer than sqrt(4.1).
    Returns the matrix and the largest number of paths of one bond, the
    pair of a site with itself left out"""
    r = np.array(g.r)
    n = len(r)
    cells = [(i, j) for i in range(-ncell, ncell+1)
             for j in range(-ncell, ncell+1)]
    rm = np.array([ri + c[0]*g.a1 + c[1]*g.a2 for c in cells for ri in r])
    ns = 2 if spinful else 1
    H = np.zeros((ns*n, ns*n), dtype=complex)
    most = 0
    for c in cells:
        phase = np.exp(2j*np.pi*(k[0]*c[0] + k[1]*c[1]))
        for i in range(n):
            for j in range(n):
                rj = r[j] + c[0]*g.a1 + c[1]*g.a2
                dr = rj - r[i]
                if dr@dr >= 4.1: continue
                d1 = rm - r[i]
                d2 = rj - rm
                on = (np.abs(np.sum(d1*d1, axis=1) - 1.) < 1e-5) & \
                     (np.abs(np.sum(d2*d2, axis=1) - 1.) < 1e-5)
                if not np.any(on): continue
                cr = np.cross(d1[on], d2[on])
                if dr@dr > 1e-8: # every path of a bond, not of a site
                    most = max(most, int(np.sum(on)))
                v = np.mean(cr, axis=0)
                if spinful:
                    sv = sum(v[a]*_s[a] for a in range(3))
                    H[2*i:2*i+2, 2*j:2*j+2] += 1j*t*sv*phase
                else:
                    H[i, j] += 1j*t*v[2]*phase
    return H, most


def added(h, add, k):
    """The coupling that add(h) puts in h, at k"""
    h1 = h.copy()
    add(h1)
    return dense(h1.get_hk_gen()(k)) - dense(h.get_hk_gen()(k))


K = np.array([0.13, 0.29, 0.])


@pytest.mark.parametrize("name", ["kagome_lattice"])
def test_haldane_is_the_average_over_the_paths(name):
    g = getattr(geometry, name)()
    h = g.get_hamiltonian(has_spin=False)
    dk = added(h, lambda x: x.add_haldane(0.1), K)
    H, most = reference(g, 0.1, K, spinful=False)
    e = eigh(dk, eigvals_only=True)
    e0 = eigh(H, eigvals_only=True)
    assert np.max(np.abs(e - e0)) < 1e-10


@pytest.mark.parametrize("add", [lambda x: x.add_kane_mele(0.1)])
def test_no_coupling_on_the_triangular_lattice(add):
    """The two paths of every bond cancel, so nothing is added. Before, the
    first path found was kept, and the coupling was there"""
    h = geometry.triangular_lattice().get_hamiltonian()
    assert np.max(np.abs(added(h, add, K))) < 1e-12


@pytest.mark.parametrize("name", ["add_haldane", "add_kane_mele"])
def test_a_lattice_with_a_bond_slightly_off_one(name):
    """The first neighbors are those of the default hopping. The coupling
    is t times the cross product of two bonds, so for bonds of length 1+eps
    the gap at the Dirac points is 9 t (1+eps)^2"""
    eps = 1e-3
    g = geometry.honeycomb_lattice()
    g.r, g.a1, g.a2 = [np.array(x)*(1. + eps) for x in (g.r, g.a1, g.a2)]
    g.r2xyz()
    h = g.get_hamiltonian()
    getattr(h, name)(0.1)
    for k in ([1./3., 2./3., 0.], [1./3., 1./3., 0.]): # K in either convention
        e = eigh(dense(h.get_hk_gen()(k)), eigvals_only=True)
        if np.min(np.abs(e)) < 0.5: break # a Dirac point
    assert abs(e[2] - e[1] - 0.9*(1. + eps)**2) < 1e-10


@pytest.mark.parametrize("name", ["add_modified_haldane",
                                  "add_anti_kane_mele"])
def test_the_sublattice_sign_needs_two_sublattices(name):
    """The three sublattices of kagome have no sign tau_i=+-1. Their labels
    0, 1, 2 taken as weights break the threefold rotation, and give three
    different energies at the three equivalent M points"""
    h = geometry.kagome_lattice().get_hamiltonian()
    with pytest.raises(ValueError):
        getattr(h, name)(0.1)


def test_the_sublattice_sign_of_a_union():
    """A piece of the honeycomb lattice has the labels +1 and -1, and one of
    the kagome lattice the labels 0, 1, 2. The label 1 of both is not the same
    sublattice, so their union has no sublattice operator and no sign
    tau_i=+-1. The union of two pieces of the honeycomb lattice has both"""
    g = geometry.honeycomb_lattice()
    gk = geometry.kagome_lattice() + np.array([0., 0., 5.])
    for gi in (g, gk): gi.set_finite()
    h = (g + g).get_hamiltonian(has_spin=False)
    h.add_modified_haldane(0.1)
    s = dense(h.get_operator("sublattice").get_matrix())
    assert np.allclose(s, np.diag([1., -1., 1., -1.]))
    h = (g + gk).get_hamiltonian()
    with pytest.raises(ValueError):
        h.get_operator("sublattice")
    with pytest.raises(ValueError):
        h.add_modified_haldane(0.1)


def test_the_sublattice_sign_of_a_piece_of_kagome():
    """The hexagon of six sites of the kagome lattice is bipartite, and
    get_sublattice gives it the sign tau_i=+-1. Each second neighbor joins
    two sites with the same sign, so the modified Haldane coupling is tau_i
    times the Haldane coupling"""
    g = geometry.kagome_lattice().get_supercell(4)
    g.dimensionality = 0
    centers = (g.r[:, None, :] + g.r[None, :, :])/2. # of all the pairs
    centers = centers.reshape(-1, 3)
    d = np.linalg.norm(centers[:, None, :] - g.r[None, :, :], axis=2)
    ring = np.abs(d - 1.) < 1e-3
    c = np.flatnonzero((np.sum(ring, axis=1) == 6) & (np.min(d, axis=1) > 0.9))
    keep = ring[c[0]]
    g = g.remove([i for i in range(len(g.r)) if not keep[i]])
    g.get_sublattice()
    def term(name):
        h = g.get_hamiltonian(has_spin=False, tij=[0.])
        getattr(h, name)(0.1)
        return dense(h.intra)
    m, tau = term("add_modified_haldane"), np.diag(g.sublattice)
    assert np.max(np.abs(m)) > 0.05
    assert np.max(np.abs(m - tau@term("add_haldane"))) < 1e-10
