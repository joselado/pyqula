"""The Coulomb matrix elements of h.project_interactions against the sum.

V_ijkl = sum_ab v(r_b - r_a) conj(w_i[a]) w_j[a] conj(w_k[b]) w_l[b]

is computed as two matrix products of the pair densities
conj(w_i[a]) w_j[a]. The reference here is the double sum written out
with einsum, for a user interaction that is not even in r, which fixes
the order of the two sites in v.
"""
import numpy as np
import pytest

from pyqula import islands


def _island():
    g = islands.get_geometry(name="triangular", n=2, nedges=20, rot=0.0)
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(0.1)  # no symmetry between the states and their partners
    return h


def _odd(r):
    return np.exp(-np.sqrt(r.dot(r))) + 0.3*r[0] + 0.1j*r[1]


def _reference(h, n, fv):
    ws = np.array(h.get_eigenvectors(numw=n)[1])
    r = h.geometry.r
    vs = np.array([[fv(rb - ra) for rb in r] for ra in r])  # vs[a,b]
    return np.einsum("ab,ia,ja,kb,lb->ijkl", vs, ws.conj(), ws, ws.conj(),
                     ws)


@pytest.mark.parametrize("fv", [_odd])
def test_the_matrix_elements_are_the_double_sum(fv):
    h = _island()
    got = h.project_interactions(n=6, fv=fv)
    ref = _reference(h, 6, fv)
    assert got.shape == (6, 6, 6, 6)
    assert got.dtype == np.complex128
    assert np.max(np.abs(ref)) > 0.1
    assert np.max(np.abs(got - ref)) < 1e-13


def test_the_density_of_a_spinful_island_is_the_sum_over_spin():
    """With Rashba coupling and a tilted exchange field both spins of a site
    are in every state, and the interaction does not see the spin"""
    h = islands.get_geometry(name="triangular", n=2, nedges=20,
                             rot=0.0).get_hamiltonian()
    h.add_onsite(0.1)
    h.add_rashba(0.3)
    h.add_exchange([0.1, 0.2, 0.3])
    n = 4
    got = h.project_interactions(n=n, fv=_odd)
    ws = np.array(h.get_eigenvectors(numw=n)[1])
    up, dn = ws[:, 0::2], ws[:, 1::2]
    r = h.geometry.r
    ref = np.zeros((n, n, n, n), dtype=complex)
    vs = np.array([[_odd(rb - ra) for rb in r] for ra in r])
    for s1 in (up, dn): # the spin of each electron is conserved
        for s2 in (up, dn):
            ref += np.einsum("ab,ia,ja,kb,lb->ijkl", vs, s1.conj(), s1,
                             s2.conj(), s2)
    assert min(np.max(np.abs(up)), np.max(np.abs(dn))) > 0.05
    assert np.max(np.abs(ref)) > 0.1
    assert np.max(np.abs(got - ref)) < 1e-12
