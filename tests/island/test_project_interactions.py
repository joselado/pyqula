"""The Coulomb matrix elements of h.project_interactions against the sum.

V_ijkl = sum_ab v(r_b - r_a) conj(w_i[a]) w_j[a] conj(w_k[b]) w_l[b]

is computed as two matrix products of the pair densities
conj(w_i[a]) w_j[a]. The reference here is the double sum written out
with einsum, for the default Coulomb interaction (zero on the same site)
and for a user interaction that is not even in r, which fixes the order
of the two sites in v.
"""
import numpy as np
import pytest

from pyqula import islands


def _island():
    g = islands.get_geometry(name="triangular", n=2, nedges=20, rot=0.0)
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(0.1)  # no symmetry between the states and their partners
    return h


def _coulomb(r):
    r2 = r.dot(r)
    if r2 < 0.1: return 0.0
    return 1./np.sqrt(r2)


def _odd(r):
    return np.exp(-np.sqrt(r.dot(r))) + 0.3*r[0] + 0.1j*r[1]


def _reference(h, n, fv):
    ws = np.array(h.get_eigenvectors(numw=n)[1])
    r = h.geometry.r
    vs = np.array([[fv(rb - ra) for rb in r] for ra in r])  # vs[a,b]
    return np.einsum("ab,ia,ja,kb,lb->ijkl", vs, ws.conj(), ws, ws.conj(),
                     ws)


@pytest.mark.parametrize("fv", [None, _coulomb, _odd])
def test_the_matrix_elements_are_the_double_sum(fv):
    h = _island()
    got = h.project_interactions(n=6, fv=fv)
    ref = _reference(h, 6, _coulomb if fv is None else fv)
    assert got.shape == (6, 6, 6, 6)
    assert got.dtype == np.complex128
    assert np.max(np.abs(ref)) > 0.1
    assert np.max(np.abs(got - ref)) < 1e-13
