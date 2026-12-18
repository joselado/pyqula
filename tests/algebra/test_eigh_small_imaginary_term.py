"""algebra.eigh and algebra.eigvalsh keep a small imaginary term.

A Hermitian term that is imaginary in the basis (an exchange along y, a
Haldane term, a Peierls phase) was dropped when it was below 1e-7, absolute:
the level it splits stayed degenerate and its states came out real, with
<sy> = 0. The same term along x was kept. By spin rotation the two
directions give the same levels, and each state is polarized along its
field."""

import numpy as np

from pyqula import algebra, geometry


def test_a_small_exchange_along_y_acts_as_one_along_x():
    b = 5e-8
    g = geometry.chain().get_supercell(4)
    g.dimensionality = 0
    sigma = {"x": np.array([[0., 1.], [1., 0.]]),
             "y": np.array([[0., -1j], [1j, 0.]])}
    levels = {}
    for (name, field) in (("x", [b, 0., 0.]), ("y", [0., b, 0.])):
        h = g.get_hamiltonian(has_spin=True)
        h.add_exchange(field)
        (es, ws) = h.get_eigenvectors()
        op = np.kron(np.identity(4), sigma[name])
        s = np.array([np.real(np.conjugate(w) @ op @ w) for w in ws])
        assert np.allclose(np.abs(s), 1., atol=1e-6)  # polarized states
        assert np.isclose(es[1] - es[0], 2. * b, rtol=1e-6, atol=0.)
        assert np.allclose(algebra.eigvalsh(h.intra), es, atol=1e-13)
        levels[name] = es
    assert np.allclose(levels["x"], levels["y"], atol=1e-13)
