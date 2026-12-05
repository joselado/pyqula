"""A non-reciprocal hopping, t_ij != t_ji^*, built from a hopping function
on a periodic 1d or 2d geometry came back reciprocal: the single-cell
storage keeps one direction of each bond (inter, tx, ty...) and takes the
other as its adjoint, so the Hatano-Nelson chain had a real spectrum
instead of the ellipse 2t cos k + 2i gamma sin k. A non-Hermitian hopping
function is now built as multicell, which evaluates both directions."""

import numpy as np

from pyqula import geometry


t, gamma = 1.0, 0.3


def _tij(r1, r2):
    """Hopping from r2 to r1 along x, larger to the right than to the left"""
    dr = r2 - r1
    if abs(np.sqrt(dr.dot(dr)) - 1.) > 1e-3: return 0.
    if abs(dr[0]) < 1e-3: return t  # a bond along y is reciprocal
    return t + gamma*np.sign(dr[0])


def _spectrum(h, k):
    """Sorted complex eigenvalues of the Bloch Hamiltonian at k"""
    return np.sort_complex(np.linalg.eigvals(h.get_hk_gen()(k)))


def test_hatano_nelson_chain_is_non_reciprocal():
    """The periodic Hatano-Nelson chain has the complex band
    2t cos(2 pi k) + 2i gamma sin(2 pi k), for a one-site cell and for a
    two-site cell, whose two bands are that band at k/2 and (k+1)/2"""
    for (g, n) in [(geometry.chain(), 1), (geometry.bichain(), 2)]:
        h = g.get_hamiltonian(has_spin=False, non_hermitian=True, tij=_tij)
        for k in np.linspace(0., 1., 7, endpoint=False):
            ks = [(k + j)/n for j in range(n)]  # the folded momenta
            exact = [2*t*np.cos(2*np.pi*q) + 2j*gamma*np.sin(2*np.pi*q)
                     for q in ks]
            e = _spectrum(h, [k, 0., 0.])
            assert np.allclose(e, np.sort_complex(np.array(exact)))


def _spinful_tij(r1, r2):
    """A spin-diagonal Hatano-Nelson hopping, with half the hopping and
    half the non-reciprocity for spin down"""
    return np.diag([_tij(r1, r2), 0.5*_tij(r1, r2)])


def test_spinful_generator_hatano_nelson_chain():
    """A non-Hermitian spinful generator in one dimension is built with
    both directions of each bond too: the two spins give the ellipses of
    (t, gamma) and (t/2, gamma/2)"""
    g = geometry.chain()
    h = g.get_hamiltonian(has_spin=True, non_hermitian=True,
                          spinful_generator=True, tij=_spinful_tij)
    for k in np.linspace(0., 1., 7, endpoint=False):
        q = 2*np.pi*k
        exact = [s*(2*t*np.cos(q) + 2j*gamma*np.sin(q)) for s in (1., 0.5)]
        assert np.allclose(_spectrum(h, [k, 0., 0.]),
                           np.sort_complex(np.array(exact)))


def test_non_reciprocal_function_without_the_flag_warns():
    """Without non_hermitian=True a non-reciprocal hopping function cannot
    be represented, since the Hamiltonian is built as Hermitian, and that
    is said rather than done in silence, whichever way it is stored"""
    import pytest
    for g in [geometry.chain(), geometry.square_lattice()]:
        for kw in [dict(has_spin=False), dict(has_spin=True),
                   dict(has_spin=False, is_multicell=True),
                   dict(has_spin=True, is_sparse=True)]:
            with pytest.warns(UserWarning, match="not reciprocal"):
                g.get_hamiltonian(tij=_tij, **kw)
        with pytest.warns(UserWarning, match="not reciprocal"):
            g.get_hamiltonian(spinful_generator=True, tij=_spinful_tij)
