"""A gain or a loss stays in the spectrum, also through the algebra of the
Hamiltonians. The flag non_hermitian chooses the solver, and a Hermitian
solver reads one triangle of H(k), so it drops the imaginary part."""

import numpy as np
import pytest

from pyqula import geometry

K = [0.1, 0.2, 0.]


def _bands_and_exact(h):
    e = np.array(h.get_bands(kpath=[K], write=False)[1])
    exact = np.linalg.eigvals(np.array(h.get_hk_gen()(np.array(K))))
    return np.sort_complex(e), np.sort_complex(exact)


def test_the_algebra_keeps_the_gain_and_the_loss():
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False, tij=[1.])
    x = g.get_hamiltonian(has_spin=False, tij=[1.], non_hermitian=True)
    x.add_onsite(lambda r: -0.2j*(r[0] > 0))
    added = h.copy()
    added.add_hamiltonian(x)
    for ht in (h + x, x + h, h - x, added, (1. + 0.5j)*h, h*1j):
        e, exact = _bands_and_exact(ht)
        assert np.max(np.abs(exact.imag)) > 0.05  # there is something to lose
        assert np.max(np.abs(e - exact)) < 1e-10
    assert not (h + 2.*h).non_hermitian


def test_a_product_is_hermitian_when_its_matrices_are():
    """h x of two Hermitian matrices that do not commute has complex bands,
    in any unit of energy, and h x + x h and i(h x - x h) are Hermitian"""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    h.add_rashba(0.2)
    x = g.get_hamiltonian()
    x.add_zeeman([0.1, 0.2, 0.3])
    x.add_haldane(0.1)
    assert not (h*x + x*h).non_hermitian
    assert not (1j*(h*x - x*h)).non_hermitian
    s = 1e-4
    e, exact = _bands_and_exact((s*h)*(s*x))
    assert np.max(np.abs(e - exact)) < 1e-10*s**2
    lossy = g.get_hamiltonian(non_hermitian=True)
    lossy.add_onsite(-1e-6j)  # a small loss in a large Hamiltonian
    e, _ = _bands_and_exact(1e3*h + lossy)
    assert np.allclose(e.imag, -1e-6, atol=1e-10)


def test_a_complex_term_needs_a_non_hermitian_hamiltonian():
    g = geometry.honeycomb_lattice()
    c = 0.3 + 0.2j
    # with a complex strength these are stored Hermitian in this cell, when
    # the hopping to -d is taken as the adjoint of the one to d
    couplings = [lambda h: h.add_rashba(c),
                 lambda h: h.add_kane_mele(c),
                 lambda h: h.add_haldane(lambda r: c),
                 lambda h: h.add_modified_haldane(c),
                 lambda h: h.add_anti_kane_mele(c)]
    terms = [lambda h: h.add_onsite(c),
             lambda h: h.add_onsite(lambda r: c*(r[0] > 0)),
             lambda h: h.add_onsite([c, 0.]),
             lambda h: h.add_sublattice_imbalance(c),
             lambda h: h.add_zeeman([0., 0.1, c]),
             lambda h: h.add_exchange([0., 0.1, c]),
             lambda h: h.add_strain(lambda r: c),
             lambda h: h.add_kekule(c)] + couplings
    for add in terms:
        with pytest.raises(ValueError, match="non_hermitian=True"):
            add(g.get_hamiltonian())
        h = g.get_hamiltonian(non_hermitian=True)
        add(h)
        e, exact = _bands_and_exact(h)
        assert np.max(np.abs(exact.imag)) > 1e-3
        assert np.max(np.abs(e - exact)) < 1e-7


@pytest.mark.parametrize("name", ["add_rashba", "add_kane_mele",
                                  "add_anti_kane_mele"])
def test_a_complex_coupling_does_not_depend_on_the_cell(name):
    """The bands of the 2x2 supercell are the ones of the primitive cell at
    the four folded momenta. In the supercell most bonds lie inside the
    cell, and in the primitive one every second neighbor is in another
    cell"""
    n, K0 = 2, np.array([0.3, 0.6, 0.])
    g = geometry.honeycomb_lattice()
    hs = []
    for gi in (g, g.get_supercell(n)):
        h = gi.get_hamiltonian(non_hermitian=True)
        getattr(h, name)(0.3 + 0.2j)
        hs.append(h.get_hk_gen())
    cell = np.concatenate([np.linalg.eigvals(hs[0](
        (K0 + np.array([i, j, 0.]))/n)) for i in range(n) for j in range(n)])
    sup = np.linalg.eigvals(hs[1](K0))
    assert np.max(np.abs(sup.imag)) > 0.1
    for a, b in ((cell, sup), (sup, cell)):
        assert max(np.min(np.abs(a - x)) for x in b) < 1e-10


def test_a_non_reciprocal_hopping_matrix():
    """Second-neighbor hoppings 0.7 and 0.3 of the two directions, on top of
    a chain with t=1. A real texture that does not have the period of the
    cell is still reciprocal, bond by bond"""
    def fm(r1, r2):
        d = np.array(r1)[:, None, 0] - np.array(r2)[None, :, 0]
        return (0.5 + 0.2*np.sign(d))*(np.abs(np.abs(d) - 2.) < 1e-3)
    g = geometry.chain()
    with pytest.raises(ValueError, match="non_hermitian=True"):
        g.get_hamiltonian(has_spin=False).add_hopping_matrix(fm)
    h = g.get_hamiltonian(has_spin=False, non_hermitian=True)
    h.add_hopping_matrix(fm)
    p = 2.*np.pi*K[0]
    exact = 2.*np.cos(p) + 0.3*np.exp(2j*p) + 0.7*np.exp(-2j*p)
    e, _ = _bands_and_exact(h)
    assert np.allclose(e, exact, atol=1e-10)
    es = []
    for flag in (False, True):
        h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False,
                                                         non_hermitian=flag)
        h.add_chiral_kekule(t1=0.3, t2=0.1)
        es.append(_bands_and_exact(h)[0])
    assert np.allclose(es[0], es[1], atol=1e-10)
