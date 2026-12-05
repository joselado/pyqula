"""htk.kchain reads the hoppings of the Hamiltonian in place instead of
building its multicell copy at every k-point. These tests check what the
copy used to guarantee: the multicell and the non-multicell form give the
same chain, the result never aliases the matrices of h, h is left as it
was, and a multicell Hamiltonian whose backward hopping is not the dagger
of the forward one is still refused."""
import numpy as np
import pytest
from pyqula import geometry
from pyqula.htk.kchain import kchain, kchain_NNN, kchain_LR


def _hamiltonians():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_rashba(0.2)
    h.add_exchange([0.1, 0., 0.3])
    h.add_haldane(0.05)
    yield h
    yield geometry.triangular_lattice().get_hamiltonian()
    yield geometry.chain().get_supercell(3).get_hamiltonian()
    yield geometry.cubic_lattice().get_hamiltonian()


def _dense(m):
    return np.asarray(m.todense()) if hasattr(m, "todense") else np.asarray(m)


@pytest.mark.parametrize("h", list(_hamiltonians()))
def test_multicell_and_plain_forms_give_the_same_chain(h):
    k = [0.31, 0.17, 0.05]
    a = kchain(h, k=k)
    b = kchain(h.get_multicell(), k=k)
    for (x, y) in zip(a, b):
        assert np.max(np.abs(_dense(x) - _dense(y))) < 1e-13


@pytest.mark.parametrize("h", list(_hamiltonians()))
def test_the_chain_never_aliases_the_hamiltonian(h):
    for hi in (h, h.get_multicell()):
        before = _matrices(hi)
        for f in (kchain, kchain_NNN, kchain_LR):
            for m in f(hi, k=[0., 0., 0.]): m *= 0.
        after = _matrices(hi)
        assert len(before) == len(after)
        for (a, b) in zip(before, after): assert np.array_equal(a, b)


def _matrices(h):
    """Copies of every matrix h stores: the hopping list of a multicell
    Hamiltonian, or inter in 1D and tx, ty, txy, txmy in 2D"""
    out = [_dense(h.intra).copy()]
    if h.is_multicell: out += [_dense(t.m).copy() for t in h.hopping]
    elif h.dimensionality == 1: out.append(_dense(h.inter).copy())
    elif h.dimensionality == 2:
        out += [_dense(getattr(h, x)).copy() for x in ("tx", "ty", "txy", "txmy")]
    return out


def test_a_backward_hopping_that_is_not_the_dagger_is_refused():
    h = geometry.square_lattice().get_hamiltonian().get_multicell()
    for t in h.hopping:
        if tuple(t.dir) == (-1, 0, 0): t.m = 1.5*t.m
    with pytest.raises(ValueError, match="not the dagger"):
        kchain(h, k=[0.2, 0., 0.])


@pytest.mark.parametrize("h", list(_hamiltonians()))
def test_a_prepared_chain_gives_the_same_chain(h):
    from pyqula.htk.kchain import prepare_kchain
    for hi in (h, h.get_multicell()):
        if hi.dimensionality > 2: continue
        prepared = prepare_kchain(hi)
        for k in ([0.31, 0.17, 0.], [0.7, 0.4, 0.]):
            a = kchain(hi, k=k)
            b = kchain(hi, k=k, prepared=prepared)
            for (x, y) in zip(a, b): assert np.array_equal(_dense(x), _dense(y))


def test_preparing_a_chain_refuses_a_backward_hopping_that_is_not_the_dagger():
    from pyqula.htk.kchain import prepare_kchain
    h = geometry.square_lattice().get_hamiltonian().get_multicell()
    for t in h.hopping:
        if tuple(t.dir) == (-1, 0, 0): t.m = 1.5*t.m
    with pytest.raises(ValueError, match="not the dagger"):
        prepare_kchain(h)
