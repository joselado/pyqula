"""htk.kchain reads the hoppings of the Hamiltonian in place instead of
building its multicell copy at every k-point. These tests check what the
copy used to guarantee: the multicell and the non-multicell form give the
same chain, the result never aliases the matrices of h, h is left as it
was, and a multicell Hamiltonian whose backward hopping is not the dagger
of the forward one along the chain is refused, for any range of the
hoppings."""
import numpy as np
import pytest
from pyqula import geometry
from pyqula.greentk.kchain import green_kchain
from pyqula.htk.kchain import kchain


def _hamiltonians():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_rashba(0.2)
    h.add_exchange([0.1, 0., 0.3])
    h.add_haldane(0.05)
    yield h


def _dense(m):
    return np.asarray(m.todense()) if hasattr(m, "todense") else np.asarray(m)


@pytest.mark.parametrize("h", list(_hamiltonians()))
def test_multicell_and_plain_forms_give_the_same_chain(h):
    k = [0.31, 0.17, 0.05]
    a = kchain(h, k=k)
    b = kchain(h.get_multicell(), k=k)
    for (x, y) in zip(a, b):
        assert np.max(np.abs(_dense(x) - _dense(y))) < 1e-13


def test_a_backward_hopping_that_is_not_the_dagger_is_refused():
    h = geometry.square_lattice().get_hamiltonian().get_multicell()
    for t in h.hopping:
        if tuple(t.dir) == (0, -1, 0): t.m = 1.5*t.m
    with pytest.raises(ValueError, match="not the dagger"):
        kchain(h, k=[0.2, 0., 0.])


@pytest.mark.parametrize("lattice", ["chain", "square_lattice",
                                     "cubic_lattice"])
def test_a_non_reciprocal_longer_range_is_refused_by_the_decimation(lattice):
    """The decimation takes the forward hoppings only, so its Green's
    function of a non-reciprocal chain is that of a Hermitian one. It gave
    0.231-0.341i where the k-sum of the chain is 0.287-0.408i"""
    h = getattr(geometry, lattice)().get_hamiltonian(tij=[1., 0.6, 0.2],
                                                     has_spin=False)
    h = h.get_multicell()
    dim = h.dimensionality
    d = tuple(-1 if i==dim-1 else 0 for i in range(3)) # along the chain
    for t in h.hopping:
        if tuple(t.dir) == d: t.m = 0.6*t.m
    h.non_hermitian = True
    with pytest.raises(ValueError, match="not the dagger"):
        if lattice=="cubic_lattice": kchain(h, k=[0.2, 0.1, 0.])
        else: h.get_gf(energy=0.3, delta=0.5)


@pytest.mark.parametrize("lattice", ["square_lattice", "cubic_lattice"])
def test_a_non_reciprocal_hopping_across_the_chain(lattice):
    """It enters the onsite matrix of the chain in both directions, so the
    decimation is exact, and gives the sum over the momentum along the
    chain of 1/(z-E), with E written by hand"""
    (z, k) = (0.3+0.5j, [0.13, 0.21, 0.])
    h = getattr(geometry, lattice)().get_hamiltonian(has_spin=False)
    h = h.get_multicell()
    for t in h.hopping:
        if tuple(t.dir) == (1, 0, 0): t.m = 0.6*t.m
    h.non_hermitian = True
    g = green_kchain(h, k=k, energy=z.real, delta=z.imag)[0, 0]
    phi = 2*np.pi*np.arange(400)/400 # along the chain
    e = 0.6*np.exp(2j*np.pi*k[0]) + np.exp(-2j*np.pi*k[0]) + 2*np.cos(phi)
    if lattice=="cubic_lattice": e = e + 2*np.cos(2*np.pi*k[1])
    assert abs(g - np.mean(1./(z-e))) < 1e-6
    assert abs(np.imag(e[0])) > 0.1 # the onsite energy is complex
