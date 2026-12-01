"""The readouts of a fractional state keep the charge of its loop.

A mean field at a filling between two whole numbers of states holds the
fraction in a partly filled level. Read at a temperature below the one
of the loop, a step at zero energy used to fill that level fully or not
at all, and a global spin rotation, which only moves the rounding of H,
could flip it. The readouts now rebuild the occupations of the loop
(temperaturetk.occupations), so the density matrix holds the charge at
any T, and a rotated state gives the rotated density matrix.
"""
import numpy as np
import pytest

from pyqula import islands, meanfield


def _island():
    """6-site honeycomb island at filling 0.3, 3.6 of 12 states, with 0.6
    electrons in a doublet"""
    g = islands.get_geometry(name="honeycomb", n=1.2, nedges=3)
    h = g.get_hamiltonian()
    v = np.random.default_rng(0).random(3) - 0.5 # a generic direction
    v = v/np.sqrt(v.dot(v))
    h.add_exchange(1e-2*v)
    mf = h.copy(); mf.add_exchange(0.5*v)
    return h.get_mean_field_hamiltonian(U=3.0, filling=0.3, mf=mf,
            tol=1e-8, T=1e-7), 0.3


def _flake():
    """33-site honeycomb flake at filling 0.25, 16.5 of 66 states, as in
    test_fractional_filling.py"""
    g = islands.get_geometry(name="honeycomb", n=2, nedges=3)
    guess = g.get_hamiltonian()
    guess.add_sublattice_imbalance(0.2)
    scf = meanfield.Vinteraction(g.get_hamiltonian(), V1=1.0, filling=0.25,
            mix=0.2, maxiter=400, verbose=0, mf=guess, tol=2.6e-3)
    return scf.hamiltonian, 0.25


@pytest.fixture(scope="module", params=["island", "flake"])
def state(request):
    return {"island": _island, "flake": _flake}[request.param]()


@pytest.mark.parametrize("T", [None, 1e-10, 0., 1e-3])
def test_the_density_matrix_holds_the_charge(state, T):
    h, filling = state
    n = h.intra.shape[0]
    dm = h.get_density_matrix(T=T, nk=1)
    assert abs(np.trace(dm).real - filling*n) < 1e-10


def test_the_filling_at_zero_temperature_is_the_filling_of_the_loop(state):
    h, filling = state
    assert abs(h.get_filling(T=0., nk=1) - filling) < 1e-12


def _invariants(h):
    """The charge of each site and the Gram matrix of the moments, which a
    global spin rotation leaves unchanged"""
    n = h.get_vev(nk=1, T=0.)
    m = h.get_magnetization(nk=1, T=0.)
    return n, m@m.T


def test_a_rotated_state_gives_the_rotated_density_matrix():
    """At T=0 the partly filled doublet of the island used to be filled by
    the sign of a rounding, which a rotation changes"""
    h, filling = _island()
    n0, g0 = _invariants(h)
    for (axis, angle) in [([0., 1., 0.], 0.5), ([0.3, 0.2, -0.9], 1.3)]:
        r = h.copy()
        r.global_spin_rotation(vector=axis, angle=angle)
        n1, g1 = _invariants(r)
        assert np.max(np.abs(n1 - n0)) < 1e-12
        assert np.max(np.abs(g1 - g0)) < 1e-12
    assert abs(np.sum(n0) - 12*filling) < 1e-10
