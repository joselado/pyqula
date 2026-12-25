"""The plaquette Chern number of topologytk/plaquette.py, which takes the
states from a callable, against h.get_chern() on the occupied Bloch states,
and the invariances it promises: the phase and the basis of the states
inside the group, and a positive metric of the inner product."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.topologytk.plaquette import berry_fluxes, chern_from_states


def _haldane(t2, spinful=False):
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=spinful)
    h.add_haldane(t2)
    h.add_onsite(0.05) # a small shift, so zero is not a symmetry point
    return h


def _occupied(h):
    hk = h.get_hk_gen()
    def states(q):
        es, ws = np.linalg.eigh(hk(q))
        return ws.T[es < 0.] # rows are the occupied eigenvectors
    return states


@pytest.mark.parametrize("t2", [0.1])
def test_matches_get_chern(t2):
    h = _haldane(t2)
    c0 = h.get_chern(nk=20, write=False)
    c = chern_from_states(_occupied(h), nq=12)
    assert abs(c - round(c)) < 1e-8 # an integer by construction
    assert abs(round(c)) == 1 # a Chern insulator, so not a vacuous check
    assert round(c) == round(c0)


def test_raises_on_unresolved_mesh():
    """A state that jumps to an orthogonal one between two neighbours of
    the mesh, which is what a group that is not separated from the rest
    looks like to the plaquette sum"""
    def states(q):
        return np.array([1., 0.]) if q[0] < 0.5 else np.array([0., 1.])
    with pytest.raises(ValueError, match="almost orthogonal"):
        chern_from_states(states, nq=6)


@pytest.mark.parametrize("metric", [None, "positive"])
def test_two_copies_have_twice_the_flux(metric):
    """Two decoupled copies of a state have twice its flux through every
    plaquette, also where this is above pi and whatever the basis and the
    normalization of the two states at each point"""
    rs = np.random.RandomState(0)
    h = _haldane(0.03)
    h.shift_fermi(-0.05) # back in the middle of the gap
    one = _occupied(h)

    def two(q):
        v = np.kron(np.identity(2), one(q)) # one copy per row
        return (rs.randn(2, 2) + 1j*rs.randn(2, 2))@v
    x = np.array([[0.1, 0.3], [0.7, 0.4]]) # positions of the two orbitals
    s = None if metric is None else np.array([1., 1.7])
    s2 = None if metric is None else np.tile(s, 2)
    f1, _ = berry_fluxes(one, nq=7, metric=s, positions=x)
    f2, _ = berry_fluxes(two, nq=7, metric=s2, positions=np.tile(x, (2, 1)))
    assert np.max(np.abs(f1)) > 0.5*np.pi # so the flux of two is above pi
    assert np.max(np.abs(f2 - 2.*f1)) < 1e-8
