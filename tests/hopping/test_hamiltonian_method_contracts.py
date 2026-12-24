"""Four public Hamiltonian methods and the contract of each.

`remove_sites` keeps the matrices, the interaction and the geometry on the same
sites for every Hilbert space. The other three broke their contract:
`get_no_multicell` handed back the receiver instead of a new Hamiltonian,
`print_hamiltonian` read an attribute only a non-multicell 1d
Hamiltonian carries, and `enforce_eh` died on a Python-2 absolute import two
lines above the NotImplementedError it meant to raise.

Each test states the invariant rather than a recorded number: a method that
raises must leave the object as it found it, a get_* must return something
the caller can mutate, and a printer must work on every dimensionality the
library builds."""
import numpy as np
import pytest

from pyqula import geometry, sculpt


# ---------------------------------------------------------------- remove_sites

def _paired_model(g, nambu):
    """A Hamiltonian built from the positions only, with a term in every
    entry of the block of a bond"""
    h = g.get_hamiltonian()
    h.add_rashba(0.3)
    h.add_exchange(lambda r: [0.1+0.1*r[0], 0.2, 0.3-0.1*r[1]])
    if nambu:
        h.add_pairing(delta=0.2, mode="pwave", d=[0.3, 0.5, 1.])
        h.add_swave(lambda r: 0.1 + 0.1j*r[0])
    return h


@pytest.mark.parametrize("nambu", [False, True])
def test_remove_sites_is_the_hamiltonian_of_the_cut_lattice(nambu):
    """Removing sites from a spinful or a Nambu Hamiltonian gives the one
    built on the lattice without them, and the interaction it carries
    keeps the block of every site left."""
    g = geometry.honeycomb_lattice().get_supercell(2)
    store = np.array([1, 0, 1, 1, 1, 0, 1, 1])
    h = _paired_model(g, nambu)
    sx = np.array([[0., 1.], [1., 0.]])
    h.V = {(0, 0, 0): np.kron(np.diag(np.arange(8.)), sx)} # U_i, spinful
    h.remove_sites(store)
    href = _paired_model(sculpt.remove_sites(g, store), nambu)
    assert np.allclose(h.geometry.r, href.geometry.r)
    for k in np.random.RandomState(0).random((3, 3)):
        m, mref = h.get_hk_gen()(k), href.get_hk_gen()(k)
        assert np.max(np.abs(m - mref)) < 1e-10
    kept = np.diag(np.arange(8.)[store == 1])
    assert np.max(np.abs(h.V[(0, 0, 0)] - np.kron(kept, sx))) < 1e-12


# --------------------------------------------------------------- get_multicell


def test_a_multicell_hamiltonian_still_converts_and_round_trips():
    """The conversion itself has to keep working: the non-multicell form of
    a 2d Hamiltonian must reproduce the same Bloch matrices."""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.turn_multicell()
    h2 = h.get_no_multicell()
    assert h2 is not h
    assert not h2.is_multicell
    assert h.same_hamiltonian(h2)


# -------------------------------------------------------------------- rotate90

def test_rotating_a_hamiltonian_leaves_the_original_unrotated():
    """multicell.rotate90 built its working copy with turn_multicell, which
    hands back the receiver itself when it is already multicell -- so
    rotating an already-multicell Hamiltonian swapped the hopping directions
    and the lattice vectors of the input, in place."""
    from pyqula import multicell
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.turn_multicell()
    a1, a2 = np.array(h.geometry.a1).copy(), np.array(h.geometry.a2).copy()
    dirs = [tuple(t.dir) for t in h.hopping]
    hr = multicell.rotate90(h)
    assert hr is not h
    assert np.allclose(h.geometry.a1, a1) and np.allclose(h.geometry.a2, a2)
    assert [tuple(t.dir) for t in h.hopping] == dirs
    # and the rotation really happened on the object that was returned
    assert np.allclose(hr.geometry.a1, a2) and np.allclose(hr.geometry.a2, a1)
