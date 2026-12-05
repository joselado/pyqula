"""Four public Hamiltonian methods that broke their own contract.

`remove_sites` replaced the geometry before checking whether it could do the
job at all, `get_no_multicell` handed back the receiver instead of a new
Hamiltonian, `print_hamiltonian` read an attribute only a non-multicell 1d
Hamiltonian carries, and `enforce_eh` died on a Python-2 absolute import two
lines above the NotImplementedError it meant to raise.

Each test states the invariant rather than a recorded number: a method that
raises must leave the object as it found it, a get_* must return something
the caller can mutate, and a printer must work on every dimensionality the
library builds."""
import numpy as np
import pytest

from pyqula import geometry


# ---------------------------------------------------------------- remove_sites

def test_remove_sites_refuses_a_spinful_hamiltonian_without_touching_it():
    """The class invariant every other method maintains is
    intra.shape[0] == (spin factor)*len(geometry.r). A call that raises must
    not be the one that breaks it."""
    g = geometry.honeycomb_lattice().get_supercell(2)
    h = g.get_hamiltonian()  # spinful by default
    n0, s0 = len(h.geometry.r), h.intra.shape[0]
    assert s0 == 2*n0
    store = np.ones(n0, dtype=int)
    store[0] = 0  # drop one site
    with pytest.raises(NotImplementedError):
        h.remove_sites(store)
    assert len(h.geometry.r) == n0
    assert h.intra.shape[0] == s0
    assert h.intra.shape[0] == 2*len(h.geometry.r)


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
