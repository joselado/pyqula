"""A Nambu mean field at a filling between two whole numbers of states.

A 6-site island with a repulsive U, written with the Nambu degree of
freedom, so that the pairing dies out. At filling 0.3 of its 12 electron
states, 3.6 electrons, the rounded Fermi level of the normal state used to
sit in the gap above the doublet that holds the fraction, out of reach of
the shell of the paired state, and the loop held 4.0 electrons. The level
is now clamped to within 20 T of that doublet, so the shell fills it to
the requested charge, at any temperature of the loop.
"""
import numpy as np
import pytest

from pyqula import islands
from pyqula.scftk import superscf
from pyqula.scftk.densitydensity import Vinteraction


def _island(filling, T):
    g = islands.get_geometry(name="honeycomb", n=1.2, nedges=3)
    h = g.get_hamiltonian()
    v = np.array([0.3, -0.5, 0.8]); v = v/np.sqrt(v.dot(v))
    h.add_exchange(1e-2*v)
    mf = h.copy(); mf.add_exchange(0.5*v)
    h.setup_nambu_spinor(); mf.setup_nambu_spinor()
    return Vinteraction(h, U=3.0, filling=filling, mf=mf, nk=1, tol=1e-9,
            T=T, load_mf=False, write=False, verbose=0, maxiter=2000)


@pytest.mark.parametrize("T", [1e-7, 1e-3, 1e-2])
@pytest.mark.parametrize("filling", [0.3, 0.28])
def test_the_island_holds_a_fractional_charge(filling, T):
    """Only the charge and the fill of the shell are asserted: whether
    this loop ends on the state of the normal-state loop is not known"""
    scf = _island(filling, T)
    assert scf.shell.fired
    assert abs(superscf.get_charge_bdg(scf.dm) - 12*filling) < 1e-10


@pytest.mark.parametrize("T", [1e-7, 1e-3])
def test_a_whole_count_is_held_as_before(T):
    """At 1/3, 4 electrons in a gapped state, nothing is clamped"""
    scf = _island(1./3., T)
    assert abs(superscf.get_charge_bdg(scf.dm) - 4.) < 1e-10
