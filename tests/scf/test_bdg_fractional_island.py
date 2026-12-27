"""A Nambu mean field at a filling between two whole numbers of states.

A 6-site island with a repulsive U, written with the Nambu degree of
freedom, so that the pairing dies out. At filling 0.3 of its 12 electron
states it has 3.6 electrons, so the doublet at the Fermi level is filled in
part. A level counted on whole states sits in the gap above that doublet and
holds 4.0 electrons.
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


@pytest.mark.parametrize("T", [0., 1e-3])
@pytest.mark.parametrize("filling", [0.3])
def test_the_island_holds_a_fractional_charge(filling, T):
    """At T>0 the Fermi level holds the fraction, and at T=0 the shell of
    levels at zero energy is filled in part"""
    scf = _island(filling, T)
    if T==0.: assert scf.shell.fired
    assert abs(superscf.get_charge_bdg(scf.dm) - 12*filling) < 1e-10
