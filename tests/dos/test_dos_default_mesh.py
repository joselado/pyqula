"""The DOS of a k-mesh is a smooth curve when only nk, only delta or none
of them is given: the broadening is the one that the mesh resolves, which
follows the velocity of the electrons and not only the number of points."""
import numpy as np
import pytest

from pyqula import geometry


@pytest.mark.parametrize("kw", [dict(), dict(delta=0.02), dict(nk=60)])
def test_the_dos_of_a_chain_is_the_exact_one(kw):
    """-Im G/pi with G = 1/sqrt(z^2-4) and z = E + i delta, the infinite
    chain, for the unit cell and for a cell of three sites"""
    es = np.linspace(-1.5, 1.5, 40)
    for n in (1, 3):
        h = geometry.chain(n).get_hamiltonian(has_spin=False)
        d = h.get_dos(energies=es, write=False, **kw)[1]/n
        delta = kw.get("delta", 0.05)
        if "nk" in kw: # the default width, from the tail far from the band
            far = h.get_dos(energies=[100.], write=False, **kw)[1][0]/n
            delta = far*np.pi*(100.**2 - 2.)
        z = es + 1j*delta
        exact = -np.imag(1./(np.sqrt(z - 2.)*np.sqrt(z + 2.)))/np.pi
        assert np.max(np.abs(d/exact - 1.)) < 0.04


def test_the_default_dos_in_two_dimensions_is_converged():
    """The triangular lattice, whose electrons are faster than the ones of
    the square and honeycomb lattices at the same hopping: a denser mesh
    gives the same curve"""
    h = geometry.triangular_lattice().get_hamiltonian(has_spin=False)
    es = np.linspace(-3., 3., 100)
    d = h.get_dos(energies=es, write=False)[1]
    ref = h.get_dos(energies=es, delta=0.05, nk=400, write=False)[1]
    assert np.max(np.abs(d - ref)) < 0.02*np.max(ref)
