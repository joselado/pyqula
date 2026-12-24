"""h.set_filling() with one filling per site.

A per-site array used to go down the lattice-averaged route, which adds
the array to a float and raised TypeError, and even with average=False the
range guard converted the whole array with float() and raised as well. The
per-site solver it should reach already existed. Each filling keeps the
scalar convention, the fraction of the states of that site that are
occupied, so the occupancy per site is filling*2 when spinful."""
import numpy as np
import pytest
from pyqula import geometry


def _island(has_spin):
    g = geometry.chain().supercell(4)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=has_spin)
    if has_spin: h.add_exchange([0.3, 0.5, 0.2])
    return h


@pytest.mark.parametrize("has_spin", [True])
def test_island_reaches_every_site_filling(has_spin):
    h = _island(has_spin)
    f = np.array([0.3, 0.6, 0.45, 0.7])
    h.set_filling(f)
    nper = 2 if has_spin else 1
    # the solver works with the same broadening, so compare with it
    occ = h.get_vev(delta=1e-2)/nper
    assert np.max(np.abs(occ - f)) < 1e-4


@pytest.mark.parametrize("name,f,nk", [("chain", [0.3], 30),
    ("honeycomb_lattice", [0.2, 0.9], 10)])
def test_the_filling_is_reached_from_a_gap_of_the_mesh(name, f, nk):
    """With the Fermi level between two levels of the k-mesh the occupations
    do not respond to a small onsite energy, and the search still has to
    reach the fillings"""
    h = getattr(geometry, name)().get_hamiltonian()
    h.set_filling(f, nk=nk)
    assert np.max(np.abs(h.get_vev(delta=1e-2, nk=nk)/2. - f)) < 1e-5


def test_one_site_takes_the_temperature_of_the_hamiltonian():
    """With one site per cell the onsite energy is minus the Fermi level of
    the filling, at the temperature of the Hamiltonian in both routes"""
    onsites = []
    for filling in [0.7, [0.7]]:
        h = geometry.chain().get_hamiltonian()
        h.temperature = 0.3
        h.set_filling(filling, nk=20)
        onsites.append(np.real(h.intra[0, 0]))
    assert abs(onsites[0] - onsites[1]) < 1e-8


def test_the_fillings_do_not_depend_on_the_unit_of_energy():
    """The onsite energies of a Hamiltonian in small units are the scaled
    ones, and the ground state read by hand has the fillings asked for. The
    second-neighbor hopping breaks the particle-hole symmetry"""
    f, nk, s = np.array([0.3, 0.6]), 12, 1e-3
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False,
                                                     tij=[1., 0.2])
    hs = s*h
    h.set_filling(f, nk=nk)
    hs.set_filling(f, nk=nk)
    assert np.max(np.abs(hs.intra/s - h.intra)) < 1e-5
    occ, hk = np.zeros(2), hs.get_hk_gen()
    for i in range(30):
        for j in range(30):
            e, w = np.linalg.eigh(np.array(hk([i/30., j/30., 0.])))
            occ += np.abs(w)**2@(e < 0.)/900.
    assert np.max(np.abs(occ - f)) < 0.01
