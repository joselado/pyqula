"""set_filling at a filling between two whole numbers of states.

The Fermi level goes on the level that holds the fraction and h keeps
the filling, so the readouts fill that level in part: on the 12 states of
a small island set_filling(0.3) then get_filling() gives 0.3, where it
used to give the rounded 4/12. A whole count keeps the cut of before, bit
for bit.
"""
import numpy as np
import pytest

from pyqula import geometry


@pytest.mark.parametrize("filling", [0.3123])
def test_a_metal_keeps_a_fractional_filling(filling):
    """A spinful square lattice on a 10x10 mesh, 200 states, at a count
    between two whole numbers"""
    h = geometry.square_lattice().get_hamiltonian()
    h.add_exchange([0., 0., 0.3])
    h.set_filling(filling, nk=10)
    assert abs(h.get_filling(nk=10) - filling) < 1e-12


@pytest.mark.parametrize("t", [2700.])
def test_the_partly_filled_level_has_no_energy_unit(t):
    """The occupations do not depend on the unit of energy: with the
    hopping in eV or in meV the filling read back, the charge of the
    density matrix and the moment are the same"""
    def readouts(t):
        h = geometry.triangular_lattice().get_hamiltonian(tij=[t])
        h.add_zeeman([0., 0., 0.5*t])
        h.set_filling(0.31, nk=12)
        return [h.get_filling(nk=12), h.get_vev(nk=12)[0]/2.,
                h.get_magnetization(nk=12)[0, 2]]
    out = readouts(t)
    assert np.allclose(out[:2], 0.31, atol=1e-10)
    assert np.allclose(out, readouts(1.), atol=1e-10)


def test_the_partly_filled_level_of_a_narrow_band_far_from_zero():
    """The shift of a narrow band by a large onsite energy leaves the
    rounding of that energy, 1e-14, and the level is still found"""
    h = geometry.chain().get_hamiltonian(tij=[1e-3])
    h.add_onsite(37.7)
    h.set_filling(0.35, nk=10)
    assert abs(h.get_filling(nk=10) - 0.35) < 1e-10
    assert abs(h.get_vev(nk=10)[0]/2. - 0.35) < 1e-10


def test_a_supercell_holds_the_charge_of_its_unit_cell():
    """The supercell of n cells on the mesh nk/n has the Bloch states of
    the unit cell on nk, so it holds the same charge per site in the partly
    filled level: 3 states below zero and 2 at zero of 10 hold 3.5
    electrons at filling 0.35"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    h.set_filling(0.35, nk=10)
    hs = h.get_supercell(2)
    assert abs(np.sum(hs.get_vev(nk=5))/2. - 0.35) < 1e-10
    assert abs(hs.get_filling(nk=5) - 0.35) < 1e-10


def test_extra_electrons_of_a_nambu_hamiltonian_without_pairing():
    """extrae counts electrons, so with the Nambu degree of freedom and no
    pairing the Fermi level is the one of the normal state"""
    onsites = []
    for nambu in [False, True]:
        h = geometry.chain().get_hamiltonian()
        if nambu: h.turn_nambu()
        h.set_filling(0.3, nk=40, extrae=0.5) # 0.3 + 0.5/2 = 0.55
        assert abs(h.get_filling(nk=40) - 0.55) < 1e-10
        onsites.append(np.real(h.intra[0, 0]))
    assert abs(onsites[0] - onsites[1]) < 1e-10


@pytest.mark.parametrize("nambu", [False, True])
def test_the_filling_is_the_one_at_the_temperature_given(nambu):
    """With T= the Fermi-Dirac count at T gives the filling, here 6.6
    electrons in the 20 states of the mesh"""
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(0.4)
    if nambu: h.turn_nambu()
    h.set_filling(0.33, nk=10, T=0.5)
    h.remove_nambu()
    es = np.linalg.eigvalsh([h.get_hk_gen()(k)
        for k in h.geometry.get_kmesh(nk=10)])
    assert abs(np.mean(1./(1. + np.exp(es/0.5))) - 0.33) < 1e-9
