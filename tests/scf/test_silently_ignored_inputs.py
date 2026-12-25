"""Inputs that used to be accepted in silence and return a plausible but
wrong answer, instead of being refused."""
import numpy as np
import pytest

from pyqula import geometry


def test_superconducting_guess_needs_the_nambu_degree_of_freedom():
    """mf="swave" on a Hamiltonian without the electron-hole degree of
    freedom produced an identically zero guess, so the SCF returned a
    normal-state Hamiltonian with zero gap and no warning."""
    h = geometry.chain().get_hamiltonian()
    with pytest.raises(ValueError):
        h.get_mean_field_hamiltonian(U=-2.0, filling=0.5, mf="swave", nk=8)
    hb = geometry.chain().get_hamiltonian()
    hb.setup_nambu_spinor()
    h2 = hb.get_mean_field_hamiltonian(U=-2.0, filling=0.5, mf="swave", nk=8)
    assert h2 is not None and h2.get_gap() > 1e-3


@pytest.mark.parametrize("filling", [-0.3])
def test_filling_outside_the_unit_interval_is_refused(filling):
    """filling is the fraction of occupied states, so it lives in [0,1]. A
    negative one used to wrap around through negative indexing and give the
    Fermi energy of filling 1+f."""
    h = geometry.chain().get_hamiltonian()
    with pytest.raises(ValueError):
        h.get_fermi4filling(filling, nk=8)


def test_negative_broadening_is_refused():
    """A negative delta enters the Lorentzian as d/(d^2+de^2) and returns a
    negative density of states."""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    with pytest.raises(ValueError):
        h.get_dos(delta=-0.1, nk=4)
    with pytest.raises(ValueError):
        h.get_ldos(delta=-0.1, nk=4)


def test_interaction_with_more_orbitals_than_sites_is_refused():
    """V1 is built per site, so with two orbitals on one site it would act
    on the first one alone, and the total energy of the two-orbital Chern
    model at half filling would be -0.61 instead of the 0.49 of the same
    H(k) with one site per orbital"""
    from pyqula.multihopping import MultiHopping
    t = np.array([[0.6, -0.5j], [-0.5j, -0.4]])
    onsite = np.diag([-0.7, 1.3]).astype(complex)
    for spin in (False, True):
        h = geometry.square_lattice().get_hamiltonian(has_spin=False,
                is_multicell=True)
        h.set_multihopping(MultiHopping({(0, 0, 0): onsite,
                (1, 0, 0): t, (-1, 0, 0): t.conj().T}))
        if spin: h.turn_spinful()
        for integration in ("ed", "kpm"):
            with pytest.raises(ValueError):
                h.get_mean_field_hamiltonian(V1=1., filling=0.5, nk=4,
                        integration=integration)
    with pytest.raises(ValueError):
        h.get_mean_field_hamiltonian(U=2., filling=0.5, nk=4)
    with pytest.raises(ValueError):
        h.get_mean_field_hamiltonian(J1=1., filling=0.5, nk=4)
    with pytest.raises(ValueError):
        h.get_exchange_mean_field_hamiltonian(J1z=1., filling=0.5, nk=4)
