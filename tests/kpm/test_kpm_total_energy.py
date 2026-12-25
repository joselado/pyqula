import numpy as np
import pytest
from scipy.sparse import csc_matrix

from pyqula import kpm


@pytest.mark.parametrize("e0,exact", [(-0.5, -0.5*4)])
def test_kpm_total_energy_is_the_sum_of_the_occupied_levels(e0, exact):
    """kpm.total_energy is the sum of the eigenvalues below zero, the
    chemical potential, as the diagonalization path of
    spectrum.total_energy. On four states at e0 every normalized vector
    gives the same Chebyshev moments, so the random trace is exact: four
    states at -0.5 give -2.

    It used to integrate E rho(E) over E > 0, the empty states, with rho
    the density per state, so it gave 0 for this matrix"""
    m = csc_matrix(e0*np.identity(4, dtype=np.complex128))
    e = kpm.total_energy(m, scale=2., npol=200, ne=2000, ntries=2)
    assert abs(e-exact) < 1e-3


def test_kpm_total_energy_sums_the_levels_below_the_fermi_level():
    """With use_kpm=True spectrum.total_energy sums the states below
    fermi, as the diagonalization path does. A one-orbital chain on two
    k-points shifted by 3.5 has the levels 1.5 and 5.5. Every H(k) is a
    single level, so the random trace is exact, and both levels are more
    than 1.5 from zero and from the Fermi level 3.5, many widths of the
    kernel. Below 3.5 there is one level, so the
    energy per k-point is 0.75, while below zero there is none.

    The KPM path used to ignore fermi and always gave the energy at zero"""
    from pyqula import geometry
    h = geometry.chain().get_hamiltonian(has_spin=False)
    h.add_onsite(3.5)
    e_ed = h.get_total_energy(nk=2, fermi=3.5)
    assert abs(e_ed - 0.75) < 1e-10
    e_kpm = h.get_total_energy(nk=2, fermi=3.5, use_kpm=True)
    assert abs(e_kpm - e_ed) < 0.02


@pytest.mark.parametrize("unit", [0.01, 1., 12.])
def test_kpm_total_energy_in_every_unit_of_energy(unit):
    """The energy is linear in H, whatever the hopping is in units of
    energy. Each k-point of the one-orbital chain is a single level, so the
    random trace is exact and the energy is the one of the
    diagonalization. A honeycomb cell with the same random vectors gives
    the same energy in units of the hopping"""
    from pyqula import geometry
    h = geometry.chain().get_hamiltonian(has_spin=False, tij=[unit])
    e = h.get_total_energy(nk=12)/unit
    assert e < -0.6
    assert abs(h.get_total_energy(nk=12, use_kpm=True)/unit - e) < 0.01
    def energy(t):
        h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False,
                tij=[t])
        h.add_sublattice_imbalance(0.5*t)
        np.random.seed(1)
        return h.get_total_energy(nk=4, use_kpm=True)/t
    assert abs(energy(unit) - energy(1.)) < 1e-8


def test_kpm_total_energy_of_a_shifted_spectrum():
    """A shift c of the levels and of the Fermi energy adds c times the
    number of occupied states. With the same random vectors the added energy
    is exactly linear in c, with a slope that is the stochastic count of the
    occupied states"""
    from pyqula import geometry
    def energy(c, **kwargs):
        h = geometry.honeycomb_lattice().get_supercell(2)
        h = h.get_hamiltonian(has_spin=False)
        h.add_onsite(c)
        np.random.seed(1)
        return h.get_total_energy(nk=4, fermi=c-0.3, **kwargs)
    e0 = energy(0., use_kpm=True)
    (n5, n20) = [(energy(c, use_kpm=True)-e0)/c for c in (5., 20.)]
    assert abs(n5 - n20) < 1e-8
    n = (energy(20.)-energy(0.))/20. # by diagonalization
    assert abs(n20 - n) < 0.05*n
