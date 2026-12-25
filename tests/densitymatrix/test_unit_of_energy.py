"""The occupied states of a Hamiltonian do not depend on its unit of energy,
so neither does the density matrix read with the default options."""
import numpy as np
import pytest

from pyqula import densitymatrix, geometry


@pytest.mark.parametrize("unit", [1., 1e-6])
def test_the_occupations_of_a_gapped_chain(unit):
    """The dimerized cell with a sublattice imbalance m has the levels
    +-E(k), E^2 = m^2 + |f(k)|^2, and at zero temperature the occupations
    1/2 -+ <m/(2E)>, summed over the same k-points"""
    m, nk = 0.05, 20
    h = geometry.bichain().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(m)
    k = np.array(h.geometry.get_kmesh(nk=nk))[:, 0]
    d = 0.5*np.mean(m/np.sqrt(m**2 + 4*np.cos(np.pi*k)**2))
    n = np.sort((unit*h).get_vev(nk=nk))
    assert np.max(np.abs(n - [0.5-d, 0.5+d])) < 1e-6


@pytest.mark.parametrize("unit", [1., 1e-3])
def test_the_kpm_elements_of_an_open_chain(unit):
    """The elements of the half-filled open chain from its sine states"""
    n = 12
    g = geometry.chain().get_supercell(n)
    g.dimensionality = 0
    h = unit*g.get_hamiltonian(has_spin=False)
    pairs = [(0, 0), (0, 1), (3, 4), (2, 7)]
    x, q = np.arange(1, n+1), np.pi*np.arange(1, n+1)/(n+1)
    psi = np.sqrt(2/(n+1))*np.sin(np.outer(x, q))
    occ = psi[:, 2*np.cos(q) < 0.]
    ref = [(occ@occ.T)[i, j] for (i, j) in pairs]
    out = densitymatrix.restricted_dm(h, pairs=pairs, mode="KPM")
    assert np.max(np.abs(out - ref)) < 1e-3
