"""The Rashba coupling i c z.(r x sigma) sits on every first-neighbor bond,
whichever hoppings the Hamiltonian has. The oracle is the Bloch sum over the
bonds, written by hand."""
import numpy as np
import pytest

from pyqula import geometry

SX = np.array([[0., 1.], [1., 0.]])
SY = np.array([[0., -1j], [1j, 0.]])


def rashba_bloch(g, c, k):
    """sum_R i c (x sy - y sx) exp(2 pi i k.R) over the bonds of length 1"""
    n = len(g.r)
    m = np.zeros((2*n, 2*n), dtype=complex)
    cells = np.array(np.meshgrid(*[range(-2, 3) if i < g.dimensionality
        else [0] for i in range(3)])).reshape(3, -1).T
    for R in cells:
        for i in range(n):
            for j in range(n):
                d = g.r[j] + R@np.array([g.a1, g.a2, g.a3]) - g.r[i]
                if abs(d@d - 1.) > 1e-3: continue
                m[2*i:2*i+2, 2*j:2*j+2] += 1j*c*(d[0]*SY - d[1]*SX)*np.exp(
                        2j*np.pi*(k@R))
    return m


@pytest.mark.parametrize("lattice", ["square_lattice", "cubic_lattice"])
def test_rashba_without_a_first_neighbor_hopping(lattice):
    """With hoppings to the second neighbors only, no matrix towards the
    neighboring cells is stored, and the coupling creates it"""
    g = getattr(geometry, lattice)()
    k = np.array([0.1, 0.23, 0.37])*(np.arange(3) < g.dimensionality)
    h = g.get_hamiltonian(tij=[0., 1.])
    h.add_zeeman([0.1, 0.2, 0.3])
    h0 = h.copy()
    h.add_rashba(0.3)
    m = np.array(h.get_hk_gen()(k)) - np.array(h0.get_hk_gen()(k))
    assert np.max(np.abs(m - rashba_bloch(g, 0.3, k))) < 1e-12
