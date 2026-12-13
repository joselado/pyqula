"""The (11) ribbon of the square lattice is periodic along its axis.

square_zigzag_ribbon never set its lattice vector, so a1 stayed at the
default length 100, the cells did not couple and the bands were flat.
"""
import numpy as np

from pyqula import geometry


def test_bands_of_the_11_ribbon_are_the_analytic_ones():
    """The (11) ribbon of npairs pairs is a stack of L=2*npairs rows, each
    row coupled to the next by two bonds, so H(k) is an open chain of L
    sites with hopping 2cos(pi k) and E_m(k) = 4cos(pi k)cos(pi m/(L+1)),
    m=1..L, with k in units of the reciprocal vector"""
    npairs = 3
    L = 2*npairs
    g = geometry.square_zigzag_ribbon(npairs)
    hk = g.get_hamiltonian(has_spin=False).get_hk_gen()
    m = np.arange(1,L+1)
    for k in (0.,0.13,0.25,0.4):
        e = np.linalg.eigvalsh(np.array(hk([k,0.,0.])))
        exact = np.sort(4.*np.cos(np.pi*k)*np.cos(np.pi*m/(L+1)))
        assert np.max(np.abs(e-exact))<1e-12
