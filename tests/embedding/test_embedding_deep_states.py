"""The density matrix of an embedding has to count every occupied state,
also the ones far below the Fermi energy.

get_dm integrates the Green's function on a contour that starts at emin.
It started at a fixed emin=-10, so a band wider than 20 or a deep impurity
level lost every state below -10 without a warning. The start of the
contour now comes from a lower bound of the spectrum of the embedded
system. The oracle shares nothing with the contour: a long finite chain
with the same impurity in its center, diagonalized exactly."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import embedding

T = 6.0 # hopping, so the band goes from -12 to 12
V = -15.0 # impurity, with a bound state at -sqrt(V^2 + 4 T^2) = -19.2


def _embedding():
    h = geometry.chain().get_hamiltonian(has_spin=False, tij=[T])
    hm = h.copy()
    hm.add_onsite(V)
    return embedding.Embedding(h, m=hm)


def _finite_chain_occupation(n):
    """occupation of the impurity site, in the center of an open chain of
    n sites, with every state below zero filled"""
    m = np.diag(-T*np.ones(n-1), 1)
    m = m + m.T
    m[n//2, n//2] = V
    e, v = np.linalg.eigh(m)
    return np.sum(np.abs(v[n//2, e < 0.])**2)


def test_states_below_minus_ten_are_in_the_density_matrix():
    """with emin=-10 the occupation was 0.098 instead of 0.890, the bound
    state at -19.2 and the band below -10 were left out. The finite chain
    converges as 1/n, so the reference is the extrapolation from 401 and
    801 sites, good to about 1e-6"""
    exact = 2*_finite_chain_occupation(801) - _finite_chain_occupation(401)
    dm = _embedding().get_density_matrix()
    assert abs(dm[0, 0].real - exact) < 2e-5


def test_an_explicit_emin_above_the_spectrum_is_refused():
    """an explicit emin that cuts the spectrum gives a wrong number"""
    with pytest.raises(ValueError, match="emin"):
        _embedding().get_density_matrix(emin=-10.)


def test_a_vacancy_ends_the_chain():
    """A site at 1e6 is empty and cuts the chain in two, so the next site has
    the density of the end of a semi-infinite chain, the integral of
    sqrt(4-E^2)/(2 pi) up to mu. The empty level far above the Fermi energy
    does not move the start of the contour, whose number of energies would
    grow with it"""
    mu = 0.6
    h = geometry.bichain().get_hamiltonian(has_spin=False)
    h.shift_fermi(-mu)
    m = np.array(h.intra)
    m[0, 0] += 1e6
    eb = embedding.Embedding(h, m=m)
    n = 0.5 + (mu*np.sqrt(4.-mu**2)/2. + 2.*np.arcsin(mu/2.))/(2.*np.pi)
    dm = eb.get_density_matrix()
    assert np.max(np.abs(np.diag(dm) - [0., n])) < 1e-5
    from pyqula.embeddingtk.embedded import contour_start
    assert contour_start(eb) > -20.
