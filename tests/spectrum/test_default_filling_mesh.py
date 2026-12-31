"""The Fermi level of a metal with the default k-mesh, against the integral
over the Brillouin zone. The states are counted one by one, so a mesh of 10
points per direction moved it by 0.06 to 0.2 of the hopping."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from pyqula import geometry


def _chain_filling(mu):
    """Filling of the chain -2cos(k) up to mu"""
    return np.arccos(np.clip(-mu/2.,-1.,1.))/np.pi


def _square_filling(mu):
    """Filling of the square lattice, a chain for each ky"""
    kink = [np.arccos(np.clip(-(mu+s)/2.,-1.,1.)) for s in (2.,-2.)]
    return quad(lambda k: _chain_filling(mu+2.*np.cos(k)),0.,np.pi,
            points=kink)[0]/np.pi


@pytest.mark.parametrize("lattice,exact",[
    (geometry.chain,_chain_filling),
    (geometry.square_lattice,_square_filling)])
def test_default_fermi_level_and_filling(lattice,exact):
    # the hopping of the package is +1, which gives the same filling
    ef = brentq(lambda mu: exact(mu)-0.13,-3.99,0.)
    h = lattice().get_hamiltonian(has_spin=False)
    assert abs(h.get_fermi4filling(0.13)-ef) < 0.02
    h.add_onsite(-ef)
    assert abs(h.get_filling()-0.13) < 3e-3


def test_a_level_at_the_fermi_energy_is_half_full():
    """The square lattice has a line of states at zero energy when it is half
    filled. Each of them is half full, so the filling is one half and not what
    the rounding of these energies gives, and twice it is the occupation."""
    h = geometry.square_lattice().get_hamiltonian()
    assert abs(h.get_filling(nk=6)-0.5) < 1e-12
    assert abs(h.get_vev(nk=6)[0]-2*h.get_filling(nk=6)) < 1e-9
