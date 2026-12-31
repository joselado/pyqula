"""The default broadening of a Green's function follows the largest hopping.
With every energy multiplied by the same number s, the hoppings and the
energy at which it is taken, the Green's function is the one of before
divided by s, also when no broadening is given."""
import numpy as np

from pyqula import geometry, green
from pyqula.greentk.dyson import dysonLR, dysonNNN
from pyqula.greentk.kchain import green_chain, green_kchain
from pyqula.greentk.selfenergy import bloch_selfenergy


def test_a_green_function_without_delta_in_any_unit_of_energy():
    chain = geometry.chain().get_hamiltonian(has_spin=False)
    # its hopping along the chain at a transverse k is not the one of h
    triangular = geometry.triangular_lattice().get_hamiltonian(has_spin=False)
    massive = triangular.copy()
    massive.add_onsite(0.4)
    ons, t = np.array([[0.2+0j]]), np.array([[1.+0j]])
    k = [0.13, 0., 0.]
    routines = [
        lambda s: bloch_selfenergy(chain*s, energy=.3*s)[0],
        lambda s: green.supercell_selfenergy(chain*s, e=.3*s, nsuper=2)[0],
        lambda s: green.interface(triangular*s, massive*s, k=k,
                                  energy=.3*s)[4],
        lambda s: green_kchain(triangular*s, k=k, energy=.3*s),
        lambda s: green_chain(ons*s, t*s, energy=.3*s),
        lambda s: dysonNNN(ons*s, t*s, .3*t*s, energy=.3*s)[1],
        lambda s: dysonLR([ons*s, t*s, .3*t*s, .2*t*s], energy=.3*s)[1]]
    for f in routines:
        g = np.array(f(1.))
        for s in [1e-3, 1e3]: assert np.allclose(np.array(f(s))*s, g, atol=1e-8)
