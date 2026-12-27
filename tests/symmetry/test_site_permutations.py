"""The permutations of the sites that commute with the Hamiltonian
(symmetrytk.localsymmetry) do not depend on the unit of energy"""
import numpy as np

from pyqula import specialhamiltonian
from pyqula.symmetrytk.localsymmetry import all_permutations


def test_exchange_of_the_layers_in_any_unit():
    """AA stacked graphene is symmetric under the exchange of its layers, and
    under no permutation when the energy of every site is different. At a
    hopping of 1e-4, 0.1 meV in eV, the search returned matrices that do not
    commute with it"""
    h = specialhamiltonian.multilayer_graphene(l=[0, 0], ti=.3)
    r = h.geometry.r
    swap = [[float(np.linalg.norm(a[:2] - b[:2]) < 1e-6 and a[2]*b[2] < 0.)
             for a in r] for b in r]
    h1 = h.copy()
    h1.add_onsite(lambda r: .5*r[2] + .3*(r[0] > 0))
    for unit in (1., 1e-4):
        np.random.seed(1)
        Us = all_permutations(unit*h, n=3)
        assert len(Us) == 1 and np.allclose(Us[0], swap)
        assert all_permutations(unit*h1, n=3) == []
