# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")





# Landau levels of graphene in a periodic supercell
# The flux through the supercell is an integer number nphi of flux quanta.
# Each Landau level holds 2*nphi states, nphi for each valley, and the
# energy of the level n grows as sqrt(n*nphi), as for a Dirac equation.
import numpy as np
from pyqula import geometry
g = geometry.honeycomb_lattice().get_supercell(10) # 200 sites
nphis,es = [],[]
for nphi in range(0,6): # flux quanta through the supercell, low flux
    h = g.get_hamiltonian(has_spin=False) # create the Hamiltonian
    h.add_periodic_peierls(nphi) # add the magnetic field
    e = np.linalg.eigvalsh(h.get_hk_gen()([0.1,0.2,0.])) # one k-point
    nphis += [nphi]*len(e) ; es += list(e)
    print(nphi,"states at zero energy:",np.sum(np.abs(e)<1e-3))

import matplotlib.pyplot as plt

plt.scatter(nphis,es,s=4)
plt.ylim([-1.5,1.5])
plt.xlabel("Flux quanta through the supercell") ; plt.ylabel("Energy")
plt.show()
