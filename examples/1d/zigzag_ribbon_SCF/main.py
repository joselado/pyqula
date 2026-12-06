# Add the root path of the pyqula library
import os ; import sys 
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")





# zigzag ribbon
from pyqula import geometry
from pyqula import scftypes
g = geometry.honeycomb_zigzag_ribbon(10) # create geometry of a zigzag ribbon
h = g.get_hamiltonian() # create hamiltonian of the system
h = h.get_mean_field_hamiltonian(U=1.0,nk=100,mf="antiferro") # get the Hamiltonian
# the antiferromagnetic guess gives the ground state, with opposite moments
# at the two edges; a random guess converges to it too, but slowly
#h.get_bands(operator="sz") # calculate band structure
(k,e,c) = h.get_bands(operator="sz")

import matplotlib.pyplot as plt

plt.scatter(k,e,c=c,cmap="rainbow")
plt.colorbar(label="sz")
plt.xlabel("k-path") ; plt.ylabel("Energy")
plt.show()







