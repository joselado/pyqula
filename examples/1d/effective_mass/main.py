# Add the root path of the pyqula library
import os ; import sys 
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")



import numpy as np
from pyqula import geometry
g = geometry.chain()
h = g.get_hamiltonian(has_spin=False) # create hamiltonian of the system
#h.add_rashba(1.)
#h.add_exchange([0.,0.,1.])
# the operator "mass" is the inverse mass, the curvature d^2E/dk^2 of the band.
# It is positive at the bottom of the band, and negative at the top
(k,e,c) = h.get_bands(operator="mass")

import matplotlib.pyplot as plt

plt.scatter(k,e,c=c,cmap="rainbow")
plt.colorbar(label="Inverse mass $d^2E/dk^2$")
plt.xlabel("k-path") ; plt.ylabel("Energy")
plt.show()



