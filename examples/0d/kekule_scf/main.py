# Add the root path of the pyqula library
import os ; import sys 
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")





import numpy as np
from pyqula import geometry
from pyqula import groundstate
g = geometry.honeycomb_lattice()
g = g.supercell(3)
g.dimensionality = 0
h = g.get_hamiltonian(has_spin=False) # create hamiltonian of the system
filling = 0.5

from pyqula.scftk import densitydensity
#scf = scftypes.selfconsistency(h,nk=nk,filling=filling,g=g,mode="V")
scf = densitydensity.Vinteraction(h,V1=2.0,V2=1.0,filling=filling)
h = scf.hamiltonian # get the Hamiltonian
(k,e) = h.get_bands() # calculate band structure
groundstate.hopping(h) # write the hoppings of the mean field, they show the Kekule pattern

import matplotlib.pyplot as plt
plt.scatter(k,e)
plt.xlabel("k-path")
plt.ylabel("Energy")
plt.show()







