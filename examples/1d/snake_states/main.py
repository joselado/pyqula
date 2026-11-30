# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")





# Snake states in a ribbon where the magnetic field changes sign
# The field is B(y) = B0 tanh((y-y0)/w), so it is +B0 above the line y=y0
# and -B0 below it. Far from the line there are Landau levels, the same on
# both sides. In the gap above the level n the Hall conductance is n+1 on
# one side and -(n+1) on the other, so the line y=y0 carries 2(n+1) chiral
# modes, the snake states, moving opposite to the edge states.
import numpy as np
from pyqula import geometry
g = geometry.square_ribbon(40) # square ribbon, 40 sites wide
h = g.get_hamiltonian(has_spin=False) # create the Hamiltonian
B0,y0,w = 0.03,5.,1.5 # field, position of the reversal, its width
h.add_peierls(lambda r: B0*np.tanh((r[1]-y0)/w)) # non-uniform field
(k,e,y) = h.get_bands(operator="yposition") # bands and position of states

import matplotlib.pyplot as plt

plt.scatter(k,e,c=y,cmap="coolwarm",s=4,vmin=-20,vmax=20)
plt.colorbar(label="Position across the ribbon")
plt.ylim([-4.,-3.])
plt.xlabel("k-path") ; plt.ylabel("Energy")
plt.show()
