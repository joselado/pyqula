# Add the root path of the pyqula library
import os ; import sys 
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")





# topological superconductivity in a chain with Rashba and a Zeeman field
import numpy as np
from pyqula import geometry
from pyqula import topology
from pyqula import phasediagram
g = geometry.chain() # create geometry of a chain
def getz2(x1,x2): 
  # calculate the Z2 invariant for a Zeeman field and a pairing
  h = g.get_hamiltonian(has_spin=True) # get the Hamiltonian, spinfull
  h.add_rashba(0.5) # add Rashba SOC
  h.add_zeeman(x1) # add Zeeman field
  h.shift_fermi(2.0) # chemical potential at the bottom of the band
  h.add_swave(x2) # add swave pairing
  try: phi = topology.berry_phase(h) # get the berry phase
  except ValueError: return 0.5 # the gap closes here, no Berry phase
  return np.abs(phi/np.pi)
# now write the Phase diagram in a file
phasediagram.diagram2d(getz2,x=np.linspace(-0.5,1.5,20,endpoint=True),y=np.linspace(-1,2.,20,endpoint=True),nite=4)

import matplotlib.pyplot as plt

d = np.genfromtxt("PHASE_DIAGRAM.OUT")
nx = len(np.unique(d[:,0])) ; ny = len(np.unique(d[:,1]))
X = d[:,0].reshape(nx,ny) ; Y = d[:,1].reshape(nx,ny) ; Z = d[:,2].reshape(nx,ny)
plt.contourf(X,Y,Z,levels=100,cmap="inferno")
plt.colorbar(label="Z2")
plt.xlabel("Zeeman field") ; plt.ylabel("Pairing")
plt.show()







