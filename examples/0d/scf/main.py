# Add the root path of the pyqula library
import os ; import sys 
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")





from pyqula import islands
from pyqula import interactions
import numpy as np
g = islands.get_geometry(name="honeycomb",n=8,
        nedges=3,rot=np.pi/3,clean=False) # get an island
h = g.get_hamiltonian() # get the Hamiltonian
# Hubbard mean field, from a ferromagnetic initial guess
hmf = h.get_mean_field_hamiltonian(U=1.0,filling=0.5,mf="ferro")
hmf.get_bands() # bands of the interacting island







