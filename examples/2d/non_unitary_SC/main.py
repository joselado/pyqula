# Add the root path of the pyqula library
import os ; import sys 
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")





# zigzag ribbon
import numpy as np
from pyqula import geometry
from pyqula import scftypes
from pyqula import meanfield
import os
import glob
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian() # create hamiltonian of the system
ds = []
Us = np.linspace(0.0,10.0,10)
h.add_swave(0.0)
for name in glob.glob("*.pkl"): os.remove(name)
U = 2.0
# SC and CDW guess
mf = 10*(meanfield.guess(h,"swave") + meanfield.guess(h,"CDW")) 
scf = meanfield.Vinteraction(h,nk=10,mix=0.5,U=-U,mf=mf,filling=0.45,
        verbose=1,
        V1=0.25, # first neighbor repulsion
#        constraints=["no_charge"] # this forces the system to ignore CDW
#        constraints=["no_SC"] # this forces the system to ignore SC
        )
hscf = scf.hamiltonian
(k,e,c) = hscf.get_bands(operator="electron",nk=4000)

import matplotlib.pyplot as plt

plt.scatter(k,e,c=c,cmap="bwr")
plt.colorbar(label="electron")
plt.xlabel("k-path")
plt.ylabel("Energy")
plt.show()
print("CDW order",np.abs(hscf.extract("CDW")))
print("SC order",np.abs(hscf.extract("swave")))
print("Gap",np.abs(hscf.get_gap()))







