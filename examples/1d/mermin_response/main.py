# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# Density response of the half-filled chain at q=pi, the nesting vector.
# With the Lorentzian broadening the static value depends on delta, and a
# k-mesh with nk a multiple of 4 has pairs of states exactly at the Fermi
# level, which change it again. Mermin's form treats delta as a relaxation
# rate toward a local equilibrium with the same density on every site, so
# its static value is the exact one for any delta and any nk.

import numpy as np
from pyqula import geometry
h = geometry.chain().get_hamiltonian()
es = np.linspace(0.,1.,41) # frequencies

import matplotlib.pyplot as plt
for nk in [200,201]: # through the nesting points, and not
    for b,ls in [("lorentzian","--"),("mermin","-")]:
        (es,chi) = h.get_chi(q=[0.5,0.,0.],energies=es,nk=nk,delta=0.1,
                             T=0.1,broadening=b)
        plt.plot(es,np.real(chi),ls,label=b+", nk="+str(nk))
plt.xlabel("frequency [t]")
plt.ylabel("Re $\\chi(q=\\pi,\\omega)$")
plt.legend()
plt.show()
