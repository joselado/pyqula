# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# Conductance of a disordered ribbon against the length of the disordered
# region. The scattering region is a supercell of L unit cells of the
# leads, and the leads are the unit cell itself, so the cost grows
# linearly with L. In a long enough region the typical conductance decays
# as exp(-L/xi), with xi the localization length.

from pyqula import geometry
from pyqula import heterostructures
import numpy as np
import matplotlib.pyplot as plt

g = geometry.honeycomb_armchair_ribbon(4) # the unit cell of the leads
h = g.get_hamiltonian() # the leads, a clean ribbon
W = 0.5 # strength of the disorder

def conductance(L): # conductance of a disordered region of L cells
    hc = h.get_supercell(L) # the scattering region, L cells of the lead
    hc.add_onsite(lambda r: W*(np.random.random()-0.5)) # Anderson disorder
    HT = heterostructures.build(h,h,central=[hc]) # the leads are the unit cell
    return HT.didv(energy=0.3) # conductance at E=0.3

Ls = [10,20,40,80,160,320,640] # lengths of the disordered region
Gs = np.array([[conductance(L) for i in range(10)] for L in Ls]) # 10 realizations
Gmean = np.mean(Gs,axis=1) # mean conductance
Gtyp = np.exp(np.mean(np.log(Gs),axis=1)) # typical conductance

plt.plot(Ls,Gmean,marker="o",label="mean G")
plt.plot(Ls,Gtyp,marker="o",label="typical G")
plt.yscale("log")
plt.xlabel("Length L (unit cells)")
plt.ylabel("Conductance (e^2/h)")
plt.legend()
plt.show()
