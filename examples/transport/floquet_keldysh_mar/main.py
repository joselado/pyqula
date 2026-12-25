# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")


import matplotlib.pyplot as plt
import numpy as np

from pyqula import geometry
from pyqula import heterostructures

g = geometry.chain() # create the geometry
h = g.get_hamiltonian() # create the Hamiltonian
h1 = h.copy() # left superconducting lead
h2 = h.copy() # right superconducting lead
delta = 0.1 # superconducting gap, in units of the hopping
h1.add_swave(delta)
h2.add_swave(delta)

vs = np.linspace(0.02,1.5,40)*delta # bias voltages
for c in [0.1,0.5,1.0]: # loop over the hopping of the junction
    T = 4*c**2/(1+c**2)**2 # transparency of the junction in the normal state
    HT = heterostructures.build(h1,h2) # junction between the two superconductors
    HT.set_coupling(c) # multiply the hopping of the junction by c
    Is = HT.get_iv_curve(vs) # multiple-Andreev-reflection dc current, in units of e t/h

    plt.plot(vs/delta,Is/delta,label="T=%.2f"%T)

plt.xlabel("Voltage [$\\Delta/e$]")
plt.ylabel("$I_{dc}$ [$e\\Delta/h$]")
plt.legend()
plt.show()
