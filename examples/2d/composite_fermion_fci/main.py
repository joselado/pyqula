# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# Fractional fillings of a Chern band by flux attachment. Each electron
# carries two flux quanta, so the composite fermions see the band in a
# uniform field of 2n flux quanta per cell, n the density. When they fill an
# integer number of subbands with Chern number C, the Hall conductivity of
# the electrons is C/(1+2C), in units of e^2/h. The model is the honeycomb
# model of twisted MoTe2 of Lu and Santos, whose lower band has C=1.

from fractions import Fraction
from pyqula import geometry
import numpy as np
g = geometry.honeycomb_lattice() # honeycomb lattice
h = g.get_hamiltonian(has_spin=False,tij=[1.,-0.1,-0.1]) # up to third neighbors
h.add_haldane(0.2*np.sin(2*np.pi/3)) # imaginary part of the second-neighbor hopping
# fillings nu of the lower band, with a denominator up to 7
nus = sorted(set([Fraction(p,q) for q in range(2,8) for p in range(1,q)]))
gaps,sigmas = [],[]
for nu in nus:
    gap = h.get_composite_fermion_gap(nu/2,nflux=2) # gap of the composite fermions
    s = h.get_composite_fermion_hall(nu/2,nflux=2) # Hall conductivity, nan if gapless
    gaps.append(gap) ; sigmas.append(s)
    print("nu =",nu,"  gap =",round(gap,4),"  sigma_xy =",
          "gapless" if np.isnan(s) else Fraction(s).limit_denominator(100))
np.savetxt("CF_GAP.OUT",np.array([[float(nu) for nu in nus],gaps,sigmas]).T)

import matplotlib.pyplot as plt
x = [float(nu) for nu in nus]
plt.bar(x,np.maximum(gaps,0.),width=0.01) # a negative gap means overlapping bands
for (xi,gi,si) in zip(x,gaps,sigmas):
    if np.isfinite(si):
        plt.text(xi,gi,str(Fraction(si).limit_denominator(100)),ha="center",va="bottom")
plt.xlabel("Filling of the lower band $\\nu$")
plt.ylabel("Gap of the composite fermions [t]")
plt.show()
