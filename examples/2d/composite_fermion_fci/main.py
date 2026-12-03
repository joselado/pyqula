# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# Fractional fillings of a Chern band by flux attachment. Each electron
# carries two flux quanta, so the composite fermions see the bands in a
# uniform field of 2n flux quanta per cell, n the electron density. When
# they fill an integer number of subbands with Chern number C, the Hall
# conductivity of the electrons is C/(1+2C), in units of e^2/h. The model is
# the honeycomb model of the two valence bands of twisted MoTe2 of Lu and
# Santos. The upper band has C=-1 and holds a fraction nu of holes, so the
# filling of the two bands is 1-nu/2.

from fractions import Fraction
from pyqula import geometry
import numpy as np
g = geometry.honeycomb_lattice() # honeycomb lattice
h = g.get_hamiltonian(has_spin=False,tij=[1.,-0.1,-0.1]) # up to third neighbors
h.add_haldane(0.2) # imaginary second-neighbor hopping 0.2*sin(2pi/3)
# hole fillings nu of the upper band, with a denominator up to 7
nus = sorted(set([Fraction(p,q) for q in range(2,8) for p in range(1,q)]))
gaps,sigmas = [],[]
for nu in nus:
    gap = h.get_composite_fermion_gap(1-nu/2,nflux=2) # gap of the composite fermions
    s = h.get_composite_fermion_hall(1-nu/2,nflux=2) # Hall conductivity, nan if gapless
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
plt.xlabel("Hole filling of the upper band $\\nu$")
plt.ylabel("Gap of the composite fermions [t]")
plt.show()
