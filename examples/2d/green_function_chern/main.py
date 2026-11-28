# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# Chern number from the Green's function G^-1(z,k) = z - H(k) - Sigma(z,k),
# in two ways:
#  1) the topological Hamiltonian: at an energy E in a gap, the eigenvectors
#     of G^-1(E,k) with a positive eigenvalue are the occupied states, and
#     their Chern number is an integer on every k-mesh;
#  2) the winding of G^-1 over a window of energies from below every pole
#     and zero of G up to E, which converges to the same integer as the
#     mesh grows.
# A zero of G, a pole of the self-energy, counts with the opposite sign of
# a band.

import numpy as np
from pyqula import geometry, multilayers
from pyqula.topologytk import greenwinding

# The Haldane model with one bath level per site, at eb, coupled with V
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian(has_spin=False)
h.add_haldane(0.2) # Chern insulator, C=1
h.add_onsite(0.05)
eb, V = 0.1, 0.6
def sigma(z,k): return V**2/(z-eb)*np.identity(2) # self-energy of the bath
ginv, dginv = greenwinding.hamiltonian_ginv(h,selfenergy=sigma)
print("Haldane model with a bath level")
for E in [-0.675,0.098,0.825]: # energies in the gaps of G
    C = greenwinding.topological_hamiltonian_chern(ginv,E,batched=True)
    W = greenwinding.window_chern(ginv,[-3.6,E],batched=True,nq=12)
    print("E =",E,"| topological Hamiltonian",np.round(C,6),
          "| winding",np.round(W,6))

# One layer of a bilayer: the other layer is a self-energy, whose bands are
# zeros of the Green's function of the first layer. The window gives the
# Chern number of the bands of the bilayer below E minus the Chern number of
# the bands of the other layer below E, here 2 - 1 = 1.
gb = multilayers.bilayer_geometry(g,mvl=[0.,0.],dz=3.0) # AA stacking
hb = gb.get_hamiltonian(has_spin=False,
        tij=multilayers.multilayer_hopping(dz=3.0,ti=0.5))
hb.add_haldane(0.2)
hb.add_onsite(lambda r: -0.4 if r[2]>0 else 0.05) # shift the upper layer
layer = [i for (i,r) in enumerate(hb.geometry.r) if r[2]<0] # lower layer
ginv, dginv = greenwinding.projected_ginv(hb,layer)
E = -0.175 # a gap of the bilayer and of the upper layer
C = greenwinding.topological_hamiltonian_chern(ginv,E,batched=True)
r = greenwinding.window_chern(ginv,[-4.3,E],batched=True,nq=12,
        dginv_dz=dginv,full_output=True)
print("One layer of a bilayer")
print("E =",E,"| topological Hamiltonian",np.round(C,6),
      "| winding",np.round(r.chern,6),
      "| poles minus zeros",np.round(r.count.mean(),6))
