# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# Momentum-resolved spectral function of a finite graphene flake.
# A flake has no Brillouin zone, but we can project its states on the
# Bloch states of the lattice it was cut from, plane waves on its sites,
# A(k,w) = sum_a <k,a| delta(w-H) |k,a>. A smooth envelope on the plane
# waves removes the contribution of the edges.

import numpy as np
from pyqula import geometry
from pyqula import islands
g0 = geometry.honeycomb_lattice() # primitive geometry, the lattice of the flake
g = islands.get_geometry(name="honeycomb",n=20,nedges=6) # hexagonal flake
h = g.get_hamiltonian() # Hamiltonian of the flake
kpath = g.get_unfolded_kpath(g0=g0,nk=150) # k-path of the primitive cell
R = np.max(np.linalg.norm(g.r,axis=1)) # radius of the flake
w = lambda r: np.exp(-np.sum(r**2)/(R/2)**2) # smooth envelope
op = h.get_operator("unfold",g0=g0,envelope=w) # Bloch states of the primitive cell
(k,e,d) = h.get_kdos_bands(operator=op,mode="KPM",delta=5e-2,
        kpath=kpath) # unfolded weight, with the KPM

import matplotlib.pyplot as plt
plt.scatter(k,e,c=d,cmap="inferno")
plt.xlabel("momentum along the k-path") ; plt.ylabel("energy [t]")
plt.show()
