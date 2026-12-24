# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")




from pyqula import geometry
import numpy as np

# The Fermi surface of a honeycomb lattice close to the Dirac energy. It is a
# set of small pockets around K and K', and the rest of the map is empty
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian(has_spin=False)

nk = 256 # a power of two is the best choice for the interpolation
e = 0.2 # energy, in units of the hopping

# The simplest way is to diagonalize H(k) at every point of the k-mesh
(kx1,ky1,fs1) = h.get_fermi_surface(e=e,nk=nk,write=False)

# Only the points close to the pockets are important, so the map can also be
# obtained from a part of the k-points, here about one fifth of them, and a
# tensor cross interpolation. When the contour is long, or when nk is small,
# the full k-mesh is as fast
(kx2,ky2,fs2) = h.get_fermi_surface(e=e,nk=nk,write=False,
        backend="qtci",tolerance=1e-3)

print("Largest difference between the two maps, over the largest weight: ",
        np.max(np.abs(fs1-fs2))/np.max(fs1))

import matplotlib.pyplot as plt

plt.subplot(1,2,1)
plt.title("full k-mesh")
plt.scatter(kx1,ky1,c=fs1,cmap="inferno",s=1)
plt.xlabel("kx") ; plt.ylabel("ky")
plt.subplot(1,2,2)
plt.title("interpolated")
plt.scatter(kx2,ky2,c=fs2,cmap="inferno",s=1)
plt.xlabel("kx") ; plt.ylabel("ky")
plt.tight_layout()
plt.show()
