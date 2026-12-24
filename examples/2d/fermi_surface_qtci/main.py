# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")




from pyqula import geometry
import numpy as np

# The Fermi surface of a doped honeycomb lattice with a random onsite energy
# in a 3x3 supercell, so that the bands of the 18 orbitals are folded
g = geometry.honeycomb_lattice()
g = g.get_supercell(3)
h = g.get_hamiltonian(has_spin=False)
h.add_onsite(np.random.uniform(-0.5,0.5,len(g.r)))

nk = 128 # a power of two, which is what the interpolation needs

# The simplest way is to diagonalize H(k) at every point of the k-mesh
(kx1,ky1,fs1) = h.get_fermi_surface(nk=nk,delta=0.1,write=False)

# The weight is concentrated on the contour and smooth along it, so the map
# can also be obtained from a part of the k-points and an interpolation.
# It needs here about half of this mesh, and a fifth of the one
# with nk=256. For a cell of a few orbitals the full k-mesh is faster
(kx2,ky2,fs2) = h.get_fermi_surface(nk=nk,delta=0.1,write=False,
        backend="qtci",tolerance=1e-3)

print("Largest difference between the two maps, over the largest weight: ",
        np.max(np.abs(fs1-fs2))/np.max(fs1))

import matplotlib.pyplot as plt

plt.subplot(1,2,1)
plt.title("full k-mesh")
plt.scatter(kx1,ky1,c=fs1,cmap="inferno")
plt.xlabel("kx") ; plt.ylabel("ky")
plt.subplot(1,2,2)
plt.title("interpolated")
plt.scatter(kx2,ky2,c=fs2,cmap="inferno")
plt.xlabel("kx") ; plt.ylabel("ky")
plt.tight_layout()
plt.show()
