# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")


from pyqula import geometry
from pyqula import supercell
from pyqula import latticegas
import numpy as np

g = geometry.triangular_lattice() # generate the geometry
g = supercell.turn_orthorhombic(g) # make a orthorombic cell
g = g.get_supercell(6)

lg = latticegas.LatticeGas(g,filling=0.0)
lg.den[:] = 0. # start from an empty lattice
lg.add_interaction(Jij=[1.,0.,0.]) # first-neighbor repulsion only

# scan the chemical potential mu. In the grand-canonical ensemble the number
# of particles is not fixed, so the filling grows with mu. The repulsion stops
# it at 1/3 for 0<mu<6, where no particle has an occupied first neighbor
mus = np.linspace(-3.,3.,15)
fillings = []
for mu in mus:
    lg.mu[:] = -mu # onsite energy of a particle, minus the chemical potential
    lg.optimize_grand_canonical(temp=0.5,ntries=2e4)
    fillings.append(lg.den.mean())

# structure factor of the last configuration, the one of the largest mu. It has
# a peak at a finite q, the K point, so the particles are ordered: they
# occupy one of the three sublattices of the triangular lattice
qpath,sq = lg.get_structure_factor(nq=40)

import matplotlib.pyplot as plt

plt.subplot(1,2,1)
plt.plot(mus,fillings,marker="o")
plt.xlabel("Chemical potential")
plt.ylabel("Filling")

plt.subplot(1,2,2)
sc = plt.scatter(qpath[:,0],qpath[:,1],c=sq,cmap="inferno",s=30)
plt.colorbar(sc,location="bottom")
plt.xlabel("$q_x$")
plt.ylabel("$q_y$")
plt.axis("equal")

plt.tight_layout()
plt.show()
