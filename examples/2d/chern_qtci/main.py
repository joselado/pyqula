# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")




from pyqula import geometry

# Valley Chern number of a honeycomb lattice with a small sublattice
# imbalance m. The gap at the two valleys is 2m, and the Berry curvature is
# a sharp peak at each valley, with opposite sign and a width
# proportional to m
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian(has_spin=False)
h.add_sublattice_imbalance(0.02)

# A uniform k-mesh has to resolve the peaks. These meshes are too coarse,
# and the number still changes with nk
for nk in [32,64,128]:
    c = h.get_chern(operator="valley",nk=nk)
    print("k-mesh,        nk =",nk,"valley Chern number =",c)

# Tensor cross interpolation gives the sum over the mesh of 512 x 512
# k-points from about one tenth of them, most of them close to the valleys
c = h.get_chern(operator="valley",nk=512,integration="qtci")
print("interpolation, nk = 512 valley Chern number =",c)
