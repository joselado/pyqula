# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# A large ultracell from the harmonics of the modulation. The unit cell is the
# moire cell of examples/2d/ultracell: a 4x4 cell of the triangular lattice
# with a moire potential, 16 orbitals. The slow modulation is an onsite
# potential V(r) = 0.05 [cos(2 pi x1/n) + cos(2 pi x2/n)], with x1 and x2 the
# coordinates along the lattice vectors of the moire cell. We give V as a
# function of the position, and the ultracell keeps only its Fourier
# components over the cells, here four of them. So the supercell is never
# built, and the matrix of the ultracell couples each momentum only to the
# four momenta that differ by one wavevector of V.
#
# First we check that this gives the same matrix as the supercell with V
# added to it, on a small ultracell. Then we take a large one, 45x45 moire
# cells, 32400 orbitals, and compute the unfolded spectral function with the
# kernel polynomial method, and the local density of states at one energy
# from the 400 states nearest to it. The states left out still add the tails
# of their Lorentzians, about 2 delta/(pi D) of the result if the kept states
# cover the energies within D of the energy: here D is about 0.02 t, and the
# result is within 3 percent of the one with every state.

import numpy as np
from pyqula import geometry, potentials
g = geometry.triangular_lattice().get_supercell(4) # a 4x4 cell of the triangular lattice
h = g.get_hamiltonian(has_spin=False) # 16 orbitals per cell
h.add_onsite(potentials.commensurate_potential(g,n=3,minmax=[0,2])) # moire potential
B = np.linalg.inv(np.array([g.a1,g.a2,g.a3]).T) # B@r are the coordinates along a1, a2

def modulation(n): # slow modulation with one period over n moire cells
    def V(r):
        x1,x2 = 2*np.pi*(B@r)[0:2]/n
        return 0.05*(np.cos(x1) + np.cos(x2))
    return V

# the same ultracell built in two ways, on 9x9 moire cells
n = 9
hs = h.get_supercell([n,n]) # the supercell, with the modulation added to it
hs.add_onsite(modulation(n))
u1 = h.get_ultracell(hs,emax=-1.7) # projection of the supercell
u2 = h.get_ultracell([n,n],onsite=modulation(n),emax=-1.7) # harmonics only
kS = [0.13,0.29,0.] # a Bloch momentum of the ultracell
m1,m2 = u1.get_hk_gen()(kS),u2.get_hk_gen()(kS)
print("states kept",m1.shape[0],"largest difference",np.max(np.abs(m1-m2)))
print("harmonics kept",u2.modulation.nharmonics)

# a large ultracell, from the harmonics only
n = 45
u = h.get_ultracell([n,n],onsite=modulation(n),emax=-1.7)
energies = np.linspace(-2.25,-1.75,201)
(k,e,a) = u.get_kdos_bands(energies=energies,delta=0.005,nk=120,mode="KPM")
(x,y,d) = u.get_ldos(e=-1.9,delta=0.001,nk=1,num_bands=400)

import matplotlib.pyplot as plt
nk,ne = len(np.unique(k)),len(energies)
plt.subplot(1,2,1)
plt.pcolormesh(k.reshape(nk,ne),e.reshape(nk,ne),a.reshape(nk,ne),shading="auto")
plt.xlabel("momentum along the k-path") ; plt.ylabel("energy [t]")
plt.subplot(1,2,2)
plt.scatter(x,y,c=d,s=1) ; plt.axis("equal")
plt.xlabel("x") ; plt.ylabel("y") ; plt.title("LDOS at E=-1.9t")
plt.show()
