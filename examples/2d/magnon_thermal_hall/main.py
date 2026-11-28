# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# Thermal Hall conductivity of magnons.
#
# A temperature gradient gives a transverse heat current when the magnon
# bands have a Berry curvature Omega_n(k). With k_B = hbar = 1, per layer,
#   kappa_xy = -T sum_n int d^2k/(2 pi)^2 c_2(rho(E_n(k))) Omega_n(k) ,
#   c_2(rho) = int_0^rho ln^2(1+1/t) dt ,
# with rho the Bose function. For bosons with terms that create two magnons
# the curvature is the one of the metric diag(1,-1).
#
# First, local moments: the Kitaev model on the honeycomb lattice, spin 1/2,
# in a field h=3 along the cubic [111] axis, perpendicular to the plane.
# The two magnon bands have C=-1 and C=+1. kappa_xy/T vanishes at low T, and
# again at high T, since the Chern numbers add up to zero.
#
# Second, the magnons of time-dependent Hartree-Fock of a Hubbard
# ferromagnet. A magnon is an electron-hole pair, put at the center of the
# pair. At large U this kappa_xy approaches the one of the spin waves of
# the local moments of the same electrons.

import numpy as np
from pyqula import geometry, spinwaves

g = geometry.honeycomb_lattice()
s3 = np.sqrt(3.)
bonds = [np.array([1.,0.,0.]),np.array([-.5,s3/2,0.]),np.array([-.5,-s3/2,0.])]
axes = [] # the cubic axes x, y, z, with [111] along -z
for angle in [-90.,30.,150.]:
    p = np.array([np.cos(np.radians(angle)),np.sin(np.radians(angle)),0.])
    axes.append(np.sqrt(2./3.)*p-np.array([0.,0.,1.])/s3)
K = 1.0 # Kitaev coupling
def J(r1,r2): # the exchange tensor of a pair
    d = r2-r1
    for b,e in zip(bonds,axes):
        if np.linalg.norm(d-b)<1e-6 or np.linalg.norm(d+b)<1e-6:
            return 2*K*np.outer(e,e) # 2K S^g S^g on a g bond
    return 0.
sm = spinwaves.SpinModel(g)
sm.spins = 0.5*np.ones(2) # spin 1/2
sm.add_exchange(J,rcut=1.1)
sm.add_field([0.,0.,-3.0]) # h = 3 along [111]
print("Kitaev model, C =",[sm.get_magnon_chern(bands=[n]) for n in (0,1)])
Ts = np.linspace(0.05,5.,30)
kxy = sm.get_magnon_thermal_hall(T=Ts,nq=24,method="derivative")
np.savetxt("KAPPA_SPINWAVES.OUT",np.array([Ts,kxy/Ts]).T)
for T,k in zip(Ts[::5],kxy[::5]): print("   T =",np.round(T,3),"kappa/T =",k/T)

# the magnons of a Hubbard ferromagnet
h = g.get_hamiltonian(tij=[1.0,0.3]) # first and second neighbor hopping
h.add_kane_mele(0.15) # spin-orbit coupling, conserves Sz
h.add_zeeman([0.,0.,3.0]) # a field, so that the magnon has a gap
nk = 6 # the mean field and the magnons share this mesh
hmf = h.get_mean_field_hamiltonian(U=8.0,filling=0.5,mf="ferro",nk=nk)
T = [1.0,3.0,6.0]
r = hmf.get_magnon_thermal_hall(T=T,bands=[0,1],nq=12,nk=nk,full_output=True)
print("Hubbard ferromagnet, C =",np.round(r.chern,6))
print("   kappa/T =",r.kappa_T)

import matplotlib.pyplot as plt
plt.plot(Ts,kxy/Ts)
plt.xlabel("T")
plt.ylabel("kappa_xy / T")
plt.show()
