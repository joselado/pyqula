# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

import numpy as np
from pyqula import geometry
from pyqula.symmetrytk import pointgroup

# Wannier functions that obey the symmetries exactly, for the two occupied
# bands of the Kane-Mele model. In a topological insulator there are no
# localized Wannier functions that form a time-reversal (Kramers) pair. We see
# this in the quartic spread Q4: with time reversal imposed it grows with the
# k-mesh in the topological phase, and it converges in the trivial one.

def kane_mele(mass):
    """Honeycomb lattice with spin-orbit coupling and a sublattice imbalance.
    With mass=0.1 it is a Z2 topological insulator, with mass=0.5 it is trivial"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_kane_mele(-0.06*2/np.sqrt(3))
    h.add_onsite([mass,-mass])
    return h

theta = pointgroup.time_reversal_operation()
bands = [0,1] # the two occupied bands

# First question: which positions do the bands allow? We take the point group
# C3v about the center of a hexagon, together with time reversal
angle = 2*np.pi/3
C3 = np.array([[np.cos(angle),-np.sin(angle),0.],
               [np.sin(angle),np.cos(angle),0.],[0.,0.,1.]])
for (name,mass) in [("trivial",0.5),("topological",0.1)]:
    h = kane_mele(mass)
    r = h.geometry.r
    hexagon = r[0] - np.array([1.,0.,0.]) # center of a hexagon
    group = [pointgroup.SymmetryOperation(C3,center=hexagon,name="C3"),
             pointgroup.SymmetryOperation(np.diag([1.,-1.,1.]),center=hexagon,name="My"),
             theta]
    for (site,position) in [("site A",r[0]),("site B",r[1]),("hexagon",hexagon)]:
        try:
            h.get_wannier_hamiltonian(bands=bands,nk=12,symmetries=group,
                    symmetric_functions=True,target_centres=[position])
            print(name,"phase, Kramers pair at the",site,": allowed")
        except ValueError:
            print(name,"phase, Kramers pair at the",site,": not allowed")

# Second question: are the allowed functions localized? Now only time reversal
# is imposed, which allows a Kramers pair in both phases. The start is the same
# for every mass, the default one: the orbitals where the bands have most weight.
# A growing Q4 from one start is not a proof of the topology, since another start
# (trial_vectors=) can end in another minimum. The proof is the Z2 invariant,
# topology.z2_invariant(h)
# Without time reversal the start has to break it: spin along x on site A
# and along -x on site B
broken = np.array([[1.,0.],[1.,0.],[0.,1.],[0.,-1.]])/np.sqrt(2.)
symmetric = dict(symmetries=[theta],symmetric_functions=True)
cases = [("topological, Kramers pair",0.1,symmetric),
         ("topological, no symmetry",0.1,dict(trial_vectors=broken)),
         ("trivial, Kramers pair",0.5,symmetric)]
nks = [6,9,12,15]
Q4 = dict() # quartic spread of each case
for (label,mass,kwargs) in cases:
    h = kane_mele(mass)
    Q4[label] = [h.get_wannier_hamiltonian(bands=bands,nk=nk,functional="quartic",
                    **kwargs).wannier_quartic_spread for nk in nks]
    print(label,", Q4 =",np.round(Q4[label],2))

import matplotlib.pyplot as plt
for label in Q4: plt.plot(np.array(nks)**2,Q4[label],marker="o",label=label)
plt.xlabel("number of k-points")
plt.ylabel("quartic spread $Q_4$")
plt.legend()
plt.show()
