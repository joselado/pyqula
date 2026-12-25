import numpy as np
import style
from pyqula import geometry
from pyqula.symmetrytk import pointgroup

theta = pointgroup.time_reversal_operation()

def quartic(mass,nk,**kwargs): # quartic spread of the two occupied bands
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_kane_mele(-0.06*2/np.sqrt(3)) # spin-orbit coupling
    h.add_onsite([mass,-mass]) # sublattice imbalance
    hwan = h.get_wannier_hamiltonian(bands=[0,1],nk=nk,functional="quartic",**kwargs)
    return hwan.wannier_quartic_spread

symmetric = dict(symmetries=[theta],symmetric_functions=True)
broken = np.array([[1.,0.],[1.,0.],[0.,1.],[0.,-1.]])/np.sqrt(2.) # spin +x on A, -x on B

nks = np.array([6,9,12,15,18])
z2 = [quartic(0.1,nk,**symmetric) for nk in nks]
free = [quartic(0.1,nk,trial_vectors=broken) for nk in nks]
trivial = [quartic(0.5,nk,**symmetric) for nk in nks]
print(np.round(z2,2),np.round(free,2),np.round(trivial,2))

def draw(ax, c):
    ax.plot(nks**2, z2, "o-", color=c.orange, label="topological, Kramers pair")
    ax.plot(nks**2, free, "s-", color=c.blue, label="topological, no symmetry")
    ax.plot(nks**2, trivial, "^-", color=c.green, label="trivial, Kramers pair")
    ax.set_xlabel("number of k-points")
    ax.set_ylabel("quartic spread $Q_4$")
    ax.legend(loc="upper left")

style.save(draw, "wannier_quartic")
