# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# Dynamical charge response of a long disordered chain from a Chebyshev
# expansion. The supercell of 2000 sites is taken at the Gamma point, and
# the momentum q of the chain enters through the density operator
# rho_q = sum_j exp(i q x_j) n_j. Without disorder all the weight of
# Im chi is in one sharp line near the top of the electron-hole continuum,
# at w = 1.2t for q = 0.1 of the Brillouin zone. With Anderson disorder the
# momentum is not conserved, and the line becomes lower and wider.
import numpy as np
import scipy.sparse as sp
from pyqula import geometry

N = 2000 # number of sites
g = geometry.chain().get_supercell(N)
q = 2*np.pi*0.1 # momentum transfer
rhoq = sp.diags(np.exp(1j*q*g.r[:,0])) # density at q
ws = np.linspace(0.,3.,121) # frequencies
chis = []
for W in [0.,1.]: # strength of the disorder
    np.random.seed(1)
    h = g.get_hamiltonian(has_spin=False,is_sparse=True)
    h.add_onsite(lambda r: W*(np.random.random()-0.5)) # Anderson disorder
    (ws,chi) = h.get_kpm_chi(energies=ws,A=rhoq,B=rhoq.conj(),delta=0.05,
                             ntries=4)
    chis.append(chi/N) # per site

import matplotlib.pyplot as plt
for (W,chi) in zip([0.,1.],chis):
    plt.plot(ws,chi.imag,label="Im $\\chi$, W="+str(W))
    plt.plot(ws,chi.real,linestyle="--",label="Re $\\chi$, W="+str(W))
plt.xlabel("$\\omega$") ; plt.legend() ; plt.show()
