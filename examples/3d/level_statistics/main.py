# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# Level statistics of a disordered cubic lattice. In a metal the levels
# repel each other, and in an Anderson insulator they do not. The ratio
# between consecutive spacings, min(s1,s2)/max(s1,s2), is on average 0.53 in
# the first case and 0.39 in the second one. It needs many levels in the
# middle of the band

import numpy as np
from pyqula import geometry

np.random.seed(0)
L = 14 # sites per direction
h0 = geometry.cubic_lattice().get_hamiltonian(has_spin=False,is_sparse=True)
h0 = h0.get_supercell(L) # clean system

def get_ratio(W,k=300):
    """Mean ratio of consecutive spacings of the k levels closest to zero,
    with onsite energies between -W/2 and W/2"""
    h = h0.copy()
    w = W*(np.random.random(len(h.geometry.r))-0.5) # disorder
    h.add_onsite(w)
    # solver="dacp" is much faster than the default one for hundreds of levels
    (ks,es) = h.get_bands(kpath=[[0.,0.,0.]],num_bands=k,solver="dacp")
    s = np.diff(np.sort(es)) # spacings between levels
    return np.mean(np.minimum(s[1:],s[:-1])/np.maximum(s[1:],s[:-1]))

Ws = np.linspace(6.,40.,8) # strength of the disorder
rs = [get_ratio(W) for W in Ws]
for (W,r) in zip(Ws,rs): print("Disorder",np.round(W,1),"ratio",np.round(r,3))

import matplotlib.pyplot as plt
plt.plot(Ws,rs,marker="o")
plt.axhline(0.53,linestyle="--",c="black") # metal
plt.axhline(0.386,linestyle=":",c="black") # Anderson insulator
plt.xlabel("Disorder strength W")
plt.ylabel("Mean ratio of spacings")
plt.show()
