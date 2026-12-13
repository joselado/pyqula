# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# Charge response of an s-wave superconductor, the attractive Hubbard chain.
# The mean field has a Hartree term and a pairing, and a small potential
# changes both. So the charge is dressed together with the spin and with
# the real and the imaginary part of the pairing, six operators per site.
# The U and the temperature are those of the mean-field calculation.
# With this the charge is conserved: at q=0 the response vanishes at any
# finite frequency, and at small q there is a mode with an energy linear
# in q, the phase mode of the superconductor.

import numpy as np
from pyqula import geometry
g = geometry.chain()
h = g.get_hamiltonian(has_spin=True)
h.add_onsite(0.4) # away from half filling
h.setup_nambu_spinor() # Nambu basis
# fermi=0. keeps the chemical potential fixed, as the response does
h = h.get_mean_field_hamiltonian(U=-2.0,mf="swave",nk=100,T=0.02,
                                 fermi=0.,tol=1e-8)
print("Gap of the superconductor",h.get_gap())

# static response at q=0, the compressibility dn/dmu, and the same at a
# finite frequency, where the conserved charge cannot respond
(es,chi) = h.get_densitychi_RPA(q=[0.,0.,0.],energies=[0.,0.3],nk=100,
                                delta=1e-3)
print("Static charge response at q=0",chi[0][0,0].real)
print("Charge response at q=0, w=0.3",abs(chi[1][0,0]))

# the phase mode: the peak of Im chi at small q moves linearly with q
es = np.linspace(0.,0.6,61) # frequencies below the gap
qs = [0.01,0.02,0.04] # momentum transfers, in units of 2 pi/a
import matplotlib.pyplot as plt
for q in qs:
    (es,chi) = h.get_densitychi_RPA(q=[q,0.,0.],energies=es,nk=100,
                                    delta=5e-3)
    c = chi[:,0,0].imag
    print("q =",q,"phase mode at w =",es[np.argmax(c)])
    plt.plot(es,c,label="q = "+str(q))
plt.xlabel("frequency [t]")
plt.ylabel("Im $\\chi_{nn}(q,\\omega)$")
plt.legend()
plt.show()
