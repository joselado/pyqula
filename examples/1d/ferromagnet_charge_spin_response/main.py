# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# Longitudinal spin response and charge response of a ferromagnetic metal,
# the Hubbard chain away from half filling.
# The mean field of U has a Hartree term and an exchange term, and a small
# field changes both. So the charge and the spin are dressed together, four
# operators per site. In a magnet away from half filling a Zeeman field
# along the magnetization also changes the density, so Sz mixes with the
# charge. The U and the temperature are those of the mean-field calculation.
# We compare the two responses with a calculation in a small field.

import numpy as np
from pyqula import geometry

def get_state(potential=0.,zeeman=0.,filling=None):
    """Mean-field state of the chain in a potential and a Zeeman field"""
    g = geometry.chain()
    h = g.get_hamiltonian(has_spin=True)
    h.add_onsite(1.0 + potential) # away from half filling
    h.add_zeeman([0.,0.,zeeman]) # zeeman*sigma_z, so zeeman*2*Sz
    if filling is not None: # keep the number of electrons fixed
        return h.get_mean_field_hamiltonian(U=4.0,mf="ferro",nk=40,T=0.1,
                                        filling=filling,tol=1e-10,mix=0.5)
    # fermi=0. keeps the chemical potential fixed, and so does the response
    return h.get_mean_field_hamiltonian(U=4.0,mf="ferro",nk=40,T=0.1,
                                        fermi=0.,tol=1e-10,mix=0.5)

def get_n_sz(h):
    """Density and Sz of the state"""
    up = h.get_vev("up",nk=40)[0] # electrons with spin up
    dn = h.get_vev("dn",nk=40)[0] # electrons with spin down
    return np.array([up+dn,(up-dn)/2.])

h = get_state()
print("Density and Sz",get_n_sz(h))

# static responses at q=0
(es,chis) = h.get_spinchi_full(q=[0.,0.,0.],energies=[0.],nk=40,delta=1e-9)
(es,chin) = h.get_densitychi_RPA(q=[0.,0.,0.],energies=[0.],nk=40,delta=1e-9)
print("Longitudinal spin response zz",chis[0][2,2].real)
print("Charge response nn",chin[0][0,0].real)

# the same from the change of the state in a small field
dv = 1e-4
dn = (get_n_sz(get_state(potential=dv)) - get_n_sz(get_state(potential=-dv)))/(2*dv)
dz = (get_n_sz(get_state(zeeman=dv/2.)) - get_n_sz(get_state(zeeman=-dv/2.)))/(2*dv)
print("d Sz / d field",dz[1])
print("d n / d potential",dn[0])

# The same state from a calculation that keeps the filling fixed. Now a
# uniform field cannot change the number of electrons, the chemical
# potential moves instead, and the response at q=0 is another one. At a
# finite q the response is the one of the fixed chemical potential.
filling = get_n_sz(h)[0]/2. # the filling of the state above
hf = get_state(filling=filling)
(es,chis) = hf.get_spinchi_full(q=[0.,0.,0.],energies=[0.],nk=40,delta=1e-9)
dz = (get_n_sz(get_state(zeeman=dv/2.,filling=filling))
        - get_n_sz(get_state(zeeman=-dv/2.,filling=filling)))/(2*dv)
print("Fixed filling: zz at q=0",chis[0][2,2].real)
print("Fixed filling: d Sz / d field",dz[1])
(es,chis) = hf.get_spinchi_full(q=[1./40,0.,0.],energies=[0.],nk=40,delta=1e-9)
print("Fixed filling: zz at q=1/40",chis[0][2,2].real)
