# routines to compute static charge-charge correlators
from numba import jit
from .. import algebra
import numpy as np


def chargechi(h,i=0,j=0):
    """Compute the charge correlator for a Hamiltonian"""
    if h.has_eh: 
        raise NotImplementedError("the static charge correlator is not "
                "implemented for Hamiltonians with the electron-hole (Nambu) "
                "degree of freedom")
    if not h.has_spin:
        return single_chargechi(h,i=i,j=j)
    else:
        up = single_chargechi(h,i=2*i,j=2*j) 
        dn = single_chargechi(h,i=2*i+1,j=2*j+1) 
        ud = single_chargechi(h,i=2*i+1,j=2*j) 
        du = single_chargechi(h,i=2*i,j=2*j+1) 
        return up + dn + ud + du # return both contributions



def szchi(h,i=0,j=0):
    """Compute the Sz-Sz correlator for a Hamiltonian"""
    if h.has_eh:
        raise NotImplementedError("the static Sz correlator is not "
                "implemented for Hamiltonians with the electron-hole (Nambu) "
                "degree of freedom")
    # a spinless Hamiltonian returned the charge correlator here, with no
    # factor 1/4 and no error, while sxchi and sychi refused it
    from ..check import require_spin
    require_spin(h,"the static Sz correlator")
    up = single_chargechi(h,i=2*i,j=2*j)
    dn = single_chargechi(h,i=2*i+1,j=2*j+1)
    ud = single_chargechi(h,i=2*i,j=2*j+1)
    du = single_chargechi(h,i=2*i+1,j=2*j)
    return (up + dn - ud -du)/4. # return both contributions


def sxchi(H,**kwargs):
    """Compute magnetic response in the x axis"""
    from .. import rotate_spin
    vector = [0.,1.,0.] # rotation vector
    H = H.copy() # make a copy
    phi = 1.0/2.
    rotate_spin.hamiltonian_spin_rotation(H,vector=vector,angle=phi)
    return szchi(H,**kwargs)




def sychi(H,**kwargs):
    """Compute magnetic response in the y axis"""
    from .. import rotate_spin
    vector = [1.,0.,0.] # rotation vector
    H = H.copy() # make a copy
    phi = 1.0/2.
    rotate_spin.hamiltonian_spin_rotation(H,vector=vector,angle=phi)
    return szchi(H,**kwargs)





def single_chargechi(h,i=0,j=0,temp=1e-7):
    """Compute charge response function for a single orbital"""
    if h.dimensionality!=0:
        raise ValueError("the static charge response is only implemented for "
                "0d Hamiltonians")
    from ..check import require_hermitian
    require_hermitian(h,"the static charge response")
    hk = h.get_hk_gen() # get generator
    m = hk(0) # get Hamiltonian
    esh,ws = algebra.eigh(m) # diagonalize
    ws = np.transpose(ws) # transpose wavefunctions
    if i<0: # sanity check
        raise ValueError("the site index i must not be negative")
    if j<0: # sanity check
        raise ValueError("the site index j must not be negative")
    return elementchi(ws,esh,ws,esh,i,j,temp)



@jit(nopython=True,cache=True)
def elementchi(ws1,es1,ws2,es2,ii,jj,T):
    """Compute the response function"""
    out = 0j # initialize
    n = len(ws1) # number of wavefunctions
    for i in range(n): # first loop over states
      # (1 - tanh(E/2T))/2 is Fermi-Dirac at T; without the half in the
      # argument it is Fermi-Dirac at T/2, the same discrepancy
      # chiAB_full_matrix_jit carried. chitk/chijax._occupations is the
      # reference form.
      oi = (1. - np.tanh(es1[i]/(2.*T)))/2. # first occupation
      for j in range(n): # second loop over states
          oj = (1. - np.tanh(es2[j]/(2.*T)))/2. # second occupation
          fac = np.conjugate(ws1[i][ii])*ws2[j][ii] # add the factor
          fac *= ws1[i][jj]*np.conjugate(ws2[j][jj]) # add the factor
          # probably this should be written better
          fac *= oi*(1.- oj) # occupation factor
#          fac *= abs(oi - oj)/2. # occupation factor
          out = out + fac
    return out



