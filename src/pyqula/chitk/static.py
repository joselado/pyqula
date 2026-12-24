# routines to compute static charge-charge correlators
from .. import algebra
from ..check import require_spin, require_hermitian, require_index
import numpy as np


def chargechi(h,i=0,j=0):
    """Correlator <n_i n_j> - <n_i><n_j> of the occupations of the sites i
    and j, at equal times"""
    # the electrons, then the holes, which count the charge backwards
    if h.has_eh: weights = [1.,1.,-1.,-1.]
    elif h.has_spin: weights = [1.,1.]
    else: weights = [1.]
    return site_correlator(h,i,j,weights)


def szchi(h,i=0,j=0):
    """Correlator <Sz_i Sz_j> - <Sz_i><Sz_j> of the spin Sz = sigma_z/2 of
    the sites i and j, at equal times"""
    require_spin(h,"the static Sz correlator")
    weights = [.5,-.5] # the hole pair rotates as the electron pair
    if h.has_eh: weights = weights + weights
    return site_correlator(h,i,j,weights)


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





def site_correlator(h,i,j,weights,temp=1e-7):
    """Correlator <A_i A_j> - <A_i><A_j> at equal times in the
    grand-canonical state of a 0d Hamiltonian, for the one-body operator
    A_i that is diagonal on the components of the site i, with one entry
    of weights per component. By Wick's theorem it is the sum over pairs
    of states

      sum_nm f_n (1-f_m) <n|A_i|m> <m|A_j|n>

    With Nambu, A_i is 1/2 Psi^dag A_i Psi in the spinor Psi of the
    electrons and holes, so weights has the hole entries too. The normal
    and the anomalous contraction then give the same sum over the
    Bogoliubov-de Gennes states, and the two of them with the (1/2)^2 are
    the 1/2 in front of it"""
    if h.dimensionality!=0:
        raise ValueError("the static charge response is only implemented for "
                "0d Hamiltonians")
    require_hermitian(h,"the static charge response")
    es,ws = algebra.eigh(h.get_hk_gen()(0)) # the states are the columns
    ws = np.asarray(ws)
    nw = len(weights) # components per site
    for name,ii in [("i",i),("j",j)]:
        require_index(ii,ws.shape[0]//nw,"sites",name=name)
    def elements(ii): # <n|A_ii|m>
        w = ws[nw*ii:nw*(ii+1),:]
        return np.conjugate(w).T@(np.array(weights)[:,None]*w)
    # (1 - tanh(E/2T))/2 is Fermi-Dirac at T, and 1-f is that of -E
    f = (1. - np.tanh(es/(2.*temp)))/2.
    out = complex(np.sum(np.outer(f,1.-f)*elements(i)*elements(j).T))
    if h.has_eh: out = out/2.
    return out
