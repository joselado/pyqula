import numpy as np
from .. import algebra
import scipy.sparse.linalg as slg
from scipy.sparse import csc_matrix




def states_generator(h,filt=None,max_waves=None):
    hkgen = h.get_hk_gen() # get hamiltonian generator
    def agen(k):   
        hk = hkgen(k) # get hamiltonian
        if max_waves is None: 
            es,wfs = algebra.eigh(hk) # diagonalize all waves
        else:  
            es,wfs = algebra.partial_eigh(csc_matrix(hk),max_waves,
                        sigma=0.0,which="below") # orthonormal states
#        es,wfs = algebra.eigh(hk) # diagonalize all waves
        wfs = np.conjugate(wfs).T
        # now filter positive and negative energies
        if filt is not None: wfs = filt(wfs,k=k) # filter wavefunctions
        return wfs
    return agen


def positive_wf(es,wfs):
    """Return eigenfunctions with positive eigenvalues"""
    es0 = []
    wfs0 = []
    for (e,wf) in zip(es,wfs):
        if e>0.0: # store
            es0.append(e)
            wfs0.append(wf)
    wfs1 = [wf for (e,wf) in sorted(es0,wfs0)] # sorted wavefunctions
    es1 = sorted(es) # sorted energies
    return np.array(wfs1)






def occ_states_generator(h,k,**kwargs):
    """Return a function that generates the occupied wavefunctions"""
    if not h.os_gen:
        hk_gen = h.get_hk_gen() # get hamiltonian generator
        return lambda k: occupied_states(hk_gen,k,**kwargs)
    given = [name+"=" for (name,v) in kwargs.items() if v is not None]
    if given:
        raise ValueError(", ".join(given)+" cannot be combined with a sector "
          +"of the occupied states, which is the one of the states below "
          +"zero energy, or of the lowest nocc given with the operator")
    return h.os_gen # the states of the sector




def occupied_states(hkgen,k,window=None,max_waves=None,nocc=None):
    """ Returns the WF of the occupied states in a 2d hamiltonian: the
    ones below zero energy, the ones inside window, or the lowest nocc"""
    hk = hkgen(k) # get hamiltonian
    if max_waves is None: es,wfs = algebra.eigh(hk) # diagonalize all waves
    else:  es,wfs = algebra.partial_eigh(csc_matrix(hk),max_waves,
                        sigma=0.0,which="below") # orthonormal states
    wfs = np.conjugate(wfs.transpose()) # wavefunctions
    if nocc is not None: # the lowest nocc states, whatever their energy
        if not 0<nocc<=len(es):
            raise ValueError("nocc must be between 1 and the "+str(len(es))
              +" states that were computed, got "+str(nocc))
        return np.array(wfs[np.argsort(es)[:nocc]])
    occwf = []
    for (ie,iw) in zip(es,wfs):  # loop over states
      if window is None: # no energy window
        if ie < 0.:  # if below fermi
          occwf.append(iw)  # add to the list
      else: # energy window provided
#        if -np.abs(window)< ie < 0:  # between energy window and fermi
        if window[0] < ie < window[1]:  # between the energy window
            occwf.append(iw)  # add to the list
    return np.array(occwf)


def occ_states2d(h,k):
  """Input is a Hamiltonian"""
  hk_gen = h.get_hk_gen() # get hamiltonian generator
  return occupied_states(hk_gen,k)



class Filter():
    """Class for filtering states"""
    def __init__(self,f):
        if type(f)==Filter: self.f = f.f # store
        if callable(f): self.f = f # store
    def __call__(self,*args,**kwargs):
        return self.f(*args,**kwargs)
    def __mul__(self,a):
        a = Filter(a) # convert
        f2 = lambda *args,**kwargs: self(a.f(*args,**kwargs),**kwargs)
        return Filter(f2) # return new function



def filter_state(opk,accept=lambda r: True, nmax = None):
   """Flter certain states according to their eigenvalues

   The operator has to be Hermitian on the states, since its eigenvalues
   are compared as real numbers; a unitary symmetry with eigenvalues +-i,
   such as a mirror of spinful electrons, goes in as i times it."""
   def filt(wfs,k=None):
       if len(wfs)==0: return [] # no state to filter
       n = wfs[0].shape[0]
       iden = np.identity(n,dtype=np.complex128)
       op = opk(iden,k=k) # evaluate at a kpoint if needed
       # the matrix that eigh reads one triangle of, in disentangle_manifold
       _check_hermitian(algebra.get_representation(wfs,op))
       ls,wfs = algebra.disentangle_manifold(wfs,op) # eigenvalues and states
       out = []
       for (l,w) in zip(ls,wfs):
           if accept(l): 
               out.append(w)
       return out # return wavefunctions
   return Filter(filt) # return filter



def _check_hermitian(m,tol=1e-6):
    """Raise unless the matrix of an operator on a set of states is
    Hermitian. The states are sorted by the real part of its eigenvalues,
    so an operator with eigenvalues +-i used to put every state at zero,
    and disentangle_manifold diagonalizes it with eigh, which reads one
    triangle only"""
    if len(m)==0: return
    err = np.max(np.abs(m - np.conjugate(m.T)))
    if err>tol*max(1.,np.max(np.abs(m))):
        raise ValueError("the operator is not Hermitian on the occupied "
          +"states (its matrix differs from its conjugate transpose by "
          +str(err)+"), so its eigenvalues are not real and the states "
          +"cannot be sorted by them. A unitary symmetry whose eigenvalues "
          +"are +-i, such as a mirror of spinful electrons, has to be "
          +"passed as i times it")


def _commutation_check(H,opk,tol=1e-6):
    """Filter that leaves the states as they are, after checking that the
    operator maps their span into itself, which is what an operator that
    commutes with the Hamiltonian does to the occupied states. The states of
    a mean-field loop do it up to the error of its matrix elements, see
    _mixing_error"""
    def filt(wfs,k=None):
        if len(wfs)==0: return wfs
        v = np.conjugate(np.array(wfs)).T # the states, as columns
        op = opk(np.identity(v.shape[0],dtype=np.complex128),k=k)
        ov = op@v
        dv = ov - v@(np.conjugate(v.T)@ov) # the part out of their span
        err = np.max(np.abs(dv))
        scale = max(1.,np.max(np.abs(op)))
        if err>tol*scale and np.linalg.norm(dv,2)>_mixing_error(H,k,len(wfs))*scale:
            raise ValueError("the operator does not commute with the "
              +"Hamiltonian: it takes the occupied states out of their own "
              +"span (by "+str(err)+"), so the occupied states have no "
              +"definite eigenvalue of it and no sector to be sorted into. "
              +"topologytk.topologicalsector.get_chern_operator_sign_sector "
              +"splits them by the sign of P O P instead, which is what "
              +"h.get_spin_chern() does with s_z")
        return wfs
    return Filter(filt)


def _mixing_error(H,k,n):
    """How much the error that a mean-field loop leaves in the matrix
    elements of H mixes its lowest n states at k with the ones above, that
    error over the gap between them, at most 0.01. A mixing x moves the
    eigenvalues of an operator on the states by about 2x^2, which has to
    stay well inside the tolerance 1e-3 of a sector, or its states would be
    dropped. Zero for a Hamiltonian built from its terms"""
    from ..htk.symmetry import energy_error
    noise = energy_error(H)
    if noise==0.: return 0.
    es = np.sort(algebra.eigvalsh(H.get_hk_gen()(k)))
    if n>=len(es): return 0.
    return min(noise/max(es[n]-es[n-1],noise),0.01)


def max_valence_states(h,n=2):
    """Function to filter a maximum number of valence states"""
    opk = h.get_operator("energy") # energy operator
    def filt(wfs,k=None):
       ni = wfs[0].shape[0]
       iden = np.identity(ni,dtype=np.complex128)
       op = opk(iden,k=k) # evaluate at a kpoint if needed
       ls,wfs = algebra.disentangle_manifold(wfs,op) # eigenvalues and states
       out = negative_wf(ls,wfs) # stored wavefunctions
       if len(out)>=n: out = out[0:n,:]
       else:
           print("Not enough wavefunctions",len(out),n)
       return out # return wavefunctions
    return Filter(filt)


def negative_wf(es,wfs):
    """Return eigenfunctions with positive eigenvalues"""
    es = np.array(es)
    es0 = []
    wfs0 = []
    for (e,wf) in zip(es,wfs):
        if e<0.0: # store
            es0.append(e)
            wfs0.append(wf)
    es0 = np.array(es0)
    # sorted wavefunctions
    wfs1 = [wf for (e,wf) in sorted(zip(-es0,wfs0),key=lambda x: x[0])] 
    es1 = -np.sort(-es) # sorted energies
    return np.array(wfs1)







def occ_states_sector_generator(H,operator=None,sector=1.0,
        nocc=None,
        tol=1e-3,**kwargs):
    """Return the occupied states generator in a specific sector
    of the Hilbert space given by the operator with value sector"""
    if nocc is None: # no number provided
      focc = filter_state(H.get_operator("energy"),accept= lambda e: e<0.)
    else:
        focc = Filter(lambda wfs,**kwargs: wfs[0:nocc,:]) # lowest nocc
    fop = filter_state(operator,accept= lambda e: np.abs(sector-e)<tol)
    def fsector(wfs,k=None): # the occupied states of the sector
        out = fop(wfs,k=k)
        if len(wfs)>0 and len(out)==0: # none of them is in the sector
            _check_sector(operator,sector,len(wfs[0]),k,tol)
        return out
    # a non-commuting operator would give a Chern number of zero, with
    # every state rejected by the tolerance on its eigenvalue
    return states_generator(H,
            filt=Filter(fsector)*_commutation_check(H,operator)*focc)


def _check_sector(operator,sector,n,k,tol):
    """Raise unless sector is an eigenvalue at k of the operator, on the
    whole space of dimension n. A sector that exists and has no occupied
    state is empty, and its Chern number is zero. One that does not exist
    has no Chern number"""
    es = algebra.eigvalsh(operator(np.identity(n,dtype=np.complex128),k=k))
    if np.min(np.abs(es-sector))<tol: return
    found = np.unique(np.round(es,3)+0.) # the different eigenvalues
    shown = ", ".join("%.3g"%e for e in found[0:10])
    if len(found)>10: shown += ", ..."
    raise ValueError("sector="+str(sector)+" is not an eigenvalue of the "
          +"operator, whose eigenvalues at k="
          +str([float(np.round(x,4)) for x in k])+" are "+shown+", so no "
          +"state is in that sector. An operator whose eigenvalues change "
          +"with k, as the valley one, has no sector over the whole "
          +"Brillouin zone; "
          +"topologytk.topologicalsector.get_chern_operator_sign_sector "
          +"splits the occupied states by the sign of it instead")








