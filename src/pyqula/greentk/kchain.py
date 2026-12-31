import numpy as np
from .rg import green_renormalization,lead_delta
from .. import algebra

def green_kchain_NN(h,k=0.,energy=0.,delta=None,only_bulk=True,
                    error=None,hs=None,**kwargs):
    """ Calculates the green function of a kdependent chain for a 2d system """
    delta = chain_delta(h,delta)
    (ons,hop) = get1dhamiltonian(h,k,**kwargs) # get 1D Hamiltonian
    return green_chain(ons,hop,k=k,energy=energy,delta=delta,
            only_bulk=only_bulk,error=error,hs=hs)


def green_chain(ons,hop,k=0.,energy=0.,delta=None,only_bulk=True,
                    error=None,hs=None):
    """The bulk Green's function of the chain with onsite matrix ons and
    first-neighbor hopping hop, by renormalization, and with
    only_bulk=False also the surface one. hs is the onsite matrix of the
    surface, or a function of k that returns it. error is the threshold on
    the decimated couplings, by default 1e-4 of the largest element of hop.
    delta is the broadening, by default 0.01 times the largest element of the
    chain between two orbitals"""
    delta = lead_delta(ons,hop,delta,default=0.01)
    if error is None: # 1e-4 when the cells are decoupled
        error = 1e-4*(np.max(np.abs(algebra.todense(hop))) or 1.)
    gf,sf = green_renormalization(ons,hop,energy=energy,nite=None,
                            error=error,info=False,delta=delta)
    if only_bulk: return gf
    if hs is not None: # surface matrix provided
        ez = (energy+1j*delta)*np.identity(ons.shape[0]) # energy
        sigma = hop@sf@algebra.dagger(hop) # selfenergy
        sf = algebra.inv(ez - resolve_hs(hs,k) - sigma) # return Dyson
    return gf,sf


def chain_delta(h,delta):
    """The broadening delta of the chain of h, by default 0.01 times the
    largest hopping of h. It is read from h and not from the matrices of the
    chain, which change with the transverse k"""
    if delta is not None: return delta
    from ..topologytk.green import scaled_energy
    return scaled_energy(h,0.01)


def green_kchain(h,prepared=None,delta=None,**kwargs):
    """The Green's function of the 1D chain of h at the transverse k.
    prepared is htk.kchain.prepare_kchain(h), which a loop over k-points
    and energies on one Hamiltonian makes once. With only_bulk=False also
    the surface one, of the first cell of the chain, which goes on along the
    last lattice vector, and with reverse=True of the last cell of the chain
    that comes from the other side. delta is the broadening, by default 0.01
    times the largest hopping of h"""
    kwargs["delta"] = chain_delta(h,delta)
    from ..htk.kchain import prepare_kchain
#    return green_kchain_LR(h,**kwargs)  # return green function
    if prepared is None: prepared = prepare_kchain(h)
    nn = prepared.nn
    if nn<=1: # only NN, or decoupled cells
        return green_kchain_NN(h,prepared=prepared,**kwargs)  # return green function
    elif nn==2: # up to NNN
        return green_kchain_NNN(h,nn=nn,**kwargs)  # return green function
    else: # generic case
        return green_kchain_LR(h,**kwargs)  # return green function



def resolve_hs(hs,k):
    """Evaluate the surface onsite matrix at this k-point, if it is given
    as a function of k (green_kchain_NN accepts both forms)"""
    if callable(hs): return hs(k) # momentum dependent
    else: return hs # a matrix, or None


def green_kchain_NNN(H,k=[0.,0.,0.],hs=None,nn=None,reverse=False,delta=None,**kwargs):
    """Return Green function when there is long range hopping"""
    from ..htk.kchain import detect_longest_hopping
    if nn is None: nn = detect_longest_hopping(H)
    if nn>2: raise NotImplementedError("Not implemented beyond next-nearest-neighbor hopping")
    from ..htk.kchain import kchain_NNN # extract up to NNN
    (ons,t1,t2) = kchain_NNN(H,k=k) # return the three matrices
    if reverse: (t1,t2) = (algebra.dagger(t1),algebra.dagger(t2))
    from ..greentk.dyson import dysonNNN
    # hs is resolved here, where k is known; dysonNNN only sees matrices
    return dysonNNN(ons,t1,t2,hs=resolve_hs(hs,k),delta=chain_delta(H,delta),
                    **kwargs)


def green_kchain_LR(H,k=[0.,0.,0.],hs=None,reverse=False,delta=None,**kwargs):
    """Return Green function when there is long range hopping"""
    from ..htk.kchain import kchain_LR # extract up to NNN
    hops = kchain_LR(H,k=k) # return the three matrices
    if reverse: hops = [hops[0]] + [algebra.dagger(t) for t in hops[1:]]
    from ..greentk.dyson import dysonLR
    # hs is resolved here, where k is known; dysonLR only sees matrices
    return dysonLR(hops,hs=resolve_hs(hs,k),delta=chain_delta(H,delta),**kwargs)






def get1dhamiltonian(hin,k=[0.0,0.,0.],reverse=False,**kwargs):
  """Return onsite and hopping matrix for a 1D Hamiltonian"""
  from .. import multicell
  chain = multicell.kchain(hin,k=k,**kwargs)
  if len(chain)>2: raise NotImplementedError("this routine writes the crystal "
          "as a chain with one hopping matrix, and the hoppings of this "
          "Hamiltonian reach two cells along its last lattice vector; "
          "repeat the cell along that vector with h.get_supercell first")
  (ons,hop) = chain
  if reverse: return (ons,algebra.dagger(hop)) # return 
  else: return (ons,hop) # return


def green_kchain_evaluator(h,k=[0.,0.,0.],delta=None,**kwargs):
    """green_kchain(h,k=k,**kwargs) as a function of the energy. What does
    not depend on the energy, the chain at this k, is made once"""
    from ..htk.kchain import prepare_kchain
    prepared = prepare_kchain(h)
    kwargs["delta"] = chain_delta(h,delta)
    if prepared.nn<=1: # first-neighbor cells
        (ons,hop) = get1dhamiltonian(h,k,prepared=prepared,
                reverse=kwargs.pop("reverse",False))
        def fun(energy): # evaluator
            return green_chain(ons,hop,k=k,energy=energy,**kwargs)
    else:
        def fun(energy): # evaluator
            return green_kchain(h,prepared=prepared,k=k,energy=energy,
                    **kwargs)
    return fun

