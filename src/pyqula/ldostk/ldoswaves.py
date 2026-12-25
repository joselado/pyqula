import numpy as np
from .. import algebra
from numba import jit


# the keywords of ldos_waves that choose the states, for a Hermitian (False)
# and for a non-Hermitian (True) Hamiltonian
_state_options = {False:("num_bands","solver","delta_discard"),
        True:("num_bands","eigmode","delta_discard")}


def check_state_options(kwargs,non_hermitian,where):
    """Refuse the keywords that ldos_waves does not know. where is the
    routine and its mode, for the message"""
    names = _state_options[bool(non_hermitian)]
    unknown = sorted(set(kwargs)-set(names)-{"non_hermitian"})
    if unknown:
        raise TypeError(where+" got the unexpected arguments "
                +", ".join(unknown)+"; for a "
                +("non-Hermitian" if non_hermitian else "Hermitian")
                +" Hamiltonian it takes "+", ".join(names))


def ldos_diagonalization(m,e=0.0,**kwargs):
    """Compute the LDOS using exact diagonalization"""
#    if algebra.issparse(m): return ldos_arpack(m,e=e,**kwargs) # sparse
    return ldos_waves(m,es=[e],**kwargs)[0] # dense




# matrix entries of H(k) that ldos_green inverts at once: few enough to stay
# in the cache, and many k-points per piece where one inversion is cheap
_inversion_elements = 2**18


def ldos_green(hkgen,ks,e=0.0,delta=0.01,operator=None):
  """ldos_diagonalization of the Hermitian H(k) of the generator hkgen at
  every k of ks, one row each, from one inversion per k-point, which costs
  a fraction of the eigenvectors. The sum over states of |u_n><u_n| times
  their Lorentzians is rho = i(G - G^dagger)/(2 pi), with
  G = (e + i delta - H)^-1, and the LDOS is Re diag(O rho). The operator O
  has to be linear and to act on the columns of a matrix"""
  from ..htk.eigenvectors import hk_matrix_batch
  n = algebra.todense(hkgen(ks[0])).shape[0]
  iden = (e+1j*delta)*np.identity(n)
  size = max(1,_inversion_elements//(n*n)) # k-points per piece
  ds = []
  for i in range(0,len(ks),size): # loop over pieces of the mesh
      kb = ks[i:i+size]
      g = np.linalg.inv(iden - hk_matrix_batch(hkgen,kb))
      if operator is None:
          ds.append(-np.diagonal(g,axis1=1,axis2=2).imag/np.pi)
          continue
      rho = 1j*(g - np.conjugate(g).transpose(0,2,1))/(2.*np.pi)
      ds.append([np.diag(np.asarray(operator(r,k=k))).real.copy()
              for (r,k) in zip(rho,kb)])
  return np.concatenate(ds)


def ldos_waves(intra,es = [0.0],delta=0.01,operator=None,
        k=None,delta_discard=None,scale=1.,**kwargs):
  """Calculate the DOS in a set of energies by full diagonalization

  eigmode: only for a non-Hermitian Hamiltonian, the part of the eigenvalue
  that is compared with the energies, "real", "imag" or "complex". Each state
  is a Lorentzian of width delta in the distance to it, with the weight of its
  normalized right eigenvector on each orbital. By default it follows the
  energies: "real" for real ones, where each state integrates to one and the
  sum over the sites is the DOS of h.get_dos(), and "complex" for points out
  of the real axis, the distance in the complex plane. The right eigenvectors
  of different energies are not orthogonal, so the LDOS of one orbital does
  not integrate to one.

  scale is the energy scale of the Hamiltonian, which tells its degenerate
  levels (operatortk.degenerate.level_tolerance)."""
  emean = np.mean(np.array(es)) # average energy
  if kwargs.get("non_hermitian") and kwargs.get("eigmode") is None:
      on_axis = np.all(np.imag(es)==0.) # every energy is real
      kwargs["eigmode"] = "real" if on_axis else "complex"
  levels = None # of a Hermitian Hamiltonian, grouped by its real energies
  if kwargs.get("non_hermitian"): # the levels of the complex energies
      eig,eigvec,levels = get_waves(intra,e0=emean,return_levels=True,
              scale=scale,**kwargs)
  else: eig,eigvec = get_waves(intra,e0=emean,**kwargs)
  return ldos_waves_from_eigsystem(eig,eigvec,es,delta,operator=operator,
          k=k,delta_discard=delta_discard,levels=levels,scale=scale)


def ldos_waves_from_eigsystem(eig,eigvec,es,delta,operator=None,
        k=None,delta_discard=None,levels=None,scale=1.):
  """Same as ldos_waves, but starting from an already-diagonalized
  (eig, eigvec) pair -- rows of eigvec are the eigenvectors, as returned
  by waves.get_waves -- instead of diagonalizing internally. This lets
  callers batch the diagonalization step themselves (see ldos.ldosmap).

  With an operator O the weight of state n on orbital a is the local
  matrix element Re[conj(u_n(a)) (O u_n)(a)], which sums over the orbitals
  to <u_n|O|u_n> and over a degenerate multiplet to a trace, so it does
  not depend on the basis the diagonalization returns. Without an
  operator it is |u_n(a)|^2.

  levels: the groups of states that are degenerate levels, for a
  non-Hermitian Hamiltonian, where two states with the same real part of
  the energy can be different levels. By default the levels are the groups
  of equal energies eig, up to an error in units of scale, the energy scale
  of the Hamiltonian (operatortk.degenerate.level_tolerance)."""
  es = np.array(es) # array with energies
  ds = [] # empty list
  weights = np.ones(len(eig)) # one per state, zeroed by delta_discard
  if delta_discard is not None: # discard too far values
      ewin = [np.min(es)-delta_discard*delta,np.max(es)+delta_discard*delta]
      for i in range(len(weights)):
          e = eig[i]
          if not ewin[0]<e<ewin[1]: weights[i] = 0.0
  if operator is not None and not getattr(operator,"linear",True):
      # a non-linear operator (the IPR) depends on the basis of a
      # degenerate level even in a sum over it, so every level is first
      # rotated to the basis the operator fixes (operatortk.degenerate)
      from ..operatortk import degenerate
      eigvec = degenerate.resolve([operator],np.real(eig),
              np.array(eigvec).T,k=k,levels=levels,scale=scale).T
  if operator is None: # square of the wavefunction
      v2s = [(np.conjugate(v)*v).real for v in eigvec]
  else: # local matrix element of the operator
      v2s = [np.real(np.conjugate(v)*np.asarray(operator(v,k=k)).reshape(-1))
              for v in eigvec]
  ds = [[0.0 for i in range(np.array(eigvec).shape[1])] for e in es] # initialize
  ds = ldos_waves_jit(np.array(es),
          np.array(eigvec).T,np.array(eig),np.array(weights),
          np.array(v2s),np.array(ds),delta)
  return ds


from ..waves import get_waves




@jit(nopython=True,cache=True)
def ldos_waves_jit(es,eigvec,eig,weights,v2s,ds,delta):
  for i in range(len(es)): # loop over energies
    energy = es[i] # energy
    d = ds[i]
    for j in range(len(eig)):
        v = eigvec[j]
        ie = eig[j]
        weight = weights[j]
        v2 = v2s[j]
        fac = delta/(np.abs(energy-ie)**2 + delta**2) # factor to create a delta
        d += weight*fac*v2 # add contribution
    d /= np.pi # normalize
    ds[i] = d # store
  return ds


