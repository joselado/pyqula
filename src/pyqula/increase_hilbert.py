from scipy.sparse import coo_matrix,bmat,csc_matrix
from .algebra import issparse,todense
import numpy as np
from .check import require_spin


def spinful(m,m2=None):
  """ Return a spinful hamiltonian, sparse for a sparse matrix and dense
  for a dense one"""
  out = spinful_sparse(m,m2=m2)
  if issparse(m): return out
  return todense(out)


def spinful_sparse(m,m2=None):
  """ Return a spinful hamiltonian"""
  return m2spin_sparse(m,matin2=m2)


def m2spin_sparse(matin,matin2=None):
  m1 = coo_matrix(matin)
  if matin2 is None: m2 = m1
  else: m2 = coo_matrix(matin2)
  rows = np.concatenate([2*m1.row,2*m2.row+1])
  cols = np.concatenate([2*m1.col,2*m2.col+1])
  data = np.concatenate([m1.data,m2.data])
  dim = m1.shape[0]*2
  return csc_matrix((data,(rows,cols)),shape=(dim,dim), dtype=np.complex128)
  




def get_spinless2full(h,time_reversal=False,is_hamiltonian=True):
  """Function to transform a matrix into its full form"""
  if not h.has_spin and not h.has_eh: 
    def outf(m): return m # do nothing
  elif h.has_spin and not h.has_eh: # spinful and no eh
    def outf(m): 
        if time_reversal: return m2spin_sparse(m,np.conjugate(m)) # spinful
        else: return m2spin_sparse(m) # spinful
  elif h.check_mode("spinful_nambu"): # spinful and eh
    from .superconductivity import build_eh
    def outf(m): 
        if time_reversal: m2 = m2spin_sparse(m,np.conjugate(m)) # spinful
        else: m2 = m2spin_sparse(m) # spinful
        if is_hamiltonian: # use the Nambu transformation
            return build_eh(m2) # add e-h
        else: # just replicate the matrix (this is a temporal fix)
            return m2spin_sparse(m2) # replicate again
  else:
    raise NotImplementedError("this Hilbert space cannot be promoted from the "
            "spinless form")
  return outf

  


def get_spinful2full(h):
  """Function to transform a matrix into its full form"""
  require_spin(h,"promoting a spinful matrix")
  if h.has_eh:
    from .superconductivity import build_eh
    def outf(m):
      return build_eh(m) # add e-h
  else:
    def outf(m): return m # do nothing
  return outf







def des_spin(m,component=0):
    """Removes the spin degree of freedom"""
    from scipy.sparse import issparse
    sparse = issparse(m) # initial matrix is sparse
    m = coo_matrix(m) # convert
    n = m.shape[0]//2
    d1,r1,c1 = [],[],[]
    d0,r0,c0 = m.data,m.row,m.col
    for i in range(len(d0)):
        if r0[i]%2==component and c0[i]%2==component:
            d1.append(d0[i])
            r1.append(r0[i]//2)
            c1.append(c0[i]//2)
    mo = csc_matrix((d1,(r1,c1)),shape=(n,n),dtype=np.complex128)
    if not sparse: return mo.todense()
    else: return mo

from .htk.matrixcomponent import spin_mixing_part
from .htk.matrixcomponent import full2profile


