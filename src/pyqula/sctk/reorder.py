import numpy as np
from scipy.sparse import csc_matrix,identity
import scipy.sparse as sp

dense = False

def block2nambu_matrix(m):
    if dense: return block2nambu_matrix_dense(m)
    else: return block2nambu_matrix_sparse(m)



def block2nambu_matrix_sparse(m):
  '''Reorder a matrix that has electrons and holes, so that
  the order resembles the Nambu spinor in each site.
  The initial matrix is
  H D
  D H
  The output is a set of block matrices for each site in the 
  Nambu form'''
  nr = m.shape[0]//4 # number of positions
  i = np.arange(nr)
  # for each site, its up and down electrons, then its down and up holes;
  # built as arrays, since growing lists by concatenation was quadratic
  col = np.stack([2*i,2*i+1,2*i+2*nr,2*i+1+2*nr],axis=1).ravel()
  row = np.stack([4*i,4*i+1,4*i+2,4*i+3],axis=1).ravel()
  data = np.ones(4*nr)
  R = sp.coo_matrix((data,(row,col)),shape=m.shape,dtype=complex)
  return R.T



def block2nambu_matrix_dense(m):
  '''Reorder a matrix that has electrons and holes, so that
  the order resembles the Nambu spinor in each site.
  The initial matrix is
  H D
  D H
  The output is a set of block matrices for each site in the 
  Nambu form'''
  R = np.array(np.zeros(m.shape)) # zero matrix
  nr = m.shape[0]//4 # number of positions
  for i in range(nr): # electrons
    R[2*i,4*i] = 1.0 # up electron
    R[2*i+1,4*i+1] = 1.0 # down electron
    R[2*i+2*nr,4*i+2] = 1.0 # down holes
    R[2*i+1+2*nr,4*i+3] = 1.0 # up holes
  R = csc_matrix(R) # to sparse
  return R


def nambu_indexes(n):
    """The rows of block2nambu_matrix_sparse for a matrix of dimension n:
    the slot of the block form (electrons, then holes) that each slot of
    the Nambu form takes"""
    nr = n//4 # number of positions
    i = np.arange(nr)
    out = np.empty(n,dtype=np.int64)
    out[4*i] = 2*i # up electron
    out[4*i+1] = 2*i+1 # down electron
    out[4*i+2] = 2*i+2*nr # down hole
    out[4*i+3] = 2*i+1+2*nr # up hole
    return out


def _is_dense_square(m):
    """A dense square matrix of a dimension a multiple of 4, which the two
    reorderings below permute by indexes. A permutation moves entries and
    does no arithmetic, so the result is the product with the permutation
    matrix exactly, at a fraction of its cost: the product was a third of
    an iteration of a superconducting mean field on a small cell"""
    return (isinstance(m,np.ndarray) and m.ndim==2
            and m.shape[0]==m.shape[1] and m.shape[0]%4==0)


def block2nambu(m):
    if _is_dense_square(m): # as Rh@m@R, a complex array of the same type
        p = nambu_indexes(m.shape[0])
        return m[np.ix_(p,p)].astype(np.complex128,copy=False)
    R = block2nambu_matrix(m)
    Rh = np.conjugate(R.T)
    return Rh@m@R

reorder = block2nambu

def nambu2block(m):
    if _is_dense_square(m): # as R@m@Rh, a complex array of the same type
        p = np.argsort(nambu_indexes(m.shape[0])) # the inverse permutation
        return m[np.ix_(p,p)].astype(np.complex128,copy=False)
    R = block2nambu_matrix(m)
    Rh = np.conjugate(R.T)
    return R@m@Rh
