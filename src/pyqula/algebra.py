from scipy.sparse import issparse,bmat,block_array
from scipy.sparse import csc_matrix as csc
from scipy.sparse import csc_matrix
from scipy.sparse import identity as sparse_identity
import scipy.linalg as dlg
from .algebratk.lapackeigh import lapack_eigh
import scipy.sparse.linalg as slg
import numpy as np
#from .algebratk import sparsetensor
from numba import jit
from . import parallel


import numbers
import warnings
def isnumber(s):
    return isinstance(s, numbers.Number)



maxsize = 10000

def ismatrix(m):
    return (type(m)==np.ndarray and len(m.shape)==2) or issparse(m) or type(m)==np.matrix


def isvector(m):
    return type(m)==np.ndarray and len(m.shape)==1


def hermitian(m):
    return m.conjugate().transpose() 
#    return np.transpose(np.conjugate(m))

H = hermitian # alias
get_dagger = hermitian
dagger = hermitian

def inv(m):
    # numpy.linalg.inv avoids scipy.linalg.inv's input-validation overhead
    # (_asarray_validated/asarray_chkfinite); both are LAPACK LU-based exact
    # inverses, agreeing to float noise -- this matters here because many
    # call sites (e.g. topologytk/green.py's Green's-function Berry
    # curvature) invert large numbers of small matrices, where Python/call
    # overhead dominates over the O(N^3) FLOPs.
    return np.linalg.inv(todense(m))


def trace(m):
    """Trace of a dense or a sparse matrix"""
    if issparse(m): return m.trace() # np.trace refuses a sparse matrix
    return np.trace(m)


def densebmat(m):
    """Turn a block matrix dense"""
    ms = [[todense(mi) for mi in mij] for mij in m]
    return todense(block_array(ms)) # return block matrix

def direct_sum(ms):
    mout = [[None for i in range(len(ms))] for j in range(len(ms))]
    for i in range(len(ms)): mout[i][i] = ms[i]
    return densebmat(mout)


def block_diagonal(blocks):
    """Sparse block-diagonal matrix with the b x b matrices of blocks, an
    array (or list) of shape (n,b,b), on its diagonal, as a csc_matrix.
    Built in one pass from the coordinates, so the cost is linear in n:
    scipy's bmat on an n x n list of blocks, the way the per-site operators
    used to be built, is quadratic in both time and memory (183 s and a
    2 GB peak for the time reversal of 10,000 sites)."""
    blocks = np.asarray(blocks,dtype=np.complex128)
    n,b = blocks.shape[0],blocks.shape[1]
    offset = (b*np.arange(n))[:,None,None] # first index of each block
    rows = offset + np.arange(b)[None,:,None] + 0*np.arange(b)[None,None,:]
    cols = offset + 0*np.arange(b)[None,:,None] + np.arange(b)[None,None,:]
    m = csc_matrix((blocks.ravel(),(rows.ravel(),cols.ravel())),
            shape=(n*b,n*b),dtype=np.complex128)
    m.eliminate_zeros() # bmat of dense blocks keeps only the nonzeros
    return m


def dot(a,b):
    """Compute the scalar product"""
    return np.dot(np.conjugate(a),b)

def braket_wAw(w,A,wi=None):
  """
  Compute the braket of a wavefunction
  """
  if wi is None: wi = w
  if issparse(A): # sparse matrices
    return (np.conjugate(wi)@A@w) # modern way
  else: # matrices and arrays
    return (np.conjugate(wi)@np.array(A)@w) # modern way


def todense(m):
    """Turn a matrix dense"""
    if m is None: return None
    if issparse(m):
        if m.shape[0]<maxsize: return m.toarray()
        else:
            raise MemoryError("refusing to densify a sparse matrix larger than "
                    "algebra.maxsize; keep it sparse, or raise algebra.maxsize "
                    "if the dense matrix really does fit in memory")
    else: return np.array(m,dtype=np.complex128)


def braket_ww(w,wi):
  """
  Compute the braket of two wavefunctions
  """
  w = matrix2vector(w) # convert to vector
  wi = matrix2vector(wi) # convert to vector
  return (np.conjugate(w)@wi) # modern way




def disentangle_manifold(wfs,A):
    """
    Disentangles the wavefunctions of a degenerate manifold
    by expressing them in terms of eigenvalues of an input operator.
    Returns the eigenvalues of the operator in the manifold, in ascending
    order, and the list of the matching combinations of the wavefunctions
    """
    W = np.array(wfs,dtype=np.complex128) # one wavefunction per row
    evals,evecs = lapack_eigh(get_representation(W,A)) # diagonalize
    return evals,list(np.conjugate(evecs.T)@W) # combinations of the rows



def get_representation(wfs,A):
    """
    Gets the matrix representation of a certain operator,
    ma[i,j] = wfs[i] @ A @ conj(wfs[j])
    """
    W = np.array(wfs,dtype=np.complex128) # one wavefunction per row
    return W@np.array(A)@np.conjugate(W.T)





## routines for diagonalization ##

error = 1e-7

def todouble(vs,ind):
    """Double the eigenvectors"""
    nv = vs.shape[0]
    dim = vs.shape[1]
    vout = np.zeros((dim*2,nv),dtype=np.complex128) # output vector
    return todouble_jit(vs,ind,vout,nv,dim)

@jit(nopython=True,cache=True)
def todouble_jit(vs,ind,vout,nv,dim):
    """Double the eigenvectors, jit routine"""
    for i in range(dim):
        vout[2*i+ind,:] = vs[i,:]
    return vout

def eig(m): return dlg.eig(todense(m)) # non Hermitian diagonalization
def eigvals(m): return dlg.eigvals(todense(m)) # idem, energies only

accelerate = False 

def eigh(m):
    """Wrapper for linalg"""
    m = todense(m)
    # the real driver only for a matrix that is exactly real, as _real_stack
    # of htk/eigenvectors.py does on a k-mesh. With a threshold on the
    # imaginary part (it was 1e-7, absolute) a small exchange along y or a
    # small Haldane term was dropped, the level it splits stayed degenerate
    # and its states came out real, with <sy> = 0 (bug_audit_13.md, A2)
    if not np.any(m.imag): m = m.real # real matrix
    if not accelerate: return lapack_eigh(m)
    # check if doing slices helps
    n = m.shape[0] # size of the matrix
    mo = m[0:n:2,1:n:2] # off diagonal is zero
#    if False: # assume block diagonal
    if np.max(np.abs(mo))<error: # assume block diagonal
        # detected block diagonal
        # fixed 2-item split: a process pool (pcall) would only add
        # spawn/IPC overhead here, so just call eigh directly twice
        (es0,vs0) = lapack_eigh(m[0:n:2,0:n:2])
        (es1,vs1) = lapack_eigh(m[1:n:2,1:n:2])
   #     (es0,vs0) = eigh(m[0:n:2,0:n:2]) # recall
   #     (es1,vs1) = eigh(m[1:n:2,1:n:2]) # recall
        es = np.concatenate([es0,es1]) # concatenate array
        vs0 = todouble(vs0,0) # double the degrees of freedom
        vs1 = todouble(vs1,1) # double the degrees of freedom
        vs = np.concatenate([vs0.T,vs1.T]).T
        return (es,vs) # return the eigenvaleus and eigenvectors

    else:
      if not np.any(m.imag): # real
          return lapack_eigh(m.real) # diagonalize real matrix
      else: return lapack_eigh(m) # diagonalize complex matrix


def eigvalsh(m):
    """Wrapper for linalg"""
    m = todense(m) # turn the matrix dense
    if not np.any(m.imag): m = m.real # exactly real only, see eigh
    if not accelerate: return dlg.eigvalsh(m)
    # check if doing slices helps
    n = m.shape[0] # size of the matrix
    mo = m[0:n:2,1:n:2] # off diagonal is zero
#    if False: # assume block diagonal
    if np.max(np.abs(mo))<error: # assume block diagonal
        # detected block diagonal
        es0 = dlg.eigvalsh(m[0:n:2,0:n:2]) # recall
        es1 = dlg.eigvalsh(m[1:n:2,1:n:2]) # recall
        es = np.concatenate([es0,es1]) # concatenate array
        return es

    else:
      if not np.any(m.imag): # real
          return dlg.eigvalsh(m.real) # diagonalize real matrix
      else: return dlg.eigvalsh(m) # diagonalize complex matrix



def matrix2vector(v):
    """Transform a matrix into a vector"""
    if issparse(v): # sparse matrix
      v = v.toarray() # convert to conventional array
    v = np.array(v) # convert to array
    if len(v.shape)==1: return v
    else: return v.reshape(v.shape[0]*v.shape[1])




def arpack_eigh(m,k=6,return_eigenvectors=True,v0=None,**kwargs):
    """scipy's eigsh, returning orthonormal eigenvectors.

    ARPACK has no complex Hermitian driver, so scipy's eigsh hands a
    complex matrix -- every H(k) away from the time-reversal points, and
    every H(k) of a supercell -- to the non-Hermitian eigs. Its
    eigenvectors are exact, but inside a degenerate level they are just
    some basis of the eigenspace, not an orthonormal one: at the zone
    center of a 4x4 triangular supercell, with an 8-fold and a 5-fold
    level, their overlap matrix was 0.65-0.83 away from the identity.
    Anything summed over states -- an operator weight, a local density
    sum_n |v_n|^2, an occupied manifold -- then counted the same direction
    several times. A Rayleigh-Ritz step on the returned subspace makes
    them orthonormal again without changing the subspace, so the
    eigenvalues are unchanged. The eigenpairs come out in ascending order.

    The starting vector is a seeded random one unless one is given, see
    smalleig for why neither an unseeded nor a structured one will do.
    Every other keyword goes to scipy's eigsh. This is the ARPACK backend
    of partial_eigh, which sets its tolerance and the size of its Krylov
    space so that degenerate levels come back whole: call that instead."""
    if v0 is None: v0 = np.random.RandomState(0).randn(m.shape[0])
    if not return_eigenvectors: # ARPACK's own order is not ascending
        return np.sort(slg.eigsh(m,k=k,v0=v0,return_eigenvectors=False,
            **kwargs))
    es,vs = slg.eigsh(m,k=k,v0=v0,**kwargs)
    return rayleigh_ritz(m,vs)


def rayleigh_ritz(m,vs):
    """Orthonormal eigenpairs of the Hermitian m within the subspace
    spanned by the columns of vs, in ascending order of energy. The
    subspace must be an invariant one of m, as a set of its eigenvectors
    is, and this is checked: a set that did not span one would come out
    with eigenpairs that are not eigenpairs of m"""
    q = np.linalg.qr(np.asarray(vs))[0] # orthonormal basis of the subspace
    mq = np.asarray(m@q) # m applied to it
    hq = np.conjugate(q.T)@mq # m in that basis
    es,ws = lapack_eigh((hq+np.conjugate(hq.T))/2.) # Hermitian by construction
    vs = q@ws # the eigenvectors, orthonormal
    residual = np.max(np.abs(mq@ws - vs*es[None,:])) if len(es)>0 else 0.
    # ARPACK's own tolerance bounds the residual by tol*|m| only, so the
    # check is relative to |m| (its largest absolute row sum), and loose:
    # it is there to catch a direction that is no eigenvector at all
    scale = max(1.,float(np.max(np.abs(csc_matrix(m)).sum(axis=1))))
    if residual>1e-3*scale:
        raise ValueError("ARPACK returned vectors that do not span an "
                "invariant subspace (largest residual "+str(residual)+
                "); tighten its tolerance or ask for fewer states")
    return es,vs



def partial_eigh(m,k,sigma=None,which="nearest",solver=None,
        return_eigenvectors=True,v0=None,check=None,eigh_prec=None):
    """The k eigenpairs of the Hermitian matrix m nearest to the shift
    sigma (which="nearest"), just "below" or "above" it, or the "lowest" or
    "highest" of the spectrum, with orthonormal eigenvectors as columns, in
    ascending order of energy. Every partial diagonalization of a Hermitian
    matrix goes through here, see algebratk/krylov.py for the settings and
    the completeness check that make degenerate levels come back whole"""
    from .algebratk import krylov
    return krylov.partial_eigh(m,k,sigma=sigma,which=which,solver=solver,
            return_eigenvectors=return_eigenvectors,v0=v0,check=check,
            eigh_prec=eigh_prec)


def smalleig(m,numw=10,evecs=False,e0=0.,solver=None):
    """
    The numw eigenvalues nearest to e0, and with evecs=True the
    eigenvectors too, as rows, from the given solver of partial_eigh
    """
    # the start vector of ARPACK is a seeded random one (partial_eigh):
    # an unseeded one makes the vectors returned when num_waves cuts a
    # degenerate level, and so an LDOS built from them, vary from run to
    # run; a structured one (all ones) is invariant under the symmetries of
    # m, so the Krylov space never leaves that symmetry sector and whole
    # eigenspaces are missed. partial_eigh also makes the vectors of a
    # degenerate level orthonormal, which the eigs driver that eigsh uses
    # for a complex matrix does not.
    from .algebratk import krylov
    m = csc_matrix(m) # sparse matrix
    # None, or more than there are, is every state, as in the dense path
    numw = m.shape[0] if numw is None else min(numw,m.shape[0])
    try:
        out = partial_eigh(m,numw,sigma=e0,solver=solver,
                return_eigenvectors=evecs)
    except (slg.ArpackError,krylov.PartialDiagonalizationError) as error:
        if m.shape[0]>maxsize: raise
        warnings.warn("the sparse diagonalization failed ("+str(error)+
                "), so every state of the "+str(m.shape[0])+"-dimensional "
                "matrix is computed instead")
        out = partial_eigh(m,numw,sigma=e0,solver="dense",
                return_eigenvectors=evecs)
    if not evecs: return out
    return out[0],out[1].transpose() # eigenvectors as rows


def window_eigh(m,numw,e0,reach,evecs=True,solver=None):
    """
    The numw eigenvalues nearest to e0, and more when these do not include
    every state closer to e0 than reach, for a sum over states in an
    energy window. With evecs=True also the eigenvectors, as columns, from
    the given solver of partial_eigh. It ends at the full diagonalization when the window holds the whole
    spectrum
    """
    while numw<m.shape[0]-1: # as many as ARPACK can return
        out = smalleig(m,numw=numw,e0=e0,evecs=evecs,solver=solver)
        es = out[0] if evecs else out
        if np.max(np.abs(es-e0))>=reach: # no state within reach is missing
            return (es,out[1].transpose()) if evecs else es
        numw = 2*numw
    return eigh(m) if evecs else eigvalsh(m)



def spectral_gap(m,numw=10,e0=0.,**kwargs):
    """
    The spectral gap around the energy e0: the distance between the nearest
    level below e0 and the nearest one above it
    """
    es = smalleig(m,numw=numw,evecs=False,e0=e0,**kwargs)
    ev = es[es<e0]
    ec = es[es>e0]
    if len(ev)==0 or len(ec)==0:
        # the window held states of a single side, so widen it; this used
        # to call gap(), a name that does not exist, and to ask smalleig
        # for a hardcoded 10 eigenvalues, so neither half could work
        if numw<100: return spectral_gap(m,numw=2*numw,e0=e0,**kwargs)
        else:
            raise ValueError("no spectral gap was found around e0="+str(e0)
                    +" after enlarging the number of computed eigenvalues "
                    "to 100")
    g = np.min(ec)-np.max(ev) # gap
    return g # return gap







def sqrtm(M):
    """Square root for Hermitian matrix"""
    (m2,evecs) = sqrtm_rotated(M)
    m2 = dagger(evecs) @ m2 @ evecs  # change of basis
    return m2 # return matrix



def sqrtm_rotated(M,positive=True):
    """Square root for Hermitian matrix in the diagonal basis,
    and rotation matrix"""
    M = (M + dagger(M))/2. # make Hermitian
    (evals,evecs) = lapack_eigh(M) # eigenvals and eigenvecs
    if positive:
        if np.min(evals)<0.:
#            print("Matrix is not positive defined",print(evals[evals<0.]))
            evals[evals<0.] = 0.
    evecs = dagger(np.array(evecs)) # change of basis
    m2 = np.diag(np.sqrt(np.abs(evals))).astype(np.complex128) # square root
    return (m2,evecs) # return matrix




def spectrum_bottom(m,tol=1e-5):
    """
    Return the most negative energy state
    """
    if m.shape[0]>1000: # use arpack 
        m = csc_matrix(m) # sparse matrix
        # a bound of the spectrum, which a degenerate edge does not change,
        # so ARPACK directly and at a loose tolerance (not partial_eigh)
        eig,eigvec = slg.eigsh(m,k=3,which="SA",tol=tol)
        return np.min(eig)
    else:
        return np.min(eigvalsh(todense(m)))


def angle(v1,v2):
    """Given two vectors, return the angle between them"""
    v1 = v1/np.sqrt(v1.dot(v1)) # normalize
    v2 = v2/np.sqrt(v2.dot(v2)) # normalize
    c = v1.dot(v2) # cosine
    v3 = np.cross(v1,v2) # cross product
    raise NotImplementedError("algebra.angle is not implemented; use "
            "sculpt.get_angle instead")






def applyinverse(A,b):
    """Apply A^-1 to b"""
    if A.shape[0]<30: return inv(A)@b
    else: return slg.spsolve(A,b)



def is_zero(m):
    """Check if a matrix is zero, a sparse one on its stored entries"""
    if issparse(m): return m.nnz==0 or np.max(np.abs(m.data))<1e-6
    m = todense(m)
    return np.max(np.abs(m))<1e-6


def bmat(M):
    from scipy.sparse import bmat
    if len(M)==1 and len(M[0])==1: # a single block
        return todense(M[0][0])
    else: return todense(bmat(M))

def expm(M):
    M = todense(M)
    return dlg.expm(M)


def det(M):
    """Determinant of a matrix"""
    if issparse(M): 
        raise NotImplementedError("the determinant of a sparse matrix is not "
                "implemented; densify it first")
    else: return dlg.det(M)


def identity(M):
    """Return identity matrix"""
    if issparse(M): 
        return sparse_identity(M.shape[0],dtype=np.complex128)
    else:
        return np.identity(M.shape[0],dtype=np.complex128)

