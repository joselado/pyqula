from .. import parallel
from .. import algebra
from .. import gpu
from ..klist import kmesh
import numpy as np
import scipy.sparse.linalg as slg
from scipy.sparse import coo_matrix

def hk_matrix_batch(f,ks):
  """Evaluate a Hamiltonian generator f at every k in ks and stack the
  results into one dense complex128 array, densifying any sparse output
  along the way (see algebra.todense). Every call site that batches
  k-point Hamiltonians for parallel_diagonalization/peigvalsh should go
  through this, so a sparse Hamiltonian never reaches numba's dense eigh
  as a scipy sparse matrix (which numba cannot handle)."""
  if not hasattr(ks,"__len__"): ks = list(ks) # a generator of k-points
  if len(ks)==0: return np.array([],dtype=np.complex128) # nothing to stack
  out = bloch_sum_batch(f,ks)
  if out is not None: return out
  # filled in place: a list of the matrices copied by np.array held the
  # whole stack twice
  m0 = algebra.todense(f(ks[0])) # the first matrix gives the shape
  out = np.empty((len(ks),)+np.shape(m0),dtype=np.complex128)
  out[0] = m0
  for i in range(1,len(ks)): out[i] = algebra.todense(f(ks[i]))
  return out


def bloch_sum_batch(f,ks):
  """H(k) at every k of ks as one dense stack, sum_d exp(2 pi i k.d) M_d,
  for a generator that carries its hopping matrices M_d and vectors d: one
  matrix product for dense matrices (htk.bloch.bloch_matrix_generator sets
  f.bloch_data), and the entries of each matrix times its phases for
  sparse ones (multicell.hk_gen sets f.sparse_bloch_data). Calling f once
  per k costs a Python call and a numba call per point, 40% of building
  and diagonalizing H(k) of a honeycomb cell, where each diagonalization
  is cheap, and for sparse matrices one sparse sum per hopping and point.
  None when f carries no hoppings, or ks is not a real array of points
  with at least the coordinates f uses, so the caller goes through f
  point by point"""
  dense = getattr(f,"bloch_data",None)
  data = getattr(f,"sparse_bloch_data",None) if dense is None else dense
  if data is None: return None
  ms,ds = data
  ks = np.asarray(ks)
  if ks.ndim!=2 or np.iscomplexobj(ks) or ks.shape[1]<ds.shape[1]:
      return None # f itself handles (or refuses) these
  ks = np.asarray(ks[:,0:ds.shape[1]],dtype=np.float64)
  phases = np.exp(2j*np.pi*(ks@ds.T)) # (nk,nd)
  n = ms[0].shape[0]
  if dense is not None: # one matrix product
      return (phases@ms.reshape(len(ms),n*n)).reshape(len(ks),n,n)
  out = np.zeros((len(ks),n*n),dtype=np.complex128)
  for (i,m) in enumerate(ms):
      m = coo_matrix(m) # a new object, the matrix of f is not modified
      m.sum_duplicates() # each entry once, += below keeps only the last
      out[:,m.row.astype(np.int64)*n+m.col] += phases[:,i:i+1]*m.data
  return out.reshape(len(ks),n,n)


# Matrix entries of H(k) that the CPU route holds at once. The stack of
# every H(k) of a k-mesh grows as nk*n*n complex entries of 16 bytes, which
# is 6.4 GB for n=1000 at the nk=400 of a band structure, so the k-points
# go through in pieces of at most this many entries (1 GB). Below the bound
# the whole k-mesh is one piece, so nothing changes for small cells
cpu_chunk_elements = 2**26


def bloch_chunks(f,ks):
  """Slices of the k-points ks, each holding at most cpu_chunk_elements
  matrix entries of the generator f, for a loop that builds and
  diagonalizes H(k) one piece at a time"""
  if len(ks)==0: return []
  data = getattr(f,"bloch_data",None) # the hoppings give n without a call
  if data is not None: n = np.shape(data[0])[1]
  else: n = np.shape(f(ks[0]))[0]
  size = max(1,cpu_chunk_elements//(n*n)) # k-points per piece
  return [slice(i,i+size) for i in range(0,len(ks),size)]


def get_eigenvectors(h,nk=10,kpoints=False,k=None,sparse=False,
        numw=None,energy=0.0,solver=None,reach=None):
  """Eigenvalues and eigenvectors, as rows, at one k-point or on a k-mesh.
  With numw only the numw states nearest energy, from the given solver of
  algebra.partial_eigh, and with reach as many more as there are closer to
  energy than reach, see algebra.window_eigh"""
  from scipy.sparse import csc_matrix as csc
  if getattr(h,"non_hermitian",False): # a Hermitian solver reads one
    # triangle of H
    raise ValueError("get_eigenvectors diagonalizes a Hermitian H(k); a "
            "non-Hermitian Hamiltonian needs its left and right states, "
            "densitymatrix.biorthogonal_eigenstates, or h.get_bands() for "
            "its complex bands")
  if numw is not None: sparse = True
  if sparse and numw is None:
    raise ValueError("the sparse diagonalization of get_eigenvectors needs "
            "numw, the number of states nearest to energy; got sparse=True "
            "with numw=None")
  def nearest_states(m): # orthonormal, whole degenerate levels
    if reach is None: return algebra.partial_eigh(csc(m),numw,sigma=energy,
            solver=solver)
    return algebra.window_eigh(csc(m),numw,energy,reach,solver=solver)
  if h.dimensionality==0:
    if not sparse: vv = algebra.eigh(h.intra)
    if sparse: vv = nearest_states(h.intra)
    vecs = np.array([v for v in vv[1].transpose()])
    if kpoints: return vv[0],vecs,np.array([[0.,0.,0.] for e in vv[0]])
    else: return vv[0],vecs
  elif h.dimensionality>0:
    f = h.get_hk_gen()
    if k is None:
      kp = kmesh(h.dimensionality,nk=nk) # generate a mesh
    else:  kp = np.array([k]) # kpoint given on input
#    vvs = [lg.eigh(f(k)) for k in kp] # diagonalize k hamiltonian
    nkp = len(kp) # total number of k-points
    if not sparse: # dense Hamiltonians
      # every k-point yields the same number of eigenstates, so the
      # batched diagonalization is unpacked with pure reshapes instead
      # of a per-eigenstate Python loop
      mats = hk_matrix_batch(f,kp) # H(k) for every k, densified
      es_batch,ws_batch = parallel_diagonalization(mats) # batched numba eigh
      n = es_batch.shape[1] # number of eigenstates per k-point
      eigvals = es_batch.reshape(-1) # eigenvalues, k-point by k-point
      # eigh returns the eigenvectors as columns, they are stored as rows
      eigvecs = ws_batch.transpose(0,2,1).reshape(nkp*n,n) # eigenvectors
      if kpoints: # return also the kpoints, one per eigenstate
        return eigvals,eigvecs,np.repeat(np.array(kp),n,axis=0)
      else:
        return eigvals,eigvecs
    # sparse Hamiltonians, eigsh may return a different number of
    # eigenstates per k-point, so they are unpacked one by one
    vvs = parallel.pcall(lambda k: nearest_states(f(k)),kp)
    nume = sum([len(v[0]) for v in vvs]) # number of eigenvalues calculated
    eigvecs = np.zeros((nume,h.intra.shape[0]),dtype=np.complex128) # eigenvectors
    eigvals = np.zeros(nume) # eigenvalues
    iv = 0
    kvectors = [] # empty list
    for ik in range(len(kp)): # loop over kpoints
      vv = vvs[ik] # get eigenvalues and eigenvectors
      for (e,v) in zip(vv[0],vv[1].transpose()):
        eigvecs[iv] = v.copy()
        eigvals[iv] = e.copy()
        kvectors.append(kp[ik])
        iv += 1
    if kpoints: # return also the kpoints
      return eigvals,eigvecs,np.array(kvectors)
    else:
      return eigvals,eigvecs
  else:
    raise ValueError("the Hamiltonian must have a non-negative dimensionality")







# function to diagonalize many in parallel
from numba import jit,prange
import numpy.linalg as nlg

@jit(nopython=True,parallel=True,cache=True)
def _parallel_diagonalization_numba(hks):
    """Diagonalize many matrices at once"""
    n = hks.shape[1] # size of the Hamiltonian
    nh = hks.shape[0] # number of Hamiltonians
    es = np.zeros((nh,n),dtype=np.float64) # storage for eigenenergies
    ws = np.zeros((nh,n,n),dtype=np.complex128) # storage for eigenenergies
    for i in prange(nh): # loop over Hamiltonians
        e,w = nlg.eigh(hks[i,:,:]) # diagonalize this Hamiltonian
        es[i,:] = e[:] # store
        ws[i,:,:] = w[:,:] # store
    return es,ws


@jit(nopython=True,parallel=True,cache=True)
def _parallel_diagonalization_real(hks):
    """_parallel_diagonalization_numba for a stack of real symmetric
    matrices: the real driver, with the eigenvectors stored as complex
    numbers, as the complex kernel returns them"""
    n = hks.shape[1] # size of the Hamiltonian
    nh = hks.shape[0] # number of Hamiltonians
    es = np.zeros((nh,n),dtype=np.float64) # storage for eigenenergies
    ws = np.zeros((nh,n,n),dtype=np.complex128) # storage for eigenvectors
    for i in prange(nh): # loop over Hamiltonians
        e,w = nlg.eigh(hks[i,:,:]) # diagonalize this Hamiltonian
        es[i,:] = e[:] # store
        ws[i,:,:] = w[:,:] # store
    return es,ws


def _real_stack(hks):
    """The real part of hks when every entry of it is exactly real, else
    None. A Hamiltonian with no magnetic field, no spin-orbit coupling and
    real hoppings is real at the k-points of a 0d system (and at the
    time-reversal invariant ones of a crystal), and the real eigh is
    4.7 times faster than the complex one at 1296 states"""
    hks = np.asarray(hks)
    if not np.iscomplexobj(hks): return np.ascontiguousarray(hks,dtype=np.float64)
    if np.any(hks.imag): return None
    return np.ascontiguousarray(hks.real)




@jit(nopython=True,parallel=True,cache=True)
def _peigvalsh_numba(hks):
    """Diagonalize many matrices at once in parallel"""
    n = hks.shape[1] # size of the Hamiltonian
    nh = hks.shape[0] # number of Hamiltonians
    es = np.zeros((nh,n),dtype=np.float64) # storage for eigenenergies
    for i in prange(nh): # loop over Hamiltonians
        # eigvalsh skips the eigenvectors, 2 to 3.5x faster than eigh
        es[i,:] = nlg.eigvalsh(hks[i,:,:]) # ascending, as eigh gives them
    return es # return eigenergies


# Below this matrix size the GPU loses to the 8-thread numba kernels in
# double precision however large the batch, measured on a GTX 1060 (see
# documentation/gpu_porting_plan.md): the solves are too small to fill the
# card and the host-device transfers are not amortized. So the device is
# used only from here up, even under pyqula.gpu.set_gpu(True). On an RTX
# A2000 the double precision device loses at every size up to 288 too,
# while the fused kernels behind the same gate win on an A100; the value is
# kept and the question is open (the December 2026 section of that file)
gpu_min_dimension = 32


def _on_gpu(hks):
    """Whether this stack goes to the device: the package-wide switch is on
    and the matrices are big enough for it to pay"""
    # np.shape, not hks.shape: a caller may hand in a list of matrices
    return gpu.get_gpu() and np.shape(hks)[1]>=gpu_min_dimension


def parallel_diagonalization(hks,eigh_prec="double"):
    """Eigenvalues and eigenvectors of many matrices at once.

    Runs the numba kernel on the CPU, or the jax one on the GPU under
    pyqula.gpu.set_gpu(True) (see htk/eigenvectorsjax.py). eigh_prec picks
    the precision of the device solve; "single" is several times faster
    again on a consumer card, at ~1e-6 relative eigenvalue error, which is
    fine for a density of states or a band structure and not for anything
    differencing eigenvectors. The CPU kernel is double precision only"""
    if isinstance(hks,(list,tuple)): hks = np.asarray(hks) # of matrices
    if _on_gpu(hks):
        from .eigenvectorsjax import peigh_gpu
        return peigh_gpu(hks,prec=eigh_prec)
    real = _real_stack(hks) # an exactly real stack takes the real driver
    if real is not None: return _parallel_diagonalization_real(real)
    return _parallel_diagonalization_numba(hks)


peigh = parallel_diagonalization # alias


# Diagonalizing one spin at a time
#
# In a spinful Hamiltonian the index is 2i+s, with i the orbital and s the
# spin. When every spin points along z and nothing flips a spin (no Rashba
# term, no field or exchange away from z), H(k) has no entry between an
# even and an odd index, so it is two matrices of half the size, one per
# spin. Two eigh of dimension N cost about a quarter of one of dimension
# 2N: for a complex H(k) 4.8 times less at 1296 states, 2.7 at 144 and 1.2
# below 64, and for a real one 2.8 times less at 1296 states. Only the
# mean-field loop under collinear=True comes here (scftk.spinspin), since
# the eigenvectors come back per spin and not as those of H(k).


def spin_flip_norm(hks):
    """The size of the entries of a stack of matrices that couple spin up
    with spin down, and the scale it is compared with. The size is the
    largest Frobenius norm, over the matrices of the stack, of the entries
    between an even and an odd index. The Frobenius norm bounds the
    spectral norm, so dropping those entries moves no eigenvalue by more
    than it. The scale is max(1, largest |entry| of the stack)"""
    hks = np.asarray(hks)
    ud,du = hks[...,0::2,1::2],hks[...,1::2,0::2] # up-down and down-up
    norm2 = np.sum(ud.real**2+ud.imag**2,axis=(-2,-1)) \
            + np.sum(du.real**2+du.imag**2,axis=(-2,-1))
    return np.sqrt(np.max(norm2)),max(1.,np.max(np.abs(hks)))


def require_spin_blocks(hks,what="the Hamiltonian"):
    """Raise unless the stack of matrices hks has no entry between spin up
    and spin down, up to limits.degeneracy_tolerance times its scale (see
    spin_flip_norm). what names the matrix in the message"""
    from ..limits import degeneracy_tolerance
    norm,scale = spin_flip_norm(hks)
    if norm>degeneracy_tolerance*scale:
        raise ValueError("collinear=True needs every spin along z, and "
            +str(what)+" couples spin up with spin down: its spin-flip "
            "entries have norm %.2e, above the threshold %.0e. A Rashba "
            "term, an exchange or Zeeman field away from z, or a mean "
            "field with moments away from z brings such entries. Drop "
            "collinear=True to solve such a state"
            % (norm,degeneracy_tolerance*scale))


def peigh_spin_blocks(hks,eigh_prec="double"):
    """Eigenvalues and eigenvectors of a stack (nk,2N,2N) of matrices with
    no entry between spin up and spin down, one spin at a time. Returns es
    of shape (2,nk,N) and ws of shape (2,nk,N,N): es[s] and ws[s] are those
    of spin s, with the eigenvectors in columns and on the orbitals of
    that spin, as parallel_diagonalization gives them for each block. The
    two spins go through parallel_diagonalization as one stack, so an
    exactly real stack takes the real driver. The caller checks the
    spin-flip entries first, see require_spin_blocks"""
    hks = np.asarray(hks)
    nk,n = hks.shape[0],hks.shape[1]
    if n%2!=0:
        raise ValueError("a spinful matrix has an even dimension, got "
                +str(n))
    blocks = np.empty((2*nk,n//2,n//2),dtype=hks.dtype)
    blocks[:nk] = hks[:,0::2,0::2] # spin up
    blocks[nk:] = hks[:,1::2,1::2] # spin down
    es,ws = parallel_diagonalization(blocks,eigh_prec=eigh_prec)
    return es.reshape(2,nk,n//2),ws.reshape(2,nk,n//2,n//2)


def peigvalsh(hks,eigh_prec="double"):
    """Eigenvalues of many matrices at once, the eigenvector-free
    counterpart of parallel_diagonalization -- see there for the backend
    and precision"""
    if isinstance(hks,(list,tuple)): hks = np.asarray(hks) # of matrices
    if _on_gpu(hks):
        from .eigenvectorsjax import peigvalsh_gpu
        return peigvalsh_gpu(hks,prec=eigh_prec)
    real = _real_stack(hks) # an exactly real stack takes the real driver
    if real is not None: return _peigvalsh_numba(real)
    return _peigvalsh_numba(hks)


# Diagonalizing a Bloch generator over a k-mesh
#
# The pair below replaces the `mats = hk_matrix_batch(f,ks)` followed by
# `peigh(mats)` that every k-mesh call site used to write out by hand. On
# the CPU it is exactly that, over pieces of the k-mesh of at most
# cpu_chunk_elements matrix entries each. On the GPU it hands the Bloch
# ingredients to the device instead of the finished stack, so the Bloch sum
# is batched there rather than looped over on the host and only the
# (nhop,n,n) hoppings cross the bus instead of the whole (nk,n,n) stack --
# worth 1.3-1.4x in double and 2.7-6.1x in single on a GTX 1060 over
# building the stack first (see documentation/gpu_porting_plan.md).
#
# The fused route needs the hoppings, which htk/bloch.py attaches to the
# generator it builds. A generator without them -- a sparse Hamiltonian, a
# zero-dimensional one, or any hand-written closure -- simply takes the
# ordinary route, so these are safe to call with any generator.


def bloch_on_gpu(f):
    """The Bloch ingredients if this generator carries them and the device
    is worth using for them, otherwise None"""
    data = getattr(f,"bloch_data",None)
    if data is None: return None # not a dense Bloch generator
    if not gpu.get_gpu(): return None
    if np.shape(data[0])[1]<gpu_min_dimension: return None # too small to pay
    return data


def peigh_bloch(f,ks,eigh_prec="double"):
    """Eigenvalues and eigenvectors of the Bloch Hamiltonian f at every k
    in ks, as parallel_diagonalization returns them"""
    if not hasattr(ks,"__len__"): ks = list(ks) # a generator of k-points
    data = bloch_on_gpu(f)
    if data is not None:
        from .eigenvectorsjax import peigh_bloch_gpu
        return peigh_bloch_gpu(data[0],data[1],ks,prec=eigh_prec)
    chunks = bloch_chunks(f,ks)
    if len(chunks)<2: # the whole k-mesh in one piece
        return parallel_diagonalization(hk_matrix_batch(f,ks),
                eigh_prec=eigh_prec)
    es,ws = None,None
    for c in chunks: # one piece of the k-mesh at a time
        e,w = parallel_diagonalization(hk_matrix_batch(f,ks[c]),
                eigh_prec=eigh_prec)
        if es is None: # the output, filled in place
            es = np.empty((len(ks),)+e.shape[1:],dtype=e.dtype)
            ws = np.empty((len(ks),)+w.shape[1:],dtype=w.dtype)
        es[c],ws[c] = e,w
    return es,ws


def peigh_bloch_spin_blocks(f,ks,what="the Hamiltonian with its mean field"):
    """peigh_spin_blocks of the Bloch Hamiltonian f at every k in ks, on
    the CPU. Raises if H(k) couples spin up with spin down at some k (see
    require_spin_blocks, which what is handed to)"""
    if not hasattr(ks,"__len__"): ks = list(ks) # a generator of k-points
    es,ws = None,None
    for c in bloch_chunks(f,ks): # one piece of the k-mesh at a time
        hks = hk_matrix_batch(f,ks[c])
        require_spin_blocks(hks,what)
        e,w = peigh_spin_blocks(hks)
        if es is None: # the output, filled in place
            es = np.empty((2,len(ks))+e.shape[2:],dtype=e.dtype)
            ws = np.empty((2,len(ks))+w.shape[2:],dtype=w.dtype)
        es[:,c],ws[:,c] = e,w
    return es,ws


def peigvalsh_bloch_spin_blocks(f,ks,
        what="the Hamiltonian with its mean field"):
    """Eigenvalues of each spin of the Bloch Hamiltonian f at every k in
    ks, of shape (2,nk,N), the eigenvector-free counterpart of
    peigh_bloch_spin_blocks. Pooled, they are the spectrum of H(k)"""
    if not hasattr(ks,"__len__"): ks = list(ks) # a generator of k-points
    es = []
    for c in bloch_chunks(f,ks): # one piece of the k-mesh at a time
        hks = np.asarray(hk_matrix_batch(f,ks[c]))
        require_spin_blocks(hks,what)
        nk,n = hks.shape[0],hks.shape[1]
        blocks = np.empty((2*nk,n//2,n//2),dtype=hks.dtype)
        blocks[:nk] = hks[:,0::2,0::2] # spin up
        blocks[nk:] = hks[:,1::2,1::2] # spin down
        es.append(np.asarray(peigvalsh(blocks)).reshape(2,nk,n//2))
    return np.concatenate(es,axis=1)


def peigvalsh_bloch(f,ks,eigh_prec="double"):
    """Eigenvalues of the Bloch Hamiltonian f at every k in ks, the
    eigenvector-free counterpart of peigh_bloch"""
    if not hasattr(ks,"__len__"): ks = list(ks) # a generator of k-points
    data = bloch_on_gpu(f)
    if data is not None:
        from .eigenvectorsjax import peigvalsh_bloch_gpu
        return peigvalsh_bloch_gpu(data[0],data[1],ks,prec=eigh_prec)
    chunks = bloch_chunks(f,ks)
    if len(chunks)<2: # the whole k-mesh in one piece
        return peigvalsh(hk_matrix_batch(f,ks),eigh_prec=eigh_prec)
    return np.concatenate([peigvalsh(hk_matrix_batch(f,ks[c]),
        eigh_prec=eigh_prec) for c in chunks]) # one piece at a time
