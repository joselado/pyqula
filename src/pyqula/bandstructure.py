
# special band structures

from __future__ import print_function
from . import filewrite
from . import keywords
import scipy.linalg as lg
from scipy.sparse import csc_matrix
import scipy.sparse.linalg as slg
from scipy.sparse import issparse
import numpy as np
from . import timing
from . import klist
from . import topology
from . import operators
from .algebra import braket_wAw
from . import algebra

from .limits import densedimension as maxdim


def berry_bands(h,klist=None,mode=None,operator=None,write=None):
  """Calculate band structure resolved with Berry curvature"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  ks = [] # list of kpoints
  if mode is not None: # get the mode
    if mode=="sz": operator = operators.get_sz(h)
    else:
      raise ValueError("unknown mode; berry_bands accepts 'sz', or an "
              "explicit operator")

  rows = [] # k index, energy, Berry curvature
  for ik in range(len(klist)): # loop over kpoints
    (es,bs) = topology.operator_berry_bands(h,k=klist[ik],operator=operator)
    for (e,b) in zip(es,bs): rows.append([ik,e,b])
  return _write_band_rows(rows,write)



def current_bands(h,klist=None,write=None):
  """Calcualte the band structure, with the bands"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  if h.dimensionality != 1: # only 1 dimensional
    raise ValueError("the current-resolved bands are only implemented for 1d "
            "Hamiltonians")
  # go for the rest
  hkgen = h.get_hk_gen() # get generator of the hamiltonian
  if klist is None:  klist = np.linspace(0,1.,100) # generate k points
  rows = [] # k, energy, current
  from . import current
  fj = current.current_operator(h) # function that generates the operator
  from .htk.eigenvectors import peigh_bloch
  # peigh_bloch densifies every H(k) first: stacking them with np.array
  # instead raises "must be real number, not csc_matrix" on a sparse
  # Hamiltonian
  es_batch,ws_batch = peigh_bloch(hkgen,[[k,0.,0.] for k in klist]) # batched eigh
  for ik,k in enumerate(klist): # loop over kpoints
    jk = fj([k,0.,0.]) # get current operator
    evals,evecs = es_batch[ik],ws_batch[ik] # eigenvectors and eigenvalues
    evecs = np.transpose(evecs) # transpose eigenvectors
    for (e,w) in zip(evals,evecs): # do the loop
        waw = braket_wAw(w,jk).real # product
        rows.append([k,e,waw])
  return _write_band_rows(rows,write)


def _write_band_rows(rows,write):
  """Write the rows of a band structure to BANDS.OUT if write, and return
  them as columns"""
  rows = np.real(np.array(rows,dtype=complex))
  if write:
    fo = open("BANDS.OUT","w")
    for row in rows: fo.write("    ".join([str(x) for x in row])+"\n")
    fo.close()
  return rows.T









def ket_Aw(A,w):
  return A@w




def get_bands(self,**kwargs):
    """Compute n-dimensional bandstructures"""
    if self.non_hermitian: # non Hermitian Hamiltonians
        from .nonhermitiantk.nhmethods import get_bands as get_bands_NH
        return get_bands_NH(self,**kwargs)
    else: # for hermitian Hamiltonians
        return get_bands_nd(self,**kwargs)




@keywords.renamed_keywords(silent=keywords.silent_alias)
def get_bands_nd(h,kpath=None,operator=None,num_bands=None,
                    callback=None,central_energy=0.0,nk=400,
                    ewindow=None,
                    output_file="BANDS.OUT",write=None,
                    verbose=False,solver=None):
    """
    Get an n-dimensional bandstructure

    operator: None, a single operator spec, or a list of operator specs
        (each spec may be a string name, matrix, Operator instance, or
        callable, exactly as accepted for a single operator). If a list is
        given, the expectation value of every operator is computed for each
        eigenstate, and the returned array gains one extra row per operator
        (k, e, c1, c2, ...) instead of just (k, e, c). Inside a degenerate
        level the first operator fixes the basis and the next ones split
        what it leaves degenerate (operatortk.degenerate.resolve), and every
        operator is evaluated on that one basis. Two separate calls fix the
        basis each with their own operator, so their values cannot be
        paired state by state inside a level: give the operators as a list.

    ewindow: None, or a callable taking an energy and returning whether to
        keep that band. Applied on every code path (with and without an
        operator, batched or not); the callback, if any, still sees the
        full unfiltered set of energies at each k-point.

    solver: with num_bands, the solver of algebra.partial_eigh, one of
        algebratk.krylov.get_solver_names(). None is the default one
        (ARPACK with shift-invert), and "dacp" needs no factorization,
        for a hundred bands or more of a large system.
    """
    if solver is not None and num_bands is None:
        raise ValueError("solver="+repr(solver)+" chooses how num_bands "
                "bands are computed, and needs num_bands")
    silent = not verbose # print the progress if verbose
    write = filewrite.resolve(write,True) # the call, else the global switch
    if num_bands is not None:
      # ARPACK finds at most N-2 eigenpairs of a complex N x N matrix
      # (eigsh hands a complex one to eigs, which needs k<N-1), so
      # N-1 bands used to get past this and raise TypeError there
      if num_bands>=(h.intra.shape[0]-1): num_bands=None
    if isinstance(operator,(list,)):
        operator = [h.get_operator(o) for o in operator]
    elif operator is not None: operator = h.get_operator(operator)
    if isinstance(operator,(list,)): num_waw = len(operator)
    else: num_waw = 1 # number of operator expectation values per band
    if num_bands is None: # all the bands
      if operator is not None:
        def diagf(m): # diagonalization routine
            return algebra.eigh(m) # all eigenvals and eigenfuncs
      else:
        def diagf(m): # diagonalization routine
            return algebra.eigvalsh(m) # all eigenvals
    else: # using arpack
      h = h.copy()
      h.turn_sparse() # sparse Hamiltonian
      def diagf(m):
        # partial_eigh: the levels nearest to central_energy, whole when
        # they are degenerate, with orthonormal eigenvectors, which an
        # operator weight summed over a degenerate level needs
        eig,eigvec = algebra.partial_eigh(m,num_bands,sigma=central_energy,
                solver=solver)
        if operator is None: return eig
        else: return (eig,eigvec)
    # open file and get generator
    hkgen = h.get_hk_gen() # generator hamiltonian
    kpath = h.geometry.get_kpath(kpath,nk=nk,write=write) # generate kpath
    ncols = 2+num_waw if operator is not None else 2 # k, e, (operators)
    def kes2rows(k,es):
      """Pack a k-point's energies into output rows, dropping the bands
      that the energy window rejects"""
      if callable(ewindow): es = np.array([e for e in es if ewindow(e)])
      out = np.empty((len(es),ncols))
      out[:,0] = k
      out[:,1] = es
      return out
    oplist = operator if isinstance(operator,list) else [operator]
    from .operatortk import degenerate
    def expectation(A,ws,k):
      """<w|A|w> for every eigenvector w, the columns of ws"""
      return A.expectation_columns(ws,k=kpath[k])
    def operator_rows(k,es,ws):
      """Rows [k_index, energy, expectation values...] of a k-point, from
      its energies and its eigenvectors as columns"""
      # every degenerate level in the basis its operators fix, the same
      # whatever basis the diagonalization returned inside the level
      ws = degenerate.resolve(oplist,es,np.asarray(ws),k=kpath[k])
      if callback is not None: callback(k,es,ws.T) # the full set, as rows
      if callable(ewindow): # drop the bands outside the energy window
        keep = np.array([bool(ewindow(e)) for e in es],dtype=bool)
        es,ws = np.asarray(es)[keep],ws[:,keep]
      out = np.empty((len(es),ncols))
      out[:,0] = k
      out[:,1] = es
      for (i,A) in enumerate(oplist): out[:,2+i] = expectation(A,ws,k)
      return out
    def getek(k):
      """Compute this k-point, returning a numpy array with one row per
      band: [k_index, energy, (operator expectation values...)]"""
      hk = hkgen(kpath[k]) # get hamiltonian
      if operator is None:
        es = diagf(hk)
        es = np.sort(es) # sort energies
        if callback is not None: callback(k,es) # call the function
        return kes2rows(k,es)
      else:
        es,ws = diagf(hk)
        return operator_rows(k,es,ws)
    ### Now evaluate the function
    from . import parallel
    if num_bands is None and not h.is_sparse:
      # common case (every band of a dense Hamiltonian): batch the H(k)
      # into numba eigh calls instead of pcall-ing a solver per k-point,
      # one piece of the path at a time so that the stack of H(k) (and of
      # eigenvectors) stays bounded however big the cell
      from .htk.eigenvectors import peigvalsh_bloch,peigh_bloch,bloch_chunks
      esk = [] # list of per-k arrays, one row per band
      if operator is None:
        es_batch = np.sort(peigvalsh_bloch(hkgen,kpath),axis=1) # (nk,n)
        for k in range(len(kpath)):
          es = es_batch[k]
          if callback is not None: callback(k,es) # call the function
          esk.append(kes2rows(k,es))
      else:
        for c in bloch_chunks(hkgen,kpath): # one piece of the path
          es_batch,ws_batch = peigh_bloch(hkgen,kpath[c]) # ascending
          for (j,k) in enumerate(range(len(kpath))[c]):
            esk.append(operator_rows(k,es_batch[j],ws_batch[j]))
    else:
      esk = parallel.pcall(getek,range(len(kpath))) # compute all
    esk = np.concatenate(esk,axis=0) if len(esk)>0 else np.empty((0,ncols))
    if write:
      with open(output_file,"w") as f: np.savetxt(f,esk) # write in file
  #  print("\nBANDS finished")
    return esk.T # return data



def smalleig(m,numw=10,evecs=False,e0=0.):
  """
  The numw eigenvalues nearest to e0, and with evecs=True the
  eigenvectors as rows, as algebra.smalleig
  """
  return algebra.smalleig(m,numw=numw,evecs=evecs,e0=e0)


@keywords.renamed_keywords(info='verbose')
def lowest_bands(h,nkpoints=100,nbands=10,operator = None,
                   verbose=False,kpath = None,discard=None,write=None):
  """
  Returns the lowest eigenvaleus of the system
  """
  info = verbose # print the progress
  write = filewrite.resolve(write,True) # the call, else the global switch
  from scipy.sparse import csc_matrix
  if kpath is None: 
    # nkpoints used to be declared and never read, so the path length was
    # klist.default's own default whatever was asked for
    k = klist.default(h.geometry,nk=nkpoints,write=write) # default path
  else: k = kpath
  import gc # garbage collector
  rows = [] # k index, energy and the operator if any
  if operator is None: # if there is not an operator
    if h.dimensionality==0:  # dot
      eig,eigvec = algebra.partial_eigh(csc_matrix(h.intra),nbands,
              sigma=0.0)
      eigvec = eigvec.transpose() # transpose
      iw = 0
      for i in range(len(eig)):
        if discard is not None: # use the function
          v = eigvec[i] # eigenfunction
          if discard(v): continue
        rows.append([iw,eig[i]])
        iw += 1 # increase counter
    elif h.dimensionality>0: 
      hkgen = h.get_hk_gen() # get generator
      for (jk,ik) in enumerate(k):  # ribbon
        hk = hkgen(ik) # get hamiltonians
        gc.collect() # clean memory
        eig = algebra.partial_eigh(hk,nbands,sigma=0.0,
                return_eigenvectors=False)
        del hk # clean hk
        for e in eig: rows.append([jk,e]) # the index, the k-vector used to
                        # be written whole, brackets and all
        if info:  print("Done",ik,end="\r")
    else: # ups
      raise ValueError("the Hamiltonian must have a non-negative "
              "dimensionality")
  else:  # if there is an operator
    if h.dimensionality!=1: # it used to return an empty array silently
      raise NotImplementedError("lowest_bands with an operator is only "
              "implemented for 1d Hamiltonians, got dimensionality "
              +str(h.dimensionality)+"; use h.get_bands(operator=..., "
              "num_bands=...) instead")
    if h.dimensionality==1:
      hkgen = h.get_hk_gen() # get generator
      # a name, a matrix or an Operator, as get_bands takes them; the raw
      # argument went to braket_wAw, which takes a matrix only
      operator = h.get_operator(operator)
      for (jk,ik) in enumerate(k):
        hk = hkgen(ik) # get hamiltonians
        eig,eigvec = algebra.partial_eigh(hk,nbands,sigma=0.0)
        eigvec = eigvec.transpose() # tranpose the matrix
        if info:  print("Done",ik,end="\r")
        for (e,v) in zip(eig,eigvec): # loop over eigenvectors
          rows.append([jk,e,operator.braket(v,k=ik).real])
  return _write_band_rows(rows,write)




def get_bands_map(h,n=0,**kwargs):
    """Get a 2d map of the band structure"""
    hk = h.get_hk_gen() # Hamiltonian generator
    def f(k):
        e = algebra.eigvalsh(hk(k))[n]
        return e
    from .spectrum import reciprocal_map
    return reciprocal_map(h,f,filename="BANDS_2D.OUT",**kwargs) 

