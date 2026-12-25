from .. import filewrite
from .. import keywords
import numpy as np
import scipy.sparse.linalg as slg
from .. import algebra,operators
from ..algebra import braket_wAw
from ..operatortk import degenerate
from ..topologytk.green import scaled_energy

# workaround for non hermitian Hamiltonians

# same values as in the Hermitian bandstructure.py, whose arpack branch
# this one is a copy of


@keywords.renamed_keywords(silent=keywords.silent_alias)
def get_bands_nd(h,kpath=None,operator=None,num_bands=None,
                    callback=None,central_energy=0.0,nk=400,
                    ewindow=None,eigmode="complex",biorthogonal=False,
                    output_file="BANDS.OUT",write=None,
                    verbose=False):
    """
    Get an n-dimensional bandstructure

    operator: None, a single operator spec, or a list of operator specs
        (each spec may be a string name, matrix, Operator instance, or
        callable, exactly as accepted for a single operator). If a list is
        given, the expectation value of every operator is computed for each
        eigenstate, and the returned array gains one extra row per operator
        (k, e, c1, c2, ...) instead of just (k, e, c).

    write/output_file: as in the Hermitian get_bands_nd. The eigenvalues
        are complex here, so with eigmode="complex" the file carries the
        real and the imaginary part in two columns (k, Re e, Im e, ...)
        rather than dropping half of the eigenvalue; with eigmode="real"
        or "imag" it carries the single part that was asked for.

    ewindow: None, or a callable taking the complex energy and returning
        whether to keep it, with and without an operator.

    biorthogonal: how an operator weighs each eigenstate. False (the
        default) takes the right eigenvector alone, <R_n|A|R_n>/<R_n|R_n>,
        which is real for a Hermitian A. True takes the left eigenvector
        too, <L_n|A|R_n>/<L_n|R_n>, which is complex in general, and whose
        sum over the states is Tr A exactly; it is the weight that the
        Green's function (w - H)^-1 = sum_n |R_n><L_n|/(w - E_n) gives
        each pole. The left eigenvectors are taken as the rows of R^-1, R
        the matrix of right eigenvectors, which keeps them biorthonormal to
        the right ones inside a degenerate level as well; close to an
        exceptional point R is ill conditioned and these weights grow
        large and cancel between the states that coalesce.
    """
    silent = not verbose # print the progress if verbose
    write = filewrite.resolve(write,True) # the call, else the global switch
    if biorthogonal and num_bands is not None:
        raise NotImplementedError("the biorthogonal weights need every "
                "left eigenvector, which the ARPACK path (num_bands) does "
                "not compute; leave num_bands out")
    if num_bands is not None:
      # ARPACK's eigs finds at most N-2 eigenpairs of an N x N matrix
      # (it needs k<N-1), so N-1 bands used to get past this and raise
      # TypeError there
      if num_bands>=(h.intra.shape[0]-1): num_bands=None
    if isinstance(operator,(list,)):
        operator = [h.get_operator(o) for o in operator]
    elif operator is not None: operator = h.get_operator(operator)
    if num_bands is None: # all the bands
      if operator is not None: 
        def diagf(m): # diagonalization routine
            return algebra.eig(m) # all eigenvals and eigenfuncs
      else: 
        def diagf(m): # diagonalization routine
            return algebra.eigvals(m) # all eigenvals and eigenfuncs
    else: # using arpack
      h = h.copy()
      h.turn_sparse() # sparse Hamiltonian
      def diagf(m):
        from ..algebratk import krylov
        eig,eigvec = krylov.eigs(m,num_bands,sigma=central_energy)
        if operator is None: return eig
        else: return (eig,eigvec)
    # open file and get generator
    hkgen = h.get_hk_gen() # generator hamiltonian
    scale = scaled_energy(h,1.) # of the degenerate levels
    kpath = h.geometry.get_kpath(kpath,nk=nk) # generate kpath
    def getek(k):
      """Compute this k-point"""
      out = [] # output list
      hk = hkgen(kpath[k]) # get hamiltonian
      if operator is None: # just compute the energies
        es = diagf(hk)
        es = np.sort(es) # sort energies
        for e in es:  # loop over energies
            if callable(ewindow) and not ewindow(e): continue
            out.append([k,e])
        if callback is not None: callback(k,es) # call the function
      else:
        es,ws = diagf(hk)
        ops = operator if isinstance(operator,(list,)) else [operator]
        # the degenerate levels, with orthonormal vectors
        ws,levels = orthonormal_levels(hk,es,ws,return_levels=True,
                scale=scale)
        if biorthogonal: # <L_n|A|R_n>, the left vectors the rows of R^-1
            rinv = algebra.inv(algebra.todense(ws)) # biorthonormal to R
            # every level in the basis that diagonalizes L A R, so that
            # the weights do not depend on the basis eig returned
            ws,rinv = degenerate.resolve_biorthogonal(ops,levels,ws,rinv,
                    k=kpath[k],es=es)
            wlr = [biorthogonal_weights(A,ws,rinv,kpath[k]) for A in ops]
        else: # <R|A|R> in the basis the operators fix
            ws = degenerate.resolve(ops,es,ws,k=kpath[k],levels=levels)
        ws = ws.transpose() # transpose eigenvectors
        def evaluate(w,k,A): # evaluate the operator
            if type(A)==operators.Operator:
                waw = A.braket(w,k=kpath[k]).real
            elif callable(A):  
              try: waw = A(w,k=kpath[k]) # call the operator
              except: 
                print("Check out the k optional argument in operator")
                waw = A(w) # call the operator
            else: waw = braket_wAw(w,A).real # calculate expectation value
            return waw # return the result
        for (n,(e,w)) in enumerate(zip(es,ws)):  # loop over waves
            if callable(ewindow):
                if not ewindow(e): continue # skip iteration
            if biorthogonal: waws = [wA[n] for wA in wlr]
            elif isinstance(operator, (list,)): # input is a list
                waws = [evaluate(w,k,A) for A in operator]
            else: waws = [evaluate(w,k,operator)]
            oi = [k,e] # create list
            for waw in waws:  oi.append(waw) # add this one
            out.append(oi) # store
        # callback function in each iteration
        if callback is not None: callback(k,es,ws) # call the function
      return out # return string
    if True:
      esk = [] # empty list
      for k in range(len(kpath)): # loop over kpoints
        ek = getek(k)
        esk += ek # add lists
    if len(esk)==0: # no energy inside the window
        nops = len(operator) if isinstance(operator,(list,)) else 1
        if operator is None: nops = 0
        esk = np.empty((0,2+nops),dtype=np.complex128)
    esk = np.array(esk).T
    if eigmode=="complex": pass # full eigenvalue
    elif eigmode=="real": esk[1] = esk[1].real # real part of eigenvalue
    elif eigmode=="imag": esk[1] = esk[1].imag # imag part of eigenvalue
    else:
      raise ValueError("unknown eigmode; the accepted ones are 'complex', "
              "'real' and 'imag'")
    if write: # write the bands, as the Hermitian get_bands_nd does
      out = esk.real # kpoint index, energy and operator expectation values
      if eigmode=="complex": # keep the imaginary part, in its own column
          out = np.concatenate([out[0:2],[esk[1].imag],out[2:]])
      with open(output_file,"w") as f: np.savetxt(f,out.T) # write in file
    return esk




def biorthogonal_weights(A,R,rinv,k):
    """The biorthogonal weights (R^-1 A R)_nn of the operator A on the
    eigenstates whose right eigenvectors are the columns of R, rinv being
    R^-1, whose rows are the left eigenvectors normalized to <L_n|R_n>=1"""
    if isinstance(A,operators.Operator): AR = A(R,k=k) # A on every column
    elif callable(A): AR = A(R,k=k)
    else: AR = A@R # a matrix
    AR = np.asarray(algebra.todense(AR))
    return np.sum(np.asarray(rinv)*AR.T,axis=1) # the diagonal of R^-1 A R



def orthonormal_levels(m,es,vs,tol=1e-10,return_levels=False,scale=1.):
    """Right eigenvectors that are orthonormal inside every degenerate
    level of m that has a basis of them.

    scipy's eig, dense or ARPACK, returns some basis of a degenerate
    eigenspace, not an orthonormal one, so that the right eigenvector weights <R|A|R>/<R|R>
    of a level added up to more or less than its weight, Tr of A on the
    eigenspace: in the Hermitian limit a level of weight 4 came out 4.17.
    Any combination of the vectors of a level is an eigenvector too, so
    they are replaced by an orthonormal basis of their span, which leaves
    the weight of the level independent of the basis. This is done only
    where the new vectors are still eigenvectors: at an exceptional point
    the vectors that eig returns for the coalescing states are nearly
    parallel, and an orthonormal basis of their span is not made of
    eigenvectors, so such a level is left as it is. m is dense or sparse, and
    scale the energy scale of the Hamiltonian it comes from, in which the
    error tol of the energies is measured"""
    es = np.asarray(es) ; vs = np.array(vs)
    scale = max(scale,np.max(np.abs(es),initial=0.))
    done = np.zeros(len(es),dtype=bool)
    levels = [] # the levels made orthonormal, for return_levels
    for i in range(len(es)):
        if done[i]: continue
        level = np.where(np.abs(es-es[i])<tol*scale)[0] # this level
        done[level] = True
        if len(level)<2: continue # nothing to orthonormalize
        q = np.linalg.qr(vs[:,level])[0] # orthonormal basis of the span
        e0 = np.mean(es[level])
        if np.max(np.abs(m@q - e0*q))<1e-8*scale:
            vs[:,level] = q
            levels.append(list(level))
    if return_levels: return vs,levels
    return vs
