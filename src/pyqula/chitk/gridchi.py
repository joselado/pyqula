"""The Lindhard sum of chitk.chiAB.chiAB_q on the uniform k-mesh
(integration="grid", imode="mesh"), on the CPU.

For every k of the mesh, every pair of states a (at k) and b (at k+q)
contributes

    (f_a - f_b) <a|A_i|b><b|B_j|a> / (e_a - e_b - omega + i*delta)

with the degenerate pair rule of chiAB.lindhard_pair. Four things make
this route cheap.

- The bands at k come from one diagonalization of the mesh, a
  chitk.simplexchi.MeshEigen, which every q of the local response shares,
  and which a scan over a q-path shares too. For a q on the mesh the bands
  at k+q are those of the mesh, reindexed (simplexchi.mesh_shift), so the
  local response diagonalizes nk^dim times instead of 2 nk^(2 dim).
- A site projector times a local operator has only the rows of its site,
  so the matrix elements <a|A_i|b> take 2 r n^2 operations per operator
  and k-point instead of 2 n^3 (simplexchi._sandwich).
- The trace over the operators sums the products <a|A_i|b><b|B_i|a> over i
  before the frequencies, so one number per pair of states is contracted.
- The sum over the pairs is a matrix product, as in chitk/chijax.py and
  chitk/pairchi.py: the pairs that contribute, gathered over a batch of
  k-points, give X[(i,j),p] = <a|A_i|b><b|B_j|a> and
  D[p,omega] = fac_p/(de_p - omega + i*delta), and the response is X @ D.
"""
import numpy as np
from .. import parallel

_BATCH_ENTRIES = 2**22 # complex entries held at once by one batch, about
# 64 MB in double precision, for the matrix elements and for the products


def occupations(es,T):
    """Fermi-Dirac occupations at temperature T, in the tanh form, which
    does not overflow at low temperature; a step at zero energy for T=0"""
    es = np.asarray(es,dtype=np.float64)
    if T<=0.: return np.where(es<0.,1.0,0.0)
    return 0.5*(1. - np.tanh(0.5*es/T))


def lindhard_factors(es1,es2,T,delta,fdeg=1.0):
    """(fac, de), the occupation factors and the energy differences of
    every pair (a,b), es1 and es2 of shape (...,n): fac = f_a - f_b and
    de = e_a - e_b, of shape (...,n,n). A degenerate pair,
    |e_a - e_b| < chiAB.DEGENERATE_TOL, gets the factor
    degenerate_factor(f'(e_a),delta)*fdeg and de = 0, the rule of
    chiAB.lindhard_pair (see there for the physics). At T=0 the
    occupations are a step and f' = 0. The term of a pair is
    lindhard_terms(fac,de,omega,delta)"""
    from .chiAB import DEGENERATE_TOL
    o1 = occupations(es1,T)
    o2 = occupations(es2,T)
    fac = (o1[...,:,None] - o2[...,None,:]).astype(np.complex128)
    de = np.asarray(es1)[...,:,None] - np.asarray(es2)[...,None,:]
    deg = np.abs(de)<DEGENERATE_TOL
    if np.any(deg):
        if T>0.: fp = -o1*(1. - o1)/T # derivative of the Fermi function
        else: fp = np.zeros(o1.shape)
        fd = degenerate_factor(fdeg*fp,delta)
        fac[deg] = np.broadcast_to(fd[...,:,None],fac.shape)[deg]
        de[deg] = 0.
    return fac,de


def degenerate_factor(fp,delta):
    """The factor of a degenerate pair whose Fermi function has the
    derivative fp: i*delta*f', so that i*delta*f'/(i*delta - omega) is its
    term, and f' itself at delta=0, where lindhard_terms takes the limit
    delta -> 0 of that term"""
    return fp if delta==0. else 1j*delta*fp


def contributing_pairs(fac,delta):
    """The mask of the pairs a kernel keeps: |fac| of at least
    chiAB.PAIR_TOL*delta, a bound on what the others contribute, and not
    exactly zero, which is what remains of the rule at delta=0"""
    from .chiAB import PAIR_TOL
    return (np.abs(fac)>=PAIR_TOL*delta) & (fac!=0.)


def lindhard_terms(fac,de,omega,delta):
    """fac/(de - omega + i*delta), the Lindhard term of the pairs of
    lindhard_factors at the frequencies omega, all broadcast together. At
    delta=0 a degenerate pair, the only one with de=0, takes the limit
    delta -> 0 of f'*i*delta/(i*delta - omega): f' at omega=0 and zero at
    any other frequency. A frequency equal to the energy difference of any
    other pair is a pole there"""
    den = de - omega + 1j*delta
    if delta!=0.: return fac/den
    deg = de==0.
    return np.where(deg,fac*(omega==0.),fac/np.where(deg,1.,den))


def operator_rows(ops):
    """The operators ops, an array (c,n,n), restricted to their nonzero
    rows, in the form simplexchi._sandwich takes"""
    from .simplexchi import _nonzero_rows
    ops = np.asarray(ops,dtype=np.complex128)
    nz = np.any(ops!=0.,axis=2)
    return _nonzero_rows(ops,nz,np.arange(len(ops)))


def site_rows(h,A):
    """The operators P_i A of every site i, P_i the projector onto its
    orbitals, in the form of operator_rows: the rows of the matrix A that
    belong to the site"""
    A = np.asarray(A,dtype=np.complex128)
    n,nsites = A.shape[0],len(h.geometry.r)
    return (np.arange(n).reshape(nsites,-1),
            A.reshape(nsites,n//nsites,n))


def dense_operators(rows):
    """The array (c,n,n) of the operators that site_rows gives by their
    rows"""
    rows,sub = rows
    out = np.zeros((len(sub),sub.shape[2],sub.shape[2]),dtype=np.complex128)
    out[np.arange(len(sub))[:,None],rows] = sub
    return out


def _contract(TA,TB,fac,de,energies,delta,diagonal,cdtype,out):
    """Add sum_p TA[i,p] TB[j,p] fac_p/(de_p - omega + i*delta) to
    out[omega,i,j], or to out[omega,i] with j=i when diagonal, in chunks
    of pairs that keep the products within _BATCH_ENTRIES"""
    ni,nj,nw = TA.shape[0],TB.shape[0],len(energies)
    width = ni if diagonal else ni*nj
    step = max(1,_BATCH_ENTRIES//max(width,nw))
    for p0 in range(0,TA.shape[1],step):
        sl = slice(p0,p0+step)
        # the denominators in double precision, then rounded: de - omega
        # is a near cancellation right where the response is large
        D = lindhard_terms(fac[sl,None],de[sl,None],energies[None,:],delta
                ).astype(cdtype) # (p,w)
        if diagonal:
            X = TA[:,sl]*TB[:,sl] # (i,p)
            out += (X@D).T
        else:
            X = (TA[:,None,sl]*TB[None,:,sl]).reshape(ni*nj,-1)
            out += (X@D).T.reshape(nw,ni,nj)
    return out


def kernel(U1,E1,U2,E2,energies,rowsA,rowsB,T,delta,fdeg=1.0,
        mode="matrix",cdtype=np.complex128,out=None):
    """The Lindhard sum over a batch of k-points, added to out and
    returned: out[omega,i,j] for mode="matrix", its diagonal out[omega,i]
    for "diagonal" and the sum of the diagonal out[omega] for "trace" gains
    sum_k sum_ab (f_a - f_b) <a|A_i|b><b|B_j|a>/(e_a - e_b - omega + i*delta)
    with a the states at k (eigenvectors U1[k] as columns, energies E1[k])
    and b those at k+q (U2, E2). rowsA and rowsB are the operators given
    by their nonzero rows (operator_rows). Pairs that contribute nothing
    are skipped (contributing_pairs). For the trace the operators go in
    blocks, so that a large cell holds the matrix elements of a few of
    them at a time"""
    from .simplexchi import _sandwich
    rA,sA = rowsA
    rB,sB = rowsB
    ni,nj = len(sA),len(sB)
    nw = len(energies)
    if out is None:
        shape = {"matrix":(nw,ni,nj),"diagonal":(nw,ni),"trace":(nw,)}
        out = np.zeros(shape[mode],dtype=np.complex128)
    fac,de = lindhard_factors(E1,E2,T,delta,fdeg) # (k,n,n)
    idx = np.flatnonzero(contributing_pairs(fac,delta)) # the pairs kept
    if len(idx)==0: return out
    fac,de = fac.ravel()[idx],de.ravel()[idx]
    energies = np.asarray(energies,dtype=np.float64)
    def elements(sl): # of the operators sl, <a,k|A_i|b,k+q> as [k,i,a,b]
        MA = _sandwich(U1,rA[sl],sA[sl],U2) # and <b,k+q|B_j|a,k> as
        MB = _sandwich(U2,rB[sl],sB[sl],U1) # [k,j,b,a]
        return MA,np.swapaxes(MB,2,3)
    def gather(M): # the pairs kept, as [i,p]
        return np.swapaxes(M,0,1).reshape(M.shape[1],-1)[:,idx].astype(cdtype)
    if mode!="trace":
        MA,MB = elements(slice(None))
        acc = np.zeros(out.shape,dtype=cdtype)
        _contract(gather(MA),gather(MB),fac,de,energies,delta,
                mode=="diagonal",cdtype,acc)
        out += acc
        return out
    step = max(1,_BATCH_ENTRIES//(2*E1.size*E1.shape[1])) # operators at once
    S = 0. # sum_i <a|A_i|b><b|B_i|a> as [k,a,b]
    for i in range(0,ni,step):
        MA,MB = elements(slice(i,i+step))
        S = S + np.sum(MA*MB,axis=1)
    S = gather(S[:,None]) # the one component left, against B = 1
    _contract(S,np.ones_like(S),fac,de,energies,delta,True,cdtype,
            out[:,None])
    return out


def _batch_size(n,ni,nj):
    """k-points per batch, so that the matrix elements of one batch hold
    about _BATCH_ENTRIES entries"""
    return max(1,_BATCH_ENTRIES//max(1,(ni + nj)*n*n))


def scalar_nk(nk):
    """nk as one integer when it is one number, or the same number in every
    direction; None for a mesh with different numbers per direction, which
    MeshEigen and mesh_shift do not take"""
    nks = np.asarray(nk).ravel()
    if len(nks)==0: return None
    if np.all(nks==nks[0]) and float(nks[0]).is_integer(): return int(nks[0])
    return None


def _dense(h):
    return h.get_dense() if h.is_sparse else h


def mesh_points(h,nk):
    """The k-points of mesh_bands, in its order"""
    from ..dostk.simplexdos import uniform_mesh
    nks = scalar_nk(nk)
    if nks is None: return np.array(h.geometry.get_kmesh(nk=nk),
                                    dtype=np.float64)
    return uniform_mesh(h.dimensionality,nks)


def cache_fits(h,nk):
    """Whether the eigenpairs of the whole mesh, the cache a MeshEigen
    keeps (energies and eigenvectors), fit simplexchi.max_memory_gb, the
    one memory budget of the shared diagonalization. A finer mesh is
    summed without the cache, each batch of k-points diagonalized at k and
    at k+q on its own, as before the cache existed, with the memory of one
    batch only"""
    from . import simplexchi
    nks = scalar_nk(nk)
    if nks is None: return False
    n = h.intra.shape[0]
    npoints = nks**h.dimensionality
    return npoints*n*(16*n + 8) <= simplexchi.max_memory_gb*1e9


def path_eigen(h,nk):
    """A MeshEigen of h and nk for the scans over a q-path, whose k side
    is the same at every q, or None: when it does not fit the memory
    budget (cache_fits), with the process pool of parallel.set_cores on
    the CPU (which would pickle it into every task; on the GPU the scans
    stay in one process), or for nk with different numbers per direction"""
    from .. import gpu
    from .. import parallel as par
    pool = par.cores>1 and not gpu.get_gpu()
    if pool or not cache_fits(h,nk): return None
    from .simplexchi import MeshEigen
    return MeshEigen(h,scalar_nk(nk))


def mesh_bands(h,q,nk,eigen=None,batch=None):
    """The k-mesh of the grid sum with the bands at k and k+q:
    (nkpoints, batches), batches() yielding (i0, E1, U1, E2, U2) for the
    batch of k-points that starts at i0, energies and eigenvectors (as
    columns) at k and at k+q. The mesh is that of klist.kmesh, in its
    order (simplexchi's uniform_mesh for nk one number).

    With eigen, a MeshEigen of h and nk, the bands at k come from its one
    diagonalization of the mesh, and for a q on the mesh those at k+q too,
    reindexed (simplexchi.mesh_shift). Without eigen one is built for
    this call when the mesh fits the memory budget (cache_fits), so a q on
    the mesh diagonalizes once per k-point. The bands at k+q of a q off
    the mesh are diagonalized batch by batch and never kept, and a mesh
    above the budget is diagonalized batch by batch at k and at k+q, so
    that the memory is that of one batch"""
    from .simplexchi import MeshEigen, mesh_shift, _eigen
    hd = _dense(h)
    hkgen = hd.get_hk_gen()
    n = hd.intra.shape[0]
    q = np.asarray(q,dtype=np.float64)
    if batch is None: batch = max(1,min(2**14,2**22//(n*n)))
    nks = scalar_nk(nk)
    if eigen is not None:
        if nks is None:
            raise ValueError("eigen, the shared diagonalization of the "
                    "mesh, needs nk as one number, got nk="+str(nk))
        eigen.check(h,nks)
    ks = mesh_points(h,nk)
    nkp = len(ks)
    if eigen is None and cache_fits(h,nk): eigen = MeshEigen(h,nks)
    def diag(kk): # the bands of the points kk, batch by batch
        return _eigen(hkgen,kk,batch,True)
    if eigen is None: # no cache: k and k+q batch by batch
        def batches():
            for (i0,(e1,u1)),(_,(e2,u2)) in zip(diag(ks),
                                                diag(ks + q[None,:])):
                yield i0,e1,u1,e2,u2
        return nkp,batches
    E1,U1 = eigen.get(batch)
    dim = h.dimensionality
    # a 0d Hamiltonian has a single point, where q changes nothing
    perm = np.zeros(1,dtype=np.int64) if dim==0 else mesh_shift(q,dim,nks)
    def at_k(): # (i0, E, U) at k, from the cache
        if U1 is not None:
            for i0 in range(0,nkp,batch):
                yield i0,E1[i0:i0+batch],U1[i0:i0+batch]
        else: # the eigenvectors of the given eigen did not fit
            for i0,(_,u1) in diag(ks):
                yield i0,E1[i0:i0+len(u1)],u1
    def batches():
        if perm is None: # k+q off the mesh, diagonalized and dropped
            for (i0,e1,u1),(_,(e2,u2)) in zip(at_k(),diag(ks + q[None,:])):
                yield i0,e1,u1,e2,u2
        elif U1 is not None: # k+q on the mesh, from the cache
            for i0,e1,u1 in at_k():
                p = perm[i0:i0+len(e1)]
                yield i0,e1,u1,E1[p],U1[p]
        else:
            for (i0,e1,u1),(_,(_,u2)) in zip(at_k(),diag(ks[perm])):
                yield i0,e1,u1,E1[perm[i0:i0+len(e1)]],u2
    return nkp,batches


def chi_grid(h,q,energies,nk,rowsA,rowsB,T,delta,mode="matrix",fdeg=1.0,
        cdtype=np.complex128,occupations=None,eigen=None):
    """The response of chiAB_q with integration="grid" and imode="mesh" on
    the CPU, for the operators rowsA and rowsB given by their rows
    (operator_rows, site_rows), in its layout: (energies, out) with out of
    shape
    (nomega,ni,nj) for mode="matrix", (nomega,ni) for "diagonal" and
    (nomega,) for "trace", the mean over the operators. occupations and
    eigen as in chiAB_q"""
    energies = np.asarray(energies,dtype=np.float64)
    ni,nj = len(rowsA[1]),len(rowsB[1])
    if mode!="matrix" and ni!=nj:
        raise ValueError("mode='"+mode+"' needs as many A as B operators, "
                "got "+str(ni)+" and "+str(nj))
    batch = _batch_size(h.intra.shape[0],ni,nj)
    parallel.set_num_threads()
    nkp,batches = mesh_bands(h,q,nk,eigen=eigen,batch=batch)
    out = None
    for i0,E1,U1,E2,U2 in batches():
        if occupations is not None: # the levels of the loop, see chiAB_q
            E1 = occupations.energies(E1,T)
            E2 = occupations.energies(E2,T)
        out = kernel(U1,E1,U2,E2,energies,rowsA,rowsB,T,delta,
                fdeg=fdeg,mode=mode,cdtype=cdtype,out=out)
    out = out/nkp # the mean over the mesh
    if mode=="trace": out = out/ni # and over the operators
    return energies,out
