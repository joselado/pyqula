from .. import filewrite
from .. import keywords

# how the spectral weight is computed (mode=) and sampled (backend=)
_FS_MODES = ("full","eigen","lowest","det")
_FS_BACKENDS = ("grid","qtci")
import numpy as np
from .. import algebra
from .. import parallel
from ..operatortk import degenerate


@keywords.renamed_keywords(info='verbose')
def fermi_surface(h,write=None,output_file="FERMI_MAP.OUT",
                    e=0.0,nk=50,nsuper=1,reciprocal=True,
                    k0 = np.array([0.,0.]),
                    delta=None,refine_delta=1.0,operator=None,
                    mode='eigen',num_waves=10,verbose=False,
                    primal_mesh=False,
                    backend="grid",tolerance=1e-3,**qtci_kwargs):
    """Calculates the Fermi surface of a 2d system.

    e: the energy of the Fermi surface, a number, or a list of energies.
    With a list, the Hamiltonian is diagonalized once per kpoint for all
    of them, and the weight comes back with one column per energy, shape
    (nk*nk,len(e)).

    mode: how the weight sum_n <n|A|n> delta/((e-E_n)^2+delta^2) is
    computed. "eigen" diagonalizes every H(k) in batches. "full" inverts
    e+i delta-H(k). "lowest" takes the num_waves states nearest to the
    energy (the middle of the window for a list), and is meant for a
    large sparse Hamiltonian. "det" returns 1/(|det(H(k)-e)|+delta), an
    indicator of the Fermi surface on another scale than the other modes,
    and takes no operator.

    backend: "grid" (default) evaluates the spectral weight at every point
    of the nk x nk mesh. "qtci" instead uses qutecipy's quantics tensor
    cross interpolation (QTCI): kx and ky are each encoded as R=ceil(log2(nk))
    bits, so the BZ mesh becomes a tensor with 2*R small (dimension-2) legs
    instead of 2 big (dimension-nk) legs. A plain 2-leg TCI on the raw mesh
    gains nothing (a full pivot search over a 2-leg tensor already has to
    scan the whole matrix), but pivot search over many small legs is cheap,
    so this quantics encoding is what actually lets TCI skip most of the
    nk x nk diagonalizations -- worthwhile once nk is large and the Fermi
    surface is reasonably smooth/compressible; a very jagged, near-full-rank
    surface will gain little and just pay the TCI overhead. The quantics
    mesh is internally rounded up to the nearest power of two (2**R); if
    nk isn't already one, the reconstructed mesh is interpolated back down
    to the exact nk x nk grid the caller asked for, so the returned
    (kx,ky,kdos) always matches the "grid" backend's shape/coordinates.
    With a list of energies, one interpolation is done per energy.

    primal_mesh: for a supercell built with store_primal=True, draw the
    mesh (and read k0) in the Brillouin zone of the primal cell, and
    compute every point at its image in the supercell's reduced
    coordinates, k_S = M@k_0 (see unfolding.get_primal_mesh_map). With
    operator="unfold" this is the unfolded Fermi surface on the same mesh,
    in the same coordinates, as the primal cell's own, for any supercell
    matrix M."""
    backend = keywords.canonical(backend,_FS_BACKENDS) # any case
    mode = keywords.canonical(mode,_FS_MODES) # any case
    if backend not in _FS_BACKENDS:
        raise ValueError("unknown backend "+repr(backend)+"; the Fermi "
                "surface accepts "+", ".join(repr(b) for b in _FS_BACKENDS))
    write = filewrite.resolve(write,True) # the call, else the global switch
    if h.dimensionality!=2: # continue if two dimensional
        raise ValueError("the Fermi surface is only defined for 2d "
                "Hamiltonians")
    single = np.ndim(e)==0 # one energy, or a list of them
    energies = np.atleast_1d(np.array(e,dtype=float))
    from ..klist import int2dims
    nsupers = int2dims(nsuper) # get the array
    nks = int2dims(nk) # get the array
    kxs = np.linspace(-nsupers[0],nsupers[0],nks[0])  # generate kx
    kys = np.linspace(-nsupers[1],nsupers[1],nks[1])  # generate ky
    if reciprocal: R = h.geometry.get_k2K_generator() # get function
    else:  R = lambda x: x
    if primal_mesh: # mesh and k0 in the primal cell's Brillouin zone
        from ..unfolding import get_primal_mesh_map
        R = get_primal_mesh_map(h.geometry,reciprocal=reciprocal,k0=k0)
        k0 = np.zeros(3) # the shift is already in R
    # the broadening is resolved by the coarser of the two axes of the mesh
    if delta is None: delta = 3./refine_delta*2./min(nks)
    k0 = np.array([k0[0],k0[1],0.])
    kfun = lambda r: R(np.array(r))+k0 # mesh coordinates to kpoint
    if backend=="qtci": # quantics-encoded adaptive sampling with qutecipy
        kdos = []
        for ie in range(len(energies)): # one interpolation per energy
            f = _weight_function(h,energies[ie:ie+1],delta,operator=operator,
                    mode=mode,num_waves=num_waves)
            (kxout,kyout,d) = _qtci_map(lambda k: f(k)[0],kxs,kys,kfun,
                    tolerance,**qtci_kwargs)
            kdos.append(d)
        kdos = np.array(kdos).T # one column per energy
    else: # evaluation on every point of the mesh
        from ..klist import kgrid2d
        rs = np.array(kgrid2d(kxs,kys)) # x outer, y inner
        kxout = rs[:,0] # x coordinate
        kyout = rs[:,1] # y coordinate
        ks = np.array([kfun(r) for r in rs]) # kpoints
        kdos = fermi_weights(h,ks,energies,delta,operator=operator,
                mode=mode,num_waves=num_waves,verbose=verbose)
    if single: kdos = kdos[:,0] # one energy, one column
    if write:  # optionally, write in file
        np.savetxt(output_file,np.column_stack([kxout,kyout,kdos]))
    return (kxout,kyout,kdos) # return result


def fermi_weights(h,ks,energies,delta,operator=None,mode="eigen",
        num_waves=10,verbose=False):
    """Spectral weight at every kpoint of ks and every energy, an array of
    shape (len(ks),len(energies)).

    Every mode returns sum_n <n|A|n> delta/((e-E_n)^2+delta^2), pi times
    the spectral function, without the 1/pi of a DOS, and with A the
    identity when operator is None. mode="det" is the exception, see
    fermi_surface. ks are kpoints as h.get_hk_gen() takes them."""
    mode = keywords.canonical(mode,_FS_MODES) # any case
    if mode not in _FS_MODES:
        raise ValueError("unknown mode "+repr(mode)+"; the Fermi surface "
                "accepts "+", ".join(repr(m) for m in _FS_MODES))
    if h.non_hermitian and mode in ("eigen","lowest"):
        raise ValueError("mode="+repr(mode)+" of the Fermi surface "
                "diagonalizes a Hermitian H(k); a non-Hermitian Hamiltonian "
                "needs mode='full'")
    energies = np.atleast_1d(np.array(energies,dtype=float))
    ks = np.array(ks,dtype=float)
    operator = h.get_operator(operator) # names, matrices and functions
    if operator is not None and not operator.linear and mode=="full":
        mode = "eigen" # the Green's function needs a linear operator
    if mode=="eigen": # batched diagonalization, no interprocess dispatch
        return _eigen_batched(h,ks,energies,delta,operator)
    f = _weight_function(h,energies,delta,operator=operator,mode=mode,
            num_waves=num_waves)
    if parallel.cores==1: # serial execution
        kdos = np.zeros((len(ks),len(energies)),dtype=np.float64)
        for ik in range(len(ks)):
            if verbose: print("Doing",ks[ik])
            kdos[ik,:] = f(ks[ik])
        return kdos
    return np.array(parallel.pcall(f,ks)) # parallel execution


def _lorentzian(es,energies,delta):
    """delta/((e-E_n)^2+delta^2), shape es.shape+(len(energies),)"""
    return delta/((energies-es[...,None])**2+delta**2)


def _eigen_batched(h,ks,energies,delta,operator):
    """mode="eigen": diagonalize H(k) in batches of kpoints with the numba
    kernel, and weight every state with the operator. An operator with a
    matrix is applied to the whole batch at once; any other one, the
    unfolding projector or a non-linear operator, state by state with its
    braket, as get_bands does"""
    from ..htk.eigenvectors import peigvalsh_bloch, peigh_bloch
    hk_gen = h.get_hk_gen() # gets the function to generate h(k)
    n = h.intra.shape[0] # dimension of H(k)
    # keep the eigenvectors of one batch near 1e7 complex numbers
    batch_size = max(1,min(64,int(1e7)//(n*n)))
    matrix = None
    if operator is not None: matrix = operator.get_matrix(required=False)
    kdos = np.zeros((len(ks),len(energies)),dtype=np.float64)
    for i0 in range(0,len(ks),batch_size): # loop over batches of kpoints
        kbatch = ks[i0:i0+batch_size]
        if operator is None:
            es = np.array(peigvalsh_bloch(hk_gen,kbatch)) # (nb,n)
            ws = np.ones(es.shape)
        else:
            es,vs = peigh_bloch(hk_gen,kbatch) # columns are eigenvectors
            es,vs = np.array(es),np.array(vs)
            ws = np.zeros(es.shape)
            for ib in range(len(kbatch)):
                v = vs[ib]
                if matrix is not None: # the whole set of states at once
                    ws[ib] = np.sum(np.conjugate(v)*(matrix@v),axis=0).real
                else: # an operator known only by its action
                    if not operator.linear: # see _weight_function
                        v = degenerate.resolve([operator],es[ib],v,
                                k=kbatch[ib])
                    for j in range(n):
                        ws[ib,j] = np.real(operator.braket(v[:,j],
                                k=kbatch[ib]))
        kdos[i0:i0+len(kbatch)] = np.einsum("bn,bne->be",ws,
                _lorentzian(es,energies,delta))
    return kdos


def _weight_function(h,energies,delta,operator=None,mode="eigen",
        num_waves=10):
    """The function of the kpoint that returns the weight at each energy,
    an array of len(energies), for a pointwise evaluation"""
    hk_gen = h.get_hk_gen() # gets the function to generate h(k)
    operator = h.get_operator(operator) # names, matrices and functions
    if operator is not None and not operator.linear and mode=="full":
        mode = "eigen" # the Green's function needs a linear operator
    if mode=="det" and operator is not None:
        raise NotImplementedError("the determinant mode of the Fermi "
                "surface does not support an operator")
    def weight_of_states(es,vs,k):
        """Weight of the states es, vs (columns) at every energy"""
        if operator is None: ws = np.ones(len(es))
        else:
            if not operator.linear: # a sum over a level of a linear
                # operator is a trace, the same in any basis; the IPR
                # needs the maximally localized one
                vs = degenerate.resolve([operator],es,vs,k=k)
            ws = np.array([np.real(operator.braket(vs[:,j],k=k))
                    for j in range(len(es))])
        return ws@_lorentzian(np.array(es),energies,delta)
    if mode=="eigen": # full diagonalization
        def f(k):
            hk = hk_gen(k)
            if operator is None: return weight_of_states(
                    algebra.eigvalsh(hk),None,k)
            es,vs = algebra.eigh(hk)
            return weight_of_states(es,vs,k)
    elif mode=="lowest": # the states nearest to the energy window
        e0 = (np.min(energies)+np.max(energies))/2. # middle of the window
        def f(k):
            hk = hk_gen(k)
            if num_waves>=hk.shape[0]-1: # more than ARPACK can return,
                # fall back to all the states, as get_bands does
                if operator is None: return weight_of_states(
                        algebra.eigvalsh(hk),None,k)
                es,vs = algebra.eigh(hk)
                return weight_of_states(es,vs,k)
            if operator is None: # whole degenerate levels
                return weight_of_states(algebra.smalleig(hk,numw=num_waves,
                        e0=e0),None,k)
            es,vs = algebra.smalleig(hk,numw=num_waves,e0=e0,evecs=True)
            return weight_of_states(es,np.array(vs).T,k) # rows to columns
    elif mode=="full": # Green's function, one inversion per energy
        A = operator
        if A is None: A = np.identity(h.intra.shape[0])
        def f(k):
            hk = hk_gen(k)
            iden = algebra.identity(hk)
            out = np.zeros(len(energies))
            for ie in range(len(energies)):
                gr = algebra.inv((energies[ie]+1j*delta)*iden - hk)
                # G^A is the adjoint of G^R for a Hermitian H(k)
                if h.non_hermitian:
                    ga = algebra.inv((energies[ie]-1j*delta)*iden - hk)
                else: ga = np.conjugate(algebra.todense(gr)).T
                gf = gr - ga
                if callable(A): tdos = -(A(gf,k=k,e=energies[ie])).imag
                else: tdos = -(A@gf).imag
                # G^R-G^A counts every pole twice
                out[ie] = np.trace(tdos).real/2.
            return out
    elif mode=="det": # determinant method, this is not too stable
        def f(k):
            hk = hk_gen(k)
            iden = algebra.identity(hk)
            return np.array([1./(np.abs(algebra.det(hk-e*iden))+delta)
                    for e in energies])
    else: # unrecognized mode
        raise ValueError("unknown mode "+repr(mode)+"; the Fermi surface "
                "accepts "+", ".join(repr(m) for m in _FS_MODES))
    return f


def _qtci_map(fk,kxs,kys,kfun,tolerance,**qtci_kwargs):
    """The function fk of the kpoint on the kxs x kys mesh, from a
    quantics tensor cross interpolation, returned as (kx,ky,values)"""
    from ..qutecipytk import crossinterpolate2
    from ..qutecipytk.tensortrain.core import tensortrain
    from ..qutecipytk.tensortrain.cachedfunction import CachedFunction
    from ..qutecipytk.quantics.discretized import DiscretizedGrid, quantics_function
    nbits = max(1,int(np.ceil(np.log2(max(len(kxs),len(kys)))))) # bits/axis, rounds nk up to 2**nbits
    qgrid = DiscretizedGrid.from_resolutions(["x","y"],[nbits,nbits],
            lower_bound=[kxs[0],kys[0]],upper_bound=[kxs[-1],kys[-1]],
            unfoldingscheme="interleaved",includeendpoint=True)
    def getf_qtci(x,y): # function of the (continuous) mesh coordinates
        return fk(kfun([x,y,0.]))
    qf = quantics_function(np.float64,qgrid,getf_qtci)
    localdims = qgrid.localdimensions() # 2*nbits legs, each of dimension 2
    # pivot search revisits the same indices many times over; cache so
    # each quantics index is only diagonalized once
    qf = CachedFunction(np.float64,qf,localdims)
    tci,ranks,errors = crossinterpolate2(np.float64,qf,localdims,
            tolerance=tolerance,**qtci_kwargs)
    full = tensortrain(tci).fulltensor() # reconstruct the full mesh, no extra evaluations
    # de-interleave the alternating (xbit0,ybit0,xbit1,ybit1,...) legs
    # back into (all x bits, all y bits), each block MSB-first, so a
    # plain C-order reshape recovers the binary grid index per axis
    xaxes = list(range(0,2*nbits,2))
    yaxes = list(range(1,2*nbits,2))
    full = np.transpose(full,xaxes+yaxes)
    n = 2**nbits
    kdos_q = full.reshape(n,n)
    kxsq = np.array(qgrid.grid_origcoords(0))
    kysq = np.array(qgrid.grid_origcoords(1))
    if n==len(kxs) and n==len(kys) and np.allclose(kxsq,kxs) and np.allclose(kysq,kys):
        # nk was already a power of two: the quantics mesh *is* the requested mesh
        kxout = np.repeat(kxsq,n) # x is the slower (outer) index, matching the reshape's C order
        kyout = np.tile(kysq,n)
        return (kxout,kyout,kdos_q.flatten())
    # nk was rounded up to the nearest power of two internally; bring
    # the reconstructed mesh back down to the resolution the caller
    # asked for by interpolating on the (finer) quantics mesh
    from scipy.interpolate import RegularGridInterpolator
    interp = RegularGridInterpolator((kxsq,kysq),kdos_q,bounds_error=False,fill_value=None)
    KX,KY = np.meshgrid(kxs,kys,indexing="ij") # x outer, y inner, matching the grid backend
    return (KX.flatten(),KY.flatten(),interp((KX,KY)).flatten())
