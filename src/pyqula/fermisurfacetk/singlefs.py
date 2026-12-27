from .. import filewrite
from .. import keywords

# how the spectral weight is computed (mode=) and sampled (backend=)
_FS_MODES = ("full","eigen","lowest","det")
_FS_BACKENDS = ("grid","qtci")
_QTCI_ATTEMPTS = 4 # interpolations of one map before the whole mesh is taken
import numpy as np
from .. import algebra
from .. import parallel
from ..operatortk import degenerate
from ..topologytk.green import scaled_energy


@keywords.renamed_keywords(info='verbose')
def fermi_surface(h,write=None,output_file="FERMI_MAP.OUT",
                    e=0.0,nk=50,nsuper=1,reciprocal=True,
                    k0 = np.array([0.,0.]),
                    delta=None,refine_delta=1.0,operator=None,
                    mode='eigen',num_waves=10,verbose=False,
                    primal_mesh=False,
                    backend="grid",tolerance=1e-3,
                    maxbonddim=None,ncoarse=None):
    """Calculates the Fermi surface of a 2d system.

    e: the energy of the Fermi surface, a number, or a list of energies.
    With a list, the Hamiltonian is diagonalized once per kpoint for all
    of them, and the weight comes back with one column per energy, shape
    (nk*nk,len(e)).

    mode: how the weight sum_n <n|A|n> delta/((e-E_n)^2+delta^2) is
    computed. "eigen" diagonalizes every H(k) in batches. "full" inverts
    e+i delta-H(k), and it is the mode of a Hamiltonian with gain or loss:
    the weight is then -Im Tr[A (e+i delta-H(k))^-1], the biorthogonal one,
    pi times h.get_kdos_bands(biorthogonal=True), where a loss adds to
    delta. "lowest" takes the num_waves states nearest to the
    energy (the middle of the window for a list), and more when these do
    not reach 10 delta past the energies. It is meant for a large sparse
    Hamiltonian, and leaves out the Lorentzian tails of the farther
    states, up to 6% of the weight for a flat density of states and more
    where few states are near the energy (a gap, a Dirac point). "det"
    returns 1/(|det(H(k)-e)|+delta), an indicator of the Fermi surface on
    another scale than the other modes, and takes no operator.

    backend: "grid" (default) evaluates the spectral weight at every point
    of the nk x nk mesh. "qtci" diagonalizes only a part of the mesh and
    reconstructs the rest with a quantics tensor cross interpolation, one
    per energy, all on the same diagonalized k-points. It is made for a
    short contour on a fine mesh, small pockets above all: close to the
    Dirac energy it takes 5 to 20% of the mesh of a honeycomb lattice at
    nk=512, and of a supercell of 50 orbitals at nk=256, where it is 2 to 5
    times faster than the grid. A long contour takes 35 to 60%, with
    little or no gain for a cell of a few orbitals. When more than 60% of
    the points of the map would be needed, which is common with several
    energies or with nk below 200, all of them are diagonalized, and the cost
    is the one of the grid plus the interpolations that were tried, up to
    three times the grid for a one-orbital cell. Up to nk=64 every point is
    diagonalized, and also when delta is below 1/20 of the change of the
    levels between neighbouring points of the mesh, where the contour is a
    set of isolated points. The interpolation works on 2^R points per direction with
    the spacing of the map, so for another nk a part of its points is out of
    the map: take nk a power of two.

    tolerance: of backend="qtci", relative to the largest weight at each
    energy. The largest error of the map is usually one to three times this
    number. The map is compared with the diagonalized points, among them
    every eighth point of the mesh per direction and 1024 random ones, and
    where the contour is as sharp as the mesh, which it is at the default
    delta, the points on it and next to it are all diagonalized. This is
    a check on a sample: a pocket smaller than eight points of the mesh can
    be missed.

    maxbonddim, ncoarse: of backend="qtci", the largest rank (None is the
    full rank, no cap) and the points per direction of the coarse scan
    where the interpolation starts (None is every eighth point, and 32 at
    least).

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
    from ..kpointstk.kmesh import nk_per_direction
    nsupers = int2dims(nsuper) # get the array
    nks = nk_per_direction(nk,2) # one number, or one per direction
    kxs = np.linspace(-nsupers[0],nsupers[0],nks[0])  # generate kx
    kys = np.linspace(-nsupers[1],nsupers[1],nks[1])  # generate ky
    if reciprocal: R = h.geometry.get_k2K_generator() # get function
    else:  R = lambda x: x
    if primal_mesh: # mesh and k0 in the primal cell's Brillouin zone
        from ..unfolding import get_primal_mesh_map
        R = get_primal_mesh_map(h.geometry,reciprocal=reciprocal,k0=k0)
        k0 = np.zeros(3) # the shift is already in R
    # the broadening is resolved by the coarser of the two axes of the mesh
    if delta is None: delta = scaled_energy(h,3./refine_delta*2./min(nks))
    k0 = np.array([k0[0],k0[1],0.])
    kfun = lambda r: R(np.array(r))+k0 # mesh coordinates to kpoint
    if backend=="qtci" and not _contour_is_connected(h,kxs,kys,kfun,delta):
        backend = "grid" # the contour is a set of isolated points
    if backend=="qtci": # quantics-encoded adaptive sampling with qutecipy
        weights = _batch_weight_function(h,energies,delta,operator=operator,
                mode=mode,num_waves=num_waves)
        (kxout,kyout,kdos) = _qtci_map(weights,len(energies),kxs,kys,kfun,
                tolerance,maxbonddim=maxbonddim,ncoarse=ncoarse)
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
    f = _batch_weight_function(h,energies,delta,operator=operator,mode=mode,
            num_waves=num_waves,verbose=verbose,pool=True)
    return f(np.array(ks,dtype=float))


def _batch_weight_function(h,energies,delta,operator=None,mode="eigen",
        num_waves=10,verbose=False,pool=False):
    """The function that takes an array of kpoints and returns the weights
    of fermi_weights, shape (len(ks),len(energies)). H(k) and the operator
    are built once, here, so that it can be called for many small batches.
    With pool=True the modes that go kpoint by kpoint use parallel.pcall"""
    mode = keywords.canonical(mode,_FS_MODES) # any case
    if mode not in _FS_MODES:
        raise ValueError("unknown mode "+repr(mode)+"; the Fermi surface "
                "accepts "+", ".join(repr(m) for m in _FS_MODES))
    if h.non_hermitian and mode in ("eigen","lowest"):
        raise ValueError("mode="+repr(mode)+" of the Fermi surface "
                "diagonalizes a Hermitian H(k); a non-Hermitian Hamiltonian "
                "needs h.get_fermi_surface(mode='full')")
    energies = np.atleast_1d(np.array(energies,dtype=float))
    operator = h.get_operator(operator) # names, matrices and functions
    if operator is not None and not operator.linear and mode=="full":
        if h.non_hermitian:
            raise ValueError("an operator that is not linear, such as the "
                "IPR, needs the eigenstates of a Hermitian H(k) in the Fermi "
                "surface, and this Hamiltonian is non-Hermitian")
        mode = "eigen" # the Green's function needs a linear operator
    scale = scaled_energy(h,1.) # of the degenerate levels
    if mode=="eigen": # batched diagonalization, no interprocess dispatch
        hk_gen = h.get_hk_gen() # gets the function to generate h(k)
        n = h.intra.shape[0] # dimension of H(k)
        return lambda ks: _eigen_batched(hk_gen,n,ks,energies,delta,operator,
                scale)
    f = _weight_function(h,energies,delta,operator=operator,mode=mode,
            num_waves=num_waves)
    def weights(ks):
        if pool and parallel.cores>1: # parallel execution
            return np.array(parallel.pcall(f,ks))
        kdos = np.zeros((len(ks),len(energies)),dtype=np.float64)
        for ik in range(len(ks)):
            if verbose: print("Doing",ks[ik])
            kdos[ik,:] = f(ks[ik])
        return kdos
    return weights


def _lorentzian(es,energies,delta):
    """delta/((e-E_n)^2+delta^2), shape es.shape+(len(energies),)"""
    return delta/((energies-es[...,None])**2+delta**2)


def _eigen_batched(hk_gen,n,ks,energies,delta,operator,scale):
    """mode="eigen": diagonalize the n x n matrices H(k) in batches of
    kpoints with the numba kernel, and weight every state with the operator,
    all the states of a kpoint at once when the operator allows it (see
    Operator.expectation_columns), as get_bands does"""
    from ..htk.eigenvectors import peigvalsh_bloch, peigh_bloch
    # keep the eigenvectors of one batch near 1e7 complex numbers
    batch_size = max(1,min(64,int(1e7)//(n*n)))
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
                if not operator.linear: # see _weight_function
                    v = degenerate.resolve([operator],es[ib],v,
                            k=kbatch[ib],scale=scale)
                ws[ib] = operator.expectation_columns(v,k=kbatch[ib])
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
    scale = scaled_energy(h,1.) # of the degenerate levels
    def weight_of_states(es,vs,k):
        """Weight of the states es, vs (columns) at every energy"""
        if operator is None: ws = np.ones(len(es))
        else:
            if not operator.linear: # a sum over a level of a linear
                # operator is a trace, the same in any basis; the IPR
                # needs the maximally localized one
                vs = degenerate.resolve([operator],es,vs,k=k,scale=scale)
            ws = operator.expectation_columns(vs,k=k)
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
        # the states farther than this from e0, which can be left out, are at
        # more than 10 delta from every energy
        reach = (np.max(energies)-np.min(energies))/2. + 10*delta
        def f(k):
            hk = hk_gen(k)
            if operator is None: return weight_of_states(
                    algebra.window_eigh(hk,num_waves,e0,reach,evecs=False),
                    None,k)
            es,vs = algebra.window_eigh(hk,num_waves,e0,reach)
            return weight_of_states(es,vs,k)
    elif mode=="full": # Green's function, one inversion per energy
        A = operator
        if A is None: A = np.identity(h.intra.shape[0])
        def f(k):
            hk = hk_gen(k)
            iden = algebra.identity(hk)
            out = np.zeros(len(energies))
            for ie in range(len(energies)):
                gr = algebra.inv((energies[ie]+1j*delta)*iden - hk)
                # G^R-G^A counts every pole twice, and G^A is the adjoint of
                # G^R for a Hermitian H(k). With gain and loss the poles of
                # G^A can cancel those of G^R, and the weight is -Im Tr[A G^R]
                if h.non_hermitian: gf = 2.*algebra.todense(gr)
                else: gf = gr - np.conjugate(algebra.todense(gr)).T
                if callable(A): tdos = -(A(gf,k=k,e=energies[ie])).imag
                else: tdos = -(A@gf).imag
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


def _contour_is_connected(h,kxs,kys,kfun,delta,ns=8):
    """Whether delta is at least 1/20 of the largest change of a level
    between neighbouring points of the mesh. This change is bounded by a norm
    of the change of H(k) (Weyl's inequality), here the largest column sum on
    ns x ns points. For a smaller delta the bright points of a contour are
    isolated, and _qtci_map cannot go from one to the next. The factor 1/20
    is empirical, from the square lattice"""
    if len(kxs)<2 or len(kys)<2: return True
    hk = h.get_hk_gen()
    H = lambda x,y: hk(kfun([x,y,0.]))
    norm = lambda m: np.max(np.asarray(abs(m).sum(axis=0)))
    hx,hy = kxs[1]-kxs[0],kys[1]-kys[0]
    step = 0.
    for ix in range(ns):
        for iy in range(ns):
            x = kxs[0]+(ix+0.37)/ns*(kxs[-1]-kxs[0])
            y = kys[0]+(iy+0.37)/ns*(kys[-1]-kys[0])
            h0 = H(x,y)
            step = max(step,norm(H(x+hx,y)-h0),norm(H(x,y+hy)-h0))
    return delta>=0.05*step


class _MeshBudget(Exception):
    """The interpolation asked for more k-points than it is worth"""


def _qtci_map(weights,nfield,kxs,kys,kfun,tolerance,maxbonddim=None,
        ncoarse=None):
    """The nfield functions weights(ks) of the kpoint on the kxs x kys mesh,
    from one quantics tensor cross interpolation each on a shared set of
    kpoints, returned as (kx,ky,values)"""
    from scipy.ndimage import binary_dilation,maximum_filter,minimum_filter
    from ..qtcitk.meshfields import (_Layout,_MeshCache,_coarse_points,
            _evaluator,_fulltensor)
    from ..qutecipytk import crossinterpolate2
    nx,ny = len(kxs),len(kys)
    KX,KY = np.meshgrid(kxs,kys,indexing="ij") # x outer, y inner
    KX,KY = KX.flatten(),KY.flatten()
    def kpoints(xs,ys): return np.array([kfun([x,y,0.])
            for x,y in zip(xs,ys)])
    if max(nx,ny)<=64 or min(nx,ny)==1: # too small to interpolate
        return (KX,KY,weights(kpoints(KX,KY)))
    # the interpolation needs 2^nbits points per direction. They have the
    # spacing of the map and go past its end, so every point of the map is
    # one of them
    nbits = int(np.ceil(np.log2(max(nx,ny))))
    n = 2**nbits
    hx,hy = kxs[1]-kxs[0],kys[1]-kys[0]
    inside = np.zeros((n,n),dtype=bool)
    inside[:nx,:ny] = True # the points of the map
    lin_map = np.where(inside.ravel())[0]
    budget = [0.6*nx*ny] # above it the whole map is diagonalized
    def evaluate(ks): # ks are i/n, with i the index on the mesh
        if cache.count+len(ks)>budget[0]: raise _MeshBudget
        (ix,iy) = np.rint(ks[:,:2]*n).astype(np.int64).T
        return weights(kpoints(kxs[0]+ix*hx,kys[0]+iy*hy))
    layout = _Layout(nbits,2,None)
    cache = _MeshCache(evaluate,layout) # shared by the fields
    if ncoarse is None: ncoarse = max(32,n//8)
    def computed(f):
        """the points computed so far and the values of the field there"""
        lin = np.where(cache.slot>=0)[0]
        return lin,cache.get(lin,f)
    def pivots_at(lin,size,threshold):
        """up to 16 pivots at the points lin where size is above the
        threshold, the largest first, an eighth of the mesh apart, so that
        every pocket gets one"""
        order = np.argsort(-size,kind="stable")
        order = order[size[order]>threshold]
        points = np.stack(np.unravel_index(lin[order],(n,n)),axis=1)
        out = []
        while len(points) and len(out)<16:
            out.append(points[0])
            far = np.max(np.abs(points-points[0]),axis=1)>=n//8
            points = points[far]
        return [layout.encode(p) for p in out]
    def interpolate(f):
        """the map of one field. The search for pivots can miss a pocket or
        a piece of a sharp contour, which is then absent from the map without
        any sign in the error of the interpolation. So the map is compared
        with every computed point, and where it is wrong there are more
        pivots in the next interpolation"""
        lin,v = computed(f)
        if not np.any(v): return np.zeros(n*n) # nothing to interpolate
        pivots = pivots_at(lin,np.abs(v),0.5*np.max(np.abs(v)))
        for attempt in range(_QTCI_ATTEMPTS):
            tci = crossinterpolate2(np.float64,_evaluator(cache,layout,f),
                    layout.localdims,initialpivots=pivots,
                    tolerance=tolerance,pivotsearch="full",
                    maxbonddim=n if maxbonddim is None else maxbonddim)[0]
            out = layout.to_mesh(_fulltensor(tci))
            lin,v = computed(f)
            error = np.abs(out[lin]-v)
            threshold = 5*tolerance*np.max(np.abs(v))
            if np.max(error)<=threshold: return follow_contour(f,out)
            pivots = pivots + pivots_at(lin,error,threshold)
        raise _MeshBudget # the interpolation keeps failing
    def follow_contour(f,out):
        """exact values where the map is as sharp as the mesh, so that it
        changes by half of its value or more between neighbours, and two
        points around. A few points of such a contour can be missing in
        the map with no computed point close to them. They are next to points
        of the contour that are there, so the exact values are extended from
        those until there is no new sharp point"""
        while True:
            lin,v = computed(f)
            out[lin] = v
            m = out.reshape(n,n)
            high,low = maximum_filter(m,3),minimum_filter(m,3)
            size = np.maximum(high,-low) # largest weight of the neighbours
            sharp = (high-low>0.5*size) & (size>0.05*np.max(np.abs(v)))
            near = binary_dilation(sharp,np.ones((3,3)),iterations=2)
            near = near & inside
            new = np.where(near.ravel() & (cache.slot<0))[0]
            if len(new)==0: return out
            cache.ensure(new)
    try:
        # a coarse scan of every eighth point per direction, and random
        # points, which no interpolation chooses, to check it
        cache.ensure(_coarse_points(layout,ncoarse)[1])
        cache.ensure(np.random.default_rng(0).integers(0,n*n,size=1024))
        out = np.array([interpolate(f) for f in range(nfield)]).T
        lin,v = computed(slice(None))
        out[lin] = v # the computed points are known exactly
        out = out[lin_map]
    except _MeshBudget: # the points that are left in the map
        budget[0] = np.inf
        cache.ensure(lin_map)
        out = cache.get(lin_map,slice(None))
    return (KX,KY,out)
