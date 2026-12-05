# routines to perform unfolding of the Brillouin zone

import numpy as np
from scipy.linalg import eigh
from .algebra import dagger, inv

def unfolded_bands(hfol,hprim,kpath,inds_super=[]):
  """ Save in file unfolded band structure"""
  # the body of this stub read an unbound name in its first lines, so
  # every call raised NameError inside the k-loop instead of this
  raise NotImplementedError("unfolded_bands is not implemented; use the "
          "unfold operator (see bloch_projector) instead")




def perturb_bands(hprim,hper,kpath,inds_super=[]):
  """ Save in file perturbed band structure"""
  hkprim = hprim.get_hk_gen() # generator
  for k in kpath: # loop over kpoints
    kprim = k/3.
    hp = hkprim(k) # get matrix
    (ep,wfp) = eigh(hp) # eigenvalues and eigenvectors 
    wfp = wfp.transpose() # transpose eigenvectors
    # now calculate eigenfunctions in a supercell
    wfs = [] # wavefunction of the supercell
    for w in wfp: # loop over functions
      wlist = [] # create empty list
      for ix in range(inds_super[0]): # loop over ix
        for iy in range(inds_super[1]):  # loop over iy
          for iz in range(inds_super[2]):  # loop over iz
            phi = k.dot(np.array([ix,iy,iz])) # phase
            wj = w*np.exp(1j*np.pi*phi) # wavefunction
            wlist.append(wj) # append to the list
      wfs.append(np.concatenate(wlist)) # add this wave to the list
   # now apply perturbation theory
    vm = np.zeros((len(wfs),len(wfs)),dtype=np.complex128) # perturbation
    for iw in wfs:
      for jw in wfs:
        iw = np.array(iw)
        jw = dagger(np.array(jw))
        vaw = iw@hper@jw # matrix element
  
    raise NotImplementedError("perturb_bands is not implemented")



def bloch_projector(h,g0=None,envelope=None):
    """Given a certain Hamiltonian and minimal geometry, return
    a projector to the minimal BZ.

    For a finite (0d) Hamiltonian, a flake, the Bloch states of the primal
    cell are plane waves on the sites of the flake, and the kpoint is in
    the reduced coordinates of g0, since a flake has no Brillouin zone of
    its own. envelope, a function of the position, multiplies every site
    of these plane waves, |k,a> = sum_i w(r_i) e^{2 pi i k.n_i} |i,a>,
    which smooths the sharp edge of the flake or selects a region of it;
    it is only accepted for a finite system, where it does not break any
    translation symmetry."""
    if g0 is None:
        if h.geometry.primal_geometry is None:
            raise ValueError("the unfolding projector needs the "
                    "primitive-cell geometry; build the supercell with "
                    "store_primal=True, or pass the primitive geometry as "
                    "g0 (always needed for a finite system, a flake)")
        else: g0 = h.geometry.primal_geometry # get the primal geometry
    if envelope is not None and h.dimensionality!=0:
        raise ValueError("unfolding: an envelope is only accepted for a "
                "finite (0d) system, this Hamiltonian has dimensionality "
                +str(h.dimensionality)+"; in a supercell it would weigh "
                "the copies of the primal cell differently")
    natoms = len(h.geometry.r) # atoms in this Hamiltonian
    ntot = h.intra.shape[0] # orbitals in this Hamiltonian
    if ntot%natoms!=0:
        raise ValueError("unfolding: the Hamiltonian has "+str(ntot)+
            " orbitals and "+str(natoms)+" atoms, which is not a whole "
            "number of orbitals per atom")
    norb_factor = ntot//natoms # orbitals per atom (spin/electron-hole)
    n0 = len(g0.r)*norb_factor # orbitals in the primal cell
    # which primal replica and which primal atom every atom came from,
    # plus the integer matrix M with A_supercell = M@A_primal
    M,replicas,primal_indices = get_supercell_map(h.geometry,g0)
    weights = None # the same weight for every site, unless an envelope
    if envelope is not None:
        weights = np.array([envelope(ri) for ri in h.geometry.r.real],
                dtype=float)
    fs = bloch_phase_matrix(n0,replicas,primal_indices,norb_factor,M,
            weights=weights)
    # The operator is O = P^dagger P, where P(k) is the matrix of Bloch
    # phases projecting a supercell state onto the Bloch states of the
    # primal cell: <psi|O|psi> is the weight of psi on the primal cell at
    # this kpoint. O is never built. P has exactly one nonzero entry per
    # column, so applying it as P^dagger(P v) costs 2N operations, whereas
    # the N x N matrix O has N/n0 nonzeros per row and would cost N^2/n0.
    # The consumers apply this operator once per band at a fixed kpoint
    # (see bandstructure.get_bands_nd), so P is cached for the kpoint in
    # hand rather than rebuilt for every eigenvector.
    cache = {"k":None,"P":None,"Pd":None}
    def get_projector(k):
        """The (n0 x N) matrix projecting onto the primal-cell Bloch
        states at this kpoint, and its adjoint"""
        key = tuple(np.asarray(k,dtype=float).ravel()) # hashable kpoint
        if cache["k"]!=key: # not the kpoint in hand, rebuild
            P = fs(k).conjugate() # the conjugate is what gets applied
            cache["k"] = key ; cache["P"] = P ; cache["Pd"] = P.conj().T
        return cache["P"],cache["Pd"]
    def fun(v,k=None):
        if k is None:
            raise ValueError("the unfolding operator is k-dependent and "
                    "needs the kpoint it is evaluated at; pass k=...")
        P,Pd = get_projector(k) # projector onto the primal Bloch states
        return Pd@(P@v) # O@v, for v a single state or a whole matrix
    from .operators import Operator
    op = Operator(fun,linear=True) # the operator
    op.columns = True # fun acts on every column of a block at once
    # O = P^dagger P = U U^dagger with U = P^dagger, whose n0 columns are
    # the primal Bloch states (norm squared N_rep each): the KPM kdos takes
    # the unfolded weight from them, one Chebyshev expansion per column
    op.factor = lambda k: get_projector(k)[1]
    return op



def get_unfolded_kpath(self,kpath=None,g0=None,**kwargs):
    """Given a supercell, return the k-path of its primal cell written in
    the reduced coordinates of the supercell, which is the path an
    unfolded band structure has to be computed along.

    The unfolding operator sends a supercell kpoint k to the primal-cell
    kpoint Minv@k, with M the integer matrix such that the supercell
    lattice vectors are A_supercell = M@A_primal, so tracing the primal
    Brillouin zone means feeding it M@k0 for every k0 of the primal path.
    For a diagonal supercell M=diag(n,n,1) that is just the primal path
    times n, which is what the diagonal examples write by hand, and for a
    sqrt(3) x sqrt(3) or any other non-orthogonal supercell it is the
    rotation and rescaling that a per-axis multiplication cannot give.
    M comes from get_supercell_map, the same route the projector takes,
    so the path and the operator cannot disagree about the supercell."""
    g = getattr(self,"geometry",self) # accept a Hamiltonian or a Geometry
    if g0 is None:
        g0 = getattr(g,"primal_geometry",None)
        if g0 is None:
            raise ValueError("the unfolded k-path needs the primal-cell "
                    "geometry; build the supercell with store_primal=True, "
                    "or pass the primal geometry as g0")
    M = get_supercell_map(g,g0)[0] # A_supercell = M@A_primal
    # the signature mirrors get_kpath's, so that the high-symmetry points
    # can be named as they are there, g.get_unfolded_kpath(["G","K","M","G"])
    k0 = np.array(g0.get_kpath(kpath,**kwargs)) # in the primal reduced basis
    return k0@np.array(M,dtype=float).T # one k_supercell = M@k0 per row



def get_primal_mesh_map(g,reciprocal=True,k0=None):
    """Given a supercell geometry g, return the function that takes a point
    of a mesh drawn in the Brillouin zone of its primal cell to the reduced
    coordinates of the supercell, which is the mesh an unfolded Fermi
    surface has to be computed on.

    The point is read as the primal cell's own Fermi surface reads it (a
    Cartesian momentum through the primal geometry's get_k2K when
    reciprocal is True, primal reduced coordinates otherwise), shifted by
    k0 in primal reduced coordinates, and sent to k_S = M@k_0 as in
    get_unfolded_kpath. Drawing the mesh through the supercell's own
    get_k2K instead gives the primal zone only for a supercell of the
    primal cell's shape: get_k2K normalizes every lattice vector on its
    own, so a supercell whose vectors have different lengths shears it"""
    g0 = getattr(g,"primal_geometry",None)
    if g0 is None:
        raise ValueError("the unfolded k-mesh needs the primal-cell "
                "geometry; build the supercell with store_primal=True")
    M = np.array(get_supercell_map(g,g0)[0],dtype=float) # A_S = M@A_0
    if reciprocal: R0 = g0.get_k2K_generator() # as the primal cell's mesh
    else: R0 = lambda r: np.array(r,dtype=float)
    dk = np.zeros(3) # shift, in primal reduced coordinates
    if k0 is not None: dk[0:len(k0)] = np.array(k0,dtype=float)[0:3]
    def fun(r):
        kv = np.zeros(3) # the point, padded to three components
        ri = np.array(R0(r),dtype=float).ravel()
        kv[0:len(ri)] = ri[0:3]
        return M@(kv + dk) # in the reduced coordinates of the supercell
    return fun



def get_supercell_map(g,g0):
    """Given a supercell geometry g and the primal geometry g0 it was
    built from, return (M,replicas,primal_indices): the integer matrix
    with A_supercell = M@A_primal, and, per atom of g, the replica vector
    n in Z^3 and the index of the primal atom it is a copy of.

    Every supercell builder records this at construction time, which is
    exact and costs nothing. The record is checked against g0 before it
    is used, since it travels with the geometry through Geometry.copy()
    and a geometry can be assembled in ways that leave it behind; when it
    does not describe g in terms of *this* g0, the map is rebuilt by
    matching positions instead.

    A finite geometry (a flake) is not a supercell: M is the identity, and
    the map comes from the positions alone, see get_flake_map."""
    if g.dimensionality==0: # a flake cut from the primal lattice
        replicas,primal_indices = get_flake_map(g,g0)
        return np.identity(3,dtype=int),replicas,primal_indices
    M = getattr(g,"supercell_matrix",None)
    replicas = getattr(g,"supercell_replica",None)
    primal_indices = getattr(g,"supercell_primal_index",None)
    if M is not None and replicas is not None and primal_indices is not None:
        M = np.array(M,dtype=int)
        replicas = np.array(replicas,dtype=int)
        primal_indices = np.array(primal_indices,dtype=int)
        if describes_supercell(g,g0,replicas,primal_indices):
            return M,replicas,primal_indices
    # no usable record, fall back to matching positions against an ideal
    # supercell of g0 (this also covers supercells with atoms removed)
    from .supercell import infer_supercell
    nsuper = infer_supercell(g,g0) # guess the diagonal supercell
    replicas,primal_indices = get_replica_map(g,g0,nsuper)
    return np.diag(nsuper),replicas,primal_indices



def get_flake_map(g,g0):
    """Given a finite geometry g (a flake) cut from the lattice of the
    primal geometry g0, return (replicas,primal_indices): per atom of g,
    the replica vector n in Z^3 and the index of the primal atom it is a
    copy of, so that r_i = r0[primal_i] + n_i@A0 + s for one rigid shift s
    shared by all the atoms. The shift is unknown (a flake is usually
    centered), so it is fixed by the first atom, trying each primal atom
    for it until every atom of g finds its place. A replica vector is only
    defined up to a global one, which changes the Bloch states by a global
    phase and nothing else."""
    d = g0.dimensionality
    if d==0:
        raise ValueError("unfolding a finite system needs the periodic "
                "primitive geometry g0 it was cut from, the one given is "
                "itself finite")
    r = np.array(g.r.real,dtype=float) # positions of the flake
    r0 = np.array(g0.r.real,dtype=float) # positions in the primal cell
    A0 = np.array([g0.a1,g0.a2,g0.a3]).real[:d] # the real lattice vectors
    pinv = np.linalg.pinv(A0) # x = n@A0, so n = x@pinv
    tol = 1e-5*max(1.,np.max(np.abs(A0))) # relative to the cell size
    for a0 in range(len(r0)): # primal atom that the first atom is a copy of
        s = r[0] - r0[a0] # candidate rigid shift
        x = r[:,None,:] - s - r0[None,:,:] # (atom,primal atom,3)
        n = np.round(x@pinv) # nearest lattice vector
        res = np.max(np.abs(x - n@A0),axis=2) # distance to it
        ok = res<tol # where the atom can be this primal atom
        if np.all(np.sum(ok,axis=1)==1): # every atom finds a single place
            primal_indices = np.argmax(ok,axis=1)
            replicas = np.zeros((len(r),3),dtype=int)
            replicas[:,:d] = n[np.arange(len(r)),primal_indices].astype(int)
            return replicas,primal_indices
    raise ValueError("unfolding: the sites of this finite system are not "
            "copies of the sites of the primitive geometry g0 by a lattice "
            "vector, up to one rigid shift; check that the flake was cut "
            "from the lattice of g0 without being rotated, strained or "
            "relaxed")



def describes_supercell(g,g0,replicas,primal_indices):
    """Check that every atom of g sits where (replicas,primal_indices)
    says it does, namely at r0[primal] + n@A0, up to the single rigid
    shift that the supercell builders apply when they center the cell"""
    if len(replicas)!=len(g.r) or len(primal_indices)!=len(g.r): return False
    if len(g.r)==0: return False
    if np.max(primal_indices)>=len(g0.r) or np.min(primal_indices)<0:
        return False
    d = g0.dimensionality
    if d<3 and np.any(replicas[:,d:]!=0):
        # only the first d lattice vectors are real ones; a2 and a3 of a
        # chain, and a3 of a two-dimensional lattice, are placeholders, so
        # a replica vector with a component along them is not something
        # this geometry's builders produced
        return False
    A0 = np.array([g0.a1,g0.a2,g0.a3]).real # primal lattice vectors
    expected = g0.r[primal_indices].real + replicas@A0 # where they should be
    dr = g.r.real - expected # should be one and the same shift for all
    tol = 1e-6*max(1.,np.max(np.abs(A0))) # relative to the cell size
    return bool(np.max(np.abs(dr-dr[0]))<tol)



def decompose_supercell_index(inds,nc,nsuper):
    """Decompose an atom index of an (n1,n2,n3) supercell into its replica
    vector and its primal-atom index. Every diagonal supercell builder
    fills its output in the same nesting order -- n1 outermost, then n2,
    then n3, then the atoms of the primal cell -- so this is a pure index
    decomposition with no position matching involved"""
    n1,n2,n3 = nsuper[0],nsuper[1],nsuper[2]
    inds = np.asarray(inds)
    k = inds%nc ; t = inds//nc # primal atom index
    l = t%n3 ; t = t//n3 # replica along a3
    j = t%n2 ; i = t//n2 # replica along a2 and a1
    return np.stack([i,j,l],axis=-1),k



def get_replica_map(g,g0,nsuper):
    """Given a geometry g that is a supercell of the primal geometry g0
    (possibly with some atoms removed), match every remaining atom to its
    primal replica index (n1,n2,n3) and its primal atom index, by
    comparing positions against an ideal, defect-free supercell built
    with the same g0 and nsuper. This sidesteps having to invert
    fractional coordinates (which would have to account for the arbitrary
    centering shift that get_supercell applies), since the ideal
    supercell is built with the exact same deterministic construction
    routine, so atoms that survived removal keep bit-identical
    positions."""
    from scipy.spatial import cKDTree
    nc = len(g0.r) # number of atoms in the primal cell
    g_ideal = g0.get_supercell(nsuper) # ideal, defect-free supercell
    tree = cKDTree(g_ideal.r.real)
    dists,inds = tree.query(g.r.real) # match each atom
    tol = 1e-6 # fallback tolerance, if there is no neighbor to scale it by
    if len(g_ideal.r)>1: # scale the tolerance by the nearest-neighbor distance
        dnn,_ = tree.query(g_ideal.r.real,k=2) # distances to self and to the NN
        nn_dists = dnn[:,-1] # distance to the actual nearest neighbor
        nn_dists = nn_dists[np.isfinite(nn_dists)&(nn_dists>0)]
        if len(nn_dists)>0: tol = 0.1*np.min(nn_dists) # tolerance
    if np.any(dists>tol):
        raise ValueError("unfolding: could not match "+
            str(int(np.sum(dists>tol)))+" supercell atom(s) to the "
            "ideal primal supercell (tolerance "+str(tol)+"). Check "
            "that g0 and the inferred supercell size correspond to "
            "how this supercell was built, and that atoms were "
            "removed (not displaced).")
    if len(np.unique(inds))!=len(inds):
        raise ValueError("unfolding: several supercell atoms matched "
            "the same primal-cell replica site; check for duplicated "
            "or coincident atom positions in the supercell geometry.")
    return decompose_supercell_index(inds,nc,nsuper)



def bloch_phase_matrix(n0,replicas,primal_indices,norb_factor,M,
        weights=None):
    """Return a function of k giving the matrix of Bloch phases that
    projects a supercell state onto the Bloch states of the primal cell.

    It is built from each atom's stored replica vector n in Z^3 (an
    arbitrary integer vector, so a general, possibly non-diagonal and
    non-orthogonal supercell is no different from a diagonal one), and k
    is mapped with k_primal_reduced = Minv@k_super_reduced, where
    Minv=inv(M) and M is the integer matrix such that the supercell
    lattice vectors are A_S = M@A_0. For M=diag(n1,n2,n3) this reduces to
    dividing k by the supercell size along each axis. Nothing here cares
    about the dimensionality, and replicas/primal_indices are already
    filtered to the atoms actually present, so a supercell with atoms
    removed needs no separate treatment either.

    The matrix is sparse: every column (an orbital of the supercell) has
    exactly one nonzero entry, in the row of the primal orbital it is a
    copy of. weights, one real number per atom if given, multiplies the
    phase of every orbital of that atom (the envelope of a flake)."""
    from scipy.sparse import csc_matrix
    natoms = len(primal_indices)
    ncols = natoms*norb_factor # orbitals in this supercell
    # column -> row in the primal-cell operator
    rows = np.repeat(primal_indices*norb_factor,norb_factor) + \
           np.tile(np.arange(norb_factor),natoms)
    dvecs = np.repeat(replicas,norb_factor,axis=0).astype(float) # per column
    Minv = inv(np.array(M,dtype=float))
    indptr = np.arange(ncols+1) # one nonzero entry per column
    wcols = 1. # every column with the same weight
    if weights is not None: wcols = np.repeat(weights,norb_factor)
    def fun(k): # function generating the matrix
        kv = np.zeros(3) # kpoint, padded to three components
        ki = np.asarray(k,dtype=float).ravel()
        kv[0:len(ki)] = ki[0:3]
        phi = np.exp(1j*2.*np.pi*(dvecs@(Minv@kv)))*wcols # per column
        return csc_matrix((phi,rows,indptr),shape=(n0,ncols)) # sparse
    return fun
