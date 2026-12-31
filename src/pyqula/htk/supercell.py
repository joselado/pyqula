import numpy as np
from ..geometrytk.fractional import update_fractional


def supercell_nk(nk,ns,dim):
    """The k-mesh of the supercell of ns repetitions that holds the Bloch
    states of the mesh nk of the unit cell: nk/n along every periodic
    direction, one number when it is the same in all of them and one per
    direction otherwise. None when a repetition does not divide the mesh,
    since no mesh of the supercell is then the mesh of the unit cell.

    A mean-field loop records its mesh in h.nk, and the consumers of the
    converged state take it from there (the moments of mode="vev", the
    dressed responses, chitk.channelchi.loop_nk). A
    supercell that kept the nk of its unit cell would send them to a mesh
    n times finer than the one the state is self-consistent on: for the
    doubled cell of an attractive chain converged at nk=8, the charge
    response at q=0, w=0.02 was 0.32 on the stale nk=8, where the mesh of
    the loop, nk=4, gives 1.5e-7"""
    if nk is None or dim==0: return nk
    nks = np.asarray(nk,dtype=float).ravel()
    if len(nks)==1: nks = np.repeat(nks,dim)
    if len(nks)<dim: return None
    out = []
    for i in range(dim):
        n = float(ns[i])
        if not n.is_integer() or n<1 or not nks[i].is_integer(): return None
        if int(nks[i])%int(n)!=0: return None
        out.append(int(nks[i])//int(n))
    if len(set(out))==1: return out[0]
    return out


def set_supercell_nk(hr,h,ns):
    """Give the supercell hr of h the meshes of supercell_nk, for the mesh
    of its loop (h.nk) and for the one its filling is held on
    (h.filling_nk); ns=None drops them.

    A partly filled level is found by counting the states of the mesh of
    the filling (temperaturetk.occupations), so on any other mesh the same
    charge fills another level. Where the mesh does not divide, the
    supercell keeps no filling"""
    def divided(nk):
        return None if ns is None else supercell_nk(nk,ns,h.dimensionality)
    hr.nk = divided(getattr(h,"nk",None))
    hr.filling_nk = divided(getattr(h,"filling_nk",None))
    if hr.filling_nk is None: hr.filling = None


def uncut_supercell(h,ns,**kwargs):
    """The supercell of h that a routine builds inside itself, to cut a
    ribbon or a film out of it, to repeat the lead of a junction or the
    cell of an embedding, or to add an impurity. A converged Kondo or
    Anderson lattice enters as an ordinary Hamiltonian with its bands
    (kondolattice.bands_of_mean_field), since its own get_supercell is the
    lattice of a mean field that is still to be run"""
    from ..kondolattice import bands_of_mean_field
    return bands_of_mean_field(h).get_supercell(ns,**kwargs)


def bulk2ribbon(hin,n=10):
  """ Create a ribbon hamiltonian object"""
  if hin.dimensionality!=2:
    raise ValueError("bulk2ribbon needs a 2d Hamiltonian")
  hin = hin.get_multicell() # into multicell form
  hr = uncut_supercell(hin,[1,n,1]) # Hamiltonian of the ribbon
  hr.geometry.dimensionality = 1 # one dimensional
  update_fractional(hr.geometry) # those of the ribbon
  hr.geometry.update_reciprocal() # b1 along it
  hr.dimensionality = 1 # one dimensional
  set_supercell_nk(hr,hin,None) # a ribbon is not the state of the bulk loop
  out = [] # empty list
  for i in range(len(hr.hopping)): # loop over hoppings
      d = hr.hopping[i].dir # direction
      d = np.array(d) # as array
      if np.max(np.abs(d[1:]))==0: # hopping in x direction
          out.append(hr.hopping[i].copy())
  hr.hopping = out # overwrite the hoppings
  keep_interaction_cells(hr,lambda d: d[1]==0 and d[2]==0) # the same cut
  return hr



def bulk2film(hin,n=10):
  """ Create a ribbon hamiltonian object"""
  if hin.dimensionality!=3:
    raise ValueError("bulk2film needs a 3d Hamiltonian")
  hin = hin.get_multicell() # into multicell form
  hr = uncut_supercell(hin,[1,1,n]) # Hamiltonian of the ribbon
  hr.geometry.dimensionality = 2 # two dimensional
  update_fractional(hr.geometry) # those of the film
  hr.geometry.update_reciprocal() # b1 and b2 in its plane
  hr.dimensionality = 2 # two dimensional
  set_supercell_nk(hr,hin,None) # a film is not the state of the bulk loop
  out = [] # empty list
  for i in range(len(hr.hopping)): # loop over hoppings
      d = hr.hopping[i].dir # direction
      d = np.array(d) # as array
      if np.max(np.abs(d[2:]))==0: # hopping in x,y direction
          out.append(hr.hopping[i].copy())
  hr.hopping = out # overwrite the hoppings
  keep_interaction_cells(hr,lambda d: d[2]==0) # the same cut
  return hr






def matrix_supercell_geometry(g,M):
    """The geometry of the supercell of g along the integer matrix M, the
    one matrix_supercell gives its Hamiltonian, with the record of the cell
    and the unit-cell site of every site"""
    from ..supercell import padded_matrix
    Mf = padded_matrix(M,g.dimensionality) # 3x3, padded with 1
    # rounded and not truncated, so that a matrix computed in floating
    # point, with 1.9999999999 for 2, is the matrix of those integers
    if not np.all(np.abs(Mf-np.round(Mf))<1e-6): # also refuses a nan
        raise ValueError("the supercell matrix must have integer entries, "
                "got "+str(Mf.tolist()))
    return g.get_supercell(np.round(Mf).astype(int),store_primal=True)


def volume_supercell(h,ns,**kwargs):
    """The supercell Hamiltonian of a non-integer factor ns=(n1,n2,1), as
    h.get_supercell(np.sqrt(7)) asks for it: in 2d the cell of n1*n2 unit
    cells that Geometry.get_supercell picks for the same factor
    (supercell.target_angle_volume), built with matrix_supercell.

    The geometry has the lattice vectors of the geometry method, but it is
    not rotated to put a1 along x: a term of h that depends on direction,
    a Rashba coupling or an in-plane field, keeps its meaning only in the
    frame of h"""
    from ..supercell import target_angle_volume_matrix
    if h.dimensionality!=2:
        raise NotImplementedError("a supercell of a non-integer factor "
                "("+str(list(ns))+") is only implemented in 2d, where it is "
                "the cell of n1*n2 unit cells; this Hamiltonian is "
                +str(h.dimensionality)+"-dimensional")
    volume = ns[0]*ns[1]
    M = target_angle_volume_matrix(h.geometry,angle=None,volume=volume)
    if M is None:
        raise ValueError("no supercell of "+str(volume)+" unit cells was "
                "found; a supercell of factor "+str(list(ns[0:2]))+" needs "
                "n1*n2 to be a whole number of unit cells")
    return matrix_supercell(h,M,**kwargs)


def matrix_supercell(hin,M,sparse=True,ncut=None):
    """The supercell Hamiltonian of h along an integer matrix M, with the
    lattice vectors A_S = M A (rows, M of shape 3x3, the identity beyond the
    dimensionality), for any M, diagonal or not. On a d-dimensional lattice
    M can also be dxd, and it is then padded to 3x3 with 1 along the
    missing directions.

    The geometry is g.get_supercell(M), which records the cell R and the
    unit-cell site of every site. A hopping of the unit cell from orbital a
    of the cell R to orbital b of the cell R+d becomes, for every copy i of
    a, the element between i and the copy j of b in the cell R_j with
    R + d = R_j + D M, in the hopping of the supercell in the direction D.
    The copies are found with the diagonal form P M Q = diag(n), in which
    the cells of the supercell are a grid in R Q (ultracelltk/basis.py).
    Spin and the electron-hole degree of freedom go with each site, as in
    the unit cell. Returns a sparse Hamiltonian unless sparse=False, as
    h.get_supercell does for repetitions. Every hopping of the unit cell
    is kept, so the range cut ncut of the repetitions is refused here"""
    if ncut is not None:
        raise TypeError("ncut="+str(ncut)+" has no meaning for a matrix "
                "supercell, which keeps every hopping of the unit cell; "
                "leave ncut out")
    from scipy.sparse import coo_matrix, csc_matrix
    from ..unfolding import get_supercell_map
    from ..ultracelltk.basis import supercell_shape, pad3
    from ..multicell import Hopping
    h = hin.get_multicell() # a copy
    if h.dimensionality==0: return h
    dim = h.dimensionality
    gs = matrix_supercell_geometry(h.geometry,M)
    Ms,replicas,primal = get_supercell_map(gs,h.geometry)
    M3,P,Q,n = supercell_shape(Ms,dim)
    Minv = np.linalg.inv(M3.astype(float))
    N = int(np.prod(n)) # cells of the supercell
    norb = h.intra.shape[0] # orbitals of the unit cell
    nat0 = len(h.geometry.r)
    if norb%nat0!=0 or len(gs.r)!=N*nat0:
        raise ValueError("the supercell of matrix "+str(M3.tolist())+" has "
                +str(len(gs.r))+" sites for "+str(N)+" cells of "+str(nat0)
                +" sites, or the unit cell has no whole number of orbitals "
                "per site")
    nats = len(gs.r)
    rep3 = np.zeros((nats,3),dtype=int)
    replicas = np.array(replicas,dtype=int).reshape(nats,-1)
    rep3[:,0:replicas.shape[1]] = replicas[:,0:3]
    primal = np.array(primal,dtype=int)
    def cell_index(Rs): # the cell inside the supercell, from the grid R Q
        return np.ravel_multi_index(np.mod(Rs@Q,n[None,:]).T,tuple(n))
    def scatter(mdict,sparse):
        """The supercell of a {cell: matrix} dictionary of the unit cell,
        {D: matrix} with (0,0,0) always present. The orbitals per site are
        read off the matrices, so the same scatter serves the hoppings and
        an interaction in a smaller basis (the electron part of a Nambu
        Hamiltonian)"""
        no = np.shape(next(iter(mdict.values())))[0] # orbitals of a cell
        if no%nat0!=0:
            raise ValueError("a matrix of dimension "+str(no)+" has no "
                    "whole number of orbitals on each of the "+str(nat0)
                    +" sites of the unit cell")
        f = no//nat0 # orbitals per site (spin, electron-hole)
        R = np.repeat(rep3,f,axis=0) # the cell of every orbital
        alpha = np.repeat(primal*f,f) + np.tile(np.arange(f),nats)
        table = -np.ones((N,no),dtype=int) # orbital of (cell, cell orbital)
        table[cell_index(R),alpha] = np.arange(len(alpha))
        if np.any(table<0):
            raise ValueError("the supercell does not hold every orbital of "
                    "every one of its cells")
        copies = np.array([np.nonzero(alpha==a)[0] for a in range(no)]) # (no,N)
        entries = {(0,0,0):([],[],[])} # direction D -> (rows, cols, data)
        for d,m in mdict.items():
            m = coo_matrix(m)
            if m.nnz==0: continue
            rows = copies[m.row].ravel() # every copy i of a, entry by entry
            Rt = R[rows] + pad3(d).astype(int)[None,:] # the cell R+d
            cols = table[cell_index(Rt),np.repeat(m.col,N)] # the copy j of b
            D = np.round((Rt-R[cols])@Minv).astype(int) # R+d = R_j + D M
            data = np.repeat(m.data,N)
            keys,inv = np.unique(D,axis=0,return_inverse=True)
            inv = np.ravel(inv)
            for ik,key in enumerate(keys):
                s = inv==ik
                e = entries.setdefault(tuple(int(x) for x in key),([],[],[]))
                e[0].append(rows[s]) ; e[1].append(cols[s]) ; e[2].append(data[s])
        dimS = len(alpha)
        def matrix(D):
            rows,cols,data = entries[D]
            if len(rows)==0: m = csc_matrix((dimS,dimS),dtype=np.complex128)
            else: m = csc_matrix(coo_matrix((np.concatenate(data),
                    (np.concatenate(rows),np.concatenate(cols))),
                    shape=(dimS,dimS)))
            return m if sparse else m.todense()
        return {D:matrix(D) for D in entries}
    blocks = scatter(h.get_multihopping().get_dict(),sparse)
    hr = h.copy()
    hr.geometry = gs
    hr.is_multicell = True
    hr.is_sparse = bool(sparse)
    hr.intra = blocks[(0,0,0)]
    hr.hopping = [Hopping(d=np.array(D),m=m) for D,m in blocks.items()
            if D!=(0,0,0)]
    # the mesh a mean-field loop recorded: divided for a diagonal M,
    # dropped otherwise, since a tilted cell has no mesh of this kind
    diagonal = not np.any(M3-np.diag(np.diag(M3)))
    set_supercell_nk(hr,h,np.abs(np.diag(M3)) if diagonal else None)
    # the interaction a mean field converged with is a cell-keyed dictionary
    # in the same orbital basis, so it goes through the same scatter, and it
    # stays dense if it was dense while the supercell is small (keep_format)
    map_interaction(hr,lambda v: keep_format(v,scatter))
    return hr


def keep_format(v,scatter):
    """scatter(v,sparse) of a {cell: matrix} dictionary of an interaction.
    A dense interaction stays dense, as its consumers read it, while the
    supercell is at most limits.densedimension, the cut of the package
    between dense and sparse matrices; above it, and for a sparse
    interaction, the matrices are sparse. A dense copy costs
    16 dimension^2 bytes per cell and per channel, 8 GB for the five
    matrices of a Hubbard mean field at dimension 1e4, the largest kept
    dense; a larger supercell, built for a KPM or disorder calculation
    that never reads them, gets sparse ones. The bsetk consumers do not
    read a sparse interaction yet (bug_audit_12.md, bse-2)"""
    from scipy.sparse import issparse
    from .. import limits
    out = scatter(v,True)
    dim = next(iter(out.values())).shape[0]
    if any(issparse(m) for m in v.values()) or dim>limits.densedimension:
        return out
    return {d:m.toarray() for d,m in out.items()}


def map_interaction(h,f):
    """Replace, in place, the interaction a mean field stored in h, h.V and
    every matrix of h.Vchannels, by f of it. f maps a {cell: matrix}
    dictionary to another; h.V can also be a MultiHopping or a single
    onsite matrix, and an entry None stays None.

    A transformation that changes the orbital basis of h (a supercell, a
    finite cluster, a ribbon) has to move the interaction with it, since
    the consumers (the BSE, the magnons, the RPA) read it off h with the
    basis of h"""
    from ..multihopping import MultiHopping
    def one(v):
        if v is None: return None
        if isinstance(v,MultiHopping): v = v.get_dict()
        elif not isinstance(v,dict): v = {(0,0,0):v} # onsite only
        if len(v)==0: return v
        return f({tuple(int(x) for x in d):m for d,m in v.items()})
    h.V = one(getattr(h,"V",None))
    ch = getattr(h,"Vchannels",None)
    if ch is not None: h.Vchannels = {a:one(v) for a,v in ch.items()}


def keep_interaction_cells(h,keep):
    """Keep, in place, only the cells d with keep(d) of the interaction h
    carries, as a ribbon, a film or an open cluster drops the hoppings
    across the cut"""
    map_interaction(h,lambda v: {d:m for d,m in v.items() if keep(d)})


def drop_interaction(h):
    """Forget, in place, the interaction h carries, for a change of basis
    that has no single image of it (removing a spin channel, making a
    spinless interaction spinful). The consumers then refuse h with their
    message that it carries no interaction, instead of reading an
    interaction written in another basis. The matrices of its loop, in the old
    basis, go with it"""
    h.V = None
    h.Vchannels = None
    h.loop_matrices = None
