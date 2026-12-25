from __future__ import print_function,division
import numpy as np
import scipy.linalg as lg
from . import algebra
from . import sculpt
from .sculpt import drop_fractional
from numba import jit


def padded_matrix(m,dim):
  """The supercell matrix m as a 3x3 array of floats. On a dim-dimensional
  lattice m can also be dim x dim, and it is then padded with 1 along the
  missing directions"""
  mf = np.array(m,dtype=float)
  if mf.shape not in [(3,3),(dim,dim)]:
    raise ValueError("a supercell matrix of a "+str(dim)+"-dimensional "
            "lattice is "+str(dim)+"x"+str(dim)+" or 3x3, got shape "
            +str(mf.shape))
  out = np.identity(3)
  out[0:mf.shape[0],0:mf.shape[1]] = mf
  return out



def complete_cell(g):
  """Give the 1d or 2d geometry g, in place, a vector normal to its lattice
  vectors along each direction that is not periodic, longer than the extent
  of the sites along it. For a chain along x they are along y and z, and for
  a layer in the xy plane along z"""
  from .geometrytk.fractional import transverse_vectors
  def long(n): return n*(np.max(np.abs(np.array(g.r)@n))*2.+1.)
  if g.dimensionality==1:
    g.a2,g.a3 = [long(n) for n in transverse_vectors(g.a1)]
  elif g.dimensionality==2:
    n = np.cross(g.a1,g.a2)
    if n[2]<0.: n = -n # towards +z
    g.a3 = long(n/np.sqrt(n.dot(n)))



def non_orthogonal_supercell(gin,m,ncheck=2,mode="fill"):
  """Generate a non orthogonal supercell based on a tranformation
  matrix of the unit vectors, pretty much as VESTA does

  In the fill mode the cells searched for atoms are the box that the
  entries of m reach (see search_box). ncheck is used
  by the brute mode only"""
  # rounded and not truncated, so that a matrix computed in floating
  # point, with 1.9999999999 for 2, is the matrix of those integers, for
  # the cell vectors and for the recorded supercell_matrix alike
  mf = padded_matrix(m,gin.dimensionality)
  if not np.all(np.abs(mf-np.round(mf))<1e-6): # also refuses a nan
    raise ValueError("the supercell matrix must have integer entries, got "
            +str(mf.tolist()))
  m = np.round(mf).astype(int)
  g = gin.copy()
  if g.dimensionality==0: return
  complete_cell(g)
  a1,a2,a3 = g.a1,g.a2,g.a3 # cell vectors
  go = g.copy() # output unit cell
  # new cell vectors
  go.a1 = m[0][0]*a1 + m[0][1]*a2 + m[0][2]*a3
  go.a2 = m[1][0]*a1 + m[1][1]*a2 + m[1][2]*a3
  go.a3 = m[2][0]*a1 + m[2][1]*a2 + m[2][2]*a3
  # calculate old and new volume
  vold = a1.dot(np.cross(a2,a3))  
  vnew = go.a1.dot(np.cross(go.a2,go.a3))  
  if not abs(vnew)>0.0001: # also refuses a nan, of a1 parallel to a2
    raise ValueError("the supercell transformation matrix is singular, the "
            "resulting cell has volume "+str(vnew))
  c = vnew/vold
  c = int(round(abs(c)))
  # now create replicas until there as c times as many atoms in the
  # unit cell
  if mode=="fill": # look for atoms until everything is filled
    R = np.array([go.a1,go.a2,go.a3]).T # transformation matrix
    L = algebra.inv(R) # inverse matrix
    d0 = -0.122132112 # some random number
    d1 = 1.0 + d0 # accuracy
    # every cell that can hold an atom of the new cell; the box used to be
    # -c..c in every direction, with c=|det m|, which misses atoms when an
    # entry of m is larger than its determinant
    inds = search_box(g,m,d0,d1)
    natoms = len(g.r)
    cell_basis = np.array([g.a1,g.a2,g.a3])
    # candidate position of every atom in every candidate cell, vectorized
    # instead of a per-(cell,atom) python loop that built a np.matrix per
    # atom (this used to dominate the cost of every twisted-multilayer
    # builder in specialgeometry.py). Candidate cells are processed in
    # chunks so peak memory stays bounded by chunk size regardless of how
    # many cells search_box() produces, instead of materializing every
    # (cell,atom) candidate position at once.
    chunk_cells = max(1,200000//max(natoms,1))
    rs_parts = [] # matched positions, one array per chunk
    sl_parts = [] # matched sublattice indices, one array per chunk
    replica_parts = [] # matched replica vector (n1,n2,n3) in primal-cell units
    primal_parts = [] # matched primal-atom index (row in g.r), one per chunk
    for start in range(0,len(inds),chunk_cells):
      inds_chunk = inds[start:start+chunk_cells]
      cell_shifts = inds_chunk@cell_basis # shape (nchunk,3)
      rj = g.r[None,:,:] + cell_shifts[:,None,:] # shape (nchunk,natoms,3)
      rn = rj@L.T # fractional coordinates, same shape
      if g.dimensionality==3:
        store = (d0<rn[...,0])&(rn[...,0]<d1)&(d0<rn[...,1])&(rn[...,1]<d1)&(d0<rn[...,2])&(rn[...,2]<d1)
      elif g.dimensionality==2:
        store = (d0<rn[...,0])&(rn[...,0]<d1)&(d0<rn[...,1])&(rn[...,1]<d1)
      elif g.dimensionality==1:
        store = (d0<rn[...,0])&(rn[...,0]<d1)
      else: store = np.zeros(rn.shape[:-1],dtype=bool)
      rj = rj.reshape(-1,3) # flatten (cell,atom) -> a single list, cell-major
      store = store.reshape(-1) # matching flattening
      rs_parts.append(rj[store])
      if go.has_sublattice: sl_parts.append(np.tile(g.sublattice,len(inds_chunk))[store])
      # per-(cell,atom) replica vector / primal-atom index, same cell-major
      # flattening as rj/store above, so they stay index-aligned with go.r
      replica_parts.append(np.repeat(inds_chunk,natoms,axis=0)[store])
      primal_parts.append(np.tile(np.arange(natoms),len(inds_chunk))[store])
    rs = np.concatenate(rs_parts) if rs_parts else np.zeros((0,3))
    go.r = rs # store
    if go.has_sublattice: go.sublattice = np.concatenate(sl_parts) if sl_parts else np.array([]) # store sublattice
    # bookkeeping consumed by unfolding.bloch_projector to build the Bloch
    # phase projector for a general (possibly non-diagonal) supercell,
    # without having to re-derive it via infer_supercell/KDTree matching
    go.supercell_matrix = np.array(m,dtype=int)
    go.supercell_replica = np.concatenate(replica_parts) if replica_parts else np.zeros((0,3),dtype=int)
    go.supercell_primal_index = np.concatenate(primal_parts) if primal_parts else np.array([],dtype=int)
    sculpt.keep_atoms_names(g,go,go.supercell_primal_index)
    if len(rs)!=len(g.r)*c:
      raise ValueError("the supercell of matrix "
              +str(np.array(m).tolist())+" holds "+str(len(rs))+" atoms, "
              "but a cell-volume increase of "+str(c)+" needs "
              +str(len(g.r)*c)+", "+str(c)+" times the "+str(len(g.r))
              +" atoms of the unit cell")
  elif mode=="brute":
    if g.dimensionality==1:
      rs3 = replicate3d(g.r,g.a1,g.a2,g.a3,c,1,1) # new positions
    elif g.dimensionality==2:
      rs3 = replicate3d(g.r,g.a1,g.a2,g.a3,c,c,1) # new positions
    elif g.dimensionality==3:
      rs3 = replicate3d(g.r,g.a1,g.a2,g.a3,c,c,c) # new positions
    else:
      raise NotImplementedError("the brute-force supercell is only "
              "implemented for geometries of dimensionality 1, 2 and 3")
    while True: # infinite loop, stop when scf reached
      rs1 = np.array(rs3) # store the first iteration
#      print(rs1)
      for i in range(-ncheck,ncheck+1):
        for j in range(-ncheck,ncheck+1):
          for k in range(-ncheck,ncheck+1):
            if i==0 and j==0 and k==0: continue
            rs2 = [ri + i*go.a1 + j*go.a2 + k*go.a3 for ri in rs1] # shift by this vector
            rs1 = return_unique(rs1,rs2) # return the unique positions
#            print(len(rs1),i,j,k)
      if len(rs1)==len(rs3): break
      rs3 = np.array(rs1) 
    go.r = np.array(rs1) # store new positions
    # each site keeps the sublattice of the site it replicates, as in the
    # fill mode; recomputing it with get_sublattice would refuse a lattice
    # that is not bipartite (kagome) and lose a sublattice given by hand
    if go.has_sublattice: go.sublattice = replica_sublattice(g,go.r)
  drop_fractional(go) # those of the unit cell
  go.r2xyz() # update coordinates
  go.center()
  go.get_fractional()
  return go # return new geometry


def replica_sublattice(g,rs):
  """Sublattice of the positions rs, each one a replica of a site of g
  shifted by a lattice vector of g"""
  L = algebra.inv(np.array([g.a1,g.a2,g.a3]).T) # to fractional coordinates
  d = (rs@L.T)[:,None,:] - (g.r@L.T)[None,:,:] # every pair of sites
  same = np.all(np.abs(d-np.round(d))<1e-6,axis=2) # differ by a lattice vector
  if not np.all(np.any(same,axis=1)):
    raise ValueError("a site of the supercell is not a replica of a site "
            "of the unit cell, so its sublattice is not defined")
  return np.array(g.sublattice)[np.argmax(same,axis=1)]


def search_box(g,m,d0,d1):
  """The cells R of g that can hold an atom of the supercell of matrix m,
  for the window d0 < f < d1 of the fractional coordinates f of the new
  cell, in the order of neighbor_cells (first index outermost)

  A point with coordinates f in the new cell has coordinates f@m in the
  old one, so an atom with old fractional coordinates b sits in the cell
  R = f@m - b. Each component of R is then bounded by the extremes of f@m,
  which the entries of m set, minus those of b. Only the first
  dimensionality directions are searched, the others stay at zero"""
  dim = g.dimensionality
  M = np.array(m,dtype=float)[0:dim,0:dim]
  A = np.array([g.a1,g.a2,g.a3]) # old cell vectors, as rows
  b = np.real(np.array(g.r)@np.linalg.inv(A))[:,0:dim] # old fractional coordinates
  lo = np.sum(np.minimum(d0*M,d1*M),axis=0) - np.max(b,axis=0)
  hi = np.sum(np.maximum(d0*M,d1*M),axis=0) - np.min(b,axis=0)
  axes = [np.arange(int(np.floor(lo[j]))-1,int(np.ceil(hi[j]))+2)
          for j in range(dim)]
  axes = axes + [np.zeros(1,dtype=int) for j in range(dim,3)]
  return np.array(np.meshgrid(*axes,indexing="ij")).reshape(3,-1).T



def record_diagonal_supercell(go,nc,n1,n2,n3):
  """Record, on a supercell built by the (n1,n2,n3) builders, which primal
  replica and which primal atom every one of its atoms came from, and the
  integer matrix M with A_supercell = M@A_primal. This is the same
  bookkeeping that non_orthogonal_supercell records for a general matrix
  supercell, and unfolding.bloch_projector consumes it directly instead of
  re-deriving it by matching positions. The builders all fill their output
  in the same nesting order -- n1 outermost, then n2, then n3, then the
  atoms of the primal cell -- so it is a pure index decomposition."""
  from .unfolding import decompose_supercell_index
  replicas,primal = decompose_supercell_index(np.arange(nc*n1*n2*n3),nc,
          (n1,n2,n3))
  go.supercell_matrix = np.diag([n1,n2,n3]).astype(int)
  go.supercell_replica = replicas
  go.supercell_primal_index = primal


def compose_supercell_records(g,go):
  """Given the supercell go built from the geometry g, record go with
  respect to every cell that g is itself a supercell of. An atom of go is
  a copy of the atom q of g in its cell m, with A_go = M2 A_g, and the atom
  q of g a copy of the atom p of an earlier cell in its cell n, with
  A_g = M1 A_0, so the atom of go is a copy of p in the cell n + m M1, and
  A_go = M2 M1 A_0. Each record is checked against positions before it is
  used (unfolding.describes_supercell), so a stale one costs nothing"""
  M2 = getattr(go,"supercell_matrix",None)
  m = getattr(go,"supercell_replica",None)
  q = getattr(go,"supercell_primal_index",None)
  go.supercell_ancestor_records = None
  if M2 is None or m is None or q is None: return
  parents = [] # the records of g, its own one first
  rec = (getattr(g,"supercell_matrix",None),
         getattr(g,"supercell_replica",None),
         getattr(g,"supercell_primal_index",None))
  if all(x is not None for x in rec): parents.append(rec)
  parents += list(getattr(g,"supercell_ancestor_records",None) or [])
  M2 = np.array(M2,dtype=int) ; m = np.array(m,dtype=int)
  q = np.array(q,dtype=int)
  out = []
  for (M1,n1,p1) in parents:
    M1 = np.array(M1,dtype=int) ; n1 = np.array(n1,dtype=int)
    p1 = np.array(p1,dtype=int)
    if len(n1)!=len(g.r) or len(p1)!=len(g.r): continue # describes others
    out.append((M2@M1,n1[q] + m@M1,p1[q]))
  if out: go.supercell_ancestor_records = out



def replicate3d(rs,a1,a2,a3,n1,n2,n3):
    nc = len(rs)
    ro = np.zeros((n1*n2*n3*nc,3)) # allocate output array
    return replicate3d_jit(rs,a1,a2,a3,n1,n2,n3,ro) # compute

@jit(nopython=True,cache=True)
def replicate3d_jit(rs,a1,a2,a3,n1,n2,n3,ro):
  """Function to make a three dimensional supercell"""
  nc = len(rs)
  ik = 0
  for i in range(n1):
    for j in range(n2):
      for l in range(n3):
        for k in range(nc):
          ro[ik] = a1*i + a2*j + a3*l + rs[k] # store position
          ik += 1 # increase counter
  return ro # return positions


def return_unique(rs1,rs2):
  """Return only those positions in rs1 that do not appear in rs2"""
  rout = []
  for ri in rs1:
    drs = [(ri-rj).dot(ri-rj) for rj in rs2] # distances
    if np.array(drs).min() > 0.001: rout.append(ri) # store this position
  return np.array(rout)




def is_whole(x,tol=1e-5):
    """True when the number x is an integer up to tol, as 7.0, np.sqrt(49)
    or the 51.99999999999999 of np.sqrt(52)**2"""
    return abs(x-np.round(x))<=tol


def target_angle_volume_matrix(g,angle=None,n=5,volume=None,
        same_length=False,orientation=1):
    """The integer matrix M of the supercell A_S = M A that
    target_angle_volume builds, searched among the entries from -n to n,
    or None when no candidate has the requested angle, length and volume.

    M has a positive determinant, so the new pair has the orientation of
    the pair of g: (a1 x a2) keeps its direction, and a right-handed cell
    gives a right-handed supercell. The quantities in reduced coordinates,
    h.get_chern(), the Bott index and the Berry curvature, follow the
    order of a1 and a2, so they are those of the cell of g.
    orientation=-1 asks for a negative determinant instead, the pair of
    the opposite orientation, which the twisted multilayers are built on
    (specialgeometry.twisted_layer_cell).

    With a volume and no other constraint the search is widened when the
    window finds nothing: a cell of V unit cells always has one matrix with
    entries up to 2 sqrt(V)+1, [[m,1],[m^2-V,m]] with m the integer just
    above sqrt(V). The default window decides the cell whenever it finds one,
    so the cells it returned before are unchanged"""
    if g.dimensionality!=2: # only for 2d
      raise ValueError("target_angle_volume is only implemented for 2d "
              "geometries")
    if volume is not None and not is_whole(volume):
      raise ValueError("a supercell holds a whole number of unit cells, "
              "but "+str(volume)+" were asked for; a factor f in "
              "g.get_supercell(f) asks for f^2 cells, so use np.sqrt(N) "
              "for a cell of N unit cells")
    if orientation not in (1,-1):
      raise ValueError("orientation is 1, for a supercell with the "
              "orientation of the cell, or -1, for the opposite one; got "
              +repr(orientation))
    M = _search_supercell_matrix(g,angle=angle,n=n,volume=volume,
            same_length=same_length,orientation=orientation)
    if M is None and volume is not None and angle is None and not same_length:
      nw = int(np.ceil(2*np.sqrt(volume)))+1 # holds [[m,1],[m^2-V,m]]
      if nw>n:
        M = _search_supercell_matrix(g,angle=angle,n=nw,volume=volume,
                same_length=same_length,orientation=orientation)
    return M


def _search_supercell_matrix(g,angle=None,n=5,volume=None,
        same_length=False,orientation=1):
    """The search of target_angle_volume_matrix in the window -n to n"""
    a1 = g.a1
    a2 = g.a2
    def getm(): # get the matrix
      # evaluate the (j,k,l) candidates of each i at once with numpy instead
      # of calling np.cross/np.linalg.norm once per candidate inside a
      # python quadruple loop (this used to dominate the cost of every
      # angle/volume-targeted supercell search); one i at a time keeps the
      # memory at (2n+1)^3 candidates for the wide window of a large volume
      rng = np.arange(-n,n+1)
      found = [] # (key, matrix) of every candidate that passes
      for i in rng: # one slice of the first index at a time, for memory
        found += candidates(i,rng)
      if len(found)==0: return None # nothng found
      return min(found)[1] # the best candidate
    def candidates(i,rng):
      J,K,L = np.meshgrid(rng,rng,rng,indexing="ij")
      J = J.ravel() ; K = K.ravel() ; L = L.ravel()
      I = np.full(J.shape,i)
      a1n = I[:,None]*a1[None,:] + J[:,None]*a2[None,:] # shape (ncand,3)
      a2n = K[:,None]*a1[None,:] + L[:,None]*a2[None,:] # shape (ncand,3)
      v0 = lg.norm(np.cross(a1,a2))
      with np.errstate(invalid="ignore",divide="ignore"): # a1n or a2n can be zero
        v = lg.norm(np.cross(a1n,a2n),axis=1)/v0 # new volume
        u1 = a1n/np.sqrt(np.sum(a1n*a1n,axis=1))[:,None] # normalize
        u2 = a2n/np.sqrt(np.sum(a2n*a2n,axis=1))[:,None] # normalize
      # det M > 0: the new pair keeps the orientation of (a1,a2). Every
      # pair with det M < 0 has a partner with its two vectors exchanged,
      # of the same angle, lengths and volume, so no cell is lost
      # (orientation=-1 keeps the pairs with det M < 0 instead)
      mask = orientation*(I*L - J*K) > 0
      if angle is not None: # check if it has the desired angle
        diff = np.sum(u1*u2,axis=1)-np.cos(angle*np.pi) # difference
        mask &= np.abs(diff)<=1e-6
      if same_length: # check if they must have the same length
        diff = np.sum(a1n*a1n,axis=1) - np.sum(a2n*a2n,axis=1)
        mask &= np.abs(diff)<=1e-6
      if volume is not None: # target such volume
        mask &= np.abs(v-volume)<=1e-6
      idx = np.where(mask)[0]
      # among the candidates that satisfy the constraints, keep the most
      # compact cell: smallest volume first, then the shortest pair of
      # lattice vectors, then the least skewed pair. Ranking by volume
      # alone left the rest of the choice to a lexicographic accident,
      # and for a volume target with no angle constraint (which is what
      # g.get_supercell(np.sqrt(3)) asks for) that returned a nearly
      # degenerate cell: the sqrt(3) x sqrt(3) supercell of a triangular
      # lattice came out with an angle of 3.7 degrees between lattice
      # vectors 7.8 and 5.2 times the primal one, so the first neighbors
      # of an atom fell outside the cells the hopping generator searches
      # and the resulting Hamiltonian had no hoppings at all. The keys
      # are rounded so that candidates which are geometrically identical
      # up to floating point still fall through to the same lexicographic
      # tie-break as before, which is what keeps the angle/same_length
      # callers returning exactly the cell they returned before.
      l2sum = np.sum(a1n*a1n,axis=1) + np.sum(a2n*a2n,axis=1) # compactness
      skew = np.abs(np.sum(u1*u2,axis=1)) # |cos| between the two vectors
      def cellkey(i): # ranking of a single candidate
        # when a volume was requested every surviving candidate already has
        # it, so the volume carries no information and is left out of the
        # key; comparing it anyway would rank the candidates by the 1e-16
        # noise of norm(cross(a1n,a2n)) before compactness ever got a say
        vi = () if volume is not None else (float(v[i]),)
        return vi + (round(float(l2sum[i]),8),round(float(skew[i]),8),
                int(I[i]),int(J[i]),int(K[i]),int(L[i]))
      return [(cellkey(i0),[[int(I[i0]),int(J[i0]),0],
                  [int(K[i0]),int(L[i0]),0],[0,0,1]]) for i0 in idx]
    return getm()


def target_angle_volume(g,angle=None,n=5,volume=None,same_length=False,
        orientation=1):
    """Return a supercell of the 2d geometry g whose lattice vectors have
    the angle (in units of pi), the volume (in unit cells) or the equal
    length asked for, rotated to put a1 along x. The pair keeps the
    orientation of the pair of g, and orientation=-1 gives the opposite
    one, see target_angle_volume_matrix"""
    out = target_angle_volume_matrix(g,angle=angle,n=n,volume=volume,
            same_length=same_length,orientation=orientation) # the matrix
    if out is None: # no supercell found
      raise ValueError("no supercell with the requested angle or volume was "
              "found; increase n")
    g = g.get_supercell(out) # generate the right supercell
    g = sculpt.rotate_a2b(g,g.a1,np.array([1.,0.,0.])) # set in the x direction
    return g


target_angle = target_angle_volume


def infer_supercell(g,g0):
    """Given two geometries, guess which supercell is associated"""
    # this only works for orthogonal supercells
    def norm(v): return np.sqrt(v.dot(v))
    # round, never truncate: the ratio of two norms of an exact supercell
    # lands one ulp below the integer often enough (about 3.6% of random
    # 1d cells, n=3,6,12 the usual culprits) that int() would silently
    # return n-1
    if g.dimensionality==1:
        nx = int(round(norm(g.a1)/norm(g0.a1))) # out
        ny = 1
    elif g.dimensionality==2: # assume is orthogonal
        nx = int(round(norm(g.a1)/norm(g0.a1))) # out
        ny = int(round(norm(g.a2)/norm(g0.a2))) # out
    else:
      raise NotImplementedError("inferring the supercell size from the "
              "lattice vectors is only implemented for 1d and 2d "
              "geometries; build the supercell with get_supercell(), which "
              "records the replica bookkeeping and needs no inference")
    # probably a check should be added here
    return (nx,ny,1)
      




def supercell2d(g,n1=1,n2=1):
  """ Creates a supercell for a 2d system"""
  go = g.copy() # copy geometry
  if True: # brute force
      n = len(g.r)*n1*n2 # total number of positions
      rs = np.zeros((n,3)) # storage
      rs = supercell2d_jit(g.r.real,n1,n2,g.a1.real,g.a2.real,rs.real) # get the replicas
  else: # jit (not as fast for some reason)
      rs = replicate3d(g.r,g.a1,g.a2,np.array([0.,0.,1.]),n1,n2,1)
  drop_fractional(go) # those of the unit cell
  go.r = np.array(rs) # store
  go.r2xyz()
  go.a1 = go.a1*n1
  go.a2 = go.a2*n2
  # shift to zero
  go.center()
  if g.has_sublattice: # supercell sublattice
    go.sublattice = np.concatenate([g.sublattice for i in range(n1*n2)])
  go.get_fractional() # get fractional coordinates
  record_diagonal_supercell(go,len(g.r),n1,n2,1) # unfolding bookkeeping
  sculpt.keep_atoms_names(g,go,go.supercell_primal_index)
  return go


@jit(nopython=True,cache=True)
def supercell2d_jit(r,n1,n2,a1,a2,rs):
    nc = len(r) # number of atoms in a cell
    n = nc*n1*n2 # total number of positions
    kk = 0
    for i in range(n1):
      for j in range(n2):
        for k in range(nc):
          ri = i*a1 + j*a2 + r[k]
          rs[kk,:] = ri.copy() # store
          kk += 1 # increase counter
    return rs




def supercell3d(g,n1=1,n2=1,n3=1):
  """ Creates a supercell for a 3d system"""
  nc = len(g.x) # number of atoms in a cell
  n = nc*n1*n2*n3 # total number of positions
  ro = np.array([[0.,0.,0.] for i in range(n)])
  ik = 0 # index of the atom
  a1 = g.a1.real # first vector
  a2 = g.a2.real # second vector
  a3 = g.a3.real # third vector
  r = np.array(g.r).real
  for i in range(n1):
    for j in range(n2):
      for l in range(n3):
        for k in range(nc):
          ro[ik] = a1*i + a2*j + a3*l + r[k] # store position
          ik += 1 # increase counter
  go = g.copy() # copy geometry
  drop_fractional(go) # those of the unit cell
  go.r = ro # store positions
  go.r2xyz() # update xyz
  go.a1 = a1*n1
  go.a2 = a2*n2
  go.a3 = a3*n3
  # shift to zero
  go.center()
  if g.has_sublattice: # supercell sublattice
    go.sublattice = np.concatenate([g.sublattice for i in range(n1*n2*n3)])
  go.get_fractional() # get fractional coordinates
  record_diagonal_supercell(go,nc,n1,n2,n3) # unfolding bookkeeping
  sculpt.keep_atoms_names(g,go,go.supercell_primal_index)
  return go



def turn_orthorhombic(g):
    """Transform a geometry into an orthorombic one"""
    return target_angle(g,angle=0.5)



