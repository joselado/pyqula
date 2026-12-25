from __future__ import print_function
import numpy as np
from scipy.sparse import csc_matrix,bmat
from numba import jit
from . import algebra


def find_close_neighbors(r0,rs,d=2.0):
    """Return the indexes of the neighbors that are closer than a
    certain distance"""
    return find_close_neighbors_jit(np.array(r0),np.array(rs),d=d)


def find_close_neighbors_batch(r1,rs,d=2.0):
    """Return, for every point in r1, the indexes of the points in rs
    closer than distance d -- i.e. the same criterion as
    find_close_neighbors, but for many query points at once against one
    shared KD-tree over rs (built once), instead of one O(len(rs)) scan
    per query point (kanemele.py calls find_close_neighbors once per site
    in a Python loop, which is O(N^2) total for N sites; this is
    O(N log N))."""
    from scipy.spatial import cKDTree
    r1 = np.array(r1,dtype=np.float64).real
    rs = np.array(rs,dtype=np.float64).real
    if len(rs)==0 or len(r1)==0:
        return [np.zeros(0,dtype=np.int_) for _ in range(len(r1))]
    tree = cKDTree(rs)
    neighbors = tree.query_ball_point(r1,r=d)
    return [np.array(js,dtype=np.int_) for js in neighbors]


@jit(nopython=True,cache=True)
def find_close_neighbors_jit(r0,rs,d=2.0):
    """Return the indexes of the neighbors that are closer than a
    certain distance"""
    nout = 0
    out = np.zeros(len(rs),dtype=np.int_)
    d2 = d*d
    dx = rs[:,0] - r0[0]
    dy = rs[:,1] - r0[1]
    dz = rs[:,2] - r0[2]
    dr2 = dx*dx + dy*dy + dz*dz
    inds = np.arange(0,len(rs))
    return inds[dr2<d2]



def find_first_neighbor(r1,r2):
     """Return the (i,j) index pairs of first neighbors between the point
     sets r1 and r2, i.e. 0.99<|r1[i]-r2[j]|^2<1.01.

     Uses a KD-tree to only compare points that are actually close to each
     other, instead of number_neighbors_jit/find_first_neighbor_jit's
     all-pairs O(N^2) scan below (kept for testing): for N~1e5 sites the
     O(N^2) scan is 1e10 distance checks, infeasible in time even jitted,
     while the KD-tree query is O(N log N)."""
     from scipy.spatial import cKDTree
     r1 = np.array(r1,dtype=np.float64).real
     r2 = np.array(r2,dtype=np.float64).real
     if len(r1)==0 or len(r2)==0: return np.zeros((0,2),dtype=np.int_)
     tree = cKDTree(r2)
     # candidates within a slightly generous radius; the exact
     # 0.99<dr^2<1.01 criterion is applied below since query_ball_point's
     # own radius test (dr^2<=r^2) is a different (inclusive) boundary.
     # No workers= kwarg here: pyproject.toml doesn't pin a scipy floor,
     # and workers= only exists from scipy>=1.6 -- single-threaded is a
     # small fraction of a second even at 1e5 sites, not worth requiring it
     candidates = tree.query_ball_point(r1,r=np.sqrt(1.01))
     rows,cols = [],[]
     for i,js in enumerate(candidates):
         if len(js)==0: continue
         js = np.array(sorted(js),dtype=np.int_)
         dr = r2[js]-r1[i]
         dr2 = np.sum(dr*dr,axis=1)
         sel = js[(dr2>0.99) & (dr2<1.01)]
         rows.extend([i]*len(sel))
         cols.extend(sel.tolist())
     if len(rows)==0: return np.zeros((0,2),dtype=np.int_)
     return np.array([rows,cols],dtype=np.int_).T

@jit(nopython=True,cache=True)
def number_neighbors_jit(r1,r2):
    """Number of neighbors"""
    out = 0
    for i in range(len(r1)):
      for j in range(len(r2)):
         ri = r1[i]
         rj = r2[j]
         dr = ri-rj
         dr2 = dr[0]*dr[0] + dr[1]*dr[1] + dr[2]*dr[2]
         if 0.99<dr2<1.01: out += 1 # increase
    return out # number of neighbors

@jit(nopython=True,cache=True)
def find_first_neighbor_jit(r1,r2,pairs):
    """Find the first neighbors"""
    out = 0
    for i in range(len(r1)):
      for j in range(len(r2)):
         ri = r1[i]
         rj = r2[j]
         dr = ri-rj
         dr2 = dr[0]*dr[0] + dr[1]*dr[1] + dr[2]*dr[2]
         if 0.99<dr2<1.01:
             pairs[out,0] = i
             pairs[out,1] = j
             out += 1 # increase
    return pairs # indexes of the neighbors


def find_first_neighbor_bruteforce(r1,r2):
    """O(N^2) reference implementation of find_first_neighbor, kept for
    testing the KD-tree version above against (see
    tests/geometry/test_neighbor_kdtree.py)."""
    r1 = np.array(r1,dtype=np.float64).real
    r2 = np.array(r2,dtype=np.float64).real
    nn = number_neighbors_jit(r1,r2)
    out = np.zeros((nn,2),dtype=np.int_)
    return find_first_neighbor_jit(r1,r2,out)






def connections(r1,r2,dr=1.0):
  """Return a list with the connections of each atom"""
  pairs = find_first_neighbor(r1,r2) # get the pairs of first neighbors
  out = [[] for i in range(len(r1))] # output list
  for p in pairs:
    out[int(p[0])].append(int(p[1])) 
  return out # return list





def parametric_hopping(r1,r2,fc,is_sparse=False):
  """ Generates a parametric hopping based on a function.

  The result is the hopping from the r1 sites to the r2 sites, so it has
  len(r1) rows and len(r2) columns. Both dimensions used to be taken from
  r2, which only happens to be right when the two lists have the same
  length -- the rectangular case (a lead-to-central coupling, see
  multiterminal.Device.biterminal) came back square, with the rows beyond
  len(r1) left at zero."""
  if is_sparse: # sparse matrix
    # This should be made more efficient
#    print("Sparse parametric hopping")
    rows,cols,data = [],[],[]
    for i in range(len(r1)):
      for j in range(len(r2)):
        val = fc(r1[i],r2[j]) # add hopping based on function
        if val!=0.: # every bond the distance cut kept, however weak
            data.append(val)
            rows.append(i)
            cols.append(j)
    m = csc_matrix((data,(rows,cols)),shape=(len(r1),len(r2)),
                    dtype=np.complex128)
  #  if not is_sparse: m = m.todense() # dense matrix
    return m
  else:
    m = np.array(np.zeros((len(r1),len(r2)),dtype=np.complex128)) # complex matrix
    for i in range(len(r1)):
      for j in range(len(r2)):
        m[i,j] = fc(r1[i],r2[j])
    return m

 





def parametric_hopping_spinful(r1,r2,fc,is_sparse=False):
    """ Generates a parametric hopping based on a function, that returns
    a 2x2 matrix, the spin block of each pair of sites

    The blocks are written straight into the matrix: they used to go
    through scipy's bmat, which refuses a block list with no sparse block,
    so any cell with more than one site failed"""
    m = np.zeros((2*len(r1),2*len(r2)),dtype=np.complex128)
    for i in range(len(r1)):
      for j in range(len(r2)):
        m[2*i:2*i+2,2*j:2*j+2] = fc(r1[i],r2[j]) # spin block of this pair
    return m


def generate_parametric_hopping(h,f=None,mgenerator=None,
             spinful_generator=False):
    """ Adds a parametric hopping to a finite hamiltonian based on an input
    function. A periodic one is built by multicell.parametric_hopping_hamiltonian
    on every cell within its range"""
    if h.dimensionality!=0:
      raise ValueError("generate_parametric_hopping is only for 0d "
              "Hamiltonians; g.get_hamiltonian(tij=f) builds the "
              "Hamiltonian of a periodic geometry")
    rs = h.geometry.r # positions
    has_spin = h.has_spin # check if it has spin
    is_sparse = h.is_sparse
    if mgenerator is None: # no matrix generator given on input
      if f is None: # no function given on input
        raise ValueError("a parametric hopping needs either a hopping "
                "function f or a matrix generator mgenerator")
      if spinful_generator:
        h.has_spin = True
        generator = parametric_hopping_spinful
      else:
        h.has_spin = False
        generator = parametric_hopping
      def mgenerator(r1,r2):
        return generator(r1,r2,f,is_sparse=is_sparse)
    h.intra = mgenerator(rs,rs)
    # check that the sparse mde is set ok
    if is_sparse and not algebra.issparse(h.intra):
      h.is_sparse = False
      h.turn_sparse() # turn the matrix sparse
    if not is_sparse and algebra.issparse(h.intra):
      h.is_sparse = True
      h = h.get_dense() # turn the matrix dense
    if spinful_generator: # spin generator, assume it has spin
        h.has_spin = True
    else: # spinless generator, add the spin degree by hand
        if has_spin: # Hamiltonian should be spinful
            h.has_spin = False
            h.turn_spinful()
    return h




# Two distances between sites belong to the same neighbor shell when they
# differ by less than this fraction of the shortest distance. Positions in
# units of the bond written with three decimals move a distance by up to
# 1.8e-3 to each side. It is narrower than the first-neighbor window
# 0.99<d^2<1.01 of the default hopping: the two take the same bonds when the
# bonds of the lattice are equal up to this rounding, and in a relaxed or
# strained lattice the window can hold more than one shell
shell_width = 4e-3

_ROUND = 6 # decimals of the shell distances


def shell_windows(ds):
    """The range (dmin,dmax) of distances that belong to each of the shells
    ds of neighbor_distances, as two arrays. A shell starts at its shortest
    distance, the one that ds holds, and it is shell_width wide, so two
    shells do not overlap beyond the rounding of ds, where the pair goes to
    the farther one. This is the only rule that says which pairs of
    sites are the n-th neighbors: neighbor_distances groups the distances
    with it, and the hoppings, the interactions and the pairings given shell
    by shell take their pairs with it"""
    ds = np.array(ds,dtype=np.float64)
    if len(ds)==0: return ds,ds
    margin = 10.**(-_ROUND) # the shell distances are rounded
    return ds-margin,ds+shell_width*np.min(ds)+margin


def shell_reach(ds):
    """The distance of the farthest pair in the shells ds, zero without any"""
    return float(np.max(shell_windows(ds)[1],initial=0.))


def shell_starts(ds,n=None):
    """The shortest distance of each shell of the sorted distances ds, of the
    first n shells if n is given. A new shell starts at the first distance
    more than shell_width beyond the start of the previous one, and not
    beyond the previous distance: the distances between the layers of a
    twisted bilayer are dense, and would chain into a single shell"""
    if len(ds)==0: return ds
    width = shell_width*ds[0] + 10.**(-_ROUND)/2. # ds is rounded
    out,i = [],0
    while i<len(ds) and (n is None or len(out)<n):
        out.append(ds[i])
        i = np.searchsorted(ds,ds[i]+width,side="right") # out of the shell
    return np.array(out)


def first_at_position(r,tol=1e-2):
    """Indices of the first site at each different position of r, so that
    several orbitals at one position count as one atom"""
    from scipy.spatial import cKDTree
    r = np.array(r)
    pairs = cKDTree(r).query_pairs(tol,output_type="ndarray") # with i<j
    keep = np.ones(len(r),dtype=bool)
    keep[pairs[:,1]] = False
    return np.where(keep)[0]


def reduced_geometry(g):
    """The same crystal in the cell of the shortest lattice vectors, with
    its sites brought into that cell, or g itself when it is already so"""
    dim = g.dimensionality
    if dim==0: return g
    A = np.array([g.a1,g.a2,g.a3][:dim],dtype=np.float64)
    A0 = A.copy()
    shifts = list(np.ndindex(*(3,)*(dim-1)))
    changed = True
    while changed:
        changed = False
        for i in range(dim):
            o = [j for j in range(dim) if j!=i]
            for j in o: # subtract the projection on each of the others
                m = np.round(A[i]@A[j]/(A[j]@A[j]) - 1e-6)
                new = A[i]-m*A[j]
                if new@new<(1.-1e-6)*(A[i]@A[i]): A[i],changed = new,True
            for s in shifts: # and the combinations of both in 3D
                new = A[i]+sum((s[l]-1)*A[j] for (l,j) in enumerate(o))
                if new@new<(1.-1e-6)*(A[i]@A[i]): A[i],changed = new,True
    r = np.array(g.r)
    cells = np.floor(r@np.linalg.pinv(A)+1e-6) # the cell of each site
    if np.max(np.abs(A-A0))<1e-9 and np.all(cells==cells[0]): return g
    g = g.copy()
    r = r - cells@A
    g.a1 = A[0]
    if dim>1: g.a2 = A[1]
    if dim==3: g.a3 = A[2]
    g.x,g.y,g.z = r[:,0],r[:,1],r[:,2]
    g.xyz2r() # also the fractional coordinates, in the new vectors
    return g


def neighbor_distances(g,n=4):
    """Return distances to neighbors:
    - n: number of neighbors wanted
    These are the n shortest neighbor shells of a supercell of g, taken in the
    cell of its shortest lattice vectors (a skewed cell repeated a few times is
    a thin strip that misses near neighbors) and repeated until it reaches the
    last of them in every direction, each one
    given by its shortest distance, rounded to 1e-6. The distances of a shell
    can differ by the rounding of the positions or by a small relaxation, up
    to shell_width times the shortest distance (see shell_windows, which
    gives the pairs of each shell). The pairs are found with a KD-tree
    inside a radius doubled until it holds n shells, so the
    cost is linear in the number of sites; the distance of every pair was
    quadratic in time and memory (28 s at 10,000 sites, an 80 GB array at
    100,000)."""
    g = reduced_geometry(g) # a compact cell
    nsuper = max([n//len(g.r)+3,3])
    dim = g.dimensionality
    if dim==0: return _shells(g.r,n)
    # one over the distance between the planes that bound the cell
    B = np.linalg.pinv(np.array([g.a1,g.a2,g.a3][:dim],dtype=np.float64))
    b = np.max(np.linalg.norm(B,axis=0))
    while True:
        out = _shells(g.supercell(nsuper).r,n)
        if len(out)==0: return out
        # the cells that hold every pair up to the last distance found
        need = int(np.ceil(out[-1]*b-1e-6))+1
        if nsuper>=need: return out
        nsuper = need


def _shells(r,n):
    """The n shortest neighbor shells of the positions r, see
    neighbor_distances"""
    r = np.array(r) # positions
    if len(r)<2: return np.array([]) # no pair of sites
    from scipy.spatial import cKDTree
    tree = cKDTree(r)
    extent = np.sqrt(np.sum((np.max(r,axis=0)-np.min(r,axis=0))**2))
    d1,_ = tree.query(r,k=2) # distance to the closest other site
    rad = max(np.min(d1[:,1]),1e-6) # radius of the search
    while True:
        pairs = tree.query_pairs(rad,output_type="ndarray")
        dr = r[pairs[:,0]]-r[pairs[:,1]]
        out = np.sqrt(dr[:,0]*dr[:,0]+dr[:,1]*dr[:,1]+dr[:,2]*dr[:,2])
        out = np.unique(np.round(out,_ROUND)) # unique distances
        out = out[out>0.] # a site with itself, or two sites on top
        out = shell_starts(out,n=n) # one distance per shell
        if len(out)>=n or rad>=extent: return out # or every pair is in
        rad = 2*rad # not enough shells yet


def neighbor_cells(num,dim=3):
  """Return indexes of neighboring cells,
  ordered from closer to further"""
  cells = [] # empty list
  if dim==0: return cells
  elif dim==1:
    for i in range(-num,num+1): cells.append([i,0,0])
  elif dim==2:
    for i in range(-num,num+1):
      for j in range(-num,num+1):
        cells.append([i,j,0])
  elif dim==3:
    for i in range(-num,num+1):
      for j in range(-num,num+1):
        for k in range(-num,num+1):
          cells.append([i,j,k])
  # now order the cells
  dis = [np.array(a).dot(np.array(a)) for a in cells] # distances
  cells = [y for (x,y) in zip(dis,cells)] # sort
  return cells # return the indexes



def neighbor_directions(g,cutoff=3):
    """Return the vectors pointing to neighbors"""
    dirs = []
    if g.dimensionality==0: return [[0.,0.,0.]] # zero dimensional
    elif g.dimensionality==1: # one dimensional
      for i1 in range(-cutoff,cutoff+1): dirs.append([i1,0,0])
    elif g.dimensionality==2: # two dimensional
      for i1 in range(-cutoff,cutoff+1):
        for i2 in range(-cutoff,cutoff+1):
          dirs.append([i1,i2,0])
    elif g.dimensionality==3: # three dimensional
      for i1 in range(-cutoff,cutoff+1):
        for i2 in range(-cutoff,cutoff+1):
          for i3 in range(-cutoff,cutoff+1):
            dirs.append([i1,i2,i3])
    else:
      raise ValueError("the neighbor directions need a geometry of "
              "dimensionality between 0 and 3")
    dirs = [np.array(d) for d in dirs]
    return dirs # return directions

