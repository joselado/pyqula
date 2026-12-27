from __future__ import print_function
from scipy.sparse import coo_matrix
from .rotate_spin import sx,sy,sz
import numpy as np
from numba import jit
from . import parallel

from .algebra import isnumber,dagger
from .check import require_bonds,require_real_strength,require_spin
from .check import require_staggering
from .multihopping import _max_abs

# dense 2x2 Pauli matrices, converted once at import time: building each
# bond's 2x2 spin block via scipy-sparse sx/sy/sz arithmetic (as this used
# to be written) pays scipy's per-call sparse bookkeeping (format checks,
# index-dtype inference, prune...) on every single bond -- see rashba.py
# for the same fix and the profiling that motivated it.
_sx = np.asarray(sx.todense())
_sy = np.asarray(sy.todense())
_sz = np.asarray(sz.todense())


def second_neighbor_cells(h,rcut=2.1):
    """Return the cells holding a site closer than rcut to a site of the
    unit cell: the cells a second neighbor of a site of the unit cell can
    sit in (the first-neighbor distance is 1, and the generators below
    accept a second-neighbor pair below a distance sqrt(4.1)). The origin
    comes first. These are not the cells the Hamiltonian already has a
    hopping to: a first-neighbor Hamiltonian of the diamond lattice has
    hoppings to six cells, and the second neighbors sit in twelve.

    The candidates are every cell within rcut (cells_within), with a range
    per direction. A fixed box of cells (two cells, or 10/|a1| of them)
    used to miss them on a sheared cell, a2' = a2 + n a1, where the second
    neighbor a2 of the honeycomb lattice sits in the cell (-n,1)."""
    from .multicell import close_enough # check if two rs are close
    from .specialhopping import cells_within
    g = h.geometry
    if h.dimensionality==0: return [(0,0,0)]
    cells = [(0,0,0)] # the origin always holds second neighbors
    for (i,j,k) in cells_within(g,rcut):
        if (i,j,k)==(0,0,0): continue # already there
        r2 = [ri + i*g.a1 + j*g.a2 + k*g.a3 for ri in g.r]
        if close_enough(g.r,r2,rcut=rcut): cells.append((i,j,k))
    return cells


def second_neighbor_paths(h,cells):
    """The positions of the sites of the cells, the candidates for the
    intermediate site of a second-neighbor path, cell by cell in the
    order of the old loops over the cells"""
    g = h.geometry
    if h.dimensionality==0: return g.r
    rs = [] # all the cells
    for d in sorted(cells):
        rs += [ri + d[0]*g.a1 + d[1]*g.a2 + d[2]*g.a3 for ri in g.r]
    return rs


def _is_zero(m):
    """Whether a coupling matrix has no nonzero entry"""
    if isnumber(m): return m==0
    if hasattr(m,"count_nonzero"): return m.count_nonzero()==0
    return not np.any(m)


def add_to_cell(h,d,m):
    """Add the matrix m to the hopping of a multicell Hamiltonian towards
    the cell d, creating that hopping when the Hamiltonian has none there
    yet (and nothing when m is zero)"""
    d = tuple(int(round(x)) for x in d)
    if d==(0,0,0): # intracell
        h.intra = h.intra + m
        return
    for hop in h.hopping: # an existing hopping towards that cell
        if tuple(int(round(x)) for x in hop.dir)==d:
            hop.m = hop.m + m
            return
    if _is_zero(m): return # no bond towards that cell
    from .multicell import Hopping
    # the zero matrix gives the coupling the type of the other matrices
    h.hopping.append(Hopping(d=np.array(d),m=h.intra*0.0+m))


# the cells the single-cell storage of 1d and 2d holds besides the cell 0:
# one of each pair d, -d, the other being its adjoint
_single_cell = {1: {(1,0,0):"inter"},
                2: {(1,0,0):"tx",(0,1,0):"ty",(1,1,0):"txy",(1,-1,0):"txmy"}}


def evaluated_cells(cells):
    """The cells a coupling is evaluated on: the cell 0 and one of each pair
    d, -d (htk.g2h.is_forward). A bond that crosses the boundary of the cell
    is drawn once towards d and once towards -d, and the middles of the two
    drawings differ by a lattice vector, so a coupling that is a function of
    the position is read once per bond, in the forward drawing"""
    from .htk.g2h import is_forward
    return [d for d in cells if tuple(d)==(0,0,0) or is_forward(d)]


def bond_strengths(t,r1,r2,ii,jj):
    """The strength of a coupling on the bonds from the site ii[n] of r1 to
    the site jj[n] of r2, r2 being the sites of r1 or their replicas in
    another cell. t is a number, a function of the position, read at the
    middle of each bond, or one value per site, whose average over the two
    ends of the bond is taken"""
    ii,jj = np.array(ii,dtype=int),np.array(jj,dtype=int)
    if callable(t):
        middle = (np.array(r1)[ii] + np.array(r2)[jj])/2.
        return np.array([t(r) for r in middle],dtype=np.complex128)
    try: v = np.array(t,dtype=np.complex128)
    except (TypeError,ValueError): v = None # not an array of numbers
    if v is not None and v.shape==(): return np.full(len(ii),v) # a number
    if v is None or v.shape!=(len(r1),):
        raise ValueError("the strength of the coupling is a number, a "
                "function of the position, or one value per site, and this "
                "geometry has "+str(len(r1))+" sites; got a "
                +type(t).__name__+("" if v is None else " of shape "
                +str(v.shape)))
    return (v[ii] + v[jj])/2.


def _conjugate(t):
    """The conjugate of a strength, a number, an array or a function"""
    if callable(t): return lambda r: np.conjugate(t(r))
    return np.conjugate(t)


def add_coupling(h,coupling,t):
    """Add to h a coupling of strength t. coupling(t) is the dictionary
    cell d -> matrix on the cells of evaluated_cells, linear in t and
    Hermitian for a real one, so M(t)^dagger = M(t*). The coupling to each
    cell -d is then the adjoint of the one to d with the strength t*, which
    for a real strength is the same one.

    A multicell Hamiltonian takes every cell. The single-cell storage of
    1d and 2d holds the cell 0 and the cells with every |n_k| <= 1, one of
    each pair d, -d (inter, tx, ty, txy, txmy) with the other as its
    adjoint. A second neighbor can sit farther: on the cell a2' = a2 + 2 a1
    of the honeycomb lattice the second neighbor a2 is in the cell (-2,1),
    and that storage lost it. So h is turned multicell when a nonzero
    coupling sits in a cell the storage cannot hold, or when the coupling to
    -d is not the adjoint of the one to d"""
    ms = coupling(t)
    back = coupling(_conjugate(t)) if h.non_hermitian else ms
    if not h.is_multicell and h.dimensionality>0:
        def fits(d): return all(abs(x)<=1 for x in d)
        if any(not fits(d) and not _is_zero(m) for (d,m) in ms.items()) \
                or any(_max_abs(ms[d]-back[d])>0. for d in ms):
            h.turn_multicell() # a bond the single-cell storage cannot hold
    if h.is_multicell or h.dimensionality==0:
        for (d,m) in ms.items():
            add_to_cell(h,d,m)
            if d!=(0,0,0): add_to_cell(h,[-x for x in d],dagger(back[d]))
        return
    held = _single_cell[h.dimensionality] # attribute of each cell
    for (d,m) in ms.items():
        if d==(0,0,0): h.intra = h.intra + m
        elif d in held: setattr(h,held[d],getattr(h,held[d]) + m)
        # a cell out of held has no coupling here, see the check above


def generalized_kane_mele(r1,r2,rm,fun=0.0,tol=1e-2):
    """Return the Kane-Mele generalized Hamiltonian.

    Only second-neighbor bonds mediated by a real first-neighbor path
    contribute, so this builds the (2*nsites,2*nsites) sparse matrix
    directly from that (typically O(nsites)) bond list, found via a
    KD-tree batch query (find_close_neighbors_batch, O(N log N) total)
    instead of one O(len(rm))/O(len(r2)) scan per site (O(N^2) total) --
    and never allocates an nsites x nsites Python list of blocks for
    scipy.sparse.bmat regardless of sparsity, which used to be infeasible
    in time and memory for nsites beyond a few thousand.
    """
    if isnumber(fun) and fun==0.0: return 0
    nsites = len(r1) # number of sites
    rm = np.array(rm)
    r1 = np.array(r1)
    r2 = np.array(r2)
    from .neighbor import find_close_neighbors_batch
    indsim_all = find_close_neighbors_batch(r1,rm,d=1.1) # candidate intermediate sites, per i
    indsj_all = find_close_neighbors_batch(r1,r2,d=4.1) # candidate final sites, per i
    ii,jj,urx,ury,urz = [],[],[],[],[]
    for i in range(nsites): # loop over initial site
        indsim = indsim_all[i]
        if len(indsim)==0: continue
        rmi = rm[indsim] # retain only those sites for the loop
        for j in indsj_all[i]: # loop over final site
            dr = r1[i]-r2[j] # difference
            if dr.dot(dr)>=4.1: continue # not close enough
            ur = km_vector(r1[i],r2[j],rmi,tol=tol) # kane mele vector
            if ur[0]==0.0 and ur[1]==0.0 and ur[2]==0.0: continue # no bond path found
            ii.append(i); jj.append(j)
            urx.append(ur[0]); ury.append(ur[1]); urz.append(ur[2])
    if len(ii)==0: return coo_matrix((2*nsites,2*nsites),dtype=np.complex128)
    ii = np.array(ii); jj = np.array(jj)
    urx = np.array(urx); ury = np.array(ury); urz = np.array(urz)
    cvals = bond_strengths(fun,r1,r2,ii,jj)
    # cross-product-with-sigma * coupling strength, for every bond at once
    sm = 1j*(urx[:,None,None]*_sx + ury[:,None,None]*_sy
            + urz[:,None,None]*_sz)*cvals[:,None,None] # (nbonds,2,2)
    a_idx = np.array([0,0,1,1])
    b_idx = np.array([0,1,0,1])
    rows = (2*ii[:,None] + a_idx[None,:]).reshape(-1)
    cols = (2*jj[:,None] + b_idx[None,:]).reshape(-1)
    data = sm[:,a_idx,b_idx].reshape(-1)
    keep = data!=0.0
    return coo_matrix((data[keep],(rows[keep],cols[keep])),
            shape=(2*nsites,2*nsites),dtype=np.complex128)


def km_vector(ri,rj,rm,tol=1e-2):
  """Return the Kane Mele vector"""
  v = np.array([0.,0.,0.])
  return km_vector_jit(np.array(ri).real,np.array(rj).real,v,np.array(rm).real,tol=tol)


@jit(nopython=True,cache=True)
def km_vector_jit(ri,rj,v,rm,tol=1e-2):
    """The Kane-Mele vector of the bond ri -> rj: the orientation
    (rm-ri) x (rj-rm) of the path through a site rm at the first-neighbor
    distance 1 of both, |d^2-1| < tol as in the default hopping, averaged
    over every such site of rm. The honeycomb
    and the kagome lattices have one path per second neighbor. The
    triangular lattice has two with opposite orientations, which cancel:
    taking the first one found, as this did, gave a sign that followed the
    order of the candidates, and so could change with the cell"""
    v = np.zeros(3)
    n = 0 # number of paths
    for k in range(rm.shape[0]): # look for an intermediate site
      dr1 = rm[k]-ri # difference
      dr2 = rj-rm[k] # difference
      dr1m = np.sum(dr1*dr1)
      dr2m = np.sum(dr2*dr2)
      if abs(dr1m-1.)<tol and abs(dr2m-1.)<tol: # if connected
         v = v + np.cross(dr1,dr2) # Kane Mele vector of this path
         n += 1
    if n>0: v = v/n # average over the paths
    for c in range(3): # paths that cancel leave only the rounding
      if abs(v[c])<1e-10: v[c] = 0.0
    return v





def haldane(r1,r2,rm,fun=0.0,sublattice=None):
    """Return the Haldane coupling.

    Builds the (nsites,nsites) sparse matrix from the (typically
    O(nsites)) bond list directly, instead of allocating a fully dense
    nsites x nsites complex array (160GB+ for nsites~1e5) -- and finds
    the candidate final sites for every site with one shared KD-tree
    query (find_close_neighbors_batch) instead of one O(len(r2)) scan per
    site."""
    r1 = np.array(r1)
    if sublattice is None: sublattice = np.zeros(len(r1)) + 1.0
    if isnumber(fun) and fun==0.0: return 0 # skip
    nsites = len(r1) # number of sites
    r2 = np.array(r2)
    rm = np.array(rm)
    from . import neighbor
    neighs = neighbor.connections(r1,rm) # list with neighbors of each site
    # radius must be >= sqrt(4.1) to match the dr.dot(dr)<4.1 acceptance
    # test below -- this pre-filter used to be a tighter d=1.9, which
    # silently dropped genuine bonds with distance in (1.9, sqrt(4.1))
    indsj_all = neighbor.find_close_neighbors_batch(r1,r2,d=np.sqrt(4.1)) # candidate final sites, per i
    rows,cols,data = [],[],[]
    for i in range(nsites): # loop over initial site
      rijs_idx = neighs[i] # first neighbors of site i
      if len(rijs_idx)==0: continue
      rijs = rm[rijs_idx]
      for j in indsj_all[i]: # loop over final site
        dr = r1[i]-r2[j] # difference
        if dr.dot(dr)>=4.1: continue
        ur = km_vector(r1[i],r2[j],rijs) # kane mele vector
        if ur[2]==0.0: continue
        rows.append(i); cols.append(j)
        # clockwise or anticlockwise
        data.append(1j*ur[2]*(sublattice[i]+sublattice[j])/2.)
    data = np.array(data)*bond_strengths(fun,r1,r2,rows,cols)
    m = coo_matrix((data,(rows,cols)),shape=(nsites,nsites),
            dtype=np.complex128)
    m.eliminate_zeros()
    return m # return matrix



def add_haldane(h,t):
  """Add Haldane to a Hamiltonian. t is a number, one value per site,
  averaged over the two ends of each second-neighbor bond, or a function of
  the position, read at the middle of the bond. A bond that leaves the unit
  cell is read once, drawn towards the forward cell of the pair d, -d
  (evaluated_cells); a function with the period of the cell has the same
  value in both. The same holds for the modified Haldane, the Kane-Mele and
  the anti-Kane-Mele couplings"""
  if not _is_zero(t): require_bonds(h.geometry,"the Haldane coupling")
  add_haldane_like(h,t,haldane,sublattice=None) # add Haldane to a Hamiltonian


def add_modified_haldane(h,t):
  """Add to h the Haldane coupling with the sign tau_i=+-1 of the
  sublattice, opposite mass in the two valleys"""
  if _is_zero(t): return
  require_staggering(h,"the modified Haldane coupling")
  require_bonds(h.geometry,"the modified Haldane coupling")
  add_haldane_like(h,t,haldane,sublattice=h.geometry.sublattice) 


def add_anti_kane_mele(h,t):
  """Add to h the Kane-Mele coupling with the sign tau_i=+-1 of the
  sublattice"""
  if not _is_zero(t):
    require_staggering(h,"the anti Kane-Mele coupling")
    require_bonds(h.geometry,"the anti Kane-Mele coupling")
  if not h.has_spin: h.turn_spinful()
  if _is_zero(t): return
  add_haldane_like(h,t,haldane,sublattice=h.geometry.sublattice,
          time_reversal = True) 


def add_kane_mele(self,t,**kwargs):
  """Add to a Hamiltonian a Haldane-like hopping"""
  t = require_real_strength(self,t,"the Kane-Mele coupling")
  if not _is_zero(t): require_bonds(self.geometry,"the Kane-Mele coupling")
  if not self.has_spin: self.turn_spinful() # spilful Hamiltonian
  if isnumber(t) and t==0.0: return # skip
  g = self.geometry
  require_spin(self,"the Kane-Mele coupling")
  # every cell a second neighbor can sit in, not only the cells the
  # Hamiltonian already has a hopping to: a first-neighbor diamond
  # Hamiltonian has none towards six of the twelve second neighbors
  cells = second_neighbor_cells(self) # cells within 2.1 of the cell
  rs = second_neighbor_paths(self,cells) # intermediate sites
  def coupling(t): # cell -> coupling towards that cell
    ms = dict()
    for d in evaluated_cells(cells): # loop over cells
      if d==(0,0,0): r2 = g.r # intracell
      else: r2 = [ri + d[0]*g.a1 + d[1]*g.a2 +d[2]*g.a3 for ri in g.r] # second vectors
      m = generalized_kane_mele(g.r,r2,rs,fun=t,**kwargs) # kane mele coupling
      ms[d] = self.spinful2full(m) # convert the matrix
    return ms
  add_coupling(self,coupling,t) # store, in whichever storage h has



from .increase_hilbert import spinful,spinful_sparse



def add_haldane_like(self,t,spinless_generator,
        sublattice=None,time_reversal=False):
  """Add to a Hamiltonian a Haldane-like hopping"""
  if isnumber(t): 
      if t==0.0: return # skip
  t = require_real_strength(self,t,"the Haldane-like coupling")
  g = self.geometry
  if sublattice is None: sublattice = np.zeros(len(g.r)) + 1.0 # ones
  def generator(r1,r2,rs,fun,sublattice=sublattice): # define function
     m = spinless_generator(r1,r2,rs,fun=fun,
             sublattice=sublattice)
     return self.spinless2full(m,time_reversal=time_reversal) # return matrix
#     if self.has_spin: return spinful_sparse(m) # spinful
#     else: return m # spinless
  # every cell a second neighbor can sit in, not only the cells the
  # Hamiltonian already has a hopping to (see add_kane_mele)
  dirs = second_neighbor_cells(self) # directions
  rs = second_neighbor_paths(self,dirs) # intermediate sites
  dirs = evaluated_cells(dirs)
  def coupling(t): # cell -> coupling towards that cell
    def pfun(d): # function to parallelize
      if d==(0,0,0): r2 = g.r # intracell, also in a finite system
      else: r2 = self.geometry.replicas(d=d)
      return generator(g.r,r2,rs,t,sublattice=sublattice)
    return dict(zip(dirs,parallel.pcall(pfun,dirs))) # get matrices
  add_coupling(self,coupling,t) # store

