import numpy as np
from scipy.sparse import csc_matrix,coo_matrix
from . import parallel
from .algebra import dagger
from .multihopping import _max_abs
from numba import jit


def _above_roundoff(h,hopping):
    """The elements of a list of hoppings of h whose matrix is not zero up
    to rounding, relative to the largest entry of the Hamiltonian, so that
    a weak coupling is kept in any unit of energy"""
    ms = [_max_abs(t.m) for t in hopping]
    cut = 1e-13*max([_max_abs(h.intra)]+ms)
    # not m<=cut, so that a NaN is kept and a check downstream sees it
    return [t for (t,m) in zip(hopping,ms) if not m<=cut]


def collect_hopping(h):
    """Collect the hoppings in a new list, one per direction, without those
    that cancel"""
    td = dict() # dictionary
    zero = h.intra*0.0 # initialize
    # zero + m starts each direction, as zero.copy() += m did, but without
    # a copy of zero per hopping: on a dense Nambu supercell those copies
    # were most of the time of add_pairing
    for t in h.hopping:
        key = tuple(t.dir)
        if key in td: td[key] += t.m # add
        else: td[key] = zero + t.m # first one
    ts = [Hopping(d=np.array(key),m=td[key]) for key in td]
    return _above_roundoff(h,ts)




class Hopping(): 
  def __init__(self,d=None,m=None):
      self.dir = np.array(d)
      self.m = m
  def copy(self):
      from copy import deepcopy
      return deepcopy(self)


def unit_cell_hoppings(h):
    """The (direction,matrix) pairs that a NON-multicell Hamiltonian's
    dedicated attributes stand for -- `inter` in one dimension,
    `tx/ty/txy/txmy` in two -- listing only the positive direction of each
    pair, since the opposite one is its dagger.

    This is the one place that knows which cells those attributes describe,
    so that `turn_multicell` below (which builds a Hamiltonian around them,
    and therefore has to copy) and a caller that only wants to *look* at
    them (which must not) cannot drift apart. The matrices returned are the
    Hamiltonian's own, not copies: read only."""
    if h.is_multicell:
        raise ValueError("unit_cell_hoppings needs a non-multicell "
                "Hamiltonian; a multicell one stores its hoppings in "
                "h.hopping already")
    if h.dimensionality == 0: return []
    elif h.dimensionality == 1: # one dimensional
        return [((1,0,0),h.inter)]
    elif h.dimensionality == 2: # two dimensional
        return [((1,0,0),h.tx),((0,1,0),h.ty),
                ((1,1,0),h.txy),((1,-1,0),h.txmy)]
    else:
        raise ValueError("unit_cell_hoppings is only defined up to two "
                "dimensions, since a 3d Hamiltonian is always multicell")


def turn_multicell(h):
    """Transform a normal hamiltonian into a multicell hamiltonian.

    Returns h itself, not a copy, when h is already multicell, which is
    what keeps this O(1) for read-only internal callers on hot paths (e.g.
    htk.kchain.detect_longest_hopping, once per energy in a decimation).
    Anything that modifies the result goes through h.get_multicell(),
    which copies."""
    if h.is_multicell: return h # if it is already multicell
    if h.dimensionality > 2: return h # 3d is always multicell
    ho = h.copy() # copy hamiltonian
    pairs = unit_cell_hoppings(h) # cells those attributes stand for
    # drop the attributes now superseded by the hopping list
    if h.dimensionality == 1: ho.inter = None
    elif h.dimensionality == 2:
      del ho.tx
      del ho.ty
      del ho.txy
      del ho.txmy
    dd = dict() # dictionary
    dd[(0,0,0)] = h.intra
    for (d,t) in pairs: # set_dictionary copies every matrix it stores
        dd[d] = t
        dd[tuple(-np.array(d))] = np.conjugate(t).T
    return set_dictionary(ho,dd) # return this Hamiltonian


def set_multihopping(ho,dd):
    """Set a multihopping as the Hamiltonian"""
    dd = dd.get_dict()
    return set_dictionary(ho,dd) # return this Hamiltonian



def set_dictionary(ho,dd):
    """Set a dictionary as the Hamiltonian"""
    if (0,0,0) in dd: ho.intra = dd[(0,0,0)].copy() # intracell
    elif len(dd)>0: ho.intra = 0*next(iter(dd.values())) # no block on cell 0
    else: ho.intra = 0*ho.intra # no block at all, a zero Hamiltonian
    hoppings = [] # list of hoppings
    for d in dd: # loop over hoppings
        t = dd[d] # matrix
        if d==(0,0,0): continue
        hopping = Hopping() # create object
        hopping.m = t.copy()
        hopping.dir = np.array(d)
        hoppings.append(hopping) # store
    ho.hopping = hoppings # store all the hoppings
    ho.is_multicell = True # multicell hamiltonian
    return ho




def hk_gen(h,**kwargs):
    """Generate a k dependent hamiltonian"""
    if not h.is_multicell:
        h = h.get_multicell()
    hopping = _above_roundoff(h,h.hopping) # the nonzero hoppings
    ## dense Hamiltonians, accelerated function ##
    if not h.is_sparse: # for dense Hamiltonians
        from .htk.bloch import bloch_hamiltonian_generator_dense
        return bloch_hamiltonian_generator_dense(h,hopping,**kwargs)
    ## sparse Hamiltonians, explicit function ##
    if h.dimensionality == 0: return lambda k: h.intra
    if h.dimensionality not in (1,2,3):
        raise ValueError("the Hamiltonian has an unsupported dimensionality "
                "for generating h(k)")
    intra = h.intra
    def hk(k):
        """k dependent hamiltonian, k goes from 0 to 1"""
        mout = intra.copy() # intracell term
        for t in hopping: # loop over matrices
            mout = mout + t.m * h.geometry.bloch_phase(t.dir,k) # k hopping
        return mout
    # the matrices and their lattice vectors, for the H(k) of a whole
    # k-mesh in one go (htk.eigenvectors.bloch_sum_batch). Not bloch_data,
    # which is one dense array
    ds = np.array([[0.,0.,0.]]+[t.dir for t in hopping],dtype=np.float64)
    hk.sparse_bloch_data = ([intra]+[t.m for t in hopping],
                            ds[:,0:h.dimensionality])
    return hk




from .htk.supercell import bulk2ribbon
from .htk.supercell import bulk2film




def rotate90(h):
  """ Rotate 90 degrees the Hamiltonian"""
  ho = h.copy() ; ho.turn_multicell() # copy, then to multicell form
  hoppings = []
  for i in range(len(ho.hopping)):
    tdir = ho.hopping[i].dir 
    ho.hopping[i].dir = np.array([tdir[1],tdir[0],tdir[2]]) # new direction
  ho.geometry.a1,ho.geometry.a2 = h.geometry.a2,h.geometry.a1
  if ho.geometry.has_fractional: ho.geometry.get_fractional() # follow them
  return ho




def clean(h,cutoff=1e-4):
  """Remove hoppings smaller than a certain quantity"""
  ho = h.copy() # copy hamiltonian
  raise NotImplementedError("multicell.clean is not implemented; use "
          "Hamiltonian.clean instead")



def supercell_hamiltonian(hin,nsuper=[1,1,1],sparse=True,ncut=None,
                             **kwargs):
  """The supercell Hamiltonian of nsuper=(n1,n2,n3) repetitions of the
  unit cell. Every hopping of the unit cell is kept, however many
  supercells away it lands; ncut, if given, drops the hoppings that land
  more than ncut supercells away along any direction, which changes the
  crystal"""
  if not hin.is_multicell: h = turn_multicell(hin)
  else: h = hin # nothing otherwise
  hr = h.copy() # copy hamiltonian
  if sparse: hr.is_sparse = True # sparse output
  # stuff about geometry
  hr.geometry = h.geometry.get_supercell(nsuper,**kwargs) # create supercell
  n1,n2,n3 = nsuper[0],nsuper[1],nsuper[2]
  nsuper_arr = np.array([n1,n2,n3])
  n = n1*n2*n3 # number of cells in the supercell
  pos = [] # positions inside the supercell
  for i in range(n1):
    for j in range(n2):
      for k in range(n3):
        pos.append((i,j,k)) # store position inside the supercell
  pos_index = {p:ii for ii,p in enumerate(pos)} # position -> index in the supercell
  def scatter(mdict,sparse):
    """The supercell of a {cell: matrix} dictionary of the unit cell, as a
    {supercell vector: matrix} dictionary that always holds (0,0,0). The
    block of one cell is the size of the matrices of mdict, so the same
    scatter serves the hoppings and an interaction in a smaller basis (the
    electron part of a Nambu Hamiltonian)"""
    # Cache each distinct primitive matrix's direction (as an array) and COO
    # form once: the same handful of matrices get reused for every one of
    # the n cells in the supercell below, so converting/allocating per cell
    # instead of per matrix would multiply that cost by n for no reason.
    entries = [(np.array(key),coo_matrix(m)) for key,m in mdict.items()]
    d = entries[0][1].shape[0] # dimension of a single cell block
    # Scatter every primitive-cell matrix directly onto the supercell block
    # it belongs to, instead of scanning all n*n cell pairs for every
    # candidate supercell direction (which is what this function used to
    # do, and which scales as n^2 times the number of candidate directions)
    contributions = {(0,0,0):[]} # supercell vector -> list of (ii,jj,coo)
    for ii,p in enumerate(pos):
      p = np.array(p)
      for key_arr,mc in entries:
        target = np.array([int(round(x)) for x in p+key_arr]) # neighboring cell
        dr_cell_arr = target//nsuper_arr # supercell lattice vector (floor div)
        if ncut is not None and np.max(np.abs(dr_cell_arr))>ncut:
            continue # outside the range the caller asked for
        pos_jj = tuple(target-dr_cell_arr*nsuper_arr) # position inside the supercell
        jj = pos_index[pos_jj]
        dr_cell = tuple(int(x) for x in dr_cell_arr)
        contributions.setdefault(dr_cell,[]).append((ii,jj,mc))
    def build_matrix(dr_cell):
      """Assemble the supercell block matrix for one supercell vector"""
      rows,cols,data = [],[],[]
      for (ii,jj,mc) in contributions[dr_cell]:
        rows.append(mc.row+ii*d)
        cols.append(mc.col+jj*d)
        data.append(mc.data)
      if rows:
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        data = np.concatenate(data)
      else:
        rows = np.array([],dtype=int)
        cols = np.array([],dtype=int)
        data = np.array([],dtype=np.complex128)
      mat = csc_matrix(coo_matrix((data,(rows,cols)),shape=(n*d,n*d)))
      if not sparse: mat = mat.todense() # dense matrix
      return mat
    return {dr_cell:build_matrix(dr_cell) for dr_cell in contributions}
  blocks = scatter(h.get_multihopping().get_dict(),sparse) # the hoppings
  hr.intra = blocks[(0,0,0)]
  hoppings = [] # list of hoppings
  for dr_cell,mat in blocks.items():
    if dr_cell==(0,0,0): continue # already stored as the intraterm
    # an absolute threshold would drop a weak long-range tail, so only a
    # block with no entry at all is skipped (see _has_entries)
    if _has_entries(mat):
      hopp = Hopping() # create object
      hopp.m = mat
      hopp.dir = np.array(dr_cell)
      hoppings.append(hopp)
  hr.hopping = hoppings # store the list
  # the interaction a mean field converged with is a cell-keyed dictionary
  # in the same orbital basis, so it goes through the same scatter, and it
  # stays dense if it was dense, as its consumers read it
  from .htk.supercell import map_interaction, keep_format
  map_interaction(hr,lambda v: keep_format(v,scatter))
  # the mesh a mean-field loop recorded, divided by the repetitions
  from .htk.supercell import set_supercell_nk
  set_supercell_nk(hr,h,[n1,n2,n3])
  return hr



from .current import derivative



def _has_entries(m):
  """Whether a dense or sparse matrix has an entry that is not exactly
  zero, the test of the parametric builders for keeping a cell.

  It used to be sum|m| > 1e-5, an absolute threshold, so a weak coupling
  such as 1e-7*exp(-d) kept its pairs inside the cell 0 and lost all its
  pairs to the images, and a cell and its supercell gave two different
  crystals. A threshold relative to the largest entry would still drop a
  weak tail next to a strong first neighbor, and a sum over a cell grows
  with the size of the cell, so no threshold is independent of the cell
  it is written in. Which cells are built is set by the cells and the
  rcut of the caller, so a cell is dropped only when nothing in it
  couples. A NaN counts as an entry, so that a check downstream sees it"""
  from scipy.sparse import issparse
  if issparse(m): return m.count_nonzero()>0
  return bool(np.any(np.asarray(m)!=0.))


def parametric_hopping_hamiltonian(h,cutoff=5,fc=None,rcut=5.0,
        spinful_generator=False,cells=None):
  """The Hamiltonian of the hopping function fc(r1,r2), on the cells of
  the box |n_k| <= cutoff, or on the list of cells (n1,n2,n3) if given,
  skipping a cell with no pair of sites within rcut. The matrices are
  sparse if h is.

  spinful_generator: fc returns the 2x2 spin block of each pair of sites
  instead of a number, and h must be spinful"""
  from .neighbor import parametric_hopping,parametric_hopping_spinful
  if spinful_generator:
    if fc is None:
      raise ValueError("a spinful hopping generator needs its hopping "
              "function, pass it as fc")
    if not h.has_spin:
      raise ValueError("a spinful hopping generator returns 2x2 spin "
              "blocks, so it needs a spinful Hamiltonian (has_spin=True)")
    def build(r1,r2):
        return parametric_hopping_spinful(r1,r2,fc,is_sparse=h.is_sparse)
  else:
    def build(r1,r2):
        return h.spinless2full(parametric_hopping(r1,r2,fc,
            is_sparse=h.is_sparse))
  if fc is None:
    rcut = 2.1 # stop in this neighbor
    def fc(r1,r2):
      r = r1-r2
      r = r.dot(r)
      if 0.9<r<1.1: return 1.0
      else: return 0.0
  r = h.geometry.r    # x coordinate 
  g = h.geometry
  h.is_multicell = True 
# first neighbors hopping, all the matrices
  a1, a2, a3 = g.a1, g.a2, g.a3
  h.intra = build(r,r) # intra matrix
  # generate directions
  if cells is None: dirs = h.geometry.neighbor_directions(n=cutoff)
  else: dirs = [tuple(int(x) for x in d) for d in cells] # those given
  # generate hoppings
  h.hopping = [] # empty list
  for d in dirs: # loop over directions
        i1,i2,i3 = d[0],d[1],d[2] # extract indexes
        if i1==0 and i2==0 and i3==0: continue
        t = Hopping() # hopping class
        da = a1*i1+a2*i2+a3*i3 # direction
        r2 = [ri + da for ri in r]
        if not close_enough(r,r2,rcut=rcut): # check if we can skip this one
#          print("Skipping hopping",[i1,i2,i3])
          continue
        t.m = build(r,r2)
        t.dir = [i1,i2,i3] # store direction
        if _has_entries(t.m): h.hopping.append(t) # not an empty cell
  return h







def parametric_matrix(h,cutoff=2,fm=None,cells=None,spinful_generator=False):
  """The Hamiltonian of the matrix generator fm(rs1,rs2) on the cells of
  the box |n_k| <= cutoff, or on the list of cells (n1,n2,n3) if given.

  spinful_generator: fm returns the spinful matrix, with the 2x2 spin
  block of each pair of sites, so it is not doubled"""
  from .neighbor import parametric_hopping
  if fm is None:
    raise ValueError("parametric_matrix needs a hopping function, pass it as "
            "fm")
  r = h.geometry.r    # x coordinate 
  g = h.geometry
  h.is_multicell = True
# first neighbors hopping, all the matrices
  a1, a2, a3 = g.a1, g.a2, g.a3
  if spinful_generator:
    h.has_spin = True
    def full(m): return m # already spinful
  else: full = h.spinless2full
  h.intra = full(fm(r,r)) # intra matrix
  # generate directions
  if cells is None: dirs = h.geometry.neighbor_directions(n=cutoff)
  else: dirs = [tuple(int(x) for x in d) for d in cells] # those given
  # generate hoppings
  h.hopping = [] # empty list
  def gett(d):
        i1,i2,i3 = d[0],d[1],d[2] # extract indexes
        if i1==0 and i2==0 and i3==0: return None
        t = Hopping() # hopping class
        da = a1*i1+a2*i2+a3*i3 # direction
        r2 = [ri + da for ri in r]
        t.m = full(fm(r,r2))
        t.dir = [i1,i2,i3] # store direction
        if _has_entries(t.m): return t # not an empty cell
        else: return None
#  from . import parallel
  ts = parallel.pcall(gett,dirs) # get hoppings
#  ts = [gett(d) for d in dirs] # get hoppings in serie
  ts = [x for x in ts if x is not None] # remove Nones
  h.hopping = ts # store
  return h



# rename this function
first_neighbors = parametric_hopping_hamiltonian

def read_from_file(input_file="hamiltonian.wan"):
  """Generate a function that return hopping matrices"""
  mt = np.genfromtxt(input_file) # get file
  m = mt.transpose() # transpose matrix
  nmax = int(np.max([np.max(m[i])for i in range(3)]))
  ncells = [nmax,nmax,nmax] # number of cells
  # read the hamiltonian matrices
  tlist = []
  norb = np.max([np.max(np.abs(m[3])),np.max(np.abs(m[4]))])
  norb = int(norb)
  zeros = np.array(np.zeros((norb,norb),dtype=np.complex128)) # zero matrix
  def get_t(i,j,k):
    mo = zeros.copy() # copy matrix
    found = False
    for l in mt: # look into the file
      if i==int(l[0]) and j==int(l[1]) and k==int(l[2]): # right hopping
        mo[int(l[3])-1,int(l[4])-1] = l[5] + 1j*l[6] # store element
        found  = True # matrix has been found
    if found:  return mo # return the matrix
    else: return None # return nothing if not found
  tdict = dict() # dictionary
  for i in range(-ncells[0],ncells[0]+1):
    for j in range(-ncells[1],ncells[1]+1):
      for k in range(-ncells[2],ncells[2]+1):
        matrix = get_t(i,j,k) # read the matrix
        if matrix is None: continue # skip if matrix not found
        tdict[(i,j,k)] = matrix # store matrix
  # now create the function
  def get_hopping(i,j,k):
    """Get hopping in a certain direction"""
    try: # look into the dictionary
      return tdict[(i,j,k)]
    except: return zeros  # return zero matrix if not found
  # check that the function returns a Hermitian Hamiltonian
  for i in range(-ncells[0],ncells[0]+1):
    for j in range(-ncells[1],ncells[1]+1):
      for k in range(-ncells[2],ncells[2]+1):
        dm = get_hopping(i,j,k) - dagger(get_hopping(-i,-j,-k))
        if np.sum(np.abs(dm))>0.0001:
          raise ValueError("the hopping generator read from file is not "
                  "Hermitian")
  print("Hopping generator is Hermitian")
  return get_hopping # return the function
     

def save_multicell(ns,ms,output_file="multicell.sym"):
  """Save a multicell Hamiltonian in a file"""
  fo = open(output_file,"w") # open file
  for (n,m) in zip(ns,ms): # loop over hoppings
    for i in range(m.shape[0]):
      for j in range(m.shape[0]):
        fo.write(str(n[0])+"    ") # cell number
        fo.write(str(n[1])+"    ") # cell number
        fo.write(str(n[2])+"    ") # cell number
        fo.write(str(i+1)+"    ") # index
        fo.write(str(j+1)+"    ") # index
        fo.write(str(m[i,j].real)+"    ") # index
        fo.write(str(m[i,j].imag)+"\n") # index
  fo.close() # close file



def pairs2hopping(ps):
  """Takes as input a list of pairs vector/matrix, return a list of classess"""
  hopping = [Hopping(d,m) for (d,m) in ps] # empty list
  return hopping



def close_enough(rs1,rs2,rcut=2.0):
    """Check if any pair of points from rs1 and rs2 are within rcut of
    each other.

    Uses a KD-tree instead of the all-pairs O(len(rs1)*len(rs2)) scan in
    close_enough_bruteforce below: that scan has an early exit for the
    common "yes, they're close" case, but confirming "no, nothing is
    close" -- which happens routinely here, e.g. for a candidate
    lattice-cell shift too far to matter -- still needs the full scan,
    measured at ~10s for two ~1e4-site position sets."""
    from scipy.spatial import cKDTree
    rs1 = np.asarray(rs1,dtype=np.float64)
    rs2 = np.asarray(rs2,dtype=np.float64)
    if len(rs1)==0 or len(rs2)==0: return False
    dists,_ = cKDTree(rs1).query(rs2,k=1)
    return bool(np.any(dists<rcut))


@jit(nopython=True,cache=True)
def close_enough_bruteforce(rs1,rs2,rcut=2.0):
    """O(len(rs1)*len(rs2)) reference implementation of close_enough,
    kept for testing against (see tests/geometry/test_neighbor_kdtree.py
    -- or wherever the corresponding regression test lives)."""
    rcut2 = rcut*rcut # square of the distance
    for ri in rs1:
      for rj in rs2:
        dr = ri - rj # vector
        dr = dr.dot(dr) # distance
        if dr<rcut2: return True
    return False



def no_multicell_mismatch(h,h1):
  """Frobenius norm of the difference between the hoppings of the
  multicell Hamiltonian h and the ones that its non-multicell form h1
  stands for, the intracell block included. It is zero unless h has a
  hopping that the non-multicell form cannot hold, for instance one whose
  opposite direction is not its dagger. No matrix is copied besides the
  daggers and the differences."""
  from scipy.sparse import issparse
  d0 = dict()
  d0[(0,0,0)] = h.intra
  for t in h.hopping: d0[tuple(int(x) for x in t.dir)] = t.m
  d1 = {(0,0,0): h1.intra}
  for (d,t) in unit_cell_hoppings(h1):
    d1[tuple(d)] = t
    d1[tuple(-x for x in d)] = dagger(t)
  total = 0.
  for key in set(d0)|set(d1):
    if key in d0 and key in d1: m = d0[key] - d1[key]
    else: m = d0[key] if key in d0 else d1[key]
    if issparse(m): total += np.sum(np.abs(m.data)**2)
    else: total += np.sum(np.abs(np.asarray(m))**2)
  return np.sqrt(total)


def turn_no_multicell(h,tol=1e-5):
  """Converts a Hamiltonian into the non multicell form"""
  from .htk.kchain import detect_longest_hopping
  # the contract is a new Hamiltonian, so the two pass-through cases return
  # a copy and never an alias of the input, which the caller would mutate
  if not h.is_multicell: return h.copy() # Hamiltonian is already fine
  if detect_longest_hopping(h)>1: # error
    raise ValueError("turn_no_multicell only works for Hamiltonians with "
            "first-neighbor-cell hoppings, this one couples cells further "
            "apart")
  if h.dimensionality>2: return h.copy() # too high dimensionality
  ho = h.copy() # copy Hamiltonian
  ho.is_multicell = False
  if ho.dimensionality==0: pass
  elif ho.dimensionality==1:
    ho.inter = ho.intra*0.
  elif ho.dimensionality==2:
    ho.tx = ho.intra*0.
    ho.txy = ho.intra*0.
    ho.txmy = ho.intra*0.
    ho.ty = ho.intra*0.
  else: 
    raise ValueError("turn_no_multicell only supports dimensionalities 0, 1 "
            "and 2")
  for t in h.hopping: # loop over hoppings
    if h.dimensionality==0: pass # one dimensional
    elif h.dimensionality==1: # one dimensional
      if t.dir[0]==1 and t.dir[1]==0 and t.dir[2]==0: # 
        ho.inter = t.m # store
      elif np.sum(np.abs(t.m))>tol and np.max(np.abs(t.dir))>1: # Uppps, not possible
        raise ValueError("this 1d Hamiltonian couples cells further apart "
                "than first neighbors, and has no non-multicell form")
    elif h.dimensionality==2: # two dimensional
      if t.dir[0]==1 and t.dir[1]==0 and t.dir[2]==0: # 
        ho.tx = t.m # store
      elif t.dir[0]==0 and t.dir[1]==1 and t.dir[2]==0: # 
        ho.ty = t.m # store
      elif t.dir[0]==1 and t.dir[1]==1 and t.dir[2]==0: # 
        ho.txy = t.m # store
      elif t.dir[0]==1 and t.dir[1]==-1 and t.dir[2]==0: # 
        ho.txmy = t.m # store
      elif np.sum(np.abs(t.m))>tol and np.max(np.abs(t.dir))>1: # Uppps, not possible
        raise ValueError("this 2d Hamiltonian couples cells further apart "
                "than first neighbors, and has no non-multicell form")
    else: 
      raise ValueError("turn_no_multicell only supports dimensionalities 0, "
              "1 and 2")
  ho.hopping = [] # empty list
  return ho



from .htk.kchain import kchain

#
#def kchain(h,k=[0.,0.,0.]):
#    """Return the onsite and hopping for a particular k"""
#    if not h.is_multicell: h = h.get_multicell()
#    # make a check that only NN matters
#    try:
#        hnn = h.get_no_multicell() # no multicell Hamiltonian
#    except:
#        print("Hopping beyong NN unit cells in kchain, stopping")
#        exit()
#    dim = h.dimensionality # dimensionality
#    if dim==1: # 1D
#        for t in h.hopping:
#            if t.dir[0]==1: return h.intra,t.m
#        raise
#    elif dim>1: # 2D or 3D
#      intra = np.zeros(h.intra.shape) # zero amtrix
#      inter = np.zeros(h.intra.shape) # zero amtrix
#      intra = h.intra # initialize
#      for t in h.hopping: # loop over hoppings
#        tk = t.m * h.geometry.bloch_phase(t.dir,k) # k hopping
#        if t.dir[dim-1]==0: intra = intra + tk # add contribution 
#        if t.dir[dim-1]==1: inter = inter + tk # add contribution 
#      return intra,inter 
#    else: raise
#
#


def _largest_entries(h):
    """The largest modulus of the entries of a Hamiltonian between two
    different sites, in the cell and between cells, and of every entry.
    With the Nambu spinor they are read on the electron block. For an
    Embedding they are those of the crystal and of the embedded cell"""
    from scipy.sparse import issparse, coo_matrix
    from .embedding import Embedding
    spin = 2 if h.has_spin else 1 # electron components of a site
    nper = 4 if h.has_eh else spin # every component, 4i, 4i+1 the electrons
    site = np.repeat(np.arange(h.intra.shape[0]//nper),spin)
    e = nper*site + np.arange(len(site))%spin # electrons
    # the dictionary of an Embedding has the embedded cell only
    hop,every = _largest_entries(h.H) if isinstance(h,Embedding) else (0.,0.)
    for (d,m) in h.get_dict().items():
        a = m[e,:][:,e]
        # the stored entries only, so a sparse block stays sparse
        a = coo_matrix(a) if issparse(a) else coo_matrix(np.asarray(a))
        v = np.abs(a.data)
        if len(v)==0: continue
        every = max(every,float(v.max()))
        if not np.any(np.array(d)): # the onsite terms are not hoppings
            v = v[site[a.row]!=site[a.col]]
        if len(v)>0: hop = max(hop,float(v.max()))
    return hop,every


def hopping_scale(h):
    """The largest hopping of a Hamiltonian: the largest modulus of its
    entries between two different sites, in the cell and between cells.
    With the Nambu spinor it is read on the electron block. Without any
    hopping (or with one that is only rounding), isolated sites, it is the
    largest entry instead"""
    hop,every = _largest_entries(h)
    return hop if hop>1e-12*every else every


def energy_unit(h,coupling=0.):
    """The unit of energy of the defaults of a mean-field loop: the largest
    hopping of h. Without any hopping (or with one that is only rounding),
    as in a spinon Hamiltonian before its loop, it is coupling, the largest
    one of the interaction (scftk.convergence.largest_coupling), and 1, the
    energies as they are, without that either. For an Embedding it is the one
    of the crystal and of the embedded cell"""
    hop,every = _largest_entries(h)
    if hop>1e-12*max(1.,every): return hop
    return coupling if coupling>0. else 1.


def get_hopping_dict(h):
    """Return the hopping dictionary"""
    h = turn_multicell(h) # read only, the matrices are copied below
    out = dict()
    out[(0,0,0)] = h.intra.copy()
    for t in _above_roundoff(h,h.hopping):
        out[tuple(t.dir)] = t.m.copy() # store
    return out # return


#
#def multiply_hopping_dict(hop1,hop2):
#    """Multiply two hopping dictionaries"""
#    out = dict() # create dictionary
#    for key1 in hop1:
#        for key2 in hop2:
#            key = tuple(np.array(key1) + np.array(key2))
#            m = hop1[key1]@hop2[key2] # multiply
#            if np.max(np.abs(m))>1e-6: # if non-zero
#                if key in out: out[key] = out[key] + m # add
#                else: out[key] = m # store
#    return out # return output
#
#
#
#def add_hopping_dict(hop1,hop2):
#    """Multiply two hopping dictionaries"""
#    out = dict() # create dictionary
#    keys = [key1 for key1 in hop1]
#    for key2 in hop2:
#        if key2 not in keys: keys.append(key2) # store
#    for key in keys:
#        m = 0 # initialize
#        if key in hop1: m = m + hop1[key]
#        if key in hop2: m = m + hop2[key]
#        out[key] = m # store
#    return out
#
#
#
#class MultiHopping():
#    """Class for a multihopping"""
#    def __init__(self,a=dict()):
#        if type(a)==dict: # dictionary type
#            self.dict = a # dictionary
#        else: return NotImplemented
#    def __add__(self,a):
#        if type(a)!=MultiHopping: return NotImplemented
#        out = MultiHopping() # create a new object
#        out.dict = add_hopping_dict(self.dict,a.dict)
#        return out
#    def __mul__(self,a):
#        from .hamiltonians import is_number
#        if type(a)==MultiHopping: 
#            out = MultiHopping() # create a new object
#            out.dict = multiply_hopping_dict(self.dict,a.dict)
#            return out
#        elif is_number(a):
#            out = MultiHopping() # create a new object
#            for key in self.dict:
#                out.dict[key] = a*self.dict[key] 
#            return out
#        else: return NotImplemented
#    def __rmul__(self,a): return self*a
#    def __neg__(self): return (-1)*self
#    def __sub__(self,a): return self + (-self)
#    def get_dict(self):
#        return self.dict # dictionary
#    def get_dagger(self):
#        out = MultiHopping() # create a new object
#        for key in self.dict:
#            out.dict[key] = np.conjugate(self.dict[key]).T
#        return out
#
#
#
#
#

from .multihopping import MultiHopping

