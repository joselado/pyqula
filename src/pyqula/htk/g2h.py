import numpy as np

from .. import specialhopping
from ..neighbor import shell_reach

def get_hamiltonian(self,tij=None,has_spin=True,
                        is_sparse=None,spinful_generator=False,nc=None,
                        non_hermitian = False,
                        is_multicell=False,mgenerator=None,**kwargs):
    """ Create the hamiltonian for this geometry. By default, it assumes
    first neighbor hopping, between the sites at distance 1. A strained
    lattice, whose bonds have different lengths, raises a ValueError: build
    it without strain and use h.add_strain, or pass tij as a function
        - has_spin = True, whether if to include spin degree of freedom
        - is_sparse = None, use sparse representation. None is sparse when
          the matrix is larger than limits.densedimension (orbitals per
          cell, spin included) and dense otherwise; True or False forces it
        - tij = None, either a function returning the spatially dependent
          hopping, a specialhopping.HoppingGenerator, or a list of the
          1st,2nd,3rd... neighbor hoppings
        - is_multicell = False, store the hoppings as a multicell dictionary
        - mgenerator = None, generator of the full hopping matrix
        - nc = None, the cells a function or a generator is evaluated on,
          the box |n_k| <= nc (also accepted as cutoff); None is every cell
          that holds a pair of sites within rcut (specialhopping.cells_within)
        - rcut = None, the distance a function or a generator reaches: every
          pair of sites farther than rcut is zero. None is 5.0 in a periodic
          system, and no cut in a finite one or on a box of cells (nc,
          cutoff), where every pair is kept. A list of shells reaches its
          last shell, and rcut with it is a TypeError
    A function or a generator on a 1D or 2D lattice is built as multicell,
    on every cell within its range, since the single-cell storage keeps
    only the neighboring cells and a farther hopping was dropped
    (future_development/hopping_range.md). A Hermitian one is evaluated on
    one cell R of each pair R, -R, and the hopping to -R is the adjoint, as
    the single-cell storage did, so it is Hermitian by construction also
    for a function that depends on the absolute position.
    An unknown keyword is an error rather than being ignored.
    """
    ### Perform some initial sanity checks
    # `fun` is what this argument used to be called before it was renamed
    # to `tij`. It is still spelled that way in several places (spinwaves,
    # surface_TI, operators.get_sublattice_hopping_generator, examples),
    # and until now it was silently dropped -- so those built a plain
    # first-neighbor Hamiltonian instead of the one their hopping function
    # describes.
    if "fun" in kwargs:
        if tij is not None:
            raise TypeError("got both 'tij' and its old name 'fun'; pass "
              +"only one of them")
        tij = kwargs.pop("fun")
    # anything not consumed here is only meaningful for the multicell
    # builders below; unknown keywords used to be dropped in silence, so a
    # misspelled has_spin/is_sparse quietly gave the default Hamiltonian
    forwardable = ["cutoff","rcut"] # accepted by the multicell builders
    unknown = [k for k in kwargs if k not in forwardable]
    if len(unknown)>0:
        raise TypeError("get_hamiltonian() got unexpected keyword "
          +"argument(s) "+str(sorted(unknown))+"; the accepted ones are "
          +str(["tij","has_spin","is_sparse","spinful_generator","nc",
                "non_hermitian","is_multicell","mgenerator"]+forwardable))
    nc_given = nc is not None # the box of cells asked for, if any
    rcut = kwargs.pop("rcut",None) # the distance a hopping reaches
    ## in case tij is an iterable with hoppings
    from ..checkclass import is_iterable
    last_shell = None # the distance of the last shell of a list
    if is_iterable(tij): # tij is an iterable
        if rcut is not None:
            raise TypeError("got rcut and a list of shells tij=[t1,t2,...], "
                    "two ranges for the same hopping; a list reaches its "
                    "last shell, so pass only one of them")
        ts = tij # overwrite the 1st, 2nd etc hoppings
        ds = self.neighbor_distances(n=len(ts))[0:len(ts)] # the shells
        mgenerator = specialhopping.distance_hopping_matrix(ts,ds)
        is_multicell = True # overwrite
        # the cells that hold a pair within the last shell: a box of
        # 2*len(ts)+1 cells missed a first neighbor of a sheared cell and
        # was far too large for a supercell
        nc = None
        last_shell = shell_reach(ds)
        tij = None # set tij to None
    if type(tij)==specialhopping.HoppingGenerator: # for hopping generator
        mgenerator = tij.f # store the function
        tij = None # and set to None
    if self.dimensionality==3: is_multicell=True
    # a function or a generator is built as multicell, on every cell
    # within its range: the single-cell storage of 1d and 2d (inter, tx,
    # ty, txy, txmy) keeps only the neighboring cells, and on the
    # triangular lattice it lost 4 of the 6 second-neighbor bonds
    if self.dimensionality in [1,2] and (tij is not None or
            mgenerator is not None):
        is_multicell = True
    # the default first-neighbor hopping keeps the single-cell storage,
    # which most code reads, unless a first neighbor lies outside its 9
    # cells, as on a strongly sheared cell (a2' = a2 + 6 a1)
    if self.dimensionality in [1,2] and tij is None and mgenerator is None \
            and not is_multicell and neighbor_outside_cells(self):
        is_multicell = True
    if tij is None and mgenerator is None: # every first neighbor, or none
        from ..check import require_every_bond,FIRST_NEIGHBORS
        from ..multicell import DEFAULT_WINDOW
        require_every_bond(self,"the default first-neighbor hopping",
                window=DEFAULT_WINDOW if is_multicell else FIRST_NEIGHBORS)
    if is_sparse is None: # dense, unless the matrix is too large for it
        from .. import limits
        n = len(self.r)*(2 if (has_spin or spinful_generator) else 1)
        is_sparse = n>limits.densedimension
    from ..hamiltonians import Hamiltonian
    h = Hamiltonian(self)  # create the object
    h.is_sparse = bool(is_sparse)
    h.non_hermitian = non_hermitian # non Hermitian flag
    h.has_spin = has_spin
    h.is_multicell = is_multicell
    if is_multicell:  # workaround for multicell hamiltonians
        from ..multicell import parametric_hopping_hamiltonian
        from ..multicell import parametric_matrix
        # the cut on pairs: rcut if given, else 5.0 in a periodic system,
        # and none on a box of cells (nc, cutoff, a list) or a finite system
        box = nc is not None or "cutoff" in kwargs
        if rcut is not None: cut = float(rcut)
        elif box or self.dimensionality==0: cut = None
        elif last_shell is not None: cut = None # only the shells are set
        else: cut = 5.0
        reach = cut if cut is not None else 5.0 # the cells to evaluate
        if last_shell is not None: reach = last_shell
        if tij is None and mgenerator is None: reach = 1.1 # first neighbors
        # a Hermitian Hamiltonian is evaluated on one cell of each pair R,
        # -R and the other is its adjoint; a non-Hermitian one on both
        cells = hopping_cells(self,nc,nc_given,kwargs,rcut=reach,
                half=not non_hermitian)
        if spinful_generator: h.has_spin = True # 2x2 blocks per pair
        if mgenerator is not None: # if mgenerator is given
            h = parametric_matrix(h,fm=mgenerator,cells=cells,
                    spinful_generator=spinful_generator)
        else:
            h = parametric_hopping_hamiltonian(h,fc=tij,cells=cells,
                    rcut=reach+_TOL,spinful_generator=spinful_generator,
                    **kwargs) # add hopping
        if cut is not None and (tij is not None or mgenerator is not None):
            cut_pairs(h,cut) # every pair farther than rcut is zero
        if not non_hermitian: add_reverse_cells(h) # the hopping to -R
    else: # non multicell
        if tij is None and mgenerator is None: # no function given
          h.first_neighbors()  # create first neighbor hopping
        else: # function or mgenerator given
          # a finite system, a periodic one is multicell here
          from ..hamiltonians import generate_parametric_hopping
          h = generate_parametric_hopping(h,f=tij,
                    spinful_generator=spinful_generator,
                    mgenerator=mgenerator) # add hopping
          if rcut is not None: cut_pairs(h,float(rcut)) # only if asked
    # ensure right sparsity structure
    if not is_sparse: 
        h = h.get_dense() # dense Hamiltonian
    else:
        h.turn_sparse() # sparse Hamiltonian
    if tij is not None and not non_hermitian: # a Hermitian one from a function
        mismatch = reciprocity_mismatch(h,tij,spinful_generator,
                single_direction=True)
        if mismatch>1e-8:
            import warnings
            stored = ("each bond between cells keeps one of its two "
                "directions and takes the other as its adjoint, and an "
                "intra-cell block that is not Hermitian is kept as it is")
            warnings.warn("the hopping function tij is not reciprocal, "
              +"t(r_i,r_j) differs from t(r_j,r_i)^* by up to "
              +"%.3g relative to the largest hopping, but the " % mismatch
              +"Hamiltonian is built as Hermitian: "+stored+". Pass "
              +"non_hermitian=True for a non-reciprocal hopping",
              stacklevel=3)
    return h # return the object


def is_forward(d):
    """Whether the cell d is the one of the pair d, -d that is evaluated:
    its first nonzero index is positive"""
    for x in d:
        if x!=0: return x>0
    return False # the cell 0


_TOL = 1e-6 # a shell sitting exactly at rcut is kept whole


def hopping_cells(g,nc,nc_given,kwargs,rcut=5.0,half=True):
    """The cells (n1,n2,n3) a hopping function or generator is evaluated
    on: the box |n_k| <= nc, which the multicell builders call cutoff, or
    else every cell with a pair of sites within rcut. With half, one cell
    of each pair d, -d (is_forward), the other being its adjoint. The cell
    0 is not in the list, the builders evaluate it apart. Pops cutoff from
    kwargs"""
    if "cutoff" in kwargs:
        if nc_given:
            raise TypeError("got both nc and cutoff, two names of the box "
                    "of cells of a hopping; pass only one of them")
        nc = kwargs.pop("cutoff")
    if nc is None:
        cells = specialhopping.cells_within(g,rcut)
    else:
        from ..neighbor import neighbor_directions
        cells = [tuple(int(x) for x in d) for d in neighbor_directions(g,nc)]
    cells = [c for c in cells if c!=(0,0,0)]
    if half: cells = [c for c in cells if is_forward(c)]
    return cells


def neighbor_outside_cells(g):
    """Whether a first neighbor of g, at distance 1, lies in a cell outside
    |n_k| <= 1, which the single-cell storage of 1d and 2d (inter, tx, ty,
    txy, txmy and their adjoints) cannot hold"""
    from ..neighbor import find_first_neighbor
    r = np.array(g.r)
    A = np.array([g.a1,g.a2,g.a3])
    for c in specialhopping.cells_within(g,1.01):
        if max(abs(x) for x in c)<=1: continue # in the single-cell storage
        if len(find_first_neighbor(r,r+np.array(c,dtype=float)@A))>0:
            return True
    return False


def cut_pairs(h,rcut):
    """Zero every entry of a pair of sites farther than rcut, |r_j+R-r_i| >
    rcut, in the cell 0 and in every cell R of a multicell Hamiltonian, and
    drop a cell left with no entry. Each distance shell is kept or dropped
    whole, which selecting cells alone does not do: a kept cell also holds
    pairs beyond rcut"""
    import scipy.sparse as sp
    g = h.geometry
    r = np.array(g.r)
    ns = h.intra.shape[0]//len(r) # entries per site, two with spin
    A = np.array([g.a1,g.a2,g.a3])
    def cut(m,d):
        c = sp.coo_matrix(m)
        R = np.array(d,dtype=float)@A
        dist = np.linalg.norm(r[c.col//ns]+R-r[c.row//ns],axis=1)
        keep = dist<=rcut+_TOL
        out = sp.coo_matrix((c.data[keep],(c.row[keep],c.col[keep])),
                shape=m.shape)
        out = out.tocsc() if sp.issparse(m) else out.toarray()
        return out,int(np.sum(keep))
    h.intra = cut(h.intra,[0,0,0])[0]
    if not h.is_multicell: return # a finite system, the cell 0 only
    hopping = []
    for t in h.hopping:
        t.m,n = cut(t.m,[int(x) for x in t.dir])
        if n>0: hopping.append(t)
    h.hopping = hopping


def add_reverse_cells(h):
    """Add to a multicell Hamiltonian evaluated on the forward cells
    (is_forward) the hopping to each cell -d, as the adjoint of the
    hopping to d"""
    from ..multicell import Hopping
    from ..algebra import dagger
    out = []
    for t in h.hopping:
        out.append(t)
        out.append(Hopping(d=[-int(x) for x in t.dir],m=dagger(t.m)))
    h.hopping = out


def _max_abs(m):
    """Largest absolute value of a dense or sparse matrix, 0 if empty"""
    import scipy.sparse as sp
    if sp.issparse(m): m = m.tocoo().data
    m = np.abs(np.asarray(m))
    return float(np.max(m)) if m.size>0 else 0.


def _entries(m):
    """(rows,cols,values) of the nonzero entries of a dense or sparse matrix"""
    import scipy.sparse as sp
    if sp.issparse(m):
        m = m.tocoo()
        return m.row,m.col,m.data
    m = np.asarray(m)
    rows,cols = np.nonzero(m)
    return rows,cols,m[rows,cols]


def reciprocity_mismatch(h,tij,spinful_generator=False,
        single_direction=False):
    """Largest |t_ij - t_ji^*| of a Hamiltonian built as Hermitian from the
    hopping function tij, relative to its largest hopping.

    The intra-cell block holds both directions of each of its bonds, so it
    is compared with its adjoint. For the bonds between cells tij is
    evaluated in the opposite direction at every nonzero bond, which costs
    as many calls as there are bonds rather than a second build.

    single_direction: the Hamiltonian was built with a single direction of
    each bond between cells, the forward cells of is_forward, and the
    other taken as its adjoint, so only the directions that were evaluated
    from tij are checked; the derived ones would compare tij with its
    lattice translate instead, which a reciprocal function that is not
    periodic in the lattice would fail"""
    from ..multicell import unit_cell_hoppings
    g = h.geometry
    r = np.array(g.r)
    mats = [h.intra]
    mismatch = _max_abs(h.intra - np.conjugate(h.intra).T)
    if h.is_multicell: pairs = [(t.dir,t.m) for t in h.hopping]
    else: pairs = unit_cell_hoppings(h)
    if single_direction: # the directions evaluated from tij, see above
        pairs = [(d,m) for (d,m) in pairs if is_forward(d)]
    spinful = spinful_generator or h.has_spin # two entries per site
    for d,m in pairs:
        mats.append(m)
        R = d[0]*np.array(g.a1) + d[1]*np.array(g.a2) + d[2]*np.array(g.a3)
        cache = dict() # tij in the opposite direction, per pair of sites
        rows,cols,vals = _entries(m)
        for a,b,v in zip(rows,cols,vals):
            i,j = (a//2,b//2) if spinful else (a,b)
            if (i,j) not in cache: cache[(i,j)] = tij(r[j]+R,r[i])
            t = cache[(i,j)] # hopping from r_j+R back to r_i
            if spinful_generator: t = np.asarray(t)[b%2,a%2]
            mismatch = max(mismatch,abs(t - np.conjugate(v)))
    scale = max([_max_abs(m) for m in mats]+[0.])
    return mismatch/scale if scale>0. else 0.

