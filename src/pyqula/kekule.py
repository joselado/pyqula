import inspect
import hashlib
import numpy as np
from . import geometry


remove_duplicated = geometry.remove_duplicated_positions

### Routines dealing with Kekule order ###

# The two ends of a bond, of length 1, can be at different heights, up to
# h=max_step (1/3 in the buckled honeycomb of the diamond structure). A
# buckled hexagon is flatter seen from above, so the squares of its distances
# are shorter than in the flat one: 4-3h^2 between opposite sites, 9-9h^2
# between the hexagons of a Kekule pattern and 1-3h^2/4 between a site and the
# center of its hexagon
max_step = 0.4
layer_gap = 0.5 # two layers are separated by at least this height

def hexagon_centers(r1, r2=None):
    """
    Return the centers of an hexagon (vectorized: for honeycomb-derived
    position sets this used to be an O(N^2) pure-Python double loop, one
    of the dominant costs of building any Kekule-textured coupling)
    """
    r1 = np.asarray(r1)
    r2 = r1 if r2 is None else np.asarray(r2)
    # the pairs at distance 2 from a KD-tree, in the row-major order of
    # the n x n array of distances that this used to build (an 80 GB
    # array at 100,000 sites), since the centers found first are the
    # ones retain() starts from
    from scipy.spatial import cKDTree
    near = cKDTree(r1).query_ball_tree(cKDTree(r2),np.sqrt(4.1))
    ii = np.repeat(np.arange(len(r1)),[len(x) for x in near])
    jj = np.array([j for x in near for j in sorted(x)],dtype=int)
    diff = r1[ii] - r2[jj]
    d2 = np.sum(diff*diff,axis=-1) # squared distances of those pairs
    keep = (d2>3.9-3.*max_step**2) & (d2<4.1) # centers of an hexagon
    # the heights of two opposite sites, one of each sublattice, differ by the
    # step of the layer, and by a bond length or more in the tilted hexagons
    # between two layers of a stack, which are left out
    keep = keep & (np.abs(diff[:,2])<max_step)
    return (r1[ii[keep]] + r2[jj[keep]])/2. # midpoints


def _fast_remove_duplicated(r,tol=1e-3):
    """Deduplicate a position array, keeping the first of the points within
    tol of each other, with a KD-tree, which avoids the O(N^2) generic
    geometry.remove_duplicated_positions for the (often large, since
    hexagon_centers finds every center many times over) hexagon-center lists
    built here"""
    from scipy.spatial import cKDTree
    if len(r)==0: return np.zeros((0,3))
    r = np.asarray(r)
    near = cKDTree(r).query_ball_point(r,tol) # the point itself included
    return r[[min(x)==i for (i,x) in enumerate(near)]]


def _retain_mask(centers,d,start_index):
    """Boolean mask of the centers reachable from centers[start_index]
    by a breadth-first flood fill over mutual distance d (the connected
    component of the "distance d" adjacency graph containing that
    point). Vectorized: each iteration checks the whole remaining point
    set against the current frontier with numpy broadcasting instead of
    a double Python loop."""
    from scipy.spatial import cKDTree
    centers = np.asarray(centers)
    n = len(centers)
    kept = np.zeros(n,dtype=bool)
    kept[start_index] = True
    d2lo,d2hi = d*d*(1.-max_step**2)-0.1,d*d+0.1
    tree = cKDTree(centers)
    frontier = np.array([start_index])
    while len(frontier)>0:
        # the neighbors of the frontier from the KD-tree, rather than the
        # frontier against every center, which grows as n^2
        lists = tree.query_ball_point(centers[frontier],np.sqrt(d2hi))
        jj = np.array([j for x in lists for j in x],dtype=int)
        ff = np.repeat(frontier,[len(x) for x in lists])
        diff = centers[ff] - centers[jj]
        d2 = np.sum(diff*diff,axis=-1)
        near = np.zeros(n,dtype=bool)
        near[jj[(d2>d2lo) & (d2<d2hi)]] = True
        new = near & (~kept)
        if not np.any(new): break
        kept = kept | new
        frontier = np.where(new)[0]
    return kept


def retain(centers,d=3.0,start_index=0):
    """
    Retain only the centers that are part of the same (mutually spaced
    by d) sublattice as centers[start_index], found by a breadth-first
    flood fill (the connected component of the "distance d" adjacency
    graph containing that point). Note this only returns the single
    component reachable from start_index: if centers spans several
    physically disconnected sheets/islands (different layers, separate
    flakes...), the other components are silently dropped. Unioning
    flood-filled components blindly is not a safe fix for that (it
    cannot distinguish "a different disconnected piece of the same
    coset" from "a different coset that also happens to be internally
    connected").
    """
    centers = np.asarray(centers)
    return centers[_retain_mask(centers,d,start_index)]


def _layer_index(cs):
    """The layer of each center. A layer is a run of heights without a gap,
    so it can be slightly tilted or corrugated"""
    order = np.argsort(cs[:,2])
    layer = np.zeros(len(cs),dtype=int)
    layer[order] = np.cumsum(np.diff(cs[order,2],prepend=-np.inf)>layer_gap)
    return layer


_positions_cache = {} # cache of kekule_positions(r), keyed by a hash of r


def kekule_positions(r):
    """
    Returns the positions defining a Kekule ordering (the single,
    arbitrary registry historically picked by this function: the one
    containing the first hexagon center found). Cached by position
    content, since this is the expensive part of building any
    Kekule-textured coupling and callers (add_kekule, chiral_kekule...)
    tend to recompute it from scratch on every call for what is usually
    the same underlying geometry.
    """
    key = hashlib.sha1(np.round(np.asarray(r),6).tobytes()).hexdigest()
    if key in _positions_cache: return _positions_cache[key]
    cs = hexagon_centers(r,r) # return the centers
    cs = _fast_remove_duplicated(cs) # remove duplicated
    # the centers keep their order inside of a layer, since the first one
    # selects the registry
    layer = _layer_index(cs)
    cso = [] # output list
    for il in np.unique(layer):
        csi = cs[layer==il] # this layer
        csi = retain(csi,d=3.0,start_index=0) # retain only centers at distance 3
        cso = cso + np.array(csi).tolist() # store
    out = np.array(cso) # return array
    _positions_cache[key] = out
    return out


def _require_hexagon_bonds(r1,r2,cs):
    """Raise unless a first-neighbor bond between the sites r1 of the cell
    and r2 of the crystal lies on a hexagon of the registry cs. The centers
    are the midpoints of two sites at distance 2, which a square lattice has
    too, so cs is not empty there"""
    from scipy.spatial import cKDTree
    r1,r2 = np.asarray(r1),np.asarray(r2)
    if len(cs)>0:
        near = cKDTree(r1).query_ball_tree(cKDTree(r2),np.sqrt(1.01))
        ii = np.repeat(np.arange(len(r1)),[len(x) for x in near])
        jj = np.array([j for x in near for j in x],dtype=int)
        kept,_ = _registry_centers(r1[ii],r2[jj],_registry_tree(cs))
        if np.any(kept): return
    raise ValueError("a Kekule coupling lives on the hexagons of first "
            "neighbors of a honeycomb-like lattice, and no bond of this "
            "geometry is on one")


def periodic_kekule_positions(g,rcut=6.):
    """The centers of kekule_positions for the geometry g, around every site
    of its cell. They are looked for in every cell with a site closer than
    rcut, since g.multireplicas(2) is a narrow strip for a sheared cell and
    the flood fill of retain does not get out of its corner. The first
    center of each layer is the one that g.multireplicas(2) gives, which
    selects the registry"""
    from scipy.spatial import cKDTree
    from .specialhopping import cells_within
    first = kekule_positions(g.multireplicas(2))
    if g.dimensionality==0:
        _require_hexagon_bonds(g.r,g.r,first)
        return first
    cells = set(cells_within(g,rcut))
    cells |= set(tuple(int(x) for x in d) for d in g.neighbor_directions(2))
    r = np.concatenate([g.replicas(d=d) for d in sorted(cells)])
    cs = _fast_remove_duplicated(hexagon_centers(r))
    if len(first)==0 and len(cs)>0: # too narrow a strip, take the closest one
        first = cs[[np.argmin(np.sum((cs-np.mean(g.r,axis=0))**2,axis=1))]]
    layer = _layer_index(cs)
    out = []
    for il in np.unique(layer):
        csi = cs[layer==il] # this layer
        dist,j = cKDTree(csi).query(first,distance_upper_bound=1e-3)
        found = np.flatnonzero(np.isfinite(dist)) # those in this layer
        if len(found)==0: continue # a layer too far from the cell
        out.append(retain(csi,d=3.0,start_index=j[found[0]]))
    out = np.concatenate(out) if len(out)>0 else np.zeros((0,3))
    _require_hexagon_bonds(g.r,r,out)
    return out


def _registry_tree(cs):
    """KD-tree of a registry's centers, for the membership tests"""
    from scipy.spatial import cKDTree
    return cKDTree(np.reshape(cs,(-1,3)))


def _registry_centers(rs1,rs2,regtree):
    """Which of the pairs of positions rs1[i],rs2[i] are first-neighbor bonds
    of a hexagon of the registry, and the center of that hexagon.

    Both ends of a bond are first neighbors of the center of its hexagon, so
    the center is one of those close to the middle of the bond. The three
    distances identify it, and not the position it would have in a flat
    layer, so the heights of the sites can change inside of the layer"""
    rs1,rs2 = np.asarray(rs1),np.asarray(rs2)
    d = rs2-rs1
    d2 = np.sum(d*d,axis=1)
    bonds = np.flatnonzero((d2>0.99) & (d2<1.01) &
            (np.sum(d[:,0:2]**2,axis=1)>1e-16)) # not along z
    kept = np.zeros(len(d),dtype=bool)
    centers = np.zeros((len(d),3))
    # the center is at sqrt(3)/2 from the middle of the bond
    near = regtree.query_ball_point((rs1+rs2)[bonds]/2.,1.)
    ib = np.repeat(bonds,[len(x) for x in near])
    c = regtree.data[np.array([j for x in near for j in x],dtype=int)]
    found = np.ones(len(ib),dtype=bool)
    for r in (rs1,rs2): # both ends at a bond length from it
        dr2 = np.sum((r[ib]-c)**2,axis=1)
        found &= (dr2>0.99-0.75*max_step**2) & (dr2<1.01)
    kept[ib[found]] = True
    centers[ib[found]] = c[found]
    return kept,centers


def kekule_center(r):
    """
    Returns a function that given two positions, returns the Kekule center
    """
    cs = kekule_positions(r) # returns centers of the kekule
    regtree = _registry_tree(cs)
    def f(r1,r2): # function that returs the kekule center
        kept,centers = _registry_centers([r1],[r2],regtree)
        return centers[0] if kept[0] else None
    return f # return function




def kekule_function(r,t=1.,centers=None):
    """
    Returns a function that will compute Kekule hoppings, on the hexagons
    with the given centers, by default those of kekule_positions(r)
    """
    if centers is None:
        cs = kekule_positions(r)
        _require_hexagon_bonds(r,r,cs)
    else: cs = centers
    regtree = _registry_tree(cs)
    ## Define a function to only have hoppings in the hexagon
    ## t can be a number, a function of the bond midpoint t(rmid), or a
    ## bond-direction-aware function t(r1,r2) (e.g. chiral_kekule's output)
    if callable(t):
        nargs = len(inspect.signature(t).parameters)
        if nargs>=2: tfun = t # bond-direction-aware function
        else: tfun = lambda r1,r2: t((r1+r2)/2.) # function of the midpoint
    else: tfun = lambda r1,r2: t # t is a number
    # now define the function
    def fm(rs1,rs2,sparse=False):
      # the coupling vanishes beyond the first neighbors, so only the pairs
      # at distance up to 1 are evaluated, found with a KD-tree: linear in the
      # number of sites, where evaluating every pair was quadratic (216 s
      # for the kekule guess of a 10,000-site island)
      from scipy.spatial import cKDTree
      from scipy.sparse import csc_matrix
      rs1,rs2 = np.asarray(rs1),np.asarray(rs2)
      near = cKDTree(rs1).query_ball_tree(cKDTree(rs2),np.sqrt(1.01))
      ii = np.repeat(np.arange(len(rs1)),[len(x) for x in near])
      jj = np.array([j for x in near for j in x],dtype=int)
      kept,_ = _registry_centers(rs1[ii],rs2[jj],regtree)
      ii,jj = ii[kept],jj[kept]
      data = np.array([tfun(rs1[i],rs2[j]) for (i,j) in zip(ii,jj)],
              dtype=np.complex128) # get kekule coupling
      m = csc_matrix((data,(ii,jj)),shape=(len(rs1),len(rs2)))
      m.eliminate_zeros()
      if sparse: return m
      return m.toarray() # return the Kekule matrix
    return fm # return the function


def bond_function_to_matrix(fun):
    """Wrap a bond-direction-aware function fun(r1,r2) (e.g. the output
    of chiral_kekule) directly into a mgenerator-style matrix builder
    fm(rs1,rs2), without re-applying kekule_function's own (independent,
    always-registry0) mask on top of it -- needed when fun was built
    against a specific, non-default registry:
    going through add_kekule/kekule_function there would silently zero
    out every bond outside registry0, since that mask does not know
    about fun's own registry choice."""
    def fm(rs1,rs2):
        m = np.zeros((len(rs1),len(rs2)),dtype=np.complex128)
        for i in range(len(rs1)):
            for j in range(len(rs2)):
                m[i,j] = fun(rs1[i],rs2[j])
        return m
    return fm


def kekule_matrix(r1,r2=None,sparse=False,**kwargs):
    """
    Return a Kekule matrix for positions r, assuming
    they are from a honeycomb-like lattice, as a sparse matrix
    if sparse=True and a dense array otherwise
    """
    if r2 is None: r2 = r1
    f = kekule_function(r1,**kwargs)
    return f(r1,r2,sparse=sparse)


def r_in_rs(r,rs):
    """
    Check that a position is not stored
    """
    for ri in rs:
        dr = ri-r ; dr = dr.dot(dr)
        if dr<0.01: return True
    return False



def chiral_kekule(g,t1=0.0,t2=0.0,hermitian=True,registry=None):
    """Return a bond-direction-aware chiral kekule hopping function,
    input is a geometry. registry (optional) is an explicit array of
    retained hexagon centers to paint the (t1,t2) amplitudes onto; if
    not given, the
    single default registry (periodic_kekule_positions(g)) is used, matching the
    historical behavior of this function."""
    if registry is None: registry = periodic_kekule_positions(g)
    regtree = _registry_tree(registry)
    dr0 = g.r[0] - g.r[1] # one NN vector
    dz = np.exp(1j*2.*np.pi/3.) # second vector
    # direction seen from above, whose length is below 1 in a buckled layer
    direction = lambda dr: np.exp(1j*np.angle(dr[0]+1j*dr[1]))
    z0 = direction(dr0) # complex NN vector
    if not 0.99<dr0.dot(dr0)<1.01:
        raise ValueError(
            "chiral_kekule requires g.r[0] and g.r[1] to be nearest "
            "neighbors (bond length 1); got |g.r[0]-g.r[1]|=%.4f. This "
            "usually means the geometry's first two atoms are not "
            "adjacent (e.g. after removing a low-index atom)."
            % np.sqrt(dr0.dot(dr0)))
    # function to check first kind of bond
    def kind1(dr):
        z = direction(dr) # complex direction
        for iz in [z0,z0*dz,z0*dz*dz]: # loop
            if abs(z*np.conjugate(iz)-1.0)<0.01: return True
        return False
    # function to check if going clockwise
    clockwise = lambda r1,r2: np.cross(r1,r2)[2]>0. # if clockwise
    def fun(r1,r2):
        dr = r1-r2 # distance between sites
        if not 0.99<dr.dot(dr)<1.01: return 0. # not first neighbors
        kept,centers = _registry_centers([r1],[r2],regtree)
        if not kept[0]: return 0. # this bond is not part of the kept registry
        rk = centers[0]
        if clockwise(rk-r1,r2-r1): # clockwise hopping
          if kind1(dr): return t1 # first kind of bond
          else: return t2
        else:
          if hermitian: # conventional Hamiltonian
            if kind1(dr): return np.conjugate(t2) # first kind of bond
            else: return np.conjugate(t1)
          else: return 0.0
    return fun
