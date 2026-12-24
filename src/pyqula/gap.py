import numpy as np
from scipy.sparse import csc_matrix
from . import algebra
from .algebratk import krylov
from .check import require_hermitian

nstates = 4 # states nearest to a shift, for the edges of a sparse h
# up to this dimension H(k) is diagonalized dense also for a sparse h, where
# those states from ARPACK cost more than all the levels
dense_dimension = krylov.dense_dimension(nstates)


def optimize_energy(h,robust=True,mode="full",**kwargs):
    """Optimize over k the edges of the bands of h. mode="full" is the
    indirect gap around zero energy, "conduction" and "valence" the distance
    of each of its two edges to zero, and "bottom" and "top" the lowest and
    the highest energy of the bands.

    The gap of an insulator lies between two bands, n and n-1, with n the
    number of states below zero, the same at every k. In a metal this number
    changes with k, since a band crosses zero, and the gap and its two edges
    are zero, as they are with a level at zero up to rounding.

    The search is a local minimization (Nelder-Mead) from every local
    minimum of a coarse k-grid. robust=True adds a differential evolution
    over the Brillouin zone, and keeps the lowest of the two. A sparse
    Hamiltonian of more than dense_dimension states takes only True: its
    bands are not indexed, and the local search would miss that a band
    crosses zero. kwargs go to the differential evolution, or to
    scipy.optimize.minimize with robust=False."""
    require_hermitian(h,"the search of the band edges")
    if h.is_sparse and h.intra.shape[0]<=dense_dimension: h = h.get_dense()
    if h.intra.shape[0]>2000:
        h = h.copy() # make a new copy
        h.turn_sparse() # sparse Hamiltonian
    hk_gen = h.get_hk_gen() # generator
    # deterministic coarse scan of the Brillouin zone
    if h.dimensionality==0: ks = np.zeros((1,3))
    else:
        ng = {1:20,2:12,3:8}[h.dimensionality] # points per direction
        grid = np.linspace(0.,1.,ng,endpoint=False)
        ks = np.array(np.meshgrid(*([grid]*h.dimensionality),indexing="ij"))
        ks = ks.reshape(h.dimensionality,-1).T # one row per k-point
    def minimum(f,vals):
      """The minimum over k of f, with vals its values on the coarse grid.

      The energies are periodic in k, and a band edge can lie on any side of
      k=0, so nothing here is cut at the border of the box [0,1]^d. The local
      searches have no bounds, and they start from every point of the grid
      that is not above its neighbors, those across the border included: in
      an anisotropic band the lowest point of the grid can belong to a
      valley that is not the lowest one. The simplex does not need a
      derivative, since a band edge can sit on a crossing (the Rashba
      splitting), and it starts with half the spacing of the grid. The
      global search takes one Brillouin zone centered at the best point.
      Everything is deterministic (the global search is seeded), so a gap
      does not depend on the state of the random number generator."""
      from scipy.optimize import differential_evolution
      from scipy.optimize import minimize
      from itertools import product
      ib = int(np.argmin(vals)) # best point of the grid
      if h.dimensionality==0: return vals[ib]
      best = vals[ib]
      dim = h.dimensionality
      # the energies around every point of the grid, one row per point
      grid_vals = np.reshape(vals,(ng,)*dim)
      near = np.stack([np.roll(grid_vals,d,axis=tuple(range(dim))).ravel()
              for d in product((0,1,-1),repeat=dim)],axis=1)
      starts = np.flatnonzero(vals<=np.min(near,axis=1))
      # one start for the points with the same energies around them: the valleys
      # related by a symmetry, or a direction in which the band is flat. The
      # energy of the point alone is not enough, K and K' can share it while
      # their valleys differ
      scale = max(np.max(np.abs(vals)),1e-300)
      _,one = np.unique(np.round(np.sort(near[starts])/scale,9),axis=0,
              return_index=True)
      simplex = np.vstack([np.zeros(dim),np.eye(dim)])/(2.*ng)
      local = dict() if robust else dict(kwargs)
      options = dict(local.pop("options",{}))
      local = {"method":"Nelder-Mead","tol":1e-11,**local}
      for i in starts[one]:
          res = minimize(f,ks[i],options={"initial_simplex":ks[i]+simplex,
                  **options},**local)
          best = min(best,res.fun)
      if robust: # a global search too
          bounds = [(k-0.5,k+0.5) for k in ks[ib]]
          res = differential_evolution(f,bounds=bounds,x0=ks[ib],seed=0,
                  **kwargs)
          best = min(best,res.fun)
      return best
    if mode in ("bottom","top"):
        if h.is_sparse:
            raise NotImplementedError("the 'top' and 'bottom' modes are not "
                    "implemented for sparse Hamiltonians; call h.get_dense() "
                    "first")
        band_edge,_ = _dense_edges(hk_gen,ks,minimum)
        if mode=="bottom": return band_edge(1,0) # lowest band
        else: return -band_edge(-1,-1) # highest band
    if mode not in ("full","valence","conduction"):
      raise ValueError("unknown mode; optimize_energy accepts 'full', "
              "'valence', 'conduction', 'bottom' and 'top'")
    # one search is enough with the electron-hole symmetry, where the two
    # edges are at the same distance of zero
    if h.has_eh: sides = (1,) if mode=="conduction" else (-1,)
    else: sides = (-1,1) # a band that crosses zero can come from either
    if h.is_sparse and h.dimensionality>0 and not robust:
        raise NotImplementedError("robust=False is not implemented for a "
                "sparse Hamiltonian of more than "+str(dense_dimension)+
                " states (one of more than 2000 is taken as sparse), where "
                "the local search can return a gap for a metal; use "
                "robust=True, or h.get_dense() first")
    if h.is_sparse: edges = _sparse_gap_edges(hk_gen,ks,minimum,sides)
    else: edges = _dense_gap_edges(hk_gen,ks,minimum,sides)
    if edges is None: return 0. # a band crosses zero
    wanted = {"full":sides,"valence":(-1,),"conduction":(1,)}[mode]
    for side in wanted:
        if side not in edges:
          raise ValueError("no state "+{1:"above",-1:"below"}[side]+" zero "
                  "energy was found at any k, so that band edge and the gap "
                  "are undefined; get_gap takes the Fermi level at zero "
                  "energy")
    if mode=="full": return edges[sides[0]] + edges[sides[-1]]
    return edges[wanted[0]]


def _dense_edges(hk_gen,ks,minimum):
    """Return the function band_edge(side,i), the minimum over k of the
    energy of band i for side=1 and minus its maximum for side=-1, and the
    energies of every band on the coarse grid ks"""
    def energies(k): return np.sort(algebra.eigvalsh(hk_gen(k)))
    es = np.array([energies(k) for k in ks]) # one row per k-point
    def band_edge(side,i):
        return minimum(lambda k: side*energies(k)[i],side*es[:,i])
    return band_edge,es


def _dense_gap_edges(hk_gen,ks,minimum,sides):
    """The distance to zero of the band edge of each side, conduction (1) or
    valence (-1), as a dictionary without the sides that have no band, or
    None when a band crosses zero.

    The edges are searched by band index, since the energy of a band is
    continuous in k. The state nearest to zero on one side is not: it jumps
    to the next band at the Fermi line, and the search would miss a small
    pocket."""
    band_edge,es = _dense_edges(hk_gen,ks,minimum)
    ns = np.sum(es<0.,axis=1) # states below zero at each k
    n = ns[0]
    if np.any(ns!=n): return None # it changes with k
    edges = dict()
    for side in sides:
        i = n if side==1 else n-1 # first empty or last occupied band
        if not 0<=i<es.shape[1]: continue # no band on that side
        edges[side] = band_edge(side,i)
        # the band reaches zero, up to the rounding of a level on it
        if edges[side]<=1e-10*np.max(np.abs(es)): return None
    return edges


def _sparse_gap_edges(hk_gen,ks,minimum,sides):
    """The same as _dense_gap_edges from the few states nearest to zero,
    without the index of the band. Outside a pocket the band that crosses
    zero is the state nearest to it, so the global search of its side goes to
    zero at the Fermi line, whatever the other side gives. A local search
    does not: this energy jumps there"""
    found = {1:False,-1:False} # a state on that side at some k
    def sparse_edge(k,side):
      """The distance to zero of the lowest state above zero (side=1) or of
      the highest one below it (side=-1) at k.

      A fixed number of states nearest to zero can all lie on one side, and
      the empty other side was once taken as a band edge at zero. Asking
      partial_eigh for the states just above or below zero is not reliable
      either: in a metal (the honeycomb 3x3 supercell with an onsite 0.3)
      ARPACK did not converge in 10000 iterations with one state asked for,
      and with four its completeness check found a missed state twice
      along the search of the band edge. So the states nearest to a shift
      are taken, and the shift walks toward the side wanted: with no state
      of that side within r of zero, the ones nearest to side*r hold the
      edge if they hold any state of that side, and otherwise there is none
      within r plus their radius, at least 2r.

      With no state on that side at this k the distance is 0: if there is a
      state on that side at another k, the number of states below zero
      changes between the two, and a band crosses zero in between. found
      records whether there is"""
      hk = csc_matrix(hk_gen(k))
      scale = float(np.max(np.abs(hk).sum(axis=1))) # bound on |H|
      tol = 1e-10*scale # a level on zero up to rounding is on both sides
      r = 0. # no state of that side within r of zero
      while r <= scale:
          s = side*r # the shift
          # four states, not one: ARPACK with a single state did not
          # converge in 10000 iterations on a level split into copies 3e-8
          # apart; smalleig falls back to the dense solver on a failure
          es = algebra.smalleig(hk,numw=nstates,e0=s) # nearest to the shift
          ew = side*es[side*es>-tol] # the states of that side
          if len(ew)>0:
              found[side] = True
              return max(np.min(ew),0.)
          r = r + np.max(np.abs(es-s)) # none of that side within this
      return 0. # no state on that side at this k
    edges = dict()
    for side in sides:
        f = lambda k: sparse_edge(k,side)
        e = minimum(f,np.array([f(k) for k in ks]))
        if found[side]: edges[side] = e
    if len(edges)==len(sides) and (min(edges.values())
            <1e-8*max(edges.values())): return None # one side reaches zero
    return edges


def get_gap(self,ntries=1,**kwargs):
    """Returns the gap of the Hamiltonian"""
    return np.min([optimize_energy(self,**kwargs) for i in range(ntries)])
