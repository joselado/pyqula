import numpy.linalg as lg
from scipy.optimize import minimize_scalar
import scipy.optimize as opt
import numpy as np
import scipy.sparse.linalg as lgs
from scipy.sparse import csc_matrix
from . import algebra

def minimize_gap(f,tol=0.001,bounds=(0,1.)):
  """Minimizes the gap of the system, the argument is between 0 and 1"""
  return f(minimize_scalar(f,method="Bounded",bounds=bounds,tol=tol).x)





def gap_line(h,kpgen,assume_eh = False,sparse=True,nocc=None):
  """Return a function with argument between 0,1, which returns the gap"""
  hk_gen = h.get_hk_gen() # get hamiltonian generator
  def f(k):
    kp = kpgen(k) # get kpoint
    hk = hk_gen(kp) # generate hamiltonian
    if sparse: 
      es = algebra.partial_eigh(csc_matrix(hk),4,sigma=0.0,
              return_eigenvectors=False)
    else:
      es = lg.eigvalsh(hk) # get eigenvalues
    if assume_eh: g = np.min(es[es>0.])
    else:  
      if nocc is None: # Assume conduction are staets above E = 0.0
        try: g = np.min(es[es>0.]) - np.max(es[es<0.])
        except: g = 0.0 
      else:
        g = es[nocc] - es[nocc-1]
    return g  # return gap
  return f  # return gap


def raw_gap(h,kpgen,sparse=True,nk=100):
  hk_gen = h.get_hk_gen() # get hamiltonian generator
  ks = np.linspace(0.,1.,nk)
  etot = [] # total eigenvalues
  for k in ks:
    kp = kpgen(k)
    hk = hk_gen(kp) # generate hamiltonian
    if sparse: 
      es = algebra.partial_eigh(csc_matrix(hk),4,sigma=0.0,
              return_eigenvectors=False)
    else:
      es = lg.eigvalsh(hk) # get eigenvalues
    etot.append(es)
  etot = np.array(etot)
  return min(etot[etot>0.])


def gap2d(h,nk=40,k0=None,rmap=1.0,recursive=False,
           iterations=10,sparse=True,mode="refine"):
  """Calculates the gap for a 2d Hamiltonian by doing
  a kmesh sampling. It will return the positive energy with smaller value"""
  if mode=="optimize": # using optimize library
    from scipy.optimize import minimize
    hk_gen = h.get_hk_gen() # generator
    def minfun(k): # function to minimize
      hk = hk_gen(k) # Hamiltonian 
      if h.is_sparse: 
          es = algebra.smalleig(hk,numw=10)
      else: es = algebra.eigvalsh(hk) # get eigenvalues
      ggg = np.min(es[es>0.])+np.min(np.abs(es[es<0.])) # gap
      return ggg # retain positive
    gaps = [minimize(minfun,np.random.random(h.dimensionality),method="Powell").fun  for i in range(iterations)]
#    print(gaps)
    return np.min(gaps)

  else: # classical way
    if k0 is None: k0 = np.random.random(2) # random shift
    if h.dimensionality != 2:
      raise ValueError("gap2d is only implemented for 2d Hamiltonians")
    hk_gen = h.get_hk_gen() # get hamiltonian generator
    emin = 1000. # initial values
    for ix in np.linspace(-.5,.5,nk):  
      for iy in np.linspace(-.5,.5,nk):  
        k = np.array([ix,iy]) # generate kvector
        if recursive: k = k0 + k*rmap # scale vector
        hk = hk_gen(k) # generate hamiltonian
        if h.is_sparse: 
            es = algebra.smalleig(hk,numw=4)
        else: 
            es = algebra.eigvalsh(hk) # get eigenvalues
        ggg = np.min(es[es>0.])+np.min(np.abs(es[es<0.])) # gap
        if ggg<emin:
          emin = ggg # store new minimum 
          kbest = k.copy() # store the best k
    if recursive: # if it has been chosen recursive
      if iterations>0: # if still iterations left
        emin = gap2d(h,nk=nk,k0=kbest,rmap=rmap/4,recursive=recursive,
                        iterations=iterations-1,sparse=sparse)
    return emin # gap



def optimize_gap_single(h,direct=True):
  """Return the gap, just one time"""
  hkgen = h.get_hk_gen() # get generator
  dim = h.dimensionality # dimensionality
  if direct: # returnt the direct gap
    def fg(k): # minimize the gap
      es = lg.eigvalsh(hkgen(k)) # eigenvalues
      return np.min(es[es>0.])-np.max(es[es<0.]) # return gap
    x0 = np.random.random(dim) # random point
    bounds = [(0,1.) for i in range(dim)] # bounds
    result = opt.minimize(fg,x0,bounds=bounds,method="SLSQP")
    x = result.x # position of the minimum gap
    return (fg(x),x)
  else: # indirect gap
    def fg(k): # minimize the gap
      k1 = np.array([k[2*i] for i in range(dim)])
      k2 = np.array([k[2*i+1] for i in range(dim)])
      es1 = algebra.eigvalsh(hkgen(k1)) # eigenvalues
      es2 = algebra.eigvalsh(hkgen(k2)) # eigenvalues
      return np.min(es1[es1>0.])-np.max(es2[es2<0.]) # return gap
    x0 = np.random.random(dim*2) # random point
    bounds = [(0,1.) for i in range(2*dim)] # bounds
    result = opt.minimize(fg,x0,bounds=bounds,method="SLSQP")
    x = result.x # position of the minimum gap
    return (fg(x),x)




def optimize_gap(h,direct=True,ntries=10):
  """Return the gap, several times"""
  rs = [optimize_gap_single(h,direct=direct) for i in range(ntries)]
  gaps = [r[0] for r in rs] # gaps
  mg = np.min(gaps) # minimum gap
  for r in rs: # loop over gaps
    if r[0]==mg: return r # return minimum



def optimize_energy(h,robust=True,mode="full",**kwargs):
    """Calculates the gap for a 2d Hamiltonian by doing
    a kmesh sampling. It will return the positive energy with smallest value"""
    if h.intra.shape[0]>2000:
        h = h.copy() # make a new copy
        h.turn_sparse() # sparse Hamiltonian
    from scipy.optimize import minimize
    hk_gen = h.get_hk_gen() # generator
    def gete(k): # return the energies
      hk = hk_gen(k) # Hamiltonian 
      if h.is_sparse: 
          if mode in ["top","bottom"]: # this should be finished
            raise NotImplementedError("the 'top' and 'bottom' modes are not "
                    "implemented for sparse Hamiltonians; call h.get_dense() "
                    "first")
          else:
              es = algebra.smalleig(hk,numw=3) # sparse mode
      else: es = algebra.eigvalsh(hk) # get eigenvalues
      return es # return the energies
    # We will assume that the chemical potential is at zero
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

      With no state on that side at this k the distance is 0, as on the
      dense path: if there is a state on that side at another k, the number
      of states below zero changes between the two, and a band crosses zero
      in between. found records whether there is"""
      hk = csc_matrix(hk_gen(k))
      scale = float(np.max(np.abs(hk).sum(axis=1))) # bound on |H|
      tol = 1e-10*scale # a level on zero up to rounding is on both sides
      r = 0. # no state of that side within r of zero
      while r <= scale:
          s = side*r # the shift
          # four states, not one: ARPACK with a single state did not
          # converge in 10000 iterations on a level split into copies 3e-8
          # apart; smalleig falls back to the dense solver on a failure
          es = algebra.smalleig(hk,numw=4,e0=s) # nearest to the shift
          ew = side*es[side*es>-tol] # the states of that side
          if len(ew)>0:
              found[side] = True
              return max(np.min(ew),0.)
          r = r + np.max(np.abs(es-s)) # none of that side within this
      return 0. # no state on that side at this k
    def dense_edge(es,side):
      """The distance to zero of the nearest state on that side, or 0 with
      no state there at this k, as sparse_edge; found records whether a
      state on that side exists at some k"""
      ew = side*es[side*es>0.] # the states of that side
      if len(ew)==0: return 0. # a band crosses zero, if found elsewhere
      found[side] = True
      return np.min(ew)
    def func(k): # conduction band eigenvalues
      if h.is_sparse: return sparse_edge(k,1)
      return dense_edge(gete(k),1)
    def funv(k): # valence band eigenvalues
      if h.is_sparse: return sparse_edge(k,-1)
      return dense_edge(gete(k),-1)
    def funcv(k): # valence band eigenvalues
      es = gete(k) # get eigenvalues
      ec = np.min(es[es>0.0]) # conduction band
      ev = np.min(-es[es<0.0]) # valence band
      return ec+ev # energy difference
    def fbottom(k):
      es = gete(k) # get eigenvalues
      return np.min(es) # bottom
    def ftop(k):
      es = gete(k) # get eigenvalues
      return -np.max(es) # bottom
    def edge(side):
      """The conduction (side=1) or valence (side=-1) band edge, or an error
      when no k had a state on that side"""
      e = opte({1:func,-1:funv}[side])
      if not found[side]:
          raise ValueError("no state "+{1:"above",-1:"below"}[side]+" zero "
                  "energy was found at any k, so that band edge and the gap "
                  "are undefined; get_gap takes the Fermi level at zero "
                  "energy")
      return e
    def opte(f):
      """Optimize the eigenvalues.

      The optimization starts from the best point of a deterministic
      coarse k-grid rather than from a random one, and the global search
      is seeded. Both matter: the minimum this looks for is the band edge,
      and a search started at an arbitrary point can settle on a nearby
      local minimum instead. On a gapless system that shows up as a small
      but nonzero gap -- a metallic ferromagnet whose gap is 0 returned
      2e-4 or 1e-16 depending on nothing but the state of the global
      random number generator when it was called. The grid also gives the
      optimizer a good starting point, so the polish converges in fewer
      evaluations."""
      from scipy.optimize import differential_evolution
      from scipy.optimize import minimize
      if h.dimensionality==0:
          return f([0.,0.,0.]) # return
      bounds = [(0.,1.) for i in range(h.dimensionality)]
      # deterministic coarse scan of the Brillouin zone
      ng = {1:20,2:12,3:8}[h.dimensionality] # points per direction
      grid = np.linspace(0.,1.,ng,endpoint=False)
      ks = np.array(np.meshgrid(*([grid]*h.dimensionality),indexing="ij"))
      ks = ks.reshape(h.dimensionality,-1).T # one row per k-point
      vals = np.array([f(k) for k in ks]) # scan
      ib = int(np.argmin(vals)) # best point of the grid
      bx,bf = ks[ib],vals[ib]
      if robust: # use a robust optimization
          res = differential_evolution(f,bounds=bounds,x0=bx,seed=0,**kwargs)
      else: # conventional optimization, polished from the grid minimum
          res = minimize(f,bx,method="Powell",bounds=bounds,**kwargs)
      if res.fun<bf: bx,bf = res.x,res.fun # keep the better of the two
      return f(bx)
    if mode=="full":
        ev = edge(-1) # optimize valence band
        if h.has_eh: ec = ev # workaround for SC
        else: ec = edge(1) # optimize conduction band
        return ec+ev # return result
    elif mode=="valence":
        return edge(-1) # optimize valence band
    elif mode=="conduction":
        return edge(1) # optimize conduction band
    elif mode=="bottom":
        return opte(fbottom) # optimize bottom of the bands
    elif mode=="top":
        return -opte(ftop) # optimize top of the bands
    else:
      raise ValueError("unknown mode; optimize_energy accepts 'full', "
              "'valence', 'conduction', 'bottom' and 'top'")


indirect_gap = optimize_energy # wrapper (for compatibility)


def get_gap(self,ntries=1,**kwargs):
    """Returns the gap of the Hamiltonian"""
    return np.min([indirect_gap(self,**kwargs) for i in range(ntries)]) 

