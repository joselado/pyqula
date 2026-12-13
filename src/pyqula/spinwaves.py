
# routines for dealing with spin models, using the Holfstein Primakov
# transformation

import numpy as np
from scipy.sparse import csc_matrix


class SpinModel():
  """A spin model for linear spin waves.

  Two routes live here. hp_heisenberg is the older Holstein-Primakoff
  transformation of a ferromagnetic Heisenberg model, with a positive
  coupling ferromagnetic, which stores a number-conserving magnon
  Hamiltonian in sm.hamiltonian. The exchange-tensor route is

    H = (1/2) sum_{i != j} S_i^T J_ij S_j - sum_i h_i . S_i,

  a bond counted once and J > 0 antiferromagnetic, built with
  add_exchange and add_field, with the spin lengths in sm.spins (1 by
  default). Its linear spin waves around a classical reference state keep
  the terms that do not conserve the magnon number (spinwavestk/lsw.py),
  and get_magnon_chern and get_magnon_thermal_hall give the topology of the
  magnon bands and the thermal Hall conductivity
  (spinwavestk/topology.py)."""
  def __init__(self,g):
    self.geometry = g # store the geometry
    self.dimensionality = g.dimensionality
    self.spins = np.array([1. for r in g.r]) # ones
    self.magnetization = np.array([[0.,0.,1.] for r in g.r]) # ones
    self.couplings = [] # exchange tensors, (function, rcut)
    self.field = np.zeros((len(g.r),3)) # Zeeman field h_i of -h.S
  def add_exchange(self,J,rcut=None):
    """Add the exchange (1/2) sum_{i!=j} S_i^T J(r_i,r_j) S_j. J is a
    function of the two positions that returns a number (a Heisenberg
    coupling) or a 3x3 tensor, with J(r_j,r_i) = J(r_i,r_j)^T, taken on
    every pair of sites up to the distance rcut (None: 3.0), the periodic
    images included. Several calls add up. Modifies the model in place"""
    if not callable(J):
        raise TypeError("the exchange must be a function J(r1,r2) that "
            "returns a number or a 3x3 tensor, got "+str(type(J)))
    if rcut is None: rcut = 3.0
    if not rcut>0.:
        raise ValueError("rcut must be a positive distance, got "+str(rcut))
    self.couplings.append((J,float(rcut)))
  def add_field(self,h):
    """Add the Zeeman term -h.S_i, with h one 3-vector for every site or
    one per site. Several calls add up. Modifies the model in place"""
    h = np.array(h,dtype=np.float64)
    if h.shape==(3,): h = np.array([h for r in self.geometry.r])
    if h.shape!=self.field.shape:
        raise ValueError("the field must be a 3-vector or one 3-vector per "
            "site, shape %s, got shape %s"%(str(self.field.shape),
            str(h.shape)))
    self.field = self.field + h
  def get_spinwave_hamiltonian(self,directions=None):
    """Return the linear spin-wave Hamiltonian around the classical state
    with the spin directions given (one 3-vector, or one per site; None is
    along the field, the polarized state); see spinwavestk/lsw.py"""
    from .spinwavestk.lsw import spinwave_hamiltonian
    return spinwave_hamiltonian(self,directions=directions)
  def get_magnon_energies(self,q=[0.,0.,0.],directions=None):
    """Return the magnon energies of the linear spin waves at the reduced
    momentum q"""
    return self.get_spinwave_hamiltonian(directions=directions).energies(q)
  def get_magnon_chern(self,directions=None,**kwargs):
    """Return the Chern number of a group of magnon bands of the linear
    spin waves (bands, nq, shift, tol, full_output); see
    spinwavestk/topology.py, magnon_chern"""
    from .spinwavestk.topology import magnon_chern
    return magnon_chern(self.get_spinwave_hamiltonian(directions=directions),
            **kwargs)
  def get_magnon_thermal_hall(self,T=1.0,directions=None,**kwargs):
    """Return the magnon thermal Hall conductivity kappa_xy at the
    temperatures T, with k_B = hbar = 1 and per unit area of the layer
    (nq, shift, method, tol, full_output); see spinwavestk/topology.py,
    thermal_hall"""
    from .spinwavestk.topology import thermal_hall
    return thermal_hall(self.get_spinwave_hamiltonian(directions=directions),
            T=T,**kwargs)
  def hp_heisenberg(self,fun=None,d=None,k=None):
    return hp_heisenberg(self,fun=fun,d=d,k=k)
  def szsz(self,fun=None):
    return szsz(self,fun=fun)
  def setup_exchange(self):
    h = self.get_hamiltonian(has_spin=False) # generate a hamiltonian
    class Exchange(): pass
    self.exchange = Exchange() 
    self.exchange.intra = h.intra
    if self.dimensionality==0: pass
    elif self.dimensionality==1:
      self.exchange.inter = h.inter
    elif self.dimensionality==2:
      self.exchange.tx = h.tx
      self.exchange.ty = h.ty
      self.exchange.txy = h.txy
      self.exchange.txmy = h.txmy
    else:
      raise NotImplementedError("the spin model exchange is only implemented "
              "up to 2d")

 

def hp_heisenberg(sm,fun=None,d=None,k=None):
  """Perform the Holfstein-Primakov for this spin model"""
  sm.hamiltonian = sm.geometry.get_hamiltonian(has_spin=False,fun=fun) # initialize
  spins = sm.spins # spins
  ns = len(spins) # number of sites
  inds = [i for i in range(ns)]
  def c2h(m0):
    def genij(i,j): return np.identity(3)*m0[i,j]
    return sites2coupling(genij,spins)
  # intra term
  for i in range(sm.hamiltonian.intra.shape[0]): 
    sm.hamiltonian.intra[i,i] = 0.0 # set coupling to zero
  (mons,mhop) = c2h(sm.hamiltonian.intra)
  if d is not None: # add the uniaxial anisotropy
    try: # for an array
      d[0]
      ds = d
    except: # for a number
      ds = [d for i in range(ns)] # loop over spins
    mani =  csc_matrix((ds,(inds,inds)),shape=(ns,ns)).todense()
    mons = mons + mani # add anisotropy 
  sm.hamiltonian.intra = mons + mhop
  # now add the anisotropic exchange
  if k is not None:
    hk = sm.geometry.get_hamiltonian(has_spin=False,fun=k) # initialize
    (mons,mhop) = c2h(hk.intra) # anisotropic part
    sm.hamiltonian.intra = sm.hamiltonian.intra + mons

  if sm.dimensionality > 2:
    raise NotImplementedError("the Holstein-Primakoff transformation is only "
            "implemented up to 2d")
  for t in cell_couplings(sm.hamiltonian): # couplings to the other cells
    (mons,mhop) = c2h(t.m)
    t.m = mhop # the magnon hopping
    sm.hamiltonian.intra += mons # and the SzSz onsite term
  return sm


def cell_couplings(h):
  """The couplings to the other cells, one matrix per cell R, with R and -R
  both present, so the SzSz term of a pair is counted once from each of
  its two sites. A coupling given as a function is stored this way in any
  dimension, and the first-neighbor one is turned into it"""
  if h.dimensionality == 0: return []
  h.turn_multicell()
  return h.hopping
    



def sites2coupling(genij,spins):
  """Create the couplings of the HP-hamiltonian"""
  # SzSz terms
  # There are two matrices, one that renormalizes onsite energies
  # and another one that creates hoppings
  n = len(spins)
  ons = np.zeros((n,n),dtype=np.complex128) # initial
  hop = np.zeros((n,n),dtype=np.complex128) # initial
  iden = np.identity(n,dtype=np.complex128) # identity
  for i in range(n): # loop over spins
    for j in range(n): # loop over spins
      cij = genij(i,j) # matrix with the couplings SiSj
      # the quantization axis is z
      ons[i,i] += cij[2,2]*spins[j] # Sz Sz component, S_j times n_i
      # there are missing terms!!!!!!
  # S+ S- terms
      sij = np.sqrt(spins[i]*spins[j]) # denominator
      hop[i,j] = -(cij[0,0] + cij[1,1])*sij/2.
  return (np.array(ons),np.array(hop)) # return matrices










def szsz(sm,fun=None):
  """Perform the Holfstein-Primakov for this spin model"""
  sm.hamiltonian = sm.geometry.get_hamiltonian(has_spin=False,fun=fun) # initialize
  spins = sm.spins # spins
  ns = len(spins) # number of sites
  inds = [i for i in range(ns)]
  def c2h(m0):
    def genij(i,j): return np.identity(3)*m0[i,j]
    return sites2coupling(genij,spins)
  # intra term
  for i in range(sm.hamiltonian.intra.shape[0]): 
    sm.hamiltonian.intra[i,i] = 0.0 # set coupling to zero
  (mons,mhop) = c2h(sm.hamiltonian.intra)
  mout = mons.copy() # copy matrix
  if sm.dimensionality > 2:
    raise NotImplementedError("the SzSz term is only implemented up to 2d")
  for t in cell_couplings(sm.hamiltonian): # couplings to the other cells
    (mons,mhop) = c2h(t.m)
    mout += mons
  return mout  # return onsite matrix
