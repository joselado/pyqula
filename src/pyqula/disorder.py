from __future__ import print_function
import numpy as np
from scipy.sparse import coo_matrix,issparse


def anderson(h,w=0.0,p=1.0):
  """Return a Hamiltonian with Anderson disorder"""
  def fdis(r):
      if np.random.random()<p: # probability of an impurity
        return (np.random.random() - .5)*2*w # disorder
      return 0.0
  h.add_onsite(fdis)
  return h


def phase(h,w=0.0):
  """Random phase disorder. The hopping t_ij between two sites is
  multiplied by exp(i pi theta_ij), with theta_ij = (x - y)/2 for x and y
  random and uniform in [-w,w]: one phase per bond, the bonds between
  cells included, the same for both spins, and the conjugate one on the
  holes. theta_ij = -theta_ji keeps the Hamiltonian Hermitian. Returns a
  new Hamiltonian"""
  if h.has_eh and not h.get_anomalous_hamiltonian().is_zero():
    # as an orbital field, see peierls._orbitals_per_site
    raise NotImplementedError("random phase disorder cannot be added to a "
            "Hamiltonian that already carries a pairing amplitude: a Cooper "
            "pair has charge 2e, and the anomalous term has no single phase "
            "of a bond. Add the disorder to the normal-state Hamiltonian "
            "first, and the pairing after it")
  ns = len(h.geometry.r) # number of sites
  def draw(): return np.array(np.random.random((ns,ns)) - .5)*2*w
  cs = draw()
  thetas = {(0,0,0): (cs - cs.T)/2.} # antisymmetric
  def get_theta(d):
    """The phases to the cell d, minus the transpose of those to -d"""
    d = tuple(int(n) for n in d)
    if d not in thetas:
      thetas[d] = (draw() - draw().T)/2.
      thetas[tuple(-n for n in d)] = -thetas[d].T
    return thetas[d]
  def add_phase(m,d):
    mo = coo_matrix(m)
    nper = mo.shape[0]//ns # components per site
    theta = get_theta(d)[mo.row//nper,mo.col//nper]
    if h.has_eh: # the holes carry the opposite charge
      theta = np.where(mo.row%nper<nper//2,theta,-theta)
    out = coo_matrix((mo.data*np.exp(1j*np.pi*theta),(mo.row,mo.col)),
            shape=mo.shape)
    if issparse(m): return out.asformat(m.format)
    return out.toarray()
  ho = h.copy() # copy the Hamiltonian
  if ho.dimensionality>0: ho.turn_multicell() # hoppings in a list
  ho.intra = add_phase(ho.intra,(0,0,0))
  if ho.dimensionality>0:
    for t in ho.hopping: t.m = add_phase(t.m,t.dir)
  return ho
