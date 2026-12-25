# library to create multilayer systems
from copy import deepcopy
import numpy as np
from scipy.sparse import csc_matrix as csc
from scipy.sparse import bmat
from . import geometry


def add_interlayer(t,ri,rj,has_spin=True,is_sparse=True):
  """Calculate interlayer coupling"""
  m = np.array([[0. for i in ri] for j in rj])
  if has_spin: m = bmat([[csc(m),None],[None,csc(m)]]).toarray()
  zi = [r[2] for r in ri]
  zj = [r[2] for r in rj]
  for i in range(len(ri)): # add the interlayer
    for j in range(len(ri)): # add the interlayer
      rij = ri[i] - rj[j] # distance between atoms
      dz = zi[i] - zj[j] # vertical distance
      if (3.99<rij.dot(rij)<4.01) and (3.99<(dz*dz)<4.01): # check if connect
        if has_spin: # spin polarized
          m[2*i,2*j] = t
          m[2*i+1,2*j+1] = t
        else:  # spin unpolarized
          m[i,j] = t
  return m







def build_honeycomb_bilayer(h,t=0.1,mvl = None ):
  """Builds a multilayer based on a hamiltonian, it is assumed that
  there are no new intercell hoppings in the multilayer"""
  g = h.geometry  # save geometry
  ho = deepcopy(h) # copy the hamiltonian
  if mvl is None: # if not provided assume firs neighbors
    mvl = g.r[0] - g.r[1]
  def mono2bi(m):
    """Increase the size of the matrices"""    
    if h.is_sparse:
      return bmat([[csc(m),None],[None,csc(m)]])
    else:
      return bmat([[csc(m),None],[None,csc(m)]]).toarray()
  go = bilayer_geometry(g,mvl=mvl,dz=2.0) # separate two units
  ho.geometry = go # update geometry
  # modify the hamiltonian
  ho.intra = mono2bi(h.intra)  # increase intracell matrix
  ho.intra = ho.intra + add_interlayer(t,go.r,go.r,has_spin=h.has_spin) # add interlayer coupling
  if h.dimensionality==2: # two dimensional system
    ho.tx = mono2bi(h.tx)  # increase intracell matrix
    ho.ty = mono2bi(h.ty)  # increase intracell matrix
    ho.txy = mono2bi(h.txy)  # increase intracell matrix
    ho.txmy = mono2bi(h.txmy)  # increase intracell matrix
  elif h.dimensionality==1: # one dimensional system
    ho.inter = mono2bi(h.inter)  # increase intercell matrix
    dx = g.a1
    ho.inter += add_interlayer(t,go.r,go.r+dx,has_spin=h.has_spin) # add interlayer coupling
  else:
    raise NotImplementedError("build_honeycomb_bilayer is only implemented "
            "for 1d and 2d Hamiltonians")
  return ho



def build_honeycomb_trilayer(h,t=0.1,mvl=None):
  """Builds a multilayer based on a hamiltonian, it is assumed that
  there are no new intercell hoppings in the multilayer"""
  g = h.geometry  # save geometry
  ho = deepcopy(h) # copy the hamiltonian
  if mvl is None: # if not provided assume firs neighbors
    mvl = g.r[0] - g.r[1]
  def mono2tri(m):
    """Increase the size of the matrices"""    
    mo = [[None for i in range(3)] for j in range(3)]
    for i in range(3): 
      mo[i][i] = csc(m)
    return bmat(mo).toarray()
  go = geometry.apilate(g,drs=[[-mvl[0],-mvl[1],-2.0],[0.,0.,0.],
                               [mvl[0],mvl[1],2.0]]) # separate two units
  ho.geometry = go # update geometry
  # modify the hamiltonian
  ho.intra = mono2tri(h.intra)  # increase intracell matrix
  ho.intra += add_interlayer(t,go.r,go.r,has_spin=h.has_spin) # add interlayer coupling
  if h.dimensionality==2: # two dimensional system
    ho.tx = mono2tri(h.tx)  # increase intracell matrix
    ho.ty = mono2tri(h.ty)  # increase intracell matrix
    ho.txy = mono2tri(h.txy)  # increase intracell matrix
    ho.txmy = mono2tri(h.txmy)  # increase intracell matrix
  elif h.dimensionality==1: # one dimensional system
    ho.inter = mono2tri(h.inter)  # increase intercell matrix
    dx = g.a1
    ho.inter += add_interlayer(t,go.r,go.r+dx,has_spin=h.has_spin) # add interlayer coupling
  else:
    raise NotImplementedError("build_honeycomb_trilayer is only implemented "
            "for 1d and 2d Hamiltonians")
  ## add sublattice index, might break
  return ho




def bilayer_geometry(g,mvl=None,dz=2.0):
  if mvl is None: # if not provided assume firs neighbors
    mvl = g.r[0] - g.r[1]
  return geometry.apilate(g,drs=[[0.,0.,-dz/2],[mvl[0],mvl[1],dz/2]])



def get_geometry(name,dz=2.0,armchair=True):
  """Return the geometry for multilayer graphene"""
  g = geometry.honeycomb_lattice() # honeycomb lattice
  if name=="AA":
    g = bilayer_geometry(g,mvl=[0.,0.],dz=1.0)
  elif name=="AB":
    g = bilayer_geometry(g,mvl=None,dz=1.0)
  else:
    raise ValueError("unknown stacking name; get_geometry accepts 'AA' and "
            "'AB'")
  g.has_sublattice = False # no sublattice
  if armchair: g = g.supercell([[1,-1,0],[0,1,0],[0,0,1]]) # armchair unit cell
  g.z *= dz ; g.xyz2r() # increase distance
  return g



def multilayer_hopping(dz=2.0,ti=0.3):
  """Function to calculate the hopping in multilayer systems"""
  def fun(r1,r2):
    dr = r1-r2
    # the vertical pair first, for dz=1 it is also at distance 1
    if abs(dr.dot(dr)-dz**2)<0.1 and abs(dr[2]**2-dz**2)<0.1: return ti
    if 0.9<dr.dot(dr)<1.1: return 1.0 # first neighbor
    return 0.0
  return fun

