import numpy as np
from . import supercell
from . import sculpt
from .rotate_spin import turn_spins_with_crystal
from .geometrytk.fractional import update_fractional


def bulk2ribbon(obj,**kwargs):
    from .geometry import Geometry
    from .hamiltonians import Hamiltonian
    if type(obj)==Geometry:
        return geometry_bulk2ribbon(obj,**kwargs)
    elif isinstance(obj, Hamiltonian):
        return hamiltonian_ribbon(obj,**kwargs)
    else:
      raise TypeError("bulk2ribbon takes a Geometry or a Hamiltonian")



def geometry_bulk2ribbon(g,n=10,boundary=[1,0],clean=True):
  """Return the geometry of a ribbon of n cells along a2, periodic along
  a1, which is turned to x in the plane. In 3d the ribbon is one cell thick
  along a3. boundary=[i,j] takes i a1 + j a2 as the direction of the
  ribbon, and clean removes the sites with fewer than two bonds"""
  go = g.copy() # copy
  m = [[boundary[0],boundary[1],0],[0,1,0],[0,0,1]] # supercell
  if boundary[0]!=1 or boundary[1]!=0:
    go = supercell.non_orthogonal_supercell(go,m,mode="fill") 
  go = go.supercell((1,n,1)[:max(go.dimensionality,2)]) # create a supercell
  go.dimensionality = 1 # periodic along a1 only
  go = sculpt.rotate_a2b(go,go.a1,np.array([1.,0.,0.]))
  go.a2 = np.array([0.,1.,0.])
  if clean: 
    go = go.clean(iterative=True)
    if len(go.r)==0:
      raise ValueError("the ribbon is not wide enough, no site survives the "
              "cleaning; increase n")
  go.real2fractional()
  go.fractional2real()
  go.celldis = np.sqrt(go.a1.dot(go.a1))
  go.center()
  return go







def hamiltonian_ribbon(hin,n=10):
  """Return the Hamiltonian of a ribbon of n cells along a2.

  The crystal is turned so that the ribbon goes along x, and its spins turn
  with it, so x is the direction along the ribbon for the spins too. An
  in-plane field or moment of hin keeps its direction with respect to the
  crystal. multicell.bulk2ribbon does not turn anything"""
  from .htk.supercell import keep_interaction_cells,uncut_supercell
  h = uncut_supercell(hin,[1,n,1])
  hopout = [] # list
  for i in range(len(h.hopping)): # loop over hoppings
    if abs(h.hopping[i].dir[2])<0.01: 
      if abs(h.hopping[i].dir[1])<0.01: 
        hopout.append(h.hopping[i])
  h.hopping = hopout
  keep_interaction_cells(h,lambda d: abs(d[1])<0.01 and abs(d[2])<0.01)
  if len(hopout)==0: # no hopping found
    raise ValueError("no hopping along the ribbon direction was found, the "
            "resulting ribbon would be decoupled")
  h.dimensionality = 1
  h.geometry.dimensionality = 1
  h.geometry.celldis = np.sqrt(h.geometry.a1.dot(h.geometry.a1))
  # the crystal and its spins are turned together
  phi = np.arctan2(h.geometry.a1[1],h.geometry.a1[0])
  c,s = np.cos(phi),np.sin(phi)
  turn_spins_with_crystal(h,np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]]),
          "ribbon.bulk2ribbon, which turns the ribbon to x,",
          "Use multicell.bulk2ribbon, which does not turn the crystal")
  h.geometry = sculpt.rotate_a2b(h.geometry,h.geometry.a1,np.array([1.,0.,0.]))
  update_fractional(h.geometry) # those of the ribbon
  h.geometry.update_reciprocal() # b1 along it
  return h



def island2ribbon(g):
    """Transform the geometry of an island into a ribbon,
    by doing the minimal possible coupling"""
    if g.dimensionality != 0: # only for 1D
      raise ValueError("island2ribbon takes a 0d island geometry")
    r = g.r.copy() # array with positions
    # as first attempt, do a full shift
    xmin = np.min(g.r[:,0])
    xmax = np.max(g.r[:,0])
    dx = xmax - xmin + 1.0 # maximum shift
    a1 = [dx,0.,0.] # distance
    r2 = [ri + a1 for ri in r]
    from .neighbor import find_first_neighbor
    out = find_first_neighbor(r,r2)
    if len(out)==0: 
      raise ValueError("island2ribbon found no neighbor between the island "
              "and its translated copy, so it cannot close the island into "
              "a ribbon")
    # a more general implementation should be included
    go = g.copy()
    go.dimensionality = 1
    go.a1 = np.array([dx,0.,0.])
    return go





