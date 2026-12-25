import numpy as np
from . import sculpt
from .rotate_spin import turn_spins_with_crystal


def set_xy_plane(h):
  """Turn the crystal of h, in place, so that a1 and a2 are in the xy plane,
  and its spins with it, so z is the normal of the film for the spins too"""
  def axes(g): return np.array([g.a1,g.a2,np.cross(g.a1,g.a2)]).T
  g = sculpt.set_xy_plane(h.geometry) # the turned crystal
  R = axes(g)@np.linalg.inv(axes(h.geometry)) # the rotation
  turn_spins_with_crystal(h,R,
          "the film, which turns a1 and a2 into the xy plane,",
          "Use multicell.bulk2film, which does not turn the crystal")
  h.geometry = g



def build(h,nz=1):
  """Return the Hamiltonian of a film of nz cells along a3 of the 3d
  Hamiltonian h, with the crystal and its spins turned so that a1 and a2 are
  in the xy plane (see set_xy_plane)"""
#  if not h.dimensionality==3: raise
  from .htk.supercell import keep_interaction_cells,uncut_supercell
  ho = uncut_supercell(h,[1,1,nz],sparse=False)
  ho.dimensionality = 2 # reduce dimensionality
  ho.geometry.dimensionality = 2 # reduce dimensionality
  hoppings = [] # empty list
  for t in ho.hopping: # loop over hoppings
    if t.dir[2]== 0: hoppings.append(t) # remove in the z direction
  ho.hopping = hoppings # overwrite hoppings
  keep_interaction_cells(ho,lambda d: d[2]==0) # the same cut
  set_xy_plane(ho) # the crystal and its spins
  return ho



def geometry_film(g,nz=1):
  """Create the geometry of a film"""
  g = sculpt.set_xy_plane(g) # put in the xy plane
  go = g.get_supercell([1,1,nz]) # create the supercell
  go.dimensionality = 2 # reduce dimensionality
  go.get_fractional(center=True)
  go.fractional2real()
  return go




def hamiltonian_film(hin,nz=10):
  """Return the Hamiltonian of a film of nz cells along a3, with the
  crystal and its spins turned so that a1 and a2 are in the xy plane (see
  set_xy_plane)"""
  from .htk.supercell import keep_interaction_cells,uncut_supercell
  h = uncut_supercell(hin,[1,1,nz])
  hopout = [] # list
  for i in range(len(h.hopping)): # loop over hoppings
    if abs(h.hopping[i].dir[2])<0.1: 
      hopout.append(h.hopping[i])
  h.hopping = hopout
  keep_interaction_cells(h,lambda d: d[2]==0) # the same cut
  h.dimensionality = 2
  h.geometry.dimensionality = 2
  set_xy_plane(h) # the crystal and its spins
  return h


