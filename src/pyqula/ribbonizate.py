from __future__ import print_function
import numpy as np

#def bulk2ribbon(g, n=5):
#  """ Transformas a 2D geometry into a ribbon"""
#  if not g.dimensionality == 2: raise # has to be two dimensional
#  if not np.abs(g.a1.dot(g.a2)) < 0.0001: raise # has to be orthogonal
#  go = g.copy() # create new geometry
#  go.dimensionality = 1 # ribbon
#  go.x = []
#  go.y = []
#  go.z = []
#  for i in range(n):
#    go.x += (g.x).tolist() # append x
#    go.z += (g.z).tolist() # append x
#    go.y += (g.y+i*g.a2[1]).tolist() # append x
#  go.x = np.array(go.x)
#  go.y = np.array(go.y)
#  go.z = np.array(go.z)
#  go.xyz2r()
#  go.celldis = g.a1[0]
#  go.center()
#  return go


from .ribbon import bulk2ribbon

def reflect(g):
  """The geometry g together with its mirror image in y, with the plane of the
  mirror at the smallest y of g, which is put at y=0. A site on the plane is
  its own image and appears once"""
  from .sculpt import (drop_fractional,drop_supercell_record,
          keep_atoms_names)
  r = np.array(g.r) # a copy
  r[:,1] -= np.min(r[:,1]) # the mirror at y=0
  other = np.flatnonzero(r[:,1]>1e-3) # the sites with an image elsewhere
  sites = np.concatenate([np.arange(len(r)),other]) # the site of g of each one
  go = g.copy()
  go.r = np.concatenate([r,r[other]*np.array([1.,-1.,1.])])
  go.r2xyz()
  drop_fractional(go) # the number of sites changed
  drop_supercell_record(go) # an image is not a site of the crystal
  if g.has_sublattice: go.sublattice = np.array(g.sublattice)[sites]
  keep_atoms_names(g,go,sites)
  return go
