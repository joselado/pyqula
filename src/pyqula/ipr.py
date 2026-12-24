import numpy as np
from . import algebra
from .htk.matrixcomponent import full2profile


def ipr(h,retain=lambda x: True):
  """Inverse participation ratio of the eigenstates of a finite h, the sum
  over the sites of the square of the density of the state. The density of a
  site sums its spin and its electron and hole components, so a state on a
  single site has 1 whatever its spin direction is.

  retain(w) selects the states, from the amplitudes w of each one. Returns
  the energies and the ratios"""
  es,ws = algebra.eigh(h.intra) # diagonalize
  keep = [bool(retain(w)) for w in ws.T] # one state per column
  d = full2profile(h,np.abs(ws[:,keep])**2) # density, one row per site
  return es[keep],np.sum(d**2,axis=0)
