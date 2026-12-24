# this library writes down the current that would be measured by placing
# a constact in certain atoms, and putting other contact anywhere
from __future__ import print_function
from scipy.sparse import csc_matrix
from . import correlator
import numpy as np

def write_correlator(h,index=None,e=0.0,delta=0.01):
  """Write in CORRELATOR.OUT the position of every site j and the sum of
  |G_ji(e)|^2 over the contacted sites i of index, with G the retarded
  Green's function with broadening delta. With spin it is the sum over the
  spin at both ends, the electrons being injected with either spin"""
  if h.dimensionality!=0: # only for 0d
    raise ValueError("write_correlator is only implemented for 0d "
            "Hamiltonians")
  if h.has_eh:
    raise NotImplementedError("write_correlator is not implemented for "
            "Hamiltonians with the electron-hole (Nambu) degree of freedom")
  intra = csc_matrix(h.intra) # hamiltonian 
  nper = intra.shape[0]//len(h.geometry.r) # components per site
  d = np.zeros(intra.shape[0]) # correlator
  for (ii,i) in enumerate(index): # loop over atoms
    for s in range(nper): # add the contribution of each spin
      d += correlator.gij(intra,i=nper*i+s,e=e,delta=delta)
    print("Done",ii,"of",len(index))
  g = h.geometry
  np.savetxt("CORRELATOR.OUT",np.array([g.x,g.y,h.full2profile(d)]).T)
  print("Writen CORRELATOR.OUT")
