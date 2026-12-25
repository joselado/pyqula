import numpy as np
from . import algebra
from .htk.matrixcomponent import full2profile


def ipr(h,retain=lambda x: True,nk=None):
  """Inverse participation ratio of the eigenstates of h, the sum over the
  sites of the square of the density of the state. The density of a site
  sums its spin and its electron and hole components, so a state on a
  single site has 1 whatever its spin direction is.

  For a periodic h these are the states of the uniform k-mesh with nk
  points per direction, k-point by k-point. A Bloch state is normalized in
  the unit cell, so its ratio is the localization inside the cell, 1/N for
  a state spread over its N sites, and the same state in a crystal of M
  cells has the ratio divided by M. A degenerate level is taken in its
  maximally localized basis, as the operator "ipr" of the bands does
  (operators.get_ipr). nk=None is the k-mesh of the mean-field
  loop that produced h, and 10 for any other Hamiltonian.

  For a finite h the states are the ones the diagonalization returns, so
  inside a degenerate level the ratios depend on its choice of basis. The
  localized basis of a large level is expensive, 29 s for the 162 zero modes
  of a Lieb island of 486 states, and h.get_bands(operator="ipr") gives it.
  A periodic h with a flat band pays this cost at every k-point.

  retain(w) selects the states, from the amplitudes w of each one. Returns
  the energies and the ratios, one of each per state"""
  from .klist import kmesh
  from .operatortk.degenerate import resolve
  from .temperaturetk.occupations import readout_nk
  from .topologytk.green import scaled_energy
  op = h.get_operator("ipr") # fixes the basis of the degenerate levels
  hk = h.get_hk_gen() # Bloch Hamiltonian
  scale = scaled_energy(h,1.) # of the degenerate levels
  eout,pout = [],[]
  for k in kmesh(h.dimensionality,nk=readout_nk(h,nk,10,charge=False)):
    es,ws = algebra.eigh(hk(k)) # diagonalize
    if h.dimensionality>0: ws = resolve([op],es,ws,k=k,scale=scale)
    keep = [bool(retain(w)) for w in ws.T] # one state per column
    d = full2profile(h,np.abs(ws[:,keep])**2) # density, one row per site
    eout.append(es[keep])
    pout.append(np.sum(d**2,axis=0))
  return np.concatenate(eout),np.concatenate(pout)
