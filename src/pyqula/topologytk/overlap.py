import numpy as np


def uij(wf1,wf2):
  """ Calcultes the matrix product of two sets of input wavefunctions"""
  out =  np.array(np.conjugate(wf1))@(np.array(wf2).T)  # faster way
  return out


def dagger(m):
  """Hermitian conjugate of a matrix, or of every matrix of a stack"""
  return np.conjugate(np.swapaxes(m,-1,-2))


def unitary_part(m):
  """Unitary matrix closest to m, or to every matrix of a stack, from the
  polar decomposition. The phase of its determinant is the one of det m. In
  a product of overlaps replaced by their unitary parts every eigenvalue is
  a pure phase, also on a coarse mesh"""
  (a,_,b) = np.linalg.svd(m)
  return a@b


def loop_flux(m):
  """Berry flux of a closed product m of overlap matrices, or of every
  product of a stack: the sum of the phases of its eigenvalues, each inside
  (-pi,pi]. It is the phase of det m up to a multiple of 2 pi. The phase of
  the determinant folds the flux of all the states together, so two states
  with a flux of 0.9 pi each, as the two spins at a small Dirac mass, would
  count as -0.2 pi, and here they count as 1.8 pi"""
  return np.sum(np.angle(np.linalg.eigvals(m)),axis=-1)


def plaquette_fluxes(corners):
  """Berry flux through each plaquette of a list, from the occupied states
  (w1,w2,w3,w4) at its four corners in counterclockwise order, orthonormal
  and one conjugated state per row. The flux is zero when the corners have
  different numbers of states, or none"""
  ns = np.array([[len(w) for w in ws] for ws in corners])
  out = np.zeros(len(corners))
  for n in np.unique(ns): # plaquettes with n states at the four corners
      if n==0: continue
      inds = np.where(np.all(ns==n,axis=1))[0]
      if len(inds)==0: continue
      m = np.array([[uij(corners[i][a],corners[i][(a+1)%4]) for a in range(4)]
                       for i in inds])
      u = unitary_part(m) # (plaquettes,4,n,n)
      out[inds] = loop_flux(u[:,0]@u[:,1]@u[:,2]@u[:,3])
  return out
