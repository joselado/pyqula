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
  return unitary_links(m)[0]


def unitary_links(m):
  """The unitary_part of the overlap matrix m of the states at the two ends of
  a link, or of a stack, and its smallest singular value: 1 when the two sets
  span the same space, 0 when one state is orthogonal to the other set"""
  (a,s,b) = np.linalg.svd(m)
  return a@b,np.min(s,axis=-1,initial=1.)


# limits of a resolved plaquette, see unresolved. They come from random models
# of 2 to 8 bands at any filling, close to a transition with a known Chern
# number, on meshes of 6 to 20 points: with 0.5 some integers are still wrong
LARGEST_PHASE = np.pi/2.
SMALLEST_OVERLAP = 0.7


def unresolved(phases,overlaps):
  """Whether a plaquette is too large to give its Berry flux, from the
  largest phase of a state and the smallest overlap of its sides that
  plaquette_fluxes returns with checks=True. A state with a flux above pi
  comes back folded by 2 pi. Its phase is then large, or, when two peaks of
  the curvature are inside, small again, and then the states at the two ends
  of a side are far from each other"""
  return (phases>LARGEST_PHASE) | (overlaps<SMALLEST_OVERLAP)


def loop_phases(m):
  """Phases of the eigenvalues of a closed product m of overlap matrices, or
  of every product of a stack, each inside (-pi,pi]. A phase of -pi up to rounding
  is pi: for states with two real components a phase is exactly 0 or pi, and the
  rounding would choose its sign"""
  p = np.angle(np.linalg.eigvals(m))
  return np.where(p<-np.pi+1e-6,p+2.*np.pi,p)


def loop_flux(m):
  """Berry flux of a closed product m of overlap matrices, or of every
  product of a stack: the sum of the phases of its eigenvalues, each inside
  (-pi,pi]. It is the phase of det m up to a multiple of 2 pi. The phase of
  the determinant folds the flux of all the states together, so two states
  with a flux of 0.9 pi each, as the two spins at a small Dirac mass, would
  count as -0.2 pi, and here they count as 1.8 pi"""
  return np.sum(loop_phases(m),axis=-1)


def plaquette_fluxes(corners,checks=False):
  """Berry flux through each plaquette of a list, from the occupied states
  (w1,w2,w3,w4) at its four corners in counterclockwise order, orthonormal
  and one conjugated state per row. The flux is zero when the corners have
  different numbers of states, or none. With checks=True it also returns the
  largest phase of a state in each plaquette, in modulus, and the smallest
  overlap of its sides, see unresolved"""
  ns = np.array([[len(w) for w in ws] for ws in corners])
  (out,largest) = (np.zeros(len(corners)),np.zeros(len(corners)))
  smallest = np.ones(len(corners))
  for n in np.unique(ns): # plaquettes with n states at the four corners
      if n==0: continue
      inds = np.where(np.all(ns==n,axis=1))[0]
      if len(inds)==0: continue
      m = np.array([[uij(corners[i][a],corners[i][(a+1)%4]) for a in range(4)]
                       for i in inds])
      (u,s) = unitary_links(m) # (plaquettes,4,n,n) and (plaquettes,4)
      p = loop_phases(u[:,0]@u[:,1]@u[:,2]@u[:,3])
      out[inds] = np.sum(p,axis=-1)
      largest[inds] = np.max(np.abs(p),axis=-1)
      smallest[inds] = np.min(s,axis=-1)
  return (out,largest,smallest) if checks else out
