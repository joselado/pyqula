import numpy as np


def get_k2K_generator(self):
      """
      The function that takes a Cartesian momentum to reduced coordinates,
      see get_k2K
      """
      R = get_k2K(self) # get matrix
      def fun(k0):
        if len(k0)==3: k = k0 # do nothing
        elif len(k0)==2: k = np.array([k0[0],k0[1],0.]) # convert to three comp
        r = np.array(k) # real space vectors
        out = np.array(R)@r # change of basis
        if len(k0)==2: return np.array([out[0],out[1]]) # return two
        return out
      return fun




def get_k2K(g):
  """Return the matrix that converts a Cartesian momentum of a 2d or 3d
  geometry into reduced coordinates, k = R@K, useful for drawing maps in
  reciprocal space. K is in units of 2pi/a for every axis, with a the
  length of the shorter of a1 and a2, so the map has no distortion, and the
  square -1 to 1 of kx and ky covers the Brillouin zone also when one of
  the two vectors is much longer than the other. The rows of R are the
  lattice vectors in units of a, k_i = a_i.K/a"""
  if g.dimensionality == 2: vs = [g.a1,g.a2,np.array([0.,0.,1.])]
  elif g.dimensionality == 3: vs = [g.a1,g.a2,g.a3]
  else:
    raise ValueError("the k to K conversion is only defined for 2d and 3d "
            "geometries")
  R = np.array(vs)
  a = min(np.linalg.norm(R[0]),np.linalg.norm(R[1])) # the unit of length
  R[0:g.dimensionality] = R[0:g.dimensionality]/a # kz has none in 2d
  return R


def unitary(v): return v/np.sqrt(v.dot(v))

