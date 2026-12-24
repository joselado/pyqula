
from __future__ import print_function
from scipy.interpolate import interp1d
import numpy as np

# perform interpolation a matrix 
def intermatrix(fin,xs=np.linspace(-5.0,5.0,20)):
  """Return a function capable to interpolate the
  input function between values in the interval. Values
  outside the intervale will be returned as zero"""
  m = fin(0) # call once
  ar = np.zeros((len(xs),m.shape[0],m.shape[1])) # empty array, real part
  ai = np.zeros((len(xs),m.shape[0],m.shape[1])) # empty array, imag part
  for i in range(len(xs)): # loop
    m = fin(xs[i]) # call the function
    ar[i,:,:] = m.real # real part
    ai[i,:,:] = m.imag # imaginary part
  zero = np.array(np.zeros(m.shape,dtype=np.complex128)) # zero matrix
  fr = interp1d(xs, ar, axis=0,kind=3,fill_value=zero)
  fi = interp1d(xs, ai, axis=0,kind=3,fill_value=zero)
  def fout(e): # output function
    return np.array(fr(e) + 1j*fi(e)) # return
  return fout # return function


def interpolator2d(x,y,z):
    """Return a function that gives, at each point of an (N,2) array, the
    value of z at the nearest of the points (x,y)"""
    from scipy.interpolate import griddata
    def f(p):
        return griddata((x,y), z,p[:,0:2], method='nearest')
    return f


def periodic_grid2mesh(ds,qs):
    """Given ds[i,j], the values of a periodic function on the regular mesh
    (i/n1,j/n2) of its unit cell, return the function at the points qs, in
    the coordinates of that cell. The value of a mesh point, or of any of
    its periodic images, is the one of ds, and between mesh points it is
    interpolated linearly along the two directions"""
    from scipy.ndimage import map_coordinates
    x = np.array(qs)[:,0:2].T*np.array(ds.shape)[:,None] # in mesh steps
    return map_coordinates(ds,x,order=1,mode="grid-wrap")



from .interpolatetk.atomicinterpolation import (atomic_interpolation,
        interpolation_options)



def points2grid(x,y,z,n=100,interpolation="cubic"):
    """Interpolate the values z at the points (x,y) on a regular grid of n
    points per direction, one number or one per direction"""
    from scipy.interpolate import griddata
    from .kpointstk.kmesh import nk_per_direction
    (n1,n2) = nk_per_direction(n,2)
    grid_x, grid_y = np.mgrid[np.min(x):np.max(x):n1*1j, np.min(y):np.max(y):n2*1j]
    grid_z = griddata(np.array([x,y]).T, z, (grid_x, grid_y), method=interpolation)
    return grid_x,grid_y,grid_z



