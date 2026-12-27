
from __future__ import print_function
import numpy as np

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



