# routines to align spins in the right direction
import numpy as np


def most_perpendicular_vector(vs):
    """Unit vector most perpendicular to the vectors vs, one per row: the
    one that minimizes the sum of the squares of its products with them,
    whatever their length. Collinear vectors have a whole plane of them, and
    one of the plane is returned"""
    vs = np.asarray(vs)
    return np.linalg.eigh(vs.T@vs)[1][:,0] # eigenvector of the lowest value


def most_perp_basis(vs):
    """Rotate the magnetization to the basis in which the magnetization
    is mostly contained in the xy plane"""
    v = most_perpendicular_vector(vs)
    # v and -v are equally good; rounded, so that a tie is not decided by
    # rounding errors
    if v[np.argmax(np.round(np.abs(v),3))]<0.: v = -v
    out = perp_basis(v) # create change of basis
    return np.array([out.T@vi for vi in vs])




def perp_basis(v):
    """Orthonormal basis with the unit vector v as z axis, one vector per
    column. It is right-handed, so that the change of basis is a rotation
    and keeps the chirality of a texture. The x axis is the projection of
    the Cartesian axis farthest from v"""
    x = np.identity(3)[np.argmin(np.round(np.abs(v),3))]
    x = x - np.dot(x,v)*v # remove the component along v
    x = x/np.sqrt(x.dot(x)) # normalize
    return np.array([x,np.cross(v,x),v]).T # new basis
