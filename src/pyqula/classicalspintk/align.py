# routines to align spins in the right direction
import numpy as np

tol = 1e-5 # tolerancy

def most_perpendicular_vector(vs):
    """Compute what is the most perpendicular vector to a set of vectors
    vs"""
    from scipy.optimize import minimize
    def fun(thetaphi):
        return perp_jax(thetaphi,vs)
    def grad_fun(thetaphi):
        return jac_jax(thetaphi,vs)
    x0 = np.random.random(2)
    res = minimize(fun,x0,tol=tol,jac=grad_fun)
    v = tp2v(res.x) # get the vector
    return v # return the vector


def most_perp_basis(vs):
    """Rotate the magnetization to the basis in which the magnetization
    is mostly contained in the xy plane"""
    v = most_perpendicular_vector(vs)
    # v and -v are equally good; rounded, so that a tie is not decided by the
    # error of the minimization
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



def tp2v(thetaphi):
    """Convert Theta Phi to a vector"""
    theta = thetaphi[0]
    phi = thetaphi[1]
    vx = np.sin(theta)*np.cos(phi) # Mx
    vy = np.sin(theta)*np.sin(phi) # My
    vz = np.cos(theta) # Mz
    v0 = np.array([vx,vy,vz]) # full vector
    return v0
  
from .. import gpu # before jax, see pyqula/gpu.py
import jax.numpy as jnp
from jax import jit
from jax import grad
gpu.apply() # follow the package-wide CPU/GPU switch, see pyqula/gpu.py

def perp_jax_master(thetaphi,vs):
    theta = thetaphi[0]
    phi = thetaphi[1]
    vx = jnp.sin(theta)*jnp.cos(phi) # Mx
    vy = jnp.sin(theta)*jnp.sin(phi) # My
    vz = jnp.cos(theta) # Mz
    v0 = jnp.array([vx,vy,vz]) # full vector
    n = len(vs) # loop over vectors
    out = 0. # storage
    for i in range(n): # loop over vectors
        v = vs[i,:] # get this vector
        w = jnp.cross(v,v0) # cross product
        out = out - jnp.sum(w*w) # compute the norm
    return out

perp_jax = jit(perp_jax_master) # jit jax function for energy
jac_jax = jit(grad(perp_jax_master,argnums=0)) # jit jax gradient
