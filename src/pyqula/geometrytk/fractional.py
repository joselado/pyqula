import numpy as np
import scipy.linalg as lg
from ..sculpt import drop_fractional

def transverse_vector(a1):
    """The unit vector normal to the lattice vector a1 of a 1d geometry
    that is the second axis of its fractional coordinates: y for a chain
    along x, and in general the normal of a1 in the xy plane"""
    if np.abs(a1[1])<=1e-6: return np.array([0.,1.,0.])
    return np.array([-a1[1],a1[0],0.])/np.sqrt(a1[0]**2+a1[1]**2)


def transverse_vectors(a1):
    """The two unit vectors normal to the lattice vector a1 of a 1d geometry
    that complete its fractional coordinates: transverse_vector(a1) and the
    normal to both, which is z for a chain in the xy plane"""
    n = transverse_vector(a1)
    m = np.cross(a1,n)
    if m[2]<0.: m = -m # towards +z
    return n,m/np.sqrt(m.dot(m))


def in_xy_plane(g):
    """Whether a1 and a2 lie in the xy plane, as the fractional coordinates
    of a 2d geometry need"""
    return np.abs(g.a1[2])<=1e-6 and np.abs(g.a2[2])<=1e-6


def get_fractional_function(g,center=False):
    """Get fractional coordinates"""
  #  if g.dimensionality<2: raise # stop 
    dim = g.dimensionality # dimensionality
    if dim==0: return lambda x: x
    elif dim==1: # one dimensional
      # transformation matrix
      R = np.array([g.a1,*transverse_vectors(g.a1)]).T
    elif dim==2: # two dimensional
      R = np.array([g.a1,g.a2,[0.,0.,1.]]).T # transformation matrix
      if not in_xy_plane(g):
          raise ValueError("fractional coordinates in 2d assume both lattice "
                  "vectors lie in the xy plane, and they do not")
    elif dim==3:
      R = np.array([g.a1,g.a2,g.a3]).T # transformation matrix
    else:
        raise ValueError("fractional coordinates need a dimensionality "
                "between 0 and 3")
    L = lg.inv(R) # inverse matrix
    def f(r):
        if center: 
            a = np.array(L)@np.array(r).real
            return (a - np.round(a)).real
        else: return (L@np.array(r)).real  # transform
    return f




def get_fractional(g,center=False):
    dim = g.dimensionality # dimensionality
    if dim==0: return
    f = get_fractional_function(g,center=center)
    drop_fractional(g) # also the components of a higher dimension
    store = [f(r) for r in g.r]
    store = np.array(store).reshape(-1,3) # also without any site
    # if you remove the shift the Berry Green formalism does not work
    if dim>0: g.frac_x = store[:,0]
    if dim>1: g.frac_y = store[:,1]
    if dim>2: g.frac_z = store[:,2]
    g.frac_r = store
    g.has_fractional = True # frac_r is there and follows the sites




def update_fractional(g):
    """Bring the fractional coordinates to the present sites and lattice
    vectors, if the geometry has them. Geometry.xyz2r and Geometry.r2xyz
    call it, so any move of the sites that keeps x,y,z and r in step takes
    the fractional coordinates along. A geometry that cannot have them (0d,
    or 2d with a lattice vector out of the xy plane) forgets them"""
    if not getattr(g,"has_fractional",False): return
    if g.dimensionality==0 or (g.dimensionality==2 and not in_xy_plane(g)):
        drop_fractional(g)
    else: get_fractional(g)


def fractional2real(self,center=True):
    """Write real coordinates using the fractional ones. With center the
    center of mass of the sites is then put at the origin (Geometry.center);
    center=False keeps the origin, as Geometry.shift needs"""
    if self.dimensionality==0:
        raise ValueError("a 0d geometry has no lattice vectors, so it has no "
                "fractional coordinates")
    if not getattr(self,"has_fractional",False): get_fractional(self)
    if self.dimensionality==1: # 1D
      r = np.array([self.x,self.y,self.z])
      out = np.outer(self.a1,self.frac_x)
      for n in transverse_vectors(self.a1): # the part normal to a1 stays
          out = out + np.outer(n,n@r)
      self.x,self.y,self.z = out
    elif self.dimensionality==2: # 2D
      self.x = self.frac_x*self.a1[0] +  self.frac_y*self.a2[0]
      self.y = self.frac_x*self.a1[1] +  self.frac_y*self.a2[1]
    elif self.dimensionality==3: # 3D
      self.x = self.frac_x*self.a1[0] +  self.frac_y*self.a2[0] + self.frac_z*self.a3[0]
      self.y = self.frac_x*self.a1[1] +  self.frac_y*self.a2[1] + self.frac_z*self.a3[1]
      self.z = self.frac_x*self.a1[2] +  self.frac_y*self.a2[2] + self.frac_z*self.a3[2]
    else:
        raise ValueError("fractional coordinates need a dimensionality "
                "between 0 and 3")
    self.xyz2r() # update xyz
    if center: self.center() # center




