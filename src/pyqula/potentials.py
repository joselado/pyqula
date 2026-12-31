from __future__ import print_function, division
import numpy as np
from .algebra import isnumber

class Potential():
    def __init__(self,f,g=None):
        if type(f)==Potential: self.f = f.f # store function
        elif callable(f): self.f = f # store function
        elif isnumber(f): self.f = lambda r: f # store function
        else: 
            raise TypeError("a Potential must be built from another "
                    "Potential, a callable of the position, or a number, "
                    "and not from a "+str(type(f)))
        self.g = g # geometry
    def __add__(self,a):
        a = Potential(a)
        g = lambda r: self.f(r) + a.f(r)
        return Potential(g,g=self.g)
    def redefine(self,f):
        g = lambda r: f(self.f(r))
        return Potential(g,g=self.g)
    def __mul__(self,a):
        a = Potential(a)
        g = lambda r: self.f(r)*a.f(r)
        return Potential(g,g=self.g)
    def __rmul__(self,a): return self*a
    def __neg__(self): return (-1)*self
    def __sub__(self,a): return self + (-1)*a
    def __rsub__(self,a): return -self + a
    def __radd__(self,a): return self + a
    def __truediv__(self,a): return self*(1./a)
    def __call__(self,r):
        return self.f(r)
    def normalize(self):
        return Potential(enforce_minmax(self,[0.,1.],g=self.g),g=self.g)
    def set_average(self,average):
        out = enforce_average(self,average,g=self.g)
        return Potential(out,g=self.g)



def cnpot(n=4,k=None,v=1.0,phi=0.,r0=np.array([0.,0.,0.])):
  """Returns a function that generates a potential
  with C_n symmetry"""
  if k is None:
      raise ValueError("cnpot needs a wavevector, pass it as k")
  if n==0: return Potential(lambda r: v)
  if n%2==0: f = np.cos # even 
  if n%2==1: f = np.sin # odd 
  def fun(r):
    """Function with the potential"""
    r = r - r0 # shift
    x0,y0 = r[0],r[1]
    def Rk(k0,angle):
      x0,y0 = k0[0],k0[1] # components
      angle = angle + phi
      x = np.cos(angle)*x0 + np.sin(angle)*y0
      y = np.cos(angle)*y0 - np.sin(angle)*x0
      return np.array([x,y,k0[2]]) # return rotated vector
    acu = 0. # result
    for i in range(n):
      ki = Rk(k,np.pi*2*i/n)
      acu += f(2.*np.pi*ki.dot(r)) 
    return v*acu/n
  return Potential(fun)




def aahf1d(*,beta=1e-7,k=None,b=None,v=1.0):
  """Return the generalized AAHF potential"""
  tau = (1.+np.sqrt(5))/2.
  if b is None: b = 1/tau # default field
  if k is None: k = 3*np.pi*b # default phase
  if beta==0.0: beta=0.000001 # just in case
  def fun(r):
    """Function"""
    ns = r[0] # first coordinate
    ys = np.tanh(beta*(np.cos(2.*np.pi*b*ns+k)-np.cos(np.pi*b)))
    ys /= np.tanh(beta)
    return v*ys
  return Potential(fun) # return function



def commensurate_potential(g,k=1,amplitude=1.0,n=None,
        average=0.0,minmax=None,**kwargs):
    """Return a potential that is commensurate with
    the lattice, the sum of the n plane waves of wavevector k*b1 rotated by
    2pi/n (cnpot). n=None is the highest rotation that the lattice allows,
    and a single wave in 1d. A wavevector k*b1, rotated by phi if given,
    that does not have the period of the cell is refused"""
    from .geometry import reciprocal_vectors
    if g.dimensionality not in (1,2):
        raise NotImplementedError("a commensurate potential is only implemented "
                "for 1d and 2d geometries")
    b1 = reciprocal_vectors(g)[0] # from the lattice, never stale
    phi = kwargs.get("phi",0.)
    if n is None: # the highest rotation the lattice allows
      rotations = (6,4,3,2) if g.dimensionality==2 else (1,)
      ns = [m for m in rotations if _cn_is_periodic(g,m,k*b1,phi)]
      if not ns:
          raise ValueError("a commensurate potential needs a wavevector k*b1 "
                  "that is a reciprocal lattice vector, and k="+str(k)+" with "
                  "phi="+str(phi)+" gives none; use an integer k and no phi")
      n = ns[0]
    elif not _cn_is_periodic(g,n,k*b1,phi):
      raise ValueError("a C"+str(n)+" commensurate potential with k="+str(k)
              +" and phi="+str(phi)+" is not "
              "periodic on this lattice: the wavevector rotated by 2pi/"
              +str(n)+" is not a reciprocal lattice vector (|a1|="
              +str(round(np.linalg.norm(g.a1),6))+", |a2|="
              +str(round(np.linalg.norm(g.a2),6))+"); use n=2, or n=None "
              "for the highest rotation the lattice allows")
    f = cnpot(n=n,k=k*b1,**kwargs)
    f = enforce_amplitude(f,amplitude,g=g) # enforce the amplitude
    f = enforce_average(f,average,g=g) # enforce average
    if minmax is not None: f = enforce_minmax(f,minmax,g=g) # enforce minmax
    f = Potential(f)
    f.g = g
    return f


def _cn_is_periodic(g,n,k,phi=0.):
    """Whether every wavevector of cnpot(n,k,phi), k rotated by phi+2pi*i/n,
    has an integer product with the lattice vectors of the 1d or 2d geometry
    g, so the potential is periodic"""
    for i in range(n):
        angle = 2*np.pi*i/n + phi # the rotation of cnpot
        ki = np.array([np.cos(angle)*k[0] + np.sin(angle)*k[1],
                       np.cos(angle)*k[1] - np.sin(angle)*k[0], k[2]])
        for a in (g.a1,g.a2)[:g.dimensionality]:
            x = ki.dot(a)
            if abs(x-np.round(x))>1e-8: return False
    return True


def _check_spread(vs,what):
    """Refuse a potential that takes the same value on every site, where a
    rescaling by its spread would turn rounding into an amplitude"""
    dv = np.max(vs)-np.min(vs)
    if dv<=1e-10*max(1.,np.max(np.abs(vs))):
        raise ValueError(what+" needs a potential that varies over the sites "
                "of the geometry, and this one takes the same value on all of "
                "them up to rounding (spread "+str(dv)+"); move r0, or change k "
                "or n")
    return dv


def impurity(r0,v=0.):
    """Create the potential for an impurity"""
    def f(r):
        dr = r-r0
        if dr.dot(dr)<1e-3: return v
        else: return 0.
    return Potential(f) # return the potential



def fibonacci(n,n0=0):
    """The numbers n0 to n0+n-1 of the Fibonacci sequence 0,1,0,0,1,0,1,0,...,
    the infinite word that stays the same when every 0 is replaced by 0,1 and
    every 1 by 0"""
    a1 = [0] # first
    a2 = [0,1] # second
    while True:
      a3 = a2 + a1 # starts with a2, so the numbers do not depend on n
      a1 = a2
      a2 = a3
      if len(a3)>n+n0: break
    out = [a3[i] for i in range(n0,n0+n)] # output
    return np.array(out)




def thue_morse(n,n0=0):
  """Generate the Thue-Morse sequence"""
  out = []
  for i in range(n0,n0+n): # loop over integers
    ib = bin(i).split("b")[1] # in binary
    acu = 0 # start
    for iib in ib: # loop
      if iib=="1": acu += 1
    acu = acu%2 # modulus
    out.append(acu) # output
  return np.array(out)



def tbgAA(g):
    """Return a function that yields +1 for AA and -1 otherwise"""
    from . import geometry
    from .specialhopping import twisted_matrix
    h = g.get_hamiltonian(mgenerator=twisted_matrix(ti=0.3),
            has_spin=False,is_sparse=True)
    h.set_filling(0.5,nk=1)
    ks = [[.5,0.,0.],[0.,.5,0.],[.5,.5,0.]]
    (x,y,d) = h.get_ldos(e=0.0,delta=0.01,ks=ks,mode="arpack",
            write=False,verbose=False,nrep=1)
    d = d - np.mean(d) # average in zero
    d = d - np.min(d)
    d = d/np.max(d) # set maximum in 1
    d = 2*(d-0.5) # between -1 and +1
    funr = geometry.get_fractional_function(g,center=True)
    rf = np.array([funr(ri) for ri in g.r])
    fint = interpolate2d(rf[:,0:2],d) # interpolation
    return Potential(lambda ri: fint(funr(ri))[0])



def interpolate2d(r,v):
    """Return a function that does 2d interpolation"""
    from scipy.interpolate import RegularGridInterpolator
    x,y = r[:,0],r[:,1] # data
    grid_x, grid_y = np.mgrid[np.min(x):np.max(x):100j,np.min(y):np.max(y):100j]
    from scipy.interpolate import griddata
    grid_z = griddata(r,v, (grid_x, grid_y), method='nearest')
    f = RegularGridInterpolator((grid_x[:,0],grid_y[0,:]),grid_z,
            method="linear",bounds_error=False,fill_value=None)
    return lambda ri: f([ri[0],ri[1]])




def enforce_average(f,a,g=None):
    """Normalize the average value of a function for the geometry"""
    if g is None:
        raise ValueError("enforce_average needs the geometry the average is "
                "taken over, pass it as g")
    m = np.mean([f(ri) for ri in g.r]) # average value
    def fout(r):
        return f(r) + a - m # return this value
    return fout # return new function


def enforce_amplitude(f,a,g=None):
    """Normalize the average value of a function for the geometry"""
    if g is None:
        raise ValueError("enforce_amplitude needs the geometry the amplitude is "
                "measured on, pass it as g")
    vs = [f(ri) for ri in g.r] 
    dv = _check_spread(vs,"enforce_amplitude") # amplitude
    def fout(r):
        return f(r)*a/dv # return this value
    return fout # return new function



def enforce_minmax(f,a,g=None):
    """Rescale f so that its minimum and maximum over the geometry
    map to a[0] and a[1] respectively"""
    if g is None:
        raise ValueError("enforce_minmax needs the geometry the minimum and "
                "maximum are taken over, pass it as g")
    vs = [f(ri) for ri in g.r] 
    minv = np.min(vs)
    dv = _check_spread(vs,"enforce_minmax") # amplitude
    fout = lambda r: (f(r)-minv)/dv*a[1] + (1.-(f(r)-minv)/dv)*a[0] # return this value
    return fout # return new function



def array2potential(x,y,v):
    """Given an initial xyz array, return a function
    that interpolates over them"""
    from .interpolation import interpolator2d
    if len(v)!=len(x):
        raise ValueError("array2potential needs one value per point, and got a "
                "different number of values than x coordinates")
    f = interpolator2d(x,y,v) # batch interpolator, expects an (N,2) array
    def fout(r):
        """Adapt the batch interpolator to a single-point Potential call"""
        return f(np.array([r[0:2]]))[0]
    return Potential(fout)


def object2potential(V,r=None):
    """Transform a generic object into a callable potential"""
    if isinstance(V,Potential): return V
    if callable(V) or isnumber(V): return Potential(V)
    if r is not None: return array2potential(r[:,0],r[:,1],V)
    raise ValueError("Cannot transform into a Potential: "+str(V))


from .potentialtk.profiles import radial_decay


def delta(r0,v0=1.0):
    """Delta function potential"""
    def f(r):
        dr = r - r0
        dr2 = dr.dot(dr)
        if dr2<1e-4: return v0
        else: return v0*0.0
    return Potential(f) # return potential



def edge_potential(g):
    """Return potential for the edge sites"""
    cs = g.get_connections() # get the connections
    nn = np.max([len(c) for c in cs]) # maximum number of connections
    v = [len(c)<nn for c in cs] # check if the atom is an edge 
    fout = 0 # output function
    from .neighbor import first_at_position
    for i in first_at_position(g.r): # loop over positions, once each
        if v[i]: fout = fout + delta(g.r[i],v0=1.0)
    return Potential(fout) # return the potential



def stacking_potential(g,**kwargs):
    """Potential that follows the stacking of the geometry g, between -0.5
    and 0.5: at each site the sum over the sites around it in the plane,
    with the height counted ten times less in the square of the distance.
    At any other point it is the value of the closest site.

    It has the period of the lattice of g. As any function of the position
    it is tied to the origin of g, and g.get_supercell(n) puts the origin at
    the center of its own sites: for an even n the pattern falls half a cell
    away from the crystal, so there take stacking_potential of the
    supercell"""
    from .crystalfield import cf_potential,normalized_profile
    v = cf_potential(g,vc=2.0,mode="stacking",**kwargs)
    v = normalized_profile(v) # between 0 and 1
    if v is None: v = np.zeros(len(g.r)) # the same stacking everywhere
    else: v = v - 0.5 # between -0.5 and 0.5
    from .geometry import array2function
    fv = array2function(g,v)
    return Potential(fv) # return the potential





def _reduced_cell(g):
    """The 2d geometry g with a2 replaced by the vector a2 + n a1 of the same
    lattice closest to 90 degrees from a1, and by the one at 120 and not at 60
    degrees when both are as close"""
    g = g.copy()
    g.a2 = g.a2 - np.floor(g.a2.dot(g.a1)/g.a1.dot(g.a1) + 0.5 + 1e-6)*g.a1
    return g


def commensurate_vortex_harmonic(g):
    """Return a skyrmion potential
    commensurate with the lattice.
    It works on triangular and square lattices, and any cell whose period
    the texture does not have is refused
    """
    from . import geometry
    refused = ("the commensurate vortex harmonic is only implemented for "
               "square and triangular-like 2d lattices")
    if g.dimensionality!=2: raise NotImplementedError(refused)
    g = _reduced_cell(g) # 120 degrees, as in the triangular lattice below
    (a1,a2) = (g.a1,g.a2)
    (n1,n2) = (np.sqrt(a1.dot(a1)),np.sqrt(a2.dot(a2)))
    if abs(a1.dot(a2)/(n1*n2) + 0.5)<0.01: g0 = geometry.triangular_lattice()
    else: g0 = geometry.square_lattice()
    da = n1/2 # length of the vector
    r2f = lambda r: np.array([r.dot(a1)/n1,r.dot(a2)/n2,0.])/da
    for a in (a1,a2): # the harmonics have period one in each coordinate
        if np.max(np.abs(r2f(a) - np.round(r2f(a))))>1e-6:
            raise NotImplementedError(refused+", and this cell has |a1|="
                    +str(round(np.linalg.norm(g.a1),6))+", |a2|="
                    +str(round(np.linalg.norm(g.a2),6))+" and a1.a2="
                    +str(round(g.a1.dot(g.a2),6)))
    h0 = g0.get_hamiltonian()
    h0.add_rashba(1.0) # add Rashba SOC
    hk = h0.get_hk_gen() # generator
    def fun(r):
        m = hk(r2f(r)) # evaluate Hamiltonian
        mx,my = m[0,1].real,-m[0,1].imag
        return np.array([mx,my,0.])
    return Potential(fun)


def commensurate_skyrmion_harmonic(g):
    """Create a skyrmion commensurate with a triangular lattice.
    The in-plane component is the vortex texture rescaled into the unit
    disc, and the z component is chosen so the resulting vector has unit
    length whenever the C6 potential fz(r) reaches +-1 (and shrinks
    smoothly to the in-plane vector elsewhere).

    Other lattices are refused, since this construction gives no single
    skyrmion there. With the C4 potential of a square lattice the texture
    vanishes at the middle of the edges of a 6x6 cell, so its number is not
    defined, and it covers the sphere three times over a 5x5 cell.

    The z component is rescaled by its extremes on the sites, so the texture
    covers the sphere once per cell only when the cell has enough sites to
    resolve it. On coarse cells, as the 2x2 triangular or the 4x4 honeycomb
    supercell, the number is another one"""
    from .geometry import reciprocal_vectors
    fv = commensurate_vortex_harmonic(g) # get the vortex part
    g = _reduced_cell(g) # its b1 is a shortest reciprocal vector
    if not _cn_is_periodic(g,6,reciprocal_vectors(g)[0]):
        raise NotImplementedError("the commensurate harmonic skyrmion is only "
                "implemented for triangular-like 2d lattices, with |a1|=|a2| "
                "at 60 or 120 degrees up to a multiple of a1 in a2, and this "
                "one has |a1|="
                +str(round(np.linalg.norm(g.a1),6))+", |a2|="
                +str(round(np.linalg.norm(g.a2),6))+" and a1.a2="
                +str(round(g.a1.dot(g.a2),6)))
    vs = [fv(ri) for ri in g.r] # magnetizations
    vmax = np.max([vi.dot(vi) for vi in vs]) # maximum in-plane magnitude^2
    if vmax<1e-16: # the vortex is of order one, this is rounding
        raise ValueError("the commensurate harmonic skyrmion is not defined "
                "on this cell: its vortex vanishes on every site, with "
                +str(len(g.r))+" sites, a1="+str(np.round(g.a1,4).tolist())
                +" and a2="+str(np.round(g.a2,4).tolist())+". Use another "
                "supercell")
    fz = commensurate_potential(g,minmax=[-1.,1.],n=6,k=1) # z component
    def fun(r):
        m = fv(r)/np.sqrt(vmax) # xy component, rescaled into the unit disc
        m2 = min(m.dot(m),1.0) # guard against points outside the sampled set
        mz = fz(r)*np.sqrt(1.-m2) # z component
        return np.array([m[0],m[1],mz])
    return Potential(fun)



def _vectors_within(A,d):
    """The vectors of the lattice of the rows of A not longer than d, as an
    array (N,3), the zero one included"""
    if len(A)==0: return np.zeros((1,3))
    # R = n.A has n_i = R.b_i, so |n_i| <= d |b_i|
    ns = np.floor(d*np.linalg.norm(np.linalg.pinv(A),axis=0) + 1e-6)
    ns = np.meshgrid(*[np.arange(-n,n+1) for n in ns],indexing="ij")
    Rs = np.array([n.ravel() for n in ns]).T@A
    return Rs[np.linalg.norm(Rs,axis=1)<=d*(1.+1e-8)]


def commensurate_skyrmion(g,r0=None):
    """Return a commensurate skyrmion, one per unit cell and periodic with the
    lattice. r0 is its center, the average position of the sites if it is not
    given. It is a texture of the xy plane, the same at every height, so in 3d
    it is a skyrmion tube along z.

    Its radius is R = min(|a1|/4, d/3), with d the shortest lattice vector of
    the plane, and the texture ends at 1.5 R. So the skyrmions of two cells do
    not overlap, and the radius is continuous in the shape of the cell"""
    A = np.array([g.a1,g.a2][:g.dimensionality],dtype=float).reshape(-1,3)
    B = np.linalg.pinv(A) if len(A)>0 else np.zeros((3,0))
    da = np.sqrt(g.a1.dot(g.a1)) # average radius
    flat = np.all(np.abs(A[:,2])<1e-6*da) # the plane of the texture is xy
    if g.dimensionality==3: # the tube has the period of a3
        dr = np.array([g.a3[0],g.a3[1],0.]) # shift of the next layer of cells
        flat = flat and np.max(np.abs(dr - np.round(dr@B)@A))<1e-6*da
    if not flat:
        raise NotImplementedError("the commensurate skyrmion is a texture of "
                "the xy plane, uniform along z, and it has not the period of "
                "this cell: it needs a1 and a2 in the xy plane, and a3 along "
                "z in 3d. This cell has "+", ".join("a"+str(i+1)+"="
                +str(np.round(a,4).tolist()) for (i,a) in
                enumerate([g.a1,g.a2,g.a3][:g.dimensionality])))
    if r0 is not None: rc = np.array(r0,dtype=float)
    else: rc = np.mean(g.r,axis=0) # average position
    ds = np.linalg.norm(_vectors_within(A,da),axis=1)
    R = min([da/4.]+[d/3. for d in ds if d>1e-6*da]) # radius of the skyrmion
    # after the rounding to a cell, the closest center is within this range
    reach = np.sum(np.linalg.norm(A,axis=1))/2. + 1.5*R
    centers = _vectors_within(A,reach)
    def fun(r):
        r = np.array(r,dtype=float) - rc # position with respect to the center
        r[2] = 0. # the texture is the same at every height
        r = r - np.round(r@B)@A # to a cell next to the center
        r = r - centers[np.argmin(np.sum((r-centers)**2,axis=1))]
        r = r/R # normalize to the radious of the skyrmion
        dr = np.sqrt(r.dot(r)) # distance to center
        # the margin puts all the sites at the distance R on the same side
        if dr<1.+1e-8:
            mz = np.sqrt(max(1. - dr**2,0.)) # z component
            return r + np.array([0.,0.,mz])
        if dr<1.5:
            mxy = r/dr*(1.5-dr)
            mz = np.sqrt(1. - mxy.dot(mxy)) # z component
            return mxy + np.array([0.,0.,-mz])
        else:
            return np.array([0.,0.,-1.])
    return Potential(fun)



def circle(r0,v=0.,R=1.1,g=None,**kwargs):
    """Create the potential for a circle"""
    def f(r):
        dr = r-r0
        if dr.dot(dr)<R**2: return v
        else: return 0.
    out = Potential(f) # return the potential
    if g is None: return out
    else: return periodic_replicate(out,g,**kwargs)



def periodic_replicate(P,g,n=3):
    """Enforce a potential to have the periodicity
    in space of the lattice"""
    dl = g.neighbor_directions(n) # list with neighboring cells to take
    def fout(r):
        o = 0.
        for d in dl:
            ri = r + g.a1*d[0] + g.a2*d[1] + g.a3*d[2]
            o = o + P(ri) # add contribution
        return o
    return Potential(fout)




