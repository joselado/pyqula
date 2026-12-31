

# TODO
# - twisted boundary conditions (only Gamma now)

import numpy as np
from . import neighbor
from . import keywords
from scipy.sparse import csr_matrix,csc_matrix,coo_matrix

from . import gpu # before jax, see pyqula/gpu.py
import jax
gpu.apply() # follow the package-wide CPU/GPU switch, see pyqula/gpu.py

zero = np.array(np.zeros((3,3)))  # real matrix
iden = np.array(np.identity(3))  # real matrix
zzm = zero.copy() ; zzm[2,2] = 1.0 # matrix for ZZ interaction


class SpinModel(): # class for a spin Hamiltonian
  def __init__(self,g): # geometry
    self.geometry = g # store geometry
    self.nspin = len(g.r) # number of sites
    self.theta = np.zeros(len(g.r)) # theta angles
    self.phi = np.zeros(len(g.r)) # phi angles
    self.b = np.zeros((len(g.r),3)) # magnetic field
    self.j = np.array([zero]) # empty list
    self.pairs = np.array([[0,0]]) # empty list
    self.vspiral = None # spiral of the coupled images, None if none is
  def _add_couplings(self,pairs,js,vspiral=None):
    """Store the exchange tensors js of the pairs of sites pairs. vspiral is
    the spiral of the images they couple, [0.,0.] if the cell repeats with
    parallel spins, and None for tensors inside the cell"""
    if vspiral is None: vspiral = self.vspiral
    else: vspiral = [float(v) for v in vspiral]
    if self.vspiral is not None and not same_spiral(vspiral,self.vspiral):
        raise ValueError("the spins of the images follow one spiral, and "
            "this model has couplings between cells with vspiral="
            +str(self.vspiral)+" and with vspiral="+str(vspiral)
            +". Add all of them with add_tensor_2d and the same vspiral "
            "(add_heisenberg takes parallel images)")
    js = np.concatenate([self.j,js])
    require_spiral_symmetry(vspiral,js,self.b)
    self.pairs = np.concatenate([self.pairs,pairs])
    self.j = js
    self.vspiral = vspiral
  def add_heisenberg(self,Jij=None,Jm=[1.,1.,1.],rcut=None):
    """Add the exchange Jij S_i.S_j, with Jij a list of couplings to the
    first, second, ... neighbors, which reaches its last shell, or a
    function Jij(r1,r2) or a HoppingGenerator taken on every pair up to the
    distance rcut and on none beyond (None: every pair of a finite system,
    5.0 for a periodic one), a site with its own periodic images included
    but not a site with itself, and Jm the diagonal of the exchange
    tensor. An rcut given with a list raises"""
    from .specialhopping import folded_interaction
    m = folded_interaction(self.geometry,Jij,rcut=rcut) # k=0 couplings
#    (pairs,js) = add_heisenberg(self.geometry.r)
    pairs = np.array([m.row,m.col]).transpose() # convert to array
    jmat = np.zeros((3,3))
    jmat[0,0] = Jm[0]
    jmat[1,1] = Jm[1]
    jmat[2,2] = Jm[2]
    # one 3x3 tensor per pair, also when no pair is in range
    jout = np.array([j.real*jmat for j in m.data]).reshape((-1,3,3))
    periodic = self.geometry.dimensionality>0 # the images are coupled
    self._add_couplings(pairs,jout,vspiral=[0.,0.] if periodic else None)
  def add_field(self,v):
    """Add the magnetic field term v.S_i, with v one 3-vector for every site
    or one per site, of shape (nspin,3). Several calls add up"""
    v = np.array(v)
    if v.shape!=(3,) and v.shape!=self.b.shape:
        raise ValueError("the field must be a 3-vector or one 3-vector per "
            "site, shape "+str(self.b.shape)+", got shape "+str(v.shape))
    b = self.b + v
    require_spiral_symmetry(self.vspiral,self.j,b)
    self.b = b
  def get_energy(self,**kwargs): 
      return self.energy(**kwargs)
  def energy(self,**kwargs):
    """ Calculate the energy"""
    eout = energy(self.theta,self.phi,self.b,self.j,self.pairs)
    return float(eout) # a number, not a zero-dimensional jax array
  def get_local_energy(self):
      from .classicalspintk.localenergy import get_local_energy
      return get_local_energy(self)
  def copy(self):
      from copy import deepcopy
      return deepcopy(self)
  def get_magnetization(self):
      return get_magnetization(self)
  @keywords.renamed_keywords(silent=keywords.silent_alias)
  def minimize_energy(self,theta0=None,phi0=None,tries=None,calle=None,
          verbose=True):
    """Minimize the energy of the spin model from tries starting points and
    keep the one of lowest energy, with calle(self) added to it if given.
    tries=None is one start when both angles are given, since every start
    is then the same, and otherwise 30, or 10 with calle, whose minimization
    has no gradient and is slower. verbose=False does not print the minimum
    energy found"""
    if tries is None:
        if theta0 is not None and phi0 is not None: tries = 1
        else: tries = 30 if calle is None else 10
    silent = not verbose
    thetas = [None for i in range(tries)]
    phis = [None for i in range(tries)]
    es = [None for i in range(tries)]
    for i in range(tries): # loop over tries
        theta,phi = minimize_energy(self,theta0=theta0,phi0=phi0,calle=calle)
        self.theta = theta.copy()
        self.phi = phi.copy()
        self.update_magnetization() # calle can read the magnetization
        e = self.energy() # calculate energy
        if calle is not None: e = e + calle(self) # the total
        thetas[i] = theta.copy()
        phis[i] = phi.copy()
        es[i] = e
    imin = es.index(min(es)) # minimum
    if not silent:
        print("Minimum energy",es[imin])
        print("Minimum energy per spin",es[imin]/len(self.phi))
    self.theta = thetas[imin].copy()
    self.phi = phis[imin].copy()
    self.update_magnetization()
    return self.theta,self.phi
  def write(self,label=""):
    """Write in file"""
    self.geometry.write() # write the geometry
    write_magnetization(self) # write magnetization
  def add_tensor(self,fun,cutoff=None):
    """Add the tensor interaction fun(r1,r2), a 3x3 matrix, between the
    sites of the cell, a site not with itself. cutoff=None calls fun on
    every pair of sites; a number calls it only on the pairs at most that
    far apart"""
    pairs,js = add_tensor(self,fun,cutoff=cutoff)
    self._add_couplings(pairs,js)
  def add_tensor_2d(self,fun,ncells=1,vspiral=[0.,0.],cutoff=None):
    """Add the tensor interaction fun(r1,r2) between the sites of the
    cell and those of its periodic images up to ncells away, a site with
    its own images included but not with itself. vspiral=(v0,v1) is a
    spiral: the spins of the image ia*a1+ja*a2 are those of the cell turned
    counterclockwise around z by pi*(v0*ia+v1*ja), so the same spiral is
    qspiral=[-v0/2,-v1/2,0.] in Hamiltonian.generate_spin_spiral, which
    turns clockwise. It needs tensors and fields that do not change under
    the rotations by pi*v0 and pi*v1; cutoff as in add_tensor"""
    pairs,js = add_tensor_2d(self,fun,ncells=ncells,vspiral=vspiral,
            cutoff=cutoff)
    self._add_couplings(pairs,js,vspiral=vspiral)
  def load_magnetism(self,name="MAGNETISM.OUT"):
    """Read the magnetization back from the file write() produced, with
    the six columns x,y,z,mx,my,mz"""
    m = np.atleast_2d(np.genfromtxt(name)).transpose() # also with one site
    (mx,my,mz) = m[3],m[4],m[5]
    self.theta,self.phi = get_angles(mx,my,mz)
    self.update_magnetization()
  def regroup(self):
    """Regroups the terms in the Hamiltonian"""
#    print(len(self.pairs))
    self.pairs,self.j = regroup(self.pairs,self.j) 
#    print(len(self.pairs))
  def update_magnetization(self):
    """Update the magnetization"""
    self.magnetization = np.array(self.get_magnetization()).transpose()
#def add_heisenberg(r):
#  """Return pairs and js for a Heisenberg interaction"""
#  pairs = neighbor.find_first_neighbor(r,r)
#  js = np.array([iden for p in pairs]) # array
#  return (pairs,js) # return pairs 


def energy(thetas,phis,bs,js,indsjs):
  """Calculate the energy"""
  ms = np.array(get_components(thetas,phis)).transpose() # (nsites,3)
  return energy_jax(ms,bs,np.array(js),np.array(indsjs))


import jax.numpy as jnp

def energy_jax_master(ms,bs,js,indsjs):
   """Energy of the spins ms, of shape (nsites,3), in the fields bs and with
   the exchange tensors js between the pairs of sites indsjs"""
   ni = len(indsjs) # number of interactions
   mi = ms[indsjs[:,0]] # the Si of every pair
   mj = ms[indsjs[:,1]] # the Sj of every pair
   # Zeeman energy plus exchange energy
   return jnp.sum(ms*bs) + jnp.einsum("pa,pab,pb->",mi,js[0:ni],mj)


def energy_unnormalized(x,bs,js,indsjs,scale):
   """Energy of the spins m_i = x_i/|x_i|, with x the 3*nsites components
   in one array, plus scale*sum_i (|x_i|^2-1)^2. It is smooth in every
   direction of every spin, whereas in the angles the derivative with
   respect to phi vanishes at the poles. The energy depends only on the
   directions and the added term only on the lengths, so it moves no
   minimum. It keeps |x_i| at 1, since the gradient of the energy falls as
   1/|x_i| and would vanish for a long x_i with a torque on the spin"""
   xs = x.reshape((-1,3))
   x2 = jnp.sum(xs**2,axis=1,keepdims=True) # squared lengths
   e = energy_jax_master(xs/jnp.sqrt(x2),bs,js,indsjs)
   return e + scale*jnp.sum((x2-1.)**2)

from jax import jit
from jax import value_and_grad

# these run wherever pyqula.gpu points jax: the CPU by default, and
# measured to gain nothing on a consumer GPU (the minimizer calls them from
# the host once per step on a small problem, so transfers dominate), but
# the switch is the user's to make
energy_jax = jit(energy_jax_master) # jit jax function for energy
energy_and_gradient_jax = jit(value_and_grad(energy_unnormalized,argnums=0))


def minimize_energy(sm,theta0=None,phi0=None,tol=None,calle=None):
  """Return the angles theta,phi of the local minimum of the energy reached
  from theta0,phi0 (None: random angles). The energy of the model alone is
  minimized with its gradient over the Cartesian components of the spins,
  until no component of the gradient exceeds tol (None: 1e-7) times the
  largest coupling or field of the model, or until the energy cannot go
  down any more within its rounding. A given start without torque on the
  spins, as a collinear state, can be a maximum or a saddle point, so the
  minimization from given angles is repeated from its result with the spins
  slightly tilted, and the second one is kept if its energy is lower.
  calle(sm) is a function added to the energy, and then the angles are
  optimized without a gradient, with tol the relative tolerance (None:
  1e-5)"""
  given = theta0 is not None or phi0 is not None # not a random start
  if theta0 is None: theta0 = np.random.random(sm.nspin)*np.pi
  if phi0 is None: phi0 = np.random.random(sm.nspin)*np.pi*2
  from scipy.optimize import minimize
  if calle is None: # no added function to the total energy
    x0 = np.array(get_components(theta0,phi0)).transpose().reshape(-1)
    bs,js = np.array(sm.b),np.array(sm.j)
    scale = max(np.max(np.abs(bs)),np.max(np.abs(js))) # energy scale
    args = (bs,js,np.array(sm.pairs),scale)
    def fun(x): # energy and its gradient
      e,g = energy_and_gradient_jax(x,*args)
      return float(e),np.array(g)
    # ftol is below the rounding of the energy, so the run ends at gtol or
    # when the energy cannot go down any more within its rounding
    gtol = scale*(1e-7 if tol is None else tol)
    def descend(x): # local minimization from x
      return minimize(fun,x,jac=True,method="L-BFGS-B",
              options={"gtol":gtol,"ftol":1e-16})
    result = descend(x0)
    if given: # leave a stationary state that is not a minimum
      # a generator of its own, so the random numbers of numpy do not move
      tilt = 1e-3*np.random.default_rng(0).normal(size=x0.shape)
      tilted = descend(result.x + tilt)
      # a minimum is kept as it was found, with its zero modes not turned
      if tilted.fun<result.fun-1e-9*scale*sm.nspin: result = tilted
    return get_angles(*result.x.reshape((-1,3)).transpose())
  # a function is provided that corrects the energy
  def fun2(thetaphi): # function yielding the energy
    sm.theta = thetaphi[0:sm.nspin]
    sm.phi = thetaphi[sm.nspin:sm.nspin*2]
    sm.update_magnetization() # update the magnetization
    return sm.energy() + calle(sm) # return total energy
  result = minimize(fun2,np.concatenate([theta0,phi0]),
          tol=1e-5 if tol is None else tol,method="Powell")
  return result.x[0:sm.nspin],result.x[sm.nspin:sm.nspin*2]

def get_components(theta,phi):
  """Return the components mx,my,mz of unit vectors with angles theta,phi"""
  return np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)

def get_angles(mx,my,mz):
  """Return the angles theta, in [0,pi], and phi, in [-pi,pi], of vectors
  of any length with components mx,my,mz"""
  return np.arctan2(np.sqrt(mx**2+my**2),mz),np.arctan2(my,mx)

def get_magnetization(self):
  return get_components(self.theta,self.phi)

def write_magnetization(self):
    mx,my,mz = self.get_magnetization()
    fo = open("MAGNETISM.OUT","w")
    for i in range(len(mx)):
      fo.write(str(self.geometry.x[i])+"   ")
      fo.write(str(self.geometry.y[i])+"   ")
      fo.write(str(self.geometry.z[i])+"   ")
      fo.write(str(mx[i])+"   ")
      fo.write(str(my[i])+"   ")
      fo.write(str(mz[i])+"\n")
    fo.close()



_CUTOFF_TOL = 1e-7 # a pair sitting exactly at the cutoff is kept


def pairs_in_range(r1,r2,cutoff=None):
    """The index pairs (i1,i2) of the positions r1[i1] and r2[i2] on which
    the coupling function is called, in the order of a loop over i1 and
    then i2: every pair for cutoff=None, and otherwise those at most
    cutoff apart, found in one array operation"""
    n1,n2 = len(r1),len(r2)
    if cutoff is None:
        return [(i1,i2) for i1 in range(n1) for i2 in range(n2)]
    r1,r2 = np.asarray(r1,dtype=float),np.asarray(r2,dtype=float)
    dist = np.linalg.norm(r2[None,:,:]-r1[:,None,:],axis=2)
    return [(int(i1),int(i2)) for (i1,i2)
              in np.argwhere(dist<=cutoff+_CUTOFF_TOL)] # row-major order


def is_coupled(m):
    """Whether the tensor m of a pair is an interaction, however small, so
    that the energy is linear in the unit of the coupling. A tensor with a
    nan, as a dipolar function gives at zero distance, is not"""
    return np.max(np.abs(m))>0.


def pairs_and_tensors(pairs,js):
    """The arrays of shape (npairs,2) and (npairs,3,3) of two lists, also
    when no pair is coupled"""
    pairs = np.array(pairs,dtype=int).reshape((-1,2))
    return pairs,np.array(js).reshape((-1,3,3))


def add_tensor(sm,fun,cutoff=None):
  """Pairs and 3x3 tensors of the interaction fun(r1,r2) between the sites
  of the cell, a site not with itself, keeping the pairs where fun is not
  zero. cutoff=None calls fun on every pair of sites, a number only on the
  pairs at most cutoff apart"""
  pairs = []
  js = []
  r = sm.geometry.r
  for (i1,i2) in pairs_in_range(r,r,cutoff):
      if i1==i2: continue # not a site with itself
      m = fun(r[i1],r[i2]) # call the function
      if is_coupled(m):
        pairs.append((i1,i2)) # store
        js.append(m) # store matrix
  return pairs_and_tensors(pairs,js)


def rotatez(angle):
  """Counterclockwise rotation around z by angle, in units of pi"""
  m = np.zeros((3,3)) # real zero matrix, the tensors of the model are real
  cp = np.cos(angle*np.pi)
  sp = np.sin(angle*np.pi)
  m[0,0] = cp
  m[1,1] = cp
  m[0,1] = -sp
  m[1,0] = sp
  m[2,2] = 1.0
  return m # return matrix


def same_spiral(v1,v2,tol=1e-8):
    """Whether two vspiral turn the spins of every image by the same angle"""
    return all(np.max(np.abs(rotatez(a)-rotatez(b)))<tol
               for (a,b) in zip(v1,v2))


def require_spiral_symmetry(vspiral,js,bs,tol=1e-6):
    """Raise unless the tensors js and the fields bs are unchanged when all
    the spins turn as they do from one cell of the spiral to the next. The
    energy per cell is that of the bonds of one cell only then, since the
    bonds of the next cell join the same spins, turned"""
    if vspiral is None: return
    for v in vspiral:
        R = rotatez(v)
        for (new,old,what) in ((R.T@js@R,js,"an exchange tensor"),
                               (bs@R,bs,"a magnetic field")):
            if np.max(np.abs(new-old))>tol*np.max(np.abs(old)):
                raise ValueError("a spiral vspiral="+str(vspiral)
                    +" needs couplings that do not change when the spins "
                    "turn around z from one cell to the next, such as a "
                    "Heisenberg or ZZ exchange, a Dzyaloshinskii-Moriya "
                    "coupling with D along z or a field along z, and this "
                    "model has "+what+" that does. Use a supercell with the "
                    "turning spins")


def add_tensor_2d(sm,fun,ncells=4,vspiral=[0.,0.],cutoff=None):
    """Pairs and 3x3 tensors of the interaction fun(r1,r2) between the sites
    of a two-dimensional cell and those of its images up to ncells cells
    away along each lattice vector, a site with its own images included but
    not with itself. The spins of the image (ia,ja) are those of the cell
    turned counterclockwise around z by pi*(vspiral[0]*ia+vspiral[1]*ja),
    and the rotation is taken into the tensor. cutoff=None calls fun on
    every pair of sites of every image, a number only on the pairs at most
    cutoff apart"""
    pairs = []
    js = []
    r = sm.geometry.r
    for ia in range(-ncells,ncells+1): # loop over cells
      for ja in range(-ncells,ncells+1): # loop over cells
        r2s = r + ia*sm.geometry.a1 + ja*sm.geometry.a2 # the image
        for (i1,i2) in pairs_in_range(r,r2s,cutoff):
            if ia==0 and ja==0 and i1==i2: continue # not a site with itself
            r1 = r[i1]
            r2 = r2s[i2]
            m = fun(r1,r2) # call the function
            if is_coupled(m):
              angle = vspiral[0]*ia + vspiral[1]*ja
              R = rotatez(angle)
              pairs.append((i1,i2)) # store
              js.append(m@R) # store matrix
    return pairs_and_tensors(pairs,js)
  







def generating_functions(name="Heisenberg",J=1.0,v=np.array([0.,0.,1.]),
       fdiff = lambda x,y: x-y,fc=None,fr=None):
  """Return a function (r1,r2) -> 3x3 matrix of a spin interaction. fc is a
  function of the distance that multiplies the coupling; by default it is 1
  for first neighbors and 0 otherwise, except for the 1/r^3 couplings
  "Linear" and "RKKYTI", which act at every distance"""
  if fc is None: # if no function provided
    if name in ("Linear","RKKYTI"):
      def fc(d): return 1.0
    else:
      def fc(d):
        if 0.9<d<1.1: return 1.0
        else: return 0.0
  if fr is None: # if no function provided
    def fr(r1,r2): # vector dependent rotation
      return iden # identity matrix
  if name=="Heisenberg":
    def fun(r1,r2):
      dr = fdiff(r2,r1)
      dr = np.sqrt(dr.dot(dr))
      return (iden*J*fc(dr))@fr(r1,r2) # distance dependent coupling
    return fun
  elif name=="Linear":
    def fun(r1,r2):
      r12 = fdiff(r2,r1) # vector between them
      dr = np.sqrt(r12.dot(r12)) # distance
      if dr<0.1: return np.zeros((3,3))
      ur = r12/dr # unit vector
      m = np.array([[ur[i]*ur[j] for i in range(3)] for j in range(3)])
      return (m*J*fc(dr))@fr(r1,r2)/dr**3 # distance dependent coupling
    return fun
  elif name=="RKKYTI":
    """RKKY interaction in the surface of a TI, as derived in
    PRB 81 233405 (2010) """
    def fun(r1,r2):
      r12 = fdiff(r2,r1) # vector between them
      dr = np.sqrt(r12.dot(r12)) # distance
      if dr<0.1: return np.zeros((3,3)) # return 0
      ur = r12/dr # unit vector
      m = np.array([[ur[i]*ur[j] for i in range(3)] for j in range(3)])
      m = m*3/2 - np.identity(3)
      return (m*J*fc(dr))@fr(r1,r2)/dr**3 # distance dependent coupling
    return fun
  elif name=="ZZ":
    def fun(r1,r2):
      dr = fdiff(r2,r1)
      dr = np.sqrt(dr.dot(dr))
      return (zzm*J*fc(dr))@fr(r1,r2) # return identity
    return fun
  elif name=="XYZ":
    def fun(r1,r2):
      dr = fdiff(r2,r1)
      dr2 = np.sqrt(dr.dot(dr))
      if fc(dr2)==0.: return zero
      if callable(v): return (J*fc(dr2)*np.diag(v(dr)))@fr(r1,r2) # return matrix
      # fc takes the distance, dr2 -- the vector dr was passed here, so the
      # default cutoff compared an array and raised "truth value of an array
      # is ambiguous" for every non-callable v
      else: return (J*fc(dr2)*np.diag(v))@fr(r1,r2) # return matrix
    return fun
  elif name=="DM":
    eps = get_lc()
    def fun(r1,r2):
      dr1 = fdiff(r2,r1)
      dr = np.sqrt(dr1.dot(dr1))
      if dr>0.1 and fc(dr)!=0.: # not a site with itself
        m = np.zeros((3,3)) # intialize the matrix
        if callable(v): rm = np.cross(dr1,v(dr1)) # intermediate ion
        else: rm = np.cross(dr1,v) # intermediate ion
        n2 = rm.dot(rm)
        if n2<1e-16*dr**2: return zero # a bond along v has no coupling
        rm = rm/np.sqrt(n2) # unitary vector
        for i in range(3):
          for j in range(3): 
            for k in range(3): 
              m[i,j] += eps[i,j,k]*rm[k]
        return (m*J*fc(dr))@fr(r1,r2)
      else: return zero
    return fun



def generating_profiles(r,name="skyrmion",n=1.,cut=1.0):
    """Return thetas and phis"""
    rho = np.sqrt(r[:,0]**2 + r[:,1]**2) # in-plnae r
    if name=="skyrmion":
      theta = cut*rho/np.max(rho)*np.pi
      phi = n*np.arctan2(r[:,1],r[:,0])
      return theta,phi
    elif name=="spiral":
      phi = (r[:,0]/np.max(r[:,0])+1)*n*np.pi*2
      return phi*0.+np.pi/2,phi
    else:
      raise ValueError("unknown profile name; generating_profiles accepts "
              "'skyrmion' and 'spiral'")


def get_lc():
    """Return a Levi Civita"""
    e = np.zeros((3,3,3)) # start as zero
    e[0,1,2] = 1.0 
    e[0,2,1] = -1.0 
    e[1,0,2] = -1.0 
    e[1,2,0] = 1.0 
    e[2,0,1] = 1.0 
    e[2,1,0] = -1.0 
    return e





def regroup(ps,js):
    """Regroups the terms in the Hamiltonian"""
    dictj = dict() # accumulate contributions, keyed by ordered pair
    for (p,j) in zip(ps,js): # loop over inputs
      ip = (p[0],p[1])
      jp = (p[1],p[0])
      if ip in dictj: # if the pair is present
        dictj[ip] += j # add contribution
      elif jp in dictj: # if the alternative pair is present
        dictj[jp] += j.transpose() # add contribution
      else: # not present
        dictj[ip] = np.array(j) # a copy, terms are added to it
    outp = list(dictj.keys()) # dicts preserve insertion order
    outj = [dictj[p] for p in outp] # get all
    return np.array(outp),np.array(outj)


