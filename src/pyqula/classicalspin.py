

# TODO
# - twisted boundary conditions (only Gamma now)

import numpy as np
from . import neighbor
from . import keywords
from scipy.sparse import csr_matrix,csc_matrix,coo_matrix

import jax
from . import gpu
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
    self.pairs = np.concatenate([self.pairs,pairs])
    jmat = np.zeros((3,3))
    jmat[0,0] = Jm[0]
    jmat[1,1] = Jm[1]
    jmat[2,2] = Jm[2]
    # one 3x3 tensor per pair, also when no pair is in range
    jout = np.array([j.real*jmat for j in m.data]).reshape((-1,3,3))
    self.j = np.concatenate([self.j,jout])
  def add_field(self,v):
    """Add magnetic field"""
    self.b += np.array([v for i in range(self.nspin)])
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
  def minimize_energy(self,theta0=None,phi0=None,tries=10,calle=None,
          verbose=True):
    """Minimize the energy of the spin model. verbose=False does not print
    the minimum energy found"""
    silent = not verbose
    thetas = [None for i in range(tries)]
    phis = [None for i in range(tries)]
    es = [None for i in range(tries)]
    for i in range(tries): # loop over tries
        theta,phi = minimize_energy(self,theta0=theta0,phi0=phi0,calle=calle)
        self.theta = theta.copy()
        self.phi = phi.copy()
        e = self.energy() # calculate energy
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
    sites of the cell. cutoff=None calls fun on every pair of sites;
    a number calls it only on the pairs at most that far apart"""
    pairs,js = add_tensor(self,fun,cutoff=cutoff)
    self.pairs = np.concatenate([self.pairs,pairs])
    self.j = np.concatenate([self.j,js])
  def add_tensor_2d(self,fun,ncells=1,vspiral=[0.,0.],cutoff=None):
    """Add the tensor interaction fun(r1,r2) between the sites of the
    cell and those of its periodic images up to ncells away, with the
    spiral rotation vspiral; cutoff as in add_tensor"""
    pairs,js = add_tensor_2d(self,fun,ncells=ncells,vspiral=vspiral,
            cutoff=cutoff)
    self.pairs = np.concatenate([self.pairs,pairs])
    self.j = np.concatenate([self.j,js])
  def get_jacobian(self):
    """Return a function that calculated the Jacobian"""
#    return None
    return get_jacobian(self.b,self.j,self.pairs)
  def load_magnetism(self,name="MAGNETISM.OUT"):
    """Read the magnetization back from the file write() produced.

    write_magnetization lays the file out as x,y,z,mx,my,mz -- six columns,
    three of position. This used to default to a filename nothing writes
    ("MAGNETIZATION.OUT") and then read columns 1,2,3 (y,z,mx) as if they
    were the moment, so the documented write()/load_magnetism() round trip
    could not work."""
    m = np.genfromtxt(name).transpose()
    (mx,my,mz) = m[3],m[4],m[5]
    r = np.sqrt(mx**2+my**2) # in-plane radius
    self.theta = np.arctan2(r,mz) # theta angle
    self.phi = np.arctan2(my,mx) # phi angle
  def regroup(self):
    """Regroups the terms in the Hamiltonian"""
#    print(len(self.pairs))
    self.pairs,self.j = regroup(self.pairs,self.j) 
#    print(len(self.pairs))
  def update_magnetization(self):
    """Update the magnetization"""
    mx = np.sin(self.theta)*np.cos(self.phi)
    my = np.sin(self.theta)*np.sin(self.phi)
    mz = np.cos(self.theta)
    self.magnetization = np.array([mx,my,mz]).transpose()
#def add_heisenberg(r):
#  """Return pairs and js for a Heisenberg interaction"""
#  pairs = neighbor.find_first_neighbor(r,r)
#  js = np.array([iden for p in pairs]) # array
#  return (pairs,js) # return pairs 


def energy(thetas,phis,bs,js,indsjs):
  """Calculate the energy"""
  eout = energy_jax(np.concatenate([thetas,phis]),bs,
                    np.array(js),np.array(indsjs))
  return eout


import jax.numpy as jnp

def energy_jax_master(thetaphi,bs,js,indsjs):
   n = len(bs) # number of sites
   thetas = thetaphi[0:n] # first half are the thetas
   phis = thetaphi[n:2*n] # second half are the phis
   mx = jnp.sin(thetas)*jnp.cos(phis) # Mx
   my = jnp.sin(thetas)*jnp.sin(phis) # My
   mz = jnp.cos(thetas) # Mz
   ms = jnp.zeros(shape=(len(mx),3)) # total magnetization
   # set the three componetns in the array
   ms = ms.at[:,0].set(mx[:])
   ms = ms.at[:,1].set(my[:])
   ms = ms.at[:,2].set(mz[:])
   eout = 0.0 # total energy
   eout += jnp.sum(mx*bs[:,0]) # Zeeman energy Mx
   eout += jnp.sum(my*bs[:,1]) # Zeeman energy My
   eout += jnp.sum(mz*bs[:,2]) # Zeeman energy Mz
   ni = len(indsjs) # number of interactions
   ii = indsjs[:,0] # indexes of the Si
   jj = indsjs[:,1] # indexes of the Sj
   for i in range(3): # loop over components of exchange tensor
       for j in range(3): # loop over components of exchange tensor
           eout = eout + jnp.sum(ms[ii,i]*ms[jj,j]*js[0:ni,i,j]) # add
   return eout # return total energy

from jax import jit
from jax import grad

# these run wherever pyqula.gpu points jax: the CPU by default, and
# measured to gain nothing on a consumer GPU (the minimizer calls them from
# the host once per step on a small problem, so transfers dominate), but
# the switch is the user's to make
energy_jax = jit(energy_jax_master) # jit jax function for energy
jacobian_jax = jit(grad(energy_jax_master,argnums=0)) # jit jax gradient



def get_jacobian(bs,js,indsjs):
  """Return the Jacobian"""
  indsjs = np.array(indsjs)
  js = np.array(js)
  def jacobian(thetaphi):
    return jacobian_jax(thetaphi,bs,js,indsjs)
  return jacobian


def minimize_energy(sm,theta0=None,phi0=None,tol=1e-5,calle=None):
  """Return the minimum energy and gound state theta/phi"""
  if theta0 is None: theta0 = np.random.random(sm.nspin)*np.pi
  if phi0 is None: phi0 = np.random.random(sm.nspin)*np.pi*2
  from scipy.optimize import minimize
  thetaphi0 = np.concatenate([theta0,phi0]) # initial guess
  if calle is None: # no added function to the total energy
    def fun(thetaphi): # function to optimize
      sm.theta = thetaphi[0:sm.nspin]
      sm.phi = thetaphi[sm.nspin:sm.nspin*2]
      return sm.energy() # return energy
    result = minimize(fun,thetaphi0,tol=tol,jac=sm.get_jacobian())
  else: # a function is provided that corrects the energy
    def fun2(thetaphi): # function yielding the energy
      sm.theta = thetaphi[0:sm.nspin]
      sm.phi = thetaphi[sm.nspin:sm.nspin*2]
      sm.update_magnetization() # update the magnetization
      return sm.energy() + calle(sm) # return total energy
    result = minimize(fun2,thetaphi0,tol=tol,method="Powell") # minimize this function
  theta = result.x[0:sm.nspin]
  phi = result.x[sm.nspin:sm.nspin*2]
  return theta,phi

def get_magnetization(self):
  theta = self.theta
  phi = self.phi
  mx = np.sin(theta)*np.cos(phi)
  my = np.sin(theta)*np.sin(phi)
  mz = np.cos(theta)
  return mx,my,mz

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


def add_tensor(sm,fun,cutoff=None):
  """Pairs and 3x3 tensors of the interaction fun(r1,r2) between the sites
  of the cell, keeping the pairs where fun is not zero. cutoff=None calls
  fun on every pair of sites, a number only on the pairs at most cutoff
  apart"""
  pairs = []
  js = []
  r = sm.geometry.r
  for (i1,i2) in pairs_in_range(r,r,cutoff):
      m = fun(r[i1],r[i2]) # call the function
      if np.max(np.abs(m))>0.00001: # if non zero
        pairs.append((i1,i2)) # store
        js.append(m) # store matrix
  return np.array(pairs),np.array(js)


def rotatez(angle):
  """In-plane rotation"""
  m = np.zeros((3,3)) # real zero matrix, the tensors of the model are real
  cp = np.cos(angle*np.pi)
  sp = np.sin(angle*np.pi)
  m[0,0] = cp
  m[1,1] = cp
  m[0,1] = sp
  m[1,0] = -sp
  m[2,2] = 1.0
  return m # return matrix





def add_tensor_2d(sm,fun,ncells=4,vspiral=[0.,0.],cutoff=None):
    """Pairs and 3x3 tensors of the interaction fun(r1,r2) between the sites
    of a two-dimensional cell and those of its images up to ncells cells
    away along each lattice vector, each tensor rotated by the spiral
    vspiral of its image. cutoff=None calls fun on every pair of sites of
    every image, a number only on the pairs at most cutoff apart"""
    pairs = []
    js = []
    r = sm.geometry.r
    for ia in range(-ncells,ncells+1): # loop over cells
      for ja in range(-ncells,ncells+1): # loop over cells
        r2s = r + ia*sm.geometry.a1 + ja*sm.geometry.a2 # the image
        for (i1,i2) in pairs_in_range(r,r2s,cutoff):
            r1 = r[i1]
            r2 = r2s[i2]
            m = fun(r1,r2) # call the function
            if np.max(np.abs(m))>0.00001: # if non zero
              angle = vspiral[0]*ia + vspiral[1]*ja
              R = rotatez(angle)
              pairs.append((i1,i2)) # store
              js.append(m@R) # store matrix
    return np.array(pairs),np.array(js)
  







def generating_functions(name="Heisenberg",J=1.0,v=np.array([0.,0.,1.]),
       fdiff = lambda x,y: x-y,fc=None,fr=None):
  """Return fucntion that return matrices for spin itneractions"""
  if fc is None: # if no function provided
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
      return (m*J)@fr(r1,r2)/dr**3 # distance dependent coupling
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
      return (m*J)@fr(r1,r2)/dr**3 # distance dependent coupling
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
      if np.abs(fc(dr2))<0.00000001: return zero
      if callable(v): return J*fc(dr2)*np.diag(v(dr)) # return matrix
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
      if 0.9<dr<1.1: 
        m = np.zeros((3,3)) # intialize the matrix
        if callable(v): rm = np.cross(dr1,v(dr1)) # intermediate ion
        else: rm = np.cross(dr1,v) # intermediate ion
        rm = rm/np.sqrt(rm.dot(rm)) # unitary vector
        for i in range(3):
          for j in range(3): 
            for k in range(3): 
              m[i,j] += eps[i,j,k]*rm[k]
        return (m*J)@fr(r1,r2) # return identity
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
        dictj[ip] = j # store this j
    outp = list(dictj.keys()) # dicts preserve insertion order
    outj = [dictj[p] for p in outp] # get all
    return np.array(outp),np.array(outj)


