from __future__ import print_function
import numpy as np
import numbers
import operator
from copy import deepcopy
from scipy.sparse import bmat
from scipy.sparse import csc_matrix as csc
from . import sculpt
from . import klist
from .supercell import non_orthogonal_supercell
from . import supercell as supercelltk
from . import checkclass
import scipy.linalg as lg
from .htk.g2h import get_hamiltonian
from .helptk import get_docstring

class Geometry:
    """ Class for a geometry in a system """
    # numpy defers v + g to Geometry.__radd__ instead of adding the
    # geometry to each entry of the array v
    __array_ufunc__ = None
    def __init__(self):
        self.data = dict() # empty dictionary with different data
        self.has_sublattice = False # has sublattice index
        self.sublattice_number = 2 # two sublattices
        self.has_fractional = False
        self.dimensionality = 1 # dimension of the hamiltonian
        self.x = [] # positions in x
        self.y = [] # positions in y
        self.z = [] # positions in z
        self.r = [] # full positions 
        self.celldis = 1.0 # distance to the nearest cell (for 1d)
        self.a1 = np.array([100.0,0.0,0.])  # first vector to the nearest cell
        self.a2 = np.array([0.0,100.0,0.])  # first vector to the nearest cell
        self.a3 = np.array([0.0,0.0,100.])  # first vector to the nearest cell
        self.b1 = np.array([1.0,0.0,0.])  # first vector to the nearest cell
        self.b2 = np.array([0.0,1.0,0.])  # first vector to the nearest cell
        self.b3 = np.array([0.0,0.0,1.])  # first vector to the nearest cell
        self.shift_kspace = False # shift the klist when plotting
        self.name = "None"
        self.primal_geometry = None # store the primal geometry
        self.supercell_matrix = None # integer matrix M, if built via get_supercell(M)
        self.supercell_replica = None # per-atom replica vector n in Z^3, if built via get_supercell(M)
        self.supercell_primal_index = None # per-atom primal-cell atom index, if built via get_supercell(M)
        # the same record with respect to the cells this one was built from
        # in turn, a list of (M,replica,primal index), for a supercell of a
        # supercell (supercell.compose_supercell_records)
        self.supercell_ancestor_records = None
        self.lattice_name = "" # lattice name
        self.atoms_names = [] # no name for the atoms
        self.atoms_have_names = False # atoms do not have names
        self.ncells = 2 # number of neighboring cells returned
    def neighbor_distances(self,**kwargs):
        return neighbor_distances(self,**kwargs)
    def get_neighbor_distances(self,**kwargs):
        return neighbor_distances(self,**kwargs)
    def normalize_nn_distance(self):
        """Set the NN istance equal to 1"""
        if self.dimensionality>0:
            raise ValueError("normalize_nn_distance is only implemented for 0d "
                    "geometries")
        d = self.neighbor_distances(n=1)[0]
        self.r = self.r/d
        self.r2xyz()
    def get_index(self,r,**kwargs):
        return get_index(self,r,**kwargs)
    def __add__(self,g1):
        from .geometrytk.galgebra import sum_geometries
        return sum_geometries(self,g1)
    def __sub__(self,a):
        return self + (-1)*a
    def __radd__(self,g1):
        # g1 is not a Geometry here, so it is a shift vector, which commutes,
        # or the 0 that the builtin sum() starts from
        if isinstance(g1,numbers.Number) and g1==0: return self.copy()
        return self + g1
    def get_kmesh(self,**kwargs):
        """Return the k-mesh"""
        return klist.kmesh(self.dimensionality,**kwargs)
    def get_default_kpath(self,**kwargs):
        from . import klist
        return klist.default(self,**kwargs)
    def set_finite(self,periodic=False):
      """Turn the geometry into an open cluster, the sites of its cell with
      no lattice. A geometry holds positions and no bonds, so it cannot
      close on itself: periodic=True is refused"""
      if periodic:
        raise NotImplementedError("set_finite gives an open cluster, since a "
                "geometry has no bonds to close through its boundary. For the "
                "periodic cluster build the Hamiltonian of the unit cell and "
                "call h.set_finite_system(n=n,periodic=True), with n the "
                "number of cells per direction")
      self.dimensionality = 0 # set as finite
      sculpt.drop_fractional(self) # they need lattice vectors
    def get_orthogonal(self):
        return supercelltk.target_angle_volume(self,angle=0.5)
    def closest_index(self,r):
        return sculpt.get_closest(self,n=1,r0=r)[0]
    def get_closest_position(self,r,n=1):
        r = np.array(r)
        if n==0:
          ii = self.closest_index(r)
          return self.r[ii] # return this position
        else:
          iis = sculpt.get_closest(self,n=n,r0=r)
          return [self.r[ii] for ii in iis] # return positions
    def get_supercell(self,nsuper,**kwargs):
        return get_supercell(self,nsuper,**kwargs)
    supercell = get_supercell # backwards compatibility
    def xyz2r(self):
      """Updates r atributte according to xyz, and the fractional
      coordinates with it"""
      self.r = np.array([self.x,self.y,self.z]).transpose()
      update_fractional(self)
    def r2xyz(self):
      """Updates x,y,z atributtes according to r, and the fractional
      coordinates with them"""
      r = np.array(self.r).transpose()
      self.x = r[0]
      self.y = r[1]
      self.z = r[2]
      update_fractional(self)
    @get_docstring(get_hamiltonian) # inherint docstring
    def get_hamiltonian(self,**kwargs):
        return get_hamiltonian(self,**kwargs)
    def write(self,**kwargs):
        """ Writes the geometry in file"""
        write_positions(self,**kwargs)
        write_xyz(self)
        write_lattice(self)
        write_sublattice(self)
    def get_kpath(self,*args,**kwargs):
        return klist.get_kpath(self,*args,**kwargs)
    def get_unfolded_kpath(self,*args,**kwargs):
        """k-path of the primitive cell, in this supercell's coordinates"""
        from .unfolding import get_unfolded_kpath
        return get_unfolded_kpath(self,*args,**kwargs)
    def write_positions(self,**kwargs):
        """Write the positions in a file"""
        write_positions(self,**kwargs)
    def copy(self):
        """Copy the geometry"""
        return deepcopy(self)
    def set_origin(self,r=None):
        if r is None: r = self.r[self.get_central()[0]]
        self.x = self.x - r[0]
        self.y = self.y - r[1]
        self.z = self.z - r[2]
        self.xyz2r() # update r
    def center(self):
        """ Centers the geometry in (0,0,0)"""
        self.x = self.x - np.sum(self.x)/len(self.x)
        self.y = self.y - np.sum(self.y)/len(self.y)
        self.z = self.z - np.sum(self.z)/len(self.z)
        self.xyz2r() # update r
    def get_lattice_name(self):
        if self.dimensionality==2:
            if np.abs(self.a1.dot(self.a2))<0.0001:        
              self.lattice_name = "square"
            else:
              self.lattice_name = "triangular"
    def get_k2K(self):
        from .kpointstk.mapping import get_k2K
        return get_k2K(self)
    def reciprocal2natural(self,v):
        """
        Return a natural vector in real reciprocal coordinates
        """
        return self.get_k2K_generator()(v)
    def get_fractional(self,center=False):
        """Fractional coordinates"""
        self.update_reciprocal() # update reciprocal lattice vectors
        get_fractional(self,center=center) # get fractional coordinates
    def rotate(self,angle):
      """Return the geometry rotated clockwise by angle, in degrees,
      about the z axis (positions and lattice vectors), leaving this one
      as it is. Only for geometries of dimensionality up to 2"""
      return sculpt.rotate(self,angle*np.pi/180)
    def clean(self,iterative=False):
      return sculpt.remove_unibonded(self,iterative=iterative)
    def get_diameter(self):
      """Return the maximum distance between two atoms"""
      return get_diameter(self)  
    def get_sublattice(self,**kwargs):
      """Two-color the sites, storing +1 and -1 in self.sublattice. The
      bonds to the neighboring cells fix the relative sign of parts of
      the cell that no bond inside it joins"""
      vectors = [self.a1,self.a2,self.a3][:self.dimensionality]
      self.sublattice = get_sublattice(self.r,vectors=vectors,**kwargs)
      self.has_sublattice = True
      self.sublattice_number = 2 # whatever the number before
    def shift(self,r0):
      """Move the origin to r0, in place: every position r becomes r-r0,
      so the sites move by -r0, and a site at r0 ends at the origin. A
      periodic geometry then has its positions wrapped back into the unit
      cell centered at the new origin, fractional coordinates between
      -1/2 and 1/2, so each site stays at r-r0 up to a lattice vector"""
      r0 = np.array(r0,dtype=float) # a copy, r0 can be a row of self.r
      self.x[:] -= r0[0]
      self.y[:] -= r0[1]
      self.z[:] -= r0[2]
      self.xyz2r() # update
      if self.dimensionality>0:
        self.get_fractional(center=True) # wrapped into the cell
        self.fractional2real(center=False) # the origin stays where it is
        self.get_fractional() # of the positions as they are now
    def write_function(self,fun,**kwargs):
        from .geometrytk.write import write_function
        return write_function(self,fun,**kwargs)
    def neighbor_directions(self,n=None):
      """Return directions linking to neighbors"""
      if n is None: n = self.ncells
      return neighbor_directions(self,n)
    def get_ncells(self):
        if self.dimensionality==0: return 0
        else:
            n = int(10/np.sqrt(self.a1.dot(self.a1)))
            return max([1,n])
    def write_profile(self,d,**kwargs):
        """Write a profile in a file"""
        write_profile(self,d,**kwargs)
    def replicas(self,**kwargs):
        from .geometrytk.replicas import replicas
        return replicas(self,**kwargs)
    def multireplicas(self,n):
        from .geometrytk.replicas import multireplicas
        return multireplicas(self,n)
    def bloch_phase(self,d,k):
        """Return the Bloch's phase for a specific k-vector"""
        from .geometrytk.bloch import bloch_phase
        return bloch_phase(self,d,k)
    def remove(self,i=0):
        """
        Remove one site, an index, several sites, a sequence of indices, or
        the sites where a function of the position is true. A negative index
        counts from the last site
        """
        if callable(i): return sculpt.intersec(self,lambda r: not i(r))
        n = len(self.r)
        inds = [operator.index(j) for j in (i if np.ndim(i)>0 else [i])]
        for j in inds:
            if not -n<=j<n:
                raise IndexError("cannot remove the site "+str(j)+", the "
                        "geometry has "+str(n)+" sites")
        return sculpt.remove(self,[j%n for j in inds])
    def center_in_atom(self,n0=None):
        """
        Center the geometry in an atom
        """
        if n0 is None: n0 = sculpt.get_central(self)[0] # get the index
        sculpt.shift(self,r=self.r[n0]) # shift the geometry
    def get_central(self,n=1):
        """
        Return a list of central atoms
        """
        return sculpt.get_central(self,n=n) # get the index
    def update_reciprocal(self):
        """
        Update reciprocal lattice vectors
        """
        self.b1,self.b2,self.b3 = reciprocal_vectors(self)
    def get_k2K_generator(self):
        return get_k2K_generator(self)
    def k2K(self,k): return self.get_k2K_generator()(k)
    def fractional2real(self,center=True):
      """
      Convert fractional coordinates to real coordinates. With center
      the center of mass of the sites is then put at the origin, and
      without it the positions are the fractional ones as they are
      """
      fractional2real(self,center=center)
    def real2fractional(self):
      self.get_fractional() # same function
    def add_strain(self,*args,**kwargs):
        from .geometrytk import strain
        return strain.add_strain(self,*args,**kwargs)
    def get_connections(self):
      """
      Return the connections of each site
      """
      from . import neighbor
      self.connections = neighbor.connections(self.r,self.r)
      return self.connections # return list



from .geometrytk.lattices import *
from .geometrytk.amorphous import amorphous_lattice # sites at random positions



def supercell1d(g,nsuper):
  """
  Creates a supercell of the system, nsuper copies along a1
  """
  go = deepcopy(g)
  sculpt.drop_fractional(go) # those of the unit cell
  go.x = np.concatenate([g.x+i*g.a1[0] for i in range(nsuper)])
  go.y = np.concatenate([g.y+i*g.a1[1] for i in range(nsuper)])
  go.z = np.concatenate([g.z+i*g.a1[2] for i in range(nsuper)])
  go.center() # center the unit cell
  go.celldis = np.sqrt(g.a1.dot(g.a1))*nsuper
  go.a1 = g.a1*nsuper # supercell
  go.xyz2r() # update r
  if g.has_sublattice: # if has sublattice, keep the indexes
    go.sublattice = np.concatenate([g.sublattice for i in range(nsuper)])  # store the keeped atoms
#    print(nsuper)
  go.get_fractional()
  supercelltk.record_diagonal_supercell(go,len(g.r),nsuper,1,1) # unfolding
  sculpt.keep_atoms_names(g,go,go.supercell_primal_index)
  return go






from .supercell import supercell2d
from .supercell import supercell3d




def read(input_file="POSITIONS.OUT"):
  """ Reads a geometry """
  m = np.atleast_2d(np.genfromtxt(input_file)).transpose() # one row per site
  g = Geometry() # cretae geometry
  g.dimensionality = 0
  g.x = m[0]
  g.y = m[1]
  g.z = m[2]
  g.xyz2r() # create r coordinates
  # check whether if it has sublattice
  try:
    g.sublattice = np.atleast_1d(np.genfromtxt("SUBLATTICE.OUT"))
    g.has_sublattice = True
    if len(g.sublattice) != len(g.r): raise
    # the labels of three sublattices or more are 0,1,2,...
    g.sublattice_number = max(2,int(np.max(g.sublattice))+1)
    print("Read sublattice from SUBLATTICE.OUT")
  except: g.has_sublattice = False
  try:
    dim = int(open("DIMENSIONALITY.OUT").read())
  except: dim = 0
  g.dimensionality = dim # store
  if dim>0: # if it has lattice
    lat = np.genfromtxt("LATTICE.OUT")   # read lattice
    if dim==2: # two dimensional
      g.a1 = lat[0]
      g.a2 = lat[1]
    elif dim==3: # two dimensional
      g.a1 = lat[0]
      g.a2 = lat[1]
      g.a3 = lat[2]
    elif dim==1: # two dimensional
      g.celldis = np.sqrt(lat.dot(lat)) # distance between cells
      g.a1 = lat
    g.update_reciprocal() # b1,b2,b3 of these lattice vectors
    g.has_fractional = True # when the lattice vectors allow them
    update_fractional(g)
  return g




from .ribbon import bulk2ribbon


def apilate(g,drs=[np.array([0.,0.,0.])]):
  """Stack copies of the geometry g, one for each displacement of drs"""
  go = g.copy()
  go.r = np.concatenate([g.r + np.array(dr) for dr in drs])
  go.r2xyz()
  if g.has_sublattice: # the same labels in every layer
    go.sublattice = np.concatenate([g.sublattice for dr in drs])
  sculpt.join_atoms_names(go,[g]*len(drs))
  sculpt.drop_fractional(go) # the ones of a single layer
  sculpt.drop_supercell_record(go) # also of a single layer
  return go



from .geometrytk.write import write_xyz
from .geometrytk.write import write_lattice
from .geometrytk.write import write_sublattice
from .geometrytk.write import write_positions
write_geometry = write_positions


def remove_duplicated(g):
  """ Remove duplicated atoms"""
  if not g.atoms_have_names:
      raise ValueError("remove_duplicated needs a geometry whose atoms have "
              "names")
  rs = remove_duplicated_positions(g.r)
  # the first site at each position, with its name and sublattice
  store = np.zeros(len(g.r))
  for r in rs: store[np.argmin(np.sum((g.r-r)**2,axis=1))] = 1
  return sculpt.remove_sites(g,store)


def remove_duplicated_positions(r):
  r = np.array(r) # as array
  if len(r)==0: return np.zeros((0,3))
  rs = np.empty(r.shape) # upper bound on the number of kept atoms
  nkept = 0 # number of atoms kept so far
  for ir in r: # loop over atoms
     if nkept==0: store = True # nothing stored yet
     else: # compare against every already-kept atom at once instead of
       # a per-pair python loop (this used to be O(natoms^2) with a
       # python-level distance computation on every pair)
       dr = rs[:nkept]-ir
       store = not np.any(np.sum(dr*dr,axis=1)<0.01)
     if store: # store this atom
       rs[nkept] = ir
       nkept += 1
  return rs[:nkept].copy() # return unrepeated atoms




def get_reciprocal(a1,a2,a3):
  """Return the reciprocal lattice vectors
  By definition, ai*bj = delta_ij"""
  (ux,uy,uz) = (a1,a2,a3)
#  ux = ux/np.sqrt(ux.dot(ux))
#  uy = uy/np.sqrt(uy.dot(uy))
#  uz = uz/np.sqrt(uz.dot(uz))
  a2kn = np.array([ux,uy,uz]) # matrix for the change of basis
  r2a = np.linalg.inv(np.array([ux,uy,uz]).T) # from real space to lattice vectors
  b1,b2,b3 = r2a[0,:],r2a[1,:],r2a[2,:]
  b1 = np.array(b1).reshape(3)
  b2 = np.array(b2).reshape(3)
  b3 = np.array(b3).reshape(3)
  return b1,b2,b3


def reciprocal_vectors(g):
  """The reciprocal lattice vectors of the geometry g, from its present
  lattice vectors. The ones of the periodic directions lie in the space of
  the periodic lattice vectors, b1 and b2 in the plane of a 2d lattice, also
  when a3, which is no period there, is tilted as in a film of diamond"""
  A = np.array([g.a1,g.a2,g.a3],dtype=float)
  d = g.dimensionality
  if d in (1,2): # keep of the other vectors the part normal to the lattice
    along = A[d:]@np.linalg.pinv(A[:d])@A[:d]
    if np.max(np.abs(along))>1e-10*np.max(np.abs(A)): A[d:] -= along
  return get_reciprocal(*A)


from .geometrytk.fractional import get_fractional_function
from .geometrytk.fractional import get_fractional
from .geometrytk.fractional import update_fractional
from .geometrytk.fractional import fractional2real





def get_diameter(g):
  """Get the maximum distance between atoms"""
  from scipy.spatial import distance
  r = np.array(g.r) # positions
  dis = distance.cdist(r,r) # distances
  return np.max(dis)
  


def periodic_zrotation(g,v=np.array([0.,0.])):
  """Returns a function that calculates the rotation between
  two sites, applying twisted boundary conditions"""
  if g.dimensionality != 2:
    print("WARNING, not 2d")
  a1 = g.a1 # first unit vector
  a2 = g.a2 # second unit vector
  shifts = [] # empty list
  index = [] # empty list
  for i in [-1,0,1]: # loop over closest cells
    for j in [-1,0,1]: # loop over closest cells
      shifts.append(i*a1+j*a2) # list of possible vectors
      index.append((i,j)) # list of indexes
  def rot(r1,r2):
    dr = r1-r2
    rr = [dr + v for v in shifts] # loop over shifts
    rr2 = [r.dot(r) for r in rr] # distance
    mr = np.min(rr2) # minimum distance
    (i,j) = index[rr2.index(mr)] # index of the joining
    return v[0]*i + v[1]*j # return rotation
  return rot







from .geometrytk.sublattice import get_sublattice


from .neighbor import neighbor_directions
from .neighbor import neighbor_cells


def replicate_array(g,v,nrep=1):
   """Replicate a certain array in a supercell"""
   if len(np.array(v).shape)>1: # not one dimensional
       return np.array([replicate_array(g,vi,nrep=nrep) for vi in v.T]).T
   else: 
       from .checkclass import number2array
       nrep = number2array(nrep,d=g.dimensionality) # as array
       nout = 1
       for n in nrep: nout *= n # multiply
       return np.array(v.tolist()*nout)


def map_supercell(g,nrep=1):
   """The sites on which a map of g is drawn: the cells of
   g.get_supercell(nrep), with the middle one on g itself"""
   go = g.get_supercell(nrep) # a new geometry
   go.r = positions_on_crystal(g,go)
   go.r2xyz() # update x,y,z
   return go


def positions_on_crystal(g,go):
   """The positions of the supercell go of g, moved so that they are sites
   of the crystal of g and the middle cell is g itself. get_supercell puts
   the center of its sites at the origin, away from the sites of g when
   these do not average to the origin, or when the number of cells is
   even"""
   A = np.array([g.a1,g.a2,g.a3])
   if g.dimensionality==0 or np.allclose(A,[go.a1,go.a2,go.a3]):
       return np.array(g.r) # a single cell, g itself
   n = go.supercell_replica # the cell of g of every site
   middle = (np.min(n,axis=0)+np.max(n,axis=0))//2
   r0 = g.r[go.supercell_primal_index[0]] # the first site, in g
   r0 = r0 + (n[0]-middle)@A
   return go.r + r0 - go.r[0]


def write_profile(g,d,name="PROFILE.OUT",nrep=3,normal_order=False):
  """Write a certain profile in a file"""
  if g.dimensionality == 0: nrep = 1
  if callable(d): d = np.array([d(ri) for ri in g.r]) # call
  else: d = np.array(d) # assume it is an array
  go = map_supercell(g,nrep) # the cells of g
  d = replicate_array(g,d,nrep=nrep) # replicate
  if normal_order:
      m = np.array([go.x,go.y,go.z,d]).T
      header = "x        y       z        profile"
  else:
      m = np.array([go.x,go.y,d,go.z]).T
      header = "x        y     profile      z"
  np.savetxt(name,m,fmt='%.8f',delimiter="    ",header=header) # save in file



from .indexing import get_index



def same_site(r1,r2):
    """Check if it is the same site"""
    dr = r1-r2
    dr = dr.dot(dr)
    if dr<0.0001: return 1.0
    else: return 0.0





from .geometrytk.write import write_vasp


from .neighbor import neighbor_distances


def array2function(g,v):
    """The function of the position that takes, at each point, the value of
    v, one per site, at the closest site of the crystal of g. It has the
    period of the lattice of g, and of several sites at the same distance
    it takes the first one"""
    from scipy.spatial import cKDTree
    from .specialhopping import cells_within
    r,v = np.array(g.r),np.array(v)
    A = np.array([g.a1,g.a2,g.a3][:g.dimensionality]).reshape(-1,3)
    B = np.linalg.pinv(A) if len(A)>0 else np.zeros((3,0))
    r0 = np.mean(r,axis=0)
    # the closest image of a site is, along the lattice, at most at this
    # distance, and a point is folded up to the same distance from r0
    reach = np.sum(np.linalg.norm(A,axis=1))/2.
    cells = np.array(cells_within(g,2.*reach))[:,:len(A)]
    tree = cKDTree(np.concatenate([r + n@A for n in cells]))
    def f(ri):
        x = np.array(ri) - r0
        x = r0 + x - np.round(x@B)@A # into the cell around r0
        d = tree.query(x)[0] # to the closest site
        return v[min(i%len(r) for i in tree.query_ball_point(x,d+1e-6))]
    return f # return function


from .sculpt import image2island


from .geometrytk import readgeometry 
read_xyz = readgeometry.read_xyz



def get_supercell(self,nsuper,store_primal=False):
    """Creates a supercell.

    store_primal=True keeps the geometry asked about as the primal
    geometry of the supercell, the cell an unfolding goes back to. A
    geometry that is already a supercell with its primal geometry keeps
    that one instead, so a supercell of a supercell unfolds to the first
    cell: its record is composed through both steps, with M = M2 M1."""
    from .unfolding import recorded_map
    if store_primal and getattr(self,"primal_geometry",None) is not None:
        if recorded_map(self,self.primal_geometry) is not None:
            store_primal = False # the supercell inherits that primal cell
    s = _get_supercell(self,nsuper,store_primal=store_primal)
    if self.dimensionality>0: # the record of s through the cells of self
        supercelltk.compose_supercell_records(self,s)
    return s


def _get_supercell(self,nsuper,store_primal=False):
    """Creates a supercell, see get_supercell"""
    from .checkclass import number2array
    if store_primal: # store the primal geometry, on the supercell only
        # the builders below copy the geometry they are given, primal
        # geometry included (and a builder that rotates the cell rotates
        # it too, see sculpt.rotate), so they are handed a copy that
        # carries it. It used to be set on self, so the geometry asked
        # about kept it, and every later supercell of it inherited a
        # primal geometry whether or not it asked for one
        primal = self.copy()
        self = self.copy()
        self.primal_geometry = primal
    # a copy, never an alias of self: the caller is entitled to mutate
    # the returned geometry without touching the one it asked about
    if self.dimensionality==0: return self.copy() # zero dimensional
    if np.ndim(nsuper)==2: # a matrix, 3x3 or dxd (padded there)
        return supercelltk.non_orthogonal_supercell(self,nsuper)
    if self.dimensionality==1:
        if checkclass.is_iterable(nsuper): nsuper = nsuper[0]
        if not supercelltk.is_whole(nsuper):
          raise NotImplementedError("in 1d only integer supercells are "
                  "implemented, nsuper must be a whole number; got "
                  +str(nsuper))
        return supercell1d(self,int(round(nsuper)))
    elif self.dimensionality==2:
        nsuper = number2array(nsuper,d=2) # get an array
        if not all(supercelltk.is_whole(n) for n in nsuper):
            return supercelltk.target_angle_volume(self,angle=None,
                    volume=nsuper[0]*nsuper[1])
        # a whole number given as a float, 7.0 or np.sqrt(49), is that integer
        nsuper1 = int(round(nsuper[0]))
        nsuper2 = int(round(nsuper[1]))
        return supercell2d(self,n1=nsuper1,n2=nsuper2)
    elif self.dimensionality==3:
        nsuper = number2array(nsuper,d=3)
        if not all(supercelltk.is_whole(n) for n in nsuper):
          raise NotImplementedError("in 3d only integer supercells are "
                  "implemented, nsuper must be a whole number in each "
                  "direction; got "+str(list(nsuper)))
        nsuper1 = int(round(nsuper[0]))
        nsuper2 = int(round(nsuper[1]))
        nsuper3 = int(round(nsuper[2]))
        s = supercell3d(self,n1=nsuper1,n2=nsuper2,n3=nsuper3)
    else:
        raise NotImplementedError("a supercell is only implemented for "
                "geometries of dimensionality 1, 2 and 3")
    s.center()
    s.get_fractional()
    return s








from .kpointstk.mapping import get_k2K_generator

