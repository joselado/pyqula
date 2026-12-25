import numpy as np
import scipy.linalg as lg
from . import algebra


from scipy.sparse import csc_matrix,bmat,identity,kron
from .spin import sx,sy,sz
from .check import require_spin


def rotation_matrix(m,vectors):
    """ The rotation R that takes the z axis of each site to the direction
    of its vector, so R^dagger m R has the magnetism along z. A site with
    a zero vector is not rotated. vectors has one row (x,y,z) per site"""
    vectors = np.asarray(vectors)
    if not m.shape[0]==2*len(vectors): # stop if they don't have
                                    # compatible dimensions
       raise ValueError("the matrix and the list of directions are "
               "incompatible, the matrix must have two spin components per "
               "direction")
    # pauli matrices
    n = m.shape[0]//2 # number of sites
    R = [[None for i in range(n)] for j in range(n)] # rotation matrix
    for (i,v) in zip(range(n),vectors): # loop over sites
        vv = np.sqrt(v.dot(v)) # norm of v
        if vv>1e-8: # if nonzero scale
            u = v/vv
            uxy = np.sqrt(u[0]**2 + u[1]**2) # component in xy plane
            phi = np.arctan2(u[1],u[0]) # phi axis
            theta = np.arctan2(uxy,u[2]) # angle with respect to z axis
            r1 =  phi*sz/2.0 # rotate along z
            r2 =  theta*sy/2.0 # rotate along y
            # a factor 2 is taken out due to 1/2 of S
            rot = algebra.expm(-1j*r1) @ algebra.expm(-1j*r2)
        else: # if zero vector, no rotation
            rot = np.identity(2) # just no rotation
        R[i][i] = rot  # save term
    R = algebra.bmat(R)  # convert to full sparse matrix
    return algebra.todense(R)



def align_magnetism(m,vectors):
  """ Align matrix with the magnetic moments"""
  R = rotation_matrix(m,vectors) # return the rotation matrix
  Rh = np.conjugate(R).T
  mout = Rh @ m @ R  # rotate matrix
  return algebra.todense(mout) # return dense matrix





def build_rotation_matrix(n,vector = np.array([0.,0.,1.]),angle = 0.0):
  """ Build the full n-site block-diagonal spin rotation matrix
  R = exp(i pi angle u.sigma/2), with u the unit vector along `vector`:
  R m R^dagger has its magnetization turned about u by pi*angle, clockwise
  seen from the tip of u. With u=z and angle=0.5 a field along x ends along
  -y. It is the rotation of global_spin_rotation. Split out so that a
  caller applying the *same* fixed rotation to many matrices (e.g. every
  iteration of an SCF loop) can build R once and reuse it, instead of
  recomputing the matrix exponential on every call. """
  u = np.array(vector) # rotation direction
  u = u/np.sqrt(u.dot(u)) # normalize rotation direction
  rot = (u[0]*sx + u[1]*sy + u[2]*sz)/2. # rotation
  rot = lg.expm(1j*np.pi*algebra.todense(rot)*angle) # angle in units of pi
  # same rotation at every site, so this is just a repeated block-diagonal;
  # np.kron avoids scipy.sparse.bmat, which mishandles the n=1 (single
  # site per cell) case (raises "blocks must be 2-D")
  return np.kron(np.eye(n),rot) # full rotation matrix


def global_spin_rotation(m,vector = np.array([0.,0.,1.]),angle = 0.0,
                             spiral = False,atoms = None):
  """ Rotate the spin of a matrix about vector by angle, in units of pi, see
  build_rotation_matrix. With spiral=True only one side is rotated, R m, as
  a hopping between two cells whose spin frames differ by R"""
  if atoms is not None: # per-atom rotation not implemented
    raise NotImplementedError("a rotation of a selected set of atoms is not "
            "implemented, the rotation is global")
  R = build_rotation_matrix(1,vector=vector,angle=angle) # of one site
  R = kron(identity(m.shape[0]//2),R,format="csr") # the same in every site
  if not algebra.issparse(m): R = R.toarray()
  if spiral:  # for spin spiral
    mout = R @ m  # rotate matrix
  else:  # normal global rotation
    mout = R @ m @ algebra.dagger(R)  # rotate matrix
  return mout # sparse for a sparse matrix, dense otherwise




def spiralhopping(m,ri,rj,svector = np.array([0.,0.,1.]),
        qvector=[1.,0.,0.]): 
  """ Rotates a hopping matrix to create a spin spiral, R(ri)^dagger m R(rj)
  with R(r) = exp(i pi q.r u.sigma), so that a field added afterwards turns
  from site to site as global_spin_rotation turns it, by the angle 2 q.r
      - ri and rj are the positions of the sites of the rows and of the
        columns of m, in lattice constants
      - svector is the axis of the rotation
      - qvector is the vector of the spin spiral
  """
  from scipy.sparse import csc_matrix,bmat
  iden = csc_matrix([[1.,0.],[0.,1.]]) # identity matrix
  def getR(r):
      """Return a rotation matrix"""
      n = len(r) # number of sites 
      nt = m.shape[0]//(2*n) # 2 with the Nambu doublets, whose holes turn
                             # as the electrons
      R = [[None for i in range(n)] for j in range(n)] # rotation matrix
      u = np.array(svector) # rotation direction
      u = u/np.sqrt(u.dot(u)) # normalize rotation direction
      for i in range(n): # loop over sites
         rot = u[0]*sx + u[1]*sy + u[2]*sz 
         angle = np.array(qvector).dot(np.array(r[i])) # angle of rotation
         # a factor 2 is taken out due to 1/2 of S
         # a factor 2 is added to have BZ in the interval 0,1
         ri2 = algebra.todense(algebra.expm(2.*np.pi*1j*rot*angle/2.0))
         R[i][i] = np.kron(np.eye(nt),ri2)
      return algebra.bmat(R)  # convert to full sparse matrix
  Roti = getR(ri) # get the first rotation matrix
  Rotj = getR(rj) # get the second rotation matrix
  return algebra.dagger(Roti) @ m @ Rotj # return the rotated matrix


def _require_rotatable_channels(h,vector,angle,tol=1e-10,
        what="a global spin rotation",
        instead="Rotate the Hamiltonian before the mean-field calculation "
                "instead"):
    """Raise ValueError if a global spin rotation would leave the exchange
    interaction recorded in h.Vchannels in the wrong frame.

    The channels hold J_x Sx_i Sx_j + J_y Sy_i Sy_j + J_z Sz_i Sz_j, a
    diagonal exchange tensor per bond, and the spin responses read them in
    the frame of the Hamiltonian. A rotation O of the Hamiltonian turns the
    tensor into O diag(J_x,J_y,J_z) O^T, which is the same tensor for an
    isotropic exchange, or for a rotation about the axis of a uniaxial one,
    and has Sx_i Sy_j-like cross terms otherwise, which the x/y/z channel
    form cannot hold. The first case needs nothing; the second is refused
    rather than leaving a kernel that silently belongs to the unrotated
    problem. what names the routine that rotates, and instead what to do in
    place of it."""
    ch = getattr(h,"Vchannels",None)
    if ch is None: return
    from .bsetk.interaction import V2dict
    mats = [V2dict(ch[a]) if ch.get(a,None) is not None else dict()
            for a in ("x","y","z")]
    keys = set().union(*[set(m.keys()) for m in mats])
    if len(keys)==0: return
    R = algebra.todense(build_rotation_matrix(1,vector=vector,angle=angle))
    paulis = [np.array([[0.,1.],[1.,0.]]),np.array([[0.,-1j],[1j,0.]]),
              np.array([[1.,0.],[0.,-1.]])]
    Rd = np.conj(R).T
    O = np.array([[0.5*np.trace(pa@R@pb@Rd).real for pb in paulis]
                  for pa in paulis]) # the SO(3) matrix of R
    worst,where = 0.,None
    for d in keys:
        shape = [np.shape(m[d]) for m in mats if d in m][0]
        J = np.array([np.array(m[d],dtype=np.complex128) if d in m
                      else np.zeros(shape,dtype=np.complex128)
                      for m in mats])
        Jr = np.einsum("ac,bc,cij->abij",O,O,J)
        dev = np.max(np.abs(Jr - np.einsum("ab,bij->abij",np.eye(3),J)))
        if dev>worst: worst,where = dev,d
    if worst>tol:
        raise ValueError("this Hamiltonian records an anisotropic exchange "
            "interaction in h.Vchannels (at lattice vector %s the rotation "
            "changes it by %g), and %s turns it into "
            "one with Sx_i Sy_j-like cross terms that the x/y/z channels "
            "cannot hold, so the spin responses would use the interaction "
            "of the unrotated problem. %s, or, if only the one-body "
            "Hamiltonian is needed, drop the interaction first with "
            "h.V = None and h.Vchannels = None. An isotropic exchange, or a "
            "rotation about the axis of a uniaxial one, is not "
            "affected"%(str(where),worst,what,instead))


def require_no_local_rotation_channels(h,what,tol=1e-10):
    """Raise ValueError if a local spin rotation, one frame per site, would
    leave the exchange interaction recorded in h.Vchannels in the wrong
    frame. what names the routine, as "align_magnetism".

    A global rotation keeps an isotropic exchange J S_i.S_j, but a rotation
    by a different angle on each site does not: it turns S_i.S_j into
    S_i.R_i^T R_j S_j, which is not of the x/y/z channel form for any
    exchange between different sites. An onsite interaction is rotated by
    the same R on both of its spins, so it is kept when it is isotropic, as
    the channels of a Hubbard U are. The density channel "d" does not see
    the spin and is not checked."""
    ch = getattr(h,"Vchannels",None)
    if ch is None: return
    from .bsetk.interaction import V2dict
    mats = [V2dict(ch[a]) if ch.get(a,None) is not None else dict()
            for a in ("x","y","z")]
    worst,where,kind = 0.,None,None
    for d in set().union(*[set(m.keys()) for m in mats]):
        shape = [np.shape(m[d]) for m in mats if d in m][0]
        J = np.array([algebra.todense(m[d]) if d in m else np.zeros(shape)
                      for m in mats],dtype=np.complex128) # (3,n,n)
        bond = np.abs(J) # the couplings between different sites
        if tuple(d)==(0,0,0): # every site with itself is onsite
            for i in range(shape[0]//2): bond[:,2*i:2*i+2,2*i:2*i+2] = 0.
        aniso = np.abs(J - J[0]) # the channels of an isotropic exchange agree
        for (dev,name) in ((np.max(bond),"bond"),(np.max(aniso),"onsite")):
            if dev>worst: worst,where,kind = dev,d,name
    if worst>tol:
        which = ("an exchange between different sites" if kind=="bond"
                 else "an anisotropic onsite exchange")
        raise ValueError("this Hamiltonian records %s in h.Vchannels (at "
            "lattice vector %s, of size %g), and %s rotates the spin of each "
            "site in a frame of its own, which is not a symmetry of it, "
            "even of an isotropic exchange between sites, so the spin "
            "responses would use the interaction of the unrotated problem. "
            "If only the one-body Hamiltonian is needed, drop the "
            "interaction first with h.V = None and h.Vchannels = None. An "
            "isotropic onsite interaction, as a Hubbard U, is not "
            "affected"%(which,str(where),worst,what))


def hamiltonian_spin_rotation(self,vector=np.array([0.,0.,1.]),angle=0.):
    """ Rotate the spin of every site about the axis vector by angle, which
    is in units of pi, clockwise seen from the tip of vector: with
    vector=[0,0,1] and angle=0.5 a field along x ends along -y.

    Also correct for BdG (Nambu, has_eh=True) Hamiltonians: pyqula's Nambu
    convention (sctk/reorder.py's block2nambu) groups each site's electron
    pair and hole pair as consecutive (up,down)-like 2-blocks, so
    global_spin_rotation's n=m.shape[0]//2, kron(eye(n),rot) construction
    already applies the same rotation to every one of those blocks
    (electron pair and hole pair alike) with no changes needed -- verified
    numerically (eigenvalue-preserving, and matches rotating the physical
    exchange/pairing directly) against Hamiltonians with both an exchange
    field and s-wave pairing present. """
    require_spin(self,"a spin rotation")
    _require_rotatable_channels(self,vector=vector,angle=angle)
    gsr = global_spin_rotation # rename method
    self.intra = gsr(self.intra,vector=vector,angle=angle)
    if self.is_multicell: # multicell hamiltonian
      for i in range(len(self.hopping)): # loop 
        self.hopping[i].m = gsr(self.hopping[i].m,vector=vector,angle=angle)
    else:
      if self.dimensionality==0: pass
      elif self.dimensionality==1:
        self.inter = gsr(self.inter,vector=vector,angle=angle)
      elif self.dimensionality==2:
        self.tx = gsr(self.tx,vector=vector,angle=angle)
        self.ty = gsr(self.ty,vector=vector,angle=angle)
        self.txy = gsr(self.txy,vector=vector,angle=angle)
        self.txmy = gsr(self.txmy,vector=vector,angle=angle)



def turn_spins_with_crystal(h,R,what,instead):
    """Rotate the spins of h, in place, by the 3x3 rotation matrix R that its
    crystal is turned by, so that a spin-orbit coupling, a field or a moment
    keeps its direction with respect to the bonds. A spinless Hamiltonian
    has nothing to rotate.

    what names the routine, as "the ribbon", and instead what to do for an
    exchange interaction that the rotation cannot keep, see
    _require_rotatable_channels"""
    if not h.has_spin: return
    from scipy.spatial.transform import Rotation
    v = Rotation.from_matrix(R).as_rotvec() # counterclockwise
    angle = np.linalg.norm(v)
    if angle<1e-7: return # the crystal is not turned
    kwargs = dict(vector=v/angle,angle=-angle/np.pi) # clockwise, in pi
    _require_rotatable_channels(h,what=what,instead=instead,**kwargs)
    h.global_spin_rotation(**kwargs)



def _require_symmetric_bonds(h,vector,tol=1e-8):
    """Raise unless every bond is unchanged by a spin rotation about vector.
    A bond that changes (Rashba) would be another one in each cell of the
    spiral, which then has no unit cell. The terms inside a site are free,
    they turn with the spiral"""
    ns = h.geometry.r.shape[0] # number of sites
    ms = {tuple(d): np.array(algebra.todense(m),dtype=np.complex128)
          for (d,m) in h.get_multihopping().get_dict().items()}
    scale = max(np.max(np.abs(m)) for m in ms.values())
    for (d,m) in ms.items():
        if d==(0,0,0): # drop the terms inside each site
            nb = m.shape[0]//ns
            m = m*(1.-np.kron(np.eye(ns),np.ones((nb,nb))))
        diff = global_spin_rotation(m,vector=vector,angle=0.37) - m
        if np.max(np.abs(diff))>tol*scale:
            raise ValueError("generate_spin_spiral needs bonds that do not "
                "change under a spin rotation about vector=%s, and this "
                "Hamiltonian has one that does, like a Rashba coupling: the "
                "spiral has no unit cell. Use a supercell with the turning "
                "field"%str(list(vector)))


def generate_spin_spiral(self,vector=np.array([0.,0.,1.]),
                            qspiral=[1.,0.,0.],fractional=True):
    """
    Turn the spin frame about the axis vector along the wavevector qspiral,
    in reduced coordinates: by 2 pi qspiral.R between two cells a lattice
    vector R apart, so qspiral=[1/3,0,0] closes after three cells along a1.
    A field added afterwards is a spiral of that wavevector, turned as
    global_spin_rotation does by the angle 2 qspiral.r: clockwise for a
    positive qspiral, seen from the tip of vector. The vspiral of the
    classical spin model turns counterclockwise by pi vspiral, so with
    vector along z the same spiral is qspiral=-vspiral/2. fractional=True uses
    the position of each site in the cell too, and with False every site of
    a cell has the same frame. A field that is there before the call turns
    from cell to cell
    """
    require_spin(self,"a spin spiral")
    require_no_local_rotation_channels(self,"generate_spin_spiral")
    if self.dimensionality==0:
        raise ValueError("a spin spiral takes its wavevector in reduced "
            "coordinates, and a finite system has no lattice vectors. Turn "
            "the spins in the periodic system and cut it after with "
            "h.set_finite_system(), or give h.add_exchange a function of "
            "the position that returns the turning field")
    qspiral = np.array(qspiral) # to array
    # the zero of a list of wavevectors, up to rounding, allows any bond
    if np.max(np.abs(qspiral))<1e-12: qspiral = np.array([0.,0.,0.])
    else: _require_symmetric_bonds(self,vector)
    self.geometry.get_fractional()
    def tmprot(m,vec): # function used to rotate
      """Function to rotate one matrix"""
      if fractional: # fractional coordinates provided
        # rotate fractional coordinates
        ri = self.geometry.frac_r # positions of the first cell
        rj = self.geometry.frac_r + np.array(vec) # positions of the next cell
        return spiralhopping(m,ri,rj,svector=vector,
                qvector = qspiral)
      else:
        # only rotate between supercells
        # 2 pi q.R, in the units of pi of global_spin_rotation
        angleq = 2.*qspiral.dot(np.array(vec))
        return global_spin_rotation(m,vector=vector,
              angle=angleq,spiral=True,atoms=None)
    self.intra = tmprot(self.intra,[0.,0.,0.]) # rotate intra matrix
    # now rotate every matrix
    if self.is_multicell: # multicell Hamiltonian
      a1,a2,a3 = self.geometry.a1, self.geometry.a2,self.geometry.a3
      for i in range(len(self.hopping)): # loop
        ar = self.hopping[i].dir # direction
#        direc = a1*ar[0] + a2*ar[1] + a3*ar[2]
        self.hopping[i].m = tmprot(self.hopping[i].m,ar) # rotate matrix
    else:
      if self.dimensionality==1:
        self.inter = tmprot(self.inter,[1.,0.,0.])
      elif self.dimensionality==2:
        a1,a2 = self.geometry.a1,self.geometry.a2
        self.tx = tmprot(self.tx,[1.,0.,0.])
        self.ty = tmprot(self.ty,[0.,1.,0.])
        self.txy = tmprot(self.txy,[1.,1.,0.])
        self.txmy = tmprot(self.txmy,[1.,-1.,0.])
    if self.is_sparse: self.turn_sparse() # the rotated matrices are dense
