from __future__ import print_function
import numpy as np
from scipy.sparse import coo_matrix, bmat, csc_matrix
import scipy.sparse as sp
from scipy.sparse import issparse
from . import algebra
from .algebra import dagger
from .check import require_bonds



def get_eh_sector_odd_even(m,i=0,j=0):
    """ Return the electron hole sector of a matrix,
    assumming that the matrix is in full nambu form""" 
    m = nambu2block(m) # reorder the matrix
    n = m.shape[0]//2 # number of orbitals
    if i==0 and j==0: return m[0:n,0:n] 
    elif i==1 and j==0: return m[n:2*n,0:n] 
    elif i==0 and j==1: return m[0:n,n:2*n] 
    elif i==1 and j==1: return m[n:2*n,n:2*n] 
    else:
        raise ValueError("the electron-hole sector indexes i and j must each "
                "be 0 or 1")


get_eh_sector = get_eh_sector_odd_even

def get_electron_sector(m):
    """Return the electron sector"""
    return get_eh_sector_odd_even(m,i=0,j=0)


def get_anomalous_sector(m):
    """Return the anomalous electron-hole sector"""
    return get_eh_sector_odd_even(m,i=0,j=1)


def get_second_anomalous_sector(m):
    """Return the anomalous electron-hole sector"""
    return get_eh_sector_odd_even(m,i=1,j=0)



def project_electrons(m):
  """Return the nambu matrix tauz for electron-hole"""
  n = m.shape[0] # number of sites 
  mout = m*0.0 # define matrix
  for ii in range(n): # loop over index
    for jj in range(n): # loop over index
      if ii%4<2 and jj%4<2:  mout[ii,jj] = m[ii,jj] # assign
      else: continue
  return mout # return tauz



def project_holes(m):
  """Return the nambu matrix tauz for electron-hole"""
  n = m.shape[0] # number of sites 
  mout = m*0.0 # define matrix
  for ii in range(n): # loop over index
    for jj in range(n): # loop over index
      if ii%4>1 and jj%4>1:  mout[ii,jj] = m[ii,jj] # assign
      else: continue
  return mout # return tauz




def eh_operator(m):
  """Return the electron hole symmetry operator, as a function"""
  n = m.shape[0]//4 # number of sites 
  from .hamiltonians import sy
  msy = sp.kron(sp.identity(n),sy,format="csc") # sy in the electron subspace
  out = [[None,1j*msy],[-1j*msy,None]]
  out = bmat(out) # sparse matrix
  out = reorder(out) # reshufle the matrix
  def ehop(inm):
    """Function that applies electron-hole symmetry to a matrix"""
    return out@np.conjugate(inm)@out # return matrix
  return ehop # return operator
    

def enforce_multihopping_eh_symmetry(MH):
    """Enforce electron-hole symmetry in a multihopping object"""
    raise NotImplementedError("enforce_multihopping_eh_symmetry is not "
            "implemented")
    from .multihopping import MultiHopping
    dd = MH.get_dict() # get the dictionary
    out = dict() # dictionary
    feh = eh_operator(dd[(0,0,0)]) # eh operator
    for key in dd: # loop
        m = dd[key] + feh(dd[tuple(-np.array(key))])
        m = m/2. # normalize
        out[key] = m
    return MultiHopping(out) # return object


def enforce_eh_symmetry(cc,cdcd):
    """Enforce electron-hole symmetry, given the two dictionaries
    for the expectation values the anomalous expectation values"""
    outcc = dict() # dictionary
    outcdcd= dict() # dictionary
    for key in cc: # loop over keys
        keym = tuple(-np.array(key)) # the opposite direction
        m = cc[key] # get this correlator (the cc one)
        m2 = cdcd[keym] # get the other matrix
        md = algebra.dagger(m) # get the dagger
        m2d = algebra.dagger(m2) # get the dagger of the matrix
 #       print("MATRICES")
#        print(np.round(m,2))
#        print(np.round(m2,2))
 #       print("MATRICES")
        # this enforces even superconductivity
        outcc[key] = (m + m2d)/2.
        outcdcd[keym] = (m2+md)/2.
    return (outcc,outcdcd) # return the dictionaries





#    raise # this is not ok
#    if type(m)==dict: 
#        from .multihopping import MultiHopping
#        m = MultiHopping(m)
#        return enforce_multihopping_eh_symmetry(m).get_dict()
#    else: raise




def non_unitary_pairing(v):
  """Calculate the vector that defines the non-unitary pairing,
  the input is the three components of the pairing matrix"""
  vc = [np.conjugate(v[i]) for i in range(3)]
  ux = v[1]*vc[2] - v[2]*vc[1]
  uy = v[2]*vc[0] - v[0]*vc[2]
  uz = v[0]*vc[1] - v[1]*vc[0]
  return (1j*np.array([ux,uy,uz])).real



# from now on, the spinors will be
# Psi =
# Psi_up
# Psi_dn
# Psi^dag_dn
# -Psi^dag_up


spair = csc_matrix([[0.,0.,1.,0.],[0.,0.,0.,1.],[0.,0.,0.,0.],[0.,0.,0.,0.]])
proje = csc_matrix([[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,0.,0.],[0.,0.,0.,0.]])
projh = csc_matrix([[0.,0.,0.,0.],[0.,0.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]])
#pzpair = csc_matrix([[0.,0.,0.,1.],[0.,0.,-1.,0.],[0.,0.,0.,0.],[0.,0.,0.,0.]])
#pxpair = csc_matrix([[0.,0.,1.,0.],[0.,0.,0.,-1.],[0.,0.,0.,0.],[-0.,0.,0.,0.]])
#pypair = csc_matrix([[0.,0.,-1j,0.],[0.,0.,0.,1j],[0.,0,0.,0.],[0,0.,0.,0.]])
# Definition using Manfred's notes
# This are the operators that give the d-vectors
# Minus sign due to the nambu spinor!
deltauu = csc_matrix([[0.,0.,0.,0.],[0.,0.,0.,0.],[0.,0.,0.,0.],[-1.,0.,0.,0.]])
# and the rest are simple
deltadd = csc_matrix([[0.,0.,0.,0.],[0.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,0.,0.]])
deltauu = dagger(deltauu)
deltadd = dagger(deltadd)
deltax = (deltadd - deltauu)/2.
# the daggers above conjugate the 1/(2i) that would have been applied to the
# undaggered pair, so it becomes i/2 here; with /2j the electron-hole block
# of deltay was -sigma_y/2 against +sigma_x/2 and +sigma_z/2 for the other
# two, and the three did not rotate together as a vector
deltay = 1j*(deltadd + deltauu)/2.
# this one is tricky, we only want the antisymmetric part
deltaz = csc_matrix([[0.,0.,0.,0.],[0.,0.,0.,0.],[1.,0.,0.,0.],[0.,-1.,0.,0.]])/2.

deltaz = dagger(deltaz)



# redefine the functions according to the previous notation

def time_reversal(m):
  """Do the spinful time reversal of this matrix"""
  from .hamiltonians import sy
  n = m.shape[0]//2 # number of spinful blocks
  # kron builds it in time linear in n; bmat on an n x n list of blocks
  # was quadratic (183 s for setup_nambu_spinor at 10,000 sites)
  msy = sp.kron(sp.identity(n),sy,format="csc") # as block matrix
  return msy*np.conjugate(m)*msy # return time reversal




def build_eh(hin,coupling=None,is_sparse=True):
  if coupling is not None:
    c12 = coupling
    c21 = np.conjugate(coupling).T
  else:
    c12 = None
    c21 = None
  return build_nambu_matrix(hin,is_sparse=is_sparse,c12=c12,c21=c21)


def build_nambu_matrix(hin,c12=None,c21=None,is_sparse=True):
    if not issparse(hin) and hin.shape[0]%2==0: # dense, see below
        return build_nambu_matrix_dense(hin,c12=c12,c21=c21)
    n = hin.shape[0]  # dimension of input
    bout = [[None,None],[None,None]] # initialize None matrix
    bout[0][0] = csc_matrix(hin) # electron part
    bout[1][1] = -time_reversal(csc_matrix(hin)) # hole part
    if c12 is not None:
      bout[0][1] = csc_matrix(c12) # pairing part
    if c21 is not None:
      bout[1][0] = csc_matrix(c21) # pairing part
    bout = bmat(bout) # return matrix
    out = reorder(bout) # reorder matrix
    if issparse(hin): return out
    else: return out.todense()


def time_reversal_dense(m):
    """time_reversal of a dense matrix, sy conj(m) sy in every pair of
    spin blocks, as an array: the conjugate with up and down exchanged,
    and a minus sign on the entries that flip the spin"""
    m = np.conjugate(np.asarray(m,dtype=np.complex128))
    out = np.empty_like(m)
    out[0::2,0::2] = m[1::2,1::2] # up up
    out[1::2,1::2] = m[0::2,0::2] # down down
    out[0::2,1::2] = -m[1::2,0::2] # up down
    out[1::2,0::2] = -m[0::2,1::2] # down up
    return out


def build_nambu_matrix_dense(hin,c12=None,c21=None):
    """build_nambu_matrix of a dense hin, as the numpy.matrix it gives, put
    together as one dense array and reordered by indexes. Each entry is
    the same number the sparse route gives; the sparse route was a third
    of an iteration of a superconducting mean field on a small cell"""
    h = np.asarray(algebra.todense(hin),dtype=np.complex128)
    n = h.shape[0]
    out = np.zeros((2*n,2*n),dtype=np.complex128)
    out[0:n,0:n] = h # electron part
    out[n:2*n,n:2*n] = -time_reversal_dense(h) # hole part
    if c12 is not None: out[0:n,n:2*n] = algebra.todense(c12) # pairing
    if c21 is not None: out[n:2*n,0:n] = algebra.todense(c21) # pairing
    return np.matrix(reorder(out))






def add_swave(delta=0.0,is_sparse=False,rs=None):
  """ Adds swave pairing """
  if rs is None: # raise error to signal that this is temporal
      raise ValueError("add_swave needs the site positions, pass them as rs")
  n = len(rs) # number of sites
  if callable(delta): # delta is a function
    datar = [delta(ri) for ri in rs] # generate data for the different positions
    data = []
    # the coupling involves up and down
    for dr in datar: # loop over positions
      data.append(dr)  # up e dn h
      data.append(dr)  # dne up h
    iis = range(n*2) # indexes
    coupling = csc_matrix((data,(iis,iis)),dtype=np.complex128)  # generate matrix
  else:
    coupling = sp.identity(n*2)*delta # delta matrix
  zero = coupling*0.
  return build_eh(zero,coupling=coupling,is_sparse=is_sparse) # return matrix


def add_swave_to_hamiltonian(self,delta,**kwargs):
    """Add the swave coupling to the Hamiltonian"""
    if len(kwargs)>0:
        # add_swave takes only the amplitude; anything else (mode=, d=,
        # r1=...) belongs to add_pairing and used to be dropped here
        raise TypeError("add_swave() got unexpected keyword argument(s) "
          +str(sorted(kwargs))+"; it only takes the pairing amplitude. "
          +"For any other pairing symmetry use add_pairing(delta=...,"
          +"mode=...)")
    # turn_nambu makes a spinless Hamiltonian spinful first, since a Nambu
    # Hamiltonian is always spinful in pyqula
    self.turn_nambu() # add electron hole
    self.intra = self.intra + add_swave(delta=delta,rs=self.geometry.r,
            is_sparse=self.is_sparse)









def add_pxipy(delta=0.0,is_sparse=False,r1=None,r2=None):
  """Return the chiral px+ipy pairing between the sites at r1 and the sites
  at r2: first neighbors (distance 1) are paired with
  delta*exp(i*phi)*sigma_z in the Nambu spinor, phi the angle of r1-r2,
  a spin triplet with the d-vector along z. This is the matrix that
  add_pairing(mode="chiral_pwave",d=[0.,0.,1.]) puts between those sites,
  and on a chain it is a px pairing. delta is a number or a function of
  the position, evaluated at the middle of each bond.

  Like add_pairing, only the electron-hole part is returned, and its
  dagger has to be added too: m + m^dag inside the cell, and m^dag
  towards the replica at -R when r2 is the replica at R."""
  if r1 is None or r2 is None:
      raise ValueError("add_pxipy needs the positions of the two sets of "
              "sites to pair, pass them as r1 and r2")
  from .utilities import get_callable
  from .sctk.pairing import get_triplet
  deltaf = get_callable(delta) # amplitude as a function of position
  dz = lambda r: [0.,0.,1.] # d-vector along z
  def weight(r1i,r2j): # 2x2 pairing matrix of a pair of sites
    return deltaf((r1i+r2j)/2.)*get_triplet(r1i,r2j,dz,L=1)
  # get_triplet pairs the first neighbors, at distance 1, only
  m = add_pairing(deltas=weight,r1=r1,r2=r2,rcut=np.sqrt(1.01))
  if is_sparse: return m
  else: return m.todense()


add_pwave = add_pxipy


# functions for d-vector computations
from .sctk.dvector import dvector2deltas 
from .sctk.dvector import delta2dvector 



def add_pairing(deltas=[[0.,0],[0.,0.]],is_sparse=True,r1=[],r2=[],
        rcut=None):
  """ Adds a general pairing in real space"""
  return embed_pairing_block(pairing_block(deltas,r1=r1,r2=r2,rcut=rcut))


def pairing_block(deltas=[[0.,0],[0.,0.]],r1=[],r2=[],rcut=None):
  """Return the electron-hole block of a pairing between the sites at r1
  and the sites at r2, with rows (site of r1, e_up/e_dn) and columns
  (site of r2, h_dn/h_up). rcut is the largest distance at which the
  pairing can be nonzero, when it is known: only the pairs within it are
  evaluated, found with a KD-tree, so the cost is linear in the number of
  sites. With rcut=None every pair of sites is evaluated, which is
  quadratic and is what a pairing of unknown range needs. A pairing with
  the attribute batch (a registered mode of sctk.pairing) is evaluated on
  all the pairs at once, any other one pair by pair."""
  def get_pmatrix(r1i,r2j): # return the different pairings
    if callable(deltas): dv = deltas(r1i,r2j) # get the components
    else: dv = deltas
    dv = dv.toarray() if issparse(dv) else np.asarray(dv)
    # be aware of the minus signs coming from the definition of the
    # Nambu spinor!!!!!!!!!!!!!!!!!
    # c_up d_dn d^\dagger_dn -d^\dagger_up
    # [[delta up dn, delta up up],[delta dn dn, delta dn up]]
    return [[dv[0,0],dv[0,1]],[dv[1,0],dv[1,1]]] # SC matrix
  from .sctk.pairing import pairs_within
  r1,r2 = np.asarray(r1),np.asarray(r2)
  n1,n2 = len(r1),len(r2) # number of sites
  ii,jj = pairs_within(r1,r2,rcut) # every pair, or those within rcut
  batch = getattr(deltas,"batch",None) # the pairs as arrays
  if batch is not None:
      blocks = np.array(batch(r1[ii],r2[jj]),
              dtype=np.complex128).reshape(len(ii),2,2)
      # two orbitals at one position are two sites, and the onsite pairing of
      # a mode joins a site with itself only, as add_swave does
      same = np.sum((r1[ii]-r2[jj])**2,axis=1)<1e-4
      blocks[same & (ii!=jj)] = 0.
  else:
      blocks = np.array([get_pmatrix(r1[i],r2[j]) for (i,j) in zip(ii,jj)],
              dtype=np.complex128).reshape(len(ii),2,2)
  a = np.arange(2)
  rows = (2*ii)[:,None,None] + a[None,:,None] + 0*a[None,None,:]
  cols = (2*jj)[:,None,None] + 0*a[None,:,None] + a[None,None,:]
  out = csc_matrix((blocks.ravel(),(rows.ravel(),cols.ravel())),
          shape=(2*n1,2*n2),dtype=np.complex128)
  out.eliminate_zeros() # only the pairs that are actually paired
  return out


def embed_pairing_block(pout):
  """Put an electron-hole block in an otherwise empty Nambu matrix"""
  diag = sp.identity(pout.shape[0])*0. # zero matrix
#  mout = [[diag,pout],[np.conjugate(pout),diag]] # output matrix
  mout = [[diag,pout],[None,diag]] # output matrix
#  mout = [[diag,pout],[pout,diag]] # output matrix
  mout = bmat(mout) # return full matrix
  mout = reorder(mout) # reorder the entries
  return mout




from .sctk.reorder import block2nambu
from .sctk.reorder import block2nambu_matrix
from .sctk.reorder import nambu2block

reorder = block2nambu


from .sctk.extract import extract_pairing
from .sctk.extract import extract_singlet_pairing
from .sctk.extract import extract_triplet_pairing
from .sctk.pairing import pairing_generator
from .sctk.pairing import check_fermi_antisymmetry
from .sctk.pairing import check_periodic_pairing
from .sctk.fastdeltaud import hopping2deltaud




def add_pairing_to_hamiltonian(self,**kwargs):
    """ Add a general pairing matrix to a Hamiltonian"""
#    self.get_eh_sector = get_eh_sector_odd_even # assign function
    df = pairing_generator(self,**kwargs) # function that outputs a 2x2 matrix
    if callable(kwargs.get("mode")): # a registered mode obeys it already
        check_fermi_antisymmetry(self,kwargs["mode"],
                rcut=kwargs.get("rcut")) # before h is touched
    window = getattr(df,"window",None) # of the bonds of a registered mode
    delta = kwargs.get("delta",0.0)
    if window is not None and (callable(delta) or np.any(delta!=0.)):
        mode = kwargs.get("mode","swave")
        require_bonds(self.geometry,"the '"+mode+"' pairing",window=window)
    r = self.geometry.r # positions
    # the electron-hole block towards every neighboring cell, all of them
    # built before h is touched so that a pairing that is not periodic with
    # the lattice is refused without leaving a half-modified Hamiltonian.
    # The pairing goes to every cell within its range, with a range per
    # direction (cells_within): a registered mode reaches its own shell, a
    # callable mode rcut (5.0 by default in a periodic system). The box of
    # geometry.ncells=2 cells lost a pairing beyond two cells, as nn=3 or
    # a third-neighbor callable on the chain
    rcut = df.rcut # range of the pairing, None for every pair in 0d
    from .sctk.pairing import pairing_cells
    blocks = dict()
    for d in pairing_cells(self,rcut): # the cell 0 first
        r2 = r if d==(0,0,0) else self.geometry.replicas(d=d) # positions
        blocks[d] = pairing_block(df,r1=r,r2=r2,rcut=rcut)
    callables = [name for name in ("d","delta","mode")
                   if callable(kwargs.get(name))]
    check_periodic_pairing(blocks,callables=callables)
    self.turn_nambu() # add electron hole terms
    m = embed_pairing_block(blocks[(0,0,0)]) # intra cell
    self.intra = self.intra + m + algebra.dagger(m)
    if self.dimensionality>0:
      if not self.is_multicell: # for multicell hamiltonians
        self.turn_multicell()
#        print("Converting Hamiltonian to multicell")
      from .multicell import Hopping
      for d in blocks: # loop over directions
        # this is a workaround to be able to do triplets
        # do it for +k and -k
        if d==(0,0,0): continue # skip onsite
        if blocks[d].nnz==0: continue # no pair of sites is paired
        m = embed_pairing_block(blocks[d])
        self.hopping.append(Hopping(d=d,m=m)) # add pairing
        self.hopping.append(Hopping(d=-np.array(d),m=dagger(m))) # its dagger
      from .multicell import collect_hopping
      self.hopping = collect_hopping(self)


iden = np.array([[1.,0.],[0.,1.]],dtype=np.complex128)
taux = np.array([[0.,1.],[1.,0.]],dtype=np.complex128)
tauz = np.array([[1.,0.],[0.,-1.]],dtype=np.complex128)




def extract_euphdn(m):
    """Extract electron up hole down sector"""
    n = m.shape[0]//2 # half the dimension
    out = np.array(np.zeros((n,n),dtype=np.complex128))
    for i in range(n):
      for j in range(n):
        out[i,j] = m[2*i,2*j]
    return out



def superconductivity_type(h):
    """Check the sype of superconductivity"""
    h.check() # check that everything is ok
    hk = h.get_hk_gen() # get geenrator
    k = np.random.random(3) # random kpoint
    h1 = hk(k) # Hamiltonian at +k
    h2 = hk(-k) # Hamiltonian at -k
    (t,t,m1) = extract_pairing(h1)
    (t,t,m2) = extract_pairing(h2)
#    m3 = time_reversal(m1) # time reversal in spin space
    if np.max(np.abs(m1-m2))<1e-5:
        print("Even pairing")
    elif np.max(np.abs(m1+m2))<1e-5:
        print("Odd pairing")


def get_nambu2signless(m):
    """Get the matrix that transforms a SC matrix (with the - sign in the
    spinor), so a basis without - sign"""
    n = m.shape[0]//4 # number of sites
    dd = []
    for i in range(n):
        dd.append(1.)
        dd.append(1.)
        dd.append(1.)
        dd.append(-1.)
    from scipy.sparse import diags
    return diags([dd],[0],shape=(4*n,4*n),dtype=np.complex128) # create matrix



def nambu_anomalous_reordering(n):
    """For a matrix of <eu,ed>, return a matrix that reorders
    to the Nambu basis"""
    m = np.zeros((2*n,2*n)) # initialize as zero matrix
    for i in range(n): # loop over sites
        m[2*i,2*i+1] = 1.0 # reorder
        m[2*i+1,2*i] = 1.0 # reorder
    return m # return the matrix




def identify_superconductivity(h,tol=1e-5,scale=None):
    """Given a Hamiltonian, identify the kind of superconductivity. A
    pairing is named when its size on some site, the root of the sum of
    |Delta|^2 over the partners of the site, is above tol*scale. scale is the
    unit of energy, the largest hopping of h if it is not given, or the
    largest pairing of a Hamiltonian that has only pairing, so the names
    depend neither on the unit cell nor on the unit of energy"""
    if not h.has_eh: return [] # empty list
    if scale is None:
        from .multicell import hopping_scale,_max_abs
        ms = h.get_multihopping().get_dict().values()
        scale = hopping_scale(h) or max(_max_abs(m) for m in ms)
    cut = tol*scale
    out = [] # initialize the list
    d2 = h.get_average_dvector(spatial_sum=False) # |d|^2 of each site
    (dx,dy,dz) = np.sqrt(np.max(d2,axis=1)) # the size of each component
    if dx>cut: out.append("dx SC")
    if dy>cut: out.append("dy SC")
    if dz>cut: out.append("dz SC")
    # the up-up, down-down and up-down pairings, with the same measure
    ms = [extract_pairing(m) for m in h.get_multihopping().get_dict().values()]
    (uu,dd,ud) = [np.sqrt(np.max(sum(np.sum(np.abs(m[i])**2,axis=0)
                    for m in ms))) for i in range(3)]
    if uu>cut: out.append("up-up pairing")
    if dd>cut: out.append("down-down pairing")
    if ud>cut: out.append("up-down pairing")
    triplet = max(dx,dy,dz)>cut
    if triplet:
        # |q|/|d| is linear in the part of d out of phase with the rest, so
        # it is compared as a component of the pairing
        q2 = h.get_average_dvector(non_unitarity=True,spatial_sum=False)
        size = np.sqrt(np.max(np.sum(d2,axis=0)))
        if np.sqrt(np.max(np.sum(q2,axis=0)))>cut*size:
            out.append("Non-unitary superconductivity")
    from .sctk.extract import extract_absolute_spatial_pairing
    singlet = np.max(extract_absolute_spatial_pairing(h,mode="singlet"))
    if singlet>cut: out.append("Spin-singlet superconductivity")
    if triplet: out.append("Spin-triplet superconductivity")
    return out



def dict2absdeltas(mf):
    """Given a hopping dictionary, extract the absolute value of
    the three deltas, uu,dd and ud. This function should be used for
    qualitative checks"""
    for key in mf: n = mf[key].shape[0]//4 # number of sites
    uu = np.zeros(n)
    dd = np.zeros(n)
    ud = np.zeros(n)
    for key in mf: # loop over keys
        m = mf[key]
        (uut,ddt,udt) = extract_pairing(m) # extract the three matrices
        uu += np.sum(np.abs(uut),axis=0)
        dd += np.sum(np.abs(ddt),axis=0)
        ud += np.sum(np.abs(udt),axis=0)
    return (uu,dd,ud)






def check_nambu():
    n = 20
    m00 = np.random.random((n,n)) + 1j*np.random.random((n,n))
    m01 = np.random.random((n,n)) + 1j*np.random.random((n,n))
    m10 = np.random.random((n,n)) + 1j*np.random.random((n,n))
    m = build_nambu_matrix(m00,c12=m01,c21=m10) 
    d01 = get_eh_sector(m,i=0,j=1)
    d10 = get_eh_sector(m,i=1,j=0)
    print(np.max(np.abs(d01-m01)))
    print(np.max(np.abs(d10-m10)))




def turn_nambu(self):
  """Turn a Hamiltonian an Nambu Hamiltonian"""
  nambu = build_eh
  if self.check_mode("spinful_nambu"): return # do nothing
  # a Nambu Hamiltonian is always spinful, so a spinless one is made
  # spinful before the electron-hole doubling
  elif self.check_mode("spinless"): self.turn_spinful()
  elif self.check_mode("spinful"): pass
  else:
      raise NotImplementedError("this Hilbert space cannot be turned into a "
              "Nambu one")
  def f(m): return nambu(m,is_sparse=self.is_sparse)
  self.modify_hamiltonian_matrices(f) # modify all the matrices
  self.has_eh = True
  # the record of a mean-field loop of the normal state (h.integration,
  # h.condensate, h.energy_cut) ends here: that loop converged no pairing,
  # so a pairing added from now on is set by hand, and the dressed
  # response serves it as it serves any gap set by hand
  # (chitk.channelchi.require_grid_sum). A loop of the Nambu Hamiltonian
  # writes its own record. h.simplex_filling stays: it tells the readouts
  # that the points of the mesh of that loop do not hold its charge
  # (temperaturetk.occupations.readout_nk)
  self.integration = None
  self.condensate = None
  self.energy_cut = None


from .sctk.extract import get_anomalous_hamiltonian
from .sctk.dvector import average_hamiltonian_dvector

def remove_pairing(H):
    has_eh = H.has_eh # check if there is eh
    H.remove_nambu()
    if has_eh: H.setup_nambu_spinor()  # put eh again


