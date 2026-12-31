
# TODO
# - renormalization algorithm for long range intercell (2nd at least)

from __future__ import print_function
import numpy as np
import scipy.linalg as lg
from . import multicell
from . import algebra
from . import klist
from .algebra import dagger
from numba import jit
from .greentk.rg import green_renormalization,lead_delta
from .greentk.selfenergy import bloch_selfenergy
from .greentk.kchain import green_kchain
from .greentk.kchain import get1dhamiltonian
from .greentk.kchain import green_kchain_evaluator
from .algebra import dagger


class gf_convergence():
   """ Class to manage the convergence  options
   of the green functions """
   refinement = False
   guess = True # use old green function
   def __init__(self,mode):
     if mode=="fast":   # fast mode,used for coule to finite systems 
       self.eps = 0.001
       self.max_error = 1.0
       self.num_rep = 10
       self.mixing = 1.0
     if mode=="lead":
       self.eps = 0.001
       self.max_error = 0.00001
       self.num_rep = 3
       self.mixing = 0.8
     if mode=="hundred":  
       self.eps = 0.001
       self.max_error = 1.0
       self.num_rep = 100
       self.mixing = 1.0



def dyson(intra,inter,energy=0.0,gf=None,is_sparse=False,initial = None):
  """ Solves the dyson equation for a one dimensional
  system with intra matrix 'intra' and inter to the nerest cell
  'inter'"""
  # get parameters
  if gf is None: gf = gf_convergence("lead")
  mixing = gf.mixing
  eps = gf.eps
  max_error = gf.max_error
  num_rep = gf.num_rep
  try:
    intra = intra.todense()
    inter = inter.todense()
  except:
    a = 1
  if initial is None:  # if green not provided. initialize at zero
    from numpy import zeros

    g_guess = intra*0.0j
  else:
    g_guess = initial
  g_old = g_guess # first iteration
  iden = np.array(np.identity(len(intra),dtype=complex)) # create identity
  e = iden*(energy+1j*eps) # complex energy
  while True: # loop over iterations
    self = inter@g_old@dagger(inter) # selfenergy
    g = algebra.inv(e - intra - self) # dyson equation
    if np.max(np.abs(g-g_old))<gf.max_error: break
    g_old = mixing*g + (1.-mixing)*g_old # new green function
  if is_sparse:
    from scipy.sparse import csc_matrix
    g = csc_matrix(g)
  return g











def read_matrix(f):
  """Read green function from a file"""
  m = np.atleast_2d(np.genfromtxt(f)) # also a matrix with one element
  d = int(max(m.transpose()[0]))+1 # dimension of the green functions
  g = np.array([[0.0j for i in range(d)] for j in range(d)]) # create matrix
  for r in m:
    i = int(r[0])
    j = int(r[1])
    ar = r[2]
    ai = r[3]
    g[i,j] = ar +1j*ai # store element
  return g # return green function



def write_matrix(f,g):
  """Write green function from a file"""
  fw = open(f,"w") # open file to write
  n = len(g) # dimension of the matrix
  for i in range(n):
    for j in range(n):
      fw.write(str(i)+"  ")
      fw.write(str(j)+"  ")
      fw.write(str(g[i,j].real)+"  ")
      fw.write(str(g[i,j].imag)+"\n")
  fw.close()   # close file


# detect non vanishing elements of a matrix
def nv_el(m):
  """ get the non vanishing elments of a matrix"""
  from scipy.sparse import csc_matrix as csc
  mc = csc(m) # to coo_matrixi
  mc.eliminate_zeros()
  mc = mc.tocoo()
  data = mc.data # get data
  col = mc.col # get column index
  row = mc.row # get row index
  nv = []
  nt=len(data)
  for i in range(nt):
   # save the nonvanishing values
   nv.append([row[i]+1,col[i]+1,data[i].real,data[i].imag])
  return nv


def write_sparse(f,g):
  """ Write a sparse matrix in a file"""
  fw = open(f,"w") # open the file
  fw.write("# dimension = "+str(g.shape[0])+"\n")
  nv=nv_el(g)
  for iv in range(len(nv)):
    fw.write(str(int(nv[iv][0]))+'   ')
    fw.write(str(int(nv[iv][1]))+'   ')
    fw.write('{0:.8f}'.format(float(nv[iv][2]))+'   ')
    fw.write('{0:.8f}'.format(float(nv[iv][3]))+'   ')
    fw.write('  !!!  i  j   Real   Imag\n')
  fw.close()




def read_sparse(f,sparse=True):
  """Read a matrix written by write_sparse, sparse or dense"""
  from scipy.sparse import coo_matrix
  with open(f) as fr: d = int(fr.readline().split("=")[1]) # dimension
  # row, column, real and imaginary part of each element, counted from 1
  m = np.genfromtxt(f,usecols=range(4)).reshape((-1,4))
  row,col = m[:,0].astype(int)-1,m[:,1].astype(int)-1
  g = coo_matrix((m[:,2]+1j*m[:,3],(row,col)),shape=(d,d))
  return g if sparse else g.toarray()


mode_block_inverse = "gauss" # or "full"
#mode_block_inverse = "full" 


def gauss_inverse(m,i=0,j=0,test=False):
    """ Calculates the inverse of a block diagonal
        matrix. This uses brute force inversion,
        so very demanding for large matrices."""
    if mode_block_inverse=="gauss":
        from .algebratk.gaussinv import gauss_inverse as ginv
        return ginv(m,i=i,j=j)
    elif mode_block_inverse=="full":
        return block_inverse(m,i=i,j=j)




def diagonal_blocks(m):
    """Every diagonal block of the inverse of the block-tridiagonal m, as a
    list (algebratk.gaussinv.diagonal_blocks, two sweeps in all)"""
    if mode_block_inverse=="gauss":
        from .algebratk.gaussinv import diagonal_blocks as dblocks
        return dblocks(m)
    else: return [gauss_inverse(m,i=ii,j=ii) for ii in range(len(m))]


def corner_blocks(m):
    """(G_00, G_0N, G_N0, G_NN) of the inverse of the block-tridiagonal m
    (algebratk.gaussinv.corner_blocks, one sweep in all)"""
    if mode_block_inverse=="gauss":
        from .algebratk.gaussinv import corner_blocks as cblocks
        return cblocks(m)
    else: return tuple(gauss_inverse(m,i=i,j=j)
                       for (i,j) in [(0,0),(0,-1),(-1,0),(-1,-1)])


def block_inverse(m,i=0,j=0):
    """ Calculate a certain element of the inverse of a block matrix
    using full inversion of the matrix. Very demanding for large systems."""
    from scipy.sparse import csc_matrix,bmat
    nb = len(m) # number of blocks
#    if i<0: i += nb 
#    if j<0: j += nb 
    i = i%nb # periodic boundaries
    j = j%nb # periodic boundaries
    mt = [[None for ii in range(nb)] for jj in range(nb)]
    for ii in range(nb): # diagonal part
      mt[ii][ii] = csc_matrix(m[ii][ii])
    for ii in range(nb-1): # first off diagonal
      mt[ii][ii+1] = csc_matrix(m[ii][ii+1])
      mt[ii+1][ii] = csc_matrix(m[ii+1][ii])
    mt = algebra.bmat(mt) # convert to dense matrix
    # select which elements you need
    ilist = [m[ii][ii].shape[0] for ii in range(i)] 
    jlist = [m[jj][jj].shape[1] for jj in range(j)] 
    imin = int(np.sum(ilist))
    jmin = int(np.sum(jlist))
    mt = algebra.inv(mt) # calculate inverse
    imax = imin + m[i][i].shape[0]
    jmax = jmin + m[j][j].shape[1]
    mo = [ [mt[ii,jj] for jj in range(jmin,jmax)] for ii in range(imin,imax) ]
    mo = np.array(mo)
    return mo



def green_surface_cells(gs,hop,ons,delta=None,e=0.0,n=0):
    """Compute the surface Green's function for several unit cells. delta is
    the broadening, by default 0.01 times the largest hopping of the chain"""
    delta = lead_delta(ons,hop,delta,default=1e-2)
    hopH = algebra.H(hop) # Hermitian
    ez = (e+1j*delta)*np.identity(ons.shape[0]) # energy
    gt = np.zeros(ons.shape[0],dtype=np.complex128) # energy
    sigmar = hop@gs@algebra.H(hop) # of the infinite right part
    out = []
    for i in range(n):
      sigmal = algebra.H(hop)@gt@hop # selfenergy
      # couple infinite right to finite left
      gemb = algebra.inv(ez - ons - sigmal- sigmar) # full dyson equation
      # compute surface spectral function of the left block only
      gt = algebra.inv(ez - ons - sigmal) # return Dyson equation
      out.append(gemb) # store this green's function
    return out # return green's functions





def interface_delta(h1,h2,delta):
  """The broadening delta of the interface between h1 and h2, by default 0.01
  times the largest hopping of the two, the smaller one, as in a junction"""
  if delta is not None: return delta
  from .topologytk.green import scaled_energy
  return min(scaled_energy(h,0.01) for h in (h1,h2))


def interface(h1,h2,k=[0.0,0.,0.],energy=0.0,delta=None):
  """Get the Green function of an interface, with the broadening delta of
  interface_delta"""
  delta = interface_delta(h1,h2,delta)
  from scipy.sparse import csc_matrix as csc
  from scipy.sparse import bmat
  gs1,sf1 = green_kchain(h1,k=k,energy=energy,delta=delta,
                   only_bulk=False,reverse=True) # surface green function 
  gs2,sf2 = green_kchain(h2,k=k,energy=energy,delta=delta,
                   only_bulk=False,reverse=False) # surface green function 
  #############
  ## 1  C  2 ##
  #############
  # Now apply the Dyson equation
  (ons1,hop1) = get1dhamiltonian(h1,k,reverse=True) # get 1D Hamiltonian
  (ons2,hop2) = get1dhamiltonian(h2,k,reverse=False) # get 1D Hamiltonian
  havg = (algebra.dagger(hop1) + hop2)/2. # average hopping
  ons = bmat([[csc(ons1),csc(havg)],[csc(dagger(havg)),csc(ons2)]]) # onsite
  self2 = bmat([[csc(ons1)*0.0,None],[None,csc(hop2@sf2@dagger(hop2))]])
  self1 = bmat([[csc(hop1@sf1@dagger(hop1)),None],[None,csc(ons2)*0.0]])
  # Dyson equation
  ez = (energy+1j*delta)*np.identity(ons1.shape[0]+ons2.shape[0]) # energy
  ginter = (ez - ons - self1 - self2).I # Green function
  # now return everything, first, second and hybrid
  return (gs1,sf1,gs2,sf2,ginter)


def interface_multienergy(h1,h2,k=[0.0,0.,0.],energies=[0.0],delta=None,
        dh1=None,dh2=None):
  """Get the Green function of an interface, with the broadening delta of
  interface_delta"""
  delta = interface_delta(h1,h2,delta)
  from scipy.sparse import csc_matrix as csc
  from scipy.sparse import bmat
  fun1 = green_kchain_evaluator(h1,k=k,delta=delta,hs=None,
                   only_bulk=False,reverse=True) # surface green function 
  fun2 = green_kchain_evaluator(h2,k=k,delta=delta,hs=None,
                   only_bulk=False,reverse=False) # surface green function 
  (ons1,hop1) = get1dhamiltonian(h1,k,reverse=True) # get 1D Hamiltonian
  (ons2,hop2) = get1dhamiltonian(h2,k,reverse=False) # get 1D Hamiltonian
  havg = (algebra.dagger(hop1) + hop2)/2. # average hopping
  if dh1 is not None: ons1 = ons1 + dh1
  if dh2 is not None: ons2 = ons2 + dh2
  ons = bmat([[csc(ons1),csc(havg)],[csc(dagger(havg)),csc(ons2)]]) # onsite
  out = [] # output
  for energy in energies: # loop
    gs1,sf1 = fun1(energy)
    gs2,sf2 = fun2(energy)
    #############
    ## 1  C  2 ##
    #############
    # Now apply the Dyson equation
    self2 = bmat([[csc(ons1)*0.0,None],[None,csc(hop2@sf2@dagger(hop2))]])
    self1 = bmat([[csc(hop1@sf1@dagger(hop1)),None],[None,csc(ons2)*0.0]])
    # Dyson equation
    ez = (energy+1j*delta)*np.identity(ons1.shape[0]+ons2.shape[0]) # energy
    ginter = algebra.inv(ez - ons - self1 - self2) # Green function
    # now return everything, first, second and hybrid
    out.append([gs1,sf1,gs2,sf2,ginter])
  return out # return output





def surface_multienergy(h1,k=[0.0,0.,0.],energies=[0.0],reverse=True,**kwargs):
  """Get the Green function of an interface"""
  from scipy.sparse import csc_matrix as csc
  from scipy.sparse import bmat
  fun1 = green_kchain_evaluator(h1,k=k,
                   only_bulk=False,reverse=reverse,
                   **kwargs) # surface green function 
  out = [] # output
  from . import parallel
  def fp(x):
      gs1,sf1 = fun1(x)
      return [sf1,gs1]
  out = parallel.pcall(fp,energies)
#  for energy in energies: # loop
#    gs1,sf1 = fun1(energy)
#    out.append([sf1,gs1])
  return out # return output















def supercell_delta(h,delta):
  """The broadening delta of the selfenergy of a supercell of h, by default
  1e-3 times the largest hopping of h"""
  if delta is not None: return delta
  from .topologytk.green import scaled_energy
  return scaled_energy(h,1e-3)


def supercell_selfenergy(h,e=0.0,delta=None,nk=100,nsuper=[1,1],
                             gtype="bulk",
                             gf_mode="renormalization",error=1e-3,
                             chain_error=None):
  """Calculates the selfenergy of a certain supercell. error and
  chain_error, the one of the decimations, are the ones of
  bloch_selfenergy. delta is the broadening, by default 1e-3 times the
  largest hopping of h"""
  delta = supercell_delta(h,delta)
  h = h.get_dense() # dense mode
  if nsuper==1: # a single unit cell 
      return bloch_selfenergy(h,energy=e,delta=delta,nk=nk,
              mode=gf_mode,gtype=gtype,error=error,
              chain_error=chain_error)
  if gtype!="bulk": raise NotImplementedError("supercell_selfenergy only implemented for gtype='bulk'")
  if h.dimensionality>2: raise NotImplementedError("supercell_selfenergy only implemented for dimensionality<=2")
  ez = e + 1j*delta # create complex energy
  # the decimation of the unit cell, propagated over the supercell, on the
  # k-mesh of the single cell (greentk/supercell.py). The k-sum over the
  # whole zone it replaces was far from converged at small delta
  from .greentk.supercell import supercell_green
  g = supercell_green(h,nsuper,energy=e,delta=delta,nk=nk,mode=gf_mode,
          error=error,chain_error=chain_error)
  # create hamiltonian of the supercell
  from .embedding import onsite_supercell
  intrasuper = onsite_supercell(h,nsuper)
  eop = np.array(np.identity(g.shape[0],dtype=np.complex128))*(ez)
  selfe = eop - intrasuper - algebra.inv(g)
  return g,selfe


def supercell_selfenergy_batch(h,energies,delta=None,nk=100,nsuper=[1,1],
                             gtype="bulk",
                             gf_mode="renormalization"):
  """supercell_selfenergy at every energy of energies: the Green's
  functions and the selfenergies, two sequences in the order of energies.

  The tetrahedra of a 3d crystal (gf_mode="triangle", a single cell,
  the only case in 3d) go through
  greentk.selfenergy.bloch_selfenergy_batch, which diagonalizes the nk^3
  mesh once for the whole sweep, where one call per energy diagonalizes
  it at every energy. Every other mode calls supercell_selfenergy one
  energy at a time through parallel.pcall, with the same numbers. All
  the matrices of the sweep are kept, so the sweeps of the embedding
  call this only for the tetrahedra, whose cell is small, and go energy
  by energy otherwise. delta is the one of supercell_selfenergy."""
  delta = supercell_delta(h,delta)
  h = h.get_dense() # dense mode, once for the whole sweep
  if gf_mode=="triangle" and nsuper==1: # one diagonalization of the mesh
      from .greentk.selfenergy import bloch_selfenergy_batch
      return bloch_selfenergy_batch(h,energies,delta=delta,nk=nk,
              mode=gf_mode,gtype=gtype)
  from . import parallel
  out = parallel.pcall(lambda e: supercell_selfenergy(h,e=e,delta=delta,
      nk=nk,nsuper=nsuper,gtype=gtype,gf_mode=gf_mode),energies)
  return [o[0] for o in out],[o[1] for o in out]







def green_generator(h,nk=20):
  """Returns a function capable of calculating the Green function
  at a certain energy, by explicity summing the k-dependent Green functions"""
  if h.dimensionality != 2: # only for 2d
    raise ValueError("green_generator is only implemented for 2d Hamiltonians")
  shape = h.intra.shape # shape
  hkgen = h.get_hk_gen() # get the Hamiltonian generator
  ks = np.array(klist.kmesh(2,nk=nk)) # nk is one number or one per direction
  wfs = np.zeros((len(ks),shape[0],shape[0]),dtype=np.complex128) # allocate vector
  es = np.zeros((len(ks),shape[0])) # allocate vector, energies
  for ii in range(len(ks)): # loop
      estmp,wfstmp = algebra.eigh(hkgen(ks[ii,0:2])) # get eigens
      es[ii,:] = estmp.copy() # copy
      wfs[ii,:,:] = wfstmp.transpose().copy() # copy
  # All the wavefunctions have been calculate
  # Now create the output function
  def getgreen(energy,delta=None):
    """Return the Green function"""
    if delta is None:
        from .topologytk.green import scaled_energy
        delta = scaled_energy(h,0.001)
    zero = np.array(np.zeros(shape,dtype=np.complex128)) # zero matrix
    zero = getgreen_jit(wfs,es,energy,delta,zero)
    ediag = np.array(np.identity(shape[0]))*(energy + delta*1j)
    selfenergy = ediag - h.intra - algebra.inv(zero)
    return zero,selfenergy
  return getgreen # return function

@jit(nopython=True,cache=True)
def getgreen_jit(wfs,es,energy,delta,zero):
    """Jit summation of Bloch Green's function"""
    shape = wfs[0].shape
    for ii in range(len(es)): # loop over kpoints
      v = energy + delta*1j - es[ii,:] # array
      C = zero*0.0 # initilaize
      for j in range(len(v)): C[j,j] = 1./v[j]
      A = wfs[ii,:,:] # get the matrix with wavefunctions, one per row
      zero += A.T@C@np.conjugate(A) # add contribution
    zero /= len(es) # normalize
    return zero




def green_operator(h0,operator=None,e=0.0,delta=None,nk=100,
        gmode="adaptive"):
    """Return the integration of an operator times the Green function

    nk is the k-mesh of the Brillouin-zone sum, and it used to be declared
    here and never forwarded to bloch_selfenergy, which then quietly used
    its own default. Note that with the default gmode="adaptive" the
    integration is error-controlled rather than performed on a fixed mesh,
    so nk only bites for gmode="full" and gmode="renormalization". delta is
    the broadening, by default 1e-3 times the largest hopping."""
    if delta is None:
        from .topologytk.green import scaled_energy
        delta = scaled_energy(h0,1e-3)
    if operator is not None: # get the operator
        operator = h0.get_operator(operator)
    h = h0.copy()
    h = h.get_dense()
    if operator is None: # no operator
        g = bloch_selfenergy(h,energy=e,delta=delta,nk=nk,mode=gmode)[0] 
        out = -np.trace(np.array(g)).imag
    else: # finite operator
        if operator.matrix is None: # no matrix, assume a momentum dependent
            raise NotImplementedError("green_operator needs an operator with "
                    "a matrix representation, a momentum-dependent one is not "
                    "implemented")
#            hkgen = h.get_hk_gen() # get generator
#            iden = np.identity(h.intra.shape[0],dtype=np.complex128)
#            from . import klist
#            ks = klist.kmesh(h.dimensionality,nk=nk) # klist
#            out = 0.0 # output
#            for k in ks: # loop over kpoints
#              hk = hkgen(k) # Hamiltonian
#              o0 = algebra.inv(iden*(e+1j*delta) - hk) # Green's function
#              o1 = operator.get_matrix(k=k)
#              out += -np.trace(o0@o1).imag # Add contribution
#            out /= len(ks) # normalize
        else: # operator is a matrix
            op = operator.get_matrix()
            g = bloch_selfenergy(h,energy=e,delta=delta,nk=nk,mode=gmode)[0]
            out = -np.trace(np.array(g)@op).imag
    return out


def green_operator_batch(h0,energies,operator=None,delta=None,nk=100,
        gmode="adaptive"):
    """green_operator at every energy of energies, as an array.

    With gmode="triangle" (3d) the Green's functions of the whole sweep
    come from greentk.selfenergy.bloch_selfenergy_batch, one
    diagonalization of the nk^3 mesh instead of one per energy. Every
    other mode calls green_operator energy by energy through
    parallel.pcall, the same numbers as before."""
    if delta is None:
        from .topologytk.green import scaled_energy
        delta = scaled_energy(h0,1e-3)
    if gmode!="triangle":
        from . import parallel
        return np.array(parallel.pcall(lambda e: green_operator(h0,
            operator=operator,e=e,delta=delta,nk=nk,gmode=gmode),energies))
    op = None
    if operator is not None:
        op = h0.get_operator(operator).get_matrix(required=False)
        if op is None: # the same refusal as green_operator
            raise NotImplementedError("green_operator needs an operator with "
                    "a matrix representation, a momentum-dependent one is not "
                    "implemented")
        op = algebra.todense(op)
    from .greentk.selfenergy import bloch_selfenergy_batch
    gs = bloch_selfenergy_batch(h0.get_dense(),energies,delta=delta,nk=nk,
            mode=gmode)[0]
    if op is None: return np.array([-np.trace(g).imag for g in gs])
    return np.array([-np.trace(g@op).imag for g in gs])



def GtimesO(g,o,k=[0.,0.,0.]):
    """Green function times operator. An operator that depends on the energy
    of a state (the Berry curvature operator) is refused by its own call"""
    if o is None: return g # return Green function
    from .operators import Operator
    if isinstance(o,Operator): return o(g,k=k)
    # callables first: algebra.todense would have tried to build an array out
    # of the operator itself and raised, so this branch used to be unreachable
    if callable(o): return o(g,k=k) # call the operator
    o = algebra.todense(o) # convert to dense operator if possible
    if type(o)==type(g): return g@o # return
    else:
        raise TypeError("cannot multiply the Green function (a "+
                str(type(g))+") by this operator (a "+str(type(o))+"); it "
                "must be a matrix of the same type or a callable")



