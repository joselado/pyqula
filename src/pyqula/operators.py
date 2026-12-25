# library to create operators
from __future__ import division
import numpy as np
from scipy.sparse import csc_matrix as csc
from scipy.sparse import csc_matrix
from scipy.sparse import bmat,diags,kron
from scipy.sparse import identity
from .superconductivity import build_eh
from scipy.sparse import issparse
import scipy.linalg as lg
from . import current
from . import algebra
from . import topology
from . import superconductivity
from .algebra import braket_wAw

import numbers
from .check import require_nambu

isnumber = algebra.isnumber


class Operator():
    def __init__(self,m,linear=True,energy=None):
        """Initialization.

        energy, a function (w,k) that returns the energy <w|H(k)|w> of a
        state, makes an operator O(k,e) that is linear at a fixed energy e,
        as the Berry curvature operator: its function takes e as a keyword.
        Applied to one state without e, the operator takes the energy of
        that state, and in a product or a sum every factor takes this same
        energy"""
        from .hamiltonians import Hamiltonian
        self.linear = linear
        self.energy = energy
        # None, or a function that takes the orthonormal columns V of a
        # degenerate level and returns the basis of the level in which the
        # operator is evaluated, for an operator that is not linear (the
        # IPR localizes the level, see operatortk.degenerate). A linear
        # operator needs none: it is diagonalized inside the level. A
        # multiple keeps it, and a sum or a product takes the one of the
        # first operator that has one
        self.level_basis = None
        self.matrix = None
        # None, or a function of the kpoint returning an N x r matrix U with
        # O(k) = U U^dagger, which lets a KPM expansion take the trace
        # Tr[O delta(E-H)] exactly from the r columns of U (the unfolding
        # projector has one, see unfolding.bloch_projector). A copy keeps
        # it; a product or a sum, built out of a copy below, drops it
        self.factor = None
        # whether the function, applied to an N x r block, acts on each of
        # its columns, so that the expectation values of a whole set of
        # eigenvectors take one call (expectation_columns). A function
        # given by the user may be written for a single state, w*v with a
        # vector w of site weights, which on a square block would scale
        # the columns instead of the rows, so it is False for it
        self.columns = False
        if algebra.ismatrix(m):
            self.m = lambda v,k=None: m@v # create dummy function
            self.matrix = m
            self.linear = True
            self.columns = True
        elif type(m)==Operator: 
            self.m = m.m
            self.linear = m.linear
            self.energy = m.energy
            self.level_basis = m.level_basis
            self.matrix = m.matrix
            self.factor = m.factor # the same operator, the same factor
            self.columns = m.columns
        elif isinstance(m, numbers.Number): 
            self.m = lambda v,k=None: m*v
            self.columns = True
        elif callable(m): 
            self.m = m # as function (assume k is a keyword)
        elif isinstance(m, Hamiltonian): # Hamiltonian type
            hkgen = m.get_hk_gen()
            # H(k) of the last kpoint: the consumers apply the operator to
            # the states of one kpoint in turn (bandstructure.get_bands_nd),
            # so it is built once per kpoint and not once per state
            last = [None]
            def apply_hk(v,k=None):
                key = None if k is None else tuple(
                        np.asarray(k,dtype=float).ravel())
                if last[0] is None or last[0][0]!=key:
                    last[0] = (key,hkgen(k)) # not the kpoint in hand
                return last[0][1]@v
            self.m = apply_hk
            self.linear = True
            self.columns = True
        else: 
            raise TypeError("an Operator must be built from a matrix, another "
                    "Operator, a number, a callable, or a Hamiltonian, and "
                    "not from a "+str(type(m)))
    @property
    def energy_dependent(self):
        """Whether this is an operator O(k,e), see __init__"""
        return self.energy is not None
    def __mul__(self,a):
        """Define the multiply method"""
        if type(a)==Operator:
            out = Operator(self)
            out.factor = None # a product is not factored as self is
            out.level_basis = _first_level_basis(self,a)
            out.energy = self.energy or a.energy
            if self.matrix is not None and a.matrix is not None:
                out.matrix = self.get_matrix()@a.get_matrix()
                out.m = lambda v,k=None: out.matrix@v # create dummy function
            else:
                # Operator(self) copied self.matrix, which is not the matrix
                # of the composition; one of the two factors has none at all,
                # so neither has the product. Leaving it in place made
                # get_matrix() return the left factor alone, and the right one
                # was then silently dropped (h.get_vev with a matrix-less
                # operator returned the same numbers as with no operator)
                out.matrix = None
                out.m = lambda v,k=None,e=None: self._apply(
                        a._apply(v,k,e),k,e)
            out.linear = self.linear and a.linear
            out.columns = self.columns and a.columns
            return out
        elif algebra.ismatrix(a): # matrix type
            if self.matrix is not None: # return a matrix
                return self.get_matrix()@a # multiply matrices
            else:
                return self*Operator(a) # convert to operator
        elif algebra.isnumber(a): # single number, just multiply
            out = Operator(self) # a copy, with the level_basis: same states
            out.factor = None # nor a multiple
            if self.matrix is not None:
                out.matrix = self.get_matrix()*a # multiply
                out.m = lambda v,k=None: out.matrix@v # create dummy function
            else: 
                out.m = lambda v,k=None,e=None: a*self._apply(v,k,e)
            return out
        elif algebra.isvector(a): # array type, apply the operator to it
            return self(a)
        else: # anything else, try to convert it to operator
            return self*Operator(a) # convert to operator
    def trace(self):
        if self.matrix is not None: 
            return algebra.trace(self.matrix)
        else:
            raise ValueError("this operator has no matrix representation, so "
                    "its trace is not defined")
    def __rmul__(self,a):
        if algebra.isnumber(a): # single number, just multiply
            return self*a # just multiply
        else: # not a number
            return Operator(a)*self
    def __truediv__(self,a):
        if isnumber(a): return self*(1./a)
        else:
            raise TypeError("an Operator can only be divided by a number")
    def __add__(self,a):
        """Define the add method"""
        if type(a)==Operator:
            out = Operator(self)
            out.factor = None # nor a sum
            out.level_basis = _first_level_basis(self,a)
            out.energy = self.energy or a.energy
            if self.matrix is not None and a.matrix is not None:
                out.matrix = self.matrix + a.matrix
                # one product with the summed matrix, not one per term
                out.m = lambda v,k=None: out.matrix@v
            else:
                out.matrix = None # not self's matrix, see __mul__
                out.m = lambda v,k=None,e=None: (self._apply(v,k,e)
                        + a._apply(v,k,e))
            out.linear = self.linear and a.linear
            out.columns = self.columns and a.columns
            return out
        else:
            return self + Operator(a) # convert to operator
    def __sub__(self,a):
        """Substraction method"""
        return self + (-a)
    def __neg__(self):
        """Negative operator"""
        return (-1)*self # return
    def _apply(self,v,k=None,e=None):
        """The function of the operator, with the energy only for an
        operator that takes one (a function given by the user does not)"""
        if self.energy_dependent: return self.m(v,k=k,e=e)
        return self.m(v,k=k)
    def __call__(self,v,k=None,e=None):
        """Apply the operator to a state, or to the columns of a matrix.
        e is the energy of an energy-dependent operator, by default the one
        of the state, and is ignored by any other"""
        columns = np.ndim(v)==2 and np.shape(v)[1]>1
        if self.energy_dependent and e is None:
            if columns:
                raise ValueError("this operator depends on the energy, as the "
                    "Berry curvature operator does, so applied to a matrix "
                    "such as a Green's function it needs the energy e of "
                    "that matrix")
            # of v, and not of the state a factor of a product acts on
            e = self.energy(v,k)
        if not self.linear and columns:
            # a non-linear operator ("ipr", the velocity in 2d and 3d)
            # depends on the state it acts on, so applied to
            # a matrix it mixes the columns: a Green's function times
            # "ipr" gave a kdos 300 times too large, with no error
            raise ValueError("this operator is not linear: it depends on "
                    "the state it acts on, as \"ipr\" and the velocity in "
                    "2d and 3d do, so it is applied to "
                    "one eigenstate at a time and not to a matrix such as a "
                    "Green's function; use a method that diagonalizes H(k), "
                    "such as mode=\"ED\" of h.get_kdos_bands()")
        return self._apply(v,k,e)
    def __matmul__(self,a): return self*a
    def get_matrix(self,k=None,required=True):
        """Return the matrix this operator acts with.

        An Operator built from a function has none: it is defined only by
        its action on a wavefunction, and when that action depends on the
        kpoint (the unfolding projector, for one) no single matrix exists.
        Asking for one raises, so that a routine needing a matrix fails
        where the mistake is instead of silently computing an unweighted
        quantity. Pass required=False to get None back and say in your own
        message what your routine wanted the matrix for."""
        if self.matrix is None:
            if not required: return None # the caller will say what it needs
            raise ValueError("this Operator is defined only by its action on "
                    "a wavefunction and has no matrix representation, so the "
                    "routine that asked for one cannot use it; build the "
                    "operator from a matrix, or use a method that applies "
                    "the operator to one state at a time")
        if algebra.ismatrix(self.matrix):
            return self.matrix
        else:
            raise TypeError("the stored operator is not a matrix but "
                    "a "+str(type(self.matrix)))
    def inv(self):
        """Return the inverse operator"""
        if self.matrix is not None and self.linear: # input is a matrix
            m = self.matrix
            def f(v,**kwargs):
                return algebra.applyinverse(m,v)
            return Operator(f,linear=True)
        else:
            raise NotImplementedError("only a linear operator with a matrix "
                    "representation can be inverted")
    def expectation_columns(self,W,k=None):
        """Re <w|O|w> for every column w of W, the eigenvectors of one
        kpoint. An operator with a matrix, or a linear one whose function
        acts on the columns of a block (the unfolding projector), takes one
        product for all of them; any other one, an energy-dependent or a
        non-linear one, or a function given by the user, one state at a
        time"""
        W = np.asarray(W)
        if self.matrix is not None: OW = self.matrix@W
        elif self.linear and self.columns and not self.energy_dependent:
            OW = self(W,k=k)
        else: return np.array([np.real(self.braket(w,k=k)) for w in W.T])
        return np.real(np.sum(np.conjugate(W)*np.asarray(OW),axis=0))
    def braket(self,w,**kwargs):
        """Compute an expectation value"""
        wi = self(w,**kwargs) # apply the operator
        out =  algebra.braket_ww(w,wi)
        if np.abs(out.imag)<1e-8: return out.real
        else: return out


def _first_level_basis(a,b):
    """The level_basis of a sum or a product of the operators a and b: the
    one of the first operator that has one, as in a list of operators,
    where the first one fixes the states of a degenerate level"""
    return a.level_basis if a.level_basis is not None else b.level_basis


def object2operator(a):
    if a is None: return None
    else: return Operator(a)



def index(h,n=[0]):
  """Return a projector onto a site"""
  num = len(h.geometry.r)
  val = [1. for i in n]
  m = csc((val,(n,n)),shape=(num,num),dtype=np.complex128)
  m = h.spinless2full(m) # return matrix with e-h
  return Operator(m@m)



def operator2list(operator):
  """Convert an input operator in a list of operators"""
  if operator is None: # no operator given on input
    operator = [] # empty list
  elif not isinstance(operator,list): # if it is not a list
    operator = [operator] # convert to list
  return operator



def _site_diagonal(h,values):
  """The diagonal operator with one value per site, repeated over the spin
  and the electron-hole components of the site"""
  rep = 1 # components per site
  if h.has_spin: rep *= 2
  if h.has_eh: rep *= 2
  data = np.repeat(np.asarray(values,dtype=np.complex128),rep)
  n = h.intra.shape[0] # dimension of the Hamiltonian
  if len(data)!=n:
      raise ValueError("the geometry has "+str(len(values))+" sites, "
              "which with "+str(rep)+" components per site is not the "
              "dimension "+str(n)+" of the Hamiltonian")
  inds = np.arange(n)
  return csc((data,(inds,inds)),shape=(n,n),dtype=np.complex128)


def interface1d(h,cut = 3.):
  y = np.asarray(h.geometry.y) # 1 on the sites of the interface
  return _site_diagonal(h,(np.abs(y)<cut).astype(float))



def get_interface(h,fun=None):
  """Return an operator that projects onte the interface"""
  dind = 1 # index to which divide the positions
  if h.has_spin:  dind *= 2 # duplicate for spin
  if h.has_eh:  dind *= 2  # duplicate for eh
  r = h.geometry.r # positions
  if fun is None: # no input function
    cut = 2.0 # cutoff
    if h.dimensionality==1: index = 1
    elif h.dimensionality==2: index = 2
    else:
        raise NotImplementedError("the default interface operator is only "
                "defined for 1d and 2d Hamiltonians; pass an explicit fun "
                "instead")
    def fun(ri): # define the function
      if np.abs(ri[index])<cut: return 1.0
      else: return 0.0
  weights = diags(np.array([fun(ri) for ri in r],dtype=np.complex128))
  return kron(weights,identity(dind,dtype=np.complex128),format="coo")



def get_pairing(h,ptype="s"):
  """Return an operator that calculates the expectation value of the
  s-wave pairing"""
  require_nambu(h,"a pairing operator")
  if ptype=="s": op = superconductivity.spair
  elif ptype=="deltax": op = superconductivity.deltax
  elif ptype=="deltay": op = superconductivity.deltay
  elif ptype=="deltaz": op = superconductivity.deltaz
  else:
      raise ValueError("unknown pairing operator '"+str(ptype)
        +"', expected 's', 'deltax', 'deltay' or 'deltaz'")
  return _on_every_site(h,op)



def get_electron(h):
  """Operator to project on the electron sector"""
  if not h.has_eh:
      return identity(h.intra.shape[0],format="coo") # float, as before
  return _on_every_site(h,superconductivity.proje)


def get_hole(h):
  """Operator to project on the hole sector"""
  require_nambu(h,"the hole projector")
  return _on_every_site(h,superconductivity.projh)


def _on_every_site(h,op):
  """The block diagonal operator with the same block op on every site.
  A kron, linear in the number of sites: bmat of a list of n x n blocks,
  almost all None, was quadratic in time and memory"""
  return kron(identity(len(h.geometry.r)),op,format="coo")


def get_tauz(h):
  """Nambu particle-hole grading operator (+1 electron, -1 hole)"""
  return get_electron(h)-get_hole(h)


def vev_operator(h,op):
  """The operator to sum over the occupied states to get <op>

  With the electron-hole (Nambu) degree of freedom the sum runs over the
  whole particle-hole-redundant set of negative-energy BdG states, and a
  normal observable, which the Nambu lift puts both in the electron-electron
  and in the hole-hole block, is counted twice. Dropping the hole-hole block
  counts it once, and leaves a pairing operator, which lives in the
  electron-hole blocks, untouched; restricting to the electron sector
  instead, as get_vev and real_space_vev used to do, turned every pairing
  operator into zero.
  Applying it twice gives the same operator. op=None is the identity, whose
  electron-electron block is the electron projector."""
  if not h.has_eh: return op # nothing to drop
  if op is None: return Operator(get_electron(h)) # the occupation
  op = Operator(op) # a raw matrix as well: matrix - Operator has no meaning
  ph = Operator(get_hole(h)) # projector on the hole sector
  return op - ph*op*ph # works for an operator without a matrix as well


def is_hermitian(A):
    """Whether the matrix A is Hermitian, to rounding. None, the identity,
    is"""
    if A is None: return True
    A = csc_matrix(A)
    d = abs(A-A.conj().T)
    return d.nnz==0 or d.max()<=1e-10*abs(A).max()


def vev_values(A,v):
    """The values v of an expectation value of the matrix A: real for a
    Hermitian A (None is the identity), complex for one that is not, like a
    pairing amplitude, whose phase is the one of the condensate. It is
    decided from A alone. The value on one site of a Hermitian A is real
    too, the expectation value of the Hermitian part of P_i A"""
    if is_hermitian(A): return np.real(v)
    return np.asarray(v)


def get_bulk(h,fac=0.8):
    """Return the bulk operator, the projector on the sites away from the
    edges (see _bulk_sites). A system with no such site, two layers or a
    ribbon two rows wide, has no bulk, and is refused rather than given a
    projector on no state, whose DOS would be zero"""
    out,dr,coordinate = _bulk_sites(h,fac=fac)
    if np.max(out)==0.:
        nd = len(np.unique(np.round(dr,8))) # distinct values across
        if h.dimensionality==0: window = " is at most fac="+str(fac)
        else: window = " lies within fac/2="+str(fac/2.)+" of 0.5, the middle"
        raise ValueError("this "+str(h.dimensionality)+"d system has no "
            "bulk sites: the bulk operator measures "+coordinate+", on the "
            "scale where the edges are at 0 and 1, and keeps the sites where "
            "it"+window+". The "
            +str(len(dr))+" sites take only "+str(nd)+" distinct values of "
            "it, none of them inside that window. A ribbon or a film with "
            "three or more evenly spaced rows or layers has a bulk, and a "
            "larger fac keeps more sites")
    return _bulk_matrix(h,out)


def _bulk_matrix(h,out):
    """The projector with the site weights out (0 or 1)"""
    from scipy.sparse import diags
    n = len(out) # number of sites
    out = diags([out],offsets=[0],shape=(n,n),dtype=np.complex128) # create matrix
    m = h.spinless2full(out) # return this matrix
    return m@m # return the square


def _bulk_sites(h,fac=0.8):
    """1 on the bulk sites and 0 on the edge ones, the coordinate that
    separates them, scaled to [0,1], and the name of that coordinate"""
    # the positions measured from their center, in a copy: centering the
    # geometry in place moved the caller's sites, and the radii were taken
    # from the positions read before it
    r = np.array(h.geometry.r,dtype=float)
    r = r - np.mean(r,axis=0)
    out = np.array([1. for ir in r]) # initialize
    eps = 1e-6 # so that rounding does not decide for a site at the limit
    # the coordinate that separates the edge from the bulk
    across = {0:"the distance to the center",1:"the y coordinate, across the "
            "ribbon",2:"the z coordinate, across the film"}
    def to_unit_interval(dr):
        """dr scaled to [0,1]; with no extent this divided by zero, and
        every site became bulk (and the edge operator zero) silently"""
        dr = dr - np.min(dr)
        if np.max(dr)<1e-10:
            raise ValueError("the bulk and edge operators of a "
                +str(h.dimensionality)+"d system separate the sites by "
                +across[h.dimensionality]+", and every site has the same "
                "value, so there is no edge to tell apart; build a finite "
                "flake, a ribbon or a film first")
        return dr/np.max(dr) # to interval 0,1
    if h.dimensionality==0:
        dr = r[:,0]**2 + r[:,1]**2 # radii
        dr = to_unit_interval(dr)
        out[fac+eps<dr] = 0.0 # set to zero
    elif h.dimensionality==1:
        dr = r[:,1] # y positions
        dr = to_unit_interval(dr)
        dr2 = dr - 0.5 # from the middle of the width
        out[fac/2.+eps<np.abs(dr2)] = 0.0 # set to zero
    elif h.dimensionality==2:
        dr = r[:,2] # z positions
        dr = to_unit_interval(dr)
        dr2 = dr - 0.5 # from the middle of the width
        out[fac/2.+eps<np.abs(dr2)] = 0.0 # set to zero
    else: # unsupported dimensionality
        raise NotImplementedError("the bulk operator is only implemented for "
                "Hamiltonians up to 2d")
    return out,dr,across[h.dimensionality]


def get_surface(self,**kwargs):
    """The projector on the edge sites, the complement of get_bulk. With
    no bulk sites (two layers) every site is at the edge"""
    m = _bulk_matrix(self,_bulk_sites(self,**kwargs)[0])
    return identity(m.shape[0]) - m 


def bulk1d(h,p = 0.5):
    return get_bulk(h,fac=1.-p/2.)

def get_xposition(h):  return get_position(h,mode="x")
def get_yposition(h):  return get_position(h,mode="y")
def get_zposition(h):  return get_position(h,mode="z")




def get_position(h,mode="z"):
  if mode=="x": pos = h.geometry.x
  elif mode=="y": pos = h.geometry.y
  elif mode=="z":  pos = h.geometry.z
  else:
      raise ValueError("unknown mode; the position operator accepts 'x', 'y' "
              "and 'z'")
  return _site_diagonal(h,pos)



from .spin import sx,sy,sz # import pauli matrices
 

from .operatortk.spin import get_sx
from .operatortk.spin import get_sy
from .operatortk.spin import get_sz







def get_rop(h,fun):
  """Operator for the calculation of a position expectation value"""
  return _site_diagonal(h,[fun(ri) for ri in h.geometry.r]) # once per site




def get_sublattice(h,mode="both"):
  """Sublattice operator"""
  if not h.geometry.has_sublattice:
      raise ValueError("the sublattice operator needs a geometry with a "
              "sublattice index")
  s = np.asarray(h.geometry.sublattice,dtype=float)
  if mode=="both": data = s
  elif mode=="A": data = (s+1.)/2.
  elif mode=="B": data = (-s+1.)/2.
  else:
      raise ValueError("unknown mode "+repr(mode)+"; the sublattice "
              "operator accepts 'both', 'A' and 'B'")
  return _site_diagonal(h,data)


def get_velocity(h):
  """Return the velocity operator"""
  if h.dimensionality==1:
    vk = current.current_operator(h)
    def f(w,k=[0.,0.,0.]):
        # matrix@vector is a (1,n) matrix for an np.matrix; return the shape
        # of w
        return np.asarray(vk(k)@w).reshape(np.shape(w))
    return f
  elif h.dimensionality in (2,3):
    if h.has_eh: # refused below by the Kubo setup, in the name of the
        # optical conductivity, which is not what was asked for here
        raise NotImplementedError("the velocity (and current) operator is "
            "not implemented in 2D and 3D for a Nambu (BdG) Hamiltonian: "
            "it is built from i[H,r], which is not the charge current of a "
            "BdG Hamiltonian; use the Hamiltonian without "
            "setup_nambu_spinor()")
    # the Cartesian band speed |<v>|, with v_alpha = i[H,r_alpha] built by
    # conductivitytk.kubo (the shared, benchmarked velocity: it applies
    # current.hk_derivative's 2*pi normalization, the reduced->Cartesian
    # Jacobian, and the intracell-bond term that the lattice gauge drops).
    # Building it out of raw current.derivative instead, as this used to,
    # got all three wrong -- the x and y derivative orders were also
    # swapped -- and the result was not even C3 invariant on a honeycomb
    # lattice: three symmetry-equivalent k-points of the same band came
    # out with three different speeds.
    from .conductivitytk.kubo import _setup,_velocities
    hm,orders,hkgen,jac,dr,cellvol,scale = _setup(h)
    # the k-point and the velocities of the last call, kept and read as
    # one object: the states of one k-point come in turn
    last = [None]
    def f(w,k=[0.,0.,0.]):
      key = tuple(np.asarray(k,dtype=float).ravel())
      kept = last[0]
      if kept is None or kept[0]!=key: # one build per k-point, not per state
        hk = hkgen(k) # Bloch Hamiltonian at this k-point
        kept = (key,_velocities(hm,orders,jac,dr,hk,k)) # Cartesian velocities
        last[0] = kept
      v = kept[1]
      vs =np.array([braket_wAw(w,v[a]).real for a in range(3)])
      return np.sqrt(vs.dot(vs))*w # return the modulus of the velocity
    return Operator(f,linear=False) # |<v>| depends on the state
  else:
    raise NotImplementedError("the velocity operator is only implemented "
      +"for dimensionality 1, 2 and 3, got dimensionality "
      +str(h.dimensionality))



get_current = get_velocity

from .operatortk.valley import get_valley
from .operatortk.inplane_valley import get_valley_taux, get_valley_tauy, \
        get_inplane_valley





def get_ipr(h):
    """The IPR operator, the state times the sum over the sites of the square
    of its density. The density of a site sums the components of the site,
    the spin and the electron and hole ones, as in ipr.ipr. It is not
    linear, so a degenerate level is first rotated to its maximally
    localized basis, which does not depend on the basis the diagonalization
    returned (operatortk.degenerate.localize)"""
    from .operatortk.degenerate import localize, site_density
    nc = (2 if h.has_spin else 1)*(2 if h.has_eh else 1) # per site
    op = Operator(lambda w,k=None: np.sum(site_density(w,nc)**2)*w,
            linear=False)
    op.level_basis = lambda V: localize(V,nc=nc)
    return op


def get_envelop(h,sites=[],d=0.3):
    """
    Return a list of operators that project on the different
    sites
    """
    # get a first neighbor Hamiltonian
    h0 = h.geometry.get_hamiltonian(has_spin=h.has_spin,is_sparse=True)
    m = h0.get_hk_gen()([0.,0.,0.]) # evaluate Hamiltonian at Gamma
    out = [] # output list
    for s in sites: # loop over sites
      c = m.getcol(s) # get column
      c = np.array(c.todense()) # transform into a dense matrix
      c = c.reshape(m.shape[0]) # 1D vector
      c = c*d # renormalize all the hoppings
      c[s] = 1.0 # set same atom to 1
      c = c/np.sum(c) # normalize the whole vector
      c = diags([c],[0],dtype=np.complex128) # create matrix
      out.append(c) # store matrix
    return out # return matrices


def get_sigma_minus(h):
    """Bloch generator of the sublattice lowering operator: a first
    neighbor hopping that starts only on sublattice A, so the intra-cell
    block is sigma_minus in the sublattice pseudospin.

    Note that get_hk_gen adds the Hermitian conjugate of the inter-cell
    hoppings, so the matrix this returns at finite k is not purely
    sigma_minus -- only its intra-cell block is."""
    def fun(r1,r2):
        i1 = h.geometry.get_index(r1,replicas=True)
        # get_index returns None for a position that is not in the cell or
        # any of its replicas; there is nothing to couple then. This used
        # to be unreachable, because `fun` was silently dropped by
        # get_hamiltonian (it is the old name of `tij`) and a plain
        # first-neighbor Hamiltonian was built instead
        if i1 is None: return 0.0
        if not h.geometry.sublattice[i1]==1: return 0.0
        dr = r1-r2 # distance
        if 0.9<dr.dot(dr)<1.1: return 1.0 # get first neighbor
        return 0.0
    import warnings
    with warnings.catch_warnings(): # not reciprocal on purpose, see above
        warnings.filterwarnings("ignore",message="the hopping function tij "
                "is not reciprocal")
        h0 = h.geometry.get_hamiltonian(has_spin=h.has_spin,fun=fun) # FN coupling
    hk = h0.get_hk_gen() # get generator
    return hk # return function









def get_operator(op,k=[0.,0.,0.],h=None):
    """Get a function that acts as an operator"""
    return Operator(op)


def get_berry(h,**kwargs):
    """Return the Berry curvature operator, B(k,e) at the energy e"""
    return Operator(topology.berry_operator(h,**kwargs),energy=state_energy(h))

def get_valley_berry(h,**kwargs):
    """Return Valley Berry operator"""
    return get_operator_berry(h,"valley",**kwargs)


def get_operator_berry(h,name,**kwargs):
    """Return Valley Berry operator"""
    op = get_matrix_operator(h,name) # matrix operator (handles composite names)
    return Operator(topology.berry_operator(h,operator=op,**kwargs),
            energy=state_energy(h))


def state_energy(h):
    """Return the function (w,k) that gives the energy <w|H(k)|w> of a state"""
    hk = h.copy().get_hk_gen() # h can change later
    def f(w,k):
        return float(braket_wAw(np.asarray(w).reshape(-1),hk(k)).real)
    return f



def get_sz_berry(h,**kwargs):
    """Return Valley Berry operator"""
    return get_operator_berry(h,"sz",**kwargs)


def get_matrix_operator(h,name,k=None,**kwargs):
    """Return a function that takes a matrix as input and returns another
    matrix"""
    if name in ["valley","valley_spin","spin_valley","valley_sz","sz_valley"]:
        op = get_valley(h,projector=True) # valley operator
        if algebra.ismatrix(op): # 0d: one matrix, and not a function of k
            v = op
            op = lambda m,k=None: v@m
        if name=="valley": return op
        sz = get_sz(h) # sz matrix (not an Operator wrapper)
        return lambda m,k=None: op(m,k=k)@sz # V m sz on a matrix m
    else:
        op = h.get_operator(name)
        return lambda m,k=None: op(m,k=k)


def bool_layer_array(g,n=0):
    """1 on the sites of the layer number n, counted from the lowest one (a
    negative n from the highest one), and 0 on the rest. A new layer starts
    where the sorted heights have a step above 1e-3, so that heights that
    differ by rounding are one layer"""
    z = np.asarray(g.z)
    order = np.argsort(z)
    layer = np.zeros(len(z),dtype=int) # the layer of each site
    layer[order[1:]] = np.cumsum(np.diff(z[order])>1e-3)
    return (layer==range(np.max(layer)+1)[n]).astype(float)


def get_valley_layer(self,n=0,**kwargs):
    """Get the valley operator for a specific layer"""
    ht = self.copy() # create a dummy
    fac = bool_layer_array(self.geometry,n=n) # create array
    ht.geometry.sublattice = self.geometry.sublattice * fac
    return get_valley(ht,**kwargs) # return the valley operator

def get_layer(self,n=0):
   """Projector on the layer number n, every orbital of its sites. For a
   Nambu Hamiltonian it is +1 on the electrons and on the holes, so that
   the projectors on all the layers add up to the identity"""
   return _site_diagonal(self,bool_layer_array(self.geometry,n=n))




def get_up(self):
    """Return up sector"""
    op = get_sz(self)
    return (op@op + op)/2.


def get_dn(self):
    """Return up sector"""
    op = get_sz(self)
    return (op@op - op)/2.


def get_potential(self,**kwargs):
    """The operator of a commensurate potential, its value at the position
    of the site on every spin and electron-hole component, as
    h.get_operator(V) gives for a Potential V"""
    from . import potentials
    return self.get_operator(potentials.commensurate_potential(self.geometry,
            amplitude=1.0,**kwargs))



def get_location(self,r=[0.,0.,0.]):
    "Return the closest index to a specific location"
    ir = self.geometry.closest_index(r)
    return index(self,n=[ir])


_site_sectors = (None,"electron") # the sector= of get_site


def get_site(H,index=0,sector=None):
    """Return the projector on the site number index, the spin and the
    electron-hole components of that entry of the geometry. The orbitals of
    a multi-orbital model are different entries at the same position, and
    each one has its own projector.

    For a Nambu Hamiltonian it is the projector on the whole site,
    electrons and holes, so that summed over the sites it is the identity
    and its DOS the quasiparticle LDOS, as ldos.dos_site_kpm gives; with
    sector="electron" only the electron part of the site, the projector
    that summed over the sites is get_electron. A normal Hamiltonian is all
    electrons, so sector does not change it"""
    if sector not in _site_sectors:
        raise ValueError("unknown sector="+repr(sector)+" of the site "
                "operator; the accepted ones are "
                +", ".join(repr(s) for s in _site_sectors))
    values = np.zeros(len(H.geometry.r)) # one value per site
    values[index] = 1.
    m = _site_diagonal(H,values)
    if H.has_eh and sector=="electron": m = csc(get_electron(H)@m)
    return Operator(m)


def get_correlator_ij(H,i=0,j=0):
    """Return a projector for the correlator ij"""
    d = len(H.geometry.r)
    # one nonzero entry: sparse, a dense d x d matrix was 6 GB for 10^4
    # spinful sites
    m = csc(([1.0],([i],[j])),shape=(d,d),dtype=np.complex128)
    m = H.spinless2full(m) # as full matrix
    return Operator(m) # return operator


from .operatortk.angularmomenta import get_angular_momenta
