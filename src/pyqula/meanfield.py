from __future__ import print_function
from scipy.sparse import csc_matrix,bmat,kron,identity
import numpy as np
from .multihopping import MultiHopping
from. import superconductivity
#from .scftypes import selfconsistency

dup = csc_matrix(([1.0],[[0],[0]]),shape=(2,2),dtype=np.complex128)
ddn = csc_matrix(([1.0],[[1],[1]]),shape=(2,2),dtype=np.complex128)
sp = csc_matrix(([1.0],[[1],[0]]),shape=(2,2),dtype=np.complex128)
sm = csc_matrix(([1.0],[[0],[1]]),shape=(2,2),dtype=np.complex128)
def zero(d): return csc_matrix(([],[[],[]]),shape=(d,d),dtype=np.complex128)


def element(i,n,p,d=2,j=None):
  if j is None: j=i
  o = csc_matrix(([1.0],[[d*i+p[0]],[d*j+p[1]]]),
                   shape=(n*d,n*d),dtype=np.complex128)  
  return o
  o = csc_matrix(([1.0],[[p[0]],[p[1]]]),shape=(d,d),dtype=np.complex128)
  m = [[None for i1 in range(n)] for i2 in range(n)]
  for i1 in range(n): m[i1][i1] = zero(d)
  m[i][j] = o.copy()
  return bmat(m) # return matrix



class interaction(): 
  def __init__(self):
    self.contribution = "AB" # assume that both operators contribute
    self.dir = [0,0,0] # unit cell to which to hop
    self.dhop = [0,0,0] # matrix that is affected

def hubbard_density(i,n,g=1.0):
  """Return pair of operators for a Hubbard mean field"""
  v = interaction()
  v.a = element(i,n,[0,0]) # value of the coupling
  v.b = element(i,n,[1,1]) # value of the coupling
  v.dir = [0,0,0] # direction of the interaction 
  v.g = g
  v.i = i
  v.j = i
  return v



def spinless_hubbard_density(i,n,g=1.0):
  """Return pair of operators for a Hubbard mean field"""
  v = interaction()
  v.a = element(i,n,[0,0],d=1) # value of the coupling
  v.b = element(i,n,[0,0],d=1) # value of the coupling
  v.dir = [0,0,0] # direction of the interaction 
  v.g = g
  v.i = i
  v.j = i
  return v







def hubbard_exchange(i,n,g=1.0):
  """Return pair of operators for a Hubbard mean field"""
  v = interaction()
  v.a = element(i,n,[0,1]) # value of the coupling
  v.b = element(i,n,[1,0]) # value of the coupling
  v.dir = [0,0,0] # direction of the interaction 
  v.g = -g # minus from fermion
  v.i = i
  v.j = i
  return v




def hubbard_pairing_ud(i,n,g=1.0):
  """Return pair of operators for a Hubbard mean field"""
  v = interaction()
  v.a = element(i,n,[0,2],d=4) # cc
  v.b = element(i,n,[2,0],d=4) # cdcd
  v.dir = [0,0,0] # direction of the interaction 
  v.g = g
  v.i = i
  v.j = i
  return v


def hubbard_pairing_du(i,n,g=1.0):
  """Return pair of operators for a Hubbard mean field"""
  v = interaction()
  v.a = element(i,n,[1,3],d=4) # cc
  v.b = element(i,n,[3,1],d=4) # cdcd
  v.dir = [0,0,0] # direction of the interaction 
  v.g = g
  v.i = i
  v.j = i
  return v




def v_pairing_uu(i,j,n,g=1.0,d=[0,0,0],channel="ee"):
  """Return pair of operators for a Hubbard mean field"""
  v = interaction()
  if channel=="ee": # ee channel
    v.a = element(i,n,[0,3],d=4,j=j) # cc
    v.b = element(j,n,[3,0],d=4,j=i) # cdcd
  elif channel=="hh":
    v.a = element(i,n,[3,0],d=4,j=j) # cc
    v.b = element(j,n,[0,3],d=4,j=i) # cdcd
  else:
      raise ValueError("unknown channel; the accepted ones are 'ee' and 'hh'")
  v.dir = d # direction of the interaction 
  v.g = g
  v.contribution = "A"
  v.i = i
  v.j = j
  return v


def v_pairing_dd(i,j,n,g=1.0,d=[0,0,0],channel="ee"):
  """Return pair of operators for a V mean field"""
  v = interaction()
  if channel=="ee": # ee channel
    v.a = element(i,n,[1,2],d=4,j=j) # cc
    v.b = element(j,n,[2,1],d=4,j=i) # cdcd
  elif channel=="hh":
    v.a = element(i,n,[2,1],d=4,j=j) # cc
    v.b = element(j,n,[1,2],d=4,j=i) # cdcd
  else:
      raise ValueError("unknown channel; the accepted ones are 'ee' and 'hh'")
  v.dir = d # direction of the interaction 
  v.g = g
  v.contribution = "A"
  v.i = i
  v.j = j
  return v


def v_pairing_du(i,j,n,g=1.0,d=[0,0,0]):
  """Return pair of operators for a V mean field"""
  v = interaction()
  v.a = element(i,n,[1,3],d=4,j=j) # cc
  v.b = element(j,n,[3,1],d=4,j=i) # cdcd
  v.dir = d # direction of the interaction 
  v.g = g
  v.i = i
  v.j = j
  return v




def v_ij(i,j,n,g=1.0,d=[0,0,0],spini=0,spinj=0):
  """Return pair of operators for a V mean field"""
  v = interaction()
  v.a = element(i,n,[spini,spini],d=2,j=j) # cc
  v.b = element(j,n,[spinj,spinj],d=2,j=i) # cdc
  v.dir = d # direction of the interaction 
  v.g = -g # this minus comes from commutation relations
  v.contribution = "A"
  v.i = i
  v.j = j
  return v


def v_ij_spinless(i,j,n,g=1.0,d=[0,0,0]):
  """Return pair of operators for a V mean field"""
  v = interaction()
  v.a = csc_matrix(([1.0],[[i],[j]]),shape=(n,n),dtype=np.complex128) # cc
  v.b = csc_matrix(([1.0],[[j],[i]]),shape=(n,n),dtype=np.complex128) # cdc
  v.dir = d # direction of the interaction 
  v.dhop = d # direction of the interaction 
  v.g = -g # this minus comes from commutation relations
  v.contribution = "A"
  v.i = i
  v.j = j
  return v


def v_ij_density_spinless(i,j,n,g=1.0,d=[0,0,0],contribution="AB"):
  """Return pair of operators for a V mean field"""
  v = interaction()
  v.a = csc_matrix(([1.0],[[i],[i]]),shape=(n,n),dtype=np.complex128) # cc
  v.b = csc_matrix(([1.0],[[j],[j]]),shape=(n,n),dtype=np.complex128) # cdc
  v.dir = d # direction of the neighbor
  v.dhop = [0,0,0] # hopping that is affected
  v.g = g 
  v.contribution = contribution
  v.i = i
  v.j = j
  return v



symmetry_breaking = ["magnetic","antiferro","ferroX","ferroY",
        "ferroZ","Charge density wave","Haldane",
        "kanemele","rashba","s-wave superconductivity"]

spinful_guesses = ["Fully random","dimerization"]

spinful_guesses += symmetry_breaking


def require_nambu(h,mode):
  """Complain if a superconducting guess is asked of a Hamiltonian without
  the electron-hole (Nambu) degree of freedom"""
  from .check import require_nambu as _require
  _require(h,"mean-field guess mode '"+str(mode)+"' is a superconducting "
    +"order parameter, so it")


def require_spin(h,mode):
  """Complain if a spinful guess is asked of a spinless Hamiltonian"""
  from .check import require_spin as _require
  _require(h,"mean-field guess mode '"+str(mode)+"'")


def require_sublattice(h,mode):
  """Complain if a sublattice-modulated guess is asked of a geometry
  that carries no sublattice label"""
  from .check import require_sublattice as _require
  _require(h,"mean-field guess mode '"+str(mode)+"' seeds the order with "
    +"the sublattice, so it")


# The mean-field guesses live in a registry (mode -> builder) rather than in
# an if/elif chain, so known_guesses below is derived from the dispatch
# instead of being a second list kept in sync by hand, and adding a guess is
# one entry. Every builder takes the Hamiltonian, a cleaned multicell copy of
# it, the amplitude and the mode name, and returns the guess: either the
# intracell matrix or a hopping dictionary, whichever the channel needs.


def _guess_ferro(h,h0,fun,mode):
    require_spin(h,mode) ; h0.add_zeeman(fun) ; return h0.intra

def _guess_magnetic(h,h0,fun,mode):
    require_spin(h,mode)
    h0.add_zeeman(lambda x: np.random.random(3)*fun)
    return h0.intra

def _guess_ferro_axis(axis):
    """Builder for a ferromagnetic guess along one Cartesian axis"""
    def f(h,h0,fun,mode):
        m = [0.,0.,0.] ; m[axis] = fun
        require_spin(h,mode) ; h0.add_zeeman(m) ; return h0.intra
    return f

def _number(fun,mode):
    """The amplitude fun of a guess that takes only a number"""
    if callable(fun) or np.ndim(fun)!=0:
        raise TypeError("the '"+str(mode)+"' guess takes a number as fun, "
          "its amplitude, and got "+str(type(fun).__name__))
    return fun


# The guesses below have amplitude one when fun is not given, as before
# they took fun at all (they ignored it, so fun=10 gave the same matrix as
# fun=0.1); default_fun keeps that, and an explicit fun scales them.
def _guess_randomXY(h,h0,fun,mode):
    fun = _number(fun,mode)
    def f(r):
        m = [np.random.random()-0.5,np.random.random()-0.5,0.]
        m = np.array(m)
        return fun*m/np.sqrt(m.dot(m))
    require_spin(h,mode) ; h0.add_zeeman(f)
    return h0.get_hopping_dict()
_guess_randomXY.default_fun = 1.0

def _guess_random(h,h0,fun,mode):
    """A fully random Hermitian guess, built from h itself rather than
    from the cleaned copy: every hopping of the dictionary is replaced.
    For a sparse h the random entries are drawn on its sparsity pattern
    and on the onsite block of every site (its spin, and its Nambu
    partners if any), so the guess stays sparse: a dense random matrix
    would make the first mean-field Hamiltonian of a large system dense"""
    fun = _number(fun,mode)
    dd = h.get_dict()
    for key in dd:
        n = dd[key].shape[0]
        if h.is_sparse: dd[key] = _random_on_pattern(h,dd[key],key)
        else:
            dd[key] = np.random.random((n,n))-.5 + 1j*(np.random.random((n,n))-.5)
    dd = MultiHopping(dd)
    dd = dd + dd.get_dagger()
    return (fun*dd).get_dict()
_guess_random.default_fun = 1.0

def _random_on_pattern(h,m,key):
    """Random complex entries on the nonzeros of the sparse matrix m, and,
    for the onsite matrix, on the block of every site"""
    from scipy.sparse import coo_matrix
    from .algebra import block_diagonal
    p = abs(coo_matrix(m)) # pattern of m
    if key==(0,0,0): # every orbital of a site with every other one
        ns = len(h.geometry.r) # number of sites
        b = m.shape[0]//ns # orbitals per site
        p = p + abs(block_diagonal(np.ones((ns,b,b))))
    p = coo_matrix(p)
    data = np.random.random(p.nnz)-.5 + 1j*(np.random.random(p.nnz)-.5)
    return coo_matrix((data,(p.row,p.col)),shape=m.shape).tocsc()


def _guess_dimerization(h,h0,fun,mode):
    return guess(h,mode="random",fun=_number(fun,mode))
_guess_dimerization.default_fun = 1.0

def _guess_kekule(h,h0,fun,mode):
    h0.turn_multicell()
    h0.add_kekule(fun)
    return h0.get_hopping_dict()

def _guess_haldane(h,h0,fun,mode):
    h0.add_haldane(fun) ; return h0.get_hopping_dict()

def _guess_rashba(h,h0,fun,mode):
    require_spin(h,mode) ; h0.add_rashba(fun)
    return h0.get_hopping_dict()

def _guess_kanemele(h,h0,fun,mode):
    require_spin(h,mode) ; h0.add_kane_mele(fun)
    return h0.get_hopping_dict()

def _guess_antihaldane(h,h0,fun,mode):
    """Built from a fresh copy of h rather than from h0, which has already
    been turned multicell -- add_antihaldane wants the original form"""
    h = h.copy() ; h.clean() ; h.add_antihaldane(fun)
    return h.get_hopping_dict()

def _guess_CDW(h,h0,fun,mode):
    fun = _number(fun,mode)
    require_sublattice(h,mode)
    h0.add_onsite(fun*np.array(h.geometry.sublattice)) ; return h0.intra
_guess_CDW.default_fun = 1.0

def _guess_potential(h,h0,fun,mode):
    h0.add_onsite(fun) ; return h0.intra

def _guess_antiferro(h,h0,fun,mode):
    require_spin(h,mode) ; h0.add_antiferromagnetism(fun) ; return h0.intra

def _guess_imbalance(h,h0,fun,mode):
    h0.add_sublattice_imbalance(fun) ; return h0.intra

def _guess_swave(h,h0,fun,mode):
    require_nambu(h,mode) ; h0.add_swave(fun) ; return h0.intra

def _guess_pwave(h,h0,fun,mode):
    require_nambu(h,mode)
    for t in h0.hopping: t.m *= 0. # clean
    # px+ipy pairing with d along (1,1,1), so that the equal-spin (d in the
    # plane) and the opposite-spin (d along z) triplets are both seeded
    h0.add_pairing(delta=fun,mode="pwave",d=np.array([1.,1.,1.])/np.sqrt(3.))
    hop = dict()
    hop[(0,0,0)] = h0.intra
    for t in h0.hopping: hop[tuple(t.dir)] = t.m
    return hop


# mode -> builder(h,h0,fun,mode); several names are aliases of one builder
_guesses = {
  "ferro": _guess_ferro,
  "magnetic": _guess_magnetic,
  "ferroX": _guess_ferro_axis(0),
  "ferroY": _guess_ferro_axis(1),
  "ferroZ": _guess_ferro_axis(2),
  "randomXY": _guess_randomXY,
  "XY": _guess_randomXY,
  "random": _guess_random,
  "Fully random": _guess_random,
  "dimerization": _guess_dimerization,
  "kekule": _guess_kekule,
  "Haldane": _guess_haldane,
  "rashba": _guess_rashba,
  "kanemele": _guess_kanemele,
  "antihaldane": _guess_antihaldane,
  "valley": _guess_antihaldane,
  "CDW": _guess_CDW,
  "Charge density wave": _guess_CDW,
  "potential": _guess_potential,
  "antiferro": _guess_antiferro,
  "imbalance": _guess_imbalance,
  "swave": _guess_swave,
  "s-wave superconductivity": _guess_swave,
  "pwave": _guess_pwave,
  }


# every mode understood by guess(), derived from the dispatch above
known_guesses = list(_guesses)


def get_guess_names():
    """Return every mean-field initialization that guess() accepts"""
    return list(_guesses)


def _is_zero(mf):
    """Whether a guess, a matrix or a hopping dictionary, dense or sparse,
    has no entry that is not zero"""
    ms = mf.values() if isinstance(mf,dict) else [mf]
    return all(m is None or m.shape[0]==0 or abs(m).max()==0. for m in ms)


def guess(h,mode="ferro",fun=None,coupling=0.):
  """Return a mean field matrix guess given a certain Hamiltonian. fun is
  its amplitude, in the units of h. When it is not given it is the largest
  hopping of h times 0.1, or times 1 for the CDW, random,
  randomXY and dimerization guesses (the default_fun of their builder).
  coupling is the largest coupling of the interaction, the unit of that
  amplitude for an h without any hopping (multicell.energy_unit), which the
  mean-field loops give.

  A guess that comes out zero raises a ValueError, unless fun is zero: the
  loop would start without the order that was asked for"""
  if mode not in _guesses:
      raise ValueError("Unrecognized mean-field initialization '"+str(mode)
        +"'. Known modes: "+str(sorted(set(known_guesses))))
  if fun is None: # in units of the largest hopping
      from .multicell import energy_unit
      fun = getattr(_guesses[mode],"default_fun",1e-1)*energy_unit(h,coupling)
  from .embedding import Embedding
  # the guess of an embedded cell is the one of the cell alone, in the unit
  # of the crystal
  embedded = isinstance(h,Embedding)
  if embedded: h = h.get_cell_hamiltonian()
  h0 = h.copy() # copy Hamiltonian
  h0 = h0.get_multicell() # multicell
  h0.clean() # clean the Hamiltonian
  mf = _guesses[mode](h,h0,fun,mode)
  if _is_zero(mf) and (callable(fun) or np.any(fun)):
      where = "this Hamiltonian"
      if embedded: where = "the embedded cell, taken without its crystal"
      raise ValueError("the mean-field guess '"+str(mode)+"' is zero on "
        +where+", so the loop would start without that order. An order on "
        "the bonds needs a cell with sites that have such bonds: take a "
        "larger cell, another guess, or give mf as a matrix")
  return mf






def _spin_parts(m):
    """The x, y and z spin components of a multihopping, the d_a of
    m = d_0 + sum_a d_a sigma_a"""
    out = [dict(),dict(),dict()]
    for key,mk in m.get_dict().items():
        mk = csc_matrix(mk)
        uu,ud = mk[0::2,0::2],mk[0::2,1::2]
        du,dd = mk[1::2,0::2],mk[1::2,1::2]
        for (o,d) in zip(out,(ud+du,1j*(ud-du),uu-dd)): o[key] = d/2.
    return [MultiHopping(o) for o in out]


def _moments_projection(h,dd):
    """The projection of the difference dd on the magnetic order that has the
    direction of its own exchange field on every site, any texture. For a
    ferromagnet it is the projection on the ferromagnetic order"""
    if not h.has_spin: return 0.
    fields = [csc_matrix(p.get_dict()[(0,0,0)]).diagonal().real
            for p in _spin_parts(dd)]
    fields = np.array(fields).reshape((3,len(h.geometry.r),-1)).sum(axis=2)
    return 2.*np.sum(np.linalg.norm(fields,axis=0))


def _projection(dd,s,d0):
    """The size of the projection of the difference dd on the order s, whose
    reference is d0. A staggered moment, a Kane-Mele and a Rashba coupling
    can have any spin axis, so theirs is the largest projection over the
    rotations of the spin, the sum of the singular values of the overlap of
    the spin components"""
    if s not in ("antiferro","kanemele","rashba"): return abs(dd.dot(d0))
    m = [[2.*a.dot(b) for b in _spin_parts(d0)] for a in _spin_parts(dd)]
    return np.sum(np.linalg.svd(np.array(m),compute_uv=False))


def _without_uniform_part(h,d0):
    """The onsite reference d0 minus its average over the sites. A field
    staggered between two sublattices with different numbers of sites has a
    uniform part, on which a ferromagnet or a shift of the Fermi level
    would project"""
    ns = len(h.geometry.r)
    m = csc_matrix(d0.get_dict()[(0,0,0)])
    b = m.shape[0]//ns # orbitals of a site, with its spin and Nambu ones
    P = kron(np.ones((1,ns)),identity(b)) # sum over the sites
    return MultiHopping({(0,0,0): m - kron(identity(ns),P@m@P.T/ns)})


def _symmetry_references(h,s):
    """The references of the order s: the guess of that name, and for an
    s-wave pairing the ones of its two phases, 0 and pi/2, since the phase
    is a gauge. The staggered ones are taken without their uniform part. An
    empty list if h cannot have this order"""
    funs = [1.,1j] if s=="s-wave superconductivity" else [1.]
    try: out = [MultiHopping(guess(h,s,fun=f)) for f in funs]
    except Exception: return [] # no spin, no sublattice, no Nambu
    if s in ("antiferro","Charge density wave"):
        out = [_without_uniform_part(h,d0) for d0 in out]
    return out


def _without_symmetric_part(h0,dd):
    """The difference dd without its projection on a shift of the Fermi
    level and on h0 itself, a rescaling of its hoppings. The two have every
    symmetry of h0, so they break none"""
    h1 = h0.copy()
    h1.shift_fermi(1.) # with Nambu, -1 on the holes
    d0 = h0.get_multihopping()
    refs = [r for r in (h1.get_multihopping()-d0,d0) if r.norm()>0.]
    g = np.array([[a.dot(b).real for b in refs] for a in refs])
    c = np.linalg.lstsq(g,np.array([a.dot(dd).real for a in refs]),
            rcond=None)[0]
    for (x,r) in zip(c,refs): dd = dd - float(x)*r
    return dd


def _site_norm(dd,ns):
    """The size of the multihopping dd, the largest one over the ns sites of
    the cell of the root of the sum of |dd_ij|^2 over the sites j, so it does
    not grow with the cell"""
    from scipy.sparse import coo_matrix
    out = np.zeros(ns)
    for m in dd.get_dict().values():
        m = coo_matrix(m)
        np.add.at(out,m.row//(m.shape[0]//ns),np.abs(m.data)**2)
    return np.sqrt(np.max(out))


def identify_symmetry_breaking(h0,h,as_string=False,tol=1e-3):
    """Given two Hamiltonians, identify what is the symmetry
    breaking between them. An order is named when the projection of their
    difference on it, per site, is above tol, in units of the largest hopping
    of h0, so the names are the same in a supercell.
    The names do not depend on the phase of the pairing nor on a global
    rotation of the spin, apart from the ones that hold an axis: ferroX,
    ferroY, ferroZ and those of the triplet pairing. A shift of the Fermi
    level and a rescaling of the hoppings of h0 break no symmetry. What is
    left when no order is named and the difference is not of these two
    kinds, such as a Fock term on the bonds that h0 does not have, may
    keep every symmetry or not, and is called a mean field of no known
    order"""
    from .multicell import hopping_scale
    from .embedding import Embedding
    scale = hopping_scale(h0) or 1. # a zero Hamiltonian has no unit
    if isinstance(h0,Embedding): # the two embedded cells, alone
        h0,h = h0.get_cell_hamiltonian(),h.get_cell_hamiltonian()
    dt0 = h0.get_multihopping() # first multihopping
    dt = h.get_multihopping() # second multihopping
    dd = dt0 - dt # difference between Hamiltonians
    out = [] # empty list
    ns = len(h0.geometry.r) # number of sites
    if _site_norm(dd,ns)>tol*scale: # non-zero
        for s in symmetry_breaking: # loop over contributions
            if s=="magnetic": proj = [_moments_projection(h0,dd)]
            else: proj = [_projection(dd,s,d0)
                    for d0 in _symmetry_references(h,s)]
            if np.linalg.norm(proj)/ns>tol*scale: out.append(s) # per site
        h1 = h0.copy() # copy
        h1.set_multihopping(dd) # set the difference
        out += superconductivity.identify_superconductivity(h1,tol=tol,
                scale=scale) # check SC
    else: out = ["No symmetry breaking"]
    if len(out)==0: # none of the known orders
        if _site_norm(_without_symmetric_part(h0,dd),ns)>tol*scale:
            out = ["Mean field of no known order"]
        else: out = ["No symmetry breaking"]
    if as_string: # return as a string
        out2 = ""
        for o in out: out2 += o + ", "
        return out2
    return out


def order_parameter(self,name):
    mf = self.hamiltonian - self.hamiltonian0 # mean field
    if name=="even_SC":
        from .sctk.orderparameter import singlet
        return singlet(mf)
    elif name=="odd_SC":
        from .sctk.orderparameter import triplet
        return triplet(mf)
    else:
        raise ValueError("unknown order parameter; the accepted ones are "
                "'even_SC' and 'odd_SC'")




from .scftk.convergence import MeanFieldConvergenceError


def _raising(engine):
    """The engine as a public entry point: a loop that stops before tol
    raises MeanFieldConvergenceError, as the get_*_mean_field_hamiltonian
    methods do, so an unconverged state is never returned silently. Pass
    check_convergence=False to get the SCF object back with
    .converged=False instead (the scftk engines themselves always do)."""
    from functools import wraps
    from .scftk.convergence import require_converged
    @wraps(engine)
    def f(*args,check_convergence=True,**kwargs):
        scf = engine(*args,**kwargs)
        if check_convergence: require_converged(scf)
        return scf
    return f


from .scftk import densitydensity

hubbardscf = _raising(densitydensity.hubbard)
Vinteraction = _raising(densitydensity.Vinteraction)

from .scftk import densitydensity_kpm

hubbardscf_kpm = _raising(densitydensity_kpm.hubbard_kpm)
Vinteraction_kpm = _raising(densitydensity_kpm.Vinteraction_kpm)

from .scftk.potentials import keldysh

from .scftk import spinspin

SzSz = _raising(spinspin.SzSz)
SxSx = _raising(spinspin.SxSx)
SySy = _raising(spinspin.SySy)
Jinteraction = _raising(spinspin.Jinteraction)
VJinteraction = _raising(spinspin.VJinteraction)
