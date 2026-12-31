from __future__ import print_function
import numpy as np
from scipy.sparse import csc_matrix

def equal(m1,m2,tol=1e-4):
  """Check if two matrices are the same"""
  if np.max(np.abs(m1-m2))>tol:
#    print(csc_matrix(m1-m2))
    print("Maximum difference",np.max(np.abs(m1-m2)))
#    print("\n")
#    print(csc_matrix(m2))
    return False
  else: return True





def check_hermitian(h,tol=1e-5):
  hk = h.get_hk_gen() # get generator
  m = hk(np.random.random(3)) # random k-point
  if not equal(m,np.conjugate(m).T,tol=tol):
    raise ValueError("the Hamiltonian is not Hermitian, the largest "
            "deviation of h(k) from its adjoint is "
            +str(np.max(np.abs(m-np.conjugate(m).T))))





def check_hamiltonian(h,tol=1e-5):
  """Do various checks in Hamiltonian, to ensure that nothing weird happens"""
  hk = h.get_hk_gen() # get generator
  if not h.non_hermitian: check_hermitian(h,tol=tol)
  if h.has_eh and not h.has_spin:
    raise ValueError("a Nambu Hamiltonian is always spinful in pyqula, and "
      "this one has has_eh=True with has_spin=False. Build it with "
      "h.setup_nambu_spinor() or h.add_swave(...), which make a spinless "
      "Hamiltonian spinful first")
  if h.has_eh: # if it has electron hole degree of freedom
    v = np.random.random(3) # random kpoint
    m1 = hk(v) # Hamiltonian
    m2 = hk(-v) # Hamiltonian in time reversal point
    from .superconductivity import eh_operator
    eh = eh_operator(m1) # get the function
    if not equal(m1,-eh(m2),tol=tol): 
      raise ValueError("the Hamiltonian does not have electron-hole "
              "symmetry, the largest deviation of h(k) from -eh(h(-k)) is "
              +str(np.max(np.abs(m1+eh(m2)))))
    print("CHECKED that the Hamiltonian has electron-hole symmetry")


def check_dict(mf):
    """Check a dictionary with hopping, like the one used for mean field"""
    for key in mf:
        key2 = tuple([-i for i in key])
        m1 = mf[key]
        m2 = mf[key2]
        if not equal(m1,np.conjugate(m2).T):
            print(key,key2)
            print("First")
            print(m1)
            print("Second")
            print(m2)




# Hilbert-space guards
#
# A routine that needs the spin or the electron-hole (Nambu) degree of
# freedom used to raise its own hand-written ValueError, so the same
# requirement was worded ~30 different ways across the package and a new
# routine had to reinvent both the wording and the remedy. These
# functions are the single home for it: each takes the Hamiltonian and a
# noun phrase naming what needs the degree of freedom, and supplies the
# fixed tail that tells the user how to get it.
#
#     require_spin(h,"an exchange field")
#     -> "an exchange field needs a spinful Hamiltonian; call
#         h.turn_spinful() first, or build it with
#         g.get_hamiltonian(has_spin=True)"


def require_spin(h,what):
  """Raise unless h carries the spin degree of freedom

  what: the noun phrase the message opens with, naming the routine or
      quantity that needs spin (e.g. "the Kane-Mele coupling").
  """
  if not h.has_spin:
      raise ValueError(str(what)+" needs a spinful Hamiltonian; call "
        "h.turn_spinful() first, or build it with "
        "g.get_hamiltonian(has_spin=True)")


def require_nambu(h,what):
  """Raise unless h carries the electron-hole (Nambu) degree of freedom

  what: the noun phrase the message opens with, naming the routine or
      quantity that needs the Nambu spinor (e.g. "the d-vector").
  """
  if not h.has_eh:
      raise ValueError(str(what)+" needs a Nambu Hamiltonian, with the "
        "electron-hole degree of freedom; call h.setup_nambu_spinor() "
        "first")


FIRST_NEIGHBORS = (0.99,1.01) # squared distances of the first neighbors


def require_bonds(g,what,window=FIRST_NEIGHBORS):
  """Raise unless the geometry g has a pair of sites on the bond length
  that a term joins, since the term would then add nothing with no error,
  and for the first neighbors also unless it has all of them
  (require_every_bond). A system without two sites at different positions,
  such as a single impurity, has no bond at all and passes

  what: the noun phrase the message opens with (e.g. "the Rashba coupling")
  window: the range of squared distances that the term takes as this bond
  """
  from scipy.spatial import cKDTree
  from .specialhopping import cells_within
  bounds = np.sqrt(window)
  r = np.array(g.r,dtype=np.float64)
  tree = cKDTree(r)
  for d in cells_within(g,bounds[1]): # the cell 0 first
      R = d[0]*g.a1 + d[1]*g.a2 + d[2]*g.a3
      below,within = tree.count_neighbors(cKDTree(r+R),bounds)
      if within>below: # there is such a bond
          if tuple(window)==FIRST_NEIGHBORS: require_every_bond(g,what)
          return
  ds = g.neighbor_distances(n=1)
  if len(ds)==0: return # no two sites at different positions
  raise ValueError(str(what)+" joins the sites at distance "
    +str(np.round(np.sqrt(np.mean(window)),2))+", and this geometry has no "
    "such pair, so it would be zero. Lengths have to be in units of the "
    "first-neighbor distance, which in this geometry is "+str(ds[0]))


def require_every_bond(g,what,window=FIRST_NEIGHBORS,near=(0.8,1.2)):
  """Raise if a site of the geometry g has first neighbors at different
  distances and not all of them are in the window, as in a strained lattice.
  A term on the bonds of length 1 would leave out the other ones: the Haldane
  gap of a honeycomb lattice strained by 0.6 percent is zero, and its default
  hopping would keep one bond of three.

  window: the range of squared distances that the term takes as this bond

  Every built-in lattice has its second neighbors at sqrt(2) or beyond, so a
  distance inside near is a first-neighbor bond of another length. Only the
  bonds of the same site are compared, so that two layers with different
  bond lengths pass.

  The distance between layers can be any. Below three dimensions the sites at
  a height that differs by half a bond or more are in another layer and are
  not counted. In a 3D crystal the vertical pairs out of the window are not
  counted, those between planes on top of each other, so a cubic lattice
  strained along z only is not refused, although its vertical bonds are left
  out of the term"""
  from scipy.spatial import cKDTree
  from .specialhopping import cells_within
  r = np.array(g.r,dtype=np.float64)
  tree = cKDTree(r)
  length = np.zeros(len(r)) # of a bond out of the window, for each site
  low = np.full(len(r),np.inf) # the shortest bond of each site
  high = np.zeros(len(r)) # and the longest one
  for d in cells_within(g,near[1]):
      r2 = r + d[0]*g.a1 + d[1]*g.a2 + d[2]*g.a3
      m = tree.sparse_distance_matrix(cKDTree(r2),near[1],
              output_type="ndarray")
      m = m[m["v"]>near[0]]
      dr = r[m["i"]] - r2[m["j"]]
      first = (m["v"]**2>window[0]) & (m["v"]**2<window[1])
      if g.dimensionality<3: keep = np.abs(dr[:,2])<0.5 # in the same layer
      else: keep = first | (np.hypot(dr[:,0],dr[:,1])>1e-3) # not vertical
      m,first = m[keep],first[keep]
      np.minimum.at(low,m["i"],m["v"])
      np.maximum.at(high,m["i"],m["v"])
      length[m["i"][~first]] = m["v"][~first]
  bad = np.flatnonzero((length>0.) & (high-low>1e-3)) # of several lengths
  if len(bad)>0:
      i = bad[0]
      raise ValueError(str(what)+" joins the sites at distance 1, and the "
        "site "+str(i)+" of this geometry has first neighbors at distances "
        "from "+str(np.round(low[i],4))+" to "+str(np.round(high[i],4))+", "
        "so only a part of its bonds, or none, would get the term. The "
        "bonds have to be between "+str(np.round(np.sqrt(window[0]),3))
        +" and "+str(np.round(np.sqrt(window[1]),3))+". For a strained "
        "lattice keep the geometry without strain and change the hoppings "
        "with h.add_strain, or give the term as a hopping function of the "
        "two positions")


def require_hermitian(h,what):
  """Raise unless h is Hermitian, for a routine that diagonalizes H(k) with
  a Hermitian solver, which reads one triangle of the matrix and so drops
  the gain and the loss with no error

  what: the noun phrase the message opens with, naming the routine or
      quantity (e.g. "the response function").
  """
  if getattr(h,"non_hermitian",False):
      raise NotImplementedError(str(what)+" is only implemented for a "
        "Hermitian Hamiltonian, and this one is non-Hermitian "
        "(h.non_hermitian=True)")


def require_hermitian_term(h,m,what):
  """Raise when the term m added to h is not Hermitian and h is built as a
  Hermitian Hamiltonian, whose spectrum is computed with a Hermitian
  solver, which would drop the gain and the loss with no error

  m: the matrix added to the unit cell, or a dictionary of matrices, cell
      (n1,n2,n3) -> matrix, for a term with hoppings between cells.
  what: the noun phrase the message opens with, naming the term (e.g.
      "the onsite energy").
  """
  if h.non_hermitian: return
  from .multihopping import _max_abs
  from .algebra import dagger
  if type(m)!=dict: m = {(0,0,0):m}
  def adjoint(d): # the matrix to the cell -d, as it is seen from the cell d
      m2 = m.get(tuple(-x for x in d))
      return 0.*m[d] if m2 is None else dagger(m2)
  error = max(_max_abs(m[d]-adjoint(d)) for d in m)
  if error==0.: return
  old = getattr(h,"intra",None) # None while h is being built
  size = max([_max_abs(m[d]) for d in m]+([] if old is None else [_max_abs(old)]))
  if error>1e-8*size: # above the rounding of the matrix elements
      raise ValueError(str(what)+" is not Hermitian, it differs from its "
        "adjoint by up to %.3g, and this Hamiltonian is built as a "%error
        +"Hermitian one. For a gain, a loss or a non-reciprocal hopping "
        "build it with g.get_hamiltonian(non_hermitian=True)")


def require_real_strength(h,t,what):
  """The strength t of a coupling whose matrix is Hermitian for a real
  strength only, as the spin-orbit ones. A complex one raises when h is
  built as Hermitian. The strength and not the matrix is checked, since the
  hopping to a cell -d is stored as the adjoint of the one to d, which
  would hide the complex part

  t: a number, an array, or a function of the position, which is returned
      with the check on each of its values.
  what: the noun phrase the message opens with (e.g. "the Haldane
      coupling").
  """
  if h.non_hermitian: return t
  def checked(v):
      if np.any(np.abs(np.imag(v))>1e-8*np.abs(v)):
          raise ValueError(str(what)+" has a complex strength, %s, which is "%v
            +"not Hermitian, and this Hamiltonian is built as a Hermitian "
            "one. For a gain or a loss build it with "
            "g.get_hamiltonian(non_hermitian=True)")
      return v
  if callable(t): return lambda r: checked(t(r))
  return checked(t)


def require_index(i,n,what,name="i"):
  """Raise unless i is an index between 0 and n-1. A kernel that indexes
  without checking reads past the end of its arrays, and a slice past the
  end is empty and gives zero, so neither of them stops by itself

  what: the plural noun of the things counted, "sites" or "orbitals"
  name: the name of the index in the call
  """
  if not 0<=i<n:
      raise ValueError("the index "+name+"="+str(i)+" is out of range, the "
        "Hamiltonian has "+str(n)+" "+what+", counted from 0")


def require_sublattice(h,what):
  """Raise unless the geometry of h is labeled with a sublattice

  Sublattice-resolved quantities are silently meaningless without it --
  several callers used to return None or an array of zeros instead of
  saying so.
  """
  g = h.geometry if hasattr(h,"geometry") else h # accept a Geometry too
  if not g.has_sublattice:
      raise ValueError(str(what)+" needs a geometry with a sublattice, and "
        "this one has none. Build a cell that fits the modulation and label "
        "it -- g = g.get_supercell(2) followed by g.get_sublattice(), which "
        "two-colors the lattice -- or pass an explicit input instead")


def require_staggering(h,what):
  """Raise unless the geometry of h is labeled with two sublattices, whose
  labels are the sign tau_i=+-1 that the term or operator what follows.
  With three or more the label is an index 0,1,2,..., and a term that takes
  it as a weight is not the one asked for. Labels with a negative one are
  signs written by hand, and they are accepted for any number"""
  require_sublattice(h,what)
  n = h.geometry.sublattice_number
  if n!=2 and not np.any(np.array(h.geometry.sublattice)<0):
      raise ValueError(str(what)+" follows the sign tau_i=+-1 of two "
        "sublattices, and this geometry has "+str(n)+", labeled by an index "
        "0,1,2,... instead of a sign")
