import numpy as np
from scipy.sparse import coo_matrix,issparse
from ..geometrytk.bloch import bloch_phases
from ..multihopping import _max_abs

# a matrix with every element below it is no hopping, in units of the largest
# hopping (hopping_cut)
tol_range = 1e-7


#def kchain_dense_old(h,k):
#  """ Return the kchain Hamiltonian """
#  if h.dimensionality != 2: raise
#  if h.is_multicell: h = h.get_no_multicell() # redefine
#  tky = h.ty*np.exp(1j*np.pi*2.*k)
#  tkxy = h.txy*np.exp(1j*np.pi*2.*k)
#  tkxmy = h.txmy*np.exp(-1j*np.pi*2.*k)  # notice the minus sign !!!!
#  # chain in the x direction
#  ons = h.intra + tky + np.conjugate(tky).T  # intra of k dependent chain
#  hop = h.tx + tkxy + tkxmy  # hopping of k-dependent chain
#  return (ons,hop)


class PreparedChain():
    """What kchain reads from h that does not depend on k: the range of
    the hoppings in any direction (nn) and along the chain (nchain), and
    the hoppings themselves (cell_hoppings), once check_dagger_pairs has
    seen that each backward one along the chain is the dagger of the
    forward one. A loop
    over k-points and energies on one Hamiltonian prepares it once
    (prepare_kchain) instead of at every call. It holds the matrices of h,
    not copies, so it is valid only while h is not changed"""
    def __init__(self,h):
        self.nn = detect_longest_hopping(h) # it reads every hopping
        self.nchain = detect_longest_hopping(h,axis=h.dimensionality-1)
        check_dagger_pairs(h) # a chain is given by its forward hoppings
        self.cell = cell_hoppings(h)


def prepare_kchain(h): return PreparedChain(h)


def kchain(h,prepared=None,**kwargs):
    """The chain of h along its last lattice vector at the transverse
    momentum k: its onsite matrix and the hopping t1 to the next cell, and
    also t2 when the hoppings reach the second cell along the chain. The
    hoppings across the chain can have any range, they are a sum with
    phases. prepared is prepare_kchain(h), when the caller already has it"""
    if prepared is None: prepared = PreparedChain(h)
    if prepared.nchain<=1:
        return kchain_NN(h,cell=prepared.cell,**kwargs) # only NN coupling
    elif prepared.nchain==2:
        return kchain_NNN(h,cell=prepared.cell,**kwargs) # include NNN
    else:
        raise NotImplementedError("kchain only supports hoppings up to "
                "second-neighbor cells along the chain, and this "
                "Hamiltonian couples cells further apart; get_1dh takes "
                "any range")


def cell_hoppings(h):
    """The intracell matrix and the (direction,matrix) list of the
    hoppings that the multicell form of h holds, in the order of its
    hopping list, without building that form. Building it, as
    h.get_multicell() does, deepcopies the whole Hamiltonian, geometry
    included, and kchain is called once per k-point and energy: for a
    200-site honeycomb supercell that copy was 90% of the 65 ms of a
    call. The matrices are those of h, or their daggers: read only"""
    from ..multicell import turn_multicell,unit_cell_hoppings
    if h.is_multicell or h.dimensionality>2:
        hm = turn_multicell(h) # h itself, no copy
        return hm.intra,[(t.dir,t.m) for t in hm.hopping]
    out = [] # the order of multicell.turn_multicell
    for (d,t) in unit_cell_hoppings(h):
        out.append((np.array(d),t))
        out.append((-np.array(d),np.conjugate(t).T))
    return h.intra,out


def check_dagger_pairs(h,tol=1e-5):
    """Raise if a hopping of h along its chain, the last lattice vector,
    is not the dagger of the one in the opposite direction, by more than
    tol times the largest element of the hoppings, which leaves room for
    the last digit of a Hamiltonian read from a file. A chain written as
    its forward hoppings (kchain, the decimations of greentk) takes this
    for granted. A hopping across the chain can be non-reciprocal, since
    the onsite matrix of the chain has both directions. A non-multicell
    Hamiltonian obeys it by construction"""
    diff = nonreciprocity(h,axis=h.dimensionality-1)
    if diff>tol:
        raise ValueError("this Hamiltonian cannot be written as a chain "
                "given by its forward hoppings: a hopping along it is not the "
                "dagger of the one in the opposite direction (difference of "
                "%.2e of the largest hopping)"%diff)


def nonreciprocity(h,axis=None):
    """The largest element of a hopping of h minus the dagger of the one in
    the opposite direction, over the largest element of the hoppings. With
    axis only the hoppings that move along that lattice vector count"""
    if not h.is_multicell or h.dimensionality==0: return 0.
    ts = {tuple(int(x) for x in t.dir): t.m for t in h.hopping}
    diff = 0.
    for (d,m) in ts.items():
        md = tuple(-x for x in d)
        if axis is not None and d[axis]==0: continue
        if md in ts and md>d: continue # seen from md
        diff = max(diff,_dagger_mismatch(m,ts.get(md)))
    scale = max([_max_abs(m) for m in ts.values()]+[0.])
    return diff/scale if scale>0. else 0.


def _dagger_mismatch(m,back):
    """The largest element of m minus the dagger of the hopping in the
    opposite direction, which is None when there is none"""
    return _max_abs(m if back is None else m - np.conjugate(back).T)


def chain_hoppings(h,k=[0.,0.,0.],cell=None,backward=True):
    """The matrices {n: t_n} of the chain of h along its last lattice
    vector at the transverse momentum k, t_n the hopping to the cell n of
    the chain and t_0 its onsite matrix. The hoppings of h that end in the
    same cell of the chain are summed with their Bloch phases across it,
    for any range and any dimensionality. With backward=False only n>=0.
    cell is cell_hoppings(h), when the caller already has it"""
    if h.dimensionality==0:
        raise ValueError("a chain needs a Hamiltonian with a positive "
                "dimensionality")
    if cell is None: cell = cell_hoppings(h) # no copy of h
    (intra,hops) = cell
    dim = h.dimensionality
    out = {0: intra}
    if dim==1: phases = [None]*len(hops) # nothing across the chain
    else: phases = bloch_phases(h.geometry,[d for (d,m) in hops],k)
    for ((d,m),phase) in zip(hops,phases): # loop over hoppings
        n = int(d[dim-1]) # the cell along the chain
        if n<0 and not backward: continue
        tk = m.copy() if phase is None else m*phase # never an alias of h
        out[n] = out[n] + tk if n in out else tk
    if out[0] is intra: out[0] = intra.copy() # never an alias of h
    return out


def neighbor_hopping(ts,tol=1e-6):
    """The hopping t1 that, with the onsite matrix, is the whole chain
    ts = chain_hoppings(h): None if it has hoppings beyond the neighboring
    cell, or if the backward hopping is not the dagger of the forward one,
    by more than tol times the largest hopping of the chain"""
    sizes = {n: _max_abs(t) for (n,t) in ts.items() if n!=0}
    cut = hopping_cut(ts[0],sizes.values())
    if any(abs(n)>1 and not size<=cut for (n,size) in sizes.items()):
        return None
    zero = ts[0]*0.
    t1 = ts.get(1,zero)
    cut = hopping_cut(ts[0],sizes.values(),tol=tol)
    if not _dagger_mismatch(t1,ts.get(-1,zero))<=cut: return None
    return t1


def kchain_NNN(h,**kwargs):
    """Return the onsite, t1 and t2"""
    ts = chain_hoppings(h,backward=False,**kwargs)
    zero = ts[0]*0.
    return ts[0],ts.get(1,zero),ts.get(2,zero)


def kchain_NN(h,**kwargs):
    """Return the onsite and hopping for a particular k"""
    ts = chain_hoppings(h,backward=False,**kwargs)
    if 1 not in ts and h.dimensionality==1:
        raise ValueError("no hopping to the neighboring cell was found, so "
                "this 1d chain is decoupled")
    return ts[0],ts.get(1,ts[0]*0.)


def _largest_coupling(intra,sizes):
    """The largest element between two different orbitals, of the onsite
    matrix intra or of the hoppings, whose largest elements are sizes"""
    if issparse(intra):
        ons = coo_matrix(intra)
        out = np.max(np.abs(ons.data[ons.row!=ons.col]),initial=0.)
    else: # called once per energy in a decimation
        ons = np.abs(np.asarray(intra)) # a new array
        np.fill_diagonal(ons,0.)
        out = np.max(ons,initial=0.)
    return max([out]+list(sizes))


def hopping_cut(intra,sizes,tol=tol_range):
    """The size below which a hopping counts as zero: tol times the largest
    element between two different orbitals, so that the range of a crystal
    is the same in any unit of energy. intra is the onsite matrix and sizes
    the largest element of each hopping. It is never below the rounding of
    the largest element of all, onsite energies included, so cells that are
    coupled by rounding only are decoupled"""
    sizes = list(sizes)
    rounding = 1e-13*max([_max_abs(intra)]+sizes)
    return max(tol*_largest_coupling(intra,sizes),rounding)


def energy_scale(h):
    """The largest element of h between two different orbitals, in the same
    cell or in two cells, the unit of energy of a tolerance on a Green's
    function, about 1/energy. The onsite energies do not enter, so a rigid
    shift of the bands does not change it. It is 1 when there is none"""
    (intra,hops) = cell_hoppings(h) # no copy of h
    out = _largest_coupling(intra,[_max_abs(m) for (d,m) in hops])
    return float(out) if out>0. else 1.


def chain_scale(h):
    """The largest element of the hoppings of h that move along its last
    lattice vector, the unit of energy of the threshold on the decimated
    couplings of its chain. The onsite matrix of the chain does not enter,
    since a coupling is small or not against the first one: a strong bond
    or a field inside the cell can be far above the bandwidth. It is 1 when
    the chain is decoupled"""
    axis = h.dimensionality-1
    out = max([_max_abs(m) for (d,m) in cell_hoppings(h)[1] if d[axis]!=0],
              default=0.)
    return float(out) if out>0. else 1.


def detect_longest_hopping(h,tol=tol_range,axis=None):
    """The number of cells that the longest hopping of h reaches, counted
    along the lattice vector `axis` (0, 1 or 2), or along the one where it
    is the largest if axis is None. A hopping below tol times the largest
    one is not counted (hopping_cut)"""
    from ..multicell import turn_multicell,unit_cell_hoppings
    intra = h.intra
    if h.is_multicell or h.dimensionality>2:
        pairs = [(t.dir,t.m) for t in turn_multicell(h).hopping]
    else:
        # read only, and called once per energy in a decimation: going
        # through turn_multicell here would deepcopy the whole Hamiltonian,
        # geometry included, only to look at the same matrices. That
        # deepcopy was measured at a third of a LocalProbe Keldysh dI/dV
        # point (keldyshtk/current.py), which calls this tens of thousands
        # of times on one unchanging lead.
        pairs = unit_cell_hoppings(h) # the daggers have the same |dir|
    out = 0 # initialize
    sizes = [_max_abs(m) for (d,m) in pairs]
    cut = hopping_cut(intra,sizes,tol=tol)
    for ((d,m),size) in zip(pairs,sizes): # loop over hoppings
        # not size<=cut, so that a NaN counts and a check downstream sees it
        if not size<=cut:
            nn = np.max(np.abs(d)) if axis is None else abs(d[axis])
            if nn>out: out = nn # overwrite
    return out




def kchain_LR(h,**kwargs):
    """Return the onsite and the forward hoppings t1, t2, ... up to the
    longest one of h"""
    ts = chain_hoppings(h,backward=False,**kwargs)
    zero = ts[0]*0.
    n = max(detect_longest_hopping(h),1) # a zero t1 when the cells are decoupled
    return [ts.get(i,zero) for i in range(n+1)]
