import numpy as np
from ..geometrytk.bloch import bloch_phases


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
    the hoppings (detect_longest_hopping), and for a first-neighbor range
    the checked hoppings (check_dagger_pairs, cell_hoppings). A loop over
    k-points and energies on one Hamiltonian prepares it once
    (prepare_kchain) instead of at every call. It holds the matrices of h,
    not copies, so it is valid only while h is not changed"""
    def __init__(self,h):
        self.nn = detect_longest_hopping(h) # it reads every hopping
        self.cell = None
        if self.nn==1:
            check_dagger_pairs(h) # what kchain_NN takes for granted
            self.cell = cell_hoppings(h)


def prepare_kchain(h): return PreparedChain(h)


def kchain(h,prepared=None,**kwargs):
    """Return the onsite, t1 and t2. prepared is prepare_kchain(h), when
    the caller already has it"""
    if prepared is None: prepared = PreparedChain(h)
    nn = prepared.nn
    if nn==1:
        return kchain_NN(h,cell=prepared.cell,**kwargs) # only NN coupling
    elif nn==2:
        print("WARNING, NNN in kchain")
        return kchain_NNN(h,**kwargs) # include NNN
    else:
        raise NotImplementedError("kchain only supports hoppings up to "
                "second-neighbor cells, and this Hamiltonian couples cells "
                "further apart")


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


def check_dagger_pairs(h,tol=1e-6):
    """Raise if a first-neighbor-cell multicell Hamiltonian has a hopping
    that is not the dagger of the one in the opposite direction, which
    kchain_NN needs since it drops the backward hoppings. This is the
    check that h.get_no_multicell() made inside kchain, through
    multicell.no_multicell_mismatch, without building the non-multicell
    copy. A non-multicell Hamiltonian obeys it by construction"""
    if not h.is_multicell or h.dimensionality>2: return
    from scipy.sparse import issparse
    if h.dimensionality==0: return
    elif h.dimensionality==1: forward = [(1,0,0)]
    else: forward = [(1,0,0),(0,1,0),(1,1,0),(1,-1,0)]
    d0 = dict() # direction -> matrix
    for t in h.hopping: d0[tuple(int(x) for x in t.dir)] = t.m
    def norm2(m): # squared Frobenius norm
        if issparse(m): m = m.data
        m = np.asarray(m).ravel()
        return np.vdot(m,m).real
    total = 0.
    for d in forward: # the backward hopping against the forward dagger
        md = tuple(-x for x in d)
        if md in d0 and d in d0: total += norm2(d0[md] - np.conjugate(d0[d]).T)
        elif md in d0: total += norm2(d0[md])
        elif d in d0: total += norm2(d0[d]) # its partner is missing
    keep = set(forward) | set(tuple(-x for x in d) for d in forward)
    for d in d0: # anything else, below the tolerance of the range
        if d not in keep and d!=(0,0,0): total += norm2(d0[d])
    diff = np.sqrt(total)
    if diff>tol:
        raise ValueError("this Hamiltonian cannot be written in the "
                "non-multicell form: it couples cells beyond first "
                "neighbors, or a hopping is not the dagger of the one "
                "in the opposite direction (difference %.2e)"%diff)


def kchain_NNN(h,k=[0.,0.,0.]):
    """Return the onsite, t1 and t2"""
    h_intra,hops = cell_hoppings(h) # no copy of h
    dim = h.dimensionality # dimensionality
    if dim==1: # 1D
        t1 = h_intra*0.
        t2 = h_intra*0.
        for (d,m) in hops:
            if d[0]==1: t1 = m.copy() # never an alias of h
            if d[0]==2: t2 = m.copy()
        return h_intra.copy(),t1,t2
    elif dim>1: # 2D or 3D
        intra = h_intra # initialize
        inter1 = np.zeros(h_intra.shape,dtype=np.complex128) # zero amtrix
        inter2 = np.zeros(h_intra.shape,dtype=np.complex128) # zero amtrix
        phases = bloch_phases(h.geometry,[d for (d,m) in hops],k)
        for ((d,m),phase) in zip(hops,phases): # loop over hoppings
            tk = m * phase # k hopping
            if d[dim-1]==0: intra = intra + tk # add contribution
            if d[dim-1]==1: inter1 = inter1 + tk # add contribution
            if d[dim-1]==2: inter2 = inter2 + tk # add contribution
        if intra is h_intra: intra = intra.copy() # never an alias of h
        return intra,inter1,inter2
    else:
        raise ValueError("kchain_NNN needs a Hamiltonian with a positive "
                "dimensionality")


def kchain_NN(h,k=[0.,0.,0.],cell=None):
    """Return the onsite and hopping for a particular k. cell is
    cell_hoppings(h), when the caller already has it"""
    if cell is None: cell = cell_hoppings(h) # no copy of h
    h_intra,hops = cell
    dim = h.dimensionality # dimensionality
    if dim==1: # 1D
        for (d,m) in hops:
            if d[0]==1: return h_intra.copy(),m.copy() # never aliases
        raise ValueError("no hopping to the neighboring cell was found, so "
                "this 1d chain is decoupled")
    elif dim>1: # 2D or 3D
      intra = h_intra # initialize
      inter = np.zeros(h_intra.shape) # zero amtrix
      phases = bloch_phases(h.geometry,[d for (d,m) in hops],k)
      for ((d,m),phase) in zip(hops,phases): # loop over hoppings
        tk = m * phase # k hopping
        if d[dim-1]==0: intra = intra + tk # add contribution
        if d[dim-1]==1: inter = inter + tk # add contribution
      if intra is h_intra: intra = intra.copy() # never an alias of h
      return intra,inter
    else:
        raise ValueError("kchain_NN needs a Hamiltonian with a positive "
                "dimensionality")


def detect_longest_hopping(h,tol=1e-7):
    from ..multicell import turn_multicell,unit_cell_hoppings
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
    for (d,m) in pairs: # loop over hoppings
        if np.max(np.abs(m))>tol: # if bigger than the tolerance
            nn = np.max(np.abs(d))
            if nn>out: out = nn # overwrite
    return out




def kchain_LR(h,k=[0.,0.,0.]):
    """Return the onsite, t1 and t2"""
    h_intra,hops_h = cell_hoppings(h) # no copy of h
    dim = h.dimensionality # dimensionality
    zero = h_intra*0j # initialize
    numt = detect_longest_hopping(h)
    hops = [zero.copy() for i in range(numt+1)] # empty list with hoppings
    hops[0] = h_intra.copy() # store this one
    if dim==1: # 1D
        for (d,m) in hops_h:
            if d[0]>0: # positive ones
                hops[d[0]] = m.copy() # store this hopping
        return hops
    elif dim>1: # 2D or 3D
        phases = bloch_phases(h.geometry,[d for (d,m) in hops_h],k)
        for ((d,m),phase) in zip(hops_h,phases): # loop over hoppings
            tk = m * phase # k hopping
            if d[dim-1]>=0: # positive ones and intra
                hops[d[dim-1]] += tk # add this hopping
        return hops
    else:
        raise ValueError("kchain_LR needs a Hamiltonian with a positive "
                "dimensionality")
