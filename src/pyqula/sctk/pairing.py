
import numpy as np
import scipy.sparse as sp
from ..utilities import get_callable
from ..check import require_staggering
from ..neighbor import shell_width,shell_windows
from .dvector import dvector2delta


# The pairing symmetries live in a registry (mode -> builder) rather than in
# an if/elif chain, so pairing_modes below is derived from the dispatch
# instead of being a second tuple kept in sync by hand, and adding a channel
# is one dict entry. Every builder takes the Hamiltonian, the d-vector (a
# _DVector) and the caller's keyword bag, and returns the weight function
# on arrays of pairs, weights(R1,R2) -> (P,2,2) pairing matrices for the
# positions R1[p] and R2[p], so that add_pairing evaluates a whole cell in
# a few array operations instead of one Python call per pair.
# (tests/superconductivity/test_pairing_modes.py builds every advertised one)
#
# Every weight has to obey Fermi antisymmetry, which in pyqula's Nambu basis
# (c_up, c_dn, c_dn^dag, -c_up^dag) reads D_ij = sigma_y D_ji^T sigma_y: the
# spin-singlet part even under i <-> j and the d-vector odd. A weight that
# breaks it is not a pairing at all, since the part of the BdG matrix that
# violates it adds only a constant to the many-body Hamiltonian, and yet it
# shows up in the BdG spectrum. The "haldane"/"antihaldane" (odd singlet),
# "swavez" (onsite triplet) and "SnnAB" (even triplet off a bipartite
# lattice) modes did this and were removed.


def _on_sublattice(H,mode,weightf):
    """The weights of the sublattice modes, which pair the sites labeled +1,
    those labeled -1 or both with opposite signs, so they need the labels of
    two sublattices. With three (kagome) the labels are 0,1,2: swaveA would
    pair the second sublattice and swaveB nothing. weightf is the weight of
    one pair, evaluated pair by pair"""
    require_staggering(H,"the '"+mode+"' pairing")
    return _per_pair(weightf)


def _around(dist2):
    """The range of squared distances of the bonds of squared length dist2,
    within shell_width of it on each side"""
    d = np.sqrt(dist2)
    if d<shell_width: return (-1.,shell_width**2) # each site with itself
    return ((d-shell_width)**2,(d+shell_width)**2)


def _bond_window(kw):
    """The range (dmin2,dmax2) of the squared distances of the bonds of a
    pairing: those of squared length dist2 if it is given, those of the
    nn-th neighbor shell for nn>1, which pairing_generator puts in window,
    and the first neighbors at distance 1 otherwise"""
    if "dist2" in kw: return _around(kw["dist2"])
    return kw.get("window",_FIRST)


def _shell(kw,mode):
    """_bond_window of a pairing on the nn-th neighbor shell, nn>=1"""
    nn = kw.get("nn",1)
    if nn<1:
        raise ValueError("the '"+mode+"' pairing needs a neighbor shell "
          +"nn>=1, and got nn="+str(nn)+"; an onsite pairing is "
          +"mode='swave' with nn=0")
    return _bond_window(kw)


def _swave(H,dv,kw):
    """Onsite s-wave for nn=0, the default, and the s-wave of the nn-th
    neighbor shell otherwise"""
    if kw.get("nn",0)==0 and "dist2" not in kw: return onsite_weights
    window = _shell(kw,"swave")
    return lambda R1,R2: singlet_weights(R1,R2,L=0,window=window)


def _dwave(kw,mode,sign):
    """The real d-wave of the shell of kw, cos(2 phi) (dx2y2, sign=1) or
    sin(2 phi) (dxy, sign=-1) with phi the angle of the bond, the sum over 2
    and the difference over 2i of the singlets with L=2 and L=-2"""
    norm = 2. if sign>0 else 2j
    phi0 = kw.get("phi0",0.)
    window = _shell(kw,mode)
    def weights(R1,R2):
        return (singlet_weights(R1,R2,L=2,phi0=phi0,window=window)
                + sign*singlet_weights(R1,R2,L=-2,phi0=phi0,window=window))/norm
    return weights


def _nodal_fwave(dv,kw):
    """The real f-wave, the triplets with L=3 and L=-3, the second one
    rotated by exp(2 pi i dphi)"""
    z = np.exp(1j*np.pi*2*kw.get("dphi",0.)) # complex rotation
    window = _shell(kw,"nodal_fwave")
    def weights(R1,R2):
        return (triplet_weights(R1,R2,dv,L=3,window=window)
                + z*triplet_weights(R1,R2,dv,L=-3,window=window))
    return weights


def _singlet(kw,mode,L):
    """The singlet with angular momentum L on the shell of kw"""
    phi0 = kw.get("phi0",0.)
    window = _shell(kw,mode)
    return lambda R1,R2: singlet_weights(R1,R2,L=L,phi0=phi0,window=window)


def _triplet(dv,kw,mode,L):
    """The triplet with angular momentum L and the d-vector dv on the
    shell of kw"""
    window = _shell(kw,mode)
    return lambda R1,R2: triplet_weights(R1,R2,dv,L=L,window=window)


# mode -> (builder(H,dv,kwargs) -> weights(R1,R2), the keywords it takes
# besides delta, d and mode). pairing_generator refuses any other keyword
# with a TypeError: swave, px, snn and C3nn used to drop the keyword bag,
# so a typo such as detla=0.3 added no pairing, and px and C3nn kept their
# d-vector along z whatever d was. nn selects the neighbor shell, dist2 is
# the squared distance of the bonds, instead of a shell; px, snn and
# C3nn are first-neighbor pairings by their definition and take no nn,
# and the sublattice modes are onsite. The helpers
# the builders call are defined further down the module; that is fine,
# every builder resolves them when it is called, not when it is defined.
_SHELL = ("nn","dist2")
_pairing_builders = {
  "swave": (_swave, _SHELL),
  "extended_swave": (lambda H,dv,kw: _singlet(kw,"extended_swave",0),
          _SHELL),
  "triplet": (lambda H,dv,kw: _triplet(dv,kw,"triplet",1), _SHELL),
  "pwave": (lambda H,dv,kw: _triplet(dv,kw,"pwave",1), _SHELL),
  "nodal_fwave": (lambda H,dv,kw: _nodal_fwave(dv,kw), _SHELL+("dphi",)),
  "chiral_pwave": (lambda H,dv,kw: _triplet(dv,kw,"chiral_pwave",1),
          _SHELL),
  "chiral_fwave": (lambda H,dv,kw: _triplet(dv,kw,"chiral_fwave",3),
          _SHELL),
  "chiral_dwave": (lambda H,dv,kw: _singlet(kw,"chiral_dwave",2),
          _SHELL+("phi0",)),
  "chiral_gwave": (lambda H,dv,kw: _singlet(kw,"chiral_gwave",4),
          _SHELL+("phi0",)),
  "px": (lambda H,dv,kw: lambda R1,R2: px_weights(R1,R2,dv), ()),
  "dpid": (lambda H,dv,kw: _singlet(kw,"dpid",2), _SHELL+("phi0",)),
  "swaveA": (lambda H,dv,kw: _on_sublattice(H,"swaveA",
          lambda r1,r2: swaveA(H.geometry,r1,r2)), ()),
  "swaveB": (lambda H,dv,kw: _on_sublattice(H,"swaveB",
          lambda r1,r2: swaveB(H.geometry,r1,r2)), ()),
  "swavesublattice": (lambda H,dv,kw: _on_sublattice(H,"swavesublattice",
          lambda r1,r2: swaveB(H.geometry,r1,r2) - swaveA(H.geometry,r1,r2)),
          ()),
  "dx2y2": (lambda H,dv,kw: _dwave(kw,"dx2y2",1.), _SHELL+("phi0",)),
  "nodal_dwave": (lambda H,dv,kw: _dwave(kw,"nodal_dwave",1.),
          _SHELL+("phi0",)),
  "dxy": (lambda H,dv,kw: _dwave(kw,"dxy",-1.), _SHELL+("phi0",)),
  # the first-neighbor s-wave; extended_swave is the one with a shell nn
  "snn": (lambda H,dv,kw: snn_weights, ()),
  "C3nn": (lambda H,dv,kw: lambda R1,R2: C3nn_weights(R1,R2,dv), ()),
  }


def get_pairing_keywords(mode):
    """The keywords the registered pairing mode takes besides delta, d
    and mode"""
    return _pairing_builders[mode][1]


# derived from the dispatch, never a second list kept in sync by hand
pairing_modes = tuple(_pairing_builders)


def get_pairing_modes():
    """Return every pairing symmetry that pairing_generator accepts"""
    return tuple(_pairing_builders)


def pairing_generator(self,delta=0.0,mode="swave",d=None,
    rcut=None,**kwargs):
    """Create a generator, taking as input two positions, and returning
    the 2x2 pairing matrix. d is the d-vector of a registered triplet mode,
    [0,0,1] by default. rcut is the distance a pairing given as a
    callable mode reaches (see callable_range); a registered mode has a
    known range and takes no rcut"""
    # wrapper for the amplitude and d-vector
    deltaf = get_callable(delta) # callable for the amplitude
    if callable(mode):
        if d is not None: kwargs = dict(kwargs,d=d) # refused below
        if len(kwargs)>0:
            raise TypeError("a pairing given as a callable mode got "
              +"unexpected keyword argument(s) "+str(sorted(kwargs))+"; "
              +"besides mode it takes delta and rcut, and the callable "
              +"itself sets the symmetry and the range")
        weightf = mode # mode is a function returning a 2x2 pairing matrix
        rcut = callable_range(self,rcut) # every pair beyond it is zero
    else:
        if mode not in _pairing_builders:
            raise ValueError("unknown pairing mode '"+str(mode)+"'; it must be "
              +"one of "+str(list(pairing_modes))+", or a callable returning "
              +"the 2x2 pairing matrix")
        if rcut is not None:
            raise TypeError("got rcut and the registered pairing mode '"
              +str(mode)+"', two ranges for the same pairing; a registered "
              +"mode reaches its own distance (nn selects the shell), and "
              +"rcut is the range of a pairing given as a callable mode")
        accepted = get_pairing_keywords(mode)
        unknown = sorted(set(kwargs)-set(accepted))
        if len(unknown)>0:
            raise TypeError("the '"+str(mode)+"' pairing got unexpected "
              +"keyword argument(s) "+str(unknown)+"; besides delta, d and "
              +"mode it takes "+(str(list(accepted)) if len(accepted)>0
                                  else "none"))
        if kwargs.get("nn",1)>1 and "dist2" not in kwargs:
            # the distances of the nn-th shell once, not once per pair
            nn = kwargs["nn"]
            kwargs = dict(kwargs) # leave the caller's dictionary alone
            ds = self.geometry.get_neighbor_distances(n=nn)
            dmin,dmax = shell_windows(ds)
            kwargs["window"] = (dmin[nn-1]**2,dmax[nn-1]**2)
        if d is None: d = [0.,0.,1.]
        weights = _pairing_builders[mode][0](self,_DVector(d),kwargs)
        rcut = _pairing_range(kwargs)
        matrixf = _registered_pairing(weights,delta)
        matrixf.rcut = rcut # read by add_pairing, to skip the distant pairs
        matrixf.window = _pairing_window(mode,kwargs) # read by add_pairing
        return matrixf
    matrixf = lambda r1,r2: deltaf((r1+r2)/2.)*weightf(r1,r2)
    matrixf.rcut = rcut # read by add_pairing, to skip the distant pairs
    return matrixf # return function


def _registered_pairing(weights,delta):
    """The pairing of a registered mode, delta times its weights, as a
    function of one pair of positions, matrixf(r1,r2) -> 2x2 matrix, whose
    attribute batch(R1,R2) -> (P,2,2) evaluates arrays of pairs at once.
    delta given as a function of the position is called at the center of
    every pair with a nonzero weight, one position per call"""
    def batch(R1,R2):
        R1 = np.asarray(R1,dtype=np.float64).reshape(-1,3)
        R2 = np.asarray(R2,dtype=np.float64).reshape(-1,3)
        W = weights(R1,R2)
        if not callable(delta): return delta*W
        nz = np.nonzero(np.any(W!=0.,axis=(1,2)))[0]
        amp = np.array([delta((R1[p]+R2[p])/2.) for p in nz])
        if amp.ndim==1: amp = amp[:,None,None]
        W[nz] = amp*W[nz]
        return W
    def matrixf(r1,r2): return batch(r1,r2)[0]
    matrixf.batch = batch # read by superconductivity.pairing_block
    return matrixf


def _pairing_range(kw):
    """Distance beyond which every registered pairing weight vanishes:
    each pairs a site with itself or with the sites at one distance, which
    is 1 (the first neighbors) unless dist2 or the nn-th neighbor shell set
    another one (_bond_window). The
    margin covers the rounding.
    tests/superconductivity/test_pairing_range.py checks every registered
    mode against the evaluation of every pair, so a new weight with a
    longer reach fails there instead of losing its distant pairs."""
    return np.sqrt(max(_FIRST[1],_bond_window(kw)[1])+1e-6)


def _pairing_window(mode,kw):
    """The range of squared distances that the weights of a registered mode
    take as their bond, None for an onsite pairing, which is also the shell
    at distance zero"""
    if mode in ("swaveA","swaveB","swavesublattice"): return None
    if mode in ("px","snn","C3nn"): return _FIRST
    if mode=="swave" and kw.get("nn",0)==0 and "dist2" not in kw: return None
    window = _bond_window(kw)
    return None if window[0]<0. else window # a site with itself


# squared distances of the first-neighbor bonds, those of the default hopping
_FIRST = (0.99,1.01)

_TOL = 1e-6 # a shell sitting exactly at rcut is kept whole


def callable_range(h,rcut=None):
    """The distance a pairing given as a callable mode reaches: every pair
    of sites farther than rcut is zero. None is 5.0 in a periodic system,
    as for a hopping function of get_hamiltonian, and no cut in a finite
    one, where every pair is evaluated. A callable has no range of its
    own: it used to be evaluated on the box of geometry.ncells=2 cells,
    so on the one-site chain a third-neighbor pairing given as a function
    added nothing, without a warning"""
    if rcut is None:
        if h.dimensionality==0: return None # every pair of a finite system
        rcut = 5.0
    return float(rcut) + _TOL


def pairing_cells(h,rcut):
    """The cells add_pairing evaluates, the cell 0 first: every cell with
    a pair of sites within rcut (specialhopping.cells_within), and the
    cell 0 alone in a finite system"""
    if h.dimensionality==0: return [(0,0,0)]
    from ..specialhopping import cells_within
    return cells_within(h.geometry,rcut)


def pairs_within(r1,r2,rcut=None):
    """The index pairs (i,j) of the sites r1[i] and r2[j] closer than
    rcut, as two arrays, found with a KD-tree so that the cost is linear
    in the number of sites. With rcut=None every pair, which is quadratic"""
    r1,r2 = np.asarray(r1),np.asarray(r2)
    n1,n2 = len(r1),len(r2) # number of sites
    if rcut is None: return np.divmod(np.arange(n1*n2),n2) # every pair
    from scipy.spatial import cKDTree
    near = cKDTree(r1).query_ball_tree(cKDTree(r2),rcut)
    ii = np.repeat(np.arange(n1),[len(x) for x in near])
    jj = np.array([j for x in near for j in sorted(x)],dtype=int)
    return ii,jj


def check_fermi_antisymmetry(h,weightf,tol=1e-6,rcut=None):
    """Raise if a pairing weight breaks Fermi antisymmetry,
    D(r1,r2) = sigma_y D(r2,r1)^T sigma_y, on the pairs of positions that
    add_pairing evaluates for a callable of range rcut (callable_range):
    every pair within rcut, inside the cell and between the cell and each
    cell within rcut. The registered modes obey it by construction, so
    this is only needed for a callable"""
    sy = np.array([[0.,-1j],[1j,0.]])
    g = h.geometry
    r = np.array(g.r)
    rcut = callable_range(h,rcut) # the range add_pairing uses
    def raise_antisymmetry(r1i,r2j,dev):
        raise ValueError("the pairing callable breaks Fermi "
            "antisymmetry, which needs D(r1,r2) = "
            "sigma_y D(r2,r1)^T sigma_y (the singlet part even "
            "under r1 <-> r2 and the d-vector odd): at r1="
            +str(np.round(r1i,4))+", r2="+str(np.round(r2j,4))
            +" the two sides differ by "+str(dev)+". The part "
            "that breaks it is not a pairing, it only adds a "
            "constant to the many-body Hamiltonian, and yet it "
            "shows up in the BdG spectrum")
    def check_batch(pairs,w12s,w21s):
        """The comparison of the pairs gathered so far, all at once, and
        the error at the first one that breaks it, as the loop pair by pair
        gave"""
        if len(pairs)==0: return
        w12s,w21s = np.array(w12s),np.array(w21s)
        dev = np.max(np.abs(w12s - sy@np.transpose(w21s,(0,2,1))@sy),axis=(1,2))
        bad = np.nonzero(dev>tol)[0]
        if len(bad)>0:
            (r1i,r2j) = pairs[bad[0]]
            raise_antisymmetry(r1i,r2j,dev[bad[0]])
    for d in pairing_cells(h,rcut):
        r2 = r if d==(0,0,0) else g.replicas(d=d)
        ii,jj = pairs_within(r,r2,rcut)
        pairs,w12s,w21s = [],[],[] # the weights are gathered per cell
        for (i,j) in zip(ii,jj):
            r1i,r2j = r[i],r2[j]
            w12 = np.array(weightf(r1i,r2j),dtype=np.complex128)
            w21 = np.array(weightf(r2j,r1i),dtype=np.complex128)
            if w12.shape!=(2,2) or w21.shape!=(2,2):
                check_batch(pairs,w12s,w21s) # an earlier pair goes first
                pairs,w12s,w21s = [],[],[] # those passed
                if w12.shape!=(2,2):
                    raise ValueError("a pairing callable must return the "
                        "2x2 pairing matrix, and this one returned shape "
                        +str(w12.shape))
                dev = np.max(np.abs(w12 - sy@w21.T@sy)) # as it always did
                if dev>tol: raise_antisymmetry(r1i,r2j,dev)
                continue
            pairs.append((r1i,r2j)); w12s.append(w12); w21s.append(w21)
        check_batch(pairs,w12s,w21s)


_ROUNDOFF = 1e-10 # absolute floor of check_periodic_pairing


def check_periodic_pairing(blocks,callables=(),tol=1e-6):
    """Raise unless the electron-hole blocks D_R that add_pairing built,
    between the cell and its replica at R (a dict R -> 2n x 2n block, R=0
    included), obey Fermi antisymmetry across cells,

        D_R = S D_{-R}^T S,   S = 1 x sigma_y.

    The pairing between site i of the cell and site j of the cell at R, and
    the one between site j of the cell and site i of the cell at -R, are
    the same bond seen from its two ends, but add_pairing evaluates them at
    two positions a lattice vector apart. A d-vector, amplitude or weight
    given as a function of position that is not periodic with the lattice
    gives them two different values, and the part of the BdG matrix that
    breaks the relation is not a pairing at all: it only adds a constant to
    the many-body Hamiltonian, and yet it shows up in the BdG spectrum and
    in the d-vector non-unitarity. callables names the arguments that were
    given as functions, for the message"""
    sy = np.array([[0.,-1j],[1j,0.]])
    n = blocks[(0,0,0)].shape[0]//2 # number of sites
    S = sp.kron(sp.identity(n),sy,format="csr")
    scale = max([abs(b).max() if b.nnz>0 else 0. for b in blocks.values()])
    # a deviation below the absolute floor is roundoff. A pairing that
    # vanishes by symmetry, as dxy on the first shell of the square
    # lattice (sin 2phi = 0) or the nodal f-wave on the second shell of
    # the triangular lattice (cos 3phi = 0), is left by exp(i L phi) at
    # the 1e-17 level, and measured relative to that roundoff it was
    # refused as breaking Fermi antisymmetry
    floor = max(tol*scale,_ROUNDOFF)
    for R in blocks:
        mR = tuple(-np.array(R))
        dev = sp.coo_matrix(blocks[R] - S@blocks[mR].T@S)
        if dev.nnz==0: continue
        a = np.argmax(np.abs(dev.data))
        if np.abs(dev.data[a])<=floor: continue
        i = dev.row[a]//2 ; j = dev.col[a]//2 # the two sites
        if len(callables)>0:
            given = " and ".join(callables)+(" was" if len(callables)==1
                        else " were")+" given as a function, and"
        else: given = ""
        raise ValueError("the pairing breaks Fermi antisymmetry between "
            "unit cells, which needs a pairing given as a function of "
            "position to be periodic with the lattice: "+given+" the "
            "pairing between site "+str(i)+" of the cell and site "+str(j)
            +" of the cell at R="+str(tuple(int(x) for x in R))+" differs "
            "by "+str(np.round(np.abs(dev.data[a]),6))+" (of a largest "
            "pairing "+str(np.round(scale,6))+") from the one between site "
            +str(j)+" of the cell and site "+str(i)+" of the cell at -R, "
            "which is the same bond seen from its other end. Make it "
            "periodic, for instance on a supercell commensurate with the "
            "modulation, or use a zero-dimensional geometry")


# matrices for the e-h subsector
iden = np.array([[1.,0.],[0.,1.]],dtype=np.complex128)
tauz = np.array([[1.,0.],[0.,-1.]],dtype=np.complex128)
taux = np.array([[0.,1.],[1.,0.]],dtype=np.complex128)
tauy = np.array([[0.,1j],[-1j,0.]],dtype=np.complex128)
UU = taux + 1j*tauy # projector in the UU sector
DD = taux - 1j*tauy # projector in DD sector


# ---- the weights of the registered modes on arrays of pairs: R1 and R2
# hold the positions of P pairs, and each returns the (P,2,2) pairing
# matrices, zero on the pairs out of its shell


def _bonds(R1,R2):
    """The bond vectors r1-r2 of the pairs and their squares"""
    dr = R1-R2
    return dr,np.sum(dr*dr,axis=1)


def _zero(R1):
    return np.zeros((len(R1),2,2),dtype=np.complex128)


class _DVector():
    """The d-vector d, a 3-vector or a function of the position, as the
    2x2 spin matrix of the pairing, [[d_ud, d_uu],[d_dd, -d_ud]], tau_z
    for d along z. A function is evaluated at the center of each pair, one
    position per call"""
    def __init__(self,d):
        self.d = d
        if not callable(d): self.m = self._matrix(d)[None] # computed once
    @staticmethod
    def _matrix(d):
        delta = dvector2delta(d) # the local deltas
        return np.array([[delta[2],delta[0]],[delta[1],-delta[2]]],
                dtype=np.complex128)
    def at(self,R1,R2):
        """The spin matrices of the pairs, (P,2,2), or (1,2,2) for a
        constant d-vector"""
        if not callable(self.d): return self.m
        out = [self._matrix(self.d((r1+r2)/2.)) for (r1,r2) in zip(R1,R2)]
        return np.array(out,dtype=np.complex128).reshape(-1,2,2)


def _per_pair(weightf):
    """The weights on arrays of pairs of a weight given pair by pair"""
    def weights(R1,R2):
        out = _zero(R1)
        for p in range(len(R1)):
            out[p] = np.broadcast_to(np.asarray(weightf(R1[p],R2[p]),
                dtype=np.complex128),(2,2))
        return out
    return weights


def onsite_weights(R1,R2):
    """The onsite s-wave, the identity on the pairs of a site with itself"""
    dr,dr2 = _bonds(R1,R2)
    out = _zero(R1)
    out[dr2<0.0001] = iden
    return out


def snn_weights(R1,R2):
    """The first-neighbor s-wave, the identity on the bonds of length 1"""
    dr,dr2 = _bonds(R1,R2)
    out = _zero(R1)
    out[(_FIRST[0]<dr2) & (dr2<_FIRST[1])] = iden
    return out


def _angular_factor(dr,L,phi0=0.):
    """The in-plane harmonic exp(i L (phi + 2 pi phi0)) of the bonds dr, with
    phi the angle of the bond in the xy plane. A bond along z has no such
    angle, and a harmonic with L!=0 vanishes on it, as x + i y does on the z
    axis, so its factor is zero; with L=0 every bond has the factor 1"""
    phi = np.arctan2(dr[:,1],dr[:,0]) # angle
    out = np.exp(1j*(phi+phi0*np.pi*2.)*L)
    if L!=0:
        inplane = dr[:,0]**2 + dr[:,1]**2
        out[inplane<1e-8*np.sum(dr*dr,axis=1)] = 0. # along z
    return out


def C3nn_weights(R1,R2,dv):
    """The first-neighbor C3 pairing, exp(i phi) (_angular_factor) times the
    spin matrix of the d-vector dv (a _DVector), with phi the angle of the
    bond"""
    dr,dr2 = _bonds(R1,R2)
    out = _zero(R1)
    on = (_FIRST[0]<dr2) & (dr2<_FIRST[1]) # first neighbor
    out[on] = _angular_factor(dr[on],1)[:,None,None]*dv.at(R1[on],R2[on])
    return out


def swaveA(g,r1,r2):
    """Swave only in A"""
    dr = r1-r2
    dr2 = dr.dot(dr)
    if dr2<0.001: # first neighbor
        i = g.get_index(r1,replicas=False)
        if i is None: return 0.0
        if g.sublattice[i]==1:
          return 1.0*iden
    return 0.0*iden


def swaveB(g,r1,r2):
    """Swave only in B"""
    dr = r1-r2
    dr2 = dr.dot(dr)
    if dr2<0.001: # first neighbor
        i = g.get_index(r1,replicas=False)
        if i is None: return 0.0
        if g.sublattice[i]==-1:
          return 1.0*iden
    return 0.0*iden


def px_weights(R1,R2,dv):
    """The first-neighbor px pairing, the x component of the bond times
    the spin matrix of the d-vector dv (a _DVector)"""
    dr,dr2 = _bonds(R1,R2)
    out = _zero(R1)
    on = (_FIRST[0]<dr2) & (dr2<_FIRST[1])
    out[on] = dr[on,0][:,None,None]*dv.at(R1[on],R2[on])
    return out


def triplet_weights(R1,R2,dv,L=1,window=_FIRST):
    """The triplet with an odd angular momentum L on the bonds whose squared
    length is in window, exp(i L phi) (_angular_factor) times the spin matrix of
    the d-vector dv (a _DVector), with phi the angle of the bond"""
    if abs(L)%2!=1:
        raise ValueError("a triplet order parameter needs an odd angular "
                "momentum L")
    dr,dr2 = _bonds(R1,R2)
    out = _zero(R1)
    on = (window[0]<dr2) & (dr2<window[1])
    out[on] = _angular_factor(dr[on],L)[:,None,None]*dv.at(R1[on],R2[on])
    return out


def get_triplet(r1,r2,df,L=1):
    """The 2x2 triplet pairing of one pair of positions, triplet_weights
    with the d-vector df, a 3-vector or a function of the position"""
    return triplet_weights(np.array([r1],dtype=np.float64),
            np.array([r2],dtype=np.float64),_DVector(df),L=L)[0]


def singlet_weights(R1,R2,L=2,phi0=0.,window=_FIRST):
    """The singlet with an even angular momentum L on the bonds whose
    squared length is in window, exp(i L (phi + 2 pi phi0)) (_angular_factor)
    times the identity, with phi the angle of the bond"""
    if L%2!=0:
        raise ValueError("a singlet order parameter needs an even angular "
                "momentum L")
    dr,dr2 = _bonds(R1,R2)
    out = _zero(R1)
    on = (window[0]<dr2) & (dr2<window[1])
    out[on] = _angular_factor(dr[on],L,phi0=phi0)[:,None,None]*iden
    return out
