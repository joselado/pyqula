from functools import lru_cache
import numpy as np
from .. import algebra
from ..check import require_hermitian
from ..kpointstk.kmesh import mesh_valleys
from .directgap import SEARCH_MESH,gap_regions,join_regions,rotation_maxima
from .directgap import require_direct_gap,require_gap_regions,touching_tolerance

# Return topological objects in a sector of an operator #

def get_berry_curvature_operator_sector(H,operator=None,sector=1.0,
        nocc=None,
        **kwargs):
    """Return the Berry curvature of the occupied states on which the
    operator, one that commutes with the Hamiltonian, has the eigenvalue
    sector. The occupied states are the ones below zero energy, or the
    lowest nocc, and an energy window is refused. operator is a name, a
    matrix, an Operator or a callable"""
    from .occstates import occ_states_sector_generator
    operator = _hermitian_operator(H,operator)
    H = H.copy() # make a copy
    H.os_gen = occ_states_sector_generator(H,operator=operator,
            sector=sector,nocc=nocc)
    return H.get_berry_curvature(**kwargs)


def get_chern_operator_sector(H,operator=None,sector=1.0,
        nocc=None,
        **kwargs):
    """Return the Chern number of one operator sector, with the arguments of
    get_berry_curvature_operator_sector. It raises when the occupied bands
    of the sector touch the empty bands of the same sector. The other sectors
    can be gapless"""
    from .occstates import occ_states_sector_generator
    operator = _hermitian_operator(H,operator)
    H1 = H.copy() # make a copy
    H1.os_gen = occ_states_sector_generator(H1,operator=operator,
            sector=sector,nocc=nocc)
    minima = lru_cache(lambda: _require_sector_gap(H,operator,sector,nocc))
    H1.os_minima = minima
    from ..topology import mesh_chern
    c = mesh_chern(H1,**kwargs) # raises when the operator does not commute
    minima() # raises when the gap closes, also when mesh_chern does not ask
    return c


def _require_sector_gap(H,operator,sector,nocc,nk=12,tol=1e-3):
    """Raise if the occupied bands of the sector of the operator, one that
    commutes with H, touch the empty bands of the sector, and otherwise return
    the directgap.Regions around the minima of its gaps, None in a metal. nocc
    counts the bands of all the sectors, and tol is the one of
    occstates.occ_states_sector_generator"""
    from ..kpointstk.kmesh import kmesh
    hkgen = H.get_hk_gen()
    iden = np.identity(H.intra.shape[0],dtype=np.complex128)
    def distance(k): # of the operator from its value in the sector
        o = np.array(algebra.todense(operator(iden,k=k)))
        return (o+np.conjugate(o).T)/2. - sector*iden
    ks = kmesh(H.dimensionality,nk=nk)
    (top,far,counts) = (0.,np.inf,set())
    for k in ks:
        (es,ws) = algebra.eigh(algebra.todense(hkgen(k)))
        (ls,vs) = np.linalg.eigh(distance(k))
        inside = np.abs(ls)<tol
        top = max(top,np.max(np.abs(es)))
        far = min(far,np.min(np.abs(ls[~inside]),initial=np.inf))
        if nocc is not None: # how many of the lowest nocc are in the sector
            overlap = np.conjugate(ws[:,:nocc]).T@vs[:,inside]
            counts.add(int(np.rint(np.sum(np.abs(overlap)**2))))
    if len(counts)>1: return None # a metal, its number is not quantized
    if nocc is not None: nocc = counts.pop()
    def moved(k): # H(k) with the other sectors above all the energies
        o = distance(k)
        return np.array(algebra.todense(hkgen(k))) + 10.*top/far**2*(o@o)
    return require_gap_regions(H,"the Chern number of a sector",nocc=nocc,
            metal=True,nk=SEARCH_MESH,hkgen=moved)[1]


_closed_gap_message = ("the occupied states cannot be split by the sign of "
    "the operator, since the gap of its projection on them closes in the "
    "Brillouin zone and the Chern numbers of the two halves are not "
    "defined; ")


def _hermitian_operator(H,operator):
    """The operator as a callable (v,k) -> O(k)@v, from a name, a matrix, an
    Operator or such a callable"""
    require_hermitian(H,"the topology of a sector of the occupied states")
    from ..topology import get_operator
    op = get_operator(H,operator)
    if op is None:
        raise ValueError("splitting the occupied states needs an operator")
    return op


def get_chern_operator_sign_sector(H,operator=None,sign=1,nk=40,tol=1e-4,
        **kwargs):
    """Chern number of the occupied states on which the operator is positive
    (sign=1) or negative (sign=-1)

    At each k-point the operator is diagonalized inside the occupied
    states, P O P, and the states with an eigenvalue of the chosen sign
    are kept (Prodan, arXiv:0904.1894). The operator need not commute with
    the Hamiltonian, only the spectrum of P O P has to stay away from zero,
    see operator_gap. It raises for a metal, for bands that touch at the Fermi
    energy, and for a gap of P O P below tol. kwargs go to mesh_chern"""
    _require_split(H,operator,nk,tol)
    return _sign_sector_chern(H,operator,sign,nk=nk,**kwargs)


def _require_split(H,operator,nk,tol):
    """Raise unless the sign of P O P splits the occupied states over the
    whole zone"""
    gap = operator_gap(H,operator=operator,nk=nk)
    if gap<tol: raise ValueError(_closed_gap_message
          +"the smallest eigenvalue of that projection is "+str(gap))


def _sign_sector_chern(H,operator,sign,**kwargs):
    """get_chern_operator_sign_sector without the checks of the gaps"""
    from ..topology import mesh_chern
    from .occstates import _check_hermitian
    if sign not in (1,-1):
        raise ValueError("sign must be 1 or -1, got "+str(sign))
    op = _hermitian_operator(H,operator)
    hkgen = H.get_hk_gen()
    iden = np.identity(H.intra.shape[0],dtype=np.complex128)
    def states(k): # of the sector, one conjugated state per row
        es,vs = algebra.eigh(algebra.todense(hkgen(k)))
        w = vs[:,es<0.] # the occupied states, as columns
        o = np.array(algebra.todense(op(iden,k=k)))
        m = np.conjugate(w).T@o@w # P O P
        _check_hermitian(m)
        ls,cs = np.linalg.eigh((m+np.conjugate(m).T)/2.)
        return np.conjugate(w@cs[:,sign*ls>0.]).T
    def minima(): # the states rotate fast at a small gap of H or of P O P
        found = [gap_regions(H)[1],
                rotation_maxima(lambda ks: [states(k) for k in ks])]
        return join_regions([g for g in found if g is not None])
    H1 = H.copy() # make a copy
    H1.os_gen = states
    H1.os_minima = minima
    return mesh_chern(H1,**kwargs)


def operator_gap(H,operator=None,nk=40):
    """Smallest absolute eigenvalue of P O P over the Brillouin zone, the gap
    that separates the two sectors of get_chern_operator_sign_sector, and
    zero when an eigenvalue changes sign over the zone.

    The eigenvalues of P O P closest to zero are followed over the
    continuous k, starting from a k-mesh, as _check_insulator follows the
    bands, since a sign change can fall between the points of the mesh.
    Raises for a metal, where the occupied states are not defined"""
    from .occstates import occupied_states
    from .. import klist
    op = _hermitian_operator(H,operator)
    _check_insulator(H,nk=nk) # the number of occupied states is constant
    hkgen = H.get_hk_gen()
    iden = np.identity(H.intra.shape[0],dtype=np.complex128)
    def pop(k): # P O P in the occupied states
        w = occupied_states(hkgen,k) # rows are the conjugated states
        o = np.array(op(iden,k=k))
        # w holds the conjugated states as rows, so <psi_i|O|psi_j> is
        # w O w^dag; conj(w) O w^T was the matrix of the conjugate of O,
        # the same for sz and a mirror but not for a complex operator
        m = w@o@np.conjugate(w).T
        return (m+np.conjugate(m).T)/2.
    ks = klist.kmesh(H.dimensionality,nk=nk)
    if len(occupied_states(hkgen,ks[0]))==0: return np.inf # nothing to split
    ls = np.array([np.sort(algebra.eigvalsh(pop(k))) for k in ks])
    nneg = set(np.sum(ls<0.,axis=1)) # negative eigenvalues at each k-point
    if len(nneg)>1: return 0. # one of them changes sign
    nneg = nneg.pop()
    d = H.dimensionality
    gap = np.min(np.abs(ls))
    if nneg>0: # largest negative eigenvalue
        gap = min(gap,-_band_extremum(pop,d,nk,ks,ls,nneg-1,1)[0])
    if nneg<ls.shape[1]: # smallest positive one
        gap = min(gap,_band_extremum(pop,d,nk,ks,ls,nneg,-1)[0])
    return max(gap,0.)


def _band_extremum(hkgen,d,nk,ks,es,ib,sign):
    """Largest (sign=1) or smallest (sign=-1) value of the eigenvalue ib of
    the matrix hkgen(k) over the continuous Brillouin zone, as (energy,k),
    from a local optimization started in every valley of the band on the
    mesh nk, whose points are ks"""
    from scipy.optimize import minimize
    def f(k): # the band, sign-flipped so that its extremum is a minimum
        kv = np.zeros(3) ; kv[:d] = k
        return -sign*np.sort(algebra.eigvalsh(hkgen(kv)))[ib]
    best = (np.inf,None)
    for i in mesh_valleys(-sign*es[:,ib],nk,d): # one start per valley
        r = minimize(f,np.array(ks[i])[:d],method="Nelder-Mead",
                     options={"xatol":1e-8,"fatol":1e-10})
        if r.fun<best[0]: best = (r.fun,r.x)
    return -sign*best[0],best[1]


def _check_insulator(H,nk=40):
    """Raise if the occupied states, the ones below zero energy, are not
    separated from the empty ones over the whole Brillouin zone.

    A constant number of occupied states on the k-mesh is not enough: a
    Fermi pocket that falls between the points of a coarse mesh leaves it
    unchanged, and the split Chern numbers then came out as non-integers,
    or as a wrong integer. So the top of the highest occupied band and the
    bottom of the lowest empty one are followed over the continuous k,
    starting from every local extremum of the mesh"""
    from .. import klist
    hkgen = H.get_hk_gen()
    d = H.dimensionality
    ks = klist.kmesh(d,nk=nk)
    es = np.array([np.sort(algebra.eigvalsh(hkgen(k))) for k in ks])
    nocc = set(np.sum(es<0.,axis=1)) # occupied states at each k-point
    if len(nocc)>1:
        raise ValueError("the number of occupied states changes over the "
          +"Brillouin zone (between "+str(min(nocc))+" and "
          +str(max(nocc))+"), so the occupied manifold is not "
          +"separated by a gap and its Chern numbers are not defined")
    nocc = nocc.pop()
    if nocc==0:
        raise ValueError("no state is occupied, every band is above the Fermi "
          "energy at zero, so there are no Chern numbers to split")
    # two bands that touch, as at a Dirac point, leave no gap either
    require_direct_gap(H,"a split of the occupied states",nocc=nocc,
            energies=es,nk=nk)
    # and neither does a band that touches zero, which rounding puts on
    # either side
    tol = touching_tolerance(H,es)
    edges = [] # (band, energy, k) that reach zero
    if nocc>0: # top of the highest occupied band
        e,k = _band_extremum(hkgen,d,nk,ks,es,nocc-1,1)
        if e>=-tol: edges.append((nocc-1,e,k))
    if nocc<es.shape[1]: # bottom of the lowest empty band
        e,k = _band_extremum(hkgen,d,nk,ks,es,nocc,-1)
        if e<=tol: edges.append((nocc,e,k))
    if edges:
        (ib,e,k) = edges[0]
        raise ValueError("the occupied states are not separated by a gap, on "
          +"or between the points of the k-mesh (nk="+str(nk)
          +"): band "+str(ib)+" reaches E="+str(e)+" at k="
          +str(np.round(k,4))+", so no gap separates it from the Fermi energy at "
          +"zero: this is a metal and its Chern numbers are not defined")


def split_chern(H,operator=None,nk=40,tol=1e-4,write=None):
    """(C_+ - C_-)/2 for the occupied states split by the sign of P O P,
    raising if P O P closes its gap in the Brillouin zone, or if the
    Hamiltonian is a metal. write goes to mesh_chern, which writes each
    sector's CHERN.OUT and BERRY_CURVATURE.OUT unless it is False"""
    _require_split(H,operator,nk,tol)
    cp = _sign_sector_chern(H,operator,1,nk=nk,write=write)
    cm = _sign_sector_chern(H,operator,-1,nk=nk,write=write)
    return (cp-cm)/2.


def spin_chern(H,operator="sz",nk=40,tol=1e-4,write=None):
    """Spin Chern number C_s = (C_+ - C_-)/2 of a two-dimensional insulator,
    with the occupied states split by the sign of their spin, P s_z P
    (Sheng-Weng-Sheng-Haldane, cond-mat/0603054; Prodan, arXiv:0904.1894)

    It is the difference of the Chern numbers of the two spin sectors when
    s_z is conserved, and stays quantized when it is not, as long as the
    spectrum of P s_z P keeps a gap around zero, which is checked; with time
    reversal, C_s modulo 2 is the Z2 invariant.

    operator: the spin component, a name, a matrix or an Operator
    nk: k-points per direction of the mesh
    write: False to keep the Chern number and Berry curvature of each
        sector out of CHERN.OUT and BERRY_CURVATURE.OUT"""
    from ..check import require_spin
    require_spin(H,"the spin Chern number")
    if H.dimensionality!=2:
        raise ValueError("the spin Chern number needs a two-dimensional "
          +"Hamiltonian, and this one has dimensionality "
          +str(H.dimensionality))
    return split_chern(H,operator=operator,nk=nk,tol=tol,write=write)


def mirror_operator(H):
    """The mirror z -> -z about the middle plane of the geometry, as a
    Hermitian operator: M for a spinless Hamiltonian, where M^2=1, and iM
    for a spinful one, where M^2=-1. Its eigenvalue +1 is M=+1 spinless and
    M=-i spinful. Raises if the Hamiltonian has no such mirror"""
    from ..symmetrytk.pointgroup import SymmetryOperation,compile_symmetry
    from ..htk.symmetry import energy_error
    from ..operators import Operator
    z = np.array(H.geometry.r)[:,2]
    center = (0.,0.,(np.max(z)+np.min(z))/2.)
    M = compile_symmetry(H,SymmetryOperation(np.diag([1.,1.,-1.]),
                             center=center),noise=energy_error(H))
    if M is None:
        raise ValueError("this Hamiltonian has no mirror symmetry z -> -z "
          +"about the plane z="+str(center[2])+", so it has no mirror Chern "
          +"number; a Rashba coupling or an in-plane field breaks it")
    fac = 1j if H.has_spin else 1.
    def f(v,k=None):
        kv = np.zeros(3)
        if k is not None: kv[:len(k)] = np.array(k)[:3]
        return fac*M.orbital_operator(kv)[0]@v
    return Operator(f)


def mirror_chern(H,nk=40):
    """Mirror Chern number C_M = (C_{+i} - C_{-i})/2 of a two-dimensional
    insulator with the mirror z -> -z, which maps every momentum of the
    plane onto itself, so that the occupied states split into the two
    mirror sectors at every k (Teo-Fu-Kane, arXiv:0804.2664); for a
    spinless Hamiltonian the sectors are M=+1 and M=-1.

    The mirror is found and verified by symmetrytk.pointgroup. For a single
    layer it is -i sigma_z, so C_M is minus the spin Chern number. It is
    defined without time reversal, so it stays quantized under an
    out-of-plane exchange field that keeps the mirror."""
    if H.dimensionality!=2:
        raise ValueError("the mirror Chern number needs a two-dimensional "
          +"Hamiltonian, and this one has dimensionality "
          +str(H.dimensionality))
    op = mirror_operator(H)
    c = split_chern(H,operator=op,nk=nk)
    return -c if H.has_spin else c # iM=+1 is M=-i
