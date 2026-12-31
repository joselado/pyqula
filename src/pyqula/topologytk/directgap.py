"""The direct gap above the occupied bands, which every invariant of an
insulator needs

A Chern number on a mesh of plaquettes, a winding of Wannier centers and a
symmetry indicator are integers for any set of states, also when the valence
and the conduction bands touch at a momentum that the calculation does not
visit. The integer then means nothing, and it changes with the mesh. Here the
touching is searched over the continuous k, and require_direct_gap raises
when it is found.

The search (gap_search) has five steps:

1. The gaps on a mesh of k-points, 26 per direction by default.
2. The starts: every point of the mesh with a gap below its two neighbors
   along at least one direction (_mesh_starts).
3. From each start, steps to the zero of the two by two Hamiltonian of the
   two bands (_newton). They find a touching point.
4. From the lowest gap met by each start, a descent to a minimum of the gap
   (_descend), for the bands that do not touch.
5. The same descent for the gaps between the bands further away from the
   Fermi energy, and steps 3 and 4 again from their minima. Behind levels
   close to the Fermi energy, as a flat pair of them, a narrow cone changes
   the direct gap only next to its center, and the wider gaps from further
   away.

The minima that the starts reach, and the momenta with components 0 and 1/2,
where symmetry often puts a small gap, are the Regions. They also tell where the occupied
states rotate fast over a short distance, and the plaquettes of a Berry flux
are divided there (topologytk.berry.refined_fluxes). For states without a
known gap rotation_maxima searches the rotation itself.

All the starts move together, so the energies are computed in batches. Most
starts of an insulator stop at once, because of the bound on the slope of a
level of kpointstk.bandsearch.level_slope, and a gap moves by at most twice as
much. A gap too large to close within the next step is not followed.

This is a search from a finite mesh and not a proof that there is a gap.
kpointstk.bandsearch.search_below is a proof, and it needs far more
diagonalizations for a small pairing.
"""
from collections import namedtuple
import numpy as np
from ..htk.eigenvectors import hk_matrix_batch,peigvalsh_bloch
from ..kpointstk.bandsearch import level_slope
from ..kpointstk.kmesh import kmesh,nk_per_direction


# Points per direction where the search of the regions of fast rotation starts.
# The number has to be even, so that (1/2,1/2) is a point of the mesh as Gamma:
# a small gap at one of them, inside a small Fermi line with a lower gap, is
# only seen from very close
SEARCH_MESH = 14


class Occupations():
    """The number of occupied states over the points of a mesh, from the
    energies given to add. constant is False for a metal, where a band
    crosses zero energy between two points. A level at zero up to rounding,
    as a Dirac point on a point of the mesh, counts as either. flat is True when
    every point has such a level, a flat band at the Fermi energy"""
    def __init__(self,h):
        self.tol = touching_tolerance(h)
        self.low,self.high = 0,h.intra.shape[0]
        self.flat = True # whether every point has a level at zero
    def add(self,es):
        """es: energies, one row per point"""
        tol = self.tol + 1e-14*np.max(np.abs(es))
        self.add_numbers(np.sum(es<-tol,axis=1),np.sum(es<=tol,axis=1))
    def add_numbers(self,low,high=None):
        """low, high: the smallest and the largest number of occupied states
        at each point, the same by default"""
        if high is None: high = low
        self.flat = self.flat and bool(np.all(np.less(low,high)))
        self.low = max(self.low,np.max(low))
        self.high = min(self.high,np.min(high))
    @property
    def constant(self): return self.low<=self.high


def _axes_and_momenta(h,axes,k0):
    """The directions of the search, and the function that gives the reduced
    momenta of h from the ones along these directions"""
    axes = list(range(h.dimensionality) if axes is None else axes)
    def momenta(qs):
        ks = np.tile(np.array(k0,dtype=float),(len(qs),1))
        ks[:,axes] = qs
        return ks
    return axes,momenta


def mesh_energies(h,nk=26,shift=0.,axes=None,k0=(0.,0.,0.),hkgen=None):
    """The energies on the mesh where smallest_direct_gap starts, with the
    same arguments"""
    (axes,momenta) = _axes_and_momenta(h,axes,k0)
    qs = np.array(kmesh(len(axes),nk=nk),dtype=float)[:,:len(axes)] + shift
    return peigvalsh_bloch(hkgen or h.get_hk_gen(),momenta(qs))


GapMinima = namedtuple("GapMinima",["gaps","ks","radii"])
GapMinima.__doc__ = """Minima of a gap, from the smallest one: the gaps,
their reduced momenta, and the radii of the regions around them where the
states rotate. No level moves by more than half the gap when every component
of the momentum changes by less than the radius, so outside of the regions of
the small gaps the occupied states change slowly"""


Regions = namedtuple("Regions",["ks","radii"])
Regions.__doc__ = """Regions of the zone where a set of states rotates fast:
the reduced momenta at their centers, and the radii, the distance where the
states rotate by about one radian. The ones of several searches add up with
join_regions"""


def join_regions(found):
    """All the regions of a list of GapMinima or Regions, as Regions"""
    return Regions(np.concatenate([x.ks for x in found]),
            np.concatenate([x.radii for x in found]))


def smallest_direct_gap(h,nocc,hkgen=None,**kwargs):
    """Smallest direct gap between the lowest nocc bands and the one above,
    over the Brillouin zone, and the momentum and the middle of the gap
    there, as (gap,k,energy). The arguments are the ones of gap_search"""
    if hkgen is None: hkgen = h.get_hk_gen()
    minima = gap_search(h,nocc,hkgen=hkgen,**kwargs)[0]
    k = minima.ks[0]
    e = np.sort(peigvalsh_bloch(hkgen,k[None])[0])
    return minima.gaps[0],k,(e[nocc]+e[nocc-1])/2.


def gap_search(h,nocc,below=0.,nk=26,energies=None,shift=0.,
        axes=None,k0=(0.,0.,0.),hkgen=None):
    """Minima of the direct gap between the lowest nocc bands and the one
    above over the Brillouin zone, as GapMinima, and the Regions of the zone
    where the lowest nocc bands rotate fast. These are the ones around the
    minima of the direct gap and of the gaps between the bands nocc-j and
    nocc+1+j, counted from one, for j=1,2..., and around the momenta with
    components 0 and 1/2.

    The search only has to tell if the gap is below the energy below: it
    ends at the first momentum where it is, and a gap above it is returned
    as soon as it cannot close further down.

    nk: points of the mesh per direction where the search starts
    energies: the energies on that mesh, in the order of kmesh, if they are
        already known, with shift the displacement of the mesh in each
        direction
    axes, k0: the directions searched, all by default, and the momentum
        along the others, for a plane of a three-dimensional zone
    hkgen: the function that gives the matrix at a reduced momentum, H(k) by
        default. For a sector of the states of h it is H(k) with the other
        sectors moved to high energies"""
    from ..multicell import hopping_scale
    if hkgen is None: hkgen = h.get_hk_gen()
    if energies is None:
        energies = mesh_energies(h,nk=nk,shift=shift,axes=axes,k0=k0,
                hkgen=hkgen)
    (axes,momenta) = _axes_and_momenta(h,axes,k0)
    if len(axes)==0: # a finite system has a single momentum
        e = np.sort(energies[0])
        minima = GapMinima(e[nocc:nocc+1]-e[nocc-1],np.array([k0]),
                np.array([np.inf]))
        return minima,join_regions([minima])
    d = len(axes)
    nks = nk_per_direction(nk,d)
    mesh = np.array(kmesh(d,nk=nk),dtype=float)[:,:d] + shift
    es = np.sort(energies,axis=1)
    # half a mesh spacing, and the largest change of a gap per unit of momentum
    (size,slope) = (0.5/min(nks),max(2.*level_slope(h,axes),1e-300))
    def nested(es,j): return es[:,nocc+j]-es[:,nocc-1-j] # the direct gap at j=0
    def gap(qs,j=0):
        return nested(np.sort(peigvalsh_bloch(hkgen,momenta(qs)),axis=1),j)
    def direct_minima(qs,gs): # from the points qs, with the direct gaps gs
        # the ones that can close, from the lowest gap, some at a time since
        # the first touching point ends the search
        on = np.argsort(gs)[:np.sum(gs<=below+slope*size)]
        for i in range(0,len(on),200):
            if np.min(gs)<=below: break
            j = on[i:i+200]
            (qs[j],gs[j]) = _newton(lambda q: hk_matrix_batch(hkgen,momenta(q)),
                qs[j],gs[j],nocc,2.*size,below,slope,hopping_scale(h))
        return _distinct(*_descend(gap,*_distinct(qs,gs,slope),size,below,
                slope),slope)
    gs = nested(es,0)
    starts = _mesh_starts(gs,nks)
    (qs,gs) = direct_minima(mesh[starts],gs[starts])
    others = [] # minima of the wider gaps
    for j in range(1,min(nocc,es.shape[1]-nocc)):
        if np.min(gs)<=below: break
        wide = nested(es,j)
        starts = _mesh_starts(wide,nks)
        # the mesh resolves the rotation around a larger minimum
        starts = starts[wide[starts]<slope*size]
        if len(starts)==0: break # the next gaps are larger
        # with degenerate bands this gap is the one before
        starts = starts[(wide-nested(es,j-1))[starts]>1e-6*slope]
        if len(starts)==0: continue
        (ps,ws) = _distinct(mesh[starts],wide[starts],slope)
        (ps,ws) = _distinct(*_descend(lambda q: gap(q,j),ps,ws,size,0.,
                slope),slope)
        others.append((ps,ws))
        (ps,ws) = direct_minima(np.array(ps),gap(ps))
        (qs,gs) = _distinct(np.concatenate([qs,ps]),np.concatenate([gs,ws]),
                slope)
    # Gamma and the other momenta with components 0 and 1/2, with their own gap.
    # When a Fermi line passes next to one of them, the descent from there falls
    # to the line, and the small gap at the momentum itself is not in the list
    ps = np.array(np.meshgrid(*[[0.,0.5]]*d)).reshape(d,-1).T
    ws = gap(ps)
    others.append((ps,ws))
    if np.min(ws)<=below: # the bands touch there, the lowest gap goes first
        (qs,gs) = (ps[np.argsort(ws)],np.sort(ws))
    (minima,*others) = [GapMinima(ws,momenta(ps),ws/slope)
            for (ps,ws) in [(qs,gs)]+others]
    return minima,join_regions([minima]+others)


def rotation_maxima(states,nk=SEARCH_MESH,eps=1e-6):
    """The maxima of the rotation of the states with the momentum over a
    two-dimensional zone, as Regions, for a set of states whose gap is not
    known, as a sector of the occupied ones.

    states: the function that gives the states at each of a list of reduced
        momenta, one conjugated state per row, always the same number
    nk: points of the mesh per direction where the search starts

    The part of the states at k+eps that is orthogonal to the ones at k,
    divided by eps, is the square root of the quantum metric, the rotation per
    unit of momentum. At a distance q from a small Dirac gap Delta with the
    velocity v its inverse is sqrt((Delta/v)^2+4q^2), up to a constant, so it
    falls slowly and a coarse mesh sees a very narrow maximum. The inverse is
    followed to its minima as the direct gap (directgap). The mesh is shifted
    because the rotation can vanish at a symmetric momentum in the middle of a
    ring of maxima. Across a Fermi line with a small pairing the rotation
    falls faster, and only the minima of a gap find it"""
    def rotation(q): # inverse of the rotation at each momentum
        ks = np.zeros((len(q),3,3)) # the momentum and its two neighbors
        ks[:,:,:2] = q[:,None]
        ks[:,[1,2],[0,1]] += eps
        ws = states(ks.reshape(-1,3))
        out = np.zeros(len(q))
        for i in range(len(q)):
            (w,*others) = [np.array(x) for x in ws[3*i:3*i+3]]
            for x in others:
                rest = x - x@np.conjugate(w).T@w # orthogonal to the first
                out[i] += np.sum(np.abs(rest)**2)
        return eps/np.sqrt(out+1e-24)
    qs = np.array(kmesh(2,nk=nk),dtype=float)[:,:2] + 0.3/nk
    values = rotation(qs)
    starts = _mesh_starts(values,(nk,nk))
    slope = 3. # of the inverse, 2 along each of the two directions
    (qs,values) = _descend(rotation,*_distinct(qs[starts],values[starts],
            slope),1./nk,1e-9,slope)
    (qs,values) = _distinct(qs,values,slope)
    ks = np.zeros((len(qs),3))
    ks[:,:2] = qs
    return Regions(ks,values)


def _distinct(qs,gs,slope):
    """The points qs, with the gaps gs, from the lowest gap, without the ones
    so close to a lower one that the gap cannot close between them"""
    order = np.argsort(gs)
    (qs,gs) = (qs[order],gs[order])
    keep = []
    for i in range(len(gs)):
        far = slope*np.max(np.abs(_periodic(qs[keep]-qs[i])),axis=1)
        if np.all(far>gs[keep]): keep.append(i)
    return qs[keep],gs[keep]


def _periodic(dk):
    """The difference dk of two reduced momenta, up to a reciprocal lattice
    vector, with every component in [-1/2,1/2)"""
    return (dk+0.5)%1.-0.5


def _mesh_starts(gs,nks):
    """The points of a periodic mesh where the descent starts, given the gaps
    gs there: the lowest point, and every point with a gap below its two
    neighbors along at least one direction. The valleys of the mesh, the
    points below all their neighbors, are not enough. Along a Fermi line
    with a small pairing, or next to a narrow cone, a deep and narrow valley
    crosses the lines of the mesh at points that are not a valley. In a run
    of equal gaps only the last one counts"""
    grid = np.reshape(gs,nks)
    eps = 1e-9*np.max(np.abs(gs))
    out = np.zeros(grid.shape,dtype=bool)
    out.flat[np.argmin(grid)] = True # one point also when the gap is flat
    for a in range(len(nks)):
        out |= ((grid<=np.roll(grid,1,axis=a)+eps) &
                (grid<np.roll(grid,-1,axis=a)-eps))
    return np.flatnonzero(out)


def _newton(hk,qs,gs,nocc,size,below,slope,scale,maxite=20):
    """Follow the points qs, with the gaps gs, to the touching points of the
    bands, and return the lowest gap met by each point and where, as (qs,gs).

    Next to a momentum q the bands nocc and nocc+1 are the ones of the two by
    two matrix d(q).sigma, with the gap 2|d|. The vector d is smooth in q,
    although the gap is not, and its slopes are the elements of dH/dq between
    the states of the two bands. So each step goes to the zero of d in first
    order (Gauss-Newton), at most a distance size away. The gap can grow in a
    step. This is what follows a narrow and curved valley, as the Fermi line of
    a superconductor with a small pairing, where a descent gets stuck. With
    degenerate bands, d has one component per pair of states.

    hk: the function that gives H at a list of momenta
    scale: an energy of the size of the hoppings"""
    d = qs.shape[1]
    (p,qs,gs) = (np.array(qs),np.array(qs),np.array(gs))
    on = np.arange(len(gs)) # the points that still move
    eps = 1e-5 # step of the derivatives
    around = eps*np.array([*np.zeros((1,d)),*np.identity(d),*(-np.identity(d))])
    for ite in range(maxite):
        ms = hk((p[on][:,None]+around).reshape(-1,d))
        ms = ms.reshape((len(on),1+2*d)+ms.shape[1:])
        dms = (ms[:,1:1+d]-ms[:,1+d:])/(2.*eps)
        (es,vs) = np.linalg.eigh(ms[:,0])
        g = es[:,nocc]-es[:,nocc-1]
        lower = g<gs[on]
        (gs[on[lower]],qs[on[lower]]) = (g[lower],p[on[lower]])
        if np.min(gs)<=below: break # found
        steps = _newton_steps(es,vs,dms,nocc,1e-6*scale)
        length = np.linalg.norm(steps,axis=1)
        steps *= np.minimum(1.,size/np.maximum(length,1e-300))[:,None]
        p[on] += steps
        # the ones that can close in one step, and whose step is long enough
        # to close the gap: next to a minimum that stays open it is not
        on = on[(length>1e-11) & (g<=below+slope*size)
                & (g<=below+2.*slope*length)]
        if len(on)==0: break
    return qs,gs


def _newton_steps(es,vs,dms,nocc,tol):
    """Steps of _newton at several momenta, from the energies es, the states
    vs and the derivatives dms of H there; levels closer than tol are
    degenerate"""
    gaps = es[:,nocc]-es[:,nocc-1]
    tol = (tol + 1e-3*gaps)[:,None]
    (lo,up) = (es[:,nocc-1:nocc]-es<tol,es-es[:,nocc:nocc+1]<tol)
    lo[:,nocc:] = False # the states degenerate with the two bands
    up[:,:nocc] = False
    # derivatives of H between the states, (momentum,direction,state,state)
    ms = np.conjugate(np.swapaxes(vs,1,2))[:,None]@dms@vs[:,None]
    mixed = 2.*ms*(lo[:,None,:,None] & up[:,None,None,:])
    # 2d is the gap along z, the only component that is not zero here, and the
    # mixed elements; slopes of the gap
    (d,diagonal) = (dms.shape[1],np.einsum("naii->nai",ms).real)
    z = (np.einsum("nai,ni->na",diagonal,up)/np.sum(up,axis=1)[:,None]
            - np.einsum("nai,ni->na",diagonal,lo)/np.sum(lo,axis=1)[:,None])
    mixed = mixed.reshape(len(es),d,-1)
    # least squares, with the shortest step when several ones are as good
    square = z[:,:,None]*z[:,None,:]
    square = square + (mixed@np.conjugate(np.swapaxes(mixed,1,2))).real
    inverse = np.linalg.pinv(square,rcond=1e-14,hermitian=True)
    return -np.einsum("nab,nb->na",inverse,z)*gaps[:,None]


def _descend(gap,qs,gs,size,below,slope,maxite=200):
    """Lowest gap reached from each of the points qs, with the gaps gs, and
    where, as (qs,gaps). All the points move together, so the energies come
    in batches.

    The square of the gap is a parabola around a touching point and around the
    minimum of a small gap. So at every step a parabola goes through its values
    at points at a distance size, and the point moves to the bottom of the
    parabola, at most two sizes away, or to the best of the points. The size
    is divided by 4, except when the bottom is further away, and then it is
    multiplied by 2. A point stops when its gap cannot go below the energy
    below within a distance size"""
    d = qs.shape[1]
    one = np.identity(d)
    pairs = [(i,j) for i in range(d) for j in range(i)]
    around = np.array([*one,*(-one)]+[one[i]+one[j] for (i,j) in pairs])
    (qs,gs,sizes) = (np.array(qs),np.array(gs),np.full(len(gs),size))
    for ite in range(maxite):
        if np.min(gs)<=below: break # found
        on = np.flatnonzero(gs<=below+slope*sizes) # it can still close
        if len(on)==0: break
        (q,s) = (qs[on],sizes[on,None])
        trial = q[:,None] + s[:,None]*around
        f = gap(trial.reshape(-1,d)).reshape(len(on),-1)
        (step,clipped) = _parabola_bottom(gs[on]**2,f**2,pairs)
        p = q + s*step
        trial = np.concatenate([trial,p[:,None]],axis=1)
        f = np.concatenate([f,gap(p)[:,None]],axis=1)
        best = np.argmin(f,axis=1)
        rows = np.arange(len(on))
        lower = f[rows,best]<gs[on]
        far = lower & clipped & (best==len(around))
        qs[on[lower]] = trial[rows,best][lower]
        gs[on[lower]] = f[rows,best][lower]
        sizes[on] *= np.where(far,2.,0.25)
    return qs,gs


def _parabola_bottom(f0,f,pairs,reach=2.):
    """Step to the bottom of the parabolas with the values f0 at the origin
    and f at the points of _descend, one parabola per row, and whether it is
    cut to the length reach. A direction where the parabola goes down is taken
    with the opposite curvature, so the step goes down too"""
    d = (f.shape[1]-len(pairs))//2
    (up,down) = (f[:,:d]-f0[:,None],f[:,d:2*d]-f0[:,None])
    b = (up-down)/2. # gradient
    A = np.zeros((len(f0),d,d)) # second derivatives
    A[:,range(d),range(d)] = up+down
    for (n,(i,j)) in enumerate(pairs):
        A[:,i,j] = A[:,j,i] = f[:,2*d+n]-f0-up[:,i]-up[:,j]
    (w,u) = np.linalg.eigh(A)
    # the floor is far from the smallest float, whose inverse overflows, and
    # the step is zero when the gap is flat
    w = np.maximum(np.abs(w),1e-12*np.max(np.abs(w),axis=1,initial=1e-88)[:,None])
    step = -np.einsum("nij,nj,nkj,nk->ni",u,1./w,u,b)
    length = np.linalg.norm(step,axis=1)
    cut = length>reach
    step[cut] *= (reach/length[cut])[:,None]
    return step,cut


def gap_regions(h,nk=SEARCH_MESH):
    """The number of occupied bands of h, the ones below zero energy, and the
    Regions of the zone where they rotate fast, from a search that starts on a
    mesh of nk points per direction. It does not raise: both are None in a
    metal, and the regions are None when the bands touch the ones above them
    and when no band or every band is occupied"""
    energies = mesh_energies(h,nk=nk)
    occupations = Occupations(h)
    occupations.add(energies)
    nocc = occupations.low
    if not occupations.constant: return None,None
    if nocc<=0 or nocc>=energies.shape[1]: return nocc,None
    tol = touching_tolerance(h)
    (minima,regions) = gap_search(h,nocc,below=tol,nk=nk,energies=energies)
    return nocc,(regions if minima.gaps[0]>tol else None)


def touching_tolerance(h,energies=0.):
    """Largest direct gap that counts as closed: 1e-7 of the largest hopping
    of h, plus the rounding of its energies"""
    from ..multicell import hopping_scale
    return 1e-7*hopping_scale(h) + 1e-14*np.max(np.abs(energies))


class GapClosedError(ValueError):
    """Raised when an invariant needs a gap between the occupied and the
    empty states and there is none: two bands touch, the Fermi energy cuts a
    band, or a flat band is at the Fermi energy. A sweep of a parameter
    through a topological transition can catch it to skip that point"""


def require_direct_gap(h,what,**kwargs):
    """Raise GapClosedError if the occupied bands touch the ones above them
    somewhere in the Brillouin zone, and otherwise return their number, with
    the arguments of require_gap_regions"""
    return require_gap_regions(h,what,**kwargs)[0]


def require_gap_regions(h,what,nocc=None,metal=False,occupations=None,
        energies=None,nk=26,shift=0.,**kwargs):
    """Raise GapClosedError if the occupied bands touch the ones above them
    somewhere in the Brillouin zone, and otherwise return their number and
    the Regions of the zone where they rotate fast, None when no band or every
    band is occupied. what names the invariant that needs the gap, and the
    other arguments go to gap_search.

    The occupied bands are the lowest nocc, or by default the ones below zero
    energy. Then a flat band at zero energy raises, since it is neither
    occupied nor empty, and so does a metal, where the number of bands
    below zero changes over the zone. With metal=True a metal returns
    (None,None) instead, for a number that is not quantized there and does
    not claim to be an invariant. occupations are the Occupations of the points
    of the calculation, if they are known, by default the ones of the mesh"""
    if np.min(nk)<10: # too coarse for the search
        (nk,shift,energies) = (26,0.,None)
    def on_mesh(): return mesh_energies(h,nk=nk,shift=shift,**kwargs)
    if nocc is None:
        if occupations is None:
            if energies is None: energies = on_mesh()
            occupations = Occupations(h)
            occupations.add(energies)
        if occupations.flat:
            raise GapClosedError(what+" needs a gap between the occupied and the "
              +"empty states, and here a flat band is at the Fermi energy, so "
              +"it is neither occupied nor empty. Shift the Fermi energy with "
              +"h.shift_fermi, or add a term that moves the flat band")
        if not occupations.constant:
            if metal: return None,None
            raise GapClosedError(what+" needs a gap between the occupied and the "
              +"empty states, and here the number of states below zero energy "
              +"changes over the Brillouin zone, so this is a metal. Shift "
              +"the Fermi energy into a gap with h.shift_fermi or "
              +"h.set_filling")
        nocc = occupations.low
    if energies is None: energies = on_mesh()
    if nocc<=0 or nocc>=np.shape(energies)[1]:
        return nocc,None # all or nothing
    tol = touching_tolerance(h,h.intra.diagonal())
    (minima,regions) = gap_search(h,nocc,below=tol,nk=nk,energies=energies,
            shift=shift,**kwargs)
    gap = minima.gaps[0]
    if gap<=tol:
        hkgen = kwargs.get("hkgen") or h.get_hk_gen()
        e = np.sort(peigvalsh_bloch(hkgen,minima.ks[:1])[0])
        e = (e[nocc]+e[nocc-1])/2. # the middle of the gap
        k = np.round(minima.ks[0,:h.dimensionality],4)+0.
        raise GapClosedError(what+" needs a gap between the occupied bands and "
          +"the ones above them, and here they touch at k="+str(k.tolist())
          +", at the energy "+str(float(np.round(e,8)))+" (the direct gap "
          +"there is "+str(gap)+"). The value would change with the k-mesh. "
          +"This is a semimetal, a nodal superconductor or a topological "
          +"transition; add a term that opens the gap")
    return nocc,regions


def require_green_gap(h,operator=None,what="the Chern number"):
    """Raise GapClosedError if the integral of the Green's function
    curvature, weighted by operator, is not defined because the occupied bands
    touch the ones above them at zero energy. A touching matters only if the
    states rotate around it and the operator, the identity by default, has
    weight on them (_touching_weight): two bands of different sectors can
    cross, a site can be decoupled at zero energy, and the bands of a sector
    where the operator is zero can touch, and the number does not change. A
    metal does not raise. A touching at another energy is inside of a Fermi
    line, with the two bands on the same side of zero, so it is a metal too,
    also when the line is too small for the mesh. A non-Hermitian H is checked
    at every k-point by green.berry_green_kfunction"""
    if h.non_hermitian: return
    energies = mesh_energies(h,nk=SEARCH_MESH)
    occupations = Occupations(h)
    occupations.add(energies)
    if occupations.flat: # the rotation of the flat band, away from symmetry
        k = np.array([0.1234,0.2718,0.])
        if _level_weight(h,operator,k)>1e-6: require_direct_gap(h,what) # raises
    nocc = occupations.low
    if not occupations.constant or nocc<=0 or nocc>=energies.shape[1]: return
    # a negative limit, so that the search goes on after the first touching
    minima = gap_search(h,nocc,below=-1e-300,nk=SEARCH_MESH,
            energies=energies)[0]
    tol = touching_tolerance(h,h.intra.diagonal())
    ks = minima.ks[minima.gaps<=tol]
    if len(ks)==0: return
    es = np.sort(peigvalsh_bloch(h.get_hk_gen(),ks),axis=1)
    middle = (es[:,nocc]+es[:,nocc-1])/2.
    where = "" if operator is None else (" in the states where the operator "
            +"is not zero")
    for k in ks[np.abs(middle)<=10.*tol]:
        if _touching_weight(h,operator,k,nocc)>1e-3:
            raise GapClosedError(what+" needs a gap between the occupied bands "
              +"and the ones above them"+where+", and here they touch at k="
              +str((np.round(k[:h.dimensionality],4)+0.).tolist())
              +", at the Fermi energy. The value would change with the k-mesh. "
              +"Add a term that opens the gap")


def _operator_matrix(operator,n,k):
    """The matrix of an operator at k, or the identity without an operator and
    for one that is not linear or that depends on the energy, which has no
    matrix"""
    from .. import algebra
    iden = np.identity(n,dtype=np.complex128)
    if operator is None: return iden
    if not getattr(operator,"linear",True): return iden
    if getattr(operator,"energy_dependent",False): return iden
    return np.asarray(algebra.todense(operator(iden,k=k)))


def _level_weight(h,operator,k):
    """How much of an operator is in the rotation of the states at zero
    energy at k: the size of O X, in units of the one of O, with
    X = <m|dH|n>/(E_n-E_m) between these states and all the others, per
    reduced momentum. It is zero for a decoupled site"""
    from .green import bloch_derivatives,orbital_positions
    from .. import algebra
    hkgen = h.get_hk_gen()
    (h0,*dhs) = bloch_derivatives(lambda q: algebra.todense(hkgen(q)),k,
            positions=orbital_positions(h))
    (e,u) = np.linalg.eigh(h0)
    o = _operator_matrix(operator,len(e),k)
    size = np.linalg.norm(o,2)
    zero = np.abs(e)<=touching_tolerance(h,e)
    if size==0. or not np.any(zero) or np.all(zero): return 0.
    (u0,u1) = (u[:,zero],u[:,~zero])
    out = 0.
    for dh in dhs:
        x = np.conj(u1.T)@dh@u0/e[~zero][:,None]
        out = max(out,np.linalg.norm(o@u1@x,2),
                np.linalg.norm(o@u0@np.conj(x.T),2))
    return out/size


def _touching_weight(h,operator,k,nocc,radius=1e-3):
    """How much of an operator is in the rotation of the states around the
    momentum k where the bands nocc and nocc+1 touch.

    At a distance q from a Dirac or a quadratic touching the states of the two
    sides rotate into each other at the rate X = <m|dH|n>/(E_n-E_m), which
    grows as 1/q. The curvature inside a gap that opens there is made of these
    elements, and it is weighted with the operator O. The value is
    q^2 |X| |O X|/|O|, the largest one over the directions of q, with the
    states that are degenerate at k. It is of order one for a touching that
    the operator sees. It goes to zero with q when the bands cross without
    any matrix element, and when O is zero on them"""
    from .green import bloch_derivatives,orbital_positions
    from .. import algebra
    hkgen = h.get_hk_gen()
    hk = lambda q: algebra.todense(hkgen(q))
    positions = orbital_positions(h)
    e = np.linalg.eigvalsh(hk(k))
    near = np.abs(e-(e[nocc]+e[nocc-1])/2.)<=10.*touching_tolerance(h,e)
    side = np.arange(len(e))<nocc # the occupied ones
    out = 0.
    for phi in np.pi*np.arange(8)/4.:
        q = k + radius*np.array([np.cos(phi),np.sin(phi),0.])
        (h0,*dhs) = bloch_derivatives(hk,q,positions=positions)
        (e,u) = np.linalg.eigh(h0)
        o = _operator_matrix(operator,len(e),q)
        size = np.linalg.norm(o,2)
        if size==0.: continue
        (e,s,u) = (e[near],side[near],u[:,near])
        o = np.conj(u.T)@o@u
        d = e[None,:]-e[:,None]
        # between the two sides, without the levels that still touch at q
        d[(s[:,None]==s[None,:])|(np.abs(d)<=touching_tolerance(h,e))] = np.inf
        for dh in dhs:
            x = np.conj(u.T)@dh@u/d
            out = max(out,np.linalg.norm(x,2)*np.linalg.norm(o@x,2)/size)
    return radius**2*out
