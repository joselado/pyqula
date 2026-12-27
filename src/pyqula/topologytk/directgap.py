"""The direct gap above the occupied bands, which every invariant of an
insulator needs

A Chern number on a mesh of plaquettes, a winding of Wannier centers and a
symmetry indicator are integers for any set of states, also when the valence
and the conduction bands touch at a momentum that the calculation does not
visit. The integer then means nothing, and it changes with the mesh. Here the
touching is searched over the continuous k, and require_direct_gap raises
when it is found.

The search (smallest_direct_gap) has four steps:

1. The gaps on a mesh of k-points, 25 per direction by default.
2. The starts: every point of the mesh with a gap below its two neighbors
   along at least one direction (_mesh_starts).
3. From each start, steps to the zero of the two by two Hamiltonian of the
   two bands (_newton). They find a touching point.
4. From the lowest gap met by each start, a descent to a minimum of the gap
   (_descend), for the bands that do not touch.

All the starts move together, so the energies are computed in batches. Most
starts of an insulator stop at once, because of the bound on the slope of a
level of kpointstk.bandsearch.level_slope, and a gap moves by at most twice as
much. A gap too large to close within the next step is not followed.

This is a search from a finite mesh and not a proof that there is a gap.
kpointstk.bandsearch.search_below is a proof, and it needs far more
diagonalizations for a small pairing.
"""
import numpy as np
from ..htk.eigenvectors import hk_matrix_batch,peigvalsh_bloch
from ..kpointstk.bandsearch import level_slope
from ..kpointstk.kmesh import kmesh,nk_per_direction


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


def mesh_energies(h,nk=25,shift=0.,axes=None,k0=(0.,0.,0.),hkgen=None):
    """The energies on the mesh where smallest_direct_gap starts, with the
    same arguments"""
    (axes,momenta) = _axes_and_momenta(h,axes,k0)
    qs = np.array(kmesh(len(axes),nk=nk),dtype=float)[:,:len(axes)] + shift
    return peigvalsh_bloch(hkgen or h.get_hk_gen(),momenta(qs))


def smallest_direct_gap(h,nocc,below=0.,nk=25,energies=None,shift=0.,
        axes=None,k0=(0.,0.,0.),hkgen=None):
    """Smallest direct gap between the lowest nocc bands and the one above,
    over the Brillouin zone, and the momentum and the middle of the gap
    there, as (gap,k,energy).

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
        return e[nocc]-e[nocc-1],np.array(k0),(e[nocc]+e[nocc-1])/2.
    def gap(qs):
        es = np.sort(peigvalsh_bloch(hkgen,momenta(qs)),axis=1)
        return es[:,nocc]-es[:,nocc-1]
    d = len(axes)
    nks = nk_per_direction(nk,d)
    qs = np.array(kmesh(d,nk=nk),dtype=float)[:,:d] + shift
    es = np.sort(energies,axis=1)
    gs = es[:,nocc]-es[:,nocc-1]
    starts = _mesh_starts(gs,nks)
    (qs,gs) = (qs[starts],gs[starts])
    (size,slope) = (0.5/min(nks),2.*level_slope(h,axes)) # half a mesh spacing
    # the ones that can close, from the lowest gap, some at a time since the
    # first touching point ends the search
    on = np.argsort(gs)[:np.sum(gs<=below+slope*size)]
    for i in range(0,len(on),200):
        if np.min(gs)<=below: break
        j = on[i:i+200]
        (qs[j],gs[j]) = _newton(lambda q: hk_matrix_batch(hkgen,momenta(q)),
            qs[j],gs[j],nocc,2.*size,below,slope,hopping_scale(h))
    (q,g) = _descend(gap,qs,gs,size,below,slope)
    k = momenta([q])
    e = np.sort(peigvalsh_bloch(hkgen,k)[0])
    return g,k[0],(e[nocc]+e[nocc-1])/2.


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
    out = grid==np.min(grid)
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
        # the ones that still move and can close in one step
        on = on[(length>1e-11) & (g<=below+slope*size)]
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
    """Lowest gap reached from the points qs, with the gaps gs, and where, as
    (q,gap). All the points move together, so the energies come in batches.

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
    i = np.argmin(gs)
    return qs[i],gs[i]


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
    w = np.maximum(np.abs(w),1e-12*np.max(np.abs(w),axis=1,initial=1e-300)[:,None])
    step = -np.einsum("nij,nj,nkj,nk->ni",u,1./w,u,b)
    length = np.linalg.norm(step,axis=1)
    cut = length>reach
    step[cut] *= (reach/length[cut])[:,None]
    return step,cut


def touching_tolerance(h,energies=0.):
    """Largest direct gap that counts as closed: 1e-7 of the largest hopping
    of h, plus the rounding of its energies"""
    from ..multicell import hopping_scale
    return 1e-7*hopping_scale(h) + 1e-14*np.max(np.abs(energies))


def require_direct_gap(h,what,nocc=None,metal=False,occupations=None,
        energies=None,nk=25,shift=0.,**kwargs):
    """Raise if the occupied bands touch the ones above them somewhere in the
    Brillouin zone, and otherwise return their number. what names the
    invariant that needs the gap, and the other arguments go to
    smallest_direct_gap.

    The occupied bands are the lowest nocc, or by default the ones below zero
    energy. Then a flat band at zero energy raises, since it is neither
    occupied nor empty, and so does a metal, where the number of bands
    below zero changes over the zone. With metal=True a metal returns None
    instead, for a number that is not quantized there and does not claim to
    be an invariant. occupations are the Occupations of the points of the
    calculation, if they are known, by default the ones of the mesh"""
    if np.min(nk)<10: # too coarse for the search
        (nk,shift,energies) = (25,0.,None)
    def on_mesh(): return mesh_energies(h,nk=nk,shift=shift,**kwargs)
    if nocc is None:
        if occupations is None:
            if energies is None: energies = on_mesh()
            occupations = Occupations(h)
            occupations.add(energies)
        if occupations.flat:
            raise ValueError(what+" needs a gap between the occupied and the "
              +"empty states, and here a flat band is at the Fermi energy, so "
              +"it is neither occupied nor empty. Shift the Fermi energy with "
              +"h.shift_fermi, or add a term that moves the flat band")
        if not occupations.constant:
            if metal: return None
            raise ValueError(what+" needs a gap between the occupied and the "
              +"empty states, and here the number of states below zero energy "
              +"changes over the Brillouin zone, so this is a metal. Shift "
              +"the Fermi energy into a gap with h.shift_fermi or "
              +"h.set_filling")
        nocc = occupations.low
    if energies is None: energies = on_mesh()
    if nocc<=0 or nocc>=np.shape(energies)[1]: return nocc # all or nothing
    tol = touching_tolerance(h,h.intra.diagonal())
    (gap,k,e) = smallest_direct_gap(h,nocc,below=tol,nk=nk,energies=energies,
            shift=shift,**kwargs)
    if gap<=tol:
        k = np.round(k[:h.dimensionality],4)+0.
        raise ValueError(what+" needs a gap between the occupied bands and "
          +"the ones above them, and here they touch at k="+str(k.tolist())
          +", at the energy "+str(float(np.round(e,8)))+" (the direct gap "
          +"there is "+str(gap)+"). The value would change with the k-mesh. "
          +"This is a semimetal, a nodal superconductor or a topological "
          +"transition; add a term that opens the gap")
    return nocc
