"""Search over the continuous k for a gap that closes between the points of
a mesh

Every point of the mesh is the center of a cell. When every component of the
reduced momentum moves by at most s, a function f moves by at most slope*s. So
a cell of half width s, with the value f at its center, cannot reach an energy
limit if f - slope*s is above it, and it is dropped. Every other cell is split
in two along each direction. The search ends when a value at or below the limit
is found, or when no cell is left, and then the limit is nowhere reached.

A descent to a minimum cannot prove that. Between two Dirac points that are
about to merge the gap has a saddle point, with zero slope, where a descent
stops. But a descent is fast along a narrow valley, as the Fermi line of a
nodal superconductor with a small pairing, which many small cells are needed
to cover. So a long search also does a few descents, only to find a value below
the limit sooner. They never decide that the limit is not reached.

The function can be the distance of the closest level to the Fermi level
(closest_level), or the gap between two bands. For the levels the bound is the
following. A phase of each orbital does not change them, so H(k) can be written
with the phase of the whole bond, exp(i 2 pi q.f), with f the reduced
components of the vector from an orbital i to an orbital j of the cell R. When
every component of q moves by at most s, H changes by a matrix whose elements
are below

    s 2 pi sum_R |t_ij(R)| sum_a |f_a|,

and no level moves by more than the norm of this matrix (Weyl's inequality).
A bond is short, also in a large cell, so the bound is close to the velocity
of the bands. A gap between two bands moves by at most twice as much.
"""
from collections import namedtuple
import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from .kmesh import kmesh,nk_per_direction


def level_slope(h,axes=None):
    """Bound on the change of any level of h when the reduced momenta along
    axes, all the periodic directions by default, change by at most 1"""
    from ..htk.kchain import cell_hoppings
    if axes is None: axes = range(h.dimensionality)
    axes = list(axes)
    n = h.intra.shape[0]
    g = h.geometry
    a = np.array([g.a1,g.a2,g.a3])[:h.dimensionality]
    f = np.array(g.r)@np.linalg.pinv(a) # reduced positions of the sites
    f = np.repeat(f,n//len(f),axis=0) # and of the orbitals
    intra,hopping = cell_hoppings(h)
    rows,cols = np.zeros(n),np.zeros(n) # the sums along each row and column
    for (d,m) in [(np.zeros(3),intra)]+list(hopping):
        m = coo_matrix(m)
        bond = f[m.col] + np.array(d)[:h.dimensionality] - f[m.row]
        w = np.abs(m.data)*np.sum(np.abs(bond[:,axes]),axis=1)
        rows += np.bincount(m.row,w,n)
        cols += np.bincount(m.col,w,n)
    # the 2-norm of a matrix is below sqrt(|m|_1 |m|_inf)
    return 2.*np.pi*np.sqrt(np.max(rows)*np.max(cols))


Search = namedtuple("Search",["value","q","closed"])
Search.__doc__ = """The result of search_below: the smallest value met, its
reduced momentum, and closed, which is True when the limit is reached, False
when it is nowhere reached, and None when the search could not decide"""


def search_below(f,slope,limit,qs,nk,values=None,maxpoints=1000000):
    """Tell if a function of the momentum is at or below an energy somewhere in
    the Brillouin zone, as a Search.

    f: function that takes an array of reduced momenta, one per row, and
        returns one value for each
    slope: bound on the change of f when every component of the momentum
        changes by at most 1
    limit: the energy, positive. A value above it by less than one percent can
        count as reached
    qs, nk: the momenta of a uniform mesh of the zone, with any shift, and its
        number of points per direction
    values: f at qs, if it is already known
    maxpoints: largest number of momenta computed besides the mesh"""
    d = qs.shape[1]
    if values is None: values = f(qs)
    widths = np.tile(0.5/np.array(nk_per_direction(nk,d)),(len(qs),1)) # half
    i = np.argmin(values)
    (lowest,where) = (values[i],qs[i])
    (computed,batch,descent) = (0,1,100)
    while lowest>limit:
        size = np.max(widths,axis=1)
        on = values-slope*size<=limit # the cells that can reach the limit
        if not np.any(on): return Search(lowest,where,False)
        (qs,values,widths,size) = (qs[on],values[on],widths[on],size[on])
        first = np.argsort(values)[:batch] # split the lowest ones first
        if slope*size[first[0]]<=1e-2*limit: # nothing left to resolve
            return Search(lowest,where,True)
        (qnew,wnew) = _split(qs[first],widths[first])
        computed += len(qnew)
        if computed>maxpoints: return Search(lowest,where,None)
        if computed>descent: # from the lowest cell, each time it is doubled
            i = first[0]
            (v,q,n) = _descend(f,values[i],qs[i],size[i],slope,limit)
            if v<=limit: return Search(v,q,True)
            (computed,descent) = (computed+n,2*descent)
        vnew = f(qnew)
        i = np.argmin(vnew)
        # few cells while the value goes down, and more and more otherwise
        if vnew[i]<lowest: (lowest,where,batch) = (vnew[i],qnew[i],1)
        else: batch = 2*batch
        (qs,values,widths) = [np.concatenate([np.delete(a,first,axis=0),b])
                for (a,b) in ((qs,qnew),(values,vnew),(widths,wnew))]
    return Search(lowest,where,True)


def _descend(f,value,q,size,slope,limit):
    """Lowest value of f met by a Nelder-Mead descent from q, where it is
    value, with a first step size, as (value,momentum,number of evaluations).
    It ends when the limit is reached or cannot be reached any more"""
    d = len(q)
    simplex = np.vstack([np.zeros(d),np.eye(d)]) # of size 1
    n = 0
    while limit<value<=limit+slope*size:
        r = minimize(lambda q: f(q[None])[0],q,method="Nelder-Mead",
            options=dict(initial_simplex=q+size*simplex,xatol=size/4.,
                fatol=np.inf))
        (value,q,size,n) = (r.fun,r.x,size/4.,n+r.nfev)
    return value,q,n


def _split(qs,widths):
    """Split each cell, of center q and half widths w, in two along its long
    directions, those above half of the longest one"""
    long = widths>0.5*np.max(widths,axis=1,keepdims=True)
    widths = np.where(long,0.5*widths,widths)
    for a in range(qs.shape[1]):
        on = long[:,a]
        step = np.zeros_like(widths)
        step[on,a] = widths[on,a]
        qs = np.concatenate([qs-step,(qs+step)[on]])
        widths = np.concatenate([widths,widths[on]])
        long = np.concatenate([long,long[on]])
    return qs,widths


def closest_level(h,nk,limit,energies=None):
    """Tell if a level of h is at a distance of at most limit from the Fermi
    level somewhere in the Brillouin zone, as a Search whose value is that
    distance, zero in a metal.

    A small gap along a whole surface of a 3D cell can need more
    diagonalizations than the largest number of them, some ten seconds. The
    search is then undecided, closed is None, and there is a warning. The cells
    with the lowest levels, and descents from them, did not meet a node, so the
    callers take it as an insulator. A 3D semimetal whose bands are closer than
    about 1e-3 of the hopping on a whole surface can be missed in this way.

    energies: the bands on the mesh nk, one row per k-point, if they are
        already known"""
    from ..htk.eigenvectors import peigvalsh_bloch
    dim = h.dimensionality
    hkgen = h.get_hk_gen()
    ks = np.array(kmesh(dim,nk=nk),dtype=float)
    if energies is None: energies = peigvalsh_bloch(hkgen,ks)
    n = np.sum(energies[0]<0.) # filled bands
    def distance(es): # zero where another number of bands is filled
        return np.where(np.sum(es<0.,axis=1)==n,np.min(np.abs(es),axis=1),0.)
    def f(qs):
        ks = np.zeros((len(qs),3))
        ks[:,:dim] = qs
        return distance(peigvalsh_bloch(hkgen,ks))
    # a diagonalization grows as the cube of the size of the matrix, so this
    # is some ten seconds of them
    maxpoints = int(np.clip(4e9/h.intra.shape[0]**3,200,1e6))
    level = search_below(f,level_slope(h),limit,ks[:,:dim],nk,
                values=distance(energies),maxpoints=maxpoints)
    if level.closed is None: warnings.warn("the closest level found is at "
        "%.3g from the Fermi level, and %d diagonalizations cannot exclude "
        "one at less than %.3g. The system is taken as an insulator; a larger "
        "nk makes the search easier"%(level.value,maxpoints,limit))
    return level
