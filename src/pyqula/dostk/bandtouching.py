# The states of a mesh point where two bands nearly touch, for the linear
# interpolation on simplices (dostk/simplexdos.py, dmtk/simplexdm.py).
#
# The linear interpolation gives the projector of the state at a vertex to
# the whole star of the vertex, the simplices around it. This is right when
# the state changes little from the vertex to its neighbours. At a Dirac point
# opened by a small mass m it is wrong: with H = v k.s + m sz the two states
# have the polarization -+m/sqrt((v k)^2 + m^2). They are fully polarized at the
# vertex and lose the polarization at a distance m/v, much shorter than the
# spacing b of the mesh. The two levels have different weights, since one is
# the top of a cone and the other one the bottom, so the density matrix would
# jump to a full polarization with an infinitesimal mass, and a mean-field loop
# would find an order that gains an energy proportional to |m|.
#
# So the difference of the weights of two levels n and m at a vertex is
# multiplied by a factor F, the part of the star where their states keep the
# character that they have at the vertex. What measures it is the ratio of two
# splittings, the one at the vertex over the mean one of its neighbours,
#   t = (E_m - E_n)/<E_m - E_n>.
# Averaging m/sqrt((v k)^2 + m^2) over the outer half of the star, where the
# weights of the two cones differ, gives 2 to 3 times m/(v b), so F starts as
# 3t. For t above 1/2 the two bands are followed by the mesh and F = 1. In
# between F = u (3 - u^2)/2 with u = 2t, smooth at u = 1. An exact degeneracy
# is t = 0, where the two weights are averaged. Two bands split by the same
# field at every k have t = 1 however small the splitting is, so the
# magnetization of a metal is not touched.
#
# Two bands that cross without mixing, as the folded bands of a supercell,
# nearly touch too, but their states stay the same through the crossing. They
# belong to different sectors of H, which are treated one by one
# (dostk/bandsectors.py). A coupling between them above about 1e-6 of the
# hopping, as an order parameter of the supercell, joins the sectors, and the
# crossing is treated as a Dirac point. Below 1e-6 the bands follow the crossing,
# while the pairs of the coupled sectors are averaged in the same way
# (average_weights). So the response to the order parameter is linear on the two
# sides of 1e-6, but with a smaller slope below, and the two only agree
# on a fine mesh. Close to a transition a loop that starts below 1e-6 can lose an
# order that it finds from a larger seed.
#
# A level can nearly touch several others, and the pairs are not independent:
# two degenerate levels must keep one weight when a third one is close to one of
# them. So the weights w[n] of a point are the potentials of a network. Every pair
# is a conductance c = (1-F)/(2F) between them, and the new weights w' solve
#   w'[n] + sum_m c[n,m] (w'[n] - w'[m]) = w[n].
# For one pair this is w'[n] - w'[m] = F (w[n] - w[m]), and a degenerate pair has
# an infinite conductance, so its two weights are equal whatever the other levels
# do. The sum of the weights of the k-point stays, so the charge and the Fermi
# level are the ones of the linear bands, and every w' is between the smallest and
# the largest w.
#
# With an occupation there is one more case. When the chemical potential is
# between the two levels, the star of an insulator holds one full band and one
# empty band. The sum over the simplices is then the uniform mean over the
# k-points, that converges exponentially in the gap, and it has to stay. So the
# factor is s + (1-s) F, with s = 1 for a chemical potential between the
# levels and s = 0 when it is further from them than their splitting, linear
# in between. At a temperature T, s is convolved with -f'(x), as the weights are.
import numpy as np
from numba import jit, prange

from .. import parallel

_resolved = 0.5 # splitting at the vertex, over the one of its neighbours,
                # from which the mesh follows the two bands
_followed = 0.25 # the same for the matrix elements of a response. All the
                # elements of a state are averaged and not only a difference
                # of two weights, and with 0.5 the avoided crossings of a
                # disordered cell lose accuracy


@jit(nopython=True,parallel=True,cache=True)
def _star_sums(sim,esT,num,count):
    """num[n,v], the sum of the band n over the neighbours of the vertex v,
    each one counted once per simplex that it shares with v, and count[v]"""
    p = sim.shape[1]
    for it in range(sim.shape[0]):
        for i in range(p): count[sim[it,i]] += p-1
    for n in prange(esT.shape[0]):
        for it in range(sim.shape[0]):
            tot = 0.
            for i in range(p): tot += esT[n,sim[it,i]]
            for i in range(p): num[n,sim[it,i]] += tot-esT[n,sim[it,i]]


def neighbor_mean(sim,es,corners=None,columns=None):
    """Mean of the band energies es[k,n] over the neighbours of every vertex.
    With corners, a bandsectors.MeshCorners, es are the energies at the corners
    of its cells, and the mean is the one of each point of its mesh, over the
    stars of all its corners. columns are the bands of the point that es[c,n]
    are, the ones of corners when None"""
    esT = np.ascontiguousarray(np.transpose(es))
    num,count = np.zeros(esT.shape),np.zeros(es.shape[0])
    parallel.set_num_threads()
    _star_sums(sim,esT,num,count)
    num,count = num.T,np.repeat(count[:,None],es.shape[1],axis=1)
    if corners is not None:
        num = corners.to_points(num,columns)
        count = corners.to_points(count,columns)
    return np.ascontiguousarray(num/count)


@jit(nopython=True,cache=True)
def _kept(t):
    """F, the part of the difference of two weights that is kept"""
    u = t/_resolved
    if u>=1.: return 1.
    return u*(3.-u*u)/2.


@jit(nopython=True,cache=True)
def _softplus(x):
    """log(1 + e^x)"""
    if x>0.: return x+np.log1p(np.exp(-x))
    return np.log1p(np.exp(x))


@jit(nopython=True,cache=True)
def _between(e1,e2,mu,T):
    """s, 1 with mu between the levels e1 < e2 and falling to 0 at a distance
    e2-e1 from them, convolved with -f'(x) at the temperature T"""
    d = e2-e1
    if T<=0.: return max(0.,min(1.,1.-max(e1-mu,mu-e2)/d))
    x1 = (mu-e1)/T; x2 = (mu-e2-d)/T; y = d/T
    if y>1.: return (_softplus(x1+y)-_softplus(x1)
            -_softplus(x2+y)+_softplus(x2))/y
    # the same differences without the cancellation of a small splitting
    p1 = np.exp(-_softplus(-x1)); p2 = np.exp(-_softplus(-x2))
    a = np.expm1(y)
    return (np.log1p(p1*a)-np.log1p(p2*a))/y


@jit(nopython=True,cache=True)
def _conductances(e,near,w,tol,occupied,mu,T,small,c):
    """c[n,m], the coupling of the weights w[n,:] and w[m,:] of every two levels
    of one k-point that nearly touch. Returns whether it changes any weight"""
    changes = False
    for n in range(len(e)-1):
        for m in range(n+1,len(e)):
            d = e[m]-e[n]; far = near[m]-near[n]
            if d<tol and far<tol: y = 1. # one level, at the neighbours too
            elif d<_resolved*far: y = 1.-_kept(d/far)
            else: continue
            if occupied and d>=tol: y *= 1.-_between(e[n],e[m],mu,T)
            c[n,m] = y/2./max(1.-y,1e-30)
            c[m,n] = c[n,m]
            if y>0. and np.max(np.abs(w[m]-w[n]))>small: changes = True
    return changes


@jit(nopython=True,cache=True)
def _solve_network(c,w):
    """solve (1+L) w' = w in place, with L the Laplacian of the conductances
    c[n,m]. The levels are eliminated one by one, which connects the others
    through the one that leaves. There are only sums of positive numbers, so
    a conductance can be as large as 1e30, for a degenerate level"""
    nb = len(w)
    ground,total = np.ones(nb),np.ones(nb)
    for k in range(nb-1,0,-1):
        total[k] = ground[k]+np.sum(c[k,:k])
        for i in range(k):
            if c[k,i]==0.: continue
            p = c[k,i]/total[k]
            ground[i] += p*ground[k]
            w[i] += p*w[k]
            for j in range(k):
                if j!=i: c[i,j] += p*c[k,j]
    w[0] /= ground[0]
    for k in range(1,nb):
        for j in range(k): w[k] += c[k,j]*w[j]
        w[k] /= total[k]


@jit(nopython=True,parallel=True,cache=True)
def _average_jit(es,near,W,tol,occupied,mu,T,small):
    nb = es.shape[1]
    for ik in prange(es.shape[0]):
        c = np.zeros((nb,nb))
        if _conductances(es[ik],near[ik],W[ik],tol,occupied,mu,T,small,c):
            _solve_network(c,W[ik])


def average_levels(es,near,W,tol,mu=None,T=0.):
    """The weights W[k,n,c] of the levels es[k,n], in increasing order at each
    k, as they multiply the states, in place: averaged over the levels that are
    degenerate, whose states are any basis, and with a smaller difference for
    two levels that nearly touch, see the module comment. near are the levels
    of neighbor_mean, and tol the splitting of one degenerate level,
    operatortk.degenerate.level_tolerance. A pair closer than tol only at this
    point goes with the ones that nearly touch, so that nothing happens when a
    field takes its splitting through tol. mu and T are the chemical potential
    and the temperature when W is an occupation, and mu is None when it is a
    weight at one energy, as in a density of states"""
    parallel.set_num_threads()
    occupied = mu is not None
    small = 1e-13/len(es) if occupied else 0. # a full pair has no difference
    _average_jit(np.ascontiguousarray(es),np.ascontiguousarray(near),W,
            float(tol),occupied,float(mu) if occupied else 0.,float(T),small)


def average_weights(corners,es,W,tol,mu,T,groups=None):
    """average_levels for the weights W[k,n,c] of the bands es[k,n] at the
    points of the mesh of corners (bandsectors.MeshCorners), in place, inside
    each one of the groups of bands that H connects (BandSectors.groups). The
    bands of a group that has several sectors are ordered by energy first,
    since the states of two of them that nearly touch are mixed by the
    coupling"""
    nb = es.shape[1]
    if groups is None: groups = [slice(0,nb)]
    ec = corners.to_corners(es)
    columns = corners.columns
    order = np.tile(np.arange(nb),(len(es),1)) # by energy in each group
    for g in groups:
        if np.all(es[:,g][:,1:]>=es[:,g][:,:-1]): continue
        order[:,g] = g.start+np.argsort(es[:,g],axis=1,kind="stable")
        ec = ec.copy() if ec is es else ec
        ec[:,g] = np.sort(ec[:,g],axis=1)
        if columns is not None:
            if columns is corners.columns: columns = columns.copy()
            columns[:,g] = np.sort(columns[:,g],axis=1)
    near = neighbor_mean(corners.simplices[0],ec,corners,columns)
    levels_of = np.take_along_axis(es,order,axis=1)
    for g in groups:
        if g.stop-g.start==1: continue
        at = (np.arange(len(es))[:,None],order[:,g])
        Wg = np.ascontiguousarray(W[at])
        average_levels(levels_of[:,g],near[:,g],Wg,tol,mu=mu,T=T)
        W[at] = Wg


# A response has the product of the two states n at k and m at k+q in its matrix
# elements G_nm = <n,k|A|m,k+q><m,k+q|B|n,k>. At q=0 both turn together around a
# Dirac point, and an average over the levels alone would lose, for example, that
# the total charge never connects two bands. So the elements themselves are
# averaged over the star: with F_n(k) the part of the state n that its star
# represents, G_nm(k) becomes K G_nm(k) + (1-K) <G_nm>, with K = F_n(k) F_m(k+q)
# and <G_nm> the mean over the neighbours of k. At an exact degeneracy K = 0 and
# the basis of the level does not enter.

@jit(nopython=True,parallel=True,cache=True)
def _kept_jit(es,near,label,tol,out):
    """out[k,n], the smallest F of the pairs of n with a level of its sector.
    Two levels closer than tol at the point and around it, as the two spins of
    a crystal without magnetism, are one level and not a touching"""
    for ik in prange(es.shape[0]):
        for n in range(es.shape[1]):
            for m in range(n+1,es.shape[1]):
                if label[m]!=label[n]: break
                d = es[ik,m]-es[ik,n]; far = near[ik,m]-near[ik,n]
                if far<tol or not d<_followed*far: continue
                F = _kept(d/far*_resolved/_followed)
                out[ik,n] = min(out[ik,n],F); out[ik,m] = min(out[ik,m],F)


class StarAverage():
    """The average of the matrix elements of a response over the star of the
    points where two bands nearly touch, on the corners of a mesh
    (bandsectors.MeshCorners), with the bands E1 at k and E2 at k+q ordered by
    energy in every sector label. tol is the distance of a degenerate level"""
    def __init__(self,corners,label,E1,E2,tol):
        parallel.set_num_threads()
        sim,index = corners.simplices[0],corners.index
        def kept(E):
            near = corners.to_corners(neighbor_mean(sim,E,corners))
            out = np.ones(E.shape)
            _kept_jit(np.ascontiguousarray(E),np.ascontiguousarray(near),
                    np.asarray(label),tol,out)
            return out
        F1,F2 = kept(E1),kept(E2)
        self.at = np.nonzero(np.any(F1<1.,axis=1)|np.any(F2<1.,axis=1))[0]
        self.K = F1[self.at][:,:,None]*F2[self.at][:,None,:]
        self.stars = [] # (neighbours, their bands) of every point of at
        if len(self.at)==0: return
        if index is None: index = np.arange(corners.npoints)
        here = np.isin(index,index[self.at])
        rows = sim[np.any(here[sim],axis=1)]
        bonds = np.concatenate([np.roll(rows,-i,axis=1)[:,[0,j]]
            for i in range(rows.shape[1]) for j in range(1,rows.shape[1])])
        bonds = bonds[here[bonds[:,0]]]
        bonds = bonds[np.argsort(index[bonds[:,0]],kind="stable")]
        points = index[bonds[:,0]]
        for c in self.at:
            # the star of a point at the end of the zone is in several parts,
            # around the corners a that are the same point
            a,b = bonds[slice(*np.searchsorted(points,[index[c],index[c]+1]))].T
            bands = np.tile(np.arange(E1.shape[1]),(len(b),1))
            if corners.columns is not None:
                bands = np.argsort(corners.columns[a],axis=1)[:,
                        corners.columns[c]]
            self.stars.append((b,bands))
    def elements(self,G):
        """the matrix elements G[c,n,m,...] averaged, in place"""
        new = [np.mean(G[b[:,None,None],p[:,:,None],p[:,None,:]],axis=0)
                for (b,p) in self.stars] # before any of them changes
        for (c,K,g) in zip(self.at,self.K,new):
            G[c] = K[:,:,None]*G[c]+(1.-K[:,:,None])*g
    def weights(self,W):
        """the same average moved to the weights W[c,n,m,...] that multiply the
        elements, in place"""
        old = W[self.at]
        W[self.at] = self.K[:,:,:,None]*old
        for (w,K,(b,p)) in zip(old,self.K,self.stars):
            part = (1.-K[:,:,None])*w/len(b)
            for (bi,pi) in zip(b,p): W[bi][np.ix_(pi,pi)] += part
