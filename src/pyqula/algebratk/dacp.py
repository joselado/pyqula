"""The dual Chebyshev solver of krylov.py (solver="dacp"), for many
eigenpairs inside the spectrum with no factorization.

The method is DACP, Guan and Zhang, arXiv:2011.02107. The Chebyshev
recursion is used twice. First as a filter: T_K of a parabola in the matrix
grows exponentially inside a window of energies and stays below one outside
of it, so a few random vectors become packets of the states of the window.
Then as an evolution: T_x(mhat) = cos(x arccos(mhat)) on those packets, at
pairs of orders x spaced by 2 pi over the angular width of the window, gives
as many independent vectors as the window has states, and a Rayleigh-Ritz in
them gives the states. The number of products with the matrix in the evolution
is about the number of states of the window times half the spacing, which
does not depend on how many states are asked for.

What is different from the paper:
- the window is around any energy, and the spectrum need not be symmetric;
- the basis is stored, which gives the eigenvectors and errors at rounding,
  where the overlaps from the moments alone left up to 1e-6;
- a block of b vectors holds at most b copies of a degenerate level. The
  converged states are locked, and the next round, with a block twice as
  large, runs in the space orthogonal to them, which the matrix does not
  leave, so it only sees the states still missing;
- a completeness check: fresh random vectors go through the filter, and
  what is left of them outside the states found has to be negligible. A
  missed state of the window would stand out by the gain of the filter.

It runs on the CPU only."""

import numpy as np
import scipy.linalg as dlg
from .lapackeigh import lapack_eigh

from . import chebfilter


over = 1.15 # basis vectors per state of the filter window
# log of the gain of the filter at the edge of the target. A state outside
# the window leaks into an eigenvector as one over the gain, while the error
# of the level is the square of that: at 17 the levels were right to 1e-15
# and the residuals of the vectors stopped at 1e-6. The n states outside
# add up at random, hence log(n)/2 more
log_gain = 28.
max_gain = 40. # and at the center: a double resolves no weaker packet
coverages = np.linspace(0.3,0.55,6) # target over filter window, tried in turn
minblock,maxblock = 4,32 # vectors of the first block
dense_cost = 0.1 # of the algebra in a basis of D vectors, in products over D^2
probe_block = 2 # vectors of the completeness check
probe_tol = 1e-3 # what is left of them, relative to the gain at the edge
maxround = 24
maxpolish = 2 # more passes of the filter for pairs almost converged
# residual of a state locked for the next rounds, over that of a converged
# one. A locked state is mixed with a close neighbor by its residual over
# their distance, and the neighbor, searched orthogonal to it, cannot get a
# residual below that of the locked one
lock_tol = 0.1
rank_cut = 1e-12 # of the pivoted QR of the basis, relative
count_moments = 512 # KPM moments of the count of states, at first
count_maxmoments = 2**15
count_vectors = 4
bins = 6 # of the window, for its largest density of states
peak = 2. # largest over average density followed
few = 100 # states that cost less than finding a narrower window
seed = 0
_trace = None # a function called with the state of every round, or None
_stats = {"rounds":0,"products":0,"windows":0,"dense":0,"basis":0,
        "polished":0}


class _Count:
    """The KPM count of the states in an energy interval"""
    def __init__(self,mhat,c,h):
        self.mhat,self.c,self.h = mhat,c,h
        self.nmom = count_moments
        self._run()
    def _run(self):
        self.mu = chebfilter.moments(self.mhat,self.nmom,count_vectors,seed)
        _stats["products"] += count_vectors*self.nmom//2
    def refine(self):
        """Four times the moments; returns whether there were any left"""
        if self.nmom>=count_maxmoments: return False
        self.nmom = 4*self.nmom
        self._run()
        return True
    def __call__(self,lo,hi):
        return chebfilter.count(self.mu,self.mhat.shape[0],(lo-self.c)/self.h,
                (hi-self.c)/self.h)
    def needed(self,x,ar):
        """The states that the evolution has to resolve in the window x-ar
        to x+ar: its orders resolve the same density of states per angle
        everywhere, so it is the largest density in bins of the angle times
        the width, and not the number of states, which is smaller when part
        of the window is empty (at the edge of the spectrum, around a gap).
        At most peak times the number of states, since a degenerate level
        asks for a larger block and not for more orders"""
        t1,t2 = _angles(x,ar)
        ts = np.linspace(t1,t2,bins+1)
        ds = [chebfilter.count(self.mu,self.mhat.shape[0],np.cos(ts[i+1]),
            np.cos(ts[i])) for i in range(bins)]
        return max(1.,min(bins*max(ds),peak*sum(ds)))


def _angles(x,w):
    """The angular interval of the window x-w to x+w"""
    return (float(np.arccos(np.clip(x+w,-1.,1.))),
            float(np.arccos(np.clip(x-w,-1.,1.))))


def filter_coefficients(x,ar,K):
    """Chebyshev coefficients of T_K(F(y)) over its maximum, where the
    parabola F maps |y-x|<ar below -1 and the rest of [-1,1] inside [-1,1],
    and the filter at the distance u*ar from x, as a function of u. The
    polynomial has degree 2K, so 2K+1 Chebyshev nodes give it exactly"""
    from scipy.fft import dct
    top = (1.+abs(x))**2
    E0 = (top-ar**2)/2. ; Ec = (top+ar**2)/2.
    tmax = np.arccosh(Ec/E0) # at the center
    def value(y): # up to the sign (-1)^K
        f = ((y-x)**2-Ec)/E0 ; out = np.empty_like(f)
        inside = f<-1.
        out[inside] = np.exp(K*(np.arccosh(-f[inside])-tmax))
        out[~inside] = ((-1)**K*2.*np.exp(-K*tmax)
                *np.cos(K*np.arccos(np.clip(f[~inside],-1.,1.))))
        return out
    N = 2*K+1
    y = np.cos(np.pi*(np.arange(N)+0.5)/N)
    c = dct(value(y),type=2)/N
    c[0] = c[0]/2.
    return c,lambda u: float(value(np.array([x+u*ar]))[0])


class _Plan:
    """The filter of one target window: its radius r, the center x and half
    width ar of the filter window (rescaled energies), the degree, the
    states to resolve in it, and the spacing p of the orders of the
    evolution.

    The target is the window of radius rmin, or a wider one when that is
    cheaper: the degree of the filter falls as one over the width, so a few
    states, or a level on the shift, are cheaper inside a wider window"""
    def __init__(self,window,rmin,rmax,count,block):
        c,h = count.c,count.h
        goal = log_gain + 0.5*np.log(count.mhat.shape[0])
        best = None ; r = rmin
        while True:
            lo,hi = window(r)
            x = ((lo+hi)/2.-c)/h
            w = max((hi-lo)/2./h,1e-13)
            top = (1.+abs(x))**2
            found = False
            for u in coverages:
                ar = w/u
                if ar**2>=0.8*top: continue # nothing left to filter out
                # the gain is exp(K theta)/2 at the edge u of the target,
                # with theta the angle of the parabola there
                theta = np.arccosh(1.+2.*(1.-u**2)*ar**2/(top-ar**2))
                K = int(np.ceil(goal/theta))
                if K*np.arccosh(1.+2.*ar**2/(top-ar**2))>max_gain: continue
                d = count.needed(x,ar)
                t = _angles(x,ar)
                p = max(2,int(2.*np.pi/(t[1]-t[0])))
                D = over*d
                cost = ((block+probe_block)*2*K + D*p/2.
                        + dense_cost*D**2)
                if best is None or cost<best[0]:
                    best = (cost,r,x,u,ar,K,d,p) ; found = True
            if r>=rmax or (not found and r>8.*rmin): break
            r = min(1.4*r,rmax)
        self.whole = best is None # the window is most of the spectrum
        if self.whole: return
        self.cost,self.r,self.x,self.u,self.ar,self.K,self.d,self.p = best
        self.coef,value = filter_coefficients(self.x,self.ar,self.K)
        self.gain = value(self.u) # relative to one at the center


def _evolve(mhat,V,p,nm):
    """The vectors T_x(mhat) V for x = i p and i p+1, i below nm. With theta
    the arccos of the energy, T_x = cos(x theta): the pair of orders stands
    for the cosine and the sine of i p theta, complete over a window of
    angular width 2 pi/p"""
    n,b = V.shape
    B = np.empty((n,2*nm*b),dtype=V.dtype,order="F")
    data2 = np.asarray(2.*mhat.data,dtype=V.dtype)
    U0 = np.array(V,order="C") ; U1 = np.ascontiguousarray(mhat@U0)
    col = 0 ; last = (nm-1)*p+1
    for x in range(last+1): # U0 is T_x, U1 is T_x+1
        if x%p<2:
            B[:,col:col+b] = U0 ; col += b
        if x==last: break
        chebfilter.recur(mhat.indptr,mhat.indices,data2,U1,U0)
        U0,U1 = U1,U0
    _stats["products"] += b*(last+1)
    return B


def _hermitian(A): return (A+np.conjugate(A.T))/2.


def _outside(X,V):
    """V without its part along the orthonormal X, twice for rounding"""
    if X.shape[1]==0: return V
    for _ in range(2): V = V - X@np.conjugate(np.conjugate(V.T)@X).T
    return V


def _product(mhat,B,chunk=64):
    """mhat B, by chunks of columns"""
    out = np.empty_like(B)
    for i in range(0,B.shape[1],chunk):
        out[:,i:i+chunk] = mhat@B[:,i:i+chunk]
    _stats["products"] += B.shape[1]
    return out


def _rayleigh_ritz(mhat,B,lo,hi,X):
    """The Ritz pairs of mhat in the span of B with a value in [lo,hi],
    orthogonal to the locked X, their residuals, and an orthonormal basis of
    the span. The basis has more vectors than the window has states, so the
    QR of B is followed by a pivoted one of its small triangle, which tells
    the directions that are only rounding. Left in, they give Ritz values at
    any energy, and one that falls on a level mixes with it"""
    B = B/np.linalg.norm(B,axis=0)[None,:]
    if X.shape[1]>0: # rounding brings the locked states back into packets
        B = _outside(X,B) # that have little else
        B = B/np.linalg.norm(B,axis=0)[None,:]
    Q,R = dlg.qr(B,mode="economic",overwrite_a=True,check_finite=False)
    U,R,_ = dlg.qr(R,pivoting=True,check_finite=False)
    w = np.abs(np.diag(R))
    U = U[:,w>rank_cut*w[0]]
    T = np.conjugate(Q.T)@_product(mhat,Q)
    e,Y = lapack_eigh(_hermitian(np.conjugate(U.T)@T@U))
    Z = _outside(X,Q@(U@Y[:,(e>=lo)&(e<=hi)]))
    HZ = _product(mhat,Z)
    e = np.real(np.sum(np.conjugate(Z)*HZ,axis=0))
    return e,Z,np.linalg.norm(HZ-Z*e[None,:],axis=0),Q


def _polish(mhat,coef,Z,X):
    """The Ritz pairs of the vectors Z after one more pass of the filter,
    orthogonal to the converged X"""
    Z = chebfilter.apply_cpu(mhat,Z,coef)
    _stats["products"] += Z.shape[1]*(len(coef)-1)
    Z = _outside(X,Z/np.linalg.norm(Z,axis=0)[None,:])
    Z = _outside(X,dlg.qr(Z,mode="economic")[0])
    HZ = _product(mhat,Z)
    e,Y = lapack_eigh(_hermitian(np.conjugate(Z.T)@HZ))
    Z = Z@Y
    return e,Z,np.linalg.norm(HZ@Y-Z*e[None,:],axis=0)


def solve(m,k,sel,sigma):
    """The converged states of a window that holds the k wanted ones (and
    possibly more), with their energies in ascending order, as
    krylov._chebyshev returns them"""
    from . import krylov
    from .. import algebra
    name = krylov._name(sel)
    n = m.shape[0] ; scale = krylov._scale(m)
    a,b = chebfilter.interval(m)
    c = (a+b)/2. ; h = (b-a)/2.
    mhat = chebfilter.rescaled(m,a,b)
    out_dtype = mhat.dtype # the vectors keep the type of the matrix
    if np.iscomplexobj(mhat.data) and not np.any(mhat.data.imag):
        mhat = mhat.real # stored as complex, as at a symmetric k-point
    dtype = mhat.dtype
    rmax = krylov._cheb_rmax(name,sigma,a,b)
    if not rmax>0.:
        raise krylov.PartialDiagonalizationError("there are no states "+name
                +" the shift sigma="+str(sigma))
    if sel.shift:
        # a shift outside the interval of the spectrum orders the states as
        # the nearer end of the interval does. The window, its resolution
        # and its widening are measured from the shift, so from far outside
        # they saw nothing: the target was a sliver at the edge, with a
        # filter of very high degree (bug_audit_13.md, M1). partial_eigh
        # selects with the shift as given
        sigma = float(min(max(sigma,a),b))
        rmax = krylov._cheb_rmax(name,sigma,a,b)
    def dense():
        if n>algebra.maxsize:
            raise krylov.PartialDiagonalizationError("the "+str(k)+" states "
                    "asked for and the ones around them need a basis close "
                    "to the dimension "+str(n)+" of the matrix, above "
                    "algebra.maxsize="+str(algebra.maxsize)+" for a dense "
                    "diagonalization")
        _stats["dense"] += 1
        return krylov._dense(m,k,sel,sigma)
    kT = k+max(4,k//10) # the states of the target window
    if over*kT>=n/2.: return dense()
    count = _Count(mhat,c,h)
    window = lambda r: krylov._cheb_window(name,sigma,r,a,b)
    def radius(r0): # of the target window, from the count, at least r0
        if count(*window(rmax))<kT: return rmax
        r = krylov._bisect(lambda x: count(*window(x))>=kT,0.,rmax)
        return min(rmax,max(r,r0))
    while True:
        # the count sees no window narrower than its resolution. A window of
        # that width is taken instead when it holds few enough states, since
        # a wider one has a cheaper filter, and more moments otherwise
        sharp = 4.*np.pi/count.nmom # an angle
        x = (sigma-c)/h if sel.shift else 1.
        r0 = h*sharp/2.*max(np.sqrt(max(1.-x**2,0.)),sharp/2.)
        if count(*window(min(r0,rmax)))<=max(2*kT,few): break
        if not count.refine(): break
    r = radius(r0)
    dist = lambda e: krylov._cheb_distance(name,e,sigma,a,b)
    def margin(d): # of the check, see krylov._missing_state
        return (krylov.check_tol*d+1e-10*scale if sel.shift
                else krylov.check_tol*scale)
    tol = krylov.cheb_tol*scale ; ghost = krylov.cheb_ghost*scale
    rng = np.random.RandomState(seed)
    def packets(cols): # random vectors through the filter
        V = rng.randn(n,cols)
        if dtype==np.complex128: V = V+1j*rng.randn(n,cols)
        _stats["products"] += cols*(len(plan.coef)-1)
        return chebfilter.apply_cpu(mhat,V,plan.coef)
    X = np.zeros((n,0),dtype=dtype) ; eX = np.zeros(0) # the locked states
    plan = None ; block = None ; more = 1. ; V = None
    for nround in range(maxround):
        _stats["rounds"] += 1
        if plan is None:
            _stats["windows"] += 1
            plan = _Plan(window,r,rmax,count,8 if block is None else block)
            V = None
            if plan.whole: return dense()
            r = plan.r
        if block is None: # the filter a quarter of the evolution
            nev = over*plan.d*plan.p/2.
            block = int(np.clip(nev/4./(len(plan.coef)-1),minblock,maxblock))
        lo = plan.x-plan.ar ; hi = plan.x+plan.ar # the filter window
        nin = np.sum(np.abs((eX-c)/h-plan.x)<=plan.ar)
        miss = max(plan.d-nin,0.1*plan.d,block)
        nm = max(2,int(np.ceil(more*over*miss/(2*block))))
        if 2*nm*block+X.shape[1]>=n/2.: return dense()
        _stats["basis"] = max(_stats["basis"],2*nm*block)
        Vn = packets(block if V is None else block-V.shape[1])
        V = _outside(X,Vn if V is None else np.hstack([V,Vn]))
        B = _evolve(mhat,V,plan.p,nm)
        es,Z,res,Q = _rayleigh_ritz(mhat,B,lo,hi,X) ; del B
        t1,t2 = window(r)
        for _ in range(maxpolish):
            # the pairs of the target just above the tolerance: their error
            # is a leak from outside the window, which one more pass of the
            # filter removes. A new round for one of them costs as much as
            # the first
            e = es*h+c
            near = (e>=t1)&(e<=t2)&(res*h>tol)&(res*h<=ghost)
            if not np.any(near): break
            good = res*h<=tol
            es[near],Z[:,near],res[near] = _polish(mhat,plan.coef,Z[:,near],
                    np.hstack([X,Z[:,good]]))
            _stats["polished"] += int(np.sum(near))
        es = es*h+c ; res = res*h
        conv = res<=tol
        eA = np.concatenate([eX,es[conv]]) # locked and converged
        d = dist(eA) ; d = np.sort(d[d>=0.])
        dk = d[k-1] if len(d)>=k else np.inf
        # the check: what is left of fresh packets outside the locked states
        # and the basis of this round. The pairs of the target that did not
        # converge are taken out of the basis, so that they are left too
        target = (es>=t1)&(es<=t2)
        bad = Z[:,target&~conv]
        V = packets(probe_block)
        rest = _outside(X,V)
        part = bad@(np.conjugate(bad.T)@rest)
        rest = _outside(Q,rest) + part
        left = float(np.max(np.linalg.norm(rest,axis=0)))
        if _trace is not None: # for the measurements of the record
            _trace(dict(block=block,nm=nm,es=es,res=res/scale,locked=len(eA),
                    plan=plan,left=left,r=r,dk=dk))
        del Q,bad
        if left<=probe_tol*plan.gain:
            if dk+margin(dk)<=r or r>=rmax:
                if len(d)<k:
                    raise krylov.PartialDiagonalizationError("there are only "
                            +str(len(d))+" states "+name+" the shift sigma="
                            +str(sigma)+", "+str(k)+" were asked for")
                order = np.argsort(eA,kind="stable")
                X = np.hstack([X,Z[:,conv]])[:,order]
                return eA[order],X.astype(out_dtype,copy=False)
            # every state of the window, but too few: widen it
            r = min(rmax,max(1.2*r,1.1*dk if np.isfinite(dk) else 1.5*r))
            plan = None
        else: # a block holds at most as many copies of a level as vectors
            t1,t2 = window(r) ; nt = np.sum((eA>=t1)&(eA<=t2))
            if nt<0.5*count(t1,t2): more = 2.*more # too few orders
            block = 2*block
        lock = res<=lock_tol*tol
        X = np.hstack([X,Z[:,lock]]) ; eX = np.concatenate([eX,es[lock]])
        del Z
    raise krylov.PartialDiagonalizationError("the dual Chebyshev solver "
            "still found missing states after "+str(maxround)+" rounds")
