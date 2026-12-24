"""Partial diagonalization of a Hermitian matrix: the k eigenpairs nearest
to a shift, just below or just above it, or at an edge of the spectrum.

Every partial diagonalization of a Hermitian matrix in pyqula goes through
partial_eigh, so that the settings and the check below hold everywhere.

Why the settings. ARPACK starts from one vector, and a Krylov space grown
from one vector holds each distinct eigenvalue once in exact arithmetic:
the other copies of a degenerate level come only through rounding, and a
loose tolerance stops the solver before they do. At the tolerances pyqula
used (1e-5 and 1e-8) it returned the wrong set of levels on spinful
supercells at symmetric k-points in every start vector tried, levels further
from the shift in the place of the missing copies, with no error.
ARPACK at its machine precision (tol=0) with a Krylov space of 4k vectors
(and at least 20) was right in every case measured (future_development/krylov_eigensolver.md,
measurement 1), so those settings are fixed here and a caller's own
tolerance is not passed down.

Why the check. Those settings are not a guarantee: at tol=0 with the
default size of the Krylov space ARPACK still missed copies of a 30-fold
level in 5 of 20 runs. After ARPACK returns, a few steps of a block Krylov
iteration on the operator restricted to the space orthogonal to the states
found look for a state that should have been returned. A random block
overlaps a missed copy with probability one; a block of 4 vectors, not 1,
since one vector let a case through. If a state is missing the solve is
repeated for 2k states and the k wanted ones kept, and checked again.

ARPACK's own names (LM, SA, LA) refer to 1/(e-sigma) when there is a
shift, not to the energy e, so the selections here are named in words of
the spectrum of the matrix instead."""

import warnings

import numpy as np
import scipy.linalg as dlg
from .lapackeigh import lapack_eigh
import scipy.sparse.linalg as slg
from scipy.sparse import csc_matrix, identity

from .. import keywords


class PartialDiagonalizationError(RuntimeError):
    """A partial diagonalization that could not return the states asked
    for: a shift that stays on a level, or states still missing after the
    second solve"""


# the completeness check, on by default; set_check(False) leaves the safe
# ARPACK settings alone. It costs 32 to 49 solves where no
# state is missing, against 57 to 291 solves of ARPACK itself
check_enabled = True
# relative tolerance of the check: a state outside is a missed one when it
# is nearer (in the order of the selection) than the k-th state returned by
# more than this, relative to the distance of that state to the shift
check_tol = 1e-6
check_block = 4 # vectors in the random block of the check
check_maxrestart = 200
# end the check as soon as the leading Ritz value outside, plus its
# residual, is behind the k-th state returned, rather than converging it:
# the same 360 of 360 wrong results flagged and no right one, at 32 to 49 solves
# instead of 32 to 192 (krylov_eigensolver.md, stage 1)
check_early_end = True
arpack_maxiter = 10000 # at least, ARPACK's own default is 10n
# the fewest vectors of the Krylov space of ARPACK, scipy's own floor (its
# choose_ncv is max(2k+1,20)). With 4k alone a single state got a space of
# 4 vectors, and on a level split into six copies 3e-8 apart (the honeycomb
# 3x3 supercell 1e-9 away from Gamma) ARPACK did not converge in 10000
# iterations; with 6 vectors or more it took 20 to 30 solves
arpack_minncv = 20
# restarts of ARPACK before the request is doubled, and the most doublings.
# k that cuts a level split into close copies (a k-point 1e-9 away from a
# point of symmetry) leaves ARPACK at its machine precision without
# convergence, or converging after thousands of restarts, whatever the size
# of its Krylov space; with the whole group of copies inside the request it
# converges in tens. With a shift a healthy solve took 1 to 4 restarts, and
# the slowest that converged with k alone about 80. At an edge, with no
# shift, the restarts grow with n: 16 to 65 at n=1800 and 3200, 150 to 270
# at n=20000, where one solve passed 300 and was enlarged twice, and gave
# the same states in 27 s instead of 80
arpack_budget = 300
arpack_doublings = 3
# a real matrix goes to ARPACK and the block solver as a complex one, and
# its vectors come back real (_real_vectors). scipy hands a real matrix to
# the real symmetric driver of ARPACK, which with a level of 4 or more
# copies on the shift, or 1e-14 to 2e-12 of |m| from it, raised (vectors
# that span no invariant subspace) or returned levels off by up to 5e-5;
# the complex driver, the one every Hamiltonian of pyqula goes to, did not.
# It costs 1.0 to 2.5 times the time of the real driver
real_as_complex = True


def _ncv(n,k):
    """The size of the Krylov space of ARPACK for k states of a matrix of
    dimension n: 4k, and at least arpack_minncv (eigs needs k+1<ncv<=n)"""
    return min(n,max(4*k,2*k+1,arpack_minncv))


def set_check(value=True):
    """Switch the completeness check of partial_eigh on or off"""
    global check_enabled
    check_enabled = bool(value)


class Selection:
    """Which k states: the ARPACK name, whether a shift is needed, and the
    order of the states as a key in energies, larger is wanted first.

    Every key is a monotonic function of ARPACK's order on 1/(e-sigma) (or
    on e with no shift), so that a Ritz value can be compared with a level
    through it."""
    def __init__(self,arpack,shift,key,doc):
        self.arpack = arpack
        self.shift = shift
        self.key = key
        self.doc = doc


def _key_nearest(e,sigma,span): return -np.abs(e-sigma)
def _key_below(e,sigma,span): # just below first, then the farthest above
    d = e-sigma
    return np.where(d<0.,d,d-2.*span)
def _key_above(e,sigma,span): # just above first, then the farthest below
    d = sigma-e
    return np.where(d<0.,d,d-2.*span)
def _key_lowest(e,sigma,span): return -e
def _key_highest(e,sigma,span): return e


selections = {
    "nearest":Selection("LM",True,_key_nearest,
        "the states nearest to the shift, on both sides"),
    "below":Selection("SA",True,_key_below,
        "the states just below the shift"),
    "above":Selection("LA",True,_key_above,
        "the states just above the shift"),
    "lowest":Selection("SA",False,_key_lowest,
        "the lowest states of the spectrum"),
    "highest":Selection("LA",False,_key_highest,
        "the highest states of the spectrum"),
        }


def get_selection_names(): return list(selections)


def _dense(m,k,sel,sigma,v0=None):
    """Every state from the dense diagonalization, then the k wanted"""
    from .. import algebra
    es,vs = lapack_eigh(algebra.todense(m))
    return es,vs


def _arpack(m,k,sel,sigma,v0=None,lu=None,maxiter=None,level=None):
    """ARPACK at its machine precision with a Krylov space of 4k vectors;
    in shift-invert mode it gets the solve with the factorization lu,
    outside the states on the shift, the columns of level.
    maxiter is the number of restarts, by default the larger of
    arpack_maxiter and 10n"""
    from .. import algebra
    n = m.shape[0]
    ncv = _ncv(n,k)
    if maxiter is None: maxiter = max(arpack_maxiter,10*n)
    kw = dict(k=k,which=sel.arpack,tol=0,ncv=ncv,v0=v0,maxiter=maxiter)
    if sel.shift: # the solve with our own factorization
        kw["sigma"] = lu.sigma
        kw["OPinv"] = slg.LinearOperator((n,n),dtype=lu.dtype,
                matvec=_outside_level(lu,level))
    return algebra.arpack_eigh(m,**kw)


# the shift of every factorization is moved by this much, relative to |m|,
# toward the side wanted (see _Factorization)
shift_move = 1e-12
# a level nearer than this to the moved shift, relative to |m|, is on it up
# to rounding, and the shift is moved once more, to twice shift_move
shift_round = 1e-13


def _shift_moves():
    """The moves of the shift tried in turn, relative to |m|"""
    return (shift_move,2.*shift_move,1e-9)


def _moved_by_levels(es,sigma,sel,scale):
    """The shift moved as _Factorization moves it, from known levels es:
    the first move of _shift_moves with no level within shift_round of |m|
    of it, or the last one. The dense path and the Chebyshev filter select
    with it, so that every solver selects alike"""
    for move in _shift_moves():
        s = sigma + _direction(sel)*move*scale
        if len(es)==0 or np.min(np.abs(es-s))>shift_round*scale: break
    return s


def _nearest_level(lu,n):
    """The distance from the shift of the factorization lu to the nearest
    level of m, from three steps of inverse iteration on a seeded random
    vector: the growth of the norm is the 1/|e-sigma| of the nearest level,
    and a random vector has a component on it"""
    v = np.random.RandomState(0).randn(n)
    if np.issubdtype(lu.dtype,np.complexfloating):
        v = v+1j*np.random.RandomState(1).randn(n)
    v = v/np.linalg.norm(v)
    for step in range(3):
        w = lu.solve(v)
        growth = np.linalg.norm(w)
        if not np.isfinite(growth): return 0.
        v = w/growth
    return 1./growth


class _Factorization:
    """The LU of m-sigma', with the shift sigma' moved from sigma by
    shift_move of |m|: up (direction=1) for "nearest" and "below" (a level
    at the Fermi energy is an occupied one), down (-1) for "above". A level
    on the shift is then on the side wanted and the one nearest to it, as
    it was.

    The move is always made, not only on a zero pivot: a level on the shift
    up to rounding, 1e-15 of |m| away, gives no zero pivot and sits at 1e15
    in the inverse, and there ARPACK failed in 152 of 324 runs on random
    matrices with levels of up to 30 copies, and in 16 more returned the
    level split by the sign of its rounding. Moved, the level sits at 1e12
    and every run passed (krylov_eigensolver.md, stage 2).

    A level can also sit on the moved shift up to rounding, within
    shift_round of |m|: then the shift is moved to twice shift_move, so that
    the level is on the side wanted, 1e-12 of |m| from the shift. On the
    honeycomb 3x3 metal with a level placed 1e-15 of |m| from the moved
    shift, "below" raised for a state that is not there and "above" once
    returned a wrong set with no error. If SuperLU finds a zero pivot at
    both, the shift is moved by 1e-9 of |m|."""
    def __init__(self,m,sigma,scale,direction=1):
        n = m.shape[0]
        self.dtype = np.result_type(m.dtype,np.asarray(sigma).dtype,float)
        one = identity(n,dtype=self.dtype,format="csc")
        moves = _shift_moves()
        for move in moves:
            s = sigma + direction*move*scale
            try:
                self.lu = slg.splu(csc_matrix(m-s*one,dtype=self.dtype))
            except RuntimeError: continue # exactly singular
            self.sigma = s
            self.nearest = _nearest_level(self,n) # the nearest level
            if move!=moves[-1] and self.nearest<shift_round*scale: continue
            return
        raise PartialDiagonalizationError("the factorization of H-sigma is "
                "singular at the shift sigma="+str(sigma)+" and within "
                +str(1e-9*scale)+" of it")
    def solve(self,x):
        return self.lu.solve(np.asarray(x,dtype=self.dtype))


def _direction(sel):
    """The side the shift is moved to, see _Factorization"""
    return -1 if _name(sel)=="above" else 1


def _factorization(m,sel,sigma,scale):
    """The factorization for the selection sel, see _Factorization"""
    return _Factorization(m,sigma,scale,direction=_direction(sel))


def _scale(m):
    """The largest absolute row sum, a bound on the norm of m"""
    return max(1e-300,float(np.max(np.abs(csc_matrix(m)).sum(axis=1))))


def _along(Q,W):
    """Q Q^dagger W, conjugating the narrow W rather than copying Q"""
    return Q@np.conjugate(np.conjugate(W.T)@Q).T


def _orthogonalize(W,bases,drop=1e-10):
    """Orthonormal columns spanning W outside the given orthonormal bases,
    dropping the dependent ones, with two passes of Gram-Schmidt"""
    for _ in range(2):
        for Q in bases:
            if Q.shape[1]>0: W = W - _along(Q,W)
    if W.shape[1]==0: return W
    q,r,_ = dlg.qr(W,mode="economic",pivoting=True)
    d = np.abs(np.diag(r))
    q = q[:,d>drop*max(d.max(),1e-300)]
    for Q in bases:
        if Q.shape[1]>0: q = q - _along(Q,q)
    return dlg.qr(q,mode="economic")[0] if q.shape[1]>0 else q


def _leading_outside(op,L,n,dtype,score,stop,small,seed,bounded=None,
        block=None,maxrestart=None,vectors=False):
    """The leading Ritz value, in the order score, of the Hermitian op on
    the space orthogonal to the orthonormal columns of L, from a thick-restart
    block Lanczos with a random block. Returns (theta, napply, status), with
    status "found" as soon as stop(theta) holds, "converged" when
    small(residual,theta) holds for the leading pair, "unconverged" after
    check_maxrestart restarts, "empty" when L spans the whole space, and
    "bounded" when bounded(residual,theta) holds for the leading pair.

    A Ritz value lies inside the spectrum of op on that space, so a leading
    Ritz value that passes stop proves that some state outside L passes it,
    converged or not.

    block and maxrestart default to check_block and check_maxrestart. With
    vectors=True a fourth value is returned, the leading Ritz vectors (as
    many as the block), for a caller that adds them to its own basis."""
    if block is None: block = check_block
    if maxrestart is None: maxrestart = check_maxrestart
    nout = n-L.shape[1]
    def out(th,napply,status,X=None):
        if not vectors: return th,napply,status
        if X is None: X = np.zeros((n,0),dtype=dtype)
        return th,napply,status,X[:,:block]
    if nout<=0: return out(None,0,"empty")
    block = min(block,nout)
    ncv = min(nout,8*block)
    rng = np.random.RandomState(seed)
    def rand(b):
        x = rng.randn(n,b)
        if np.issubdtype(dtype,np.complexfloating): x = x+1j*rng.randn(n,b)
        return x
    def apply(V): # op restricted to the space outside L
        W = op(V)
        return W - _along(L,W) if L.shape[1]>0 else W
    Q = np.zeros((n,0),dtype=dtype) ; AQ = np.zeros((n,0),dtype=dtype)
    V = _orthogonalize(rand(block),[L])
    napply = 0
    for it in range(maxrestart):
        while V.shape[1]>0 and Q.shape[1]+V.shape[1]<=ncv: # expand
            AV = apply(V) ; napply += V.shape[1]
            Q = np.hstack([Q,V]) ; AQ = np.hstack([AQ,AV])
            V = _orthogonalize(AV,[L,Q])
        T = np.conjugate(np.conjugate(AQ.T)@Q).T # Q^dagger AQ, no copy of Q
        th,S = lapack_eigh((T+np.conjugate(T.T))/2.)
        order = np.argsort(-score(th),kind="stable")
        th = th[order] ; S = S[:,order]
        X = Q@S
        if stop(th[0]): return out(th[0],napply,"found",X)
        AX = AQ@S
        R = AX - X*th[None,:]
        res = np.linalg.norm(R,axis=0)
        if small(res[0],th[0]): return out(th[0],napply,"converged",X)
        if bounded is not None and bounded(res[0],th[0]):
            return out(th[0],napply,"bounded",X)
        if V.shape[1]==0 and Q.shape[1]>=nout: # the whole space, exact
            return out(th[0],napply,"converged",X)
        # thick restart: keep the leading Ritz vectors, and expand with the
        # residuals of the leading pairs that have not converged
        nkeep = max(1,ncv//2)
        Q = X[:,:nkeep] ; AQ = AX[:,:nkeep]
        lead = [i for i in range(len(th)) if not small(res[i],th[0])][:block]
        V = _orthogonalize(R[:,lead],[L,Q])
        if V.shape[1]==0: V = _orthogonalize(rand(block),[L,Q])
        if V.shape[1]==0: return out(th[0],napply,"converged",X) # nothing left
    return out(th[0],napply,"unconverged",X)


# a level nearer than this to the shift of the factorization, relative to
# |m|, is on the shift
level_width = 1e-6
level_tie = 1e-13 # copies of one level, up to rounding
level_block = 8 # vectors per round of _level_on_shift, and at most
level_maxblock = 64
level_steps = 3 # solves of each round


def _level_on_shift(m,lu,k,sel,scale,cut,seed=0):
    """The energies and the orthonormal states, as columns, of m on the
    shift of the factorization lu, within level_width of |m| of it.

    The solve multiplies a state on the shift by up to 1e12 over the norm
    of m, so its rounding, 1e-16 of the image, leaves 1e-4 of the level in
    every other vector. A Krylov space that holds the level and the states
    around it gives those with a residual of 1e-4 of |m|. The level alone is
    easy for the same reason: a random block solved a few times is in it to
    rounding. Each round adds the states that one block gives outside those
    found so far, with a Rayleigh-Ritz in all of them, which separates the
    copies of a split level, until a round finds none. The solvers then look
    for the rest outside the level (_outside_level), where the solve is well
    conditioned.

    When the level alone holds the k states wanted, ARPACK finds them with
    no help, at the cost of a few of them and not of the whole level, and
    with cut=False no states are returned. The block solver can stall there,
    also on a level split by 1e-8 of |m|, and takes them from here
    (cut=True): k copies of one level, or all the states on the shift"""
    n = m.shape[0]
    L = np.zeros((n,0),dtype=np.result_type(lu.dtype,m.dtype))
    E = np.zeros(0) ; res = np.zeros(0)
    if not lu.nearest<level_width*scale: return E,L
    rng = np.random.RandomState(seed)
    block = level_block
    while L.shape[1]<n:
        V = rng.randn(n,min(block,n-L.shape[1]))
        if np.issubdtype(L.dtype,np.complexfloating):
            V = V+1j*rng.randn(*V.shape)
        for step in range(level_steps):
            V = _orthogonalize(lu.solve(_orthogonalize(V,[L])),[L])
            _stats["level_applies"] += V.shape[1]
        es,X,rs = _rayleigh_ritz(m,np.hstack([L,V]))
        on = (np.abs(es-lu.sigma)<level_width*scale)&(rs<level_width*scale)
        if np.sum(on)<=L.shape[1]: break
        E,L,res = es[on],X[:,on],rs[on]
        side = _wanted_side(E,sel,lu.sigma)
        if not cut and np.sum(side)>=k: return E[:0],L[:,:0]
        d = np.sort(np.abs(E-lu.sigma)[side&(res<block_tol*scale)])
        if len(d)>=k and d[k-1]-d[0]<=level_tie*scale: break
        block = min(2*block,level_maxblock)
    keep = res<block_tol*scale
    return E[keep],L[:,keep]


def _wanted_side(es,sel,sigma):
    """Which of the energies es are on the side the selection asks for"""
    if _name(sel)=="below": return es<=sigma
    if _name(sel)=="above": return es>=sigma
    return np.ones(len(es),dtype=bool)


def _outside_level(lu,L):
    """The solve of the factorization lu restricted to the space orthogonal
    to the columns of L, the states on the shift"""
    if L.shape[1]==0: return lu.solve
    def solve(x):
        x = np.asarray(x) ; V = x.reshape(len(x),-1)
        V = lu.solve(V - _along(L,V))
        for _ in range(2): V = V - _along(L,V) # the image is 1e12 times larger
        return V.reshape(x.shape)
    return solve


def _rayleigh_ritz(m,Q):
    """The energies, vectors and residuals |m v - e v| of m in the space of
    the orthonormal columns of Q, in ascending order of energy"""
    MQ = m@Q
    H = np.conjugate(np.conjugate(MQ.T)@Q).T
    es,S = lapack_eigh((H+np.conjugate(H.T))/2.)
    vs = Q@S
    return es,vs,np.linalg.norm(MQ@S-vs*es[None,:],axis=0)


# the states just across the shift that the check of a one-sided selection
# takes out first (see _near_across): those whose 1/(e-sigma) is more than
# across_ratio times that of the k-th state, which makes the rounding of the
# solve along them, eps times their 1/(e-sigma), a thousandth of the margin
across_ratio = 1e-3*check_tol/np.finfo(float).eps
across_block = 2 # vectors of the random block of one round
across_steps = 4 # block steps of one round
across_rounds = 8
across_residual = 1e-3 # relative residual of a state taken out


def _near_across(op,L,n,dtype,unwanted,big,seed):
    """Orthonormal columns, orthogonal to the orthonormal L, spanning the
    states that op (the shift-invert solve) maps to theta=1/(e-sigma) with
    unwanted(theta) and |theta|>big: the states on the side of the shift that
    is not asked for, and so close to it that the rounding of the solve
    along them is not small against the margin of the check. Each round is
    a few block steps from a random block outside L and the states taken
    out so far, and the rounds stop at the first that takes out none.
    Returns the columns and the number of solves"""
    rng = np.random.RandomState(seed)
    U = np.zeros((n,0),dtype=dtype)
    napply = 0
    for _ in range(across_rounds):
        B = np.hstack([L,U])
        nout = n-B.shape[1]
        if nout<=0: break
        x = rng.randn(n,min(across_block,nout))
        if np.issubdtype(dtype,np.complexfloating):
            x = x+1j*rng.randn(*x.shape)
        V = _orthogonalize(x,[B])
        Q = np.zeros((n,0),dtype=dtype) ; AQ = np.zeros((n,0),dtype=dtype)
        for step in range(across_steps):
            if V.shape[1]==0: break
            AV = op(V) ; napply += V.shape[1]
            AV = AV - _along(B,AV)
            Q = np.hstack([Q,V]) ; AQ = np.hstack([AQ,AV])
            V = _orthogonalize(AV,[B,Q])
        if Q.shape[1]==0: break
        T = np.conjugate(np.conjugate(AQ.T)@Q).T # Q^dagger AQ
        th,S = lapack_eigh((T+np.conjugate(T.T))/2.)
        X = Q@S
        res = np.linalg.norm(AQ@S-X*th[None,:],axis=0)
        out = (np.abs(th)>big)&unwanted(th)&(res<=across_residual*np.abs(th))
        if not np.any(out): break
        U = np.hstack([U,_orthogonalize(X[:,out],[L,U])])
    return U,napply


def _missing_state(m,es,vs,k,sel,sigma,lu,scale,seed):
    """The energy of a state outside vs that is wanted before the k-th
    state of es, or None if the check finds none"""
    span = 2.*scale # more than the width of the spectrum
    key = lambda e: sel.key(e,sigma,span)
    ek = es[np.argsort(-key(es),kind="stable")[k-1]] # the k-th wanted
    if sel.shift:
        # op is (m-sigma')^-1, its eigenvalues theta are 1/(e-sigma')
        s = lu.sigma
        op = lambda V: lu.solve(V)
        energy = lambda th: s+1./th if th!=0. else np.nan # nan: no stop
        score = {"nearest":np.abs,"below":lambda t: -t,
                "above":lambda t: t}[_name(sel)]
        # a margin relative to the distance of the k-th state to the shift,
        # with a floor for a level on the shift, whose copies all tie
        margin = check_tol*np.abs(ek-sigma) + 1e-10*scale
        # converged when the energy 1/theta is known to the margin: a Ritz
        # value theta with residual r is within r of an eigenvalue, so its
        # energy is within r/(|theta|(|theta|-r)) of a level. In theta the
        # copies of a level on the shift (theta of 1e15) never settle, in
        # energy they are known to rounding
        small = lambda r,th: (r<np.abs(th) and
                r/(np.abs(th)*(np.abs(th)-r))<=margin)
    else:
        op = lambda V: m@V
        energy = lambda th: th
        score = np.negative if _name(sel)=="lowest" else (lambda t: t)
        margin = check_tol*scale
        small = lambda r,th: r<=margin
    stop = lambda th: key(np.array([energy(th)]))[0] > key(np.array([ek]))[0]+margin
    if not sel.shift: thk = ek
    elif ek!=lu.sigma: thk = 1./(ek-lu.sigma)
    else: thk = np.inf # a level on the shift: no early end
    bounded = None
    if check_early_end: # the leading Ritz value, plus its residual, is
        # already behind the k-th state returned
        bounded = lambda r,th: score(th)+r < score(thk)-check_tol*np.abs(thk)
    if sel.shift and _name(sel)!="nearest" and np.isfinite(thk):
        # a state just across the shift, on the side not asked for, is not
        # among vs, and its theta (5e9 for a state 2e-10 below the shift of
        # "above") gives the solve a rounding of eps times that along it,
        # the size of the margin. The check then did not converge in its
        # 200 restarts and warned (1e-13 to 3e-10 of the shift, on the
        # honeycomb 3x3 metal), so it runs outside those states too. They
        # are not wanted, so taking them out cannot hide a missed one
        unwanted = (lambda t: t<0.) if _name(sel)=="above" else (lambda t: t>0.)
        U,nacross = _near_across(op,vs,m.shape[0],vs.dtype,unwanted,
                across_ratio*np.abs(thk),seed)
        _stats["check_applies"] += nacross
        if U.shape[1]>0: vs = np.hstack([vs,U])
    th,napply,status = _leading_outside(op,vs,m.shape[0],vs.dtype,score,stop,
            small,seed,bounded=bounded)
    _stats["check_applies"] += napply
    if status=="unconverged":
        warnings.warn("the completeness check of a partial diagonalization "
                "did not converge in "+str(check_maxrestart)+" restarts; "
                "the states are returned unchecked")
        return None
    if status in ("found","converged") and stop(th): return energy(th)
    return None


def _name(sel):
    for (name,s) in selections.items():
        if s is sel: return name


# counters for the measurements of the record, not used by the code
_stats = {"check_applies":0,"resolves":0,"enlarged":0,"block_applies":0,
        "level_applies":0,
        "block_probes_found":0,"block_residual":0.}


def _select(es,vs,k,sel,sigma,scale):
    """The k wanted states, in ascending order of energy"""
    keep = np.argsort(-sel.key(es,sigma,2.*scale),kind="stable")[:k]
    keep = np.sort(keep) # es is ascending, so this keeps the order
    return es[keep],vs[:,keep]


# the block solver (solver="block"): a thick-restart block Lanczos with
# locking, after Shimizu et al., arXiv:1902.02064, and the probe of the
# completeness check at the end
block_size = 2 # vectors per block
block_tol = 1e-10 # residual |m x - e x| of a locked pair, relative to |m|
block_maxrestart = 2000
block_maxprobe = 50
block_seed = 0 # of the random start block and the vectors added later
# residual |m v - e v| of a returned state, relative to |m|, above which the
# block solver raises: the values that are not levels had 7e-2 and more
block_reject = 1e-3


def _orth2(W,bases,drop=1e-10):
    """_orthogonalize, with the third pass of Gram-Schmidt only when it is
    needed: the QR divides by the norms left after the projection, so a
    column that lost most of its norm in it (a converging Krylov space)
    comes out with the rounding of the projection amplified, and the basis
    stops being orthonormal (a spurious Ritz value then stalls the solver)"""
    if W.shape[1]==0: return W
    w0 = np.max(np.linalg.norm(W,axis=0))
    for _ in range(2):
        for Q in bases:
            if Q.shape[1]>0: W = W - _along(Q,W)
    q,r,_ = dlg.qr(W,mode="economic",pivoting=True)
    d = np.abs(np.diag(r))
    keep = d>drop*max(d.max(),1e-300)
    q = q[:,keep]
    if q.shape[1]>0 and np.min(d[keep])<1e-2*w0: # once more
        for Q in bases:
            if Q.shape[1]>0: q = q - _along(Q,q)
        q = dlg.qr(q,mode="economic")[0]
    return q


def _block_operator(m,sel,lu,scale):
    """The Hermitian operator of the block solver, the energy of a Ritz
    value theta, the order on theta (larger is wanted first) and the
    residual |m x - e x| of a Ritz vector x, on which a pair is locked.

    The residual is that of m and not of op: with the shift on a level the
    computed solve is not Hermitian to rounding inside the level (its
    eigenvalues are 1e11 and more), a Ritz pair of op never reaches a small
    relative residual there, and every vector of the level is an eigenvector
    of m all the same"""
    if sel.shift: # op is (m-sigma')^-1, theta is 1/(e-sigma')
        s = lu.sigma
        op = lu.solve
        def energy(th):
            th = np.asarray(th,dtype=float)
            with np.errstate(divide="ignore"):
                return np.where(th!=0.,s+1./np.where(th!=0.,th,1.),np.nan)
        score = {"nearest":np.abs,"below":np.negative,
                "above":lambda t: t}[_name(sel)]
        def residual(X,AX,th):
            MX = m@X
            e = np.real(np.sum(np.conjugate(X)*MX,axis=0))
            return np.linalg.norm(MX-X*e[None,:],axis=0)
    else:
        op = lambda V: m@V
        energy = lambda th: np.asarray(th,dtype=float)
        score = np.negative if _name(sel)=="lowest" else (lambda t: t)
        residual = lambda X,AX,th: np.linalg.norm(AX-X*th[None,:],axis=0)
    return op,energy,score,residual


def _block_lock(op,L,n,dtype,score,residual,tol,target,rng,v0=None):
    """Thick-restart block Lanczos on op restricted to the space orthogonal
    to the orthonormal columns of L, until target more pairs are locked,
    in order from the top of score. Returns the locked vectors, their Ritz
    values and the number of applications of op.

    The basis Q and its image AQ = op(Q) are kept, so that the projected
    matrix is Q^dagger AQ and the residuals AQ s - theta Q s are true
    residuals. At a restart the leading Ritz vectors are kept and the next
    block is made of the residuals of the leading pairs that have not
    converged; in a Krylov space these span the Lanczos block."""
    b = block_size
    nout = n-L.shape[1]
    if nout<=0: return np.zeros((n,0),dtype=dtype),np.zeros(0),0
    a0 = min(target,nout)
    ncv = min(nout,max(4*a0,a0+4*b)) # the room of the basis
    Q = np.zeros((n,ncv),dtype=dtype,order="F")
    AQ = np.zeros((n,ncv),dtype=dtype,order="F")
    T = np.zeros((ncv,ncv),dtype=dtype) # Q^dagger AQ
    def rand(c):
        x = rng.randn(n,c)
        if np.issubdtype(dtype,np.complexfloating): x = x+1j*rng.randn(n,c)
        return x
    def deflate(W): return W - _along(L,W) if L.shape[1]>0 else W
    start = rand(b)
    if v0 is not None: start[:,0] = v0
    V = _orthogonalize(start,[L])
    nq = 0 ; napply = 0
    X_locked = [] ; th_locked = []
    for it in range(block_maxrestart):
        nout = n-L.shape[1] # the complement shrinks with each lock
        room = min(ncv,nout)
        while V.shape[1]>0 and nq<room: # expand the basis
            V = V[:,:room-nq] ; c = V.shape[1]
            AV = deflate(op(V)) ; napply += c
            Q[:,nq:nq+c] = V ; AQ[:,nq:nq+c] = AV
            # both blocks of Q^dagger AQ, not one from the other: with the
            # shift on a level the computed solve is not Hermitian, by 1e-5
            # relative to its eigenvalues of 1e11, and only the average of
            # the two blocks gives clean Ritz vectors
            T[:nq+c,nq:nq+c] = np.conjugate(np.conjugate(AV.T)@Q[:,:nq+c]).T
            T[nq:nq+c,:nq] = np.conjugate(V.T)@AQ[:,:nq]
            nq += c
            V = _orth2(AV,[L,Q[:,:nq]])
        # an invariant space, or the whole complement: with a basis as
        # large as the complement, _orth2 returns columns of rounding noise
        exact = V.shape[1]==0 or nq>=nout
        th,S = lapack_eigh((T[:nq,:nq]+np.conjugate(T[:nq,:nq].T))/2.)
        order = np.argsort(-score(th),kind="stable")
        th = th[order] ; S = S[:,order]
        a = target-len(th_locked) # pairs still wanted
        nkeep = min(nq,max(a+b,ncv//2))
        X = Q[:,:nq]@S[:,:nkeep] ; AX = AQ[:,:nq]@S[:,:nkeep]
        lead = min(nkeep,a+b)
        R = AX[:,:lead] - X[:,:lead]*th[None,:lead]
        res = residual(X[:,:lead],AX[:,:lead],th[:lead])
        nlock = 0 # lock in order from the top
        while nlock<lead and (exact or res[nlock]<=tol): nlock += 1
        if exact: nlock = min(nq,max(nlock,a)) # every pair is exact
        if nlock>0:
            X_locked.append(X[:,:nlock]) ; th_locked += list(th[:nlock])
            Xl = X[:,:nlock]
            X = X[:,nlock:] ; AX = AX[:,nlock:] ; R = R[:,nlock:]
            L = np.hstack([L,Xl])
            # AX is a combination of the columns of AQ, so it carries a
            # rounding error of eps times the largest Ritz value; when the
            # pairs locked are much larger than the rest (a level on the
            # shift, 1e11 and more), apply op to the kept vectors again
            big = np.max(np.abs(th[:nlock]))
            if (X.shape[1]>0 and not exact and
                    1e-16*big>1e-2*block_tol*np.abs(th[nlock])):
                AX = deflate(op(X)) ; napply += X.shape[1]
                R = AX[:,:R.shape[1]] - X[:,:R.shape[1]]*th[None,nlock:nlock+R.shape[1]]
            else: AX = AX - _along(Xl,AX) # op outside the new locks
        if len(th_locked)>=target or L.shape[1]>=n: break
        if exact and nlock==0: break # nothing left in this space
        # thick restart: keep the leading Ritz vectors not locked
        nq = X.shape[1]
        Q[:,:nq] = X ; AQ[:,:nq] = AX
        # X^dagger AX and not the Ritz values: after a lock, or with the
        # shift on a level, these differ by more than the tolerance, and a
        # diagonal of old Ritz values would keep the error for ever
        T[:,:] = 0. ; T[:nq,:nq] = np.conjugate(X.T)@AX
        V = _orth2(R[:,:b],[L,Q[:,:nq]])
        if V.shape[1]==0: V = _orth2(rand(b),[L,Q[:,:nq]])
        if V.shape[1]==0 and nq==0: break
    else:
        raise PartialDiagonalizationError("the block solver did not converge "
                "in "+str(block_maxrestart)+" restarts; "+str(len(th_locked))
                +" of "+str(target)+" states were found")
    Xl = np.hstack(X_locked) if X_locked else np.zeros((n,0),dtype=dtype)
    return Xl,np.array(th_locked),napply


def _block(m,k,sel,sigma,onshift,level,v0=None,lu=None):
    """The block solver: the k wanted states and possibly more, starting
    from those on the shift, the columns of level with the energies onshift,
    from a thick-restart
    block Lanczos with locking, then the probe of the
    completeness check (a fresh random block outside the states found), and
    more locking as long as the probe finds a state that should have been
    returned. The energies and vectors come from a last Rayleigh-Ritz with
    m itself; the largest residual |m v - e v| is kept in
    _stats["block_residual"].

    The probe is part of the solver and always runs: without it a block
    smaller than a level returned the wrong set in 15 of 20 runs on the
    honeycomb 9x9 supercell, so set_check(False) switches off the check of
    ARPACK only."""
    n = m.shape[0]
    scale = _scale(m)
    dtype = lu.dtype if sel.shift else np.result_type(m.dtype,float)
    op,energy,score,residual = _block_operator(m,sel,lu,scale)
    rng = np.random.RandomState(block_seed)
    L = level ; es = onshift
    # what the level leaves
    target = max(0,k-int(np.sum(_wanted_side(es,sel,sigma))))
    for probe in range(block_maxprobe):
        if target>0:
            X,t,napply = _block_lock(op,L,n,dtype,score,residual,
                    block_tol*scale,target,rng,
                    v0=v0 if probe==0 else None)
            _stats["block_applies"] += napply
            L = np.hstack([L,X]) ; es = np.concatenate([es,energy(t)])
        if L.shape[1]>=n: break
        missed = _missing_state(m,es,L,k,sel,sigma,lu,scale,seed=1+probe)
        if missed is None: break
        _stats["block_probes_found"] += 1
        target = 1 # the probe found one more, lock it and probe again
    else:
        raise PartialDiagonalizationError("the probe of the block solver "
                "still found missing states after "+str(block_maxprobe)
                +" rounds")
    # the last Rayleigh-Ritz, with m itself
    es,vs,res = _rayleigh_ritz(m,dlg.qr(L,mode="economic")[0])
    _stats["block_residual"] = float(np.max(res)) if len(es)>0 else 0.
    return es,vs


# the Chebyshev filter solver (solver="chebyshev"): a filter
# diagonalization after Pieper et al., arXiv:1510.04895, with no
# factorization. The k states asked for become a target window of one
# radius r around the shift (or from an edge of the spectrum), the filter
# p(m) is the window of chebfilter.py, and a block of search vectors, about
# three times the states wanted, is filtered and then rotated by a
# Rayleigh-Ritz with m itself, pass after pass. A block wider than a level
# holds all its copies, and the Rayleigh-Ritz with m separates two levels
# that the filter maps to the same value (sigma+d and sigma-d). The answer
# is accepted when the k-th state found is inside the window by the margin
# of the check, and after a probe (the check of stage 1 with p(m) in the
# place of the shift-invert solve) finds no state of the window outside the
# converged ones.
cheb_ratio = 3 # search vectors per target state
cheb_minblock = 24 # the fewest search vectors
cheb_fill = 0.8 # the search interval holds this fraction of the block
cheb_N0 = 6.23 # degree times the angular margin, Lanczos kernel with mu=2
cheb_damping = 1e-2 # |p| outside the search interval, relative to the window
cheb_cover = 0.1 # the block covers the window when Ritz values reach below this
cheb_tol = 1e-10 # residual |m v - e v| of a converged pair, relative to |m|
cheb_ghost = 1e-5 # a pair of the window above this whose residual stalls is a ghost
cheb_maxsweep = 12 # filter passes of one plan before the block is grown
cheb_maxplan = 8
cheb_maxgrow = 8 # growths of the block by 1.5
cheb_maxprobe = 8
cheb_probe_maxrestart = 10
cheb_mindegree = 8
cheb_maxdegree = 2**17
cheb_count_moments = 2048 # KPM moments of the count of states, at first
cheb_count_maxmoments = 2**15 # and at most, when the margin asks for more
cheb_count_vectors = 8
cheb_seed = 0
_cheb_trace = None # a function called with the state of every pass, or None
for _key in ("cheb_sweeps","cheb_single_sweeps","cheb_columns","cheb_plans",
        "cheb_probe_found","cheb_dense"): _stats[_key] = 0
_stats["cheb_residual"] = 0.


def _cheb_window(name,sigma,r,a,b):
    """The target window of radius r, inside [a,b]"""
    if name=="nearest": lo,hi = sigma-r,sigma+r
    elif name=="below": lo,hi = sigma-r,sigma
    elif name=="above": lo,hi = sigma,sigma+r
    elif name=="lowest": lo,hi = a,a+r
    else: lo,hi = b-r,b
    return max(lo,a),min(hi,b)


def _cheb_distance(name,e,sigma,a,b):
    """The distance of the energies e in the order of the selection,
    negative on the side that is not wanted"""
    e = np.asarray(e,dtype=float)
    if name=="nearest": return np.abs(e-sigma)
    if name=="below": return sigma-e
    if name=="above": return e-sigma
    if name=="lowest": return e-a
    return b-e


def _cheb_rmax(name,sigma,a,b):
    """The radius of a window that holds the whole side asked for"""
    if name=="nearest": return max(sigma-a,b-sigma)
    if name=="below": return sigma-a
    if name=="above": return b-sigma
    return b-a


def _bisect(f,lo,hi,steps=60):
    """The smallest x in [lo,hi] with f(x) true, f monotonic"""
    for _ in range(steps):
        mid = (lo+hi)/2.
        if f(mid): hi = mid
        else: lo = mid
    return hi


class _ChebCount:
    """The KPM count of the states in an energy interval, from the Jackson
    moments of cheb_count_vectors random vectors; refine() doubles the
    moments, for a finer resolution in the angle theta"""
    def __init__(self,mhat,c,h):
        self.mhat,self.c,self.h = mhat,c,h
        self.nmom = cheb_count_moments // 2
        self.refine()
    def refine(self):
        from . import chebfilter
        self.nmom = 2*self.nmom
        self.mu = chebfilter.moments(self.mhat,self.nmom,cheb_count_vectors,
                cheb_seed)
    def resolution(self): # the width of the Jackson kernel, in the angle
        return np.pi/self.nmom
    def __call__(self,lo,hi):
        from . import chebfilter
        return chebfilter.count(self.mu,self.mhat.shape[0],(lo-self.c)/self.h,
                (hi-self.c)/self.h)


class _ChebPlan:
    """The filter of one target window [lo,hi]: its coefficients and
    degree, the minimum bar_in of p in the window, and the maximum bar_out
    of |p| outside the search interval, at most cheb_damping*bar_in"""


def _cheb_plan(name,sigma,r,NS,a,b,count,n):
    """The filter for the window of radius r and a block of NS vectors.
    The search interval, the window widened by an angle dt on each side
    that is not an edge of the spectrum, holds cheb_fill*NS states by the
    count. The degree starts at cheb_N0/dt, the rule of Pieper et al.
    written in the angle theta = arccos(x), and grows until |p| outside the
    search interval is below cheb_damping times its minimum in the window,
    their damping factor sigma. The rule alone fits a window about as wide
    as the margin; for a window much narrower than it (a few states in a
    dense spectrum, the filter close to a delta function) it gave a filter
    15 times wider than the window, with 300 of 1000 states above half its
    peak, and the block never covered them."""
    from . import chebfilter
    c = (a+b)/2. ; h = (b-a)/2.
    xhat = lambda e: (e-c)/h
    lo,hi = _cheb_window(name,sigma,r,a,b)
    tlo = float(np.arccos(np.clip(xhat(lo),-1.,1.)))
    thi = float(np.arccos(np.clip(xhat(hi),-1.,1.)))
    edge_lo = lo<=a ; edge_hi = hi>=b
    def widened(dt): # the count takes energies, not rescaled ones
        t1 = tlo if edge_lo else min(np.pi,tlo+dt)
        t2 = thi if edge_hi else max(0.,thi-dt)
        return count(c+h*np.cos(t1),c+h*np.cos(t2))
    while True:
        # the block has to hold the window with room to spare; the rule is
        # in states and not in the angle, since a window across a gap or
        # from a loose bound of the spectrum is wide in angle and holds few
        nwin = count(lo,hi)
        while nwin>0.5*cheb_fill*NS and NS<n: NS = int(np.ceil(1.5*NS))
        if edge_lo and edge_hi: dt = np.pi # the window is the whole spectrum
        elif widened(np.pi)<cheb_fill*NS: dt = np.pi
        else: dt = _bisect(lambda t: widened(t)>=cheb_fill*NS,0.,np.pi)
        # the count has to resolve the margin: for 20 states of n=10648 in
        # 3D, dt is 0.003, about the smearing of 2048 moments, and the block
        # of 75 then held no Ritz value below a tenth of the window, the
        # window converging 7 times per pass instead of 100
        if dt<4.*count.resolution() and count.nmom<cheb_count_maxmoments:
            count.refine() ; continue
        break
    dt = max(dt,count.resolution())
    t1 = tlo if edge_lo else min(np.pi,tlo+dt) # the search interval,
    t2 = thi if edge_hi else max(0.,thi-dt) # in the angle
    degree = max(cheb_mindegree,int(np.ceil(cheb_N0/max(dt,1e-300))))
    while True:
        if degree>cheb_maxdegree:
            raise PartialDiagonalizationError("the Chebyshev filter of the "
                    "window ["+str(lo)+","+str(hi)+"] needs a degree above "
                    "cheb_maxdegree="+str(cheb_maxdegree))
        coef = (chebfilter.window_coefficients(xhat(lo),xhat(hi),degree)
                *chebfilter.lanczos_kernel(degree))
        M = 2*max(512,4*(degree+1))
        phi,p = chebfilter.grid_values(coef,M)
        exact = chebfilter.values(coef,[xhat(lo),xhat(hi),xhat((lo+hi)/2.)])
        pmax = max(np.max(p),np.max(exact))
        coef = coef/pmax ; p = p/pmax ; exact = exact/pmax
        inwin = (phi>=thi)&(phi<=tlo)
        bar_in = float(np.min(exact))
        if np.any(inwin): bar_in = min(bar_in,float(np.min(p[inwin])))
        out = (phi<t2)|(phi>t1)
        bar_out = float(np.max(np.abs(p[out]))) if np.any(out) else 0.
        if bar_in>0. and bar_out<=cheb_damping*bar_in: break
        degree = int(np.ceil(1.25*degree))
    plan = _ChebPlan()
    plan.lo,plan.hi,plan.coef,plan.degree = lo,hi,coef,degree
    plan.bar_in,plan.bar_out,plan.NS = bar_in,bar_out,NS
    return plan


def _cheb_probe(filt,plan,X,n,dtype,seed):
    """The completeness check of the filter solver, the check of stage 1
    on p(m) restricted to the space outside the whole block X. A state of
    the window has p >= bar_in. Once the block covers the search interval,
    what is outside it has |p| below bar_out, at most cheb_damping of
    bar_in, so a leading Ritz value that reaches bar_in is a state of the
    window that the block does not hold. The block and not only its
    converged pairs: outside the converged pairs alone, the flanks of the
    filter (states just outside the window, with p just below bar_in) leave
    no gap to tell a missed state by. Returns whether nothing is missing,
    and the leading Ritz vectors of the probe to add to the block when
    something is"""
    mp = 1e-3*plan.bar_in
    op = lambda V: filt(V,plan.coef,"double")
    th,napply,status,V = _leading_outside(op,X,n,dtype,lambda t: t,
            lambda t: t>=plan.bar_in-mp,lambda r,t: r<=mp,seed,
            bounded=lambda r,t: t+r<plan.bar_in-mp,block=4,
            maxrestart=cheb_probe_maxrestart,vectors=True)
    ok = status in ("bounded","empty") or (status=="converged" and
            th<plan.bar_in-mp)
    return ok,V


def _chebyshev(m,k,sel,sigma,v0=None,eigh_prec=None):
    """The filter solver: the converged states of a window that holds the
    k wanted ones (and possibly more), with their energies in ascending
    order; partial_eigh then keeps the k wanted. eigh_prec is the precision
    of the filter on the device, "double" (the default) or "single"; in
    single precision the passes continue in double once the residuals stop
    falling, so the answer is the same. The CPU kernel is double only."""
    from .. import gpu
    from . import chebfilter as _cf
    name = _name(sel)
    m = csc_matrix(m) ; n = m.shape[0]
    scale = _scale(m)
    dtype = np.complex128 if np.iscomplexobj(m.data) else np.float64
    a,b = _cf.interval(m)
    c = (a+b)/2. ; h = (b-a)/2.
    xhat = lambda e: (np.asarray(e,dtype=float)-c)/h
    prec0 = "double" if eigh_prec is None else gpu.resolve_prec(eigh_prec,
            "eigh_prec","the numba kernel of the Chebyshev filter")
    mhat = _cf.rescaled(m,a,b)
    count = _ChebCount(mhat,c,h)
    rmax = _cheb_rmax(name,sigma,a,b)
    if not rmax>0.:
        raise PartialDiagonalizationError("there are no states "+name
                +" the shift sigma="+str(sigma))
    def dense(): # a block as large as the matrix: every state, if it is small
        from .. import algebra
        if n>algebra.maxsize:
            raise PartialDiagonalizationError("the block of the Chebyshev "
                    "filter solver reached the dimension "+str(n)+" of the "
                    "matrix, above algebra.maxsize="+str(algebra.maxsize)
                    +" for a dense diagonalization")
        _stats["cheb_dense"] += 1
        return _dense(m,k,sel,sigma)
    kT = k+max(4,k//4) # the states of the target window
    NS = max(cheb_ratio*kT,cheb_minblock)
    if NS>=n: return dense()
    window = lambda r: _cheb_window(name,sigma,r,a,b)
    if count(*window(rmax))<kT: r = rmax
    else: r = _bisect(lambda x: count(*window(x))>=kT,0.,rmax)
    filt = _cf.Filter(mhat)
    rng = np.random.RandomState(cheb_seed)
    def rand(cols):
        x = rng.randn(n,cols)
        if dtype==np.complex128: x = x+1j*rng.randn(n,cols)
        return x
    def fill(X,cols): # an orthonormal block of cols columns that spans X
        X = _orthogonalize(np.asarray(X,dtype=dtype),[])
        while X.shape[1]<cols:
            X = np.hstack([X,_orthogonalize(rand(cols-X.shape[1]),[X])])
        return X
    start = rand(NS)
    if v0 is not None: start[:,0] = np.real(v0) if dtype==np.float64 else v0
    X = fill(start,NS)
    dist = lambda e: _cheb_distance(name,e,sigma,a,b)
    def margin(d): # of the check, see _missing_state
        return check_tol*d+1e-10*scale if sel.shift else check_tol*scale
    tol = cheb_tol*scale
    plan = None ; nplan = 0 ; nprobe = 0 ; ngrow = 0
    try:
        while True:
            if plan is None:
                nplan += 1
                if nplan>cheb_maxplan:
                    raise PartialDiagonalizationError("the Chebyshev filter "
                            "solver did not find the "+str(k)+" states "+name
                            +(" sigma="+str(sigma) if sel.shift else "")
                            +" in "+str(cheb_maxplan)+" windows")
                plan = _cheb_plan(name,sigma,r,NS,a,b,count,n)
                NS = plan.NS ; _stats["cheb_plans"] += 1
            if NS>=n: return dense()
            if X.shape[1]<NS: X = fill(X,NS)
            prec = prec0 ; hist = [] ; move = "saturated"
            for sweep in range(cheb_maxsweep):
                _stats["cheb_sweeps"] += 1
                if prec=="single": _stats["cheb_single_sweeps"] += 1
                Q = fill(filt(X,plan.coef,prec),X.shape[1])
                HQ = m@Q
                T = np.conjugate(Q.T)@HQ
                es,S = lapack_eigh((T+np.conjugate(T.T))/2.)
                X = Q@S
                res = np.linalg.norm(HQ@S-X*es[None,:],axis=0)
                pv = _cf.values(plan.coef,xhat(es))
                conv = res<=tol
                # the pairs of the window have to converge, as in ChebFD;
                # those of the flanks converge slowly and need not
                inwin = (es>=plan.lo)&(es<=plan.hi)
                open_ = inwin&~conv
                # saturated: too few Ritz values with |p| below cheb_cover
                # of the window. Otherwise the block holds every state above
                # that, and a state of the window converges at least by
                # 1/cheb_cover per pass: it cannot stall, it cannot be
                # partly outside the block once converged, and the probe
                # outside the block sees any state of the window it lacks,
                # with a gap of 1/cheb_cover. Not bar_out: the directions
                # beyond the search interval mix the states just outside
                # it, and their Ritz values sit at its edge
                beyond = np.abs(pv)<cheb_cover*plan.bar_in
                saturated = np.sum(beyond)<max(2.,X.shape[1]/16.)
                hist.append(float(np.min(res[open_])) if np.any(open_) else 0.)
                # one pass that gains less than 3 is a stall: in a block that
                # is not saturated a state of the window gains at least 10
                stalled = len(hist)>=2 and hist[-1]>hist[-2]/3.
                if prec=="single" and (stalled or not np.any(open_)):
                    prec = "double" ; hist = [] ; continue # finish in double
                if _cheb_trace is not None: # for the measurements of the record
                    _cheb_trace(dict(sweep=sweep,NS=X.shape[1],degree=plan.degree,
                            r=r,prec=prec,es=es,res=res/scale,pv=pv,
                            bar_in=plan.bar_in,bar_out=plan.bar_out,
                            lo=plan.lo,hi=plan.hi))
                # a pair of the window whose residual stalls far above the
                # tolerance is a ghost (a mixture of states far apart whose
                # energy falls in the window), left out as ChebFD does, but
                # only in a block that is not saturated, where a state of
                # the window cannot stall; in a saturated one the block grows
                ghost = stalled&(res>cheb_ghost*scale)
                if np.any(open_&~ghost): continue
                if np.any(open_) and saturated: move = "saturated" ; break
                d = dist(es)
                wanted = conv&(d>=0.)
                nw = int(np.sum(wanted))
                if nw>=k:
                    dk = np.sort(d[wanted])[k-1]
                    move = "probe" if (dk+margin(dk)<=r or r>=rmax) else "few"
                else: move = "probe" if r>=rmax else "few"
                if saturated: move = "saturated" # the probe needs the cover
                break
            if move=="probe":
                ok,V = _cheb_probe(filt,plan,X,n,dtype,seed=1+nprobe)
                if ok:
                    if nw<k:
                        raise PartialDiagonalizationError("there are only "
                                +str(nw)+" states "+name+" the shift sigma="
                                +str(sigma)+", "+str(k)+" were asked for")
                    _stats["cheb_residual"] = float(np.max(res[conv]))
                    return es[conv],X[:,conv]
                nprobe += 1 ; _stats["cheb_probe_found"] += 1
                if nprobe>cheb_maxprobe:
                    raise PartialDiagonalizationError("the probe of the "
                            "Chebyshev filter solver still found missing "
                            "states after "+str(cheb_maxprobe)+" rounds")
                X = fill(np.hstack([X,V]),X.shape[1]+max(4,NS//2))
                NS = X.shape[1] ; plan.NS = NS
                continue
            d = dist(es) ; dpos = np.sort(d[d>=0.])
            dkT = dpos[min(kT,len(dpos))-1] if len(dpos)>0 else r
            if move=="few": # widen the window, keep the block
                r = min(rmax,min(4.*r,max(1.25*r,1.2*dkT))) ; plan = None
            else: # saturated: a narrower window, or a larger block
                # narrower only if that takes states out of the window: a
                # degenerate level larger than the block stays in any
                # window around it, and only a larger block holds it
                rn = 1.2*dkT
                nin = np.sum((d>=0.)&(d<=r)) ; nrn = np.sum((d>=0.)&(d<=rn))
                if rn<0.8*r and nrn<=0.5*nin: r = rn ; plan = None
                else:
                    ngrow += 1
                    if ngrow>cheb_maxgrow:
                        raise PartialDiagonalizationError("the block of the "
                                "Chebyshev filter solver grew "+str(cheb_maxgrow)
                                +" times, to "+str(NS)+" vectors, without "
                                "converging the window")
                    NS = int(np.ceil(1.5*NS)) ; plan.NS = NS
    finally:
        _stats["cheb_columns"] += filt.columns


def _dacp(m,k,sel,sigma,v0=None,eigh_prec=None):
    """The dual Chebyshev solver, see dacp.py"""
    from . import dacp
    return dacp.solve(m,k,sel,sigma)


solvers = {"arpack":_arpack,"block":_block,"dense":_dense,
        "chebyshev":_chebyshev,"dacp":_dacp}
default_solver = None # the solver of partial_eigh when none is given, or
# None for ARPACK, and the dense diagonalization where it is faster
dense_maxdimension = 1300 # the largest matrix that was measured


def dense_dimension(k):
    """The dimension up to which every state from the dense diagonalization
    costs less than k states from ARPACK with its check. Measured on two
    threads on a chain, a honeycomb and a cubic lattice, for k from 4 to 100
    and n from 64 to 1600: the two cost the same at n=200, 260, 460, 800 and
    1200 for k=4, 10, 30, 60 and 100"""
    return min(160+10*k,dense_maxdimension)


def get_solver_names(): return list(solvers)


def set_default_solver(solver=None):
    """Choose the solver of every partial diagonalization of pyqula that
    does not name one, one of get_solver_names(), or None for the choice by
    the dimension, see dense_dimension"""
    global default_solver
    default_solver = None if solver is None else _check_solver(solver)


def _check_solver(solver):
    solver = keywords.canonical(solver,solvers)
    if solver not in solvers:
        raise ValueError("unknown solver %r of partial_eigh; the accepted "
                "ones are %s"%(solver,", ".join(repr(s) for s in solvers)))
    return solver


def partial_eigh(m,k,sigma=None,which="nearest",solver=None,
        return_eigenvectors=True,v0=None,check=None,eigh_prec=None):
    """The k eigenpairs of the Hermitian matrix m selected by which, with
    orthonormal eigenvectors (as columns), in ascending order of energy.

    which is "nearest" (to the shift sigma, on both sides), "below" or
    "above" the shift, or "lowest" or "highest" of the whole spectrum, with
    no shift. solver is None (the default, see default_solver) for ARPACK,
    or the dense diagonalization of a matrix so small that it is faster (see
    dense_dimension), "arpack",
    "block", the thick-restart block Lanczos of this module, "chebyshev",
    the Chebyshev filter diagonalization of this module, which needs no
    factorization and runs its filter on the device when pyqula.gpu is set
    to it (eigh_prec is its precision there, "double" or "single"), "dacp",
    the dual Chebyshev solver of dacp.py, with no factorization either and
    about ten times fewer products with the matrix, on the CPU only, or
    "dense"; with k of at least n-1 the dense diagonalization is used, ARPACK cannot
    return that many. check switches the completeness check for this call,
    see set_check for the default; it applies to ARPACK only, the block
    solver always runs its probe. A shift is moved by shift_move (1e-12) of
    |m| toward the side wanted, so that a level on it, also up to rounding,
    counts on that side, and to twice that when a level sits on the moved
    shift up to rounding, see _Factorization; every solver selects with the
    same moved shift. v0 is the start vector (of ARPACK, or the first one
    of the block), a seeded random one if none is given."""
    which = keywords.canonical(which,selections)
    if which not in selections:
        raise ValueError("unknown selection which=%r of partial_eigh; the "
                "accepted ones are %s"%(which,", ".join(repr(s)
                    for s in selections)))
    sel = selections[which]
    if sel.shift and sigma is None:
        raise ValueError("which=%r needs a shift sigma"%which)
    if not sel.shift and sigma is not None:
        raise ValueError("which=%r takes no shift, got sigma=%r"%(which,sigma))
    n = m.shape[0]
    k = int(k)
    if solver is None: solver = default_solver
    if solver is None: solver = "dense" if n<=dense_dimension(k) else "arpack"
    solver = _check_solver(solver)
    if eigh_prec is not None and solver!="chebyshev":
        raise ValueError("eigh_prec is the precision of the Chebyshev filter "
                "and needs solver='chebyshev', got solver=%r"%solver)
    if check is None: check = check_enabled
    if not 0<k<=n:
        raise ValueError("partial_eigh needs between 1 and "+str(n)
                +" states, the dimension of the matrix, got k="+str(k))
    m = csc_matrix(m)
    if sigma is not None:
        if np.imag(sigma)!=0.:
            raise ValueError("partial_eigh takes a real shift, got sigma="
                    +str(sigma)+"; a complex shift goes to krylov.eigs")
        sigma = float(np.real(sigma))
    scale = _scale(m)
    if m.count_nonzero()==0:
        # a zero matrix: every state is at zero, and any orthonormal
        # vectors are its states. Its norm gives no scale for the move of
        # the shift, and ARPACK and the block solver raised
        es = np.zeros(k)
        vs = np.eye(n,k,dtype=np.result_type(m.dtype,float))
        return (es,vs) if return_eigenvectors else es
    if v0 is None: v0 = np.random.RandomState(0).randn(n)
    sigma0 = sigma # as given, for the messages
    # the basis of the block solver has max(4k,k+4 block_size) vectors. When
    # that is the whole space the dense diagonalization is cheaper, and the
    # block solver locked every pair there with no residual test: with the
    # shift on a degenerate level it returned levels that do not exist, with
    # a residual of order one (bug_audit_13.md, B2)
    whole = solver=="block" and max(4*k,k+4*block_size)>=n
    if solver=="dense" or k>=n-1 or whole: # every state
        # the shift moved as for a factorization, so that a level on it is
        # selected the same way by every solver
        es,vs = _dense(m,k,sel,sigma)
        if sel.shift: sigma = _moved_by_levels(es,sigma,sel,scale)
        es,vs = _select(es,vs,k,sel,sigma,scale)
        return (es,vs) if return_eigenvectors else es
    if solver in ("chebyshev","dacp"): # no factorization; its probe is the check
        filtered = solvers[solver]
        s = sigma + _direction(sel)*shift_move*scale if sel.shift else None
        if sel.shift and which!="nearest": # a window that reaches
            # shift_round of |m| past the moved shift, so that a level on it
            # up to rounding is among the converged states on either side
            s = s + _direction(sel)*shift_round*scale
        es,vs = filtered(m,k,sel,s,v0=v0,eigh_prec=eigh_prec)
        if sel.shift:
            # the shift moved as for the LU, from the converged levels; a
            # level on it up to rounding is wanted with the next move, so
            # the filter runs again there, with a window that holds it
            s1 = sigma + _direction(sel)*shift_move*scale
            sigma = _moved_by_levels(es,sigma,sel,scale)
            if sigma!=s1:
                es,vs = filtered(m,k,sel,sigma,v0=v0,eigh_prec=eigh_prec)
        es,vs = _select(es,vs,k,sel,sigma,scale)
        return (es,vs) if return_eigenvectors else es
    real = not np.iscomplexobj(m.data)
    mreal = m # as given, for the real vectors
    if real and real_as_complex: m = m.astype(np.complex128)
    def give(es,vs): # real vectors for a real matrix
        if not return_eigenvectors: return es
        if real and real_as_complex:
            es,vs = _real_vectors(mreal,es,vs,k,sel,sigma,scale)
        return es,vs
    lu = _factorization(m,sel,sigma,scale) if sel.shift else None
    # the selection and the check use the shift the factorization was made
    # at: a level on the shift, moved, is then on the side wanted
    if sel.shift: sigma = lu.sigma
    # the states on the shift, first and on their own, see _level_on_shift
    onshift,level = np.zeros(0),np.zeros((n,0),dtype=m.dtype)
    if sel.shift: onshift,level = _level_on_shift(m,lu,k,sel,scale,
            cut=solver=="block")
    if solver=="block": # its probe is the completeness check
        es,vs = _block(m,k,sel,sigma,onshift,level,v0=v0,lu=lu)
        es,vs = _select(es,vs,k,sel,sigma,scale)
        # the pairs are locked on the residual of the shift-invert operator.
        # With the shift next to a level of many copies a state far from it
        # can be locked before it is a state of m, and the last Rayleigh-Ritz
        # then gives a value between two levels (bug_audit_13.md, B2)
        res = float(np.max(np.linalg.norm(m@vs-vs*es[None,:],axis=0)))
        if res>block_reject*scale:
            raise PartialDiagonalizationError("the block solver returned a "
                    "state with a residual |m v - e v| of "+str(res)+", above "
                    +str(block_reject)+" of |m|, for "+which
                    +(", sigma="+str(sigma0) if sel.shift else "")+", k="
                    +str(k)+". This happens with the shift next to a level of "
                    "many copies, where the solves lose precision; "
                    "solver='arpack' or solver='dense' gives the states")
        return give(es,vs)
    def arpack(kk,maxiter):
        """ARPACK for kk states outside the level on the shift, together
        with the states of the level"""
        # the level itself is at 1/(e-sigma)=0 for ARPACK, between the states
        # below and above, and comes back when one side has fewer than kk
        for more in (0,level.shape[1]):
            # every state when ARPACK cannot return that many, or when its
            # Krylov space is everything outside the level, where it stops
            # with an error of its own
            nout = n-level.shape[1]
            if kk+more>=n-1 or (nout<n and _ncv(n,kk+more)>=nout):
                return _dense(m,kk,sel,sigma)
            es,vs = _arpack(m,kk+more,sel,sigma,v0=v0,lu=lu,maxiter=maxiter,
                    level=level)
            if level.shape[1]==0: return es,vs
            outside = np.linalg.norm(np.conjugate(level.T)@vs,axis=0)<0.5
            if np.sum(outside)>=kk: break
        Q = _orthogonalize(vs[:,outside],[level])
        return _rayleigh_ritz(m,np.hstack([level,Q]))[0:2]
    def solve(kk):
        """ARPACK for kk states, or every state when kk is too many for it.
        ARPACK that does not converge in arpack_budget restarts gets twice
        the states, up to arpack_doublings times, the last time with its
        full number of restarts; the states beyond kk are dropped later by
        the selection"""
        kk = kk - int(np.sum(_wanted_side(onshift,sel,sigma))) # the rest
        for doubling in range(arpack_doublings+1):
            last = doubling==arpack_doublings
            try:
                return arpack(kk,None if last else arpack_budget)
            except slg.ArpackNoConvergence as error:
                if last:
                    raise PartialDiagonalizationError("ARPACK did not "
                        "converge for a partial diagonalization ("+which
                        +(", sigma="+str(sigma0) if sel.shift else "")
                        +", k="+str(k)+"), also with "+str(kk)+" states "
                        "requested and its full number of restarts. This "
                        "happens when k cuts a degenerate level split into "
                        "many close copies, then ask for every copy of it, "
                        "or when the levels are dense near the states asked "
                        "for, as at an edge of a large spectrum, then ask "
                        "for more states; solver='dense' works for a matrix "
                        "small enough") from error
                _stats["enlarged"] += 1
                kk = 2*kk
    es,vs = solve(k)
    if check:
        missed = _missing_state(m,es,vs,k,sel,sigma,lu,scale,seed=1)
        if missed is not None: # once more, with twice the states
            _stats["resolves"] += 1
            es,vs = solve(min(2*k,n))
            missed = _missing_state(m,es,vs,k,sel,sigma,lu,scale,seed=2)
            if missed is not None:
                raise PartialDiagonalizationError("a partial diagonalization "
                        "("+which+(", sigma="+str(sigma0) if sel.shift else "")
                        +", k="+str(k)+") missed the state at energy "
                        +str(missed)+" twice, also with 2k states")
    es,vs = _select(es,vs,k,sel,sigma,scale)
    return give(es,vs)


def _real_vectors(m,es,vs,k,sel,sigma,scale):
    """The k wanted eigenpairs of the real symmetric m with real
    orthonormal eigenvectors, from the complex orthonormal ones vs.

    The real and imaginary parts of an eigenvector of a real matrix are
    eigenvectors of the same level, so their span is invariant under m. With
    P the projector on the span of vs, the squared singular values of
    [Re vs, Im vs] are the eigenvalues of Re P, which commutes with m. They
    come in pairs (1+c)/2 and (1-c)/2, so at least as many as the vectors
    are above 1/2, and each of those directions is known as well as vs is.
    The directions above 0.5 (in the singular value) therefore span an
    invariant space that holds the states wanted, and a Rayleigh-Ritz in it
    gives them. It can hold more copies of the level that k cuts than vs
    did, so the k wanted are selected again."""
    # the vectors used to be made level by level, a level being the energies
    # within 1e-10 of |m| of each other. The copies of one level that came
    # back split by more than that were then made real one by one, and two
    # of them could give the same vector (bug_audit_13.md, B1)
    W = np.hstack([vs.real,vs.imag])
    U,s,_ = np.linalg.svd(W,full_matrices=False)
    U = U[:,s>0.5]
    T = U.T@(m@U)
    es,Y = lapack_eigh((T+T.T)/2.)
    return _select(es,U@Y,k,sel,sigma,scale)


def eigs(m,k,sigma=None,which="LM",return_eigenvectors=True):
    """scipy's eigs, for a matrix that is not Hermitian (or a Hermitian one
    with a complex shift), with the settings of partial_eigh: ARPACK at its
    machine precision, a Krylov space of 4k vectors and a seeded start
    vector. At tol=1e-8 it missed copies of a degenerate level as eigsh
    does (20 of 20 start vectors, a honeycomb supercell with a uniform
    loss), and at tol=0 it did not. which is ARPACK's own name, on
    1/(e-sigma) when there is a shift. There is no completeness check."""
    n = m.shape[0]
    if not 0<k<n-1:
        raise ValueError("ARPACK's eigs needs between 1 and "+str(n-2)
                +" states for a matrix of dimension "+str(n)+", got k="+str(k))
    v0 = np.random.RandomState(0).randn(n)
    return slg.eigs(m,k=k,sigma=sigma,which=which,tol=0,
            ncv=_ncv(n,k),v0=v0,maxiter=max(arpack_maxiter,10*n),
            return_eigenvectors=return_eigenvectors)
