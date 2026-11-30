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
was right in every case measured (future_development/krylov_eigensolver.md,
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
    es,vs = dlg.eigh(algebra.todense(m))
    return es,vs


def _arpack(m,k,sel,sigma,v0=None,lu=None):
    """ARPACK at its machine precision with a Krylov space of 4k vectors;
    in shift-invert mode it gets the solve with the factorization lu"""
    from .. import algebra
    n = m.shape[0]
    ncv = min(n,max(4*k,2*k+1)) # ARPACK's eigs needs k+1<ncv<=n
    kw = dict(k=k,which=sel.arpack,tol=0,ncv=ncv,v0=v0,
            maxiter=max(arpack_maxiter,10*n))
    if sel.shift: # the solve with our own factorization
        kw["sigma"] = lu.sigma
        kw["OPinv"] = slg.LinearOperator((n,n),matvec=lu.solve,
                dtype=lu.dtype)
    return algebra.arpack_eigh(m,**kw)


# the shift of every factorization is moved by this much, relative to |m|,
# toward the side wanted (see _Factorization)
shift_move = 1e-12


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
    and every run passed (krylov_eigensolver.md, stage 2). If SuperLU still
    finds a zero pivot, the shift is moved by 1e-9 of |m|."""
    def __init__(self,m,sigma,scale,direction=1):
        n = m.shape[0]
        self.dtype = np.result_type(m.dtype,np.asarray(sigma).dtype,float)
        one = identity(n,dtype=self.dtype,format="csc")
        for move in (shift_move,1e-9):
            s = sigma + direction*move*scale
            try:
                self.lu = slg.splu(csc_matrix(m-s*one,dtype=self.dtype))
                self.sigma = s
                return
            except RuntimeError: continue # exactly singular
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


def _leading_outside(op,L,n,dtype,score,stop,small,seed,bounded=None):
    """The leading Ritz value, in the order score, of the Hermitian op on
    the space orthogonal to the orthonormal columns of L, from a thick-restart
    block Lanczos with a random block. Returns (theta, napply, status), with
    status "found" as soon as stop(theta) holds, "converged" when
    small(residual,theta) holds for the leading pair, "unconverged" after
    check_maxrestart restarts, "empty" when L spans the whole space, and
    "bounded" when bounded(residual,theta) holds for the leading pair.

    A Ritz value lies inside the spectrum of op on that space, so a leading
    Ritz value that passes stop proves that some state outside L passes it,
    converged or not."""
    nout = n-L.shape[1]
    if nout<=0: return None,0,"empty"
    block = min(check_block,nout)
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
    for it in range(check_maxrestart):
        while V.shape[1]>0 and Q.shape[1]+V.shape[1]<=ncv: # expand
            AV = apply(V) ; napply += V.shape[1]
            Q = np.hstack([Q,V]) ; AQ = np.hstack([AQ,AV])
            V = _orthogonalize(AV,[L,Q])
        T = np.conjugate(np.conjugate(AQ.T)@Q).T # Q^dagger AQ, no copy of Q
        th,S = dlg.eigh((T+np.conjugate(T.T))/2.)
        order = np.argsort(-score(th),kind="stable")
        th = th[order] ; S = S[:,order]
        if stop(th[0]): return th[0],napply,"found"
        X = Q@S ; AX = AQ@S
        R = AX - X*th[None,:]
        res = np.linalg.norm(R,axis=0)
        if small(res[0],th[0]): return th[0],napply,"converged"
        if bounded is not None and bounded(res[0],th[0]):
            return th[0],napply,"bounded"
        if V.shape[1]==0 and Q.shape[1]>=nout: # the whole space, exact
            return th[0],napply,"converged"
        # thick restart: keep the leading Ritz vectors, and expand with the
        # residuals of the leading pairs that have not converged
        nkeep = max(1,ncv//2)
        Q = X[:,:nkeep] ; AQ = AX[:,:nkeep]
        lead = [i for i in range(len(th)) if not small(res[i],th[0])][:block]
        V = _orthogonalize(R[:,lead],[L,Q])
        if V.shape[1]==0: V = _orthogonalize(rand(block),[L,Q])
        if V.shape[1]==0: return th[0],napply,"converged" # nothing left
    return th[0],napply,"unconverged"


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
    bounded = None
    if check_early_end: # the leading Ritz value, plus its residual, is
        # already behind the k-th state returned
        if not sel.shift: thk = ek
        elif ek!=lu.sigma: thk = 1./(ek-lu.sigma)
        else: thk = np.inf # a level on the shift: no early end
        bounded = lambda r,th: score(th)+r < score(thk)-check_tol*np.abs(thk)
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
_stats = {"check_applies":0,"resolves":0,"block_applies":0,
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
        th,S = dlg.eigh((T[:nq,:nq]+np.conjugate(T[:nq,:nq].T))/2.)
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


def _block(m,k,sel,sigma,v0=None,lu=None,check=None):
    """The block solver: the k wanted states and possibly more, from a
    thick-restart block Lanczos with locking, then the probe of the
    completeness check (a fresh random block outside the states found), and
    more locking as long as the probe finds a state that should have been
    returned. The energies and vectors come from a last Rayleigh-Ritz with
    m itself; the largest residual |m v - e v| is kept in
    _stats["block_residual"].

    The probe is part of the solver and always runs: without it a block
    smaller than a level returned the wrong set in 15 of 20 runs on the
    honeycomb 9x9 supercell. check is accepted and ignored, so that
    set_check(False) switches off the check of ARPACK only."""
    n = m.shape[0]
    scale = _scale(m)
    if lu is None and sel.shift: lu = _factorization(m,sel,sigma,scale)
    dtype = lu.dtype if sel.shift else np.result_type(m.dtype,float)
    op,energy,score,residual = _block_operator(m,sel,lu,scale)
    rng = np.random.RandomState(block_seed)
    L = np.zeros((n,0),dtype=dtype) ; th = np.zeros(0)
    target = k
    for probe in range(block_maxprobe):
        X,t,napply = _block_lock(op,L,n,dtype,score,residual,
                block_tol*scale,target,rng,
                v0=v0 if probe==0 else None)
        _stats["block_applies"] += napply
        L = np.hstack([L,X]) ; th = np.concatenate([th,t])
        if L.shape[1]>=n: break
        missed = _missing_state(m,energy(th),L,k,sel,sigma,lu,scale,
                seed=1+probe)
        if missed is None: break
        _stats["block_probes_found"] += 1
        target = 1 # the probe found one more, lock it and probe again
    else:
        raise PartialDiagonalizationError("the probe of the block solver "
                "still found missing states after "+str(block_maxprobe)
                +" rounds")
    # the last Rayleigh-Ritz, with m itself
    Q = dlg.qr(L,mode="economic")[0]
    MQ = m@Q
    H = np.conjugate(np.conjugate(MQ.T)@Q).T
    es,S = dlg.eigh((H+np.conjugate(H.T))/2.)
    vs = Q@S
    _stats["block_residual"] = float(np.max(np.linalg.norm(MQ@S-vs*es[None,:],
        axis=0))) if len(es)>0 else 0.
    return es,vs


solvers = {"arpack":_arpack,"block":_block,"dense":_dense}
default_solver = "arpack" # the solver of partial_eigh when none is given


def get_solver_names(): return list(solvers)


def partial_eigh(m,k,sigma=None,which="nearest",solver=None,
        return_eigenvectors=True,v0=None,check=None):
    """The k eigenpairs of the Hermitian matrix m selected by which, with
    orthonormal eigenvectors (as columns), in ascending order of energy.

    which is "nearest" (to the shift sigma, on both sides), "below" or
    "above" the shift, or "lowest" or "highest" of the whole spectrum, with
    no shift. solver is "arpack" (the default, see default_solver),
    "block", the thick-restart block Lanczos of this module, or "dense";
    with k of at least n-1 the dense diagonalization is used, ARPACK cannot
    return that many. check switches the completeness check for this call,
    see set_check for the default; it applies to ARPACK only, the block
    solver always runs its probe. A shift is moved by shift_move (1e-12) of
    |m| toward the side wanted, so that a level on it, also up to rounding,
    counts on that side, see _Factorization. v0 is the start vector (of ARPACK, or the first one of
    the block), a seeded random one if none is given."""
    which = keywords.canonical(which,selections)
    if which not in selections:
        raise ValueError("unknown selection which=%r of partial_eigh; the "
                "accepted ones are %s"%(which,", ".join(repr(s)
                    for s in selections)))
    sel = selections[which]
    if solver is None: solver = default_solver
    solver = keywords.canonical(solver,solvers)
    if solver not in solvers:
        raise ValueError("unknown solver %r of partial_eigh; the accepted "
                "ones are %s"%(solver,", ".join(repr(s) for s in solvers)))
    if sel.shift and sigma is None:
        raise ValueError("which=%r needs a shift sigma"%which)
    if not sel.shift and sigma is not None:
        raise ValueError("which=%r takes no shift, got sigma=%r"%(which,sigma))
    if check is None: check = check_enabled
    n = m.shape[0]
    k = int(k)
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
    if v0 is None: v0 = np.random.RandomState(0).randn(n)
    sigma0 = sigma # as given, for the messages
    if solver=="dense" or k>=n-1: # every state
        # the shift moved as for a factorization, so that a level on it is
        # selected the same way by every solver
        if sel.shift: sigma = sigma + _direction(sel)*shift_move*scale
        es,vs = _dense(m,k,sel,sigma)
        es,vs = _select(es,vs,k,sel,sigma,scale)
        return (es,vs) if return_eigenvectors else es
    lu = _factorization(m,sel,sigma,scale) if sel.shift else None
    # the selection and the check use the shift the factorization was made
    # at: a level on the shift, moved, is then on the side wanted
    if sel.shift: sigma = lu.sigma
    if solver=="block": # its probe is the completeness check
        es,vs = _block(m,k,sel,sigma,v0=v0,lu=lu,check=check)
        es,vs = _select(es,vs,k,sel,sigma,scale)
        return (es,vs) if return_eigenvectors else es
    def solve(kk): # ARPACK, or every state when kk is too many for it
        if kk>=n-1: return _dense(m,kk,sel,sigma)
        return _arpack(m,kk,sel,sigma,v0=v0,lu=lu)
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
    return (es,vs) if return_eigenvectors else es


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
            ncv=min(n,max(4*k,2*k+1)),v0=v0,maxiter=max(arpack_maxiter,10*n),
            return_eigenvectors=return_eigenvectors)
