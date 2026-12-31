import numpy as np
import threading
from .. import algebra
from numba import jit, prange
# sets numba.config.THREADING_LAYER = 'workqueue' (fork-safe) before any
# parallel=True numba function in the package gets compiled/run -- must be
# imported ahead of green_renormalization_jit_batch_core below
from .. import parallel

# numba's 'workqueue' threading layer -- which parallel.py selects for
# fork-safety -- is NOT threadsafe: entering a parallel=True kernel from two
# Python threads at once aborts the interpreter ("Fatal Python error:
# Aborted" inside numba/np/ufunc/workqueue).
#
# That is reachable in practice: keldyshtk/current.py's build_selfenergy_aaa
# builds the two leads' AAA interpolants in a ThreadPoolExecutor (4a086f5),
# and both threads land in green_renormalization_jit_batch_core below. It is
# a race, so it fires intermittently -- observed killing a `pytest
# tests/keldysh` run partway through, with two [ThreadPoolExecu] threads in
# the traceback both inside this kernel.
#
# Guard the kernel itself rather than that one call site: any future
# multi-threaded caller is then safe by construction. The lock costs nothing
# in the (usual) single-threaded case, and concurrent callers still overlap
# their non-numba work -- the LAPACK/SVD parts of an AAA build release the
# GIL and are unaffected by this lock.
_batch_lock = threading.Lock()

# default backend for green_renormalization. The compiled loop is about 3
# times faster on leads of dimension up to 8, 1.35 times at 16, and the same
# from 64 on, where LAPACK dominates (one cluster node, 5 December 2026). The two
# backends differ by roundoff amplified by 1/delta: 0 on the workstation,
# 1.4e-11 at delta=1e-4 on a 1x1 lead of a compute node
use_numba = True

def green_renormalization(intra,inter,numba=None,**kwargs):
    """Dispatch to the numba-jitted or pure-Python Sancho-Rubio iteration.
    `numba` overrides the module-level default (`greentk.rg.use_numba`) for
    this call only."""
    if numba is None: numba = use_numba
    if numba:
      return green_renormalization_jit(intra,inter,**kwargs)
    else:
      return green_renormalization_python(intra,inter,**kwargs)




# Tolerance on the Dyson residual below which the decimation's answer is
# accepted, see surface_dyson_residual. A correct decimation gives 1e-12
# or better at ordinary broadenings and ~1e-4 at the very smallest ones,
# while the failure mode below is off by O(1) or worse -- so this
# separates them by many orders of magnitude and never fires on a good
# result.
dyson_tolerance = 1e-3


def surface_dyson_residual(gs,intra,inter,e):
    """Residual of the equation the surface Green's function must satisfy,

        g_s = (e - intra - inter g_s inter^dag)^(-1)

    measured as max|(e - intra - inter g_s inter^dag) g_s - 1|.

    This is a cheap, independent check on the Sancho-Rubio decimation
    below, which is not unconditionally accurate: at an energy that sits
    exactly on an onsite level of the lead (E=0 for the usual
    particle-hole symmetric lead, with intra=0) the very first decimation
    step has to invert e - intra = i*delta, so for a tiny delta the whole
    recursion runs on catastrophically cancelled numbers. It still
    "converges" -- alpha and beta do fall below the threshold -- but to a
    wrong fixed point: at E=0, delta=1e-12, a semi-infinite chain came out
    with a surface Green's function of -8932j where the exact value is
    -1j. Since transporttk/smatrix.py evaluates every S-matrix at
    delta=1e-12, that silently made the zero-bias conductance of a
    junction ~0 instead of the Landauer/BTK value."""
    n = intra.shape[0]
    m = e - intra - inter@gs@algebra.dagger(inter)
    return np.max(np.abs(m@gs - np.identity(n,dtype=np.complex128)))


def causality_violation(g,sign=1.):
    """How far a Green's function is from being retarded (sign=1, a
    positive delta) or advanced (sign=-1, a negative one): a retarded
    Green's function has a positive semidefinite spectral function,
    i(g - g^dag) >= 0, and an advanced one the opposite. This returns the
    most negative eigenvalue of sign*i(g - g^dag) with the sign flipped
    (zero when there is none), relative to the size of g. Works on one
    matrix or on a batch of them, (nE,n,n).

    The Dyson residual above cannot tell the retarded Green's function
    from the advanced one: inside a band the Dyson equation is solved by
    both, channel by channel. At an energy on an onsite level of a
    multi-orbital lead with a tiny delta, the decimation can land on the
    advanced solution for one channel with a residual of 1e-14: at E=0.5,
    delta=1e-12, a chain with an exchange field of 0.5 tilted away from z
    came out with one of its two channels advanced, and a junction built
    on it lost that channel's transmission, a conductance of 0.96 instead
    of 1.90."""
    gd = np.conjugate(np.swapaxes(g,-1,-2))
    emin = np.min(np.linalg.eigvalsh(sign*1j*(g-gd)),axis=-1)
    scale = np.max(np.abs(g),axis=(-2,-1)) # in units of 1/energy
    return np.maximum(-emin,0.)/scale


def causality_ok(g,sign):
    """Whether causality_violation(g,sign) is below dyson_tolerance, one
    matrix or a batch: it is when sign*i(g - g^dag) + tol*scale is positive
    definite, which one Cholesky factorization tells at about a quarter of
    the cost of the eigenvalues. Those are computed only if it fails"""
    gd = np.conjugate(np.swapaxes(g,-1,-2))
    m = sign*1j*(g-gd) # Hermitian
    scale = np.max(np.abs(g),axis=(-2,-1)) # in units of 1/energy
    n = g.shape[-1]
    m[...,np.arange(n),np.arange(n)] += dyson_tolerance*np.asarray(scale)[...,None]
    try:
        np.linalg.cholesky(m)
        return np.ones(g.shape[:-2],dtype=bool) if g.ndim>2 else True
    except np.linalg.LinAlgError: # at least one is not, find which
        return causality_violation(g,sign)<dyson_tolerance


def _causal_sign(intra,delta):
    """The sign of i(g - g^dag) the answer must have: +1 for a retarded
    Green's function (delta>0), -1 for an advanced one (delta<0), and 0
    when there is no requirement, at delta=0 or for a lead with a gain or a
    loss above delta. The decimation always couples the cells with inter and
    its conjugate, so only the onsite block H can make the lead
    non-Hermitian. When the norm of (H - H^dag)/2i, bounded by the largest
    sum of a row, is below |delta|, the imaginary part of z - H keeps the
    sign of delta and the Green's function has to be causal. Both are
    energies, so the answer is the same in any unit"""
    gain = np.max(np.sum(np.abs(intra-algebra.dagger(intra)),axis=1))/2.
    return float(np.sign(delta)) if gain<abs(delta) else 0.


def surface_dyson_residual_batch(g_surf,intra,inter,energies,delta):
    """surface_dyson_residual for a whole batch of energies at once.

    One residual per energy, computed with broadcast matrix products
    instead of a Python loop -- the loop version cost as much as the
    batched decimation itself, which would have made this check the
    dominant term in the Keldysh sideband sweeps that use it."""
    n = intra.shape[0]
    idag = algebra.dagger(inter)
    sig = inter@g_surf@idag # (nE,n,n), broadcast over the batch
    ez = np.asarray(energies) + 1j*delta # complex energies
    m = -intra[None,:,:] - sig
    m[:,np.arange(n),np.arange(n)] += ez[:,None] # add (E+i*delta)*identity
    r = m@g_surf - np.identity(n,dtype=np.complex128)[None,:,:]
    return np.max(np.abs(r),axis=(1,2))


# The fixed point below stops when its step has not halved over
# stall_window steps. At the gap edge of a superconducting lead the step
# drops to a plateau within about 100 steps and then falls by a factor of
# about 5 in the next 19900, while the Dyson residual goes from 1.7e-6 to
# 3.3e-7 (delta=1.5e-7), and at delta=1e-12 it never comes below the
# acceptance of 1e-3. Those 19900 steps were most of the cost of a BdG
# sweep through the gap edges. A fixed point that converges, such as the
# one at the end state of a metallic armchair ribbon, halves its step much
# faster than this and is not affected.
stall_window = 200
stall_factor = 0.5


def surface_green_dyson(intra,inter,e,mix=0.5,nite=20000,tol=1e-14,
                        numba=None):
    """The fixed point of surface_green_dyson_python, compiled when numba
    is True (the default, greentk.rg.use_numba). It runs where the
    decimation fails, at an energy on a state of the lead such as the gap
    edge of a superconducting lead, and there it often takes all of its
    nite steps: on a Nambu lead of dimension 12 that was 0.7 s per call in
    Python, three calls per energy at a gap edge. Same steps and the same
    stopping rule in both backends, which includes the stop of a stalled
    iteration, see stall_window"""
    if numba is None: numba = use_numba
    if not numba:
        return surface_green_dyson_python(intra,inter,e,mix=mix,nite=nite,
                                          tol=tol)
    c = lambda m: np.ascontiguousarray(algebra.todense(m),dtype=np.complex128)
    return _surface_green_dyson_jit(c(intra),c(inter),c(e),float(mix),
                                    int(nite),float(tol),int(stall_window),
                                    float(stall_factor))


@jit(nopython=True, cache=True)
def _surface_green_dyson_jit(intra,inter,e,mix,nite,tol,window,factor):
    """The loop of surface_green_dyson_python, compiled"""
    n = intra.shape[0]
    g = np.zeros((n,n),dtype=np.complex128)
    iden = np.eye(n).astype(np.complex128)
    interd = np.ascontiguousarray(np.conj(inter).T)
    last = np.inf # the relative step at the last check of a stall
    for i in range(nite):
        try:
            gn = np.linalg.solve(e - intra - inter@g@interd,iden)
        except Exception: return g # no meaningful step left
        gn = mix*gn + (1.-mix)*g # damping
        scale = np.max(np.abs(gn)) # g is in units of 1/energy
        step = np.max(np.abs(gn-g))/scale
        if step<tol: return gn
        g = gn
        if (i+1)%window==0: # stalled, see stall_window
            if step>factor*last: return g
            last = step
    return g


def surface_green_dyson_python(intra,inter,e,mix=0.5,nite=20000,tol=1e-14):
    """Surface Green's function from a damped fixed point iteration of the
    Dyson equation g = (e - intra - inter g inter^dag)^(-1), starting from
    g = 0.

    Much slower to converge than the decimation (tens to a few hundred
    iterations rather than ~20, since it adds one cell at a time instead
    of doubling), but every iteration is well conditioned -- it never
    forms the huge intermediate quantities that break the decimation at a
    degenerate energy -- so it is used as the fallback there.

    `tol` is measured relative to the size of the iterate: where the true
    surface Green's function is of order 1/delta an absolute 1e-14 is
    simply unreachable, and the iteration would grind through every one
    of `nite` steps for nothing. The iteration starts at g=0 and grows,
    so at such an energy `e - intra - inter g inter^dag` can itself
    collapse to a numerically singular matrix; that is not an error to
    report here -- the current iterate is returned and the caller's Dyson
    check decides whether anything usable came out."""
    n = intra.shape[0]
    g = np.zeros((n,n),dtype=np.complex128)
    iden = np.identity(n,dtype=np.complex128)
    last = np.inf # the relative step at the last check of a stall
    for i in range(nite):
        try:
            gn = np.linalg.solve(e - intra - inter@g@algebra.dagger(inter),
                                 iden)
        except np.linalg.LinAlgError: return g # no meaningful step left
        gn = mix*gn + (1.-mix)*g # damping
        scale = np.max(np.abs(gn)) # g is in units of 1/energy
        step = np.max(np.abs(gn-g))/scale
        if step<tol: return gn
        g = gn
        if (i+1)%stall_window==0: # stalled, see stall_window
            if step>stall_factor*last: return g
            last = step
    return g


def _fix_green_renormalization(g_bulk,g_surf,intra,inter,e,numba=None):
    """Accept the decimation's Green's functions, or replace them by the
    fixed-point ones if they fail their own Dyson equation.

    The fixed point is used only if it actually satisfies the equation;
    the bulk Green's function is then rebuilt from it, which needs the
    surface Green's function of *both* semi-infinite halves,
    g_b = (e - intra - inter g_s inter^dag - inter^dag g_s' inter)^(-1).

    If neither of the two satisfies the equation there is no answer to
    hand back, and this raises. That happens when the lead has a state
    essentially at the evaluated energy: the true surface Green's
    function then grows like 1/delta and has to come out of inverting a
    matrix assembled by cancelling numbers of that same size, which
    double precision cannot carry -- a multi-orbital lead with intra=0 at
    E=0 and delta=1e-12 is the standard example. Returning the less-bad
    of two wrong Green's functions is exactly the silent failure this
    whole residual check exists to stop, so say so instead.

    Solving the Dyson equation is not enough on its own: the retarded and
    the advanced Green's functions both solve it, so the answer must also
    have the causality its delta asks for, see causality_violation.

    numba is the backend of the fixed point, the one of the decimation
    that calls this, so a numba=False call stays in Python throughout."""
    res = surface_dyson_residual(g_surf,intra,inter,e)
    sign = _causal_sign(intra,e[0,0].imag) # retarded, advanced or neither
    causal = sign!=0.
    if res<dyson_tolerance and (not causal or (causality_ok(g_surf,sign)
                                and causality_ok(g_bulk,sign))):
        return g_bulk,g_surf # the decimation is fine
    bad = max(causality_violation(g_surf,sign),
              causality_violation(g_bulk,sign)) if causal else 0.
    gsr = surface_green_dyson(intra,inter,e,numba=numba) # this side
    res2 = surface_dyson_residual(gsr,intra,inter,e)
    bad2 = causality_violation(gsr,sign) if causal else 0.
    if res2<dyson_tolerance and bad2<dyson_tolerance:
        dag = algebra.dagger
        gsl = surface_green_dyson(intra,dag(inter),e,numba=numba) # the opposite side
        n = intra.shape[0]
        iden = np.identity(n,dtype=np.complex128)
        gb = np.linalg.solve(e - intra - inter@gsr@dag(inter)
                                - dag(inter)@gsl@inter, iden)
        bad2 = causality_violation(gb,sign) if causal else 0.
        if bad2<dyson_tolerance: return gb,gsr
    # neither of the two is a causal solution of the equation; report the
    # residual and the violation of one candidate, the one closer to
    # passing, since the best of each taken from different candidates
    # can both be below the bound
    (res,bad) = min((res,bad),(res2,bad2),key=lambda x: max(x))
    raise ValueError("the surface Green's function of this lead is not a "
            "causal solution of its own Dyson equation at energy %g and "
            "delta %g (residual %.2e and causality violation %.2e of the "
            "better of the decimation and the fixed point, both required "
            "below %.1e). The lead has a state essentially "
            "at that energy, where the surface Green's function grows like "
            "1/delta and double precision cannot resolve it; use a larger "
            "delta, or evaluate away from that energy."
            %(e[0,0].real,e[0,0].imag,res,bad,dyson_tolerance))


@jit(nopython=True, cache=True)
def _positive_definite(m):
    """Whether the Hermitian matrix m is positive definite: the Cholesky
    factorization of m runs through, with every pivot positive, which is
    the test np.linalg.cholesky makes in causality_ok"""
    n = m.shape[0]
    L = np.zeros((n,n),dtype=np.complex128)
    for j in range(n):
        d = m[j,j].real
        for k in range(j): d -= (L[j,k]*np.conj(L[j,k])).real
        if not d>0.: return False # also False for a NaN
        L[j,j] = np.sqrt(d)
        for i in range(j+1,n):
            x = m[i,j]
            for k in range(j): x -= L[i,k]*np.conj(L[j,k])
            L[i,j] = x/L[j,j]
    return True


@jit(nopython=True, cache=True)
def _causal_shifted(g,sign,tol):
    """causality_ok of one matrix: sign*i(g - g^dag) + tol*scale is positive
    definite"""
    n = g.shape[0]
    scale = np.max(np.abs(g))
    m = sign*1j*(g-np.conj(g).T)
    for i in range(n): m[i,i] += tol*scale
    return _positive_definite(m)


@jit(nopython=True, cache=True)
def _accept_jit(g_bulk,g_surf,intra,inter,e,tol):
    """The check of _fix_green_renormalization when it accepts, compiled:
    True when the surface Dyson residual is below tol and both Green's
    functions have the causality of their delta (none is asked when intra
    has a gain or a loss above delta, _causal_sign). It only accepts: on
    False the Python check runs, so the two can differ only by roundoff at
    the threshold.
    For a small lead the Python check is some twenty numpy calls, which
    cost more than the decimation itself"""
    n = intra.shape[0]
    m = e - intra - inter@g_surf@np.ascontiguousarray(np.conj(inter).T)
    r = m@g_surf
    for i in range(n): r[i,i] -= 1.
    res = np.max(np.abs(r))
    if not res<tol: return False
    d = e[0,0].imag
    gain = 0. # the test of _causal_sign
    for i in range(n):
        row = 0.
        for j in range(n): row += abs(intra[i,j]-np.conj(intra[j,i]))
        gain = max(gain,row/2.)
    if not gain<abs(d): return True # no causality is required
    sign = 1. if d>0. else -1.
    return _causal_shifted(g_surf,sign,tol) and _causal_shifted(g_bulk,sign,tol)


default_delta = 0.001 # of every backend when none is given, see lead_delta


def lead_delta(intra,inter,delta,default=default_delta):
    """The broadening delta of a lead given by its two matrices, by default
    default times its largest hopping (transporttk.selfenergy.lead_unit), or
    default itself for a lead without any hopping"""
    if delta is not None: return delta
    from ..transporttk.selfenergy import lead_unit
    return default*lead_unit(intra,inter)


def decimation_limits(delta,nite=None,error=None):
    """The stopping rule shared by the three backends: whether the
    decimation is truncated (nite given), the most iterations it may take,
    and the threshold on the decimated couplings below which it stops,
    |delta|*1e-6 unless error is given. At delta=0 there is no default
    threshold, since the couplings decay only inside a gap and to no scale
    set by delta: the threshold of 0 made the Python loop run forever and
    the numba one raise an OverflowError, so this asks for error= or nite=
    instead."""
    if nite is not None: # truncated, error is not used then
        if error is None: error = np.abs(delta)*1e-6
        return True,int(nite),error
    if error is None:
        if delta==0:
            raise ValueError("the decimation needs a nonzero delta, which "
                "sets when it stops (|delta|*1e-6 on the decimated "
                "couplings); at delta=0 pass error=, which only converges "
                "inside a gap of the lead, or nite= for a truncated "
                "decimation")
        error = np.abs(delta)*1e-6 # default threshold
    # every iteration doubles the length of the lead, so one that has not
    # converged after this many circles by rounding, as the plain chain at
    # E=0 and delta=1e-8. The caller then checks the Dyson equation
    return False,1000,error


def _finite_selfenergies(epsilon,epsilon_s):
    """Whether a decimation whose couplings diverged still has finite
    onsite matrices. The couplings alpha and beta can blow up after the
    onsite matrices have converged, at a tiny delta: on a random 24-orbital
    lead at E=-0.5 and delta=1e-12 they reached 4e13 and then NaN at the
    51st iteration, while the Green's function built from the onsite
    matrices solved its Dyson equation to 1e-10. So a diverged decimation
    with finite onsite matrices goes through the same Dyson and causality
    check as a converged one, which accepts it, replaces it by the fixed
    point, or raises"""
    return bool(np.all(np.isfinite(epsilon)) and np.all(np.isfinite(epsilon_s)))


def _diverged(ite,energy,delta):
    """The error of a decimation whose couplings stopped being finite"""
    return ValueError("the decimation of this lead diverged (non-finite "
            "couplings after %d iterations) at energy %g and delta %g; the "
            "lead has a state essentially at that energy, use a larger "
            "delta, or evaluate away from that energy."
            %(ite,np.real(energy),delta))


def green_renormalization_python(intra,inter,energy=0.0,nite=None,
                            info=False,delta=None,error=None,
                            **kwargs):
    """ Calculates bulk and surface Green function by a renormalization
    algorithm, as described in I. Phys. F: Met. Phys. 15 (1985) 851-858

    `delta` is the broadening, by default 1e-3 times the largest hopping of
    the chain.

    `error` is the threshold on the decimated couplings below which the
    iteration stops, defaulting to |delta|*1e-6; it used to be accepted
    from callers (heterostructures.calculate_surface_green passes one) and
    then silently overwritten. `nite`, if given, fixes the number of
    iterations instead, i.e. asks for a *truncated* decimation -- the
    Dyson check at the end is then skipped, since a truncated result is
    meant to be unconverged."""
    intra = algebra.todense(intra)
    inter = algebra.todense(inter)
    delta = lead_delta(intra,inter,delta)
    truncate,nmax,error = decimation_limits(delta,nite,error)
    n = intra.shape[0]
    e = np.identity(n,dtype=np.complex128) * (energy + 1j*delta)
    ite = 0
    alpha = inter.copy()
    beta = algebra.dagger(inter).copy()
    epsilon = intra.copy()
    epsilon_s = intra.copy()
    # Both updates below only ever need alpha@einv and beta@einv acting on
    # {alpha,beta}, so solve the two right-hand-sides at once with a single
    # LU factorization instead of forming the explicit inverse each iteration.
    rhs = np.empty((n,2*n),dtype=np.complex128)
    diverged = 0 # the iteration where the couplings stopped being finite
    while True: # implementation of Eq 11
      rhs[:,:n] = beta
      rhs[:,n:] = alpha
      sol = np.linalg.solve(e - epsilon, rhs) # [einv@beta | einv@alpha]
      alpha_sol = alpha @ sol # [alpha@einv@beta | alpha@einv@alpha]
      beta_sol = beta @ sol   # [beta@einv@beta  | beta@einv@alpha]
      epsilon_s = epsilon_s + alpha_sol[:,:n]
      epsilon = epsilon + alpha_sol[:,:n] + beta_sol[:,n:]
      alpha = alpha_sol[:,n:]  # new alpha
      beta = beta_sol[:,:n]  # new beta
      ite += 1
      # a decimation that overflowed never meets the threshold below (NaN <
      # error is always False), so without this it loops forever; raising
      # lets callers such as transporttk.smatrix escalate the broadening,
      # and matches the numba twin, whose solve refuses a non-finite matrix
      if not (np.all(np.isfinite(alpha)) and np.all(np.isfinite(beta))):
        diverged = ite # the check below decides, see _after_divergence
        break
      # stop conditions, the same as those of the numba twins
      if truncate:
        if ite > nmax:  break
      else:
        if np.max(np.abs(alpha))<error and np.max(np.abs(beta))<error: break
        if ite >= nmax: break # the Dyson check below judges the result
    if info:
      print("Converged in ",ite,"iterations")
    if diverged:
        if truncate or not _finite_selfenergies(epsilon,epsilon_s):
            raise _diverged(diverged,energy,delta)
    identity = np.identity(n,dtype=np.complex128)
    try:
        g_surf = np.linalg.solve(e - epsilon_s, identity) # surface green function
        g_bulk = np.linalg.solve(e - epsilon, identity)  # bulk green function
    except np.linalg.LinAlgError:
        if diverged: raise _diverged(diverged,energy,delta)
        raise
    if truncate: return g_bulk,g_surf # deliberately truncated
    # the decimation is not unconditionally accurate, check it
    return _fix_green_renormalization(g_bulk,g_surf,intra,inter,e,
                                      numba=False)

def green_renormalization_jit(intra,inter,energy=0.0,delta=None,
                              nite=None,error=None,**kwargs):
    """Numba-compiled twin of green_renormalization_python. `nite` and
    `error` mean exactly what they mean there -- a truncated decimation and
    a convergence threshold -- and used to be recomputed here instead of
    being honoured, so the two backends answered different questions."""
    intra = algebra.todense(intra)*(1.0+0j)
    inter = algebra.todense(inter)*(1.0+0j)
    delta = lead_delta(intra,inter,delta)
    # same convergence criterion as green_renormalization_python, so this
    # path only changes speed (compiled loop), not the stopping point
    truncate,nite,error = decimation_limits(delta,nite,error)
    energyz = energy + 1j*delta
    e = np.array(np.identity(intra.shape[0]),dtype=np.complex128) * energyz
    g_bulk,g_surf,ite,status = green_renormalization_jit_core(intra,inter,e,
                                                       nite,error,truncate)
    # status 1: the couplings diverged but the onsite matrices are finite,
    # so the check below decides; 2: nothing finite left. As the Python loop
    if status==2 or (status==1 and truncate): raise _diverged(ite,energy,delta)
    if truncate: return g_bulk,g_surf # deliberately unconverged, do not fix
    # the usual case, compiled; anything else goes through the same
    # validity check as the pure Python path, so the two agree
    if status==0 and _accept_jit(g_bulk,g_surf,intra,inter,e,dyson_tolerance):
        return g_bulk,g_surf
    return _fix_green_renormalization(g_bulk,g_surf,intra,inter,e,
                                      numba=True)



## this is an optimized version
# cache=True, as on the batched twin below: compiling this kernel costs
# ~10s (numba's linalg machinery dominates it), and without a cache every
# fresh interpreter that solves a single selfenergy pays that again. It is
# also what keeps that compile off whichever call site happens to be first
# -- it used to land on whatever the profiler was pointed at.
@jit(nopython=True, cache=True)
def green_renormalization_jit_core(intra, inter, e, nite, error, truncate):
    ite = 0
    # Force C‑contiguity from the start
    alpha = np.ascontiguousarray(inter * 1.0)
    beta = np.ascontiguousarray(np.conjugate(inter).T * 1.0)
    epsilon = np.ascontiguousarray(intra * 1.0)
    epsilon_s = np.ascontiguousarray(intra * 1.0)

    n = alpha.shape[0]
    # Pre‑allocate buffers for the stacked RHS and solution
    RHS = np.empty((n, 2 * n), dtype=alpha.dtype)
    ZY = np.empty((n, 2 * n), dtype=alpha.dtype)
    status = 0 # 1: couplings diverged, onsite matrices finite
    while True:
        A = e - epsilon
        # Solve A @ [Z | Y] = [beta | alpha]
        #  → Z = A⁻¹ @ beta, Y = A⁻¹ @ alpha
        RHS[:, :n] = beta
        RHS[:, n:] = alpha
        sol = np.linalg.solve(A, RHS)          # single LU decomposition
        ZY[:, :n] = sol[:, :n]                 # Z
        ZY[:, n:] = sol[:, n:]                 # Y
        # Two matrix multiplications instead of four
        alphaZY = alpha @ ZY   # [αZ | αY]
        betaZY = beta @ ZY     # [βZ | βY]
        # Extract the needed parts (slices are views)
        alphaZ = alphaZY[:, :n]
        alphaY = alphaZY[:, n:]
        betaZ = betaZY[:, :n]
        betaY = betaZY[:, n:]
        # Update surface and bulk self‑energies
        epsilon_s = epsilon_s + alphaZ
        epsilon = epsilon + alphaZ + betaY
        # New alpha and beta – copy to ensure C‑contiguity for next iteration
        alpha = alphaY.copy()
        beta = betaZ.copy()
        ite += 1
        # a non-finite coupling stops here, as in the Python loop, and the
        # caller raises its error; the next solve used to refuse it with
        # numba's bare "Array must not contain infs or NaNs"
        if not (np.all(np.isfinite(alpha)) and np.all(np.isfinite(beta))):
            if np.all(np.isfinite(epsilon)) and np.all(np.isfinite(epsilon_s)):
                status = 1
                break
            return epsilon, epsilon_s, ite, 2
        if truncate: # fixed iteration count, no convergence test
            if ite > nite:
                break
        else:
            if np.max(np.abs(alpha)) < error and np.max(np.abs(beta)) < error:
                break
            if ite >= nite:
                break
    # Compute Green's functions using solve (avoids explicit inverse)
    I = np.eye(n, dtype=epsilon.dtype)
    g_surf = np.linalg.solve(e - epsilon_s, I)
    g_bulk = np.linalg.solve(e - epsilon, I)

    return g_bulk, g_surf, ite, status


def green_renormalization_jit_batch(intra,inter,energies,delta=None,
                                    nite=None,error=None,strict=True,
                                    **kwargs):
    """Batched version of green_renormalization_jit: same lead (intra,
    inter fixed), many energies at once. The Sancho-Rubio iteration is
    completely independent across energies (only the starting `intra`,
    `inter` are shared), so this is an embarrassingly parallel batch,
    computed with a numba `prange` loop (see
    green_renormalization_jit_batch_core) instead of one Python-level call
    per energy. Useful when the same lead's selfenergy is needed at many
    energies at once, e.g. every Floquet sideband of a fixed quasienergy
    in keldyshtk/current.py -- it amortizes the numba/LAPACK call overhead
    across the whole batch and runs the sidebands over multiple threads.

    An energy that the lead does not resolve at this delta raises, as in
    the single-energy paths. With strict=False its matrices are NaN
    instead, for a caller that solves those energies in another way."""
    intra = algebra.todense(intra)*(1.0+0j)
    inter = algebra.todense(inter)*(1.0+0j)
    energies = np.asarray(energies,dtype=np.float64)
    delta = lead_delta(intra,inter,delta)
    # same convergence criterion as green_renormalization_python/_jit, so
    # this path only changes speed, not the stopping point
    truncate,nite,error = decimation_limits(delta,nite,error)
    with _batch_lock: # workqueue is not threadsafe -- see _batch_lock above
        # the thread count of numba is per thread, and this kernel is
        # entered from the threads of the lead builds of keldyshtk.current
        parallel.set_numba_threads()
        g_bulk,g_surf,ites,status = green_renormalization_jit_batch_core(
                intra,inter,energies,delta,nite,error,truncate)
    failed = (status==2) | ((status==1) & truncate) # nothing finite
    if strict and np.any(failed):
        k = np.argmax(failed) # the first one
        raise _diverged(ites[k],energies[k],delta)
    g_bulk[failed],g_surf[failed] = 0.,0. # NaN at the end
    if truncate: # deliberately unconverged, do not fix
        g_bulk[failed],g_surf[failed] = np.nan,np.nan
        return g_bulk,g_surf
    # same validity check as the single-energy paths; the residuals for
    # the whole batch come from one set of broadcast matrix products, and
    # only the energies that actually fail go through the (rare, slow)
    # fixed-point fallback
    res = surface_dyson_residual_batch(g_surf,intra,inter,energies,delta)
    sign = _causal_sign(intra,delta) # retarded, advanced or neither
    if sign!=0.: # the eigenvalues only where Cholesky fails
        ok = causality_ok(g_surf,sign) & causality_ok(g_bulk,sign)
    else: ok = np.ones(len(energies),dtype=bool)
    # an energy whose couplings diverged is checked by _fix_green_renormalization
    # in any case, as the single-energy paths do
    for k in np.where(((res>=dyson_tolerance) | ~ok | (status==1)) & ~failed)[0]:
        e = np.identity(intra.shape[0],dtype=np.complex128)*(energies[k]+1j*delta)
        try: gb,gs = _fix_green_renormalization(g_bulk[k],g_surf[k],intra,inter,e)
        except ValueError:
            if strict: raise
            failed[k] = True
            continue
        g_bulk[k],g_surf[k] = gb,gs
    g_bulk[failed],g_surf[failed] = np.nan,np.nan
    return g_bulk,g_surf


@jit(nopython=True,parallel=True,cache=True)
def green_renormalization_jit_batch_core(intra,inter,energies,delta,nite,
                                         error,truncate):
    nE = energies.shape[0]
    n = intra.shape[0]
    g_bulk = np.empty((nE,n,n),dtype=np.complex128)
    g_surf = np.empty((nE,n,n),dtype=np.complex128)
    ites = np.zeros(nE,dtype=np.int64) # iterations
    status = np.zeros(nE,dtype=np.int64) # 1: couplings diverged, 2: all
    for k in prange(nE): # sidebands/energies are independent -> parallel
        e = np.eye(n,dtype=np.complex128)*(energies[k]+1j*delta)
        ite = 0
        alpha = np.ascontiguousarray(inter * 1.0)
        beta = np.ascontiguousarray(np.conjugate(inter).T * 1.0)
        epsilon = np.ascontiguousarray(intra * 1.0)
        epsilon_s = np.ascontiguousarray(intra * 1.0)
        RHS = np.empty((n, 2 * n), dtype=alpha.dtype)
        ZY = np.empty((n, 2 * n), dtype=alpha.dtype)
        while True:
            A = e - epsilon
            RHS[:, :n] = beta
            RHS[:, n:] = alpha
            sol = np.linalg.solve(A, RHS)
            ZY[:, :n] = sol[:, :n]
            ZY[:, n:] = sol[:, n:]
            alphaZY = alpha @ ZY
            betaZY = beta @ ZY
            alphaZ = alphaZY[:, :n]
            alphaY = alphaZY[:, n:]
            betaZ = betaZY[:, :n]
            betaY = betaZY[:, n:]
            epsilon_s = epsilon_s + alphaZ
            epsilon = epsilon + alphaZ + betaY
            alpha = alphaY.copy()
            beta = betaZ.copy()
            ite += 1
            if not (np.all(np.isfinite(alpha)) and np.all(np.isfinite(beta))):
                if np.all(np.isfinite(epsilon)) and np.all(np.isfinite(epsilon_s)):
                    status[k] = 1 # the caller checks it
                else: status[k] = 2 # the caller raises
                break
            if truncate: # fixed iteration count, no convergence test
                if ite > nite:
                    break
            else:
                if np.max(np.abs(alpha))<error and np.max(np.abs(beta))<error:
                    break
                if ite >= nite:
                    break
        ites[k] = ite
        if status[k]==2: continue # no Green's function to build
        I = np.eye(n, dtype=epsilon.dtype)
        g_surf[k] = np.linalg.solve(e - epsilon_s, I)
        g_bulk[k] = np.linalg.solve(e - epsilon, I)
    return g_bulk, g_surf, ites, status


