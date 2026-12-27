# compute the kappa parameter of a heterostructure
from contextlib import contextmanager
import numpy as np
from ..parallel import pcall
from .smatrix import lead_units

def get_single(HT=None,c=1.0,energies=[0.0],**kwargs):
    """Get a single conductance"""
    HT.set_coupling(c) # scaling
    return np.array([HT.didv(energy=e,**kwargs) for e in energies]) # loop over Ts


@contextmanager
def _selfenergy_cache_scope(ht):
    """Enable LocalProbe self-energy caching (LocalProbe.reuse_selfenergy)
    for the duration of the block, restoring whatever state was there
    before on exit. Exact, not an approximation: neither selfenergy
    LocalProbe.get_selfenergy returns depends on the probe-sample coupling
    ht.T (get_central_gmatrix only ever scales the off-diagonal coupling
    block by T), so sharing them across get_conductances' two-coupling
    sweep at fixed energy changes nothing about the result -- only how
    many times the expensive Sancho-Rubio/sample-GF selfenergy solve gets
    redone (2x -> 1x per coupling sweep). `ht` types without this cache
    (e.g. Heterostructure) silently get a no-op here."""
    if not hasattr(ht,"reuse_selfenergy"):
        yield
        return
    prev_flag,prev_cache = ht.reuse_selfenergy,ht._selfenergy_cache
    ht.reuse_selfenergy = True
    ht._selfenergy_cache = {}
    try:
        yield
    finally:
        ht.reuse_selfenergy = prev_flag
        ht._selfenergy_cache = prev_cache


def secant_couplings(T):
    """The two couplings of the secant that estimates d log G / d log t
    at t=T: T*exp(-0.1) and T*exp(+0.1), centred in log t, so the error
    of the slope is of second order in the half width. The window was
    [0.9T,1.1T], of the same width but not centred, whose first-order
    error was up to 2e-2 on kappa (bug_audit_10.md, finding 8). The width
    is kept: the Keldysh and finite-temperature paths amplify the
    tolerance of their conductances by its inverse."""
    return T*np.exp(np.array([-0.1,0.1]))


def get_conductances(T=1e-2,**kwargs):
    """Compute Kappa by doing a log-log plot"""
    ts = secant_couplings(T)
    with _selfenergy_cache_scope(kwargs.get("HT")):
        Gs = np.array([get_single(c=t,**kwargs) for t in ts]) # compute conductance
    return ts,Gs

# the last broadening that zero_broadening tries, in units of the hopping of
# the leads, and the relative change of the conductances that it accepts from
# one broadening to the next
delta_kappa_min = 1e-10
tol_kappa_delta = 1e-2


def zero_broadening(conductances,HT=None,energies=[0.0],delta=None,**kwargs):
    """conductances (get_conductances or its thermal average) of the
    branch HT. When its right lead is an integrated one with pairing
    (builder.SiteJunction), they are those in the limit of a small
    broadening of that lead.

    The broadening of that lead gives it a density of states also inside a
    gap, and with it a quasiparticle current proportional to delta T^2. In
    the tunneling regime it hides the Andreev current, which goes as T^4,
    and the exponent is that of the broadening. So at each energy the
    broadening is reduced ten times at a time, from the one of the
    junction, until the conductance does not change. An explicit delta is
    used as it is."""
    if delta is not None: kwargs["delta"] = delta
    from .didv import _is_superconducting_lead
    if (delta is not None or not getattr(HT,"integrated_lead",False)
            or not _is_superconducting_lead(HT,"right")):
        return conductances(HT=HT,energies=energies,**kwargs)
    def single(energy): # the conductances at one energy
        delta = HT.delta
        delta_min = delta_kappa_min*np.min(lead_units(HT))
        ts,Gs = conductances(HT=HT,energies=[energy],**kwargs)
        while delta>delta_min:
            delta,old = delta/10.,Gs
            ts,Gs = conductances(HT=HT.with_lead_delta(delta),
                                 energies=[energy],**kwargs)
            if np.all(np.abs(Gs-old)<=tol_kappa_delta*np.abs(Gs)):
                return ts,Gs
        raise ValueError("kappa needs the conductance in the limit of zero "
            "broadening, and at energy %g and coupling T=%g it still changes "
            "at delta=%.0e, so it is a current that the broadening of the 2d "
            "lead gives; use a larger T, or give delta to keep that current"
            %(energy,kwargs.get("T",1e-2),delta))
    out = [single(e) for e in energies]
    return out[0][0],np.concatenate([Gs for (ts,Gs) in out],axis=1)


def get_power(ts,gs,energy=None):
    """Given hoppings and conductances, extract the power k of G ~ t^k.

    A negative dI/dV is physical in a junction between two
    superconductors, and the power law holds for |G|, so conductances of
    one sign are fitted through their absolute value. Conductances that
    change sign or vanish across the coupling sweep have no power law,
    and raise. A sign change happens only on the Floquet-Keldysh path,
    where it means unconverged sidebands; a conductance that is zero at
    both couplings is one that does not exist in that junction, for
    instance the Andreev part (component="hole") of the normal branch,
    which has no pairing."""
    gs = np.real(np.array(gs))
    if not (np.all(gs>0.) or np.all(gs<0.)):
        at = "" if energy is None else " at energy %g"%energy
        got = "got G=%s%s for couplings %s"%(gs,at,np.array(ts))
        if np.all(gs==0.):
            raise ValueError("kappa needs a nonzero conductance, and it is "
                +"zero at both couplings of the sweep ("+got+"), so the "
                +"conductance asked for does not flow through this "
                +"junction; with component='hole' (or 'Andreev') this is "
                +"the normal branch of kappa, which has no pairing and so "
                +"no Andreev reflection")
        raise ValueError("kappa needs a conductance of one sign at both "
            +"couplings of the sweep, "+got+"; on the Floquet-Keldysh "
            +"path this is unconverged Floquet sidebands, so use a "
            +"tighter tol or a larger nmax_max")
    p = np.polyfit(np.log(ts),np.log(np.abs(gs)),1)
    k = p[0]
    return k

def get_kappa(energy=0.0,energies=None,**kwargs):
    """Kappa at a single energy, or at each of `energies` if given.

    `energies` used to reach here only through the finite-temperature path;
    at temp=0 it was forwarded from the caller and collided with this
    function's own `energies=[energy]`, so the documented batched form
    raised a TypeError instead of returning an array."""
    if energies is None: single,energies = True,[energy]
    else:
        if energy!=0.0:
            raise ValueError("get_kappa takes either a single `energy` or "
              +"an array of `energies`, not both")
        single = False
    ts,Gs = zero_broadening(get_conductances,energies=energies,**kwargs)
    ks = []
    for (e,g) in zip(energies,Gs.T): # loop over energies
        k = get_power(ts,g,energy=e)
        ks.append(k)
    ks = np.array(ks)
    return ks[0] if single else ks # return kappa


def _with_shared_selfenergy(ht,kwargs):
    """Return kwargs with a shared AAA self-energy interpolant added,
    covering this call's `energies`, or its single `energy` (defaulting
    to 0.0), if `ht` is Floquet-Keldysh-eligible and the
    caller hasn't already supplied their own selfenergy_qtci -- otherwise
    kwargs unchanged. Building it once here, instead of letting
    get_conductances's two-coupling probe (get_single, one didv() call
    per coupling) each independently build their own default fit, is the
    same sharing _shared_selfenergy_for_branch already does for the
    finite-temperature kappa path below, applied to the zero-temperature
    one -- a smaller win (only 2 calls share one build here, versus that
    path's whole coupling/energy/thermal-quadrature sweep) but the same
    already-proven, zero-risk pattern. Only applies if the caller
    explicitly opted into selfenergy_method="aaa" (see dc_current's own
    docstring for why that's not the default -- an unresolved accuracy
    gap)."""
    if "selfenergy_qtci" in kwargs: return kwargs
    if kwargs.get("selfenergy_method") != "aaa": return kwargs
    from .didv import _both_leads_superconducting
    if not _both_leads_superconducting(ht): return kwargs
    from ..keldyshtk.current import build_shared_selfenergy
    # the window covers every energy of the call: with energies=[...] it
    # used to be sized from `energy`, 0 by default, and the fit was then
    # extrapolated far outside it (bug_audit_10.md, finding 4)
    energies = kwargs.get("energies")
    if energies is None: energies = [kwargs.get("energy",0.0)]
    emax = max(abs(e) for e in energies) if len(energies) else 0.
    shared = build_shared_selfenergy(ht,emax,nmax_max=kwargs.get("nmax_max"),
                        delta=kwargs.get("delta"),dv=kwargs.get("dv"))
    if shared is None: return kwargs
    return dict(kwargs,selfenergy_qtci=shared)


def get_kappa_ratio(HT,temp=0.,**kwargs):
    """Kappa of HT, the exponent of its conductance with the coupling T
    divided by the same exponent with the pairing removed, at a single
    `energy` (a number) or at each of `energies` (an array). A finite
    `temp` averages every conductance over the Fermi window, see
    get_kappa_finite_temperature_energies; it is dispatched here, so that
    every caller (Heterostructure, LocalProbe, DualLocalProbe,
    Embedding.get_kappa) gets it, rather than in each of them."""
    if temp: return _finite_temperature_kappa(HT,temp,**kwargs)
    # SC branch only: the normal branch below never routes through Keldysh
    # (generate_HT(...,SC=False) strips pairing), so it has no self-energy
    # interpolant to share and must keep using the caller's own kwargs
    # unchanged -- injecting the SC branch's interpolant there would hand
    # it the wrong leads' self-energy.
    ht_sc = generate_HT(HT,SC=True,**kwargs)
    ht_normal = generate_HT(HT,SC=False,**kwargs)
    # Zero-temperature, 1D LocalProbe fast path: kappa here is
    # d(log G)/d(log t), which get_kappa/get_power below estimate with a
    # 2-point secant (2 extra didv/selfenergy solves per branch). When
    # both branches are LocalProbe objects with a non-superconducting
    # probe (transporttk.kappa_jax.applicable), that derivative can be
    # computed exactly with jax.grad instead, from a single selfenergy
    # solve per branch -- see kappa_jax's module docstring for the
    # measured speedup and accuracy comparison. get_kappa_ratio_jax
    # returns None (jax unavailable, wrong case, or a solve failure) for
    # anything outside that scope, in which case the code below runs
    # exactly as before.
    if _jax_handles(kwargs):
        from .kappa_jax import get_kappa_ratio_jax
        delta = kwargs.get("delta")
        if delta is not None: # as didv(delta=...) does, see get_smatrix
            ht_sc,ht_normal = [h if delta==h.delta else h.with_delta(delta)
                                 for h in (ht_sc,ht_normal)]
        fast = get_kappa_ratio_jax(ht_sc,ht_normal,
                  energy=kwargs.get("energy",0.0),T=kwargs.get("T",1e-2))
        if fast is not None: return fast
    ks1 = get_kappa(HT=ht_sc,**_with_shared_selfenergy(ht_sc,kwargs))
    ks2 = get_kappa(HT=ht_normal,**kwargs)
    return ks1/ks2


def _jax_handles(kwargs):
    """Whether the jax path computes what the secant path would for these
    keywords: the full conductance of the scattering matrix at a single
    energy, at the coupling T and the broadening delta. Anything else
    (component=, method="keldysh", energies=, or any keyword it does not
    know) goes to the secant, which honours it; the jax path used to drop
    them in silence (bug_audit_10.md, finding 2)."""
    if kwargs.get("component") is not None: return False
    if kwargs.get("method","auto") not in ("auto","smatrix"): return False
    known = ("energy","T","delta","component","method")
    return all(name in known for name in kwargs)


def _finite_temperature_kappa(HT,temp,**kwargs):
    """get_kappa_finite_temperature_energies, with the convention of the
    zero-temperature path: a single `energy` gives a number, an array of
    `energies` an array"""
    single = "energies" not in kwargs
    energy = kwargs.pop("energy",0.0) # always pop: an explicit energy
    if single:                        # alongside energies must not be
        kwargs["energies"] = [energy] # forwarded twice further down
    elif energy!=0.0:
        raise ValueError("get_kappa takes either a single `energy` or "
              +"an array of `energies`, not both")
    out = get_kappa_finite_temperature_energies(HT,temp=temp,**kwargs)
    return out[0] if single else out


def normal_tip_is_frozen(lp):
    """Whether the tip of the normal branch of the kappa of the LocalProbe
    lp is frozen at zero energy. The two branches have to be the same
    junction, and the scattering matrix takes a superconducting tip at the
    energy itself (LocalProbe.with_scattering_tip), so the normal branch
    does too, although its tip has no pairing. Between two superconductors
    the superconducting branch is the Keldysh current, which has no
    scattering matrix to match, and the tip stays as it is in lp."""
    from .didv import _both_leads_superconducting
    if _both_leads_superconducting(lp): return lp.frozen_lead
    return lp.with_scattering_tip().frozen_lead


def generate_HT(ht,SC=True,**kwargs):
    """The superconducting (SC=True) or the normal (SC=False) branch of
    the kappa of `ht`, an object of the same kind.

    The superconducting branch is the junction itself, a copy. The normal
    branch is the same junction with the pairing removed from every block
    it holds, and nothing else changed. A junction whose pairing sits
    somewhere this cannot reach raises instead of being replaced by a
    simpler one (bug_audit_10.md, finding 1: the branches used to be
    rebuilt from the two leads only, dropping the central region,
    extra_delta_* and the central.py junction)."""
    from ..heterostructures import Heterostructure
    from .localprobe import LocalProbe
    from ..embeddingtk.kappa import DualLocalProbe
    def f(h):
        h = h.copy()
        if not SC: # remove the SC order
            h.remove_nambu()
            h.setup_nambu_spinor()
        return h
    if isinstance(ht,Heterostructure): # heterostructure type
        return _heterostructure_branch(ht,SC=SC)
    elif type(ht)==LocalProbe: # Localprobe type
        out = ht.copy() # make a copy
        # the copy must not carry the Green's functions and selfenergies
        # of the probe it was made from: with reuse_gf and a warm cache
        # the normal branch reused the superconducting Green's function,
        # and kappa came out exactly 1 (bug_audit_10.md, finding 5)
        out.gf = None
        out._selfenergy_cache = {}
        if not SC and "get_gf" in vars(out.H):
            raise NotImplementedError("the normal branch of kappa needs the "
                "sample without pairing, and the Green's function of this "
                "probe's sample is a function set on its Hamiltonian "
                "(H.get_gf), which the pairing cannot be removed from; use "
                "a DualLocalProbe with the normal Green's function, as "
                "Embedding.get_kappa does")
        out.H = f(out.H)
        out.lead = f(out.lead)
        out.normalize_lead() # f leaves the lead multicell, without inter
        if not SC: out.frozen_lead = normal_tip_is_frozen(ht)
        return out
    elif type(ht)==DualLocalProbe: # Dual Localprobe object
        if SC: return ht.SC_LP
        else: return ht.normal_LP
    else:
        raise TypeError("kappa takes a HTstructure, a LocalProbe or a "
                "DualLocalProbe")


# the matrices of a Heterostructure, every one a block of its Hamiltonian
_junction_blocks = ("left_intra","left_inter","right_intra","right_inter",
                    "left_coupling","right_coupling","central_intra")

# methods that can be replaced by a function set on the object, so that the
# matrices above no longer say everything about the junction
_junction_methods = ("get_selfenergy","get_selfenergy_batch",
                     "get_central_gmatrix")


def _without_pairing(m):
    """A block of a Nambu junction with its electron-hole entries set to
    zero. Each site carries four Nambu components, up and down electron
    then down and up hole, so an index is an electron one when it is 0 or
    1 modulo 4; the blocks can be rectangular (the couplings of a
    central.py junction), lists of lists of blocks with None between
    distant cells (a central part of several cells), dense or sparse."""
    if m is None: return None
    if isinstance(m,list): return [_without_pairing(mi) for mi in m]
    from scipy.sparse import issparse,csc_matrix
    erow = np.arange(m.shape[0])%4<2 # electron rows
    ecol = np.arange(m.shape[1])%4<2 # electron columns
    if issparse(m):
        c = m.tocoo()
        keep = erow[c.row]==ecol[c.col]
        return csc_matrix((c.data[keep],(c.row[keep],c.col[keep])),
                          shape=m.shape)
    out = m.copy()
    out[np.not_equal.outer(erow,ecol)] = 0.
    return out


def _remove_junction_pairing(ht):
    """Remove the pairing from every block of the Heterostructure ht, in
    place: the leads, the central part and the couplings, and the lead
    Hamiltonians Hl and Hr that tell whether the junction is a
    Floquet-Keldysh one. A 2D junction builds its 1D junction at each k
    from Hl, Hr, its central Hamiltonians and the coupling matrices given
    to build, so these are enough there."""
    for name in _junction_blocks:
        if hasattr(ht,name): setattr(ht,name,_without_pairing(getattr(ht,name)))
    for name in ("Hl","Hr"):
        if hasattr(ht,name): getattr(ht,name).remove_pairing()
    for hc in getattr(ht,"central_hamiltonians",[]): hc.remove_pairing()
    kwargs = getattr(ht,"build_kwargs",{}) # a 2D junction, see builder.build
    for name in ("right_coupling","left_coupling"):
        if kwargs.get(name) is not None:
            kwargs[name] = _without_pairing(kwargs[name])
    for name in ("heff","left_green","right_green"): # cached from the old blocks
        if hasattr(ht,name): setattr(ht,name,None)


def _heterostructure_branch(ht,SC=True):
    """The superconducting or the normal branch of a Heterostructure, see
    generate_HT"""
    has_eh = getattr(ht,"has_eh",None)
    if has_eh is None: has_eh = ht.Hr.has_eh # a 2D junction keeps only Hl/Hr
    replaced = [name for name in _junction_methods if name in vars(ht)]
    if not SC and has_eh and replaced:
        raise NotImplementedError("the normal branch of kappa needs this "
            "junction without pairing, and its "+", ".join(replaced)
            +" is a function set on the object, which the pairing cannot be "
            "removed from; build the normal junction yourself and take the "
            "ratio of the two get_power exponents")
    out = ht.copy()
    if not SC and has_eh: _remove_junction_pairing(out)
    return out


#### Finite-temperature kappa: same SC/normal power-law-ratio idea as
#### get_kappa_ratio above, but each conductance is thermally averaged
#### (HT.didv(temp=...), see transporttk.thermaldidv.finite_T_didv)
#### instead of computed at T=0. This used to be an unfinished stub: the
#### function below was defined twice under the same name (the second
#### definition silently shadowed the first, so calling it recursed into
#### itself forever) and the first definition called an undefined
#### get_conductances_finite_temp -- both are fixed here.

def get_conductances_finite_temp(T=1e-2,temp=1e-2,**kwargs):
    """Finite-temperature analog of get_conductances: same two-coupling
    log-log sampling used to extract the kappa power-law exponent, but
    each conductance is HT.didv(temp=temp,...) (thermally averaged)
    rather than the T=0 conductance get_conductances uses. Wrapped in the
    same _selfenergy_cache_scope as get_conductances: the probe/sample
    selfenergies LocalProbe.get_selfenergy returns still don't depend on
    the coupling T at finite temperature either (temp only changes how
    finite_T_didv's thermal quadrature *consumes* them, over a set of
    quasienergies that is itself identical for both coupling points), so
    caching them across the two-coupling sweep is exact here too -- and
    typically a bigger win, since the thermal quadrature revisits the
    same quasienergy grid ~147 times per coupling."""
    ts = secant_couplings(T)
    with _selfenergy_cache_scope(kwargs.get("HT")):
        Gs = np.array([get_single(c=t,temp=temp,**kwargs) for t in ts]) # compute conductance
    return ts,Gs


def _shared_selfenergy_for_branch(ht,energies,temp,nmax_max=None,delta=None,dv=None,
                                  tol=1e-3,**kwargs):
    """Thin wrapper around keldyshtk.current.build_shared_selfenergy,
    sized to cover every quasienergy the finite-temperature thermal
    quadrature (transporttk.thermaldidv.finite_T_didv, window
    +-thermaldidv.THERMAL_WINDOW*temp) could visit for any energy in
    `energies` -- so it can be built ONCE per SC/normal branch and shared
    across every (coupling, energy, thermal-quadrature-node) combination
    get_kappa_finite_temperature_energies evaluates for that branch,
    instead of each one rebuilding its own call-local fit. That per-call
    rebuilding is what made the un-shared, finite-temperature keldysh path
    this replaces prohibitively slow: measured to not even finish within
    several minutes at settings loose enough that the underlying
    dc_current calls hadn't converged either.

    Self-energy is purely a lead property: it does not depend on the
    inter-lead coupling (get_conductances_finite_temp scans two couplings
    via HT.set_coupling) nor on which entry of `energies` is being
    evaluated, so one interpolant sized to cover the whole sweep's energy
    range is valid for the entire calculation, not just one point of it.

    See build_shared_selfenergy's own docstring for the full None-return
    contract (not both leads superconducting, or the AAA fit didn't
    converge within budget) and for why an explicit `dv` must be honored
    here too (SelfenergyAAA enforces no domain, only warns once if a call
    pushes past the fitted window and silently extrapolates there). Like
    iv_curve, "aaa" is the default HERE (a whole
    coupling/energy/thermal-quadrature sweep is exactly the workload the
    AAA build cost amortizes over -- this is the case that made the
    un-shared, per-call-rebuilding path prohibitively slow in the first
    place, see the docstring above) -- pass selfenergy_method="direct"
    explicitly to opt back out; returns None (safe fallback to "direct")
    if the fit doesn't converge within budget, same as the
    not-both-leads-superconducting case."""
    if kwargs.get("selfenergy_method", "aaa") != "aaa": return None
    from .thermaldidv import THERMAL_WINDOW
    from ..keldyshtk.current import build_shared_selfenergy
    emax = max(abs(e) for e in energies) if len(energies) else 0.
    vmax = emax + THERMAL_WINDOW*temp
    return build_shared_selfenergy(ht,vmax,nmax_max=nmax_max,delta=delta,dv=dv,
                                   temperature=temp,tol=tol)


def get_kappa_finite_temperature_energies(HT,energies=[0.0],temp=1e-2,**kwargs):
    """Finite-temperature kappa over an array of energies: the same
    SC/normal power-law ratio as get_kappa_ratio, but every conductance
    entering the fit is thermally averaged at temperature `temp` instead
    of computed at T=0. For whichever branch (SC or normal) turns out to
    actually be superconducting -- and therefore routes through the
    expensive Floquet-Keldysh dI/dV rather than the cheap smatrix formula,
    see transporttk.didv.didv's docstring -- one AAA self-energy
    interpolant is built once up front and shared across that branch's
    whole sweep (_shared_selfenergy_for_branch) instead of being rebuilt
    from scratch at every coupling/energy/thermal-quadrature-node
    combination."""
    def branch_kappas(sc):
        ht = generate_HT(HT,SC=sc,**kwargs)
        shared = _shared_selfenergy_for_branch(ht,energies,temp,**kwargs) if sc else None
        # Only pass selfenergy_qtci when there is a real, converged
        # interpolant to share. Passing selfenergy_qtci=None explicitly
        # (rather than omitting the key) would make keldysh_didv skip its
        # own "if 'selfenergy_qtci' not in kwargs" auto-build entirely
        # (the key is present, just with value None), disabling even its
        # pre-existing per-call sharing between one didv() call's own
        # Ip/Im finite-difference pair and forcing two independent builds
        # instead of one -- strictly worse than not touching this kwarg
        # at all, which is what the non-superconducting branch (and a
        # superconducting branch whose build didn't converge) should get.
        extra = {"selfenergy_qtci": shared} if shared is not None else {}
        # dict.update, not **extra,**kwargs: if the caller already passed
        # their own selfenergy_qtci in kwargs, unpacking both would raise
        # "got multiple values for keyword argument" instead of letting
        # the freshly-built, branch-specific shared interpolant win
        call_kwargs = dict(kwargs)
        call_kwargs.update(extra)
        ts,Gs = zero_broadening(get_conductances_finite_temp,
            HT=ht,energies=energies,temp=temp,**call_kwargs)
        return np.array([get_power(ts,g,energy=e) for (e,g) in zip(energies,Gs.T)])
    ks1 = branch_kappas(True)
    ks2 = branch_kappas(False)
    return ks1/ks2

