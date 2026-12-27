import warnings
import numpy as np
from scipy.integrate import quad

thermalmode = "adaptive" # thermal mode

THERMAL_WINDOW = 20 # max |energy-energy0|/temp the thermal quad below integrates
                     # over; exposed as a module constant (rather than a
                     # value local to finite_T_didv) so other callers that
                     # need to know this function's effective energy range
                     # ahead of time (e.g. kappa.py's finite-temperature
                     # path, which builds a self-energy interpolant sized
                     # to cover it) don't have to duplicate the magic number.

def _use_batch(ht,keldysh,kwargs):
    """Whether the thermal average takes the scattering matrices of many
    energies at once: a junction of smatrix.has_smatrix_batch, with the
    options that didv_batch has"""
    from .smatrix import has_smatrix_batch
    known = ("delta","method")+(("component",) if ht.has_eh else ())
    return (not keldysh and has_smatrix_batch(ht) and
            kwargs.get("method","auto") in ("auto","smatrix") and
            all(k in known for k in kwargs))


def finite_T_didv(self,temp,energy=0.0,keldysh_thermal_mode="direct",
                  epsrel=None,**kwargs):
    """Finite temperature dIdV. `epsrel` is the relative error of the
    adaptive thermal average, 1e-5 by default. It is 1e-4 for the
    "convolution" of a Keldysh dIdV, a finite difference of two currents,
    and at least 1e-3 for the slices of a 2D junction, whose
    average over the transverse momentum has 1e-2.

    `keldysh_thermal_mode` picks how a Floquet-Keldysh-eligible junction's
    (see transporttk.didv._both_leads_superconducting) finite-temperature
    dI/dV is obtained -- it has no effect otherwise (a non-Keldysh
    junction always uses the "convolution" approach below, its only exact
    formalism-agnostic option):

    "direct" (default) evaluates keldyshtk.current.dc_current's own native
    `temperature` parameter, which broadens EACH Floquet sideband's own
    occupation by `temp` independently (see dc_current's `_fermi_scalar`/
    `_assemble_chain_jit`) -- one central-bias-difference dI/dV
    (transporttk.didv.keldysh_didv, 2 dc_current calls total) instead of
    the ~150-300 independent T=0 dc_current-pair evaluations "convolution"
    below needs (147 measured for one "adaptive"-mode call at temp=0.02).
    IMPORTANT: this is NOT simply a faster way to compute what
    "convolution" computes -- see documentation/
    keldysh_sideband_decimation_plan.md's "direct finite-T Keldysh
    evaluation" entry for why the two are structurally different
    quantities (convolution smears BIAS, which shifts every Floquet
    sideband by an n-dependent amount; direct broadens each sideband's own
    occupation by a fixed temp) and only have to agree as temp->0, not
    away from that limit. Validated against an independent
    (non-Floquet) finite-temperature Landauer reference for a
    normal-normal reduction in tests/keldysh/
    test_normal_junction_finite_temperature.py before this became the
    default. The current at a small bias needs the sidebands that reach the
    thermal quasiparticles above the gap (keldyshtk.current.thermal_nmax),
    so a dI/dV close to zero bias is the expensive one, tens of seconds for
    a chain, and its value depends on the step of the derivative, see
    keldysh_didv.

    "convolution" is the original approach (below): evaluate zero_T_didv
    at many energies within +-THERMAL_WINDOW*temp of `energy` -- all of
    them on the SAME junction, so if it is Floquet-Keldysh-eligible AND
    the caller explicitly opted into selfenergy_method="aaa" (see
    dc_current's own docstring for why that's not the default -- an
    unresolved accuracy gap), one shared AAA self-energy interpolant
    (keldyshtk.current.build_shared_selfenergy), sized to cover the whole
    window up front, is built once here and reused by every one of those
    evaluations instead of each independently building (and discarding)
    its own -- the same sharing kappa.py's _shared_selfenergy_for_branch
    already does for its own outer coupling/energy sweep, applied here to
    the window a single finite_T_didv call visits internally, with or
    without any outer sweep at all. Skipped if the caller already passed
    selfenergy_qtci explicitly, or didn't ask for
    selfenergy_method="aaa". This is also the only mode used for a
    non-Keldysh (e.g. plain "smatrix") junction, where it is the exact,
    standard thermal-broadening-of-a-T=0-characteristic-curve formula
    (transmission is temperature-independent there, unlike a Floquet
    sideband ladder)."""
    from .didv import (zero_T_didv, _both_leads_superconducting,
                       keldysh_didv)
    if keldysh_thermal_mode not in ("direct", "convolution"):
        raise ValueError("keldysh_thermal_mode must be 'direct' or "
                          f"'convolution', got {keldysh_thermal_mode!r}")
    if self.dimensionality==2:
        # the momentum outside and the energy inside: at zero temperature
        # the conductance is a sum of steps in k, which the thermal average
        # of each slice smooths, so the integral over k has few nodes
        from .builder import PreparedSlices
        from .kaverage import k_average
        prepared = PreparedSlices(self)
        nk,imode = kwargs.pop("nk",None),kwargs.pop("imode",None)
        epsrel = 1e-3 if epsrel is None else max(epsrel,1e-3)
        f = lambda k: finite_T_didv(self.generate(k,prepared=prepared),temp,
                energy=energy,epsrel=epsrel,keldysh_thermal_mode=keldysh_thermal_mode,
                **kwargs)
        return k_average(f,nk=nk,imode=imode,
                         what="the thermal dIdV at energy %g"%energy)
    # an explicit method="smatrix" asks for the scattering matrix, so the
    # direct Keldysh evaluation does not apply and the convolution below
    # is used; dc_current itself takes no method keyword
    keldysh = (kwargs.get("method", "auto") != "smatrix"
                   and _both_leads_superconducting(self))
    if keldysh_thermal_mode == "direct" and keldysh:
        kwargs.pop("method", None) # auto or keldysh, both are this branch
        delta = kwargs.pop("delta", None)
        if delta is None: delta = self.delta
        # its default voltage step follows the temperature
        return keldysh_didv(self, voltage=energy, delta=delta,
                             temperature=temp, **kwargs)

    if ("selfenergy_qtci" not in kwargs and kwargs.get("selfenergy_method") == "aaa"
            and keldysh):
        from ..keldyshtk.current import build_shared_selfenergy
        shared = build_shared_selfenergy(self, abs(energy)+THERMAL_WINDOW*temp,
                nmax_max=kwargs.get("nmax_max"), delta=kwargs.get("delta"), dv=kwargs.get("dv"))
        if shared is not None:
            kwargs = dict(kwargs, selfenergy_qtci=shared)
    if epsrel is None: epsrel = 1e-4 if keldysh else 1e-5
    if thermalmode=="adaptive":
        # G(E,T) = int dE' G(E+E',0) (-df/dE'), with the exact kernel
        # -df/dE = 1/(4T cosh^2(E/2T)); outside +-THERMAL_WINDOW*temp its
        # weight is below 1e-8
        from .fermidirac import dFDdT
        dt = THERMAL_WINDOW # max T range
        # only a relative tolerance: a tunneling conductance is small by
        # itself, and below the absolute one of scipy, 1.5e-8, the integral
        # stopped at its first nodes and missed a level narrower than their
        # distance. For a level far narrower than temp the integral can
        # still give up, with a warning
        if keldysh: # each dIdV is a finite difference of two currents
            f = lambda e: zero_T_didv(self,energy=energy+e,
                                      **kwargs)*dFDdT(e,temp=temp)
            return quad(f,-dt*temp,dt*temp,epsrel=epsrel,
                        epsabs=0.,limit=60)[0]
        if _use_batch(self,keldysh,kwargs): # many energies at once
            from .didv import didv_batch
            kw = {k:kwargs[k] for k in ("delta","component") if k in kwargs}
            g = lambda es: didv_batch(self,es,**kw)
        else: # energy by energy
            g = lambda es: np.array([zero_T_didv(self,energy=e,**kwargs)
                                     for e in es])
        # A level narrower than the distance between the nodes can fall
        # between all of them, and the error estimated from one set of nodes
        # does not see it. So every panel is confirmed by its two halves.
        # At 1e-4 a few levels still pass between both sets, and at 1e-5
        # none changed the conductance by more than 1e-3
        from ..keldyshtk.quadrature import adaptive_quad_batch
        out,error,info = adaptive_quad_batch(
                  lambda es: g(energy+es)*dFDdT(es,temp=temp),
                  -dt*temp,dt*temp,epsrel=epsrel,epsabs=0.,limit=200,
                  confirm=True,full_output=True)
        if not info["converged"]:
            warnings.warn("the thermal average of the dIdV at energy %g "
               "did not reach its relative error of %g: it is %g, with "
               "an estimated error of %g"%(energy,epsrel,out,error))
        return out
    elif thermalmode=="pm": # poor's man mode
        from .fermidirac import dFDdT
        nT = 45
        Ts = np.linspace(-4*temp,4*temp,nT)
        def f(e):
            return zero_T_didv(self,energy=energy+e,**kwargs)
        out = [f(e)*dFDdT(e,temp=temp)*temp for e in Ts]
        norm = np.sum(dFDdT(Ts,temp=temp)*temp)
        out = np.trapezoid(out)/norm
        return out
    else:
        raise ValueError("unknown thermalmode; the accepted ones are "
                "'adaptive' and 'pm'")


