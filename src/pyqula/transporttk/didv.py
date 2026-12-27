from .. import filewrite
from ..parallel import pcall
import numpy as np



def pop_temperature(kwargs):
    """The temperature of a dIdV call, zero by default, and the rest of its
    keywords.

    The temperature is `temp`; `T` and `temperature` are accepted as
    aliases, because they are how the rest of the library spells it. The
    one exception is a LocalProbe, whose `T` is
    its probe transparency: LocalProbe.didv/didv_curve take that argument
    themselves, so it never reaches this alias loop."""
    from ..utilities import rename_kwarg
    if kwargs.get("temp",0.) is None: # not given
        kwargs = {k:v for (k,v) in kwargs.items() if k!="temp"}
    for alias in ["T","temperature"]:
        kwargs = rename_kwarg(kwargs,alias,"temp")
    kwargs = dict(kwargs)
    temp = kwargs.pop("temp",None)
    return (0. if temp is None else temp),kwargs


def generic_didv(self,energies=None,**kwargs):
    """The dIdV at the bias `energy`, a number, or at every bias of the
    array `energies`, see didv_curve, at the temperature `temp` (see
    pop_temperature)."""
    if energies is not None: # one value per energy
        if "energy" in kwargs:
            raise TypeError("didv takes a single bias in energy or an array "
                    "of them in energies, not both")
        return didv_curve(self,energies,**kwargs)
    temp,kwargs = pop_temperature(kwargs)
    if temp==0.: return zero_T_didv(self,**kwargs) # zero temperature
    else: # finite temperature
        return finite_T_didv(self,temp=temp,**kwargs)

from .thermaldidv import finite_T_didv

def zero_T_didv(self,delta=None,**kwargs):
    """Zero temperature dIdV"""
    if delta is None: delta = self.delta # set the own delta
    if self.dimensionality==1: # one dimensional
        return zero_T_didv_1D(self,delta=delta,**kwargs)
    elif self.dimensionality==2: # two dimensional
        return zero_T_didv_2D(self,delta=delta,**kwargs)
    else:
        raise NotImplementedError("the dIdV is only implemented for 1d and 2d "
                "junctions")





def zero_T_didv_1D(self,energy=0.0,delta=None,**kwargs):
    """Wrapper for the dIdV in one dimension"""
    if delta is None: delta = self.delta # set the own delta
    if not self.dimensionality==1: # only for one dimensional
        raise ValueError("zero_T_didv_1D is only for 1d junctions")
    return didv(self,energy=energy,delta=delta,**kwargs)

def zero_T_didv_2D(self,energy=0.0,delta=None,nk=None,
                   imode=None,**kwargs):
    """The dIdV of a 2D junction, the average over the transverse momentum
    k of the dIdV of the 1D junctions self.generate(k). `imode` and `nk`
    select the average, see kaverage.k_average."""
    if delta is None: delta = self.delta # set the own delta
    if not self.dimensionality==2: # only for two dimensional
        raise ValueError("zero_T_didv_2D is only for 2d junctions")
    print("Computing",energy)
    # self.generate(k) takes the broadening and the coupling scales
    # (scale_lc, scale_rc) of this junction, see builder.junction_at_k.
    # The k-independent parts of the slices are prepared once for the
    # whole integral, and when the two 2D leads are not both
    # superconducting no slice is either, so method="auto" is "smatrix" at
    # every k, decided here once instead of reading the pairing at each k
    from .builder import PreparedSlices
    from .kaverage import k_average
    prepared = PreparedSlices(self)
    if (kwargs.get("method","auto")=="auto" and
            not _both_leads_superconducting(self)):
        kwargs["method"] = "smatrix"
    f = lambda k: self.generate(k,prepared=prepared).didv(energy=energy,
                                                   delta=delta,**kwargs)
    return k_average(f,nk=nk,imode=imode,what="the dIdV at energy %g"%energy)



from .smatrix import get_smatrix,projected_transmission,lead_units
from .. import algebra
from ..topologytk.green import scaled_energy



# a smaller pairing counts as none, in units of the largest hopping
pairing_threshold = 1e-6

def _lead_pairing(h):
    """The pairing amplitude of a lead Hamiltonian, its largest matrix
    element between an electron and a hole. It is 0 for a lead without
    pairing, also when it is written in the Nambu basis, e.g. via
    turn_nambu()."""
    if h is None or not getattr(h,"has_eh",False): return 0.
    out = 0.
    for m in h.get_multihopping().get_dict().values():
        m = np.abs(np.asarray(algebra.todense(m)))
        e = np.arange(len(m))%4<2 # the electrons, two of the four components
        out = max(out,np.max(m[e][:,~e]),np.max(m[~e][:,e]))
    return out if out>=scaled_energy(h,pairing_threshold) else 0.


def _lead_is_superconducting(h):
    """Whether a lead Hamiltonian carries a pairing, see _lead_pairing"""
    return _lead_pairing(h)>0.


def smallest_scale(ht,hopping,pairing):
    """The smallest energy scale of the leads of ht: hopping times the largest
    hopping of each lead and pairing times the pairing of each
    superconducting one. A numerical energy that follows it is right in any
    unit of energy, and it stays below a small gap"""
    if _is_localprobe(ht): leads = (ht.lead,ht.H)
    else: leads = (getattr(ht,"Hl",None),getattr(ht,"Hr",None))
    pairings = [p for p in map(_lead_pairing,leads) if p>0.]
    return min([hopping*np.min(lead_units(ht))]+[pairing*p for p in pairings])


def voltage_step(ht,voltage):
    """The default step of the finite difference of keldysh_didv, 1e-2 of
    the voltage. Close to zero voltage it has a floor, 1e-2 of the smaller
    pairing of the two leads and at most 1e-3 times their hopping, so
    that the step stays well below the gap whatever the unit of energy."""
    floor = smallest_scale(ht,1e-3,1e-2)
    return max(abs(voltage)*1e-2,floor)


def _is_localprobe(ht):
    from .localprobe import LocalProbe
    return isinstance(ht,LocalProbe)


def _lead_matrices_superconducting(intra,inter):
    """Whether a lead given only by its two matrices has pairing: the
    electron-hole blocks of the onsite and of the inter-cell matrix,
    relative to the size of those matrices, so that a pairing on the
    bonds (p-wave, d-wave) and a weak pairing both count"""
    from ..superconductivity import get_eh_sector
    ms = [algebra.todense(m) for m in (intra,inter)]
    scale = max(np.max(np.abs(m)) for m in ms)
    if scale==0.: return False
    eh = max(np.max(np.abs(get_eh_sector(m,i=i,j=j)))
             for m in ms for (i,j) in ((0,1),(1,0)))
    return eh>1e-10*scale


def _is_superconducting_lead(ht,side):
    """Whether the left or the right lead of ht carries a pairing. The
    lead Hamiltonian, stored as Hl and Hr by heterostructures.build and as
    lead and H by a LocalProbe, whose left lead is the tip, is
    read with _lead_is_superconducting, which reads every hopping;
    a junction without it is read from its lead matrices"""
    (left,right) = ("lead","H") if _is_localprobe(ht) else ("Hl","Hr")
    h = getattr(ht,left if side=="left" else right,None)
    if h is not None:
        return _lead_is_superconducting(h)
    return _lead_matrices_superconducting(getattr(ht,side+"_intra"),
                                          getattr(ht,side+"_inter"))


def normal_lead(ht):
    """The index of the normal lead of ht, 0 for the left one and 1 for the
    right one, the left one when both are normal. The choice used to read
    the onsite pairing of the left lead alone, so a lead with its pairing
    on the bonds (px) on the left was taken as the normal one, and the
    conductance of a P-N junction was 6.6e-12 where the N-P one is 4
    (bug_audit_12.md #14)"""
    if not _is_superconducting_lead(ht,"left"): return 0
    if not _is_superconducting_lead(ht,"right"): return 1
    raise ValueError("the normal-lead reflection matrix needs one of the "
            "two leads to be normal, and both of them are superconducting")


def get_reflection_normal_lead(ht,s):
    """The reflection matrix of the normal lead, see normal_lead"""
    i = normal_lead(ht)
    return s[i][i]


def _both_leads_superconducting(ht):
    """Whether `ht` is a two-lead heterostructure (Heterostructure.Hl/Hr
    set by heterostructures.build) with both leads superconducting, or a
    LocalProbe whose probe (`ht.lead`) and sample (`ht.H`) are both
    superconducting -- the case where the Floquet-Keldysh formalism
    applies."""
    if _is_localprobe(ht):
        return _lead_is_superconducting(ht.lead) and _lead_is_superconducting(ht.H)
    if not (hasattr(ht,"Hl") and hasattr(ht,"Hr")): return False
    return _lead_is_superconducting(ht.Hl) and _lead_is_superconducting(ht.Hr)


didv_epsrel = 1e-2 # largest relative change of keldysh_didv that its default
                   # step may show when it is halved


def keldysh_didv(ht,voltage=0.0,delta=None,dv=None,use_qtci=False,
                  use_aaa=False,**kwargs):
    """Zero/finite-bias differential conductance dI/dV at bias `voltage`,
    obtained as a central finite-difference derivative of the
    Floquet-Keldysh DC current (Heterostructure.get_dc_current), see
    keldyshtk/current.py and San-Jose, Cayao, Prada, Aguado, NJP 15, 075019
    (2013). The step of the derivative is `dv`. By default it is 1e-2 of
    the voltage with a floor set by the pairing, see voltage_step, and it
    is checked: close to V=2 Delta/n the current has a structure as narrow
    as the broadening `delta`, or as delta over a few, and a wider step
    averages over it (0.80 instead of 0.57 at V=Delta/2 for two s-wave
    chains with delta=Delta/100). So the derivative is taken again with
    half the step, and where the two differ by more than didv_epsrel it is
    taken with a tenth of delta, or a hundredth of the step if that is
    larger, the limit of double precision for a current with a finite
    tolerance, and never with more than half the step. The check is one
    more pair of currents at a known number of sidebands, 1.5 to 2 times
    the cost. It is left out below one step from zero voltage, and with an
    explicit `dv`, which is used as given. It cannot see a change below
    the floor of the current, about 1e-9 in the conductance for the
    default step.
    At a finite `temperature` the step is at most a tenth of it, since a
    wider one smears the thermal structure. The sidebands of the smaller of
    the two voltages reach the thermal quasiparticles too (keldyshtk.
    current.thermal_nmax), and their number goes as one over that voltage,
    so by default neither of the two is closer to zero than the step, or
    than half of the bias. The conductance at zero bias between two equal
    gaps depends on the step: it grows at least as the logarithm of one
    over the voltage, cut only by the broadening. The default is
    [I(dv)-I(-dv)]/(2 dv) with dv=1e-2 of the smaller gap. It takes
    (gap+7*temperature)/dv sidebands and more, tens of seconds for a chain.
    The derivative divides the error of the current by the step, so a
    smaller step comes with a tolerance `tol` smaller by the same factor.
    Supported for two-lead heterostructures with no explicit central
    region (heterostructures.build(h1,h2)), and for a LocalProbe
    (transporttk.localprobe.LocalProbe) whose probe lead is itself
    superconducting -- the probe and the sample site it couples to play
    the role of the two leads.

    `use_aaa=True` (NOT the default -- see dc_current's own
    selfenergy_method docstring for why) builds one aaatk.selfenergy_aaa.
    SelfenergyAAA interpolant per lead (see keldyshtk.current.
    build_selfenergy_aaa) once here, covering both voltage+dv and
    voltage-dv's sideband window, and shares it between the Ip and Im
    dc_current calls below instead of each independently building (and
    discarding) its own. This is a real speedup where it's accurate (see
    aaatk/selfenergy_aaa.py's module docstring), but the finite difference
    below divides by `Ip-Im`, which can be much smaller than `Ip`/`Im`
    themselves -- documentation/keldysh_sideband_decimation_plan.md found
    this amplifies AAA's per-branch error (which itself grows with the
    sideband window/nmax_max, not fully explained yet) by up to ~10x in
    the resulting dI/dV. Only turn this on if you have independently
    checked it against use_aaa=False for your own system/parameter range.

    `use_qtci=True` instead builds a qtcitk.selfenergy_qtci.SelfenergyQTCI
    interpolant the same way (overrides `use_aaa`). Kept for comparison/
    debugging only -- measured NOT to help for a LocalProbe's Sancho-Rubio
    self-energy (see qtcitk.selfenergy_qtci's module docstring for the
    benchmark).

    Ip and Im also share one converged adaptive-nmax value: the one at the
    larger voltage runs dc_current's normal adaptive nmax search, then the
    other is solved once at that same nmax (dc_current's fixed_nmax), or at
    a finite temperature with more sidebands where its voltage is more than
    1.5 times smaller, instead of re-running its own
    independent search. `voltage+dv` and `voltage-dv` differ by only `2*dv`
    (~1-2% of voltage), so they converge at the same nmax in practice --
    skipping Im's own search avoids redoing ~O(log nmax_max) redundant
    chain re-solves, and differencing two same-nmax evaluations also
    cancels systematic truncation error that could otherwise show up as
    numerical noise in the derivative (see documentation/
    keldysh_sideband_decimation_plan.md). Only applies when the caller
    hasn't already fixed nmax explicitly (an explicit `fixed_nmax` in
    kwargs is left untouched, applying identically to both Ip and Im, same
    as passing it straight to dc_current would)."""
    from ..keldyshtk.current import (dc_current, build_selfenergy_qtci,
                                      build_selfenergy_aaa)
    from ..keldyshtk.current import _quadrature_epsabs, largest_nmax
    temperature = kwargs.get("temperature",0.)
    refine = dv is None # an explicit step is the choice of the caller
    dv0 = voltage_step(ht,voltage) if dv is None else dv
    if dv is None:
        dv = dv0
        if temperature>0.: # keep the two voltages away from zero
            dv = min(dv0,0.1*temperature)
            dv = dv+abs(voltage) if abs(voltage)<=dv else min(dv,
                                                         abs(voltage)/2.)
    # Only auto-build a shared interpolant if the caller hasn't already
    # passed their own selfenergy_qtci -- otherwise this would silently
    # discard it in favor of a freshly built one every time, defeating the
    # explicit-override escape hatch documented above and in dc_current.
    tol = kwargs.pop("tol",_dc_current_tol())
    def largest():
        """The sidebands of an interpolant that covers every current here"""
        return largest_nmax(ht,abs(voltage)+dv,kwargs.get("nmax_max"),
                            temperature,tol)
    if "selfenergy_qtci" not in kwargs:
        if use_qtci:
            kwargs["selfenergy_qtci"] = build_selfenergy_qtci(
                    ht, abs(voltage)+dv, largest(), delta=delta)
        elif use_aaa:
            shared = build_selfenergy_aaa(ht, abs(voltage)+dv, largest(), delta=delta)
            if all(s.converged for s in shared.values()):
                kwargs["selfenergy_qtci"] = shared
    nmax = kwargs.pop("fixed_nmax",None)
    explicit = nmax is not None # the number of sidebands of the caller
    sign = -1. if voltage<0. else 1. # the first voltage is the larger one
    def slope(h,nmax):
        """The central difference with the step h, and its sidebands"""
        kw = dict(kwargs,delta=delta,tol=tol*min(1.,h/dv0))
        v1,v2 = voltage+sign*h,voltage-sign*h
        I1,nmax = dc_current(ht,v1,fixed_nmax=nmax,return_nmax=True,**kw)
        n2 = nmax
        if (temperature>0. and not explicit
                and abs(v2)>kw["tol"]*abs(v1)): # its current counts
            # the same energy at a voltage much closer to zero
            ratio = abs(v1/v2)
            if ratio>1.5:
                n2 = min(int(np.ceil(nmax*ratio)),largest_nmax(ht,v2,
                               kw.get("nmax_max"),temperature,kw["tol"]))
        I2 = dc_current(ht,v2,fixed_nmax=n2,**kw)
        return sign*(I1-I2)/(2*h),nmax
    G,nmax = slope(dv,nmax)
    if refine and abs(voltage)>dv: # is this step small enough?
        Gh = slope(dv/2.,nmax)[0]
        noise = 10*_quadrature_epsabs(voltage)/dv # floor of the current
        if abs(Gh-G)>didv_epsrel*abs(Gh)+noise:
            if delta is None: delta = ht.delta
            G = slope(min(max(delta/10.,dv/100.),dv/2.),nmax)[0]
    return G


def _dc_current_tol():
    """The default tolerance of keldyshtk.current.dc_current, read from
    its signature rather than repeated here"""
    from inspect import signature
    from ..keldyshtk.current import dc_current
    return signature(dc_current).parameters["tol"].default


def didv(ht,energy=0.0,delta=None,opl=None,opr=None,
         method="auto",**kwargs):
    """Calculate differential conductance.

    `method` selects the transport formalism used:
      - "smatrix": zero-temperature scattering-matrix (Landauer/BTK)
        conductance (the BdG smatrix formula is used automatically when
        `ht.has_eh` is True). For a LocalProbe with a normal tip this
        evaluates the tip's self-energy frozen at absolute energy 0 (a
        grounded, wide-band tip) and drops the entire bias across the
        sample. A superconducting tip on a normal sample is evaluated
        at the energy itself, see btk_probabilities.
        With an extra_delta_central some current is lost in the center, and
        the scattering matrix is made unitary, which gives it back to the
        leads: the result is the conductance of a center that conserves
        the current, and not the transmission of landauer.
      - "keldysh": Floquet-Keldysh dI/dV, see `keldysh_didv`. Only valid
        for a two-lead heterostructure with no explicit central region and
        both leads superconducting, or a LocalProbe with a superconducting
        probe and sample.
      - "auto" (default): "keldysh" if both leads of `ht` are
        superconducting, otherwise "smatrix" -- this matches the physical
        case each method is built for (Keldysh MAR/Josephson physics needs
        two superconducting leads; a single/no superconducting lead is
        already handled exactly by the smatrix formula).

    For a LocalProbe, forcing method="keldysh" where "auto" would pick
    "smatrix" (i.e. a normal, or negligibly-paired, probe lead) *is*
    consistent with the "smatrix" result: keldyshtk.current.
    _prepare_bias_target grounds a normal probe, its last cell and its
    self-energy at absolute energy 0, as "smatrix" does, so the slope of
    the current is the "smatrix" conductance at every bias, up to the
    finite difference and terms of order delta. A grounded tip is the
    wide-band limit of a tip that is biased rigidly with its bands: for a
    plain 1D chain as the tip the two currents differ by a fraction of a
    percent at a bias of 0.3 (tests/keldysh/test_localprobe_keldysh.py).

    Do NOT extend that expectation to a two-lead Heterostructure or to a
    LocalProbe whose probe genuinely is superconducting: `dc_current`
    there evaluates the probe's self-energy at each Floquet sideband's
    actual (non-frozen) energy -- letting it float with the bias like a
    second, comparable electrode is required for correct AC-Josephson/MAR
    physics through the probe's own gap (grounding it instead pins every
    evaluation at that gap's center, confirmed to suppress the current by
    over an order of magnitude for examples/transport/
    decay_constant_keldysh's parameters) and for a Heterostructure's
    validated normal-normal rigid-bias reduction (tests/keldysh/
    test_normal_junction_gauge_invariance.py). Forcing method="keldysh"
    there where "auto" would pick "smatrix" computes a genuinely
    different bias convention (confirmed to disagree by a non-vanishing
    O(1) factor, e.g. ratio 1.18-1.24 well above the gap, as the extra
    lead's pairing amplitude is taken to zero), not an approximation of
    it. The factor is not close to one in general: "smatrix" keeps the
    bands of both leads fixed and reads both of them at +energy, while
    "keldysh" raises the bands of the left lead by the voltage, so a peak
    of the left lead at the energy E appears at V=-E and one of the right
    lead at V=E. With a left lead whose bands are not symmetric around the
    Fermi level the curve of "keldysh" is then turned around with respect
    to the one of "smatrix", and "auto" goes from one to the other when
    the second lead gets a pairing. Forced sub-gap comparisons are further
    complicated by a real physical (not numerical) effect: any nonzero pairing, however
    small, opens a hard gap exactly at the Fermi level, which
    `dc_current`'s quasienergy integral always samples (it starts at 0),
    so its zero-pairing limit there does not equal the exactly-normal
    self-energy either.

    `opl` and `opr` are projectors on some channels of the left and of the
    right lead, of a junction with normal leads: the result is then the
    transmission from the first ones into the second ones, see
    smatrix.projected_transmission.

    Both methods take the current of the two leads as the same one, so a
    lead, a sample or a central region with a gain or a loss raises
    NotImplementedError. Only with opl or opr can the central region have
    them, since the transmission is then read from the scattering matrix as
    it is.

    `energy` is a single bias. For an array of them see didv_curve."""
    if method=="auto":
        method = "keldysh" if _both_leads_superconducting(ht) else "smatrix"
    if method not in ("smatrix","keldysh"):
        raise ValueError("Unknown didv method '"+str(method)+"', expected"
                          " 'auto', 'smatrix' or 'keldysh'")
    if opl is not None or opr is not None: # channel-resolved
        if ht.has_eh or method=="keldysh":
            raise NotImplementedError("the projectors opl and opr select "
              "the channels of the transmission between two normal leads; "
              "they are not implemented for a junction in the Nambu basis, "
              "where Andreev reflection carries current too, nor for "
              "method='keldysh'")
    if method=="keldysh":
        return keldysh_didv(ht,voltage=energy,delta=delta,**kwargs)
    # component is the only option of the scattering matrix, and only with
    # electrons and holes. The options of the Keldysh solver are inert
    # here, since a sweep sets them for whichever method "auto" picks (the
    # two branches of get_kappa, didv_curve). Anything else is a keyword
    # that nobody reads
    known = ("component",) if ht.has_eh else ()
    unknown = [k for k in kwargs if k not in known+_keldysh_keywords()]
    if len(unknown)>0:
        raise TypeError("unexpected keyword argument(s) "
          +str(sorted(unknown))+" for didv with method='smatrix' on a "
          +("junction in the Nambu basis" if ht.has_eh else
            "normal (non-superconducting) heterostructure"))
    if ht.has_eh: # for systems with electons and holes
        return didv_BdG(ht,energy=energy,delta=delta,
                        component=kwargs.get("component"))
    if opl is not None or opr is not None: # projected on some channels
        return projected_transmission(ht,energy=energy,delta=delta,
                                      left_channel=opl,right_channel=opr)
    s = get_smatrix(ht,energy=energy,delta=delta) # get the smatrix
    return conductance(ht,s)


def conductance(ht,s,component=None):
    """The conductance of a junction from its scattering matrix s: the
    transmission between two normal leads, or in the Nambu basis the
    `component` of the BTK conductance, see didv_BdG"""
    if ht.has_eh:
        if component not in didv_BdG_components:
            raise ValueError("unknown component '"+str(component)+"' for the "
                    "BdG dIdV; the accepted ones are "
                    +", ".join(map(repr,didv_BdG_components))
                    +" (None is the full current)")
        Reh,Te = btk_probabilities(ht,s)
        if component is None: return 2*Reh + Te # the full current
        elif component=="electron": return Te # electron conductance
        else: return 2*Reh # hole conductance
    # Tr(t^dag t), which by unitarity is N - Tr(r^dag r). It is a sum of
    # squares, so a tunnel conductance has all its digits, and the thermal
    # average can resolve it, where the difference loses them against N
    return np.sum(np.abs(np.asarray(s[0][1]))**2)


def didv_batch(ht,energies,delta=None,component=None):
    """didv with the scattering matrix at many energies, for the junctions
    of smatrix.has_smatrix_batch"""
    from .smatrix import get_smatrix_batch
    if ht.has_eh: # the normal lead is the same at every energy
        from copy import copy
        ht,i = copy(ht),normal_lead(ht)
        ht.get_reflection_normal_lead = lambda s: s[i][i]
    return np.array([conductance(ht,s,component=component)
                       for s in get_smatrix_batch(ht,energies,delta=delta)])


def _keldysh_keywords():
    """The options of the Floquet-Keldysh dIdV, read from the signatures of
    keldysh_didv and of dc_current, where it sends the ones it does not
    use"""
    from inspect import signature
    from ..keldyshtk.current import dc_current
    names = [n for f in (keldysh_didv,dc_current)
               for n in signature(f).parameters]
    return tuple(n for n in names if n not in ("ht","voltage","kwargs"))


def didv_curve(ht, energies, **kwargs):
    """Convenience wrapper: dI/dV evaluated over an array of energies, in
    parallel (see parallel.pcall) -- the array-native equivalent of the
    `[ht.didv(energy=e) for e in es]` loop every example in this repo uses.
    `HT.didv(energies=...)` (note the plural, distinct from and mutually
    exclusive with its scalar `energy=...`) dispatches straight here.
    Routed through `generic_didv`
    per energy (like `Heterostructure.didv`/`LocalProbe.didv` themselves)
    rather than the bare method-selecting `didv()`, so an unspecified
    `delta` still defaults to `ht.delta` and a `temp` kwarg still reaches
    `finite_T_didv` correctly, matching those methods' own conventions.

    If the sweep resolves to the Keldysh path (see `method` below), this
    builds ONE shared AAA self-energy interpolant up front (keldyshtk.
    current.build_shared_selfenergy), sized to cover every energy in
    `energies`, and reuses it for every keldysh_didv call in the sweep --
    mirroring keldyshtk.current.iv_curve's own sharing (a `dc_current`
    sweep), extended here to a `didv` sweep. `use_aaa` defaults to `True`
    HERE (opposite of a single `didv`/`keldysh_didv` call's own default),
    since an energy sweep is exactly the workload the AAA build cost is
    meant to amortize -- a raw loop of `didv(energy=e, use_aaa=True)`
    calls, by contrast, builds (and discards) an independent interpolant
    at every single energy, since keldysh_didv's own sharing is scoped to
    just its own Ip/Im pair within one call -- expensive (each build alone
    can cost several to tens of seconds, see aaatk/selfenergy_aaa.py), and
    exactly the trap this function exists to avoid. Pass
    `use_aaa=False` explicitly to opt back out. Skipped if the caller
    already passed `selfenergy_qtci` explicitly (an explicit opt-out, so
    building a shared fit here would silently override the caller's own
    choice) -- matching `iv_curve`'s own behavior, or if the shared fit
    doesn't converge within budget (falls back to `use_aaa=False`
    automatically). Only applies at `temp=0` (the default): a finite-`temp`
    sweep goes through `finite_T_didv` at every energy independently, each
    with its own internal thermal-quadrature sharing already, a separate
    concern from sharing across THIS function's energy array.

    `method="auto"` (the default, matching `didv`'s own default) is
    resolved once, up front, from `ht` alone rather than per energy: the
    same physical system is being swept over energy, so the keldysh-vs-
    smatrix choice cannot differ from one energy to the next."""
    temp, kwargs = pop_temperature(kwargs)
    method = kwargs.pop("method", "auto")
    if method == "auto":
        method = "keldysh" if _both_leads_superconducting(ht) else "smatrix"
    if (method == "keldysh" and temp == 0.
            and "selfenergy_qtci" not in kwargs
            and kwargs.get("use_aaa", True) and len(energies)):
        from ..keldyshtk.current import build_shared_selfenergy
        emax = max(abs(e) for e in energies)
        shared = build_shared_selfenergy(ht, emax,
                                          nmax_max=kwargs.get("nmax_max"),
                                          delta=kwargs.get("delta"),
                                          dv=kwargs.get("dv"))
        if shared is not None:
            kwargs["selfenergy_qtci"] = shared
    return np.array(pcall(lambda e: generic_didv(ht, energy=e, temp=temp,
                                                   method=method, **kwargs),
                           energies))


def didv_kmap(self,kpath=None,energies=None,
           write=None,**kwargs):
    """Compute the momentum-resolved dIdV"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    if self.dimensionality!=2:
        raise NotImplementedError("the k-resolved dIdV is only "
                "implemented for 2d junctions")
    from .builder import PreparedSlices
    prepared = PreparedSlices(self) # the k-independent part, built once
    if (kwargs.get("method","auto")=="auto" and
            not _both_leads_superconducting(self)):
        kwargs["method"] = "smatrix" # as auto picks at every k
    def fun(k,e):
        HT1 = self.generate(k,prepared=prepared) # generate heterostructure
        return HT1.didv(energy=e,**kwargs)
    if kpath is None: kpath = np.linspace(0.,1.,40)
    if energies is None: energies = np.linspace(-1.0,1.,40)
    energies = np.array(energies) # a list is accepted too
    from ..parallel import pcall
    kout,eout,dout = [],[],[]
    ds = pcall(lambda k: [fun(k,e) for e in energies],kpath) # call in parallel
    for (k,d) in zip(kpath,ds): # loop over kpoints
        kout = np.concatenate([kout,energies*0.+k]) # store kpoint
        eout = np.concatenate([eout,energies]) # store energies
        dout = np.concatenate([dout,d]) # store DOS
    if write:
        np.savetxt("DIDV_MAP.OUT",np.array([kout,eout,dout]).T)
    return (kout,eout,dout)





def didv_BdG(ht,energy=0.0,delta=None,component=None):
    """Calculate differential conductance in the presence of e-h.

    `component` selects which part of the current is returned: None (the
    default) gives the full BTK conductance, "electron" the normal
    transmission and "hole"/"Andreev" the Andreev one.

    `delta` defaults to the junction's own broadening, as get_smatrix
    does (didv itself always passes one down explicitly)."""
    # delta used to be declared here and never forwarded, unlike the
    # normal branch in didv above, so the broadening of a BdG junction
    # could only be set through its attribute
    s = get_smatrix(ht,energy=energy,delta=delta,check=True) # get the smatrix
    return conductance(ht,s,component=component)

didv_BdG_components = (None,"electron","hole","Andreev") # accepted by didv_BdG


def btk_probabilities(ht,s):
    """The Andreev reflection Reh = Tr(r_he^dag r_he) and the transmission
    Te = Tr(t_e^dag t_e) of the electrons coming from the normal lead of
    `ht`, given its scattering matrix `s`; the BTK conductance is
    G = 2 Reh + Te.

    S takes the incoming states (columns) to the outgoing ones (rows), so
    r_he is the hole row and electron column of the reflection, and t_e the
    electron columns of the transmission out of the normal lead: s[1][0]
    when the normal lead is the left one, s[0][1] when it is the right one.
    The electron components of a site are the first two of its four Nambu
    ones. The sums over the outgoing electrons are equal only with a
    symmetry that reverses the path, such as time reversal.

    By unitarity of S, Te = N - Ree - Reh, with N the number of electron
    channels of the lead. The two terms here are each a sum of squares, so
    that G ~ T^4 deep in a gap does not come out of a cancellation of terms
    of order one.

    The energy is that of the electrons that come from the normal lead. For
    a superconducting tip on a normal sample they are the electrons of the
    sample at the energy V above its Fermi level, the states that a tip at
    the voltage V injects into, so that didv(V) has the sign of the voltage
    of a normal tip and of get_dc_current. The bands do not move with the
    voltage here, so the tip is taken at +V too, and the current takes it
    from -V to 0. The two differ when the density of states of the tip is
    not even in the energy: 0.50 against 0.55 close to the gap edge of a tip
    with an exchange field of a third of its pairing."""
    r = ht.get_reflection_normal_lead(s) # the reflection of the normal lead
    t = s[1][0] if r is s[0][0] else s[0][1] # the transmission out of it
    rhe = ht.get_eh_sector(r,i=1,j=0) # Andreev reflection of the electrons
    te = np.asarray(t)[:,np.arange(t.shape[1])%4<2] # incoming electrons
    Reh = np.sum(np.abs(rhe)**2) # total Andreev reflection
    Te = np.sum(np.abs(te)**2) # total transmission of the electrons
    return Reh,Te
