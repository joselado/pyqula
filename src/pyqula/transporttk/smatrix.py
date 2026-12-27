import numpy as np
from ..green import gauss_inverse # calculate the desired green functions
from ..green import corner_blocks
from ..algebra import dagger,sqrtm

# The broadening of the leads in the S-matrix, in units of the largest
# hopping of each lead.
delta_smatrix = 1e-12

# The smallest lead broadening, in the same units, used once the lead has a
# state within about delta of the energy, as the end state of a metallic
# armchair ribbon at E=0. Its selfenergy then grows like 1/delta, and the
# central Green's function, in double precision, cancels it, so the roundoff
# grows with 1/delta. At 10 sqrt(eps) the conductance of such a ribbon is
# right to 1e-7 or better. The selfenergy itself needs more digits than that,
# see selfenergy.extended_size.
# The broadening is raised when a selfenergy is that of a state closer than
# delta_lead_state to the energy, larger than |t|^2 over delta_lead_state,
# with t the largest hopping between cells of the lead. A flat band or a
# level that the hopping between cells does not reach leaves the selfenergy
# of order one, and the broadening stays.
delta_lead_state = 10*np.sqrt(np.finfo(float).eps) # about 1.5e-7


def _max_abs(m):
    from scipy.sparse import issparse
    if issparse(m): return np.max(np.abs(m.data)) if m.nnz>0 else 0.
    return np.max(np.abs(np.asarray(m)))


def lead_units(ht):
    """The unit of energy of each lead, its largest hopping. The leads of a
    LocalProbe are the tip and the sample, those of a 2D junction Hl and Hr,
    and the right lead of a SiteJunction is Hr"""
    from .selfenergy import lead_unit
    from ..topologytk.green import scaled_energy
    if hasattr(ht,"frozen_lead"): # a LocalProbe
        return np.array([scaled_energy(h,1.) for h in (ht.lead,ht.H)])
    if ht.dimensionality==2:
        return np.array([scaled_energy(h,1.) for h in (ht.Hl,ht.Hr)])
    units = np.array([lead_unit(getattr(ht,side+"_intra"),getattr(ht,side+"_inter"))
                         for side in ("left","right")])
    if getattr(ht,"integrated_lead",False): units[1] = scaled_energy(ht.Hr,1.)
    return units


def _near_lead_state(ht,selfs):
    """Whether one of the two lead selfenergies is that of a state of the
    lead closer than delta_lead_state to the energy, see above. It is one
    value per energy when the selfenergies have an axis of energies. An
    object without lead hoppings is not checked."""
    out = False
    for (s,side,u) in zip(selfs,("left","right"),lead_units(ht)):
        inter = getattr(ht,side+"_inter",None)
        if inter is None: return False
        size = np.max(np.abs(np.asarray(s)),axis=(-2,-1))
        out = out | (size > _max_abs(inter)**2/(delta_lead_state*u))
    return out


def _lead_selfenergies(ht,energy,delta_leads,delta_max):
    """The two lead selfenergies, at the smallest broadening that actually
    resolves them, starting from the ones of delta_leads, one per lead.
    Returns them and the broadening of each lead.

    The S-matrix wants the leads evaluated as close to the real axis as
    possible: a finite broadening adds an anti-Hermitian piece to the lead
    selfenergy that is not real coupling, so Gamma = i(Sigma - Sigma^dag)
    stops being the true level width and the Fisher-Lee S-matrix stops
    being unitary -- which is why `delta_smatrix` is 1e-12 and why the
    unitarity tolerance below is tied to it.

    But that broadening is not always usable. On a lead with a state
    essentially at the evaluated energy the selfenergy grows like 1/delta,
    and the central Green's function has to cancel it with 16 digits, see
    delta_lead_state. A one-orbital chain never hits this, because it has
    no such state, which is why the clamp went unchallenged for so long.

    So the broadening is raised only as far as it has to be, and never
    past the junction's own `delta` -- the value landauer() uses. Both
    leads are raised together, each one in units of its own hopping. The
    caller ties the unitarity tolerance to whatever comes back, so a
    raised broadening loosens that check honestly instead of silently. If
    even the junction's own delta will not resolve the lead, the
    ValueError propagates: there is no answer to give."""
    import warnings
    units = lead_units(ht)
    floor = np.minimum(delta_lead_state*units,delta_max)
    ds = np.array(delta_leads,dtype=float)
    while True:
        try:
            selfs = [ht.get_selfenergy(energy,delta=d,lead=i,pristine=True)
                     for (i,d) in enumerate(ds)]
        except ValueError:
            if not np.any(ds<delta_max): raise # nothing left to try
            # escalate, bounded by the junction's delta, and at least to
            # delta_lead_state, see above
            ds = np.minimum(np.maximum(ds*100.,floor),delta_max)
            continue
        if np.any(ds<floor) and _near_lead_state(ht,selfs):
            # resolved, but too close to a state of the lead, see above
            ds = np.maximum(ds,floor)
            continue
        if np.any(ds!=delta_leads): # the S-matrix is less unitary
            warnings.warn("a state of a lead is too close to the energy for "
                "delta=%g at energy %g, or the lead is not resolved there, "
                "so the S-matrix was evaluated at "
                "delta=%g instead (the junction's own delta is %g). The "
                "Fisher-Lee S-matrix is only unitary in the limit of small "
                "lead broadening, so this result is correspondingly less "
                "unitary; the unitarity check is loosened to match."
                %(max(delta_leads),energy,max(ds),delta_max))
        return selfs[0],selfs[1],ds


def _refuse_roundoff(ht,smatrix,selfs,energy,delta):
    """Raise if the S-matrix, a matrix or its blocks, is lost to roundoff
    next to a state of a lead. The lead broadening never goes past delta,
    the one of the junction, so with a delta below delta_lead_state the central
    Green's function can lose all its digits against the selfenergy of the
    state, and a single channel can seem to conduct more than one quantum.
    What the broadenings absorb makes the eigenvalues of S S^dag smaller
    than one, and only the roundoff makes one larger. Up to an excess of
    1e-2 the conductance of a metallic armchair ribbon is right to 1e-4."""
    delta_min = np.max(delta_lead_state*lead_units(ht))
    if delta>=delta_min or not _near_lead_state(ht,selfs): return
    if np.linalg.norm(np.block(smatrix),2)**2>1.+1e-2:
        raise ValueError("the scattering matrix is lost to roundoff at "
            "energy %g and delta %g: a lead has a state essentially at that "
            "energy, and its selfenergy grows like 1/delta. Use a delta of "
            "the junction of at least %.2g, or evaluate away from that "
            "energy"%(energy,delta,delta_min))


def _is_hermitian(blocks):
    """Whether a matrix is Hermitian to 1e-8 of its largest entry, given as a
    dictionary of blocks (i,j), or cell -> hopping with the key of the
    opposite cell for the adjoint block"""
    from ..algebra import todense
    blocks = {k:np.asarray(todense(m)) for (k,m) in blocks.items()
                if m is not None}
    size = max([_max_abs(m) for m in blocks.values()]+[0.])
    for (k,m) in blocks.items():
        k2 = k[::-1] if len(k)==2 else tuple(-x for x in k)
        m2 = dagger(blocks[k2]) if k2 in blocks else 0.*m
        if _max_abs(m-m2)>1e-8*size: return False
    return True


def lossy_leads(ht):
    """Whether a lead of the junction has a gain or a loss. The sample under
    a LocalProbe is one of its two leads"""
    if hasattr(ht,"frozen_lead"): # a LocalProbe
        h = ht.H # the sample
        parts = [{(0,0):ht.lead.intra}]
        if hasattr(h,"m"): # an Embedding, and the cell with the defect
            parts.append({(0,0):h.m})
            h = h.H
        parts.append(h.get_dict())
    else: parts = [{(0,0):getattr(ht,name,None)}
                     for name in ("left_intra","right_intra")]
    return not all(_is_hermitian(p) for p in parts)


def lossy_center(ht):
    """Whether the central Hamiltonian of a junction has a gain or a loss"""
    c = getattr(ht,"central_intra",None)
    if c is None: return False # a LocalProbe has no central region
    if not isinstance(c,list): c = [[c]]
    return not _is_hermitian({(i,j):c[i][j] for i in range(len(c))
                                for j in range(len(c))})


def require_conserved_current(ht,what,center=True):
    """Raise if a gain or a loss in a lead, or in the center, creates or
    absorbs current, for a routine that takes the current of the two leads as
    the same one. what is the noun phrase the message opens with"""
    if not lossy_leads(ht) and not (center and lossy_center(ht)): return
    message = (what+" needs a conserved current, and this junction has a gain "
        "or a loss (a non-Hermitian Hamiltonian)")
    if not lossy_leads(ht) and not getattr(ht,"has_eh",False):
        message += ("; ht.landauer() gives the transmission between two "
            "normal leads with the gain or the loss in the central region")
    raise NotImplementedError(message)


def get_smatrix(ht,energy=0.0,delta=None,as_matrix=False,check=True):
    """Calculate the S-matrix of an heterostructure.

    `delta` is the broadening, and defaults to the junction's own `delta`
    attribute. Passing it explicitly is exactly equivalent to building the
    junction with that attribute: the broadening is read in several places
    below (the lead selfenergies and the central Green's function of a
    Heterostructure; for a LocalProbe the selfenergy of the probe lead and
    the bulk_delta of the sample Green's function, its central region
    carrying no broadening of its own), so an
    explicit value is applied by rebinding the attribute on a copy rather
    than threaded into each of them one by one -- threading it reached
    only the lead selfenergies, where it is clamped to delta_smatrix
    anyway, so the keyword had no effect on the answer at all.

    Two cheap perf fixes applied here (2026-07-31, no behavior change,
    verified bit-identical against the previous implementation): sqrtm(Γ_L)
    and sqrtm(Γ_R) are each computed once and reused for both blocks that
    need them (previously computed twice each), and unitarize.check_and_fix
    checks unitarity via S@S^H≈I instead of a full scipy.linalg.inv(S)
    (equivalent condition, avoids an explicit matrix inverse on every call
    since check=True is the default).

    The four corner blocks g11/g12/g21/g22 of the central Green's
    function come from one sweep over the blocks (green.corner_blocks),
    where four calls of gauss_inverse made a whole sweep each
    (bug_audit_9.md #69)."""
    if check: require_conserved_current(ht,"the scattering matrix")
    # now do the Fisher Lee trick
    if delta is not None and delta!=ht.delta: # explicit, different delta
        ht = ht.with_delta(delta) # rebind it, see the docstring above
    if hasattr(ht,"with_scattering_tip"): # a LocalProbe
        ht = ht.with_scattering_tip() # a superconducting tip is not frozen
    delta = ht.delta # the heterostructure's own delta
    # small delta is critical! But a lead whose selfenergy is an integral
    # over k (the 2D lead of a 1D to 2D junction) has no decimation that
    # goes to the real axis, its integrand has poles as narrow as the
    # broadening, so it takes the delta of the junction, as landauer does
    integrated_lead = getattr(ht,"integrated_lead",False)
    units = lead_units(ht) # the delta of each lead follows its hopping
    if integrated_lead: delta_leads = np.array([delta,delta])
    else: delta_leads = np.minimum(delta,delta_smatrix*units)
    smatrix = [[None,None],[None,None]] # smatrix in list form
    # get the selfenergies, using the same coupling as the lead
    (selfl,selfr,delta_leads) = _lead_selfenergies(ht,energy,delta_leads,delta)
    # get the central Green's function
    gmatrix = ht.get_central_gmatrix(selfl=selfl,selfr=selfr,
                                   energy=energy)
    # gamma functions
    gammar = 1j*(selfr-dagger(selfr))
    gammal = 1j*(selfl-dagger(selfl))
    # calculate the relevant terms of the Green function
    # the four corner blocks from one sweep (green.corner_blocks)
    (g11,g12,g21,g22) = corner_blocks(gmatrix)
    ######## now build up the s matrix with the fisher trick
    # left and right leads can have different dimensions, so each
    # diagonal block needs its own identity matrix
    iden11 = np.array(np.identity(g11.shape[0],dtype=complex)) # create identity
    iden22 = np.array(np.identity(g22.shape[0],dtype=complex)) # create identity
    from .selfenergy import cached_sqrtm # a quarter of a didv otherwise
    sqgl = cached_sqrtm(gammal) # only need this once
    sqgr = cached_sqrtm(gammar) # only need this once
    smatrix[0][0] = -iden11 + 1j*sqgl@g11@sqgl # matrix
    smatrix[0][1] = 1j*sqgl@g12@sqgr # transmission matrix
    smatrix[1][0] = 1j*sqgr@g21@sqgl # transmission matrix
    smatrix[1][1] = -iden22 + 1j*sqgr@g22@sqgr # matrix
    _refuse_roundoff(ht,smatrix,(selfl,selfr),energy,delta)
    if check: # check whether the matrix is unitary
        from .unitarize import check_and_fix
        # the broadening of the central cells is a sink coupled to no lead,
        # and the current lost there is given back by making the matrix
        # unitary. With an integrated lead a tolerance that follows its
        # delta would accept that loss, which is linear in delta too
        delta_check = (delta_smatrix if integrated_lead
                       else np.max(delta_leads/units))
        smatrix = check_and_fix(smatrix,error=100*delta_check)
    if as_matrix:
      smatrix = np.matrix(np.block([[np.asarray(smatrix[i][j])
                    for j in range(2)] for i in range(2)]))
    return smatrix


def _lead_selfenergies_batch(ht,energies,delta_leads,delta_max):
    """_lead_selfenergies at many energies, from the batched decimation of
    each lead: two arrays of matrices, and the broadening of each lead at
    each energy. Only an energy that a lead does not resolve at
    delta_leads, or that is too close to one of its states, goes through
    _lead_selfenergies, which raises the broadening."""
    (sl,sr) = [np.array(ht.get_selfenergy_batch(energies,lead=i,strict=False,
                        delta=d,pristine=True)) for (i,d) in enumerate(delta_leads)]
    ds = np.tile(delta_leads,(len(energies),1))
    bad = np.isnan(np.max(np.abs(sl),axis=(1,2))+np.max(np.abs(sr),axis=(1,2)))
    if np.any(delta_leads<np.minimum(delta_lead_state*lead_units(ht),delta_max)):
        bad = bad | _near_lead_state(ht,(sl,sr)) # the broadening can be raised
    for i in np.where(bad)[0]:
        (sl[i],sr[i],ds[i]) = _lead_selfenergies(ht,energies[i],delta_leads,
                                                 delta_max)
    return sl,sr,ds


def has_smatrix_batch(ht):
    """Whether get_smatrix_batch takes this junction: a 1D one between two
    leads given by their matrices, and not a LocalProbe, a 2D lead or a
    model selfenergy"""
    return (hasattr(ht,"left_intra") and ht.dimensionality==1 and
            not getattr(ht,"integrated_lead",False) and
            not ht.use_minimal_selfenergy)


def get_smatrix_batch(ht,energies,delta=None):
    """get_smatrix at many energies, as a list with one S-matrix per energy.
    The selfenergies of the leads, the corners of the Green's function and
    the square roots of the Gamma matrices are computed for all the
    energies at once. The numbers are those of get_smatrix to roundoff,
    for the junctions of has_smatrix_batch."""
    require_conserved_current(ht,"the scattering matrix")
    if delta is None: delta = ht.delta
    from ..algebra import todense
    from ..keldyshtk.current import _dense_hlist
    from ..algebratk.unitary import make_unitary
    energies = np.asarray(energies,dtype=float)
    dag = lambda m: np.conjugate(np.swapaxes(m,-1,-2))
    units = lead_units(ht)
    (sl,sr,ds) = _lead_selfenergies_batch(ht,energies,
                              np.minimum(delta,delta_smatrix*units),delta)
    # E - H - Sigma, block by block, with the energies as the first axis
    h = enlarge_hlist(ht).central_intra if ht.block_diagonal else _dense_hlist(ht)
    n = len(h)
    m = [[None]*n for i in range(n)]
    ez = energies + 1j*delta
    for i in range(n):
        d = np.asarray(todense(h[i][i]))
        m[i][i] = np.multiply.outer(ez,np.identity(d.shape[0])) - d
        if i<n-1:
            m[i][i+1] = -np.asarray(todense(h[i][i+1]))
            m[i+1][i] = -np.asarray(todense(h[i+1][i]))
    m = broaden_center(m,ht)
    m[0][0] = m[0][0] - sl
    m[-1][-1] = m[-1][-1] - sr
    (g11,g12,g21,g22) = corner_blocks(m)
    def sqrt_gamma(s):
        gamma = 1j*(s-dag(s))
        (w,v) = np.linalg.eigh((gamma+dag(gamma))/2.)
        return (v*np.sqrt(np.clip(w,0.,None))[:,None,:])@dag(v)
    (ql,qr) = (sqrt_gamma(sl),sqrt_gamma(sr))
    n0 = ql.shape[-1] # dimension of the left lead
    S = np.concatenate([
          np.concatenate([1j*ql@g11@ql - np.identity(n0),1j*ql@g12@qr],axis=2),
          np.concatenate([1j*qr@g21@ql,1j*qr@g22@qr - np.identity(qr.shape[-1])],
                         axis=2)],axis=1)
    if delta<np.max(delta_lead_state*units): # it checks nothing otherwise
        for i in range(len(S)):
            _refuse_roundoff(ht,S[i],(sl[i],sr[i]),energies[i],delta)
    # as in unitarize.check_and_fix, energy by energy
    error = np.max(np.abs(S@dag(S)-np.identity(S.shape[-1])),axis=(1,2))
    for i in np.where(error>100*np.max(ds/units,axis=1))[0]: S[i] = make_unitary(S[i])
    return [[[s[:n0,:n0],s[:n0,n0:]],[s[n0:,:n0],s[n0:,n0:]]] for s in S]


def projected_transmission(ht,energy=0.0,delta=None,left_channel=None,
                             right_channel=None):
    """The transmission of a normal junction from some channels of the left
    lead into some channels of the right one,

        T = Tr[P_r t P_l t^dag], t = s[1][0],

    with P_l and P_r projectors on the channels of each lead. None is all
    the channels of that lead, and with both at None this is the total
    transmission. The incoming and outgoing states of the S-matrix are
    those of the unit cell of each lead, so a projector is a matrix of
    that dimension, an Operator, or the name of an operator of the lead
    Hamiltonian ("up", "dn"). It has to commute with the onsite and the
    hopping matrix of its lead, so that an electron keeps its channel
    along the lead, see _channel_projector.
    With extra_delta_central, or with a gain or a loss in the central
    Hamiltonian, the current that leaves the center is not the one that
    enters, and T is the one that leaves."""
    Pl = _channel_projector(ht,left_channel,lead=0)
    Pr = _channel_projector(ht,right_channel,lead=1)
    # with a broadening, a gain or a loss of the center, the current is not
    # conserved, and the matrix is not unitary: the transmission is read from
    # it as it is
    check = getattr(ht,"extra_delta_central",0.)==0. and not lossy_center(ht)
    require_conserved_current(ht,"the transmission",center=False)
    t = get_smatrix(ht,energy=energy,delta=delta,check=check)[1][0] # left to right
    if Pl is not None: t = t@Pl
    if Pr is not None: t = Pr@t
    return np.sum(np.abs(t)**2)


def _channel_projector(ht,channel,lead=0):
    """The matrix of the projector `channel` on the channels of a lead (0
    is the left one, 1 the right one), once it is checked: a Hermitian
    projector of the dimension of the lead cell that commutes with the
    matrices of the lead. None stays None."""
    if channel is None: return None
    from ..algebra import todense
    side = ("left","right")[lead]
    if not hasattr(ht,"left_intra") or (lead==1 and
                                getattr(ht,"integrated_lead",False)):
        raise NotImplementedError("the channels of a lead are those of a 1d "
          "lead, and the "+side+" side of this junction is not one")
    if isinstance(channel,str): # an operator of the lead Hamiltonian
        channel = getattr(ht,("Hl","Hr")[lead]).get_operator(channel)
    if hasattr(channel,"get_matrix"): channel = channel.get_matrix()
    P = np.asarray(todense(channel),dtype=np.complex128)
    ms = [np.asarray(todense(getattr(ht,side+name)))
             for name in ("_intra","_inter")] # the matrices of the lead
    if P.shape!=ms[0].shape:
        raise ValueError("the projector on the channels of the "+side+" lead "
          "has shape "+str(P.shape)+", and the unit cell of that lead has "
          "dimension "+str(ms[0].shape[0]))
    if _max_abs(P-dagger(P))>1e-6 or _max_abs(P@P-P)>1e-6:
        raise ValueError("the channels of the "+side+" lead are selected by "
          "a projector, a Hermitian matrix P with P@P = P, and the matrix "
          "given is not one")
    if max(_max_abs(P@m-m@P) for m in ms)>1e-6:
        raise ValueError("the projector on the channels of the "+side+" lead "
          "does not commute with the Hamiltonian of that lead, so the lead "
          "mixes these channels with the others and their transmission is "
          "not defined")
    return P


def get_central_gmatrix(ht,selfl=None,selfr=None,energy=0.0):
    """Return the inverse of the central Green's function"""
    delta = ht.delta
    if selfl is None: selfl = ht.get_selfenergy(energy,
        delta=delta,lead=0,pristine=True)
    if selfr is None: selfr = ht.get_selfenergy(energy,
        delta=delta,lead=1,pristine=True)
    if ht.block_diagonal:
        ht2 = enlarge_hlist(ht) # get the enlaged hlist with the leads
        gmatrix = effective_tridiagonal_hamiltonian(ht2.central_intra,
                                      selfl,selfr,
                                      energy=energy,delta=delta)
    else: # not block diagonal
        gmatrix = build_effective_hlist(ht,energy=energy,delta=delta,
                                       selfl=selfl,
                                      selfr=selfr)
    return broaden_center(gmatrix,ht)


def broaden_center(m,ht):
    """The matrix E - H of the junction ht by blocks, m, with its
    extra_delta_central on the blocks of the central region: all but the
    first and the last one, which are a cell of each lead"""
    eta = ht.extra_delta_central
    if eta==0.: return m
    for i in range(1,len(m)-1):
        m[i][i] = m[i][i] + 1j*eta*np.identity(m[i][i].shape[-1])
    return m




def effective_tridiagonal_hamiltonian(intra,selfl,selfr,
                                        energy = 0.0, delta=1e-5):
    """ Calculate effective Hamiltonian"""
    if not type(intra) is list: # assume is list
        raise TypeError("the effective tridiagonal Hamiltonian takes the "
                "central part as a list of blocks")
    n = len(intra) # number of blocks
    iout = [[None]*n for j in range(n)] # empty list
    ce = energy +1j*delta # complex energy
    for i in range(n):
      # each block gets its own identity, blocks can have different sizes
      ez = np.identity(intra[i][i].shape[0],dtype=np.complex128)*ce
      iout[i][i] = ez - intra[i][i] # simply E -H
    for i in range(n-1):
      iout[i][i+1] = -intra[i][i+1] # simply E -H
      iout[i+1][i] = -intra[i+1][i] # simply E -H
    # and now the selfenergies
    iout[0][0] = iout[0][0] -selfl
    iout[-1][-1] = iout[-1][-1] -selfr
    return iout




def enlarge_hlist(ht):
    """Add a single cell of the leads to the central part"""
    # a shallow copy: below only attributes are rebound, and a deepcopy of
    # the whole junction took half of a didv on a 160-cell central region
    from copy import copy
    ho = copy(ht) # shares the leads and the blocks with ht
    if not ht.block_diagonal: # check that is in block diagonal form
        raise ValueError("enlarge_hlist needs a junction with a "
                "block-diagonal central part")
    nc = len(ht.central_intra) # number of cells in the central
    hcentral = [[None]*(nc+2) for j in range(nc+2)]
    for i in range(nc): # intraterm
      hcentral[i+1][i+1] = ht.central_intra[i][i].copy() # common
    for i in range(nc-1): # interterm
      hcentral[i+1][i+2] = ht.central_intra[i][i+1].copy() # common
      hcentral[i+2][i+1] = ht.central_intra[i+1][i].copy() # common
    # now the new terms
    hcentral[0][0] = ht.left_intra.copy() # left
    hcentral[-1][-1] = ht.right_intra.copy() # right
    if nc>0: # more than two cells in the center
        hcentral[0][1] = dagger(ht.left_coupling)*ht.scale_lc # left
        hcentral[1][0] = ht.left_coupling*ht.scale_lc # left
        hcentral[-2][-1] = ht.right_coupling*ht.scale_rc # right
        hcentral[-1][-2] = dagger(ht.right_coupling)*ht.scale_rc # right
    else: # no original central part
        if ht.left_coupling.shape != ht.right_coupling.shape:
            raise ValueError("No central Hamiltonian was provided, but "
                "the left and right leads have different dimensions "
                "("+str(ht.left_coupling.shape)+" vs "
                +str(ht.right_coupling.shape)+"), so their couplings "
                "cannot be averaged -- pass an explicit `central` region "
                "to bridge leads of different size")
        # here the average of the two hoppings will be performed
        # if the Hamiltonian of the scattering region is not provided
        # this may be not the optimal intuitive choice
        # perhaps square root of the product is more natural
        # gamma = sqrtm(dagger(ht.left_coupling)@ht.right_coupling)?
        hcentral[0][1] = dagger(ht.left_coupling) # left
        hcentral[1][0] = ht.left_coupling.copy() # left
        hcentral[-2][-1] += ht.right_coupling # right
        hcentral[-1][-2] += dagger(ht.right_coupling) # right
        hcentral[0][1] *= ht.scale_rc*ht.scale_lc/2. # factor 1/2 for DC
        hcentral[1][0] *= ht.scale_rc*ht.scale_lc/2. # factor 1/2 for DC
    # store in the object
    ho.central_intra = hcentral
    # and redefine the new lead couplings
    ho.right_coupling = ht.right_inter
    ho.left_coupling = ht.left_inter
    return ho # return the new heterostructure











def build_effective_hlist(ht,energy=0.0,delta=0.0001,selfl=None,selfr=None):
    """ Calculate list of effective Hamiltonian which will be inverted"""
    if (selfl is None) or (selfr is None):
        from ..heterostructures import get_surface_selfenergies
        (selfl,selfr) = get_surface_selfenergies(ht,energy=energy,delta=delta,
                        pristine=True)
    intra = ht.central_intra # central intracell hamiltonian
    if len(ht.central_intra)==0: # no central part provided
        ht.central_intra = (ht.left_intra + ht.right_intra)/2.
        print("Generating a dummy central cell, you may want to use a different geometry")
    ce = energy +1j*delta # complex energy
    idenc = np.array(np.identity(ht.central_intra.shape[0],dtype=complex))*ce
    idenl = np.array(np.identity(ht.left_intra.shape[0],dtype=complex))*ce
    idenr = np.array(np.identity(ht.right_intra.shape[0],dtype=complex))*ce
    hlist = [[None for i in range(3)] for j in range(3)] # list of matrices
    # set up the different elements
    # first the intra terms
    hlist[0][0] = idenl - ht.left_intra - selfl
    hlist[1][1] = idenc - ht.central_intra
    hlist[2][2] = idenr - ht.right_intra - selfr
    # now the inter cell
    hlist[0][1] = -dagger(ht.left_coupling)*ht.scale_lc
    hlist[1][0] = -ht.left_coupling*ht.scale_lc
    hlist[2][1] = -dagger(ht.right_coupling)*ht.scale_rc
    hlist[1][2] = -ht.right_coupling*ht.scale_rc
#    for h in hlist: print(h)
    return hlist

