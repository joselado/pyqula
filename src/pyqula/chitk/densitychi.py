import numpy as np
from .rpa import takes_mode

# density (charge) RPA response functions, the density-density analog of
# spinchi.py's spin-channel functions. The charge channel needs no special
# operator: chi_AB_RPA's default, A=B=None, already is the density-density
# response. For a normal Hamiltonian chiAB_q takes the identity, i.e. the
# per-site total-number operator via chiAB's own site projectors, which
# sum both spins (see operators.index). For a Nambu Hamiltonian it takes
# tau_z with a factor 1/2 (chiAB._nambu_factor), the charge of the BdG
# basis.
# An onsite U is dressed in the charge and the spin together, and in the
# pairing too on a Nambu Hamiltonian (chitk.channelchi, _onsite_route
# below): the charge block of that response is the derivative of the
# mean-field loop, and on a superconductor it conserves the charge. A
# Hamiltonian that is the same for the two spins, and a spinless one,
# keep the vertex of the charge alone, which is exact there.
# An interaction between sites that the mean-field loop recorded (V1, J1) is
# dressed in the pair basis with its Fock term (chitk.pairchi,
# _loop_interaction below), as the spin response does.
# Either way the result is an N-dimensional (one entry per site) matrix,
# NOT the 2N spin-orbital one scftk.spinspin._build_density_v returns for
# Hartree-Fock decoupling, so that helper cannot be reused as-is here; _density_v below
# builds the N-dimensional interaction the charge channel actually needs.


def _density_v(h,V1=0.,V2=0.,V3=0.,U=0.,Vr=None,nd=None,rcut=None):
    """Build the per-site (N-dimensional, not spin-doubled) density-density
    interaction matrix for the charge/density RPA channel.

    V1/V2/V3 (couplings between *different* sites) mean what they mean in
    Vinteraction/VJinteraction and bsetk.interaction.density_interaction:
    V_s n_i n_j for every bond <ij> of shell s, each bond counted once. The
    Hartree potential that bond puts on site i is V_s times the density of
    site j, so the kernel is V_s on the i->j entry and on the j->i entry
    alike, and on a chain V(q) = 2 V1 cos(2 pi q). They are NOT halved
    here: scftk.spinspin._build_density_v and Vinteraction store V_s/2 in
    h.V, but get_mf_normal doubles that again (see
    bsetk.interaction.bare_interaction), and a kernel built from the
    halved value put every neighbour shell into the RPA at half its
    strength (tests/chi/test_densitychi_convention.py).

    Vr(r1,r2) is taken as the interaction of the pair, as
    bsetk.interaction.density_interaction takes it, so the kernel is Vr on
    both entries. The SCF takes Vr the same way: Vinteraction/VJinteraction
    store it halved in h.V, as they store V1 (densitydensity.
    add_pair_interaction), so a Vr equal to V1 on the first shell is the
    same interaction in all three. The pair of a site with itself,
    Vr(r_i,r_i), is an onsite U = Vr(r_i,r_i), so it enters as U/2 below
    (spinful), or not at all (spinless, where it is a one-body term).

    The onsite U term needs care: U n_up n_down = (U/4)n^2 - (U/4)m_z^2
    (n = n_up+n_down, m_z = n_up-n_down) splits into a +U/4 coefficient of
    n^2 and a -U/4 coefficient of m_z^2. Matching the (a/2)n^2 form the RPA
    kernel 1-a*chi0 assumes gives a_charge = U/2 for the charge channel --
    cross-checked for consistency against the -2U spin-channel coefficient
    chitk.spinchi._full_spin_U already uses for the same U: -(U/4)*m_z^2 =
    -(U/4)*4*Sz^2 = -U*Sz^2, matched to (a/2)Sz^2 gives a_spin/2 = -U ->
    a_spin = -2U -- same physical U, same decomposition, opposite channel."""
    from .. import specialhopping
    if nd is None: nd = h.geometry.neighbor_distances()
    # per bond, not the halved SCF storage, in every cell that holds a pair
    # of the three shells
    v = specialhopping.shell_interaction(h.geometry, [V1,V2,V3], nd)
    if Vr is not None: # every pair within rcut, whole distance shells
        specialhopping.add_distance_cut_interaction(v, h.geometry, Vr,
                rcut=rcut)
    # the pair of a site with itself, Vr(r_i,r_i), is an onsite Hubbard U,
    # as in the mean field and in bsetk.interaction.density_interaction,
    # so it enters the charge channel as U does, at half its value; in a
    # spinless Hamiltonian it is a one-body term and is dropped
    vself = np.real(np.diag(v[(0,0,0)])).copy()
    np.fill_diagonal(v[(0,0,0)],0.)
    from ..scftk.densitydensity import obj2geometryarray
    if isinstance(U,np.ndarray): Ua = np.array(U,dtype=np.float64) # per site
    else: Ua = obj2geometryarray(U,h.geometry)
    if h.has_spin: Ua = Ua + vself
    n = len(h.geometry.r)
    for i in range(n):
        v[(0,0,0)][i,i] = v[(0,0,0)][i,i] + Ua[i]/2.
    return v


def _onsite_route(h,V1,V2,V3,U,Vr,vself=None):
    """What densitychi_RPA and plasmon_bands do with the onsite
    interaction. vself is the pair of a site with itself of Vr
    (_bond_interaction), an onsite U of the call that adds to the others.
    Returns (v, U, recorded):

    - v, the onsite interaction as the 2N x 2N matrix of
      chitk.channelchi.channel_vertex when the response is built in the
      channels of chitk.channelchi (the charge and the spin together, and
      the pairing of a Nambu Hamiltonian), else None, for the vertex of
      the charge alone
    - U, the onsite interaction for that vertex of the charge alone, one
      number per site, without vself, which _density_v adds itself
    - recorded, True when the interaction is the one the mean-field loop
      of h recorded, so that the response takes the temperature and the
      occupations of that loop

    U=None takes the recorded onsite interaction, and zero without one. A
    U that is not the recorded one is refused, and so is a U on a spinless
    Hamiltonian, where n_i n_i = n_i is a one-body term with no kernel. The
    spinon saddle has no recorded onsite interaction here and keeps the U
    of the call. A recorded interaction between sites does not come here
    (_loop_interaction)"""
    from ..scftk.densitydensity import obj2geometryarray, reject_spinless_U
    from . import channelchi
    n = len(h.geometry.r)
    if U is not None and not h.has_spin: # the refusal of the mean field
        reject_spinless_U(h,obj2geometryarray(U,h.geometry))
    sc = channelchi.is_superconducting(h) # a condensate, or a normal state
    bonds = [name for (name,x) in (("V1",V1),("V2",V2),("V3",V3))
            if np.any(np.asarray(x)!=0.)]
    if Vr is not None: bonds.append("Vr")
    if sc and len(bonds)>0:
        raise NotImplementedError("the density RPA of a superconducting "
                "Nambu Hamiltonian with an interaction between sites, got "
                +", ".join(bonds)+", is not implemented: the mean-field "
                "loop decouples a bond in the Fock and in the pairing "
                "channel too, and the vertex of the site basis has no "
                "place for them. It takes an onsite U")
    spinful = h.has_spin and not getattr(h,"site_spin_vertex",False)
    v = None # what the loop decoupled
    if spinful: v = channelchi.recorded_interaction(h,refuse=sc)
    recorded = v is not None
    if U is not None and spinful: # the U of the call
        from ..scftk.spinspin import _build_density_v
        vU = np.array(_build_density_v(h,U=U)[(0,0,0)])
        if recorded:
            dv = float(np.max(np.abs(channelchi.channel_vertex(h,vU)
                    - channelchi.channel_vertex(h,v))))
            if dv>1e-8*float(np.max(np.abs(v))):
                raise ValueError("the U of the call is not the onsite "
                        "interaction of the mean field this Hamiltonian "
                        "comes from (the vertices of the two differ by "
                        +str(dv)+"). The dressed charge response is the "
                        "derivative of that mean field, and on a "
                        "superconductor it conserves the charge, only "
                        "with the interaction that made it; leave U out "
                        "to take the recorded one")
        else: v = vU
    if v is None: # spinless, or nothing recorded and no U
        Us = obj2geometryarray(0. if U is None else U,h.geometry)
    else: # the U of every site as the loop has it, from its vertex
        Us = 2.*np.diag(channelchi.channel_vertex(h,v))[0:n]
    if spinful and vself is not None and np.any(vself!=0.):
        from ..scftk.spinspin import _build_density_v
        # the matrix of an onsite U is linear in U: the one of U=1,
        # scaled on the two spin orbitals of every site
        unit = np.array(_build_density_v(h,U=1.)[(0,0,0)])
        v = np.repeat(vself,2)[:,None]*unit + (0. if v is None else v)
    if v is None or np.max(np.abs(v))==0. \
            or not channelchi.takes_channels(h):
        return None,Us,recorded
    return v,Us,recorded


def _bond_interaction(h1,V1,V2,V3,Vr,rcut):
    """The interaction between sites of a call, for the channels of
    chitk.channelchi: (bonds, vself), the dict of N x N matrices of
    _density_v without its onsite part, or None without any bond, and the
    pair of a site with itself of Vr, an onsite U per site, which joins
    the onsite interaction (_onsite_route); (None, None) without any bond"""
    if Vr is None and not np.any([np.any(np.asarray(x)!=0.)
            for x in (V1,V2,V3)]): return None,None
    bonds = _density_v(h1,V1,V2,V3,0.,Vr,rcut=rcut)
    vself = 2.*np.real(np.diag(bonds[(0,0,0)])) # it entered as U/2
    np.fill_diagonal(bonds[(0,0,0)],0.)
    return bonds,vself


def _loop_interaction(h,V1,V2,V3,U,Vr,rcut):
    """True when the mean-field loop of h recorded an interaction between
    sites, so that the charge response is summed in the pair basis with the
    whole interaction of the loop, as the spin response is
    (chitk.spinchi._use_pair_basis). The interaction of a call, U or the
    bonds V1, V2, V3 and Vr, is then compared with the recorded one, and
    another one is refused: the response would not be the derivative of any
    mean field. V1, V2, V3 and Vr are compared together, one of them left
    out counting as zero"""
    from .spinchi import _use_pair_basis
    if not _use_pair_basis(h): return False
    from ..scftk.densitydensity import obj2geometryarray, reject_spinless_U
    if U is not None: reject_spinless_U(h,obj2geometryarray(U,h.geometry))
    given = [x is not None for x in (V1,V2,V3,Vr)]
    if U is None and not any(given): return True # the one of the loop
    if h.has_eh: return True # refused by the pair basis itself
    from ..bsetk.interaction import V2dict
    ch = getattr(h,"Vchannels",None) # the density part of the record
    V = h.V if ch is None else ch.get("d",None)
    n = len(h.geometry.r)
    loop = {(0,0,0):np.zeros((n,n))} # as _density_v writes it
    for (d,m) in ({} if V is None else V2dict(V)).items():
        d = tuple(int(x) for x in d)
        if h.has_spin: # the mean over the spins, twice the stored value,
            # and the up-down entries, U/2 on a site
            s = m.reshape((n,2,n,2)).real
            loop[d] = 2.*np.mean(s,axis=(1,3))
            if d==(0,0,0): np.fill_diagonal(loop[d],
                    np.diag(s[:,0,:,1] + s[:,1,:,0])/2.)
        else: loop[d] = 2.*m.real
    if not h.has_spin: np.fill_diagonal(loop[(0,0,0)],0.) # one-body term
    vals = [0. if x is None else x for x in (V1,V2,V3,U)]
    call = _density_v(h,*vals,Vr,rcut=rcut)
    zero = np.zeros((n,n))
    dv,scale = zero,1e-300 # the largest difference, bond by bond
    onsite = np.identity(n)==1.
    for d in set(loop) | set(call):
        (a,b) = (loop.get(d,zero),np.real(call.get(d,zero)))
        same = onsite & (d==(0,0,0)) # a site with itself
        skip = (same & (U is None)) | (~same & (not any(given)))
        diff = np.where(same,2.,1.)*np.abs(a-b) # the site holds U/2
        dv = np.maximum(dv,np.where(skip,0.,diff))
        scale = max(scale,np.max(np.abs(a)))
    if np.max(dv)>1e-8*scale:
        raise ValueError("the interaction of the call is not the one of "
                "the mean field this Hamiltonian comes from (they differ "
                "by up to "+str(np.max(dv))+" on a pair of sites). The "
                "dressed charge response is the derivative of that mean "
                "field only with the interaction that made it; leave U, "
                "V1, V2, V3 and Vr out to take the recorded one, or use "
                "h.get_chi() for the bare response")
    return True


@takes_mode
def densitychi_RPA(h,V1=None,V2=None,V3=None,U=None,Vr=None,rcut=None,
        **kwargs):
    """Return the density (charge) RPA response function for a
    V1/V2/V3 neighbor-shell (+ onsite U, + optional general Vr(r))
    density-density interaction, U sum_i n_iup n_idn + sum_s V_s
    sum_<ij>_s n_i n_j with each bond counted once -- the U/V1/V2/V3 of
    scftk.densitydensity.Vinteraction/VJinteraction and of
    bsetk.interaction.density_interaction, whose Vr this one shares too
    (see _density_v for the SCF's Vr). rcut is the range of Vr, as in
    Vinteraction.

    With an interaction between sites recorded by the mean-field loop of h
    (V1, Vr, J1) the response is the derivative of that loop, whatever
    its state: the whole recorded interaction with its Hartree and Fock
    terms, summed in the pair basis (chitk.pairchi.pair_chi_rpa) at the
    temperature, the occupations, the k-mesh and the ensemble of the loop,
    as the spin response of the same state
    (chitk.spinchi._pair_route_response). On a honeycomb lattice with a
    charge order (V1=0.4, onsite 0.3, sublattice imbalance 0.4, T=0.15,
    nk=8, fermi=0.) the compressibility is -0.91251, the derivative of the
    loop, where the Hartree term of V1 alone gives -0.90602 and the bare
    response -1.18637. Nothing has to be given in the call, and a U, V1,
    V2, V3 or Vr that is not the recorded one raises ValueError
    (_loop_interaction). A Nambu Hamiltonian raises NotImplementedError, as
    for the spin: the pair basis has no pairing channel.

    For any other Hamiltonian V1, V2, V3 and Vr are those of the call, zero
    by default, and enter with their Hartree term only, so they can dress
    the bare susceptibility of any Hamiltonian.

    At w>0 the response at q holds the excitations of momentum -q, as in
    chitk.chiAB.chiAB_q, so the plasmon that plasmon_bands gives at q is in
    the response at -q.

    mode= is the one of chitk.chiAB.chiAB_q: "matrix" by default, the
    response between every two sites, "diagonal", or "trace", the mean over
    the sites.

    The onsite U follows the mean field of h:
     - U=None takes the onsite interaction recorded by the mean-field
       loop of h, and no onsite interaction when there is none. The
       response is then at the temperature, the occupations and the
       k-mesh of the loop, as the spin response is
       (chitk.channelchi.loop_kwargs): nk=None is the mesh of the loop,
       h.nk, and another nk raises ValueError (chitk.channelchi.loop_nk)
     - a U that is not the recorded one is refused: the response would
       not be the derivative of any mean field. On a superconducting
       chain converged with U=-2 the response of U=-1.5 at q=0, w=0.3 is
       0.83 where the answer is zero. The two are compared at 1e-8
       relative, so 4+1e-6 is refused on a state converged with U=4. A
       Vr with a value at zero distance is an onsite U of the call that
       adds to the recorded one, and it is not refused
     - without a recorded interaction (a Hamiltonian that comes from no
       loop, a field or a gap set by hand) the U of the call is used, at
       T=delta when T is not given
     - the interaction of the spinon saddle is not read: it keeps the U
       of the call and the vertex of the charge alone
     - a nonzero U on a spinless Hamiltonian raises ValueError, as in the
       mean field: n_i n_i = n_i there, a one-body term with no kernel

    The onsite U of a spinful Hamiltonian is dressed in the charge and
    the three spin components of every site together, and on a Nambu
    Hamiltonian in the real and the imaginary part of the onsite pairing
    too (chitk.channelchi.dressed_response, which has the details and the
    cost), and the N x N charge block is returned. This is the derivative
    of the mean-field loop, in the ensemble of the loop: a loop at fermi=
    gives the response at fixed chemical potential, and a loop that held
    its filling (h.holds_filling, the default of a mean-field calculation)
    gives at q=0, and for a 0D Hamiltonian, the response with the number
    of electrons held (chitk.channelchi.dressed_response). The total
    charge does not respond there: with one site per cell the response at
    q=0 is zero, and with several sites it is the charge that moves
    between them. The compressibility dn/dmu needs a loop at fermi= or a
    small q. The bare response
    mixes the charge with Sz in any magnetized state away from
    particle-hole symmetry: on a ferromagnetic chain (U=4, onsite 1.0,
    T=0.1) the vertex of the charge alone gives -0.153854 where the
    derivative of the loop is -0.189552. A Hamiltonian without Nambu
    spinor that is the same for the two spins keeps the vertex of the
    charge alone, U/2, which gives the same number there at 1/16 of the
    cost for a large cell.

    For a superconductor (chitk.channelchi.is_superconducting) the
    response conserves the charge, it vanishes at q=0 and any finite
    frequency and has the phase mode, when the interaction, the
    temperature and the k-mesh are those of the loop that made the
    pairing. So there:
     - the conservation holds on the k-mesh of the loop only: on the
       attractive chain (U=-2, onsite 0.4) converged with the defaults of
       the loop (nk=8), the response at q=0 on nk=60 is 0.46 at w=0.02
       and 0.80 at w=0.3, and 1.6e-4 and 1.7e-5 on the nk of the loop
       (delta=0.1)
     - a loop that did not sum over every state of the mesh and ended
       with a condensate (integration="triangle", "qtci", "kpm", or an
       ultracell with an energy cut) raises NotImplementedError, and so
       does integration="triangle" of the call
       (chitk.channelchi.require_grid_sum): the conservation needs the
       sum over the mesh of the loop too. At nk=12 (delta=1e-3) the
       response at w=0.02 and w=0.3 is 2.4e-4 and 1.6e-5 for a loop of
       "ed", and would be 0.92 and 5.6e-2 for one of
       integration="triangle" and 0.43 and 3.8e-3 for one of
       integration="kpm" (tol=1e-6)
     - without a recorded interaction (a gap set by hand, add_swave) the
       pairing is an external pair field, which does not conserve the
       charge, and neither does the response
     - V1, V2, V3 and Vr are refused: the loop decouples a bond in the
       Fock and in the pairing channel, which the site basis cannot carry"""
    if _loop_interaction(h,V1,V2,V3,U,Vr,rcut): # the pair basis
        from .spinchi import _pair_route_response
        one = np.identity(2 if h.has_spin else 1,dtype=np.complex128)
        return _pair_route_response(h,[one],[one],what="charge",**kwargs)
    (V1,V2,V3) = [0. if x is None else x for x in (V1,V2,V3)]
    h1 = h.get_multicell().get_dense()
    (bonds,vself) = _bond_interaction(h1,V1,V2,V3,Vr,rcut)
    (v,Us,recorded) = _onsite_route(h,V1,V2,V3,U,Vr,vself)
    if v is not None: # the charge, the spin and the pairing together
        from . import channelchi
        # at the temperature, the occupations and the k-mesh of the loop
        # when its interaction is the one used
        if recorded: kwargs = channelchi.loop_kwargs(h,kwargs)
        return channelchi.dressed_response(h1,v,"charge",bonds=bonds,
                **kwargs)
    if recorded: # at the temperature, the occupations and the mesh of the loop
        from .spinchi import _site_route_kwargs
        kwargs = _site_route_kwargs(h,kwargs)
    return _charge_alone(h1,_density_v(h1,V1,V2,V3,Us,Vr,rcut=rcut),**kwargs)


def _charge_alone(h1,V,q=None,**kwargs):
    """The charge response dressed with the vertex of the charge alone,
    chitk.rpa.chi_AB_RPA, in the ensemble of the loop that made h1: for a
    loop that held its filling (chitk.channelchi.holds_number) the number
    of electrons is held at the uniform point, q=0 in the periodic
    directions and a 0D Hamiltonian. The bare response is projected with
    the total number before the dressing
    (chitk.channelchi.fixed_number), at every frequency. With one site per
    cell the response at q=0 is then zero; with several it is the charge
    that moves between the sites"""
    from . import channelchi
    from .rpa import chi_AB_RPA, interaction_at_q, _local_rpa_response
    from .rpadress import dress
    if not channelchi.holds_number(h1): return chi_AB_RPA(h1,V=V,q=q,**kwargs)
    if q is None: # the local response, each q dressed on its own
        return _local_rpa_response(h1,lambda qi,**kw: _charge_alone(h1,V,
                q=qi,**kw),**kwargs)
    if not channelchi.is_uniform(h1,q): return chi_AB_RPA(h1,V=V,q=q,**kwargs)
    (es,chi0) = chi_AB_RPA(h1,V=None,q=q,**kwargs) # the bare response
    one = np.ones(np.asarray(chi0[0]).shape[0]) # the total number
    Vq = interaction_at_q(V,h1,q)
    chi0 = np.array([channelchi.fixed_number(np.asarray(c),one) for c in chi0])
    return es,dress(chi0,Vq) # chi0 (1 - V chi0)^-1, one batched solve


def plasmon_bands(h,V1=None,V2=None,V3=None,U=None,Vr=None,qpath=None,nq=None,
        rcut=None,write=None,**kwargs):
    """Return the plasmon/charge-order bands: the poles of the dressed
    charge response densitychi_RPA for a V1/V2/V3/U/Vr density-density
    interaction, scanned along a q-path -- the charge-channel analog of
    spinchi.magnon_bands. The interaction is the one of densitychi_RPA: the
    one recorded by the mean-field loop of h, at the temperature and on the
    k-mesh of that loop, and V1, V2, V3 and Vr of the call when the loop
    recorded no interaction between sites.

    The kernel is the one of that response. For a Hamiltonian that is the
    same for the two spins, and for a spinless one, it is the kernel of
    the charge alone, 1 - V(q)*chi0(q,omega). For an onsite U on any other
    spinful Hamiltonian it is the kernel of the charge and the spin of
    every site together, and for a recorded interaction between sites the
    ladder of the pair basis (chitk.pairchi.pair_charge_poles), with 100
    energies from 0 to 3 times the largest hopping by default, as in
    magnon_bands. The zeros returned
    are those whose mode is mostly charge
    (chitk.channelchi.kernel_poles): a longitudinal mode of
    a magnetized state moves Sz and the charge together, and it is
    returned here when the two spin species move in phase and by
    get_magnon_bands when they move out of phase. In a metal these
    longitudinal zeros are the particle-hole pairs of the k-mesh, dressed,
    and not collective modes: their number follows nk and delta, and
    abs(gammas) tells them from a plasmon.

    Returns (qs,ws,gammas): qs is the integer index of the q-point along
    the path (the same convention get_bands/magnon_bands use), ws the pole
    frequency and gammas its residual imaginary part -- signed, so judge
    how sharp/well-defined a mode is by abs(gammas), not gammas directly
    (see rpa.py's _poles_from_chi_matrix docstring). Different q-points can
    have different numbers of poles, so all three are flat 1D arrays. rcut
    is the range of Vr, as in Vinteraction. The kernel of the scan is the
    one at a fixed chemical potential at every q, q=0 included, also for a
    loop that held its filling, where densitychi_RPA holds the number of
    electrons at q=0. The mode of momentum q, with the hole at k and the
    electron at k+q, is a pole of densitychi_RPA at -q
    (chitk.chiAB.chiAB_q), so the kernel is built at -q, the bare response
    and V together. A superconducting Nambu
    Hamiltonian is refused (chitk.channelchi.refuse_pole_scan): its
    collective modes are the zeros of one kernel of the charge, the spin
    and the pairing, and which of them this routine should return is not
    built."""
    from .rpa import rpa_kernel_poles
    from .spinchi import _map_over_q, _path_kwargs, _refuse_scan_keywords
    from . import channelchi
    _refuse_scan_keywords(kwargs,"plasmon_bands")
    channelchi.refuse_pole_scan(h,"the scan of the plasmon bands")
    if _loop_interaction(h,V1,V2,V3,U,Vr,rcut): # the pair basis
        from .spinchi import _pair_route_kwargs
        from .pairchi import plasmon_bands_pair
        return plasmon_bands_pair(h,qpath=qpath,nq=nq,write=write,
                **_pair_route_kwargs(h,kwargs,scan=True,what="charge"))
    (V1,V2,V3) = [0. if x is None else x for x in (V1,V2,V3)]
    h1 = h.get_multicell().get_dense()
    (bonds,vself) = _bond_interaction(h1,V1,V2,V3,Vr,rcut)
    (v,Us,recorded) = _onsite_route(h,V1,V2,V3,U,Vr,vself)
    if v is not None: # the kernel of the charge and the spin together
        if recorded: kwargs = channelchi.loop_kwargs(h,kwargs)
        return channelchi.pole_bands(h1,v,"charge",qpath=qpath,nq=nq,
                write=write,bonds=bonds,**kwargs)
    if recorded: # at the temperature and the occupations of the loop
        from .spinchi import _site_route_kwargs
        kwargs = _site_route_kwargs(h,kwargs)
    v = _density_v(h1,V1,V2,V3,Us,Vr,rcut=rcut)
    from ..klist import get_qpath
    qpath = get_qpath(h1.geometry,qpath,nq,write=write) # the q-path
    kwargs = _path_kwargs(h1,kwargs) # the bands at k, once for the path
    def f(q):
        return rpa_kernel_poles(h1,V=v,q=-np.array(q),**kwargs)
    outs = _map_over_q(f,qpath,**kwargs) # compute the poles at every q
    qs,ws,gammas = [],[],[] # flat storage
    for iq,poles in enumerate(outs): # loop over q-points
        for (w,g) in poles: # loop over poles found at this q
            qs.append(iq)
            ws.append(w)
            gammas.append(g)
    return np.array(qs),np.array(ws),np.array(gammas)
