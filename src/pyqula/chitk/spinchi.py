import numpy as np
from .. import gpu
from ..temperaturetk.defaults import kubo_temperature, mean_field_temperature
from ..multicell import energy_unit
from ..topologytk.green import scaled_energy
from .rpa import chi_AB_RPA
from .rpa import chi_ops_RPA, takes_mode

# spin-response functions


def _interaction_matrices(H):
    """Every real-space interaction matrix H carries, h.V and the recorded
    exchange channels alike, as a list of {(n1,n2,n3): matrix} dicts."""
    from ..bsetk.interaction import V2dict
    out = []
    if getattr(H,"V",None) is not None: out.append(V2dict(H.V))
    ch = getattr(H,"Vchannels",None)
    if ch is not None:
        for name in ("x","y","z","d"):
            if ch.get(name,None) is not None: out.append(V2dict(ch[name]))
    return out


def _is_site_local(H,tol=1e-12):
    """True if every interaction H carries couples each site only to
    itself: nonzero only in the same-site 2x2 spin blocks of the (0,0,0)
    matrix. That is the only case a vertex with one index per site can
    carry, and it is exact there when the charge and the spin are dressed
    together (chitk.channelchi), which the public entry points do. A
    vertex of the spin alone is exact for the transverse response of a
    collinear state only. The longitudinal one then misses the coupling
    of Sz to the charge. That coupling vanishes with particle-hole
    symmetry for a q on the k-mesh (1e-14 of the largest entry on a
    half-filled Neel Hubbard chain; for a q off the mesh the k-sum breaks
    the symmetry, 0.29 at nk=20 and 1e-6 at nk=200 for q=1/3) and is of
    the size of the answer in a magnetized metal: on a ferromagnetic chain
    (U=4,
    onsite 1.0, T=0.1) the spin vertex alone gives zz = -0.100014 where
    the derivative of the mean-field loop is -0.076808, which the four
    channels and the pair basis (chitk.pairchi.pair_chi_rpa) give. A
    coupling between two different sites, in the same
    cell or not, density-density or exchange, has a Fock rung on the
    electron-hole PAIR index that a site-separable vertex has no place
    for, and the lattice-vector keys alone do not say whether one is
    there: an SCF stores every neighbor-shell key even at zero coupling,
    and a 0D island keeps all of its bonds under (0,0,0). A spinless
    Hamiltonian has one orbital per site in place of the 2x2 blocks."""
    ns = 2 if H.has_spin else 1 # spin orbitals per site
    for V in _interaction_matrices(H):
        for d,m in V.items():
            m = np.array(m)
            if tuple(d)!=(0,0,0):
                if np.max(np.abs(m))>tol: return False
                continue
            off = m.copy()
            for i in range(m.shape[0]//ns):
                off[ns*i:ns*(i+1),ns*i:ns*(i+1)] = 0.
            if np.max(np.abs(off))>tol: return False
    return True


def _use_pair_basis(H):
    """True if the RPA spin response of H has to be summed in the pair
    basis (chitk.pairchi) rather than with the site-basis vertex: H
    carries an interaction and it is not site local, see _is_site_local.

    Measured on the J1=3 Neel honeycomb, where both routes run, the site
    vertex puts the acoustic magnon at 1.3296 (q=0.1) and 2.4488 (q=0.2)
    against 1.3687 and 2.5074 from the pair basis and from time-dependent
    Hartree-Fock, which a brute-force reference confirms; the difference
    is exactly the Fock rung of the exchange bonds. For a V1-ordered
    ferromagnet the site vertex is identically zero and gives no magnon
    at all. So the public entry points take this route instead of
    returning either number.

    A Hamiltonian marked H.site_spin_vertex=True keeps the site-basis
    vertex. Its mean field has no Fock rung of the exchange in the spin
    channel for the ladder to match: the bond-only spinon saddle of
    spinon.SpinonHamiltonian, whose fluctuation in the spin channel is the
    random phase approximation with the vertex J(q), arXiv:2503.13831."""
    if getattr(H,"site_spin_vertex",False): return False
    return len(_interaction_matrices(H))>0 and not _is_site_local(H)


def _site_route_kwargs(H,kwargs):
    """The keyword arguments of the site-basis RPA of H, with T=None read
    as the temperature of the mean-field loop of H (h.temperature,
    temperaturetk.defaults.mean_field_temperature) and nk=None as the
    k-mesh of that loop (h.nk), as on the pair basis. An nk given that is
    not the mesh of the loop raises ValueError (chitk.channelchi.loop_nk).
    Without a loop T stays None, which chitk.chiAB.chiAB_q reads as
    T=delta, and nk stays the default of the routine. The Goldstone zero of 1 - U chi0 at q=0 is exact only with
    the occupations the loop was converged with: on a ferromagnetic
    square-lattice Hubbard metal (U=8, filling 0.2, nk=30, loop at T=1e-7)
    its residual is 3.3 delta at the temperature of the loop, and stays at
    5.9e-2 at T=delta for delta = 1e-3 and 1e-4, the change of the moment
    between the two occupations. A Hamiltonian marked H.site_spin_vertex=True (the
    bond-only spinon saddle, see _use_pair_basis) keeps T=delta: its loop
    has no magnetic channel, so no Goldstone zero ties the bubble to it.
    Its nk=None is the mesh of the loop, and another nk is kept
    (chitk.channelchi.default_loop_mesh_kwargs).

    A loop that held a filling between two whole numbers of states left a
    level partly filled. Its occupations are then those of the loop
    (occupations=, temperaturetk.occupations.loop_occupations, built once
    for every q), and not recomputed from energies that carry the rounding
    of H: on a 6-site island at filling 0.3 and T=1e-7 a global spin
    rotation moved the summed trace of the dressed response by 1e-6 to
    3e-5 of 107, and a shift of H by 1e-13 by 1e-3."""
    if getattr(H,"site_spin_vertex",False):
        from .channelchi import default_loop_mesh_kwargs
        return default_loop_mesh_kwargs(H,kwargs) # another nk is kept
    from .channelchi import loop_mesh_kwargs
    kwargs = loop_mesh_kwargs(H,kwargs) # the k-mesh of the loop
    from ..scftk.loopmatrices import require_loop_state
    require_loop_state(H) # no term added after the loop
    T = mean_field_temperature(H,kwargs.get("T",None),None)
    if T is None: return kwargs # chiAB_q reads it as T=delta
    out = dict(kwargs,T=T)
    if T>0. and kwargs.get("occupations",None) is None:
        from ..temperaturetk.occupations import loop_occupations
        occ = loop_occupations(H,T) # the occupations of the loop, if any
        if occ is not None: out["occupations"] = occ
    return out


_PAIR_ROUTE_KWARGS = ("energies","delta","nk","T","q","imode","ij_mode",
                      "chi_prec","integration")


def _pair_route_kwargs(H,kwargs,also=(),scan=False,what="spin"):
    """Translate the keyword arguments of the site-basis response into the
    pair-basis ones, keeping the site-basis defaults (chitk.chiAB.chiAB_q:
    energies from -3 to 3 and delta=0.1 in units of the largest hopping,
    nk=60), except the temperature,
    which is that of the mean-field loop of H when there is one (h.temperature,
    temperaturetk.defaults.mean_field_temperature) and delta otherwise,
    and the k-mesh, which is that of the loop when there is one (h.nk,
    chitk.channelchi.loop_nk, which refuses another nk), so that the same
    call means the same response on either route. also
    names the keywords the caller takes itself (channel, for the pole
    search of magnon_bands), which are accepted and listed but not
    returned. scan=True is the pole search of magnon_bands and
    plasmon_bands. Its default energies start at 0, since it reads its
    channel at positive frequency (chitk.pairchi.pair_rpa_poles). what is the name of the response in the
    messages, "spin" or "charge"."""
    accepted = list(_PAIR_ROUTE_KWARGS) + list(also)
    unknown = sorted(set(kwargs) - set(accepted))
    if len(unknown)>0:
        raise ValueError("this Hamiltonian's interaction couples different "
            "sites, so its RPA %s response is summed in the pair basis "
            "(chitk.pairchi), which does not take %s; the accepted "
            "keyword arguments are %s"%(what,unknown,accepted))
    if kwargs.get("imode","mesh")!="mesh":
        raise NotImplementedError("imode=%r is not implemented for an "
            "interaction that couples different sites, whose RPA %s "
            "response is summed in the pair basis (chitk.pairchi) on a "
            "k-mesh; use imode='mesh'"%(kwargs["imode"],what))
    if kwargs.get("integration","grid")!="grid":
        raise NotImplementedError("integration=%r is not implemented for an "
            "interaction that couples different sites, whose RPA %s "
            "response is summed in the pair basis (chitk.pairchi) on the "
            "uniform mesh; use integration='grid'"
            %(kwargs["integration"],what))
    if H.has_eh:
        raise NotImplementedError("the RPA %s response of a Nambu "
            "Hamiltonian whose interaction couples different sites is not "
            "implemented: the site-basis vertex drops the Fock rung of "
            "those bonds, and the pair basis (chitk.pairchi) does not "
            "handle the Nambu basis. For a state without pairing, call "
            "h.remove_nambu() first"%what)
    unit = energy_unit(H) if scan else scaled_energy(H,1.)
    delta = kwargs.get("delta",None)
    if delta is None: delta = 0.1*unit
    energies = kwargs.get("energies",None)
    if energies is None:
        energies = np.linspace(0. if scan else -3.,3.,100)*unit
    T = kwargs.get("T",None)
    from .channelchi import loop_nk
    return dict(energies=energies,
                # the k-mesh of the loop, the one the state is
                # self-consistent on
                delta=delta,nk=loop_nk(H,kwargs.get("nk",None),60),
                # the temperature of the loop when H is a converged mean
                # field, so the Goldstone zero of the ladder is exact;
                # T=delta, as the site basis, otherwise
                T=mean_field_temperature(H,T,kubo_temperature(None,delta)),
                # unset means the fast option of whichever backend
                # pyqula.gpu selects, as on the site-basis route
                chi_prec=kwargs.get("chi_prec",None))


def _pair_route_response(H,ops,opsB,what="spin",**kwargs):
    """The RPA response of the local operators ops/opsB (lists of 2x2
    matrices in the spin of a site, 1x1 when H is spinless) summed in the
    pair basis, in the layout of the site-basis
    response: (energies, one (nop*N)x(nop*N) matrix per energy).

    q=None follows chitk.chiAB.chiAB: the response averaged over the q
    points of the k-mesh, i.e. the local one. Each q is dressed on its own
    before the average, which is the RPA of the local response; the site
    basis does the same (chitk.rpa._local_rpa_response), and where its
    vertex is exact the two local responses agree to 3e-13.

    The ensemble is the one of the loop, as on the site basis: for a loop
    that held its filling the number of electrons is held at the uniform
    point (pair_chi_rpa with fixed_number)."""
    from . import pairchi, channelchi
    kw = _pair_route_kwargs(H,kwargs,what=what)
    # a loop that held its filling: the number of electrons is held at the
    # uniform point, as on the site basis (channelchi.fixed_number)
    held = channelchi.holds_number(H)
    def pair_chi_rpa(H,q=None,**kws):
        return pairchi.pair_chi_rpa(H,q=q,fixed_number=held
                and channelchi.is_uniform(H,q),**kws)
    q = kwargs.get("q",None)
    if q is not None:
        return pair_chi_rpa(H,q=q,ops=ops,opsB=opsB,**kw)
    qs = H.geometry.get_kmesh(nk=kw["nk"])
    # one diagonalization of the mesh for every q, all of them on the mesh
    from .gridchi import cache_fits
    if cache_fits(H,kw["nk"]) and not gpu.get_gpu(): # within the budget
        from .simplexchi import MeshEigen
        h1 = pairchi._one_spin(H) if what=="charge" else None
        kw = dict(kw,eigen=MeshEigen(H if h1 is None else h1,kw["nk"]))
    chis = [pair_chi_rpa(H,q=qi,ops=ops,opsB=opsB,**kw)[1] for qi in qs]
    return np.array(kw["energies"],dtype=np.float64),np.mean(chis,axis=0)


_SPIN_OPS = [np.array([[0.,1.],[1.,0.]],dtype=np.complex128)/2.,
             np.array([[0.,-1j],[1j,0.]],dtype=np.complex128)/2.,
             np.array([[1.,0.],[0.,-1.]],dtype=np.complex128)/2.]


def _require_onsite_only_V(H):
    """Raise ValueError unless the site-basis (Sx,Sy,Sz)/(S+,S-) vertex can
    be built from what this Hamiltonian carries.

    The public entry points (spinchi_full, spinchi_ladder, magnon_bands)
    never reach this for an interaction between different sites: they
    send it to the pair basis first (_use_pair_basis). It is the guard of
    the vertex builders _full_spin_U/_transverse_spin_K themselves, which
    tests and internal callers use directly on the vertex math.

    Three cases pass. A plain onsite (Hubbard-like) H.V -- a single
    (0,0,0) key, or a plain matrix. A Hamiltonian carrying H.Vchannels
    whose density-density part is onsite, for which the vertex is built
    per channel by _channel_spin_U; for a neighbor-shell exchange that
    vertex is the site-separable part only, missing the Fock rung of the
    bonds. And no interaction at all.

    What is rejected: a non-onsite density-density interaction, whose
    contribution to the spin response is entirely a Fock rung on the
    electron-hole pair index (V2K_matrix maps a spin-independent V_ij to
    exactly zero), and a non-onsite H.V with no H.Vchannels beside it,
    for which nothing says which interaction it came from: an isotropic
    J1 and an anisotropic J1z leave exactly the same z-channel matrix in
    H.V."""
    from ..multihopping import MultiHopping
    V = H.V
    if V is None: return # no interaction at all, nothing to check
    if _channel_spin_U(H) is not None:
        # the SCF recorded the three exchange channels separately, so the
        # vertex is built per channel rather than guessed from this single
        # matrix -- a neighbor-shell EXCHANGE interaction is fine here.
        # _channel_spin_U itself returns None (and so falls through to the
        # check below) when the density-density part is non-onsite, which
        # is the case it cannot represent
        return
    if isinstance(V,MultiHopping): V = V.get_dict()
    if not isinstance(V,dict): return # plain matrix: always onsite
    if set(V.keys()) != {(0,0,0)}:
        raise ValueError(
            "get_magnon_bands/get_rpa_kernel_poles/get_spinchi_full/"
            "get_spinchi_ladder need an interaction their site-basis spin "
            "vertex can represent: an onsite (Hubbard-like) H.V, or a "
            "neighbor-shell EXCHANGE one whose three spin channels the SCF "
            "recorded in H.Vchannels. This Hamiltonian's H.V has non-onsite "
            f"support ({sorted(V.keys())}) and neither applies -- see "
            "chitk.spinchi._require_onsite_only_V's docstring. If the "
            "non-onsite part is a DENSITY-DENSITY interaction, no "
            "site-separable vertex can carry its Fock rung at all; use a "
            "route that keeps the pair index and so can, both with an "
            "exact Goldstone mode: h.get_magnon_bands(method='pair') or "
            "method='tdhf'. If this is "
            "a hand-built H.V, build the vertex yourself and call "
            "chitk.rpa.chi_ops_RPA/rpa_kernel_poles_ops directly.")


@takes_mode
def spinchi_ladder(H,v=[0.,0.,1.],RPA=True,**kwargs):
    """Return the transverse spin response, (energies, one N x N matrix
    of (S+,S-) on the N sites per energy), with S+ and S- those of the z
    axis.

    When the mean field conserves Sz (a moment along z and no spin-orbit
    coupling that flips the spin) S+ S- is a closed channel, dressed with
    its own vertex. Otherwise the bare response couples it to S+ S+,
    S- S-, Sz and the charge, so the dressed one is the contraction
    Sx Sx + Sy Sy - i Sx Sy + i Sy Sx of spinchi_full, which dresses all
    of them together, in the ensemble of the loop (spinchi_full).

    At w>0 the response at q holds the excitations of momentum -q, as in
    chitk.chiAB.chiAB_q, and mode= is the one of it: "matrix", "diagonal"
    or "trace", the mean over the sites."""
    if H.has_eh:
        raise NotImplementedError("the ladder spin response is not "
                "implemented in the Nambu basis")
    sx = H.get_operator("sx") # spin operator, eigen +-1
    sy = H.get_operator("sy") # spin operator, eigen +-1
    # the ladder operators, and the transverse vertex of the RPA, are those
    # of the z axis. v used to be taken and ignored, so v=[1,0,0] gave the
    # response about z without a word
    v = np.array(v,dtype=float) # convert to array
    nv = np.sqrt(v.dot(v))
    if nv==0. or np.max(np.abs(v/nv - np.array([0.,0.,1.])))>1e-10:
        raise ValueError("spinchi_ladder gives the S+ S- response about "
            "the z axis only, and got v="+str(list(v))+"; rotate the spin "
            "of the Hamiltonian so that the axis is z, or use "
            "get_spinchi_full for every spin component")
    # this is not finished yet
    sp = (sx + 1j*sy)/2. # ladder operator
    sm = (sx - 1j*sy)/2. # ladder operator
    if RPA and _use_pair_basis(H): # an interaction between sites
        spin_p = np.array([[0.,1.],[0.,0.]],dtype=np.complex128)
        return _pair_route_response(H,[spin_p],[spin_p.T],**kwargs)
    from .pairchi import _conserves_sz
    if RPA and len(_interaction_matrices(H))>0 and not _conserves_sz(H):
        # S+ S- is not a closed channel, take it from the full tensor
        (es,chis) = spinchi_full(H,**kwargs)
        n = len(H.geometry.r)
        X = np.asarray(chis).reshape((len(es),3,n,3,n)) # component, site
        return es,(X[:,0,:,0] + X[:,1,:,1]
                - 1j*X[:,0,:,1] + 1j*X[:,1,:,0])
    if RPA: # RPA mode
        U = _transverse_spin_K(H) # per-channel vertex, if the SCF kept one
        if U is not None: # dressed at the T and the mesh of the loop
            return chi_AB_RPA(H,A=sp,B=sm,V=U,**_site_route_kwargs(H,kwargs))
        _require_onsite_only_V(H) # raises for non-onsite H.V, see docstring
        U = H.V # get the interaction
        if U is not None: # finite interaction
            # up to here U is a real-space hopping dict (just the onsite
            # (0,0,0) key, enforced above). V2K_matrix/the linearity of
            # the map are per-direction, so transforming every key
            # independently here and only Fourier-summing afterwards
            # (done downstream by chi_AB_RPA's interaction_at_q, at
            # whatever q the caller asks for) is exactly equivalent to
            # transforming a single q-summed matrix.
            U = {d: V2K_matrix(m) for d,m in U.items()}
    else: U = None # no RPA
    # the dressed response takes the T and the k-mesh of the mean-field
    # loop, the bare one keeps T=delta and the default nk
    if U is not None: kwargs = _site_route_kwargs(H,kwargs)
    return chi_AB_RPA(H,A=sp,B=sm,V=U,**kwargs) # RPA interacting response



def V2U_matrix(V):
    """Transform the V interaction into the U matrix needed for RPA.
    V is a 2N matrix (spin-orbital basis, up/down doubled per orbital);
    returns the N-dimensional matrix of up-down + down-up cross terms
    between every pair of orbitals (i,j), not just i==j -- needed once V
    can carry off-diagonal structure, e.g. a bond/neighbor-shell
    interaction connecting different sites of a multi-orbital unit cell.
    Reduces to the previous diagonal-only result whenever V only
    populates i==j entries (e.g. a plain onsite Hubbard U), so this is a
    strict generalization, not a behavior change, for every case that
    worked before.

    NOTE: only reads the up-down/down-up cross terms, which is a complete
    description of V only when V has no same-spin (up-up/down-down)
    component -- true for a plain onsite Hubbard U, but NOT true for a
    direct S_i.S_j bond term (scftk.spinspin._build_v), whose
    matrix carries an equally-weighted same-spin component that this
    function silently ignores. Kept around only because
    tests/chi/test_v2u_matrix_offdiagonal.py pins its (intentionally
    partial) behavior; RPA vertex construction should use V2K_matrix
    below instead -- see its docstring for why."""
    N = V.shape[0]//2 # dimension
    U = np.zeros((N,N),dtype=np.complex128) # initialize
    for i in range(N): # loop over orbitals
        for j in range(N): # loop over orbitals
            U[i,j] = V[2*i,2*j+1] + V[2*i+1,2*j] # up-down + down-up cross term
    return U # return the matrix


def V2K_matrix(V):
    """Transform the V interaction into the K matrix needed for the spin
    RPA vertex: K_ij is the coefficient of Sz_i Sz_j when the spin-orbital
    density-density interaction V (2N matrix, up/down doubled per
    orbital, same convention as V2U_matrix/H.V) is expanded in the
    {n_i n_j, n_i Sz_j, Sz_i n_j, Sz_i Sz_j} operator basis for each pair
    of orbitals (i,j).

    This generalizes V2U_matrix, which is only a complete description of V
    when it has no same-spin (up-up/down-down) component (true for plain
    onsite Hubbard U, where n_up n_down = n^2/4 - Sz^2 has no such
    component -- there V2K_matrix reduces to exactly -V2U_matrix, see
    below). A direct S_i.S_j bond term
    (scftk.spinspin._build_v's +/-1/4 sign pattern) is instead
    PURELY a same-spin-plus-cross-spin combination with no free n_i n_j or
    n_i Sz_j piece, and V2U_matrix's cross-term-only read discards exactly
    half of it -- this was the root cause of a real (not just
    approximation-quality) gap in the Goldstone mode for bond exchange (J1)
    seen in magnon_bands/get_rpa_kernel_poles: the RPA vertex it fed in was
    off by a factor of 2 for any interaction with a genuine same-spin
    component.

    Derivation: writing the 2x2 (up/down) block for orbitals (i,j) as
    M = [[V[2i,2j],V[2i,2j+1]],[V[2i+1,2j],V[2i+1,2j+1]]], and
    Sz_i Sz_j = 1/4 (n_iu n_ju - n_iu n_jd - n_id n_ju + n_id n_jd), the
    coefficient of Sz_i Sz_j alone is K_ij = M[0,0]-M[0,1]-M[1,0]+M[1,1]
    (project out the n_i n_j / n_i Sz_j / Sz_i n_j components, which are
    symmetric combinations that this alternating-sign contraction kills).
    For onsite Hubbard (M[0,0]=M[1,1]=0, M[0,1]=M[1,0]=U/2), this gives
    K_ii = -U = -V2U_matrix(V)[i,i] exactly -- so using V2K_matrix in
    _full_spin_U/spinchi_ladder in place of -V2U_matrix/V2U_matrix is a
    strict generalization, identical to the previous (already validated)
    result for a plain onsite interaction, and only changes behavior when
    V carries a genuine same-spin component."""
    N = V.shape[0]//2 # dimension
    K = np.zeros((N,N),dtype=np.complex128) # initialize
    for i in range(N): # loop over orbitals
        for j in range(N): # loop over orbitals
            K[i,j] = (V[2*i,2*j] - V[2*i,2*j+1]
                      - V[2*i+1,2*j] + V[2*i+1,2*j+1]) # coefficient of Sz_i Sz_j
    return K # return the matrix


def blockU(Us):
    """Take one interaction matrix per spin channel and build the
    block-diagonal matrix chi_ops_RPA's (Sx,Sy,Sz) tensor expects.

    replicateU below is the special case Us = [U,U,U]. The general one is
    needed as soon as the three channels differ, i.e. for an anisotropic
    exchange interaction, where using a single matrix for all three is not
    an approximation but the wrong vertex."""
    n = len(Us)
    out = [[Us[0]*0. for i in range(n)] for j in range(n)]
    for i in range(n): out[i][i] = Us[i]
    return np.block(out)


def replicateU(U,n=3):
    """Take an interaction matrix U and replicate 3 times for different
    channels"""
    out = [[U*0. for i in range(n)] for j in range(n)]
    for i in range(n): out[i][i] = U
    return np.block(out) # return the full matrix



def _density_part_is_onsite(ch,tol=1e-12):
    """True if the density-density part recorded in H.Vchannels has no
    support beyond the onsite (0,0,0) term (or is absent/zero)."""
    vd = ch.get("d",None)
    if vd is None: return True
    for d,m in vd.items():
        if tuple(d)==(0,0,0): continue
        if np.max(np.abs(np.array(m)))>tol: return False
    return True


def _transverse_spin_K(H,tol=1e-9):
    """Return the transverse (S+/S-) vertex of H as a real-space dict, or
    None if this Hamiltonian does not carry separate spin channels.

    The ladder response chi_{+-} lives in the transverse channel, so its
    vertex is the x (equivalently y) exchange coupling plus the
    density-density part, not the z one. They coincide for everything that
    worked before this existed -- an onsite Hubbard U, or an isotropic
    exchange -- and differ for an anisotropic one, where S+/S- is not an
    eigen-channel of the interaction at all: Kx != Ky is refused rather
    than silently averaged."""
    ch = getattr(H,"Vchannels",None)
    if ch is None or not _density_part_is_onsite(ch): return None
    keys = set()
    for k in ["x","y","z","d"]:
        if ch.get(k,None) is not None: keys |= set(ch[k].keys())
    if len(keys)==0: return None
    shape = None
    for k in ["x","y","z","d"]:
        if ch.get(k,None) is not None:
            shape = list(ch[k].values())[0].shape ; break
    def at(name,d):
        m = ch.get(name,None)
        if m is None or d not in m: return np.zeros(shape,dtype=np.complex128)
        return np.array(m[d])
    out = {}
    for d in keys:
        Kx,Ky = V2K_matrix(at("x",d)),V2K_matrix(at("y",d))
        if np.max(np.abs(Kx-Ky))>tol:
            raise ValueError("this mean field has an anisotropic in-plane "
                "exchange (Kx != Ky), so S+/S- is not an eigen-channel of "
                "its interaction and the ladder response has no single "
                "vertex. Use get_spinchi_full, which treats the three spin "
                "channels separately")
        out[d] = Kx + V2K_matrix(at("d",d))
    return out


def _channel_spin_U(H):
    """Build the (Sx,Sy,Sz) RPA vertex from H.Vchannels, the three exchange
    channel matrices the SCF decoupled plus its density-density part, or
    return None if this Hamiltonian does not carry them.

    This is what makes a neighbor-shell EXCHANGE interaction usable in the
    spin RPA. The mean field for one is already the right thing --
    scftk.spinspin's SCF decouples the x and y channels too, by rotating
    the density matrix into the frame where that axis is the computational
    z (see _run_anisotropic_scf) -- so the only thing missing was a vertex
    that matches it, and H.V alone cannot provide one: an isotropic J1 and
    an anisotropic J1z leave exactly the same z-channel matrix there.
    With the channels kept separately the vertex is simply built per
    channel, and isotropic and anisotropic exchange are equally correct
    (and equally distinguishable).

    The density-density part enters every channel identically -- it is
    spin-rotation invariant -- so it is added to each of the three. For an
    isotropic interaction this reproduces _full_spin_U's replicated vertex
    exactly, which is why turning it on changes no existing result."""
    ch = getattr(H,"Vchannels",None)
    if ch is None: return None
    if not _density_part_is_onsite(ch):
        # a neighbor-shell density-density interaction is a different
        # problem from a neighbor-shell exchange one: its contribution to
        # the spin response is a Fock rung on the electron-hole PAIR
        # index, which no site-separable vertex can carry, and V2K_matrix
        # maps it to exactly zero. Whether that matters depends on the
        # converged state rather than on the interaction (it cancels on a
        # Neel state and is fatal on a V1-ordered ferromagnet), so this
        # falls back to the gate rather than deciding for the caller
        return None
    keys = set()
    for k in ["x","y","z","d"]:
        if ch.get(k,None) is not None: keys |= set(ch[k].keys())
    if len(keys)==0: return None
    def at(name,d,shape): # the channel's matrix at this lattice vector
        m = ch.get(name,None)
        if m is None or d not in m: return np.zeros(shape,dtype=np.complex128)
        return np.array(m[d])
    shape = None
    for k in ["x","y","z","d"]:
        if ch.get(k,None) is not None:
            shape = list(ch[k].values())[0].shape ; break
    out = {}
    for d in keys:
        Kd = V2K_matrix(at("d",d,shape)) # isotropic, common to all channels
        Ks = [V2K_matrix(at(a,d,shape)) + Kd for a in ["x","y","z"]]
        out[d] = 2*blockU(Ks)
    return out


def _full_spin_U(H):
    """Return the interaction for the full (Sx,Sy,Sz) spin channel, in the
    convention used by spinchi_full/chi_ops_RPA (replicated across the 3
    spin channels with the +2 prefactor -- see V2K_matrix/replicateU).

    Returned as a real-space hopping dict with just the onsite (0,0,0)
    key: raises ValueError (via _require_onsite_only_V, see its docstring
    for why) if H.V carries any non-onsite (neighbor-shell) support --
    e.g. a VJinteraction run with V1/J1 density-density or exchange
    couplings. Identical to the old, pre-non-onsite-generalization result
    for that allowed onsite case (see V2K_matrix's docstring for why: it
    reduces to -V2U_matrix there, so +2*V2K_matrix reduces to exactly the
    previous -2*V2U_matrix).

    Returns None if the Hamiltonian carries no mean-field interaction.

    A Hamiltonian that carries H.Vchannels (one from the exchange SCF)
    takes the _channel_spin_U route above instead, which builds the vertex
    per spin channel rather than replicating one -- see that function for
    why that is what lets a neighbor-shell exchange interaction through."""
    out = _channel_spin_U(H) # per-channel vertex, if the SCF recorded one
    if out is not None: return out
    _require_onsite_only_V(H) # raises for non-onsite H.V, see docstring
    U = H.V # get the interaction
    if U is None: return None # no interaction, no RPA dressing
    return {d: 2*replicateU(V2K_matrix(m),n=3) for d,m in U.items()}


def _full_spin_operators(H):
    """Return the (Sx,Sy,Sz)/2 operators used by spinchi_full/magnon_bands.

    For a Nambu Hamiltonian they are the operators on the whole Nambu
    space, sigma/2 on the electron block and on the hole block alike, and
    chitk.chiAB.chiAB_q halves the Lindhard sum over every BdG state, so
    the bare response is the physical one before the RPA dressing. A
    projection on the electrons does not commute with the BdG Hamiltonian
    and gave a gapped singlet superconductor a finite static spin
    susceptibility far below the gap, where the Yosida value is zero.

    These three operators alone give the bare response. The dressed
    response of an onsite interaction takes them together with the charge,
    and with the pairing of a Nambu Hamiltonian, see chitk.channelchi."""
    sx = H.get_operator("sx") # spin operator, eigen +-1
    sy = H.get_operator("sy") # spin operator, eigen +-1
    sz = H.get_operator("sz") # spin operator, eigen +-1
    return [sx/2.,sy/2.,sz/2.] # pauli matrices, with eigen +-1/2


@takes_mode
def spinchi_full(H,RPA=True,**kwargs):
    """Return the spin response function, (energies, one 3N x 3N matrix
    of (Sx,Sy,Sz) on the N sites per energy).
    mode="diagonal" returns the diagonal of that matrix, and mode="trace" the
    mean of its diagonal, over the components and the sites.

    With an onsite interaction recorded by the mean-field loop of H (a
    Hubbard U) the dressed response is the spin block of the response of
    the channels of that interaction, dressed together
    (chitk.channelchi): the charge and the three spin components of every
    site, and for a Nambu Hamiltonian the real and the imaginary part of
    the onsite pairing too. The bare response mixes them: Sz with the
    charge in any magnetized state away from particle-hole symmetry, and
    with the pairing in a magnetized superconductor, the spin with the
    pairing at finite q in a triplet one. The result is the derivative of
    the mean-field loop, at the temperature and the occupations of the
    loop and in its ensemble: a loop that held its filling
    (h.holds_filling, the default of a mean-field calculation) gives at
    q=0, and for a 0D Hamiltonian, the response with the number of
    electrons held, and a loop at fermi= the one at fixed chemical
    potential; at q != 0 the two are the same. See
    chitk.channelchi.dressed_response for this, for the static point q=0,
    w=0 of a superconductor and for the cost, 16/9 of the response of the spin alone for a
    large cell and 4 times with Nambu. nk is the k-mesh of the loop when
    it is not given, and another nk raises ValueError, since the zero
    modes of the rotation of the spin and of the phase hold on that mesh
    only (chitk.channelchi.loop_kwargs, loop_nk). A superconductor whose
    loop did not sum over every state of the mesh (a loop of "triangle",
    "qtci", "kpm" or an ultracell with a cut, which ended with a
    condensate) raises NotImplementedError, as does integration="triangle"
    of the call: the zero mode needs the sum over the mesh of the loop too
    (chitk.channelchi.require_grid_sum). A normal state from any loop is
    served.

    At w>0 the response at q holds the excitations of momentum -q
    (chitk.chiAB.chiAB_q), so the magnon of momentum q is in the response
    at -q.

    RPA=False is the bare response, which reads nothing from the loop:
    T=delta, the default nk, and the fixed chemical potential at every q.

    Three cases keep the vertex of the spin alone
    (chitk.channelchi.takes_channels): a Hamiltonian without Nambu spinor
    that is the same for the two spins, where the charge decouples
    exactly and the number is the same; the bond-only spinon saddle; and
    an onsite part of the exchange channels (a Jr that does not vanish at
    zero distance) on a normal state."""
    if RPA and _use_pair_basis(H): # an interaction between sites
        return _pair_route_response(H,_SPIN_OPS,_SPIN_OPS,**kwargs)
    if RPA:
        from . import channelchi # the charge, the spin and the pairing
        v = _channel_interaction(H)
        if v is not None: # at the T, the occupations and the k-mesh of
            # the loop
            return channelchi.dressed_response(H,v,"spin",
                    **channelchi.loop_kwargs(H,kwargs))
    Ss = _full_spin_operators(H)
    U = _full_spin_U(H) if RPA else None
    # the dressed response takes the T and the k-mesh of the mean-field
    # loop, the bare one keeps T=delta and the default nk
    if U is not None: kwargs = _site_route_kwargs(H,kwargs)
    return chi_ops_RPA(H,ops=Ss,V=U,**kwargs)


def _channel_interaction(H):
    """The recorded onsite interaction of H when its dressed spin response
    is built in the channels of chitk.channelchi, else None, for the
    vertex of the spin alone. A normal state whose interaction that vertex
    cannot carry (an onsite part of the exchange channels) gives None, a
    superconductor is refused there"""
    from . import channelchi
    if not channelchi.takes_channels(H): return None
    return channelchi.recorded_interaction(H,
            refuse=channelchi.is_superconducting(H))


def _refuse_scan_keywords(kwargs,what):
    """Refuse in the keyword arguments of a scan over a q-path the ones that
    the scan sets itself: q, the points of its path, and mode, since it
    needs the matrix of the response"""
    if "q" in kwargs:
        raise ValueError(what+" scans a q-path, pass qpath or nq rather "
                "than q")
    _refuse_mode(kwargs,what)


def _refuse_mode(kwargs,what):
    """Refuse mode in the keyword arguments of a routine that reads the
    matrix of the response"""
    if "mode" in kwargs:
        raise ValueError(what+" reads the matrix of the response and has its "
                "own output, so it does not take mode; get_spinchi_full and "
                "get_densitychi_RPA take it")


def _map_over_q(f,qpath,**kwargs):
    """Map f over a q-path, serially when the device backend is in use.

    parallel.pcall forks several worker processes; with a single GPU that
    is contention rather than parallelism (each process would build its own
    device context and its own copy of the operator tensors), which is the
    failure mode documentation/gpu_porting_plan.md item 4 suspects behind
    classicalspin.py's unconditional CPU forcing. So under
    pyqula.gpu.set_gpu(True) the q-loop stays in this process."""
    from .. import parallel
    if gpu.get_gpu(): # one device, one process
        return [f(q) for q in qpath]
    return parallel.pcall(f,qpath) # CPU path, as before


def _path_kwargs(H,kwargs):
    """kwargs of a scan over a q-path of the site-basis response, with
    eigen, one diagonalization of the k-mesh for the k side of every q
    (chitk.gridchi.path_eigen), when the response takes it"""
    from .chiAB import takes_mesh_eigen
    from .gridchi import path_eigen
    if kwargs.get("eigen",None) is not None: return kwargs
    nk = kwargs.get("nk",60)
    if not takes_mesh_eigen(kwargs): return kwargs
    eigen = path_eigen(H,nk)
    if eigen is None: return kwargs
    return dict(kwargs,eigen=eigen)


def magnon_bands(H,qpath=None,nq=None,write=None,**kwargs):
    """Return the magnon bands: the poles of the full spin RPA kernel
    (the same Sx,Sy,Sz channel used by spinchi_full/get_iets_ldos), scanned
    along a q-path. This is the collective-mode dispersion of the spin
    response -- where chi_spin_RPA diverges -- rather than the response
    itself.

    Requires a Hamiltonian with a mean-field interaction set (H.V), e.g.
    the output of get_mean_field_hamiltonian. For an interaction that
    couples each site only to itself (a Hubbard U) the kernel is the one
    of the charge and the spin of every site together, the kernel of
    get_spinchi_full, and the zeros returned are those whose mode is
    mostly spin (chitk.channelchi.kernel_poles); get_plasmon_bands
    returns the others. A transverse magnon of a collinear state is a
    zero of the spin kernel alone, as before. A longitudinal mode of a
    magnetized state away from particle-hole symmetry moves the charge
    too, and its frequency is not the one of the spin kernel alone. A
    Hamiltonian that is the same for the two spins keeps the spin
    kernel, which is exact there. One that couples
    different sites, density-density
    or exchange, is scanned with the pair-basis ladder instead
    (chitk.pairchi.magnon_bands_pair, see _use_pair_basis), with the
    delta/nk/T defaults of this function and 100 energies from 0 to 3
    times the largest hopping, and channel= is passed to its pole search
    (chitk.pairchi.pair_rpa_poles), with the names of the TDHF magnons and "acoustic" by default. The names hold at
    positive frequency, which is why this grid starts at zero.

    Only the modes inside the grid energies= are found. By default it goes
    up to 3 times the largest hopping of H, with delta 0.1 times it.

    Returns (qs,ws,gammas): qs is the integer index of the q-point along
    the path (the same convention used by get_bands for the k-axis),
    ws the pole frequency and gammas its residual imaginary part -- signed,
    so judge how sharp/well-defined a mode is by abs(gammas), not gammas
    directly (see rpa.py's _poles_from_chi_matrix docstring). Different
    q-points can have different numbers of poles, so all three are
    returned as flat 1D arrays -- ready for a scatter-style dispersion
    plot -- rather than a ragged per-q array.

    The mode of momentum q is made of pairs with the hole at k and the
    electron at k+q, as in bsetk.spinflip.magnon_bands_tdhf. It is a pole
    of the response at -q (chitk.chiAB.chiAB_q), so the kernel is built at
    -q, the bare response and V together.

    The kernel of the scan is the one at a fixed chemical potential at
    every q, q=0 included, also for a loop that held its filling
    (chitk.channelchi.kernel_poles).

    A superconducting Nambu Hamiltonian is refused
    (chitk.channelchi.refuse_pole_scan): its collective modes are the
    zeros of one kernel of the charge, the spin and the pairing, and which
    of them this routine should return is not built."""
    from .rpa import rpa_kernel_poles_ops, build_ops_projectors
    from . import channelchi
    _refuse_scan_keywords(kwargs,"magnon_bands")
    channelchi.refuse_pole_scan(H,"the scan of the magnon bands")
    if _use_pair_basis(H): # an interaction between sites
        from .pairchi import magnon_bands_pair
        # channel selects the pairs of the pole search only, so it is
        # passed here and not returned by _pair_route_kwargs, which the
        # response functions share. The default grid starts at zero: below
        # it a channel has minus the modes of the other one
        kw = _pair_route_kwargs(H,kwargs,also=("channel",),scan=True)
        if "channel" in kwargs: kw["channel"] = kwargs["channel"]
        return magnon_bands_pair(H,qpath=qpath,nq=nq,write=write,**kw)
    v = _channel_interaction(H)
    if v is not None: # the kernel of the charge and the spin together
        return channelchi.pole_bands(H,v,"spin",qpath=qpath,nq=nq,
                write=write,**channelchi.loop_kwargs(H,kwargs))
    Ss = _full_spin_operators(H)
    U = _full_spin_U(H)
    if U is None: raise ValueError("Hamiltonian has no mean-field "
            "interaction (H.V); set one first, e.g. via "
            "get_mean_field_hamiltonian")
    kwargs = _site_route_kwargs(H,kwargs) # T and mesh of the loop
    # the operator/projector tensor is q-independent: build it once and
    # reuse it at every q-point instead of rebuilding it from Ss each time
    pAs,pBs = build_ops_projectors(H,Ss)
    from ..klist import get_qpath
    qpath = get_qpath(H.geometry,qpath,nq,write=write) # the q-path
    kwargs = _path_kwargs(H,kwargs) # the bands at k, once for the path
    def f(q):
        return rpa_kernel_poles_ops(H,V=U,pAs=pAs,pBs=pBs,q=-np.array(q),
                **kwargs) # chi(-q) holds the magnons of momentum q
    outs = _map_over_q(f,qpath,**kwargs) # compute the poles at every q
    qs,ws,gammas = [],[],[] # flat storage
    for iq,poles in enumerate(outs): # loop over q-points
        for (w,g) in poles: # loop over poles found at this q
            qs.append(iq)
            ws.append(w)
            gammas.append(g)
    return np.array(qs),np.array(ws),np.array(gammas)



def _iets_nk(H,nk,default,kwargs):
    """The k-mesh of the IETS routines: the one of the mean-field loop for
    a dressed response, RPA=True on a Hamiltonian that carries an
    interaction (chitk.channelchi.loop_nk, which refuses another nk), the
    same mesh by default for the dressed response of the spinon saddle,
    which keeps another nk (chitk.channelchi.default_loop_mesh_kwargs),
    and nk or default for the bare one"""
    dressed = kwargs.get("RPA",True) and len(_interaction_matrices(H))>0
    if dressed and getattr(H,"site_spin_vertex",False):
        from .channelchi import default_loop_mesh_kwargs
        nk = default_loop_mesh_kwargs(H,{"nk": nk}).get("nk",None)
    elif dressed:
        from .channelchi import loop_nk
        return loop_nk(H,nk,default)
    return default if nk is None else nk


def get_iets_ldos(H,nk=None,delta=None,e=None,energies=None,**kwargs):
    """Return the IETS local density of state by computing the full
    spin response function. nk is the k-mesh, by default the one of the
    mean-field loop of H for the dressed response (RPA=True), and 1 for a
    Hamiltonian from no loop. delta is the broadening, by default 0.01 times
    the largest hopping. The energy is e, by default zero, or energies for
    several of them, which e takes too. Every other keyword (q, T, RPA)
    goes to spinchi_full. Returns the positions and the LDOS of every site,
    one row per energy when there are several"""
    _refuse_mode(kwargs,"get_iets_ldos")
    if e is not None and energies is not None:
        raise ValueError("get_iets_ldos takes one of e and energies, two "
                "names of the same argument, got e="+str(e)+" and energies="
                +str(energies))
    if energies is None: energies = 0. if e is None else e
    energies = np.atleast_1d(np.asarray(energies,dtype=np.float64))
    nk = _iets_nk(H,nk,1,kwargs)
    if delta is None: delta = scaled_energy(H,1e-2)
    es,chis = H.get_spinchi_full(nk=nk,
                                 energies=energies,delta=delta,**kwargs)
    # chi is a 3Nx3N tensor, resum the relevant elements
    r = H.geometry.r # positions
    n = len(r) # number of sites
    dout = [] # list
    for chi in chis:
        chi = chi.imag # take the imaginary part of the chi
        d = [np.sum([chi[n*j+i,n*j+i] for j in range(3)]) for i in range(n)]
        dout.append(d) # store
    dout = np.array(dout) # as array
    if len(energies)==1: # just one requested
        return r,dout[0] # return positions and IETS ldos
    else:
        return r,dout # return positions and IETS ldos




def get_qdos_iets(H,energies=None,
                  qpath=None,nq=None,
                  nk=None,delta=None,write=None,**kwargs):
    """Return the momentum-resolved spin response function: at the point q
    of the path the response of get_spinchi_full at -q, whose peaks at
    positive energy are the excitations of momentum q. nk is the
    k-mesh, by default the one of the mean-field loop of H for the dressed
    response (RPA=True), and 10 for a Hamiltonian from no loop. By default
    there are 100 energies from 0 to 1 and the broadening delta is 0.01, in
    units of the largest hopping"""
    _refuse_scan_keywords(kwargs,"get_qdos_iets")
    if energies is None: energies = scaled_energy(H,np.linspace(0.,1.,100))
    if delta is None: delta = scaled_energy(H,1e-2)
    nk = _iets_nk(H,nk,10,kwargs)
    if not (kwargs.get("RPA",True) and _use_pair_basis(H)): # site basis
        kwargs = _path_kwargs(H,dict(kwargs,nk=nk)) # bands at k, once
        kwargs.pop("nk")
    def f(q):
        return H.get_spinchi_full(q=-np.array(q),nk=nk,energies=energies,
                                delta=delta,**kwargs)
    #out = parallel.pcall_deep(f,qs,cores=1) # compute all
    from ..klist import get_qpath
    qpath = get_qpath(H.geometry,qpath,nq,write=write) # the q-path
#    out = [f(q) for q in qpath] # compute all
    out = _map_over_q(f,qpath,**kwargs) # compute all
    qout = [] # empty list
    chimap = [] # storage
    for o in out: # loop over qvectors
        es,chis = o[0],o[1]
        cs = [np.trace(c).imag for c in chis]
        chimap.append(cs) # store
    for q in qpath: # loop over qvectors
        qout.append([q for c in chis])
    return np.array(qout),energies,np.array(chimap) # return everythin




