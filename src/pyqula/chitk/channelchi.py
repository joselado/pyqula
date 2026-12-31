import numpy as np
from .. import algebra
from .rpadress import dress
from ..temperaturetk.defaults import kubo_temperature
from .chiAB import frequencies_and_broadening

# The dressed (RPA) response of a mean-field state with an interaction that
# couples each site only to itself (a Hubbard U), in the channels of its
# Hartree-Fock decoupling: the charge and the three spin components of
# every site, and for a Nambu Hamiltonian the real and the imaginary part
# of the onsite pairing too.
#
# The mean-field loop keeps the Hartree and the Fock term of U n_up n_dn
# (scftk.densitydensity.get_mf_normal), and on a Nambu Hamiltonian the
# anomalous term too (scftk.superscf.get_mf_bdg), the full
# Hartree-Fock-Bogoliubov decoupling, whose energy on one site is
#
#   E = U [ n^2/4 - (Sx^2 + Sy^2 + Sz^2) + (Px^2 + Py^2)/4 ]
#
# with n the charge, S the spin and the two Hermitian pairing operators
#
#   Px = c^dag_up c^dag_dn + c_dn c_up,  Py = i (c_dn c_up - c^dag_up c^dag_dn)
#
# so <c_dn c_up> = (Px - i Py)/2. The linear response of the converged state
# is chi = chi0 (1 - V chi0)^-1, with chi0 the bare response of these
# operators on every site and V the second derivative of E,
#
#   V = diag(U/2, -2U, -2U, -2U, U/2, U/2)   in the order (n, Sx, Sy, Sz, Px, Py)
#
# without the last two entries on a Hamiltonian with no Nambu spinor. The
# spin entry and the charge entry alone are the vertices that
# chitk.spinchi and chitk.densitychi had. Dressing the channels together
# is what makes the response the derivative of the loop, because chi0
# mixes them: Sz with the charge in any magnetized state away from
# particle-hole symmetry, the charge with Px in any superconductor away
# from half filling, the charge with Py at finite frequency. On a
# ferromagnetic chain (U=4, onsite 1.0, T=0.1) the spin vertex alone gives
# zz = -0.100014 and the charge vertex alone nn = -0.153854, where the
# derivatives of the loop are -0.076808 and -0.189552, which the four
# channels give. In a superconductor the rotation of the phase of the
# pairing is a zero mode of 1 - chi0 V at q=0, w=0 (the
# Anderson-Bogoliubov mode), and the charge response at q=0 vanishes at
# any finite frequency. This is the generalized RPA of arXiv:0904.4474,
# Eq. (20) and Appendix B, which has the charge and the pairing channels
# (its D = diag{2,1,1} for rho = n/2, Delta and Delta^dag, and an
# interaction -U); the spin entry is the Fock term of the same decoupling.
# The derivation with every factor, and the measurements, are in
# future_development/nambu_generalized_rpa.md.

# the order of the channels: the six of a Nambu Hamiltonian, and the first
# four of a Hamiltonian without the Nambu spinor, see channel_names
CHANNELS = ("n","sx","sy","sz","px","py")

_BLOCKS = {"charge":(0,1),"spin":(1,4)} # block -> its range of channels

# the broadening of the bare response in its static limit, see _dressed_q
STATIC_DELTA = 1e-12

# a Nambu Hamiltonian is a superconductor when its largest anomalous entry
# is above this fraction of its largest hopping, see is_superconducting
PAIRING_TOL = 1e-4

# two channels are coupled when their entry of the kernel is above this
# fraction of its largest entry at some frequency, see _decoupled_groups
COUPLING_TOL = 1e-10

# the number of electrons is not projected out of a bare response whose
# entry between the total number and itself is below this fraction of its
# largest entry: there is nothing to project then, see fixed_number
NUMBER_TOL = 1e-12


def get_block_names():
    """The names block= of dressed_response and kernel_poles accept"""
    return list(_BLOCKS)


def channel_names(h):
    """The channels of the Hamiltonian h, in their order: the charge and
    the three spin components, and for a Nambu Hamiltonian the two
    Hermitian onsite pairing operators too"""
    return CHANNELS if h.has_eh else CHANNELS[:4]


def _site_matrices(nambu):
    """The channel matrices of one site, in the order of CHANNELS.

    Without Nambu, in the spinor (c_up, c_dn): the identity, the charge n,
    and sigma/2, the spin S. With Nambu, in the spinor (c_up, c_dn,
    c^dag_dn, -c^dag_up): tau_z, sigma/2 on the electrons and on the holes
    alike, tau_x and tau_y. A one-body operator is there (1/2) Psi^dag O
    Psi plus a constant, so that these are n - 1, the spin S, Px and Py"""
    s0 = np.identity(2,dtype=np.complex128)
    sx = np.array([[0.,1.],[1.,0.]],dtype=np.complex128)
    sy = np.array([[0.,-1j],[1j,0.]],dtype=np.complex128)
    sz = np.array([[1.,0.],[0.,-1.]],dtype=np.complex128)
    if not nambu: return [s0,sx/2.,sy/2.,sz/2.]
    return [np.kron(sz,s0),np.kron(s0,sx)/2.,np.kron(s0,sy)/2.,
            np.kron(s0,sz)/2.,np.kron(sx,s0),np.kron(sy,s0)]


def channel_operators(h):
    """The channel operators of a spinful Hamiltonian, as dense matrices
    of the whole cell, in the order of channel_names(h).

    Without Nambu: the identity (the charge) and sigma/2 (the spin). With
    Nambu: tau_z (the charge minus one), sigma/2 on the whole Nambu space
    (the spin), and the pairing tau_x = spair + spair^dag and
    tau_y = -i (spair - spair^dag), with spair the registry operator; the
    bare response of these is the physical one with the factor 1/2 of
    chitk.chiAB._nambu_factor"""
    from .. import check
    check.require_spin(h,"the response in the channels of the onsite "
            "interaction")
    def matrix(name):
        return np.array(algebra.todense(h.get_operator(name).get_matrix()),
                dtype=np.complex128)
    spin = [matrix("sx")/2.,matrix("sy")/2.,matrix("sz")/2.]
    if not h.has_eh:
        return [np.identity(spin[0].shape[0],dtype=np.complex128)] + spin
    sp = matrix("spair") # (tau_x + i tau_y)/2
    return [matrix("tauz")] + spin + [sp + sp.conj().T,
            -1j*(sp - sp.conj().T)]


def channel_projectors(h):
    """The matrices P_i O_a, the channel a on the site i, at the index
    a N + i (the order of chitk.rpa.build_ops_projectors), 4N of them and
    6N for a Nambu Hamiltonian. P_i is the projector of operators.index,
    which knows where the site sits in the basis: the Nambu basis orders
    by site first, then electron and hole, then spin"""
    from .. import operators
    ops = channel_operators(h)
    projs = [np.array(algebra.todense(operators.index(h,n=[i]).get_matrix()),
            dtype=np.complex128) for i in range(len(h.geometry.r))]
    return np.array([p@o for o in ops for p in projs])


def channel_vertex(h,v):
    """The vertex of the interaction v in the channels of h, 4N x 4N and
    6N x 6N for a Nambu Hamiltonian. v is the 2N x 2N matrix of the cell
    (0,0,0) that the mean-field loop decoupled (up and down of every
    site), which must couple each site only to itself.

    The vertex is read from the decoupling of the loop itself,
    scftk.densitydensity.get_mf_normal and, for a Nambu Hamiltonian,
    scftk.superscf.get_mf_bdg, which are linear in the density matrix: the
    density matrix with unit expectation value of one channel goes in, and
    the mean field that comes out is projected on the channels. So it
    carries every factor of the loop, whatever way v stores U. For a
    Hubbard U it is diag(U/2, -2U, -2U, -2U) on every site, with
    (U/2, U/2) for the two pairing channels of a Nambu Hamiltonian."""
    nambu = h.has_eh
    if nambu: from ..scftk.superscf import get_mf_bdg as get_mf
    else: from ..scftk.densitydensity import get_mf_normal as get_mf
    ops = _site_matrices(nambu)
    nc = len(ops) # channels per site
    n = len(h.geometry.r)
    v = np.array(algebra.todense(v),dtype=np.complex128)
    out = np.zeros((nc*n,nc*n),dtype=np.float64)
    done = dict() # one block per different 2 x 2 block of v
    for i in range(n):
        vi = np.array(v[2*i:2*i+2,2*i:2*i+2])
        key = vi.tobytes()
        if key not in done:
            mc = np.zeros((nc,nc),dtype=np.float64)
            for (b,ob) in enumerate(ops):
                # <O_b> = Tr(O_b rho) = 1, with the 1/2 of the Nambu
                # basis, and the loop takes the transpose of rho as its
                # density matrix
                rho = (2. if nambu else 1.)*ob/np.trace(ob@ob).real
                mf = get_mf({(0,0,0):vi},{(0,0,0):rho.T.copy()})
                mf = np.array(algebra.todense(mf[(0,0,0)]))
                for (a,oa) in enumerate(ops):
                    mc[a,b] = (np.trace(oa@mf)/np.trace(oa@oa)).real
            done[key] = mc
        mc = done[key]
        for a in range(nc):
            for b in range(nc): out[a*n+i,b*n+i] = mc[a,b]
    return out


def takes_channels(h):
    """True when the dressed responses of h are built in the channels of
    this module: a spinful Hamiltonian whose interaction, if it has one,
    couples each site only to itself. What is left out keeps its own
    route:

    - a recorded interaction between sites, which goes to the pair basis
      (chitk.spinchi._use_pair_basis)
    - the bond-only spinon saddle (h.site_spin_vertex), whose vertex is
      J(q) in the spin channel alone
    - a Hamiltonian without Nambu spinor that is the same for the two
      spins and does not mix them (chitk.localspinchi.is_spin_degenerate).
      There the bare response has no entry between the charge and the
      spin, exactly, so the vertex of the spin alone and the one of the
      charge alone give the same numbers as the four channels, and the
      charge response costs 16 times less"""
    if not h.has_spin: return False
    if getattr(h,"site_spin_vertex",False): return False
    from .spinchi import _use_pair_basis
    if _use_pair_basis(h): return False
    if h.has_eh: return True
    from .localspinchi import is_spin_degenerate
    return not is_spin_degenerate(h)


def recorded_interaction(h,refuse=True):
    """The onsite interaction that the mean-field loop of h decoupled, as
    the 2N x 2N matrix channel_vertex takes, or None when h carries none.
    With refuse=False an interaction this vertex cannot carry gives None
    too, for the callers that fall back to the vertex of one channel on a
    normal state.

    The loop of integration="ed" (scftk.spinspin.VJinteraction) keeps the
    density-density part in h.Vchannels["d"], and the loops of
    scftk.densitydensity keep it in h.V with no h.Vchannels.
    An interaction between sites, and an onsite part of the exchange
    channels (it comes from a Jr that does not vanish at zero distance),
    are refused: the loop decouples the first on the bonds and the second
    in rotated spin frames, and this vertex has neither"""
    from .spinchi import _interaction_matrices, _is_site_local
    from ..bsetk.interaction import V2dict
    if len(_interaction_matrices(h))==0: return None
    if not _is_site_local(h):
        if not refuse: return None
        raise NotImplementedError("the dressed response of a "
                "superconducting Nambu Hamiltonian whose interaction "
                "couples different sites is "
                "not implemented: the mean-field loop decouples a bond in "
                "the Fock and in the pairing channel too, and the vertex "
                "of the site basis, one index per site, has no place for "
                "them. It takes an onsite interaction (a Hubbard U)")
    def onsite(V):
        return np.array(algebra.todense(V2dict(V)[(0,0,0)]),
                dtype=np.complex128)
    ch = getattr(h,"Vchannels",None)
    if ch is None: v = onsite(h.V)
    else:
        for name in ("x","y","z"):
            if ch.get(name,None) is None: continue
            if np.max(np.abs(onsite(ch[name])))>1e-12:
                if not refuse: return None
                raise NotImplementedError("the dressed response of a "
                        "superconducting Nambu "
                        "Hamiltonian with an onsite part in the exchange "
                        "channel '"+name+"' of its mean field (a Jr that "
                        "does not vanish at zero distance) is not "
                        "implemented: the vertex is read from the "
                        "density-density channel only. Use a Hubbard U "
                        "for the onsite interaction")
        if ch.get("d",None) is None: return None
        v = onsite(ch["d"])
    if np.max(np.abs(v))==0.: return None # no interaction, nothing to dress
    return v


def is_superconducting(h):
    """True for a Nambu Hamiltonian with a condensate: its largest
    anomalous entry (scftk.superscf.pairing_amplitude) is above PAIRING_TOL
    times its largest hopping, the largest normal entry between two
    different sites (multicell.hopping_scale).

    This one test decides everything that is special to a superconductor
    here: the static rule at q=0, the U of the loop, and the refusals of
    dressed_response, chitk.densitychi and refuse_pole_scan. A
    Nambu Hamiltonian that fails it is treated as a normal state.

    The threshold has to sit above the pairing that a loop leaves in a
    normal state. A loop above the critical temperature does not end at
    zero pairing but at the residual of its tolerance: the attractive
    chain with U=-2 at T=0.8 keeps about 2e-6 at the default tol=1e-5.
    The Hamiltonian does not record the tolerance of its loop, so the
    threshold is relative to the energy scale of the Hamiltonian, 1e-4 of
    its largest hopping, about 50 times that residual. A condensate below
    it, a state so close to the critical temperature that its pairing is
    under 1e-4 of the hopping, is treated as normal.

    The scale is the hopping and not the largest entry, because an onsite
    energy says nothing about the bands the pairing lives in: a vacancy
    written as an onsite energy of 1e4 on one site of a 2x2 square
    supercell (U=-3, pairing 0.83) would otherwise switch the
    superconductor off."""
    if not h.has_eh: return False
    from ..scftk.superscf import pairing_amplitude
    from ..multicell import hopping_scale
    return pairing_amplitude(h)>PAIRING_TOL*hopping_scale(h)


def refuse_pole_scan(h,what):
    """Raise for a scan of the poles of an RPA kernel on a superconducting
    Nambu Hamiltonian; what names the routine. The collective modes of a
    superconductor are the zeros of the one kernel of the six channels (the
    phase mode, the modes at the pair-breaking edge and the spin modes
    together), and the spin-only and the charge-only kernel miss the phase
    mode and the coupling between the channels. Which of those zeros a
    routine named after magnons or plasmons should return is not built,
    see future_development/nambu_generalized_rpa.md"""
    if not is_superconducting(h): return
    from ..scftk.superscf import pairing_amplitude
    raise NotImplementedError(str(what)+" is not implemented for a "
            "superconducting Nambu Hamiltonian (pairing amplitude "
            +str(pairing_amplitude(h))+"): its collective "
            "modes are the zeros of one kernel that couples the charge, "
            "the spin and the pairing on every site, and a kernel of the "
            "spin or of the charge alone misses the phase mode. The "
            "dressed responses h.get_spinchi_full() and "
            "h.get_densitychi_RPA() have that coupling; for a normal "
            "state, remove the Nambu spinor with h.remove_nambu()")


def loop_nk(h,nk,default):
    """The k-mesh of a response dressed on the mean field h: nk if given,
    else the mesh the self-consistent loop of h was converged on (h.nk),
    else default, the routine's own mesh for a Hamiltonian that does not
    come from a loop. An nk given that is not the mesh of the loop raises
    ValueError. A 0D Hamiltonian has no mesh, and its nk is not read.
    A Hamiltonian from a loop (h.integration) that has no mesh raises
    ValueError for any nk: it is the supercell of a converged state whose
    repetitions do not divide the mesh of the loop, a supercell that is
    not diagonal (htk.supercell.supercell_nk), or a ribbon cut from a
    converged bulk (htk.supercell.bulk2ribbon), so no mesh of it is the
    one the state is self-consistent on.

    The reason is that the state is self-consistent on the mesh of its
    loop and on no other one. The zero modes of the kernel 1 - chi0 V, the
    rotation of the spin of a magnet and of the phase of a
    superconductor, are exact only with the bare response summed on that
    mesh. On a ferromagnetic chain (U=4, onsite 1.0, nk=40, fermi=0.,
    loop of "ed") the residual of the kernel on the generator of the
    rotation is 2e-12 on nk=40 and 4.3e-4 on nk=60 at T=0.1, and 8e-13
    and 2.4e-2 at T=0.02. On the attractive chain converged at nk=8 the
    charge response at q=0 and w=0.02 is 1.6e-4 on nk=8 and 0.46 on
    nk=60, where the charge is not conserved. The mesh is compared per
    periodic direction, so nk=8 and nk=[8,8] are the same mesh of a 2D
    loop"""
    hnk = getattr(h,"nk",None) # absent on older pickles
    if h.dimensionality==0: return default if nk is None else nk
    if hnk is None:
        if getattr(h,"integration",None) is not None:
            raise ValueError("this Hamiltonian comes from a mean-field "
                    "loop (integration='"+str(h.integration)+"') and has no "
                    "k-mesh on which it is self-consistent: it is a "
                    "supercell whose repetitions do not divide the nk of "
                    "the loop, a supercell that is not diagonal, or a "
                    "ribbon cut from a converged bulk. A response dressed "
                    "on it loses the Goldstone mode and the conservation "
                    "of the charge on any mesh. Converge the mean field of "
                    "that Hamiltonian itself, or build a supercell with "
                    "repetitions that divide the nk of the loop")
        return default if nk is None else nk
    if nk is None: nk = hnk
    if _mesh(nk,h.dimensionality)==_mesh(hnk,h.dimensionality):
        require_mesh_occupations(h)
        return nk
    raise ValueError("a response dressed on a mean field is summed on the "
            "k-mesh its loop was converged on, nk="+str(hnk)+" (h.nk), "
            "and got nk="+str(nk)+": on another mesh the state is not "
            "self-consistent, and the Goldstone mode of a magnet and the "
            "conservation of the charge of a superconductor are lost. "
            "Leave nk unset, or converge the mean field with nk="+str(nk))


def require_mesh_occupations(h,tol=1e-4):
    """Refuse the dressed response of a normal state whose loop filled the
    states with simplex weights, when the Fermi-Dirac occupations at the
    points of the mesh, those of the bare response, give another density
    matrix: the state is not self-consistent on that sum.

    With one site per cell, m the moment of the loop and m0 the one of the
    same bands on the points of the mesh, the q=0 magnon is at U(m-m0) and
    not at zero, and the static transverse response in a field B along the
    moment is (m0/2)/(2B+U(m-m0)) and not m/(4B). On the triangular lattice
    (U=6, filling 0.4, B=0.05, T=1e-7) this is 0.91 instead of 3.44 at
    nk=12 and 4.86 instead of 3.31 at nk=48. An insulator at a low
    temperature has the same matrix in both, and so has a Nambu state,
    whose simplex weights are the sum over the points."""
    if h.has_eh or getattr(h,"integration",None) not in ("triangle","qtci"):
        return
    from ..temperaturetk.occupations import loop_simplex_dm
    T = h.temperature
    ds = [(0,0,0)]
    dm = loop_simplex_dm(h,ds,T=T,nk=h.nk)
    if dm is not None:
        from ..densitymatrix import full_dm_accumulate
        dg = full_dm_accumulate(h,nk=h.nk,delta=max(T,1e-12),ds=ds)
        d = np.max(np.abs(np.array(dm[ds[0]])-np.array(dg[ds[0]])))
        what = "whose density matrix differs from that sum by %.1e"%d
    else: # a supercell, or a term added after the loop: the simplex weights
        # are not known. A band with one occupation over the whole mesh is
        # filled the same way by the simplices and by the points
        from ..dmtk.simplexdm import _Mesh
        from .kernelchern import fermi_occupations
        from .chiAB import degenerate_tol
        n = fermi_occupations(np.array(_Mesh(h,h.nk).energies()),T,
                degenerate_tol(h))
        d = np.max(np.max(n,axis=0)-np.min(n,axis=0))
        what = ("which fills the partly occupied bands of this Hamiltonian "
                "in another way")
    if d<tol: return
    raise NotImplementedError("the dressed response sums the points of the "
        "k-mesh with the Fermi-Dirac occupations, and the mean field was "
        "converged with integration='"+str(h.integration)+"', "+what+". The "
        "state is then not self-consistent on that sum, and the magnon at "
        "q=0 of a magnet is not at zero energy. Converge the mean field with "
        "integration='ed'")


def _mesh(nk,dim):
    """The k-mesh nk as one number per periodic direction"""
    nks = np.asarray(nk,dtype=float).ravel()
    if len(nks)==1: nks = np.repeat(nks,dim)
    return tuple(nks[:dim]) if len(nks)>=dim else tuple(nks)


def loop_mesh_kwargs(h,kwargs):
    """kwargs with nk resolved by loop_nk, left out when neither the call
    nor the loop gives one, so that the routine keeps its own default"""
    nk = loop_nk(h,kwargs.get("nk",None),None)
    if nk is None: return kwargs
    return dict(kwargs,nk=nk)


def default_loop_mesh_kwargs(h,kwargs):
    """kwargs with nk=None read as the k-mesh of the mean-field loop of h
    (h.nk), and an nk given kept as it is. This is the rule of a response
    that no zero mode ties to the mesh of its loop, the spin response of
    the bond-only spinon saddle (h.site_spin_vertex), whose loop has no
    broken symmetry: it starts on the mesh of the loop, and a coarser or a
    finer mesh can be asked for. Without a mesh of the loop the routine
    keeps its own default"""
    if kwargs.get("nk",None) is not None: return kwargs
    nk = getattr(h,"nk",None) # absent on older pickles
    if nk is None: return kwargs
    return dict(kwargs,nk=nk)


def spin_vertex_nk(h,nk,default):
    """The k-mesh of the bubble that is dressed with the spin vertex of h
    (chitk.spinchi._full_spin_U): loop_nk, except for the bond-only spinon
    saddle (h.site_spin_vertex), which keeps an nk given, see
    default_loop_mesh_kwargs. default is the routine's own mesh, for a
    Hamiltonian that does not come from a loop"""
    if getattr(h,"site_spin_vertex",False): return own_nk(h,nk,default)
    return loop_nk(h,nk,default)


def require_loop_occupations(h,nk,T,tol=1e-6):
    """Raise a ValueError when the occupations at the temperature T of a
    kernel that is dressed with the spin vertex of h differ by more than tol
    on the k-mesh from the ones the loop of h was converged with, at
    h.temperature. As with another k-mesh (spin_vertex_nk), the interaction
    then does not belong to the bubble, the Goldstone mode is not a zero of
    the kernel and its other zeros are the modes of no state. A level at the
    Fermi energy filled to one half has the same occupation at every T, and
    one filled to another fraction only at the temperature of the loop. The
    bond-only spinon saddle (h.site_spin_vertex), which breaks no symmetry,
    takes any T"""
    Th = getattr(h,"temperature",None) # absent on older pickles
    if Th is None or getattr(h,"site_spin_vertex",False): return
    from ..filling import eigenvalues
    from .kernelchern import fermi_occupations
    from .chiAB import degenerate_tol
    tol0 = degenerate_tol(h) # of a level at the Fermi energy
    e = np.array(eigenvalues(h,nk=nk))
    d = np.max(np.abs(fermi_occupations(e,Th,tol0)
                - fermi_occupations(e,T,tol0)))
    if d<=tol: return
    raise ValueError("the mean field of this Hamiltonian was converged at "
        "h.temperature=%g, and the kernel takes the occupations at T=%g, "
        "which differ from those of the loop by up to %.1e, so its modes "
        "are not the ones of the mean field. Pass T=h.temperature, which "
        "takes the occupations of the loop. If the thermal pairs then close "
        "the gap of the continuum, as in an antiferromagnet at a high "
        "temperature, converge the mean field at a lower temperature, or "
        "use h.get_magnon_bands with method='pair', which takes the "
        "occupations of the loop too"%(Th,T,d))


def own_nk(h,nk,default):
    """The k-mesh of a response that no zero mode ties to the loop of h:
    nk if given, else the mesh of that loop, else default"""
    nk = default_loop_mesh_kwargs(h,dict(nk=nk))["nk"]
    return default if nk is None else nk


def loop_kwargs(h,kwargs):
    """The keyword arguments of a response dressed with the interaction
    that the mean-field loop of h recorded: the temperature, the
    occupations and the k-mesh of that loop
    (chitk.spinchi._site_route_kwargs, loop_nk), and for a superconductor
    (is_superconducting) the refusal of a state whose loop did not sum
    over every state of the mesh (require_grid_sum). The zero mode of the
    phase and the conservation of the charge hold only with the sum over
    the mesh of the loop.

    The response of a normal state is the one of its mean field summed
    over the mesh of the loop, the grid sum, which is the derivative of a
    loop of "ed". A loop of "triangle" or "qtci" fills a metal with other
    weights, and loop_nk refuses it, see require_mesh_occupations. An
    insulator has the same occupations in both, and it is served."""
    from .spinchi import _site_route_kwargs
    out = _site_route_kwargs(h,kwargs)
    if is_superconducting(h): require_grid_sum(h,out)
    return out


def sums_every_state(h):
    """True when the pairing of h is a fixed point of the sum over every
    state of the uniform k-mesh with the Fermi-Dirac weights, the sum
    that builds the bare response, as far as the record of its loop
    tells: a Hamiltonian from no loop (h.integration is None), a loop of
    "ed", a loop of "ultracell" without an energy cut (h.energy_cut), which
    is the supercell in another basis, and a loop that ended without a
    condensate (h.condensate), whose pairing, if any, was set by hand
    afterwards. A record without h.condensate, from an old file, is read
    by the name of its loop"""
    loop = getattr(h,"integration",None) # None: no loop, or an old file
    if loop is None or loop=="ed": return True
    if getattr(h,"condensate",None) is False: return True
    if loop=="ultracell" and getattr(h,"energy_cut",None) is False:
        return True
    return False


def require_grid_sum(h,kwargs):
    """Refuse the response of a superconductor dressed with the
    interaction of its mean-field loop when the loop, or the bare response
    of the call, does not sum over every state of the uniform k-mesh with
    the Fermi-Dirac weights: a loop that ended with a condensate and
    whose record (sums_every_state) is not one of that sum, or
    integration="triangle" in kwargs.

    The reason is that the rotation of the phase is a zero mode of the
    kernel, and the charge is conserved, only when the pairing is a fixed
    point of the same sum that builds the bare response. The bare
    response is the Lindhard sum over the mesh with the Fermi-Dirac
    weights, the derivative of the density matrix of a loop of "ed". A
    loop of "triangle" or "qtci" fills the states with the weights of the
    linear simplices and a loop of "kpm" with a Chebyshev polynomial of
    the energy, so its pairing is not a fixed point on the mesh: summed
    there, the state is the one of a small pair field set by hand, and its
    phase mode has a gap. On the attractive chain (U=-2, onsite 0.4,
    T=0.1, nk=12, fermi=0., delta=1e-3) the charge response at q=0, at
    w=0.02 and w=0.3, is 2.4e-4 and 1.6e-5 after a loop of "ed", of the
    order of delta, 0.92 and 5.6e-2 after "triangle", 0.43 and 3.8e-3
    after "kpm" with 200 polynomials and 5.2e-2 and 2.4e-4 with 800. The
    triangle integration of the bare response is another quadrature of
    the Lindhard sum and not the derivative of any loop: 0.57 and 14 after
    a loop of "ed".

    On a Nambu Hamiltonian at T=0 a loop of "triangle" is the step of
    "ed" on the same mesh, and the two states are the same to rounding
    (6.7e-16 on that chain at T=1e-7). Such a state is refused all the
    same, by the name of its loop, and the loop of "ed" gives it back. At
    T=0.1 the two states differ, a pairing of 0.3944 and 0.3867 on that
    chain, so the response after "ed" is the one of another state. The
    loop of "ed" started from the mean field of the triangle state (mf=)
    takes 80 iterations there, and 105 from the guess (tol=1e-10).

    A loop of "ultracell" fills its states with the Fermi-Dirac weights,
    as "ed" does. With an energy cut (emax=, window=) it keeps only the
    states inside the cut, and the states outside do not respond, so its
    pairing is the fixed point of a cut sum and it is refused. On a chain
    of 6 cells with the onsite modulation 0.3 cos(2 pi x/6) (U=-2, onsite
    0.4, filling=0.28, T=0.02, nk=3, delta=1e-3) the total charge
    response at q=0, at w=0.02 and w=0.3, is 3.7 and 0.13 with emax=1.5,
    where the loop of "ed" gives 2.2e-6 and 9.7e-9. Without a cut the
    ultracell is the supercell, with the same pairing, 0.416164, and it
    is served.

    A gap set by hand is served, whatever loop made the state under it.
    Creating the Nambu spinor (superconductivity.turn_nambu, which
    setup_nambu_spinor, add_swave and add_pairing go through) clears the
    record of a loop of the normal state, and a loop of a Nambu
    Hamiltonian that ended without a condensate records it (h.condensate,
    scftk.superscf.record_loop_state), so the pairing added after either
    is an external pair field. On a ferromagnetic chain (U=4, onsite 1.0,
    nk=40, T=0.1, fermi=0.) from a loop of "triangle" with add_swave(0.1)
    the charge response at the same q, w and delta is 0.0126 and 0.0210,
    and 0.0128 and 0.0153 when the loop had the Nambu spinor already.

    The bare response on the weights of the loop, which would keep the
    state of a loop of "triangle" or "kpm", is not built, see
    future_development/nambu_generalized_rpa.md"""
    from .. import keywords
    from .chiAB import get_integration_names
    loop = getattr(h,"integration",None) # None: no loop, or an old file
    if not sums_every_state(h):
        what = "'"+str(loop)+"'"
        if loop=="ultracell": what += " with an energy cut"
        raise NotImplementedError("the dressed response of a "
                "superconducting Nambu Hamiltonian from a mean field "
                "converged with integration="+what+" is not "
                "implemented: the bare response sums over every state of "
                "the uniform k-mesh, and the phase mode and the "
                "conservation of the charge hold only when the pairing is "
                "a fixed point of that same sum. It requires a mean field "
                "converged with integration='ed' (the default), or an "
                "ultracell without a cut")
    names = get_integration_names() # an unknown one is refused by chiAB_q
    bare = keywords.canonical(kwargs.get("integration","grid"),names)
    if bare in names and bare!="grid":
        raise NotImplementedError("the dressed response of a "
                "superconducting Nambu Hamiltonian with integration='"
                +str(bare)+"' of the bare response is not implemented: "
                "the phase mode and the conservation of the charge hold "
                "only with the sum over the uniform k-mesh that the "
                "mean-field loop converged the pairing on. It requires "
                "integration='grid' (the default)")


def _dressed_q(h,V,pAs,q,static_rule=True,ops=None,**kwargs):
    """The dressed response of the channel operators at one q, (energies,
    one matrix per energy, 4N x 4N or 6N x 6N), through
    chitk.rpa.chi_ops_RPA. V is the vertex, a matrix or the dict of an
    interaction between cells (the bonds of dressed_response). ops are
    the channel operators of the whole cell for
    chitk.rpa.mode_rpa="sequential", which projects them on the sites
    itself (_cell_operators); a Nambu Hamiltonian has none and takes the
    vectorized mode only.

    The steps are the bare response, the static rule of a superconductor
    on it, the projection of a state that held its filling
    (holds_number, fixed_number) at the uniform point (is_uniform), and
    the dressing chi0 (1 - V chi0)^-1. Without the middle two it is what
    chitk.rpa.chi_ops_RPA returns with the vertex.

    With static_rule, which dressed_response sets for a superconductor
    (is_superconducting), at q=0 (a reciprocal lattice vector included,
    and only the periodic directions count, is_uniform)
    the entry at w=0 (abs(w) below STATIC_DELTA, so that the middle of
    np.arange(-0.3,0.31,0.1), 5.6e-17, counts) takes the bare response in
    its static limit, delta=STATIC_DELTA, at the temperature of the call.
    The reason is that at q=0 the bare coupling of the charge to the phase
    of the pairing is proportional to the frequency, and the kernel of the
    phase mode to its square, a zero mode. With the Lorentzian broadening
    the frequency is w - i delta, so at w=0 the plain inverse divides the
    square of a coupling of order delta by a kernel of order delta^2 plus
    the residual of the loop, and returns a number that depends on which
    is larger. On the attractive chain without a Zeeman field (U=-2,
    onsite 0.4, T=0.1, nk=100, loop tol=1e-12) the plain inverse gives the
    charge response -0.5936, the derivative of the loop, for delta up to
    1e-10, about -0.61 at 1e-7 (a value that moves with the residual of
    the loop), -0.008 at 1e-5 and -0.0103 from 1e-3 on, the thermal term
    of the degenerate pairs alone. In the static limit the coupling
    vanishes and the inverse is the derivative of the loop (the form the
    Mermin broadening of chitk.chiAB has at w=0). The block of the phase
    itself is then of order one over the residual of the loop, which is
    the answer: the uniform static phase response of a superconductor is
    infinite. A normal state has no such zero mode and keeps the plain
    inverse at every frequency."""
    from . import rpa
    if rpa.mode_rpa!="vectorized" and ops is None:
        raise NotImplementedError("the dressed response of a Nambu "
                "Hamiltonian is built with the projected operators of its "
                "six channels, which only chitk.rpa.mode_rpa='vectorized' "
                "takes, got mode_rpa='"+str(rpa.mode_rpa)+"'")
    def bare(**kw): # the bare response of the channels
        return rpa.chi_ops_RPA(h,ops=ops,pAs=pAs,pBs=pAs,V=None,q=q,**kw)
    (es,chi0) = bare(**kwargs)
    es,chi0 = np.asarray(es),np.array(chi0)
    uniform = is_uniform(h,q) # q=0 in the periodic directions, or 0D
    static = np.abs(es)<STATIC_DELTA
    if static_rule and uniform and np.any(static):
        T = kubo_temperature(kwargs.get("T",None),
                frequencies_and_broadening(h,delta=kwargs.get("delta"))[1])
        kw = dict(kwargs,energies=np.array([0.]),delta=STATIC_DELTA,T=T)
        chi0[static] = bare(**kw)[1][0]
    if uniform and holds_number(h): # a loop that held its filling
        one = number_vector(h)
        # a superconductor at its static point only, a normal state at
        # every frequency, see fixed_number
        which = np.where(static)[0] if static_rule else range(len(es))
        for k in which: chi0[k] = fixed_number(chi0[k],one)
    Vq = rpa.interaction_at_q(V,h,q)
    return es,dress(chi0,Vq) # chi0 (1 - V chi0)^-1, one batched solve


def is_uniform(h,q):
    """True when a field of wavevector q is uniform on h: a 0D
    Hamiltonian, or q zero modulo a reciprocal lattice vector in the
    periodic directions. The components of q beyond the dimensionality do
    nothing, so q=[0,0.3,0] is the uniform point of a chain. The zero of a
    scan carries the rounding of its steps, -1.1e-16 in the middle of
    np.arange(-0.5,0.51,0.1), so q is compared to 1e-9"""
    from .chiAB import _q_vector
    dim = h.dimensionality
    if dim==0: return True
    qv = _q_vector(q)[0:dim]
    return bool(np.all(np.abs(qv - np.round(qv))<1e-9))


def holds_number(h):
    """True when the mean-field loop that made h held one filling
    (h.holds_filling, written by the loops of scftk): it searched its
    chemical potential at every step, so the state answers a uniform field
    with the number of electrons held. False for a loop at a given
    chemical potential (fermi=), and for a Hamiltonian from no loop, from
    a loop that holds a filling per site, and from a file saved before the
    record existed"""
    return getattr(h,"holds_filling",None) is True


def number_vector(h):
    """The total number of electrons of the cell as a vector of the
    channels of h: one on the charge of every site, zero elsewhere"""
    n = len(h.geometry.r)
    out = np.zeros(len(channel_names(h))*n)
    out[0:n] = 1.
    return out


def fixed_number(chi0,one):
    """The bare response chi0 of a state that holds its number of
    electrons, at one frequency: chi0 - (chi0 1)(1 chi0)/(1 chi0 1), with 1
    the vector of the total number (number_vector, or its form in another
    basis). Dressed afterwards, chi0N (1 - V chi0N)^-1, it is the response
    chi_ab - chi_an chi_nb/chi_nn of the dressed chi, the derivative of a
    mean-field loop that holds the filling.

    The reason is that such a loop answers a field with a shift dmu of
    its chemical potential, a field -dmu on the total number N. So the
    change of the channels is chi0 (phi - dmu 1), with phi the field and
    the mean field of the change, and dmu is what keeps 1.dO = 0. This is
    one linear system with the dressing, so projecting the bare response
    and dressing gives the same matrix as dressing and projecting. The
    bare form is the stable one: the bare response is exact to rounding,
    and what is inverted afterwards has no large entry. On a six-site
    island with a doublet at the Fermi level at T=1e-7, where the response
    at fixed chemical potential has entries of 1e5, the summed trace is
    106.422006 and moves by 1e-10 under a spin rotation.

    At a finite frequency, for a normal state. At q=0 the bare response of
    the package is R(w) + g(w) C, with R the pairs of different energy, C
    the degenerate pairs with the weight f', and g = i delta/(i delta - w)
    (chitk.chiAB.lindhard_pair). The term g C is the relaxation of the
    occupations to the equilibrium of the instantaneous field at the rate
    delta, and the total number has no matrix element between two
    different states, so R 1 = 0. If the occupations relax at a shifted
    chemical potential that keeps N, the same algebra gives
    R + g [C - (C 1)(1 C)/(1 C 1)], which is this formula on chi0, since
    chi0 1 = g C 1. So the projection applies at every frequency, it is
    the static response of the loop at w=0, its correction to chi0
    vanishes as delta/w, and 1.chi = 0 exactly. The dressed responses of
    the two ensembles approach each other in the same way, unless a level
    sits at the Fermi energy at low temperature: C grows as 1/T, g C is
    still large at w of many delta, and the difference stays (an island of
    6 sites with V1 at T=1e-7 and delta=0.05: 0.88 of 0.90 at w=0 and 0.55
    at w=1). It is the response of this relaxation model with
    the number conserved (the construction of Mermin, Phys. Rev. B 1,
    2362, for every channel), and not that of a closed system with
    unitary dynamics: at q=0 of a collinear magnet zz is g(w) times a
    constant in both ensembles, where unitary dynamics gives zero at any
    finite frequency.

    A superconductor takes the projection at its static point only
    (_dressed_q). At a finite frequency its six channels conserve the
    charge already, and the bare BdG response is not conserving, so its
    1 chi0 1 is no measure of a number fluctuation: on an attractive chain
    it dips to 3e-4 at one frequency.

    Nothing is projected when 1 chi0 1 is below NUMBER_TOL of the largest
    entry of chi0, a state with no level at the Fermi energy. For a
    normal state 1 C 1 is minus the sum of |f'| over the states and bounds
    every entry of C, so what is skipped is below that fraction too"""
    u = chi0@one
    d = one@u
    if np.abs(d)<=NUMBER_TOL*np.max(np.abs(chi0)): return chi0
    return chi0 - np.outer(u,one@chi0)/d


def _cell_operators(h):
    """The channel operators of a Hamiltonian without Nambu spinor as
    operators of the whole cell, which chitk.rpa.mode_rpa="sequential"
    projects on every site itself. None for a Nambu Hamiltonian"""
    if h.has_eh: return None
    from ..operators import Operator
    return [Operator(m) for m in channel_operators(h)]


def _vertex(h,v,bonds=None):
    """The vertex of the channels of h for the onsite interaction v
    (channel_vertex), plus bonds, a density-density interaction between
    sites given as a dict {(n1,n2,n3): N x N matrix} in the convention of
    chitk.densitychi._density_v, which enters the entry of the charge with
    the charge alone, its Hartree term. Returns a matrix, or with bonds a
    dict of matrices that chitk.rpa.interaction_at_q sums at each q"""
    V = channel_vertex(h,v)
    if bonds is None: return V
    n = len(h.geometry.r)
    out = {(0,0,0):np.array(V,dtype=np.complex128)}
    for (d,m) in bonds.items():
        d = tuple(d)
        if d not in out: out[d] = np.zeros(V.shape,dtype=np.complex128)
        out[d][0:n,0:n] += np.array(algebra.todense(m))
    return out


def dressed_response(h,v,block,q=None,bonds=None,**kwargs):
    """The dressed response of one block of channels of a spinful
    Hamiltonian with the onsite interaction v (the matrix of
    recorded_interaction, or the one of a U of the caller): block="spin"
    gives the 3N x 3N response of (Sx, Sy, Sz) in the layout of
    chitk.spinchi.spinchi_full, and block="charge" the N x N response of
    the charge. Returns (energies, one matrix per energy). Every channel
    of h (channel_names: the charge and the spin, and the onsite pairing
    of a Nambu Hamiltonian) is dressed together and the block is cut
    afterwards, so the response is the derivative of the mean-field loop
    that made h with this interaction, in the ensemble of that loop and,
    with Nambu, with the pairing free to respond. bonds is an interaction
    between sites that the caller adds to the charge, see _vertex; it is
    not part of any loop this module knows, and it has no Fock term.

    - The ensemble is the one of the loop (h.holds_filling,
      holds_number). A loop at a given chemical potential (fermi=), and
      a Hamiltonian from no loop, give the response at fixed chemical
      potential at every q. A loop that held its filling, the default of
      a mean-field calculation, gives the same at q != 0, and at the
      uniform point (q=0 in the periodic directions, and a 0D
      Hamiltonian, is_uniform) the response with the number of electrons
      held, chi_ab - chi_an chi_nb / chi_nn (fixed_number, which has the
      form at a finite frequency). So q=0 is an isolated point of a
      q-path for a metal and for a magnet away from particle-hole
      symmetry: the limit q -> 0 is the response at fixed chemical
      potential, since a modulated field moves charge between regions. On
      a ferromagnetic chain (U=4, onsite 1.0, T=0.1, nk=40) held at its
      filling, zz is -0.038949 at q=0, the derivative of that loop, and
      -0.075992 at q=1/40; the same state from a loop at fermi= gives
      -0.076043 at q=0. The total charge does not respond at the uniform
      point: chi_nn(q=0) is zero for one site per cell, and the
      compressibility dn/dmu needs a loop at fermi= or a small q. A state
      with no level at the Fermi energy, an insulator at low temperature,
      has nothing to project and does not change.
    - For a superconductor (is_superconducting) the entry at w=0 of q=0
      is the static response, see _dressed_q. It is an isolated point of a
      frequency scan at q=0: on the attractive chain without a Zeeman
      field (U=-2, onsite 0.4, T=0.1) the charge response is -0.5936 at
      w=0 and -0.0103 at w=1e-6 (delta=1e-2), since at any finite
      frequency the charge is conserved.
    - A static response at small q still wants a delta far below c q, with
      c the velocity of the phase mode, as a normal metal wants it below
      v q: at q=0.01 the same chain gives -0.5939 at delta=1e-9 and
      -0.2466 at delta=0.1.
    - The zero modes and the conservation of the charge hold on the k-mesh
      of the loop, and with a loop that sums over every state of that
      mesh. The callers chitk.spinchi.spinchi_full and
      chitk.densitychi.densitychi_RPA take the nk of the loop when nk is
      not given and refuse another one (loop_kwargs, loop_nk), and refuse
      a superconductor whose loop did not sum over every state
      (require_grid_sum, which has the numbers); this function takes the
      nk and the Hamiltonian it is given. On the same chain converged with
      the defaults of the loop (nk=8), the charge response at q=0 on nk=60
      is 0.46 at w=0.02 and 0.80 at w=0.3, and 1.6e-4 and 1.7e-5 on the nk
      of the loop (delta=0.1).
    - With q=None, the local response, every q of the mesh is dressed on
      its own. At half filling the attractive Hubbard model has a second
      zero mode at the zone boundary, the degeneracy of the superfluid
      with the charge order. The dressed charge response at q=1/2 is then
      limited by the residual of the loop alone (2e11 at tol=1e-11, 2e12
      at tol=1e-12), and the local response averages over it.
    - The vertex is the one of the full decoupling of v. For a loop that
      was constrained, or run with compute_anomalous=False, this is the
      response of the full functional at that state: a normal state held
      by no_SC shows its pairing instability. It differs from the
      derivative of the loop in one case, a gap set by hand in h0 with a
      loop that keeps no anomalous term.
    - The bare response has 4N operators, 6N with Nambu, instead of the
      3N of the spin and the N of the charge, so for a large cell it costs
      16/9 and 16 times more without Nambu, 4 and 36 times with it, the
      ratio of the numbers of matrix elements, and the result takes that
      much more memory before the block is cut. Measured pairs on a shared
      laptop are in future_development/nambu_generalized_rpa.md. No
      keyword gives the vertex of one block back: in a magnetized state
      it is another number, not a cheaper version of this one."""
    from .. import keywords
    from .rpa import _local_rpa_response
    block = keywords.canonical(block,_BLOCKS)
    if block not in _BLOCKS:
        raise ValueError("unknown block '"+str(block)+"' of the dressed "
                "response in the channels of the onsite interaction; it "
                "must be one of "+str(get_block_names()))
    pAs = channel_projectors(h)
    ops = _cell_operators(h)
    V = _vertex(h,v,bonds)
    rule = is_superconducting(h) # the static rule, for a condensate only
    if q is None: # the local response, each q dressed on its own
        (es,chi) = _local_rpa_response(h,lambda qi,**kw: _dressed_q(h,V,
                pAs,qi,static_rule=rule,ops=ops,**kw),**kwargs)
    else:
        (es,chi) = _dressed_q(h,V,pAs,q,static_rule=rule,ops=ops,**kwargs)
    n = len(h.geometry.r)
    (a,b) = _BLOCKS[block]
    return es,np.array(chi)[:,a*n:b*n,a*n:b*n]


def _decoupled_groups(chis,Vq):
    """The groups of channel indices that the kernel 1 - V chi0 does not
    couple to each other at any frequency of the grid, as a list of index
    arrays: the connected sets of the entries of V chi0 above
    COUPLING_TOL of its largest entry at that frequency. A collinear
    magnet has two, the transverse spin (Sx, Sy) and the longitudinal
    (n, Sz), and a normal Nambu Hamiltonian a third one with the pairing;
    a canted state or a Rashba coupling leaves one. The groups are those
    of the channels along the lab axes, so a collinear magnet along a
    direction that is not x, y or z is one group too"""
    from scipy.sparse.csgraph import connected_components
    K = np.abs(np.asarray(Vq)[None,:,:]@np.asarray(chis))
    scale = np.max(K,axis=(1,2))
    couple = np.any(K>COUPLING_TOL*scale[:,None,None],axis=0)
    (ng,label) = connected_components(couple|couple.T,directed=False)
    return [np.where(label==i)[0] for i in range(ng)]


def _mode_block(es,chis,Vq,w,g,kinds):
    """The block of channels, "charge", "spin" or "pairing", that holds
    most of the mode of one zero of the kernel. (w,g) is the zero, as
    chitk.rpa._zero_crossings returns it, (es,chis) the bare response on
    the grid it was found on, and kinds the block of every index.

    At a zero the kernel 1 - V chi0 has a null vector phi, the mean field
    of the mode, and chi0 phi is the mode itself, the change of the
    expectation values of the channels. chi0 is taken at w, linear between
    the two grid points around it as the zero was, and phi is the
    eigenvector whose eigenvalue is nearest to i g. The weight of a block
    is the squared modulus of the mode on its channels with operators of
    the same norm, sigma and not sigma/2. So a mode in which the two spin
    species move in phase is a charge mode and one in which they move out
    of phase a spin mode. A mode of one species alone, dn = 2 dSz, is
    half and half, and a tie goes to the spin"""
    names = ("spin","charge","pairing") # a tie goes to the first
    if len(set(kinds))==1: return kinds[0] # nothing to weigh
    es = np.asarray(es)
    k = 0
    for k in range(len(es)-1): # the interval of the grid that holds w
        if (es[k]-w)*(es[k+1]-w)<=0.: break
    chi = np.asarray(chis[k])
    if len(es)>1 and es[k+1]!=es[k]:
        t = (w-es[k])/(es[k+1]-es[k])
        chi = (1.-t)*chi + t*np.asarray(chis[k+1])
    iden = np.identity(chi.shape[0],dtype=np.complex128)
    (ev,vec) = np.linalg.eig(iden - Vq@chi)
    mode = np.abs(chi@vec[:,np.argmin(np.abs(ev - 1j*g))])**2
    wt = [np.sum(mode[[kd==name for kd in kinds]]) for name in names]
    wt[0] = 4.*wt[0] # sigma, not sigma/2
    return names[int(np.argmax(wt))]


def kernel_poles(h,V,pAs,block,q=None,**kwargs):
    """The zeros of the kernel 1 - V(q) chi0(q,w) of every channel of h
    whose mode is mostly on one block of channels, "spin" or "charge", as
    an (npoles,2) array [frequency, residual imaginary part] in the
    convention of chitk.rpa._poles_from_chi_matrix. V is the vertex of
    _vertex and pAs the operators of channel_projectors, built once for
    every q of a path.

    The zeros of this one kernel are the collective modes of the state,
    the poles of its dressed responses (dressed_response). Each zero is
    returned for one block only, the one that holds most of its mode
    (_mode_block). So the scan of the magnons (chitk.spinchi.magnon_bands)
    and the scan of the plasmons (chitk.densitychi.plasmon_bands) share
    the zeros between them:

    - a transverse mode of a collinear magnet has no charge component and
      is a magnon. Its frequency is the one of the kernel of the spin
      alone, since the transverse block does not couple to the charge
    - a longitudinal mode of a magnetized state away from particle-hole
      symmetry moves Sz and the charge together, and its frequency is not
      the one of the kernel of the spin alone. On a canted two-site chain
      (U=3, nk=40, q=0.1) the zeros 0.2608, 0.5171, 0.8091 and 1.1169 of
      the spin kernel are at 0.3016, 0.5819, 0.8668 and 1.1575, with 90
      to 99.8 percent of the mode on the spin, so they are magnons. On a
      ferromagnetic chain the longitudinal zeros alternate between 62 to
      68 percent spin and 61 to 70 percent charge, the two species out
      of phase and in phase
    - with particle-hole symmetry at a q on the k-mesh, and in a state
      that is the same for the two spins, the charge and the spin do not
      couple and the zeros of each scan are those of its own kernel
    - in a metal the longitudinal zeros are the particle-hole pairs of
      the k-mesh, dressed, and not collective modes. Their number follows
      nk and delta (on the ferromagnetic chain at q=0.1: 0 at delta=5e-3,
      10 at delta=1e-3 with nk=40, 0 at nk=80), and their abs(gamma), 0.04
      to 0.9 there, tells them from a magnon
    - a mode of the pairing of a Nambu Hamiltonian without a condensate
      is in neither scan

    The kernel is first split into the groups of channels that it does
    not couple (_decoupled_groups), and the branches of the eigenvalues
    are followed on the frequency grid inside each group
    (chitk.rpa._track_eigenvalue_branches). Following all the branches
    together gave one more crossing where a transverse and a longitudinal
    branch pass zero next to each other: at 2.0626 with abs(gamma)=2e-2
    on the ferromagnetic chain at nk=100, q=0.3, on a grid of spacing
    5 delta (401 frequencies from 0 to 4, delta=2e-3), and not on finer
    grids or at nk=40. The split helps only a magnet along a lab axis:
    the same ferromagnet after a global spin rotation is one group. Its
    dressed responses are the same to 2e-14, and its list of zeros can
    differ on a coarse grid (9 of 32 cases over nk, q and two grids, 8 of
    them at a spacing of 5 delta), as the scan of the spin kernel alone
    could for any state. q=None is the averaged bare response with V(Gamma), as in
    chitk.rpa.rpa_kernel_poles.

    The kernel is the one at a fixed chemical potential at every q, also
    for a loop that held its filling, whose dressed response at q=0 holds
    the number of electrons (fixed_number). The two kernels differ there
    by g(w) times a constant matrix, which decays as delta/w and is small
    unless a level sits at the Fermi energy at low temperature. On a doped
    ferromagnetic two-site chain at q=0 both have 13 zeros, the sharp ones
    identical. For a 0D state with such a level the kernel at fixed
    chemical potential keeps the term in 1/T that the dressed response no
    longer has."""
    from .rpa import (_chi_ops_matrix_vectorized,_scan_from_zero,
            interaction_at_q)
    from .. import keywords
    block = keywords.canonical(block,_BLOCKS)
    if block not in _BLOCKS:
        raise ValueError("unknown block '"+str(block)+"' of the zeros of "
                "the kernel of the channels of the onsite interaction; it "
                "must be one of "+str(get_block_names()))
    (es,chis) = _chi_ops_matrix_vectorized(h,pAs=pAs,pBs=pAs,q=q,
            **_scan_from_zero(h,kwargs))
    n = len(h.geometry.r)
    kind = ["charge"] + 3*["spin"] + 2*["pairing"] # of every channel
    kinds = [kind[i//n] for i in range(chis[0].shape[0])]
    return block_zeros(es,chis,interaction_at_q(V,h,q),kinds,block)


def block_zeros(es,chis,Vq,kinds,block):
    """The zeros of 1 - Vq chi whose mode is mostly on the indices of the
    block, as the (npoles,2) array of chitk.rpa._poles_from_chi_matrix.
    chis is the bare response on the grid es, and kinds the block of every
    index, "charge", "spin" or "pairing", with the spin written in the
    operators sigma/2 (_mode_block). kernel_poles has it for the channels
    of the sites, and chitk.pairchi.pair_charge_poles for the pairs of
    sites"""
    from .rpa import _poles_from_chi_matrix
    chis,Vq = np.asarray(chis),np.asarray(Vq)
    out = []
    for idx in _decoupled_groups(chis,Vq): # each group on its own
        kd = [kinds[i] for i in idx]
        if block not in kd: continue
        (cg,Vg) = (chis[:,idx][:,:,idx],Vq[idx][:,idx])
        out += [(w,g) for (w,g) in _poles_from_chi_matrix(es,cg,Vg)
                if _mode_block(es,cg,Vg,w,g,kd)==block]
    if len(out)==0: return np.zeros((0,2))
    out.sort(key=lambda p: p[0]) # by frequency
    return np.array(out)


def pole_bands(h,v,block,qpath=None,nq=None,write=None,bonds=None,
        **kwargs):
    """The zeros of kernel_poles along a q-path, as (qs,ws,gammas) in the
    flat layout of chitk.spinchi.magnon_bands: the index of the q-point
    along the path, the frequency of the zero and its residual imaginary
    part. v, block and bonds are those of dressed_response. The
    kernel is the one at -q, which holds the modes of momentum q
    (chitk.chiAB.chiAB_q)"""
    from ..klist import get_qpath
    from .spinchi import _map_over_q, _path_kwargs
    pAs = channel_projectors(h) # they do not depend on q
    V = _vertex(h,v,bonds)
    qpath = get_qpath(h.geometry,qpath,nq,write=write) # the q-path
    kwargs = _path_kwargs(h,kwargs) # the bands at k, once for the path
    def f(q):
        return kernel_poles(h,V,pAs,block,q=-np.array(q),**kwargs)
    outs = _map_over_q(f,qpath,**kwargs) # the zeros at every q
    qs,ws,gammas = [],[],[] # flat storage
    for (iq,poles) in enumerate(outs):
        for (w,g) in poles:
            qs.append(iq)
            ws.append(w)
            gammas.append(g)
    return np.array(qs),np.array(ws),np.array(gammas)
