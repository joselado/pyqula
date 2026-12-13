import numpy as np
from .. import algebra
from ..temperaturetk.defaults import kubo_temperature

# The dressed (RPA) response of a Nambu Hamiltonian with an interaction that
# couples each site only to itself (a Hubbard U).
#
# The mean-field loop of a Nambu Hamiltonian (scftk.superscf.get_mf_bdg)
# keeps the Hartree, the Fock and the anomalous term of U n_up n_dn, the
# full Hartree-Fock-Bogoliubov decoupling, whose energy on one site is
#
#   E = U [ n^2/4 - (Sx^2 + Sy^2 + Sz^2) + (Px^2 + Py^2)/4 ]
#
# with n the charge, S the spin and the two Hermitian pairing operators
#
#   Px = c^dag_up c^dag_dn + c_dn c_up,  Py = i (c_dn c_up - c^dag_up c^dag_dn)
#
# so <c_dn c_up> = (Px - i Py)/2. The linear response of the converged state
# is chi = chi0 (1 - V chi0)^-1, with chi0 the bare response of these six
# operators on every site and V the second derivative of E,
#
#   V = diag(U/2, -2U, -2U, -2U, U/2, U/2)   in the order (n, Sx, Sy, Sz, Px, Py)
#
# The spin entry and the charge entry are those of chitk.spinchi and
# chitk.densitychi. The pairing entry, and the dressing of the six channels
# together, is what makes the response the derivative of the loop: chi0
# mixes the charge with Px in any superconductor away from half filling,
# the charge with Py at finite frequency, and Sz with the charge and Px in
# a magnetized state. With it the rotation of the phase of the pairing is a
# zero mode of 1 - chi0 V at q=0, w=0 (the Anderson-Bogoliubov mode), and
# the charge response at q=0 vanishes at any finite frequency. This is the
# generalized RPA of arXiv:0904.4474, Eq. (20) and Appendix B, which has the
# charge and the pairing channels (its D = diag{2,1,1} for rho = n/2, Delta
# and Delta^dag, and an interaction -U); the spin entry is the Fock term of
# the same decoupling. The derivation with every factor, and the
# measurements, are in future_development/nambu_generalized_rpa.md.

CHANNELS = ("n","sx","sy","sz","px","py") # the order of the six channels

_BLOCKS = {"charge":(0,1),"spin":(1,4)} # block -> its range of channels

# the broadening of the bare response in its static limit, see _dressed_q
STATIC_DELTA = 1e-12

# a Nambu Hamiltonian with an anomalous block above this is a superconductor
PAIRING_TOL = 1e-10


def get_block_names():
    """The names block= of dressed_response accepts"""
    return list(_BLOCKS)


def _site_matrices():
    """The six channel matrices of one site in its Nambu spinor
    (c_up, c_dn, c^dag_dn, -c^dag_up): tau_z, sigma/2 on the electrons and
    on the holes alike, tau_x and tau_y. A one-body operator is
    (1/2) Psi^dag O Psi plus a constant, so that these are n - 1, the spin
    S, Px and Py"""
    s0 = np.identity(2,dtype=np.complex128)
    sx = np.array([[0.,1.],[1.,0.]],dtype=np.complex128)
    sy = np.array([[0.,-1j],[1j,0.]],dtype=np.complex128)
    sz = np.array([[1.,0.],[0.,-1.]],dtype=np.complex128)
    return [np.kron(sz,s0),np.kron(s0,sx)/2.,np.kron(s0,sy)/2.,
            np.kron(s0,sz)/2.,np.kron(sx,s0),np.kron(sy,s0)]


def channel_operators(h):
    """The six channel operators of a spinful Nambu Hamiltonian, as dense
    matrices of the whole cell, in the order of CHANNELS: tau_z (the charge
    minus one), sigma/2 on the whole Nambu space (the spin), and the
    pairing tau_x = spair + spair^dag and tau_y = -i (spair - spair^dag),
    with spair the registry operator. The bare response of these operators
    is the physical one with the factor 1/2 of chitk.chiAB._nambu_factor"""
    from .. import check
    check.require_spin(h,"the six-channel response of a superconductor")
    check.require_nambu(h,"the six-channel response of a superconductor")
    def matrix(name):
        return np.array(algebra.todense(h.get_operator(name).get_matrix()),
                dtype=np.complex128)
    sp = matrix("spair") # (tau_x + i tau_y)/2
    return [matrix("tauz"),matrix("sx")/2.,matrix("sy")/2.,matrix("sz")/2.,
            sp + sp.conj().T,-1j*(sp - sp.conj().T)]


def channel_projectors(h):
    """The 6N matrices P_i O_a, the channel a on the site i, at the index
    a N + i (the order of chitk.rpa.build_ops_projectors). P_i is the
    projector of operators.index, which knows where the site sits in the
    basis: the Nambu basis orders by site first, then electron and hole,
    then spin"""
    from .. import operators
    ops = channel_operators(h)
    projs = [np.array(algebra.todense(operators.index(h,n=[i]).get_matrix()),
            dtype=np.complex128) for i in range(len(h.geometry.r))]
    return np.array([p@o for o in ops for p in projs])


def hfb_vertex(h,v):
    """The 6N x 6N vertex of the interaction v, the 2N x 2N matrix of the
    cell (0,0,0) that the mean-field loop decoupled (up and down of every
    site), which must couple each site only to itself.

    The vertex is read from the decoupling of the loop itself,
    scftk.superscf.get_mf_bdg, which is linear in the density matrix: the
    density matrix with unit expectation value of one channel goes in, and
    the mean field that comes out is projected on the six channels. So it
    carries every factor of the loop, whatever way v stores U. For a
    Hubbard U it is diag(U/2, -2U, -2U, -2U, U/2, U/2) on every site."""
    from ..scftk.superscf import get_mf_bdg
    ops = _site_matrices()
    n = len(h.geometry.r)
    v = np.array(algebra.todense(v),dtype=np.complex128)
    out = np.zeros((6*n,6*n),dtype=np.float64)
    done = dict() # one 6 x 6 block per different 2 x 2 block of v
    for i in range(n):
        vi = np.array(v[2*i:2*i+2,2*i:2*i+2])
        key = vi.tobytes()
        if key not in done:
            m6 = np.zeros((6,6),dtype=np.float64)
            for (b,ob) in enumerate(ops):
                # <O_b> = (1/2) Tr(O_b rho) = 1, and the loop takes the
                # transpose of rho as its density matrix
                rho = 2.*ob/np.trace(ob@ob).real
                mf = get_mf_bdg({(0,0,0):vi},{(0,0,0):rho.T.copy()})
                mf = np.array(algebra.todense(mf[(0,0,0)]))
                for (a,oa) in enumerate(ops):
                    m6[a,b] = (np.trace(oa@mf)/np.trace(oa@oa)).real
            done[key] = m6
        m6 = done[key]
        for a in range(6):
            for b in range(6): out[a*n+i,b*n+i] = m6[a,b]
    return out


def recorded_interaction(h):
    """The onsite interaction that the mean-field loop of h decoupled, as
    the 2N x 2N matrix hfb_vertex takes, or None when h carries none.

    The loop of integration="ed" (scftk.spinspin.VJinteraction) keeps the
    density-density part of a Nambu Hamiltonian in h.Vchannels["d"], and
    the loops of scftk.densitydensity keep it in h.V with no h.Vchannels.
    An interaction between sites, and an onsite part of the exchange
    channels (it comes from a Jr that does not vanish at zero distance),
    are refused: the loop decouples the first on the bonds and the second
    in rotated spin frames, and this vertex has neither"""
    from .spinchi import _interaction_matrices, _is_site_local
    from ..bsetk.interaction import V2dict
    if len(_interaction_matrices(h))==0: return None
    if not _is_site_local(h):
        raise NotImplementedError("the dressed response of a Nambu "
                "Hamiltonian whose interaction couples different sites is "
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
                raise NotImplementedError("the dressed response of a Nambu "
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
    """True for a Nambu Hamiltonian with a pairing, an anomalous block above
    PAIRING_TOL (scftk.superscf.pairing_amplitude)"""
    if not h.has_eh: return False
    from ..scftk.superscf import pairing_amplitude
    return pairing_amplitude(h.get_multicell())>PAIRING_TOL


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
            +str(pairing_amplitude(h.get_multicell()))+"): its collective "
            "modes are the zeros of one kernel that couples the charge, "
            "the spin and the pairing on every site, and a kernel of the "
            "spin or of the charge alone misses the phase mode. The "
            "dressed responses h.get_spinchi_full() and "
            "h.get_densitychi_RPA() have that coupling; for a normal "
            "state, remove the Nambu spinor with h.remove_nambu()")


def _dressed_q(h,V,pAs,q,**kwargs):
    """The dressed response of the 6N channel operators at one q,
    (energies, one 6N x 6N matrix per energy), through
    chitk.rpa.chi_ops_RPA.

    At q=0 (a reciprocal lattice vector included) the entry at w=0 takes
    the bare response in its static limit, delta=STATIC_DELTA, at the
    temperature of the call. The reason is that
    at q=0 the bare coupling of the charge to the phase of the pairing is
    proportional to the frequency, and the kernel of the phase mode to its
    square, a zero mode. With the Lorentzian broadening the frequency is
    w - i delta, so at w=0 the plain inverse divides a coupling of order
    delta^2 by a kernel of order delta^2 plus the residual of the loop,
    and returns a number that depends on which is larger: on the
    attractive chain of tests/chi/test_nambu_response.py the charge
    response is -0.5936, the derivative of the loop, for delta up to
    1e-10, -0.6095 at 1e-7 and -0.0103 from 1e-5 on, the thermal term of
    the degenerate pairs alone. In the static limit the coupling vanishes
    and the inverse is the derivative of the loop (the form the Mermin
    broadening of chitk.chiAB has at w=0). The block of the phase itself
    is then of order one over the residual of the loop, which is the
    answer: the uniform static phase response of a superconductor is
    infinite."""
    from .rpa import chi_ops_RPA
    from .chiAB import _q_vector
    (es,chi) = chi_ops_RPA(h,pAs=pAs,pBs=pAs,V=V,q=q,**kwargs)
    es,chi = np.asarray(es),np.array(chi)
    static = es==0.
    qv = _q_vector(q)
    if np.any(static) and not np.any(qv-np.round(qv)): # q=0, modulo G
        T = kubo_temperature(kwargs.get("T",None),kwargs.get("delta",0.1))
        kw = dict(kwargs,energies=np.array([0.]),delta=STATIC_DELTA,T=T)
        chi[static] = chi_ops_RPA(h,pAs=pAs,pBs=pAs,V=V,q=q,**kw)[1][0]
    return es,chi


def dressed_response(h,v,block,q=None,**kwargs):
    """The dressed response of one block of channels of a Nambu Hamiltonian
    with the onsite interaction v (the matrix of recorded_interaction, or
    the one of a U of the caller): block="spin" gives the 3N x 3N response
    of (Sx, Sy, Sz) in the layout of chitk.spinchi.spinchi_full, and
    block="charge" the N x N response of the charge. Returns (energies,
    one matrix per energy). The six channels are dressed together and the
    block is cut afterwards, so the response is the derivative of the
    mean-field loop that made h with this interaction, at fixed chemical
    potential and with the pairing free to respond.

    - It is the response at fixed chemical potential, the limit q -> 0 of
      the response at finite q. A loop that holds the filling gives at q=0
      chi_ab - chi_an chi_nb / chi_nn instead.
    - At q=0 the entry at w=0 is the static response, see _dressed_q. It is
      an isolated point of a frequency scan at q=0: on the attractive chain
      the charge response is -0.5936 at w=0 and -0.0103 at w=1e-6
      (delta=1e-2), since at any finite frequency the charge is conserved.
    - A static response at small q still wants a delta far below c q, with
      c the velocity of the phase mode, as a normal metal wants it below
      v q: at q=0.01 the same chain gives -0.5939 at delta=1e-9 and
      -0.2466 at delta=0.1.
    - With q=None, the local response, every q of the mesh is dressed on
      its own. At half filling the attractive Hubbard model has a second
      zero mode at the zone boundary, the degeneracy of the superfluid
      with the charge order, and the dressed charge response at q=1/2 is
      of order 1e10 there, which the local response then averages over.
    - The vertex is the one of the full decoupling of v. For a loop that
      was constrained, or run with compute_anomalous=False, this is the
      response of the full functional at that state: a normal state held
      by no_SC shows its pairing instability. It differs from the
      derivative of the loop in one case, a gap set by hand in h0 with a
      loop that keeps no anomalous term.
    - The bare response has 6N operators instead of the 3N of the spin and
      the N of the charge, so for a large cell it costs 4 and 36 times
      more (3.9 and 12.4 times at 8 sites, nk=40, 50 frequencies), and the
      result takes that much more memory before the block is cut."""
    from .. import keywords
    from .rpa import _local_rpa_response
    block = keywords.canonical(block,_BLOCKS)
    if block not in _BLOCKS:
        raise ValueError("unknown block '"+str(block)+"' of the dressed "
                "response of a Nambu Hamiltonian; it must be one of "
                +str(get_block_names()))
    pAs = channel_projectors(h)
    V = hfb_vertex(h,v)
    if q is None: # the local response, each q dressed on its own
        (es,chi) = _local_rpa_response(h,
                lambda qi,**kw: _dressed_q(h,V,pAs,qi,**kw),**kwargs)
    else: (es,chi) = _dressed_q(h,V,pAs,q,**kwargs)
    n = len(h.geometry.r)
    (a,b) = _BLOCKS[block]
    return es,np.array(chi)[:,a*n:b*n,a*n:b*n]
