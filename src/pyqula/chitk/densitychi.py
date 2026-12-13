import numpy as np

# density (charge) RPA response functions, the density-density analog of
# spinchi.py's spin-channel functions. The charge channel needs no special
# operator: chi_AB_RPA's default, A=B=None, already is the density-density
# response. For a normal Hamiltonian chiAB_q takes the identity, i.e. the
# per-site total-number operator via chiAB's own site projectors, which
# sum both spins (see operators.index). For a Nambu Hamiltonian it takes
# tau_z with a factor 1/2 (chiAB._nambu_factor), the charge of the BdG
# basis; the RPA here then has no vertex for the pairing fluctuations, so
# the dressed charge response of a superconductor is not conserving.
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
    Ua = obj2geometryarray(U,h.geometry)
    if h.has_spin: Ua = Ua + vself
    n = len(h.geometry.r)
    for i in range(n):
        v[(0,0,0)][i,i] = v[(0,0,0)][i,i] + Ua[i]/2.
    return v


def densitychi_RPA(h,V1=0.,V2=0.,V3=0.,U=0.,Vr=None,rcut=None,**kwargs):
    """Return the density (charge) RPA response function for a
    V1/V2/V3 neighbor-shell (+ onsite U, + optional general Vr(r))
    density-density interaction, U sum_i n_iup n_idn + sum_s V_s
    sum_<ij>_s n_i n_j with each bond counted once -- the U/V1/V2/V3 of
    scftk.densitydensity.Vinteraction/VJinteraction and of
    bsetk.interaction.density_interaction, whose Vr this one shares too
    (see _density_v for the SCF's Vr). Unlike the
    spin channel (spinchi_full/magnon_bands), this does not need a
    converged mean-field Hamiltonian first: the interaction is fully
    determined by V1/V2/V3/U/Vr, so it can dress the bare susceptibility of
    any Hamiltonian directly (h can also be an already-converged one, e.g.
    from VJinteraction, if you want the RPA response about that reference
    state instead). rcut is the range of Vr, as in Vinteraction."""
    from .rpa import chi_AB_RPA
    h1 = h.get_multicell().get_dense()
    v = _density_v(h1,V1,V2,V3,U,Vr,rcut=rcut)
    return chi_AB_RPA(h1,V=v,**kwargs)


def plasmon_bands(h,V1=0.,V2=0.,V3=0.,U=0.,Vr=None,qpath=None,nq=None,
        rcut=None,write=None,**kwargs):
    """Return the plasmon/charge-order bands: the poles of the density RPA
    kernel 1 - V(q)*chi0(q,omega) for a V1/V2/V3/U/Vr neighbor-shell
    density-density interaction, scanned along a q-path -- the charge-
    channel analog of spinchi.magnon_bands. The interaction is taken
    directly as parameters (not read back from H.V the way magnon_bands
    reads the spin-exchange interaction from a converged SCF): it is fully
    determined by V1/V2/V3/U/Vr, so it is simplest to just rebuild it once
    and reuse it at every q, whether h is a bare or an already-converged
    Hamiltonian.

    Returns (qs,ws,gammas): qs is the integer index of the q-point along
    the path (the same convention get_bands/magnon_bands use), ws the pole
    frequency and gammas its residual imaginary part -- signed, so judge
    how sharp/well-defined a mode is by abs(gammas), not gammas directly
    (see rpa.py's _poles_from_chi_matrix docstring). Different q-points can
    have different numbers of poles, so all three are flat 1D arrays. rcut
    is the range of Vr, as in Vinteraction."""
    from .rpa import rpa_kernel_poles
    from .spinchi import _map_over_q, _path_kwargs
    h1 = h.get_multicell().get_dense()
    v = _density_v(h1,V1,V2,V3,U,Vr,rcut=rcut)
    from ..klist import get_qpath
    qpath = get_qpath(h1.geometry,qpath,nq,write=write) # the q-path
    kwargs = _path_kwargs(h1,kwargs) # the bands at k, once for the path
    def f(q):
        return rpa_kernel_poles(h1,V=v,q=q,**kwargs)
    outs = _map_over_q(f,qpath,**kwargs) # compute the poles at every q
    qs,ws,gammas = [],[],[] # flat storage
    for iq,poles in enumerate(outs): # loop over q-points
        for (w,g) in poles: # loop over poles found at this q
            qs.append(iq)
            ws.append(w)
            gammas.append(g)
    return np.array(qs),np.array(ws),np.array(gammas)
