"""The transverse spin response with the interaction's pair index kept.

chitk/rpa.py dresses an N x N site-resolved response with a vertex that is
one number per site. That is exact for an onsite Hubbard U and empty for
anything longer ranged, and the reason is visible as soon as the ladder is
written down. For a density-density interaction

    H_int = 1/2 sum_{ij,ss'} V_ij n_{is} n_{js'}

the rung of the transverse (spin-flip) ladder is

    K_{(ij),(kl)} = -V_ij delta_ik delta_jl ,

i.e. DIAGONAL IN THE PAIR INDEX (i,j) -- not in the site index. For an
onsite U it collapses onto the pairs with i=j, which is precisely the
site-basis of rpa.py, and the collapse is what makes that basis exact
there. An extended V_ij lives entirely in the pairs with i != j, which
that basis does not have, so its contribution is not approximated there
but absent (chitk.spinchi.V2K_matrix maps it to exactly zero).

This module keeps the pair index. The response is built in the basis of
pair operators

    A_P = sum_r c^dag_{a,r} c_{b,r+R} ,   P = (a,b,R)

with a,b SPIN-ORBITAL indices, one per non-zero entry of the real-space
interaction plus the diagonal ones, and the Dyson equation solved there:

    chi = chi0 (1 + K chi0)^-1 .

The kernel K has both terms of the time-dependent Hartree-Fock kernel: the
exchange rung W_ab, diagonal in the pair index, and the Hartree rung
-W_ac(q) between diagonal pairs (see ladder_kernel). Restricting to a
single spin-flip sector would let the second be dropped, but only for a
state with a global spin quantization axis; keeping both, in a basis with
no spin structure assumed, is what makes this work for a NON-COLLINEAR
mean field too (measured on a 120-degree triangular spiral: the Goldstone
mode is at zero to the broadening, delta^2, where a transverse-only ladder
left it gapped by 0.41).

An exchange interaction J S_i.S_j is carried too, although only its Ising
part is a density-density matrix. The exchange SCF records the Sx_i Sx_j
and Sy_i Sy_j channels in h.Vchannels as the same Ising matrix written in
two rotated spin frames, and each channel here gets the kernel above in
the basis of its own rotated pair operators, brought back to the
laboratory pair basis by the rotation of those operators (pair_rotation).
Those two channels are the transverse part J/2 (S+_i S-_j + h.c.): without
them a J1=3 Neel honeycomb has no Goldstone mode (smallest eigenvalue of
1 + K chi0 at q=0 equal to 0.288), with them it goes as delta^2 down to
the floor the SCF tolerance sets, and the
magnon at q=0.1 agrees with bsetk/spinflip.py's to 1e-7. The pair basis
then has to hold every spin combination of each site pair it touches,
since a rotation mixes them.

The physical spin response is contracted out of the diagonal pairs with
the Pauli matrices, and comes back in the same (Sx,Sy,Sz) x site layout
chitk.spinchi.spinchi_full uses.

The cost is set by how many pairs the interaction actually has, not by
N^2: only pairs in its support enter, plus the diagonal ones, so a
short-ranged V gives O(N*(z+1)) -- linear in N. What it buys over
bsetk/spinflip.py's pair basis is the frequency-resolved response itself
(a chi(omega), not an eigenvalue list), which is what get_spinchi_full and
the IETS maps consume, and no gap requirement anywhere.

Conventions follow the rest of the library: the Fermi energy is at zero,
the spin-orbital index of site i is 2*i for up and 2*i+1 for down, and the
real-space interaction is the {(n1,n2,n3): matrix} dictionary of
bsetk/interaction.py -- so bare_interaction(h) is the right way to get one
from a mean-field Hamiltonian, factor of two included.
"""

import numpy as np

from .. import algebra
from .rpadress import dress
from .. import gpu
# the threshold below which a pair of states counts as degenerate, shared
# with the site-basis kernels so that both routes treat the same pairs
from .chiAB import DEGENERATE_TOL, degenerate_tol, frequencies_and_broadening
from ..temperaturetk.defaults import mean_field_temperature
from ..multicell import energy_unit
from .channelchi import loop_nk
from ..scftk.loopmatrices import require_loop_state


def _chi_prec(chi_prec):
    """Resolve the precision of the Lindhard contraction. The CPU kernel
    below is complex128 only, which is the case gpu.resolve_prec covers;
    chitk/chiAB.py's site-basis guard is a different one, since its numba
    kernel follows the dtype of its input and so takes both."""
    return gpu.resolve_prec(chi_prec, "chi_prec",
                            "chitk.pairchi._accumulate")


def spinorbital_pairs(W, norb, tol=1e-10):
    """Return (pairs,xvals,diag): the pair basis of the ladder and the
    exchange coupling of each pair.

    A pair is P = (a,b,R) with a,b SPIN-ORBITAL indices, standing for the
    operator A_P = sum_r c^dag_{a,r} c_{b,r+R}. The basis is every pair
    the interaction couples, plus every diagonal pair (a,a,0) -- the
    latter because the Hartree rung acts between those and because the
    physical spin response is read off them, whether or not the
    interaction has an entry there.

    Using spin-orbital rather than site indices is what makes this work
    for a state with no global spin quantization axis: the basis is then
    complete for any spin structure, and no rotation into an ordering
    axis -- which a non-collinear state does not have -- is needed
    anywhere."""
    from ..multihopping import MultiHopping
    if isinstance(W, MultiHopping): W = W.get_dict()
    if not isinstance(W, dict): W = {(0, 0, 0): W}
    pairs, xvals = [], []
    for d, m in W.items():
        m = np.array(m)
        for a in range(norb):
            for b in range(norb):
                if abs(m[a, b]) > tol:
                    pairs.append((a, b, tuple(int(x) for x in d)))
                    xvals.append(m[a, b])
    have = set(pairs)
    extra = [(a, a, (0, 0, 0)) for a in range(norb)
             if (a, a, (0, 0, 0)) not in have]
    pairs = pairs + extra
    xvals = np.concatenate([np.array(xvals, dtype=np.complex128),
                            np.zeros(len(extra), dtype=np.complex128)])
    index = {p: n for n, p in enumerate(pairs)}
    diag = np.array([index[(a, a, (0, 0, 0))] for a in range(norb)],
                    dtype=np.int64)
    return pairs, xvals, diag


def ladder_kernel(pairs, xvals, diag, Wq):
    """Return the time-dependent Hartree-Fock kernel in the pair basis.

    Differentiating the Hartree-Fock Hamiltonian
    h_ab = t_ab + delta_ab sum_c W_ac rho_cc - W_ab rho_ab with respect to
    the density matrix gives two terms, and both are needed as soon as the
    basis is not restricted to a single spin-flip sector:

      exchange   W_ab delta_ac delta_bd  -- DIAGONAL in the pair index,
                 with the real-space interaction. This is the ladder rung
                 that binds the magnon, and the whole reason the pair
                 index has to be kept at all: for an extended V_ij it
                 lives on the pairs with a != b, which a site-basis vertex
                 does not have.
      Hartree    -delta_ab delta_cd W_ac(q) -- between DIAGONAL pairs
                 only, with the interaction at the transferred momentum q.

    For a transverse sector quantized along a global axis every pair has
    a != b, so the Hartree term drops out entirely -- which is why a
    transverse-only ladder can get away without it, and why it cannot once
    the state has no such axis and the sectors mix."""
    n = len(pairs)
    K = np.diag(xvals).astype(np.complex128)
    for a in range(len(diag)):
        for c in range(len(diag)):
            K[diag[a], diag[c]] -= Wq[a, c]
    return K


# entries of the gathered matrix elements M[(n,m),P] held at once by
# _accumulate, which bounds its memory to about 16 bytes times this
_CHUNK_ENTRIES = 2**22


def _chunk_size(npair):
    """The number of band pairs _accumulate takes at once"""
    return max(1, _CHUNK_ENTRIES//max(1, npair))


def _band_pair_terms(e1, u1, e2, u2, iP, jP, phase, delta, f1, f2, fp1, tol):
    """Yield (fac, de, M), the band pairs of one k-point that contribute
    to the pair response, in chunks of at most _chunk_size band pairs.

    For the band pair g=(n,m), M[g,P] = conj(u1[n,iP]) u2[m,jP] phase_P,
    with iP/jP the spin-orbital indices the pair operator connects and
    phase_P its Bloch phase, fac = f1_n - f2_m from the occupations of
    the two sets of states and de = e1_n - e2_m. The indices are
    spin-orbital ones and carry no assumption about a spin quantization
    axis, which is what lets a non-collinear state through.

    A degenerate pair, |e1_n - e2_m| < tol (chiAB.degenerate_tol), gets
    f_n - f_m replaced by i*delta*f'(e1_n), fp1 the derivative of the
    Fermi function at e1, the rule of the site-basis kernels
    (chiAB.lindhard_pair, see there for the physics): it stands for the
    intraband continuum around it on the k-mesh, and gives the static
    Pauli term f' at omega=0 and zero for |omega| >> delta, at delta=0
    too (gridchi.lindhard_terms). Without it this kernel dropped the whole
    Fermi-surface term at q=0, which the site basis keeps: 0.205 on a
    square-lattice metal at T=0.05 and nk=24, all of its static chi_0
    there. For a step occupation fp1 is zero. A band pair whose factor is exactly zero is dropped, the rule
    of the device kernel too (pairchijax.band_pair_plan)."""
    fac, de = pair_factors(e1, e2, f1, f2, fp1, delta, tol)
    ns, ms = np.nonzero(fac != 0.)
    fac, de = fac[ns, ms], de[ns, ms]
    step = _chunk_size(len(iP))
    u1c = np.conj(u1)
    for i in range(0, len(ns), step):
        n, m = ns[i:i+step], ms[i:i+step]
        M = u1c[n][:, iP]*u2[m][:, jP]*phase[None, :] # (g,P)
        yield fac[i:i+step], de[i:i+step], M


def _accumulate(acc, terms, omegas, delta):
    """Add the band pairs of terms, a list of (fac, de, M) from
    _band_pair_terms, to the pair response,

    acc[w,P,P'] += sum_g fac_g M[g,P] conj(M[g,P']) / (de_g - w + i d)

    (gridchi.lindhard_terms, with the limit it takes at delta=0).

    The frequency is the first index of acc, so that each frequency is
    one contiguous matrix; pair_chi0 moves it to the last place at the
    end. The sum over g is one matrix product per frequency,
    (M^T D_w) conj(M) with D_w the diagonal of fac/(de-w+i*delta), done
    for a block of frequencies at once, so that a small cell does all its
    frequencies in one call while a large one stays bounded in memory.
    The terms may come from several k-points, which is what keeps the
    calls few on a small cell."""
    from .gridchi import lindhard_terms
    fac = np.concatenate([t[0] for t in terms])
    de = np.concatenate([t[1] for t in terms])
    M = np.concatenate([t[2] for t in terms]) # (g,P)
    npair = max(1, M.shape[1])
    Mt, Mc = M.T, np.conj(M)
    nw = max(1, _CHUNK_ENTRIES//(npair*max(len(fac), npair))) # per block
    for w in range(0, len(omegas), nw):
        D = lindhard_terms(fac[None, :], de[None, :], omegas[w:w+nw, None],
                           delta) # (w,g)
        acc[w:w+nw] += (Mt[None, :, :]*D[:, None, :])@Mc
    return acc


def _occupations(e, T):
    """Fermi occupations at temperature T, a step at the Fermi energy
    (zero) for T=None or T=0. The tanh form does not overflow at low
    temperature, the same choice chitk/chiAB.py and chitk/chijax.py make."""
    if T is None or T == 0.: return np.where(e < 0., 1.0, 0.0)
    return 0.5*(1. - np.tanh(0.5*e/T))


def _fermi_derivative(f, T):
    """The derivative of the Fermi function, -f(1-f)/T, from the
    occupations f at temperature T, the f' of the degenerate pairs (see
    _band_pair_terms). For a step, T=None or T=0, it is zero: the
    derivative of a step is a delta function at the Fermi energy, which a
    mesh point never samples."""
    f = np.asarray(f, dtype=np.float64)
    if T is None or T == 0.: return np.zeros(f.shape)
    return -f*(1. - f)/T


def pair_factors(e1, e2, f1, f2, fp1, delta, tol=DEGENERATE_TOL):
    """Return (fac, de), the (nb,nb) occupation factors and energy
    differences of every band pair (n,m), with the degenerate pair rule of
    _band_pair_terms: |e1_n - e2_m| < tol (chiAB.degenerate_tol) gives
    fac = i*delta*fp1[n], and fp1[n] at delta=0
    (gridchi.degenerate_factor), with de = 0, any other pair f1_n - f2_m
    and e1_n - e2_m. The device kernel (pairchijax.band_pair_plan) builds
    its pair list from this."""
    from .gridchi import degenerate_factor
    fac = (np.asarray(f1)[:, None]
           - np.asarray(f2)[None, :]).astype(np.complex128)
    de = np.asarray(e1)[:, None] - np.asarray(e2)[None, :]
    deg = np.abs(de) < tol
    fd = degenerate_factor(np.asarray(fp1), delta)
    fac[deg] = np.broadcast_to(fd[:, None], fac.shape)[deg]
    de[deg] = 0.
    return fac, de


def pair_chi0(h, pairs, q=None, energies=None, delta=None, nk=None, T=None,
              chi_prec=None, eigen=None):
    """Return the non-interacting response in the pair basis, shape
    (npair,npair,nomega), chi0_{P,P'} = <<A_P ; A_P'^dag>>. T is the
    temperature of the occupations. T=None is the temperature the
    mean-field loop of h was converged at, h.temperature, and a step at the
    Fermi energy for a Hamiltonian that does not come from a loop
    (temperaturetk.defaults.mean_field_temperature). nk=None is the k-mesh
    that loop was converged on, h.nk, and 20 for a Hamiltonian that does
    not come from a loop, and an nk that is not the mesh of the loop
    raises ValueError (chitk.channelchi.loop_nk): the Goldstone zero needs
    the mesh of the loop as it needs its occupations, and so does every
    function of this module, which all resolve nk in the same way. By
    default there are 100 energies from -1 to 1 and the broadening delta is
    0.01, in units of the largest hopping.

    This is the one exception to the rule T=None is T=delta of the
    responses with a broadening (temperaturetk/defaults.py, which chiAB_q
    follows). Every caller here builds the ladder 1 + K chi0 on a converged
    mean field, and its Goldstone zero is exact only when chi0 has the
    occupations the mean field was converged with. Measured on the ferromagnetic V1 chain metal of
    tests/chi/test_pair_basis_rpa.py (nk=200, h.temperature=1e-7): the
    smallest eigenvalue of 1 + K chi0 at q=0 and w=0 is 4.6e-3 at
    delta=1e-3 with the step, proportional to delta, and 0.044 at T=1e-3,
    the same at every delta. The price is that a step has f'=0, so in a
    metal at q=0 it has no Pauli term from the degenerate pairs, while
    chiAB_q at T=None has it; pass the same explicit T to both to compare.

    Whether the Lindhard contraction runs on the CPU (numpy, _accumulate)
    or on the GPU (jax, chitk/pairchijax.py) is the package-wide switch of
    pyqula.gpu. chi_prec is the precision of that contraction, "single" or
    "double"; it defaults to "single" under pyqula.gpu.set_gpu(True), where
    a consumer card's double precision is an order of magnitude slower, and
    to "double" on the CPU, whose kernel has no single precision path. The
    eigendecompositions and the occupations stay in double either way, and
    the result is complex128 either way.

    A loop at a filling between two whole numbers of states left a level
    partly filled. At T>0 the occupations are then those of the loop
    (temperaturetk.occupations.loop_occupations): the eigenvalues go
    through its energies(), snapped to the multiplets of the loop, so the
    rounding of H does not move the occupation of that level by 1e-15/T.
    A step, T=0 or T=None without a loop temperature, cannot hold such a
    level, whose Curie term f(1-f)/T it misses, and raises a ValueError.

    eigen is a chitk.simplexchi.MeshEigen of h and nk, the diagonalization
    of the k-mesh that several q share (the local response, a q-path), as
    in chitk.chiAB.chiAB_q. The bands at k come from it, and for a q on
    the mesh those at k+q too. When None, one is built for this call, so a
    q on the mesh still diagonalizes the mesh once. The device path does
    not take it."""
    nk = loop_nk(h, nk, 20) # the k-mesh of the loop, see pair_chi0
    chi_prec = _chi_prec(chi_prec)
    from ..check import require_hermitian
    require_hermitian(h, "the response in the pair basis")
    T = mean_field_temperature(h, T, None) # before the copies below
    from ..temperaturetk.occupations import (loop_occupations,
            refuse_partial_step)
    if T is None or T == 0.: # a step holds no partly filled level
        refuse_partial_step(h, "pair_chi0 at T=0", "Pass T>0, or leave "
                "T=None on a Hamiltonian converged at a finite temperature, "
                "which reads h.temperature.")
        ref = None
    else: ref = loop_occupations(h, T) # the occupations of the loop
    energies, delta = frequencies_and_broadening(h, energies, delta, span=1.,
                                                 width=1e-2)
    if q is None: q = [0., 0., 0.]
    q = np.array(q, dtype=np.float64)
    q = np.concatenate([q.ravel(), np.zeros(3)])[:3] # three components
    h0 = h # the object a MeshEigen belongs to
    h = h.get_multicell().get_dense()
    hk = h.get_hk_gen()
    g = h.geometry
    iP = np.array([p[0] for p in pairs], dtype=np.int64)
    jP = np.array([p[1] for p in pairs], dtype=np.int64)
    ds = [p[2] for p in pairs]
    ks = g.get_kmesh(nk=nk)
    tol = degenerate_tol(h) # of the degenerate pairs
    if gpu.get_gpu(): # device path, the whole k-mesh at once
        # imported here, never at module scope: pairchijax flips
        # process-global jax configuration at import time, and the CPU path
        # runs under parallel.pcall's fork-based pool
        from .pairchijax import pair_chi0_kmesh_gpu
        # hk(k) is sparse for an is_sparse Hamiltonian, and np.array of
        # those gives a dtype=object array that jax rejects, so densify
        hks1 = np.array([algebra.todense(hk(np.array(k, dtype=np.float64)))
                         for k in ks], dtype=np.complex128)
        hks2 = np.array([algebra.todense(hk(np.array(k, dtype=np.float64)+q))
                         for k in ks], dtype=np.complex128)
        # the pair operator carries exp(2 pi i (k+q).R), as below
        phases = np.array([[g.bloch_phase(d, np.array(k, dtype=np.float64)+q)
                            for d in ds] for k in ks], dtype=np.complex128)
        return pair_chi0_kmesh_gpu(hks1, hks2, phases, iP, jP, energies, T,
                                   delta, chi_prec=chi_prec,
                                   occupations=ref, tol=tol)
    # the accumulator of the CPU path, allocated after the branch above
    # because it is the largest array here (npair^2 x nomega) and the
    # device path has no use for it
    acc = np.zeros((len(energies), len(pairs), len(pairs)),
                   dtype=np.complex128) # (w,P,P'), see _accumulate
    terms, size = [], 0 # band pairs gathered, from one or more k-points
    # the bands at k from one diagonalization of the mesh, shared through
    # eigen, and at k+q from the same one for a q on the mesh
    from .gridchi import mesh_bands, mesh_points
    ks = mesh_points(h0, nk)
    nkp, batches = mesh_bands(h0, q, nk, eigen=eigen)
    for i0, E1, U1, E2, U2 in batches():
        if ref is not None: # the levels of the loop
            E1, E2 = ref.energies(E1, T), ref.energies(E2, T)
        for c in range(len(U1)):
            k = ks[i0 + c]
            e1, e2 = E1[c], E2[c]
            u1 = np.array(np.transpose(U1[c]), dtype=np.complex128)
            u2 = np.array(np.transpose(U2[c]), dtype=np.complex128)
            # the pair operator carries exp(2 pi i (k+q).R), the same Bloch
            # convention the Hamiltonian's own hoppings use
            phase = np.array([g.bloch_phase(d, k + q) for d in ds],
                             dtype=np.complex128)
            f1 = _occupations(e1, T)
            for t in _band_pair_terms(e1, u1, e2, u2, iP, jP, phase, delta,
                                      f1, _occupations(e2, T),
                                      _fermi_derivative(f1, T), tol):
                terms.append(t)
                size += len(t[0])
                if size >= _chunk_size(len(pairs)): # enough for one call
                    _accumulate(acc, terms, energies, delta)
                    terms, size = [], 0
    if terms: _accumulate(acc, terms, energies, delta)
    # back to the (P,P',w) order of the return value
    acc /= nkp # in place, the accumulator is the largest array here
    return np.ascontiguousarray(acc.transpose(1, 2, 0))


def _setup(h, W=None, q=None):
    """Shared preamble: the interaction, the pair basis and the kernel.

    The interaction comes as one density-density matrix per spin frame
    (bsetk.interaction.interaction_channels): h.V in the laboratory frame
    and, for an exchange interaction whose SCF recorded them in
    h.Vchannels, its Sx_i Sx_j and Sy_i Sy_j channels in rotated frames.
    Those two are the transverse rung J/2 (S+_i S-_j + h.c.). Each channel
    has the kernel ladder_kernel builds, in the basis of its own rotated
    pair operators, and is brought back to the laboratory pair basis by
    the rotation of the pair operators, see pair_rotation. The kernel is
    linear in the interaction, so the channels are then summed."""
    from ..bsetk.interaction import interaction_channels, interaction_at_q
    channels = interaction_channels(h, V=W)
    if W is None: _require_recorded_exchange(h, channels)
    norb = h.get_multicell().get_dense().intra.shape[0]
    W0 = channels[0][0]
    pairs, xvals, diag = spinorbital_pairs(W0, norb)
    if len(channels) > 1: # rotated frames need spin-complete pair blocks
        pairs, xvals, diag = _complete_spin_blocks(pairs, xvals, channels,
                                                   norb)
    if q is None: q = [0., 0., 0.]
    index = {p: n for n, p in enumerate(pairs)}
    K = np.zeros((len(pairs), len(pairs)), dtype=np.complex128)
    for Wc, R in channels:
        xc = np.array([_entry(Wc, p) for p in pairs], dtype=np.complex128)
        Kc = ladder_kernel(pairs, xc, diag, interaction_at_q(Wc, h.geometry, q))
        if R is not None:
            T = pair_rotation(pairs, index, R)
            Kc = T.conj().T@Kc@T
        K += Kc
    return pairs, xvals, diag, K


def _with_pairs(pairs, K, need):
    """The pair basis and its kernel with the pairs of the list need added
    where they are missing. They carry no coupling"""
    have = set(pairs)
    pairs = pairs + [p for p in need if p not in have]
    out = np.zeros((len(pairs), len(pairs)), dtype=np.complex128)
    out[0:K.shape[0], 0:K.shape[1]] = K
    return pairs, out


def _one_spin(h, W=None, eigen=None, tol=1e-10):
    """The spin-up block of h, as a spinless Hamiltonian, when the charge
    response of h follows from it, and None otherwise.

    This is a state that is the same for the two spins, with an interaction
    that has no Sz_i n_j term. The charge of a pair, the sum of its up and
    its down operator, then couples to no spin, and its bare response is
    twice the one of a single spin (_charge_pairs has the kernel). With
    eigen the answer is the one of the call that built it"""
    from ..bsetk.interaction import interaction_channels, spin_block_parts
    from .localspinchi import is_spin_degenerate
    if not h.has_spin or h.has_eh: return None
    if eigen is not None: return None if eigen.h.has_spin else eigen.h
    tol = tol*energy_unit(h)
    if not is_spin_degenerate(h, tol=tol): return None
    for Wc, _ in interaction_channels(h, V=W):
        parts = spin_block_parts(Wc).values()
        if max([field for _, _, field in parts], default=0.) > tol: return None
    h1 = h.copy()
    h1.remove_spin()
    return h1


def _charge_pairs(pairs, K):
    """The pairs of sites and the kernel of the charge for the Hamiltonian
    of _one_spin: K of an up pair with the up and with the down ones"""
    index = {p: n for n, p in enumerate(pairs)}
    up = [(a, b, d) for (a, b, d) in pairs if a % 2 == 0 and b % 2 == 0]
    iu = [index[p] for p in up]
    idn = [index[(a+1, b+1, d)] for (a, b, d) in up]
    K1 = K[np.ix_(iu, iu)] + K[np.ix_(iu, idn)]
    return [(a//2, b//2, d) for (a, b, d) in up], K1


def _sz_blocks(h, pairs, K, tol=1e-10):
    """True when 1 + K chi0 is block diagonal in the change of Sz of the
    pairs (pair_sectors): neither the state nor K mixes the sectors"""
    if not h.has_spin or not _conserves_sz(h): return False
    s = pair_sectors(pairs)
    cross = s[:, None] != s[None, :]
    return (not np.any(cross)) or np.max(np.abs(K[cross])) < tol


def _entry(W, p):
    """The interaction matrix element of the pair p = (a,b,R), zero if the
    interaction has no entry there"""
    a, b, d = p
    for dd, m in W.items():
        if tuple(int(x) for x in dd) == d: return m[a, b]
    return 0.


def _complete_spin_blocks(pairs, xvals, channels, norb, tol=1e-10):
    """Extend the pair basis so that a spin rotation maps it onto itself.

    A rotated channel acts on the rotated pair operators, and rotating
    A_(i s, j t) mixes all four spin combinations of the same two sites.
    So every site pair any channel touches has to be present with its
    whole 2x2 spin block, and so does every onsite block (i s, i s'),
    where the Hartree rung of a rotated frame lands. The pairs already
    there keep their positions."""
    have = set(pairs)
    extra = []
    def add(p):
        if p not in have:
            have.add(p)
            extra.append(p)
    for Wc, _ in channels:
        for d, m in Wc.items():
            d = tuple(int(x) for x in d)
            m = np.array(m)
            for a in range(norb):
                for b in range(norb):
                    if abs(m[a, b]) < tol: continue
                    i, j = a//2, b//2
                    for s in range(2):
                        for t in range(2): add((2*i+s, 2*j+t, d))
    for i in range(norb//2):
        for s in range(2):
            for t in range(2): add((2*i+s, 2*i+t, (0, 0, 0)))
    pairs = pairs + extra
    xvals = np.concatenate([xvals, np.zeros(len(extra), dtype=np.complex128)])
    index = {p: n for n, p in enumerate(pairs)}
    diag = np.array([index[(a, a, (0, 0, 0))] for a in range(norb)],
                    dtype=np.int64)
    return pairs, xvals, diag


def pair_rotation(pairs, index, R):
    """Return T, the matrix of the pair operators of the spin frame R in
    terms of the laboratory ones, A'_P = sum_P' T[P,P'] A_P'.

    A state with coefficients psi in the laboratory frame has R psi in the
    rotated one (the convention of bsetk.interaction.rotate_spinors), so
    c'_a = sum_b R[a,b] c_b and c'^dag_a = sum_b conj(R[a,b]) c^dag_b, and
    the pair operator A_(a,b) = c^dag_a c_b picks up conj(R) on its first
    index and R on its second. The response in the rotated frame is then
    T chi T^dag, and a kernel K' written there is T^dag K' T in the
    laboratory one."""
    T = np.zeros((len(pairs), len(pairs)), dtype=np.complex128)
    for n, (a, b, d) in enumerate(pairs):
        i, s = a//2, a % 2
        j, t = b//2, b % 2
        for sp in range(2):
            for tp in range(2):
                T[n, index[(2*i+sp, 2*j+tp, d)]] = np.conj(R[s, sp])*R[t, tp]
    return T


def _require_recorded_exchange(h, channels, tol=1e-8):
    """Raise if the interaction read off the Hamiltonian has an Ising bond
    coupling Sz_i Sz_j and no recorded transverse channels.

    That is h.V after SzSz, after SxSx/SySy (written in a rotated spin
    frame), or for a hand-built exchange matrix, and nothing on the
    Hamiltonian says which. For a genuine Ising interaction h.V alone is
    the right kernel; for the Ising half of an isotropic exchange the
    transverse rung is missing and the Goldstone mode with it (measured:
    the smallest eigenvalue of 1 + K chi0 at q=0 is 0.288 on a J1=3 Neel
    honeycomb instead of zero). So it is refused, and an explicit W= is
    the way to say which one is meant."""
    from ..bsetk.interaction import spin_block_parts
    if getattr(h, "Vchannels", None) is not None: return # recorded
    if not h.has_spin: return # a density-density interaction
    for (d, i, j), (_, ising, _) in spin_block_parts(channels[0][0]).items():
        if d == (0, 0, 0) and i == j: continue # onsite, Hubbard-like
        if abs(ising) > tol:
            raise ValueError("the interaction h.V has an Ising coupling "
                "Sz_i Sz_j between sites %d and %d at lattice vector %s "
                "(%g) and the Hamiltonian records no transverse exchange "
                "channels (h.Vchannels), so nothing says whether it is a "
                "genuine Ising interaction (SzSz), the Ising half of an "
                "isotropic exchange missing its transverse part "
                "J/2 (S+_i S-_j + h.c.), or a matrix in a rotated spin "
                "frame (SxSx/SySy). For an exchange interaction, converge "
                "with VJinteraction or get_mean_field_hamiltonian(J1=...), "
                "which record the channels; for a lab-frame Ising one, pass "
                "the interaction explicitly as W=, e.g. "
                "W=bsetk.interaction.bare_interaction(h)"%(i, j, d,
                                                          4*ising.real))


def pair_rpa_kernel(h, W=None, q=None, energies=None, delta=None, nk=None,
                    T=None, chi_prec=None):
    """Return (energies,kernels): the ladder kernel 1 + K chi0 in the pair
    basis, one matrix per frequency. Its zeros are the collective modes --
    the magnons -- exactly as chitk.rpa's 1 - V chi is for the site
    basis. T is the temperature of the occupations, by default that of the
    mean-field loop of h (see pair_chi0)."""
    nk = loop_nk(h, nk, 20) # the k-mesh of the loop, see pair_chi0
    if W is None: require_loop_state(h) # no term added after the loop
    energies, delta = frequencies_and_broadening(h, energies, delta, span=1.,
                                                 width=1e-2)
    pairs, xvals, diag, K = _setup(h, W=W, q=q)
    chi0 = pair_chi0(h, pairs, q=q, energies=energies, delta=delta, nk=nk,
                     T=T, chi_prec=chi_prec)
    iden = np.identity(len(pairs), dtype=np.complex128)
    return energies, [iden + K@chi0[:, :, w] for w in range(len(energies))]


def pair_chi_rpa(h, W=None, q=None, energies=None, delta=None, nk=None,
                 component=None, T=None, ops=None, opsB=None,
                 chi_prec=None, eigen=None, fixed_number=False):
    """Return (energies,chi): the RPA-dressed SPIN response, one 3N x 3N
    tensor per frequency in the (Sx,Sy,Sz) x site convention
    chitk.spinchi.spinchi_full uses, so the two are directly comparable.

    The ladder is summed in the pair basis, where the interaction is
    simple, and the response of two local spin operators A and B
    contracted out of it afterwards:

        <<A(i);B(j)>> = sum A_{ss'} B_{tt'} chi_{(is,is'),(jt',jt)}

    which for A = sigma_a/2 and B = sigma_b/2 is the spin response.

    component, if given as a pair of indices (a,b), returns only that spin
    block instead of the full tensor. T is the temperature of the
    occupations, by default that of the mean-field loop of h (see pair_chi0
    for why). ops and opsB are
    lists of 2x2 matrices acting on the spin of one site, the operators A
    and B of the contraction (opsB defaults to ops, and ops to the three
    spin operators), which is how chitk.spinchi gets the S+/S- ladder
    response out of the same ladder. The identity gives the charge
    response, which chitk.densitychi takes from here. For a spinless
    Hamiltonian ops has to be given, as 1x1 matrices.

    W defaults to the interaction the mean field was converged with
    (bsetk.interaction's bare_interaction, factor of two included), so
    this is time-dependent Hartree-Fock on top of Hartree-Fock -- the same
    self-consistent choice bsetk/spinflip.py makes. eigen, the
    diagonalization of the mesh shared between calls, as in pair_chi0.

    q=None is q=0; the local response, the average over the q of the mesh,
    is chi.transverse_spinchi with q=None.

    At w>0 the response at q holds the excitations of momentum -q, as in
    chitk.chiAB.chiAB_q: the magnon that magnon_bands_pair gives at q is in
    the response at -q.

    The response is the one at fixed chemical potential. With
    fixed_number the number of electrons is held instead: the bare pair
    response is projected with the total number, which in the pair basis
    is the vector that is one on the pairs of a spin orbital with itself,
    before the ladder (chitk.channelchi.fixed_number has the reason and
    the form at a finite frequency). This is the response of a mean-field
    loop that held its filling to a uniform field, so it is for q=0 and
    for a 0D Hamiltonian; chitk.spinchi sets it there for such a loop,
    and a direct call has to."""
    nk = loop_nk(h, nk, 20) # the k-mesh of the loop, see pair_chi0
    if W is None: require_loop_state(h) # no term added after the loop
    energies, delta = frequencies_and_broadening(h, energies, delta, span=1.,
                                                 width=1e-2)
    if ops is None:
        from ..check import require_spin
        require_spin(h, "the spin response in the pair basis")
        ops = [np.array([[0, 1], [1, 0]], dtype=np.complex128)/2.,
               np.array([[0, -1j], [1j, 0]], dtype=np.complex128)/2.,
               np.array([[1, 0], [0, -1]], dtype=np.complex128)/2.]
    if opsB is None: opsB = ops
    if len(ops) != len(opsB):
        raise ValueError("ops and opsB must have the same length, got %d "
                         "and %d" % (len(ops), len(opsB)))
    pairs, xvals, diag, K = _setup(h, W=W, q=q)
    ns = 2 if h.has_spin else 1 # spin orbitals per site
    nsite = len(diag)//ns
    # every (i s, i s') pair is needed as an index; they are all diagonal
    # in the site, so they are in the basis already only when s == s'.
    # The rest are added here rather than in spinorbital_pairs, which
    # builds the KERNEL's basis -- these carry no coupling
    pairs, K = _with_pairs(pairs, K, [(ns*i + s, ns*i + sp, (0, 0, 0))
            for i in range(nsite) for s in range(ns) for sp in range(ns)])
    T = mean_field_temperature(h, T, None)
    charge = all(np.allclose(A, A[0][0]*np.identity(ns)) for A in [*ops, *opsB])
    h1 = _one_spin(h, W=W, eigen=eigen) if charge else None
    spins = 1. # how many times the response of the pairs is counted
    if h1 is not None: # the charge, from one of the two spins
        pairs, K = _charge_pairs(pairs, K)
        ops, opsB = [[[A[0][0]]] for A in ops], [[[B[0][0]]] for B in opsB]
        h, ns, spins = h1, 1, 2.
    index = {p: n for n, p in enumerate(pairs)}
    nop = len(ops)
    L = np.zeros((nop*nsite, len(pairs)), dtype=np.complex128)
    R = np.zeros((nop*nsite, len(pairs)), dtype=np.complex128)
    for a in range(nop):
        A, B = np.array(ops[a]), np.array(opsB[a])
        for i in range(nsite):
            for s in range(ns):
                for sp in range(ns):
                    P, Pt = (ns*i+s, ns*i+sp), (ns*i+sp, ns*i+s)
                    L[a*nsite+i, index[P + ((0, 0, 0),)]] = A[s, sp]
                    R[a*nsite+i, index[Pt + ((0, 0, 0),)]] = B[s, sp]
    one = np.zeros(len(pairs), dtype=np.float64) # the total number
    for o in range(ns*nsite): one[index[(o, o, (0, 0, 0))]] = 1.
    if _sz_blocks(h, pairs, K): # only the sectors that ops and opsB reach
        s = pair_sectors(pairs)
        keep = np.isin(s, s[np.any(L != 0., axis=0) | np.any(R != 0., axis=0)])
        pairs = [p for p, k in zip(pairs, keep) if k]
        K, L, R, one = K[np.ix_(keep, keep)], L[:, keep], R[:, keep], one[keep]
    chi0 = pair_chi0(h, pairs, q=q, energies=energies, delta=delta, nk=nk,
                     T=T, chi_prec=chi_prec, eigen=eigen)
    c0 = np.moveaxis(chi0, 2, 0) # frequency first
    if fixed_number and np.any(one): # the electrons are held
        from .channelchi import fixed_number as project
        c0 = np.array([project(c, one) for c in c0])
    # c0 (1 + K c0)^-1, the dressing with V = -K, one batched solve
    out = spins*(L@dress(c0, -K)@R.T)
    if component is not None:
        a, b = component
        out = out[:, a*nsite:(a+1)*nsite, b*nsite:(b+1)*nsite]
    return energies, out


def _check_channel(channel):
    """Refuse an unknown or an old value of channel= and return its
    canonical spelling. The names are those of the TDHF magnons, read from
    the registry of bsetk.spinflip (get_channel_names), so that the two
    routes accept the same values and refuse "auto" and "spinflip" with the
    same message. Imported here, since bsetk.spinflip pulls in the numba
    pair basis of the TDHF route."""
    from ..bsetk.spinflip import _check_channel as check
    return check(channel)


def pair_sectors(pairs):
    """Return the change of Sz each pair operator makes, one of -1, 0, +1
    per pair. A_P = c^dag_a c_b with a up and b down is S^+-like (+1),
    with a down and b up S^--like (-1), and with equal spins it is a
    charge or longitudinal spin operator (0), following the spin-orbital
    convention of the module (2*i up, 2*i+1 down)."""
    return np.array([int(a % 2 == 0) - int(b % 2 == 0) for (a, b, _) in pairs],
                    dtype=np.int64)


def _conserves_sz(h, tol=1e-10):
    """True if no matrix of the Hamiltonian connects an up and a down
    spin-orbital, i.e. if the mean field is collinear along z and has no
    spin-orbit coupling. Then chi0 does not couple the Sz sectors of the
    pair basis."""
    hd = h.get_multicell().get_dense()
    for m in [hd.intra] + [t.m for t in hd.hopping]:
        m = algebra.todense(m)
        if np.max(np.abs(m[0::2, 1::2])) > tol: return False
        if np.max(np.abs(m[1::2, 0::2])) > tol: return False
    return True


def _along_z(h, W=None):
    """h in the spin frame where its common spin axis is z, when it has one
    and the interaction W (None is the one h was converged with) is
    invariant under a spin rotation, see bsetk.spinflip.spin_axis_along_z.
    The spin-flip sectors of _channel_pairs are found for a state along z"""
    from ..bsetk.interaction import interaction_channels
    from ..bsetk.spinflip import spin_axis_along_z
    return spin_axis_along_z(h, interaction_channels(h, V=W))


def spin_flip_sectors(h, nk=None, T=None, tol=1e-6):
    """Return (acoustic,exchange,has_exchange) for a mean field that
    conserves Sz: the pair sectors (pair_sectors, -1 or +1) of the
    acoustic and of the exchange channel, and whether the exchange
    channel has an excitation at all. None if neither spin-flip channel
    has one.

    At positive frequency the poles of chi0 in the sector s are the
    excitations A_P creates, so the sector -1 holds the S^- excitations
    and +1 the S^+ ones. The acoustic channel is chosen as in
    bsetk.spinflip.spinflip_channels: S^- when the total Sz of the
    occupied states is positive or zero, S^+ when it is negative, since
    the generator of the acoustic magnon has positive Casida norm, 2 Sz
    for S^-. A channel has an excitation when there are occupied states
    of the spin it removes and empty states of the spin it adds, so a
    saturated ferromagnet has none in its exchange channel. When the
    channel chosen by Sz has no excitation and the other one has, the two
    are swapped, as in the TDHF route.

    The occupations are those of the scan, on the same k-mesh and at the
    temperature pair_chi0 uses, and the Hamiltonian is split into its up
    and its down block, which needs _conserves_sz(h)."""
    nk = loop_nk(h, nk, 20) # the k-mesh of the loop, see pair_chi0
    T = mean_field_temperature(h, T, None)
    hk = h.get_multicell().get_dense().get_hk_gen()
    ks = h.geometry.get_kmesh(nk=nk)
    occ = {+1: 0., -1: 0.} # occupied states of each spin, +1 up
    emp = {+1: 0., -1: 0.} # empty states of each spin
    for k in ks:
        m = algebra.todense(hk(np.array(k, dtype=np.float64)))
        for spin, block in ((+1, m[0::2, 0::2]), (-1, m[1::2, 1::2])):
            f = _occupations(np.linalg.eigvalsh(block), T)
            occ[spin] += np.sum(f)
            emp[spin] += np.sum(1. - f)
    small = tol*len(ks) # the TDHF tolerance, which grows with the mesh
    has = {-1: occ[+1] > small and emp[-1] > small, # S^-, up to down
           +1: occ[-1] > small and emp[+1] > small} # S^+, down to up
    sz = occ[+1] - occ[-1] # twice the total Sz
    acoustic, exchange = (+1, -1) if sz < -small else (-1, +1)
    if not has[acoustic]: # the acoustic channel is never left empty
        acoustic, exchange = exchange, acoustic
    if not has[acoustic]: return None # no spin-flip excitation at all
    return acoustic, exchange, has[exchange]


def _channel_pairs(h, pairs, K, channel, nk=None, T=None, tol=1e-10):
    """Return the indices of the pairs the pole search keeps.

    For a state that conserves Sz, with an interaction that conserves it
    too (K has no entry between different sectors), 1 + K chi0 is block
    diagonal in the change of Sz of the pairs, see pair_sectors. The
    sector with no change holds the charge and longitudinal spin excitons,
    the two spin-flip sectors hold the magnons, one channel each at
    positive frequency (spin_flip_sectors). channel has the names and the
    meaning of the TDHF magnons (bsetk.spinflip.magnon_problems):

      "acoustic"  the sector of the acoustic magnon, or every pair when
                  there is no such block structure (a canted or spiral
                  state, spin-orbit coupling, an in-plane exchange
                  anisotropy)
      "exchange"  the other spin-flip sector. Raises without the block
                  structure, and for a state with no excitation in it,
                  a saturated ferromagnet
      "both"      the two spin-flip sectors. Raises without the block
                  structure; for a saturated ferromagnet it is the
                  acoustic sector alone
      "all"       every pair, so the poles include the Sz-conserving
                  excitons

    nk and T are those of the scan, which decide the occupations and so
    which sector is the acoustic one."""
    nk = loop_nk(h, nk, 20) # the k-mesh of the loop, see pair_chi0
    channel = _check_channel(channel)
    every = np.arange(len(pairs))
    if channel == "all": return every
    split = channel in ("exchange", "both") # needs the two sectors
    s = pair_sectors(pairs)
    blocks = _sz_blocks(h, pairs, K, tol=tol)
    sectors = spin_flip_sectors(h, nk=nk, T=T) if blocks else None
    if sectors is None:
        if split:
            raise ValueError("channel=%r needs the spin-flip channels, and "
                "this mean field has none: the state or the interaction "
                "mixes the Sz sectors (a non-collinear state, spin-orbit "
                "coupling or an in-plane exchange anisotropy), or there is "
                "no spin-flip excitation at all. Use channel='all', which "
                "keeps every pair and still contains the magnons" % channel)
        return every # acoustic: the whole pair basis holds the magnon
    acoustic, exchange, has_exchange = sectors
    if channel == "exchange" and not has_exchange:
        raise ValueError("channel='exchange' asks for the spin-flip channel "
            "opposite to the acoustic magnon, and this mean field has no "
            "excitation there (a saturated ferromagnet, whose minority "
            "bands are empty), so it has no exchange mode. Use "
            "channel='acoustic'")
    keep = {"acoustic": [acoustic], "exchange": [exchange],
            "both": [acoustic] + ([exchange] if has_exchange else [])}
    return every[np.isin(s, keep[channel])]


def _pole_grid(h, energies=None, delta=None):
    """(energies,delta) of a pole scan: the ascending grid from zero
    (chitk.rpa._grid_from_zero), by default 300 frequencies from 0 to 3
    times the largest hopping of h, and the broadening, by default 0.01
    times it"""
    from .rpa import _grid_from_zero
    unit = energy_unit(h)
    if delta is None: delta = 1e-2*unit
    if energies is None: energies = np.linspace(0., 3., 300)*unit
    return _grid_from_zero(energies, delta), delta


def pair_rpa_poles(h, W=None, q=None, energies=None, delta=None, nk=None,
                   T=None, chi_prec=None, channel="acoustic", eigen=None):
    """Return the poles of the pair-basis ladder: the frequencies where an
    eigenvalue of 1 + K chi0 crosses zero, i.e. the magnons. Same
    (npoles,2) [frequency, residual imaginary part] convention as
    chitk.rpa.rpa_kernel_poles, and the same warning about judging a mode
    by the MAGNITUDE of that imaginary part rather than its sign.

    The poles at positive frequency at q are the modes of momentum -q, as
    in chitk.chiAB.chiAB_q; magnon_bands_pair passes -q.

    T is the temperature of the occupations, by default that of the
    mean-field loop of h (see pair_chi0).

    channel selects the pairs, with the names and the meaning of the TDHF
    magnons (bsetk.spinflip.magnon_problems), see _channel_pairs. By
    default ("acoustic") a state that conserves Sz keeps only the
    spin-flip sector of the acoustic magnon, so the poles at positive
    frequency are the magnons of bsetk.spinflip.magnon_energies with its
    default channel; "exchange" and "both" give the other sector and the
    two together, and "all" also the charge and longitudinal spin
    excitons (measured on the U=3, V1=0.5 honeycomb Neel state at nk=6: a
    fourfold one at 0.96 at Q=0, which TDHF gives with channel="all" and
    which has no weight in the transverse spin response). Before 1
    December 2026 the default kept both spin-flip sectors.

    The names refer to positive frequencies. A sector also has poles at
    negative frequency, minus the energies of the other channel, since
    chi_{S^+S^-}(w) and chi_{S^-S^+}(-w) have the same poles. The default
    grid, 300 frequencies from 0 to 3 times the largest hopping, starts at
    zero, so a channel returns its own modes only. On a grid that goes below
    zero "acoustic" also returns the exchange magnons of a ferrimagnet with a minus sign.
    A magnon of the channel itself at negative energy, the sign that the
    state is not the mean-field ground state (-0.39 at q=1/4 on the
    saturated Hubbard chain with U=10 at half filling), shows on such a
    grid only.

    Two features of the scan to keep in mind. A sign change of the real
    part through a pole of chi0, where the eigenvalue goes through
    infinity rather than through zero, is a bare electron-hole pair of the
    continuum and not a mode, so it is not returned (see chitk.rpa._zero_crossings
    for the test). And the Goldstone mode of an antiferromagnet at Q=0 is a double zero at
    w=0, which the broadening opens into a simple zero at w=delta (the
    eigenvalue goes as delta^2 - w^2 there, and near Q=0 the acoustic
    branch is found at sqrt(w_Q^2 + delta^2): measured on the same Neel
    state at Q=(0.01,0.01), 0.11730 against 0.11728 at delta=1e-2, where
    TDHF gives 0.11685). So when the grid starts
    above zero, it is continued down to w=0 with its own step
    (chitk.rpa._grid_from_zero), and the modes below its first frequency are
    found as on a grid from zero, the Goldstone mode at about delta. The
    Goldstone mode of a ferromagnet or a ferrimagnet at Q=0 is a simple
    zero, which the broadening moves from w=0 by a term in delta^2:
    measured on the Lieb ferrimagnet (U=3, nk=6) at +0.9 delta^2, 1e-6
    at delta=1e-3 and 8.6e-5 at delta=1e-2. A grid from zero then finds
    it, and does not show its image in the other sector, at minus that
    frequency. A zero mode that sits below w=0 needs a grid that starts
    below zero.

    A state collinear along another axis than z, with an interaction that is
    invariant under a spin rotation, is taken in the spin frame where it is
    along z (bsetk.spinflip.spin_axis_along_z), so the channels and the
    poles do not depend on the direction of the moments.

    eigen is the diagonalization of the mesh shared between calls, as in
    pair_chi0. It belongs to the spin frame of h, which is then kept."""
    nk = loop_nk(h, nk, 20) # the k-mesh of the loop, see pair_chi0
    if W is None: require_loop_state(h) # no term added after the loop
    from .rpa import _track_eigenvalue_branches, _zero_crossings
    channel = _check_channel(channel) # before any work
    es, delta = _pole_grid(h, energies, delta)
    if channel != "all" and eigen is None: # the frame of the sectors
        h = _along_z(h, W)
    pairs, xvals, diag, K = _setup(h, W=W, q=q)
    keep = _channel_pairs(h, pairs, K, channel, nk=nk, T=T)
    chi0 = pair_chi0(h, [pairs[i] for i in keep], q=q, energies=es,
                     delta=delta, nk=nk, T=T, chi_prec=chi_prec, eigen=eigen)
    K = K[np.ix_(keep, keep)]
    iden = np.identity(len(keep), dtype=np.complex128)
    raw = np.array([np.linalg.eigvals(iden + K@chi0[:, :, w])
                    for w in range(len(es))])
    eigs = _track_eigenvalue_branches(raw)
    return _zero_crossings(es, eigs)


def _charge_and_spin_pairs(pairs):
    """(T,kinds): the matrix that writes the charge and the three spin
    components of every pair of sites in terms of the pair operators,
    O_a = sum_st (o_a)_st A_(is,jt) with o_a = (1, sigma/2), and the name
    "charge" or "spin" of every row. pairs must hold the four spin
    combinations of each pair of sites"""
    from .channelchi import _site_matrices
    index = {p: n for n, p in enumerate(pairs)}
    ops = _site_matrices(False) # the charge and the spin
    bonds = list(dict.fromkeys([(a//2, b//2, d) for (a, b, d) in pairs]))
    T = np.zeros((len(pairs), len(pairs)), dtype=np.complex128)
    for o in range(4):
        for m, (i, j, d) in enumerate(bonds):
            for s in range(2):
                for t in range(2):
                    n = index[(2*i+s, 2*j+t, d)]
                    T[o*len(bonds)+m, n] = ops[o][s, t]
    return T, ["charge"]*len(bonds) + ["spin"]*(3*len(bonds))


def pair_charge_poles(h, q=None, energies=None, delta=None, nk=None, T=None,
                      chi_prec=None, eigen=None):
    """The poles of the pair-basis ladder whose mode is mostly on the
    charge, in the convention of pair_rpa_poles: the plasmons and the
    charge-order modes of a mean field with an interaction between sites.

    The ladder is written in the charge and the three spin components of
    every pair of sites, and each zero of 1 + K chi0 is given to the block
    that holds most of its mode, as for an onsite interaction
    (chitk.channelchi.block_zeros). The charge of a bond, the change of a
    hopping that the Fock term makes, counts as charge. A spinless
    Hamiltonian, and one that is the same for the two spins (_one_spin),
    has the charge alone, and every zero is returned"""
    nk = loop_nk(h, nk, 20) # the k-mesh of the loop, see pair_chi0
    require_loop_state(h) # no term added after the loop
    from .channelchi import block_zeros
    es, delta = _pole_grid(h, energies, delta)
    pairs, _, _, K = _setup(h, q=q)
    T = mean_field_temperature(h, T, None)
    h1 = _one_spin(h, eigen=eigen)
    if h1 is not None: # the charge, from one of the two spins
        pairs, K = _charge_pairs(pairs, K)
        h = h1
    if h.has_spin: # the four spin combinations of each pair of sites
        bonds = dict.fromkeys([(a//2, b//2, d) for (a, b, d) in pairs])
        pairs, K = _with_pairs(pairs, K, [(2*i+s, 2*j+t, d)
            for (i, j, d) in bonds for s in range(2) for t in range(2)])
        R, kinds = _charge_and_spin_pairs(pairs)
        if _sz_blocks(h, pairs, K): # the charge moves with Sz alone
            keep = pair_sectors(pairs) == 0
            rows = np.any(R[:, keep] != 0., axis=1)
            pairs = [p for p, k in zip(pairs, keep) if k]
            R, K = R[np.ix_(rows, keep)], K[np.ix_(keep, keep)]
            kinds = [x for x, k in zip(kinds, rows) if k]
    else: R, kinds = np.identity(len(pairs)), ["charge"]*len(pairs)
    chi0 = pair_chi0(h, pairs, q=q, energies=es, delta=delta, nk=nk, T=T,
                     chi_prec=chi_prec, eigen=eigen)
    chi0 = R@np.moveaxis(chi0, 2, 0)@R.conj().T # frequency first
    Ri = np.linalg.inv(R)
    return block_zeros(es, chi0, -Ri.conj().T@K@Ri, kinds, "charge")


def _bands_over_path(h, poles, qpath=None, nq=None, write=None, bands=None,
                     **kwargs):
    """The poles of poles(h,q=,**kwargs) along a q-path, as the flat
    arrays (qs,ws,gammas) of chitk.spinchi.magnon_bands. The poles at q are
    those of the ladder at -q, whose modes have momentum q. The bands at k
    are the same at every q of the path and are diagonalized once. They are
    those of the Hamiltonian bands, h by default"""
    from ..bsetk.bands import refuse_path_momentum
    refuse_path_momentum(kwargs, "the pole search of the pair basis")
    from .spinchi import _map_over_q
    from .gridchi import path_eigen
    from ..klist import get_qpath
    qpath = get_qpath(h.geometry, qpath, nq, write=write)
    if kwargs.get("W", None) is None: require_loop_state(h) # once for all q
    if kwargs.get("eigen", None) is None:
        nk = loop_nk(h, kwargs.get("nk", None), 20) # the mesh of the loop
        kwargs = dict(kwargs, nk=nk, eigen=path_eigen(h if bands is None else bands, nk))
    # serially under pyqula.gpu.set_gpu(True): with a single device,
    # pcall's worker processes are contention rather than parallelism
    outs = _map_over_q(lambda q: poles(h, q=-np.array(q), **kwargs), qpath)
    qs, ws, gammas = [], [], []
    for iq, found in enumerate(outs):
        for (w, gm) in found:
            qs.append(iq) ; ws.append(w) ; gammas.append(gm)
    return np.array(qs), np.array(ws), np.array(gammas)


def plasmon_bands_pair(h, **kwargs):
    """The bands of pair_charge_poles along a q-path, with the arguments
    and the layout of magnon_bands_pair. chitk.densitychi.plasmon_bands
    takes this route for a mean field with an interaction between sites"""
    return _bands_over_path(h, pair_charge_poles, bands=_one_spin(h), **kwargs)


def magnon_bands_pair(h, qpath=None, nq=None, write=None, **kwargs):
    """Return the magnon bands from the pair-basis ladder, scanned along a
    q-path: the third route to the same physics.

    Compared with the other two -- chitk.spinchi.magnon_bands (site basis)
    and bsetk.spinflip.magnon_bands_tdhf (electron-hole pair basis) -- this
    one keeps the frequency scan of the first while carrying the interaction
    rung of the second, so it handles a neighbour-shell density-density
    interaction, needs no gap, and returns a chi(omega) rather than an
    eigenvalue list. It costs a frequency grid, and its poles are limited
    by the broadening delta the way any frequency scan is.

    The keyword arguments are those of pair_rpa_poles, channel included:
    for a state that conserves Sz only the spin-flip sector of the
    acoustic magnon is kept by default, "exchange" and "both" give the
    other one and the two together, as for the TDHF magnons, and
    channel="all" adds the charge and longitudinal excitons.

    Returns (qs,ws,gammas), the same flat-array convention as
    chitk.spinchi.magnon_bands: judge how well defined a mode is by
    abs(gammas), not by its sign. The poles at q are those of
    pair_rpa_poles at -q, whose modes have momentum q."""
    if "channel" in kwargs: # refused here, before any q-point is solved
        kwargs["channel"] = _check_channel(kwargs["channel"])
    if kwargs.get("eigen", None) is None and \
            kwargs.get("channel", None) != "all": # the frame of the sectors
        h = _along_z(h, kwargs.get("W", None))
    return _bands_over_path(h, pair_rpa_poles, qpath=qpath, nq=nq,
                            write=write, **kwargs)
