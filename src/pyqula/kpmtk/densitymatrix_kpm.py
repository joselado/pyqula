# KPM (Chebyshev/sparse) density matrix, restricted to the elements
# actually required by a density-density interaction.
#
# The existing SCF machinery (scftk/densitydensity.py) always
# computes a *dense* n x n density-matrix block for every lattice vector
# appearing in the interaction dictionary "v" (see get_dm/full_dm there),
# using exact diagonalization on a k-mesh. Here we instead:
#   1) sample the same k-mesh the exact-diagonalization path would use
#      (h.geometry.get_kmesh), and at each k build the small Bloch
#      Hamiltonian H(k) -- still sparse/no bigger than the unit cell --
#      then get each needed <i|P_occ(H(k))|j> occupied-projector element
#      from Chebyshev moments instead of diagonalizing H(k), every pair and
#      every k-point in one block recursion (kpmtk/pairmomentsnumba.py on
#      the CPU, kpmtk/pairmomentsjax.py on the GPU), and
#   2) only evaluate the (i, j) pairs that "v" actually has nonzero
#      couplings for, instead of a dense block; the same per-k values are
#      reused across every direction that needs them (see
#      _dm_kpm_from_needed), with the per-direction dependence entering
#      only through the Bloch phase applied during the k-sum -- matching
#      the exact-diagonalization path's own phase convention
#      (dmtk/fulldm.py's exp(2*pi*i*k.d)).
#
# BdG/Nambu Hamiltonians (h.has_eh) need a separate "which elements"
# function (required_elements_eh) instead of just required_elements,
# because the extra electron-hole doubling is stored in a different index
# convention than v's -- see required_elements_eh's docstring -- but reuse
# the exact same per-k Bloch KPM engine (_dm_kpm_from_needed) once the
# needed (direction,row,col) entries are known.
from contextlib import contextmanager
from functools import lru_cache
import numpy as np
from numba import jit
from scipy.sparse import csr_matrix


def sparse_hk_gen(h):
    """The Bloch generator of h, with H(k) built sparse. KPM is always
    sparse, a choice of the maintainer: the recursion acts on a sparse
    matrix, and building H(k) dense at every k-point to convert it after
    was half of the time of a KPM DOS on an 1800-site supercell"""
    if not h.is_sparse:
        h = h.copy() ; h.turn_sparse()
    return h.get_hk_gen()
from scipy.special import expit

from .. import parallel
from .bandwidth import estimate_bandwidth
from .kernels import jackson_kernel

# Shared defaults for the KPM SCF's tuning knobs. scftk/
# densitydensity_kpm.py's generic_densitydensity_kpm/densitydensity_kpm
# reference these same constants (rather than separately hardcoding their
# own copies) so the density-matrix computation and the Fermi-energy
# search can never silently drift apart on what "unspecified" means.
DEFAULT_NK = 8
DEFAULT_NPOL = 200


def required_elements(v, tol=1e-10):
    """Given the interaction dictionary v (lattice vector -> matrix),
    return the set of (direction, i, j) density-matrix entries actually
    read by scftk/densitydensity.py for every nonzero v[d][i,j]:
      - normal_term_ij (via get_mf_normal) reads dm[d2][j,i] (d2=-d, and
        indices SWAPPED relative to v's own (i,j)) -- so that transposed
        entry is requested at direction d2, not the raw (d,i,j) location;
      - the double counting of the energy, get_dc_energy_mf, contracts the
        mean field with dm[d][i,j] directly, un-transposed, at
        v's own (d,i,j) location.
    Both are required (they are different matrix entries in general), so
    each nonzero v[d][i,j] contributes both. This does not need v to
    contain both +d and -d as a symmetry assumption: processing direction
    d alone already yields the exact entries both consumers read for that
    (d,i,j) pair, regardless of whether v happens to be Hermitian.
    Also adds the onsite occupations dm[(0,0,0)][i,i]/[j,j] that the
    Hartree term needs."""
    needed = set()
    for d, m in v.items():
        m = np.asarray(m)
        rows, cols = np.nonzero(np.abs(m) > tol)
        d = tuple(d)
        d2 = tuple(-x for x in d)
        for i, j in zip(rows, cols):
            i, j = int(i), int(j)
            needed.add((d, i, j))    # raw: get_dc_energy_mf's dm[d][i,j]
            needed.add((d2, j, i))   # transposed at -d: get_mf_normal's dm[d2][j,i]
            needed.add(((0, 0, 0), i, i))
            needed.add(((0, 0, 0), j, j))
    return needed


def _local_nambu_index(orb, sector):
    """Map a v-space (spin-doubled, electron-sector-only) orbital index
    into its position inside the per-site interleaved Nambu unit cell that
    h.intra actually uses when h.has_eh (sctk/reorder.py's
    block2nambu_matrix: each site's 4 Nambu slots are, in order,
    [up-electron, down-electron, down-hole, up-hole]). "sector" is "e" for
    the electron partner of orb, or "h" for its hole partner.

    A Nambu Hamiltonian is always spinful in pyqula, so there are always
    four slots per site."""
    site, spin = orb//2, orb % 2
    if sector == "e": return 4*site + spin
    elif sector == "h": return 4*site + 2 + spin
    else: raise ValueError(sector)


def required_anomalous_elements(v, tol=1e-10):
    """Pairing (anomalous) density-matrix entries the BdG mean field needs,
    in the same "block" index convention v itself uses (electron indices
    0..N-1, hole-sector-local indices 0..N-1) -- see
    scftk/superscf.py's anomalous_term_ij_jit, which for a given
    (spinless-site i, spinless-site j) pair reads:
        out[2i,2j]     = v[2i,2j+1]  * dm[2j,2i]
        out[2i,2j+1]   = v[2i,2j]    * dm[2j+1,2i]
        out[2i+1,2j+1] = v[2i+1,2j]  * dm[2j+1,2i+1]
        out[2i+1,2j]   = v[2i+1,2j+1]* dm[2j,2i+1]
    Relabelling each case by the (a,b) index pair of the v[..] factor that
    gates it, every case reduces to the same rule: dm[b^1,a] is read
    whenever v[d][a,b] is nonzero (b^1 flips the spin index at fixed site
    -- the up/down partner needed by the pairing channel), and (per
    get_mf_anomalous) this dm is read at direction d2=-d, not d."""
    needed = set()
    for d, m in v.items():
        m = np.asarray(m)
        rows, cols = np.nonzero(np.abs(m) > tol)
        d2 = tuple(-x for x in d)
        for a, b in zip(rows, cols):
            a, b = int(a), int(b)
            needed.add((d2, b ^ 1, a))
    return needed


def required_elements_eh(v, tol=1e-10):
    """Alternative to required_elements for BdG/Nambu Hamiltonians
    (h.has_eh): returns the (direction, row, col) entries actually read
    out of dm, in dm's native per-site-interleaved Nambu-local indexing
    (matching h.intra's own layout), instead of the whole dense (2n)x(2n)
    block per direction.

    get_mf's has_eh branch (scftk/densitydensity.py) extracts
    two sub-blocks out of each dm[key] via superconductivity.get_eh_sector
    (which internally reorders dm[key] with sctk/reorder.py's
    nambu2block): the electron-electron block dme[key] = dm[key]'s "ee"
    corner, fed into the *same* get_mf_normal used for non-SC Hamiltonians
    -- so it needs exactly required_elements(v)'s (d,i,j) triples, just
    with i and j each remapped from v's electron-sector index space into
    their Nambu-local position (_local_nambu_index(.,"e")); and the
    electron-hole ("anomalous"/pairing) block dma10[key], read at
    required_anomalous_elements(v)'s (d,p,q) triples with p remapped via
    _local_nambu_index(.,"e") and q via _local_nambu_index(.,"h").
    The double counting of the energy, get_dc_energy_mf in scftk/densitydensity.py,
    reads dm only through get_eh_sector, the electron block and the (0,1)
    block, at the entries where the mean field is nonzero. The raw,
    un-mapped (d,i,j) positions added below were what the older
    get_dc_energy read on the whole Nambu matrix; get_dc_energy_mf does
    not read them, and they are still requested, a few extra entries per
    direction."""
    ee = required_elements(v, tol=tol)
    anomalous = required_anomalous_elements(v, tol=tol)
    needed = set()
    for d, i, j in ee:
        needed.add((d, _local_nambu_index(i, "e"), _local_nambu_index(j, "e")))
        needed.add((d, i, j))  # raw, un-mapped: read by the older get_dc_energy, not by get_dc_energy_mf
    for d, p, q in anomalous:
        needed.add((d, _local_nambu_index(p, "e"), _local_nambu_index(q, "h")))
    return needed


@jit(nopython=True,cache=True)
def _chebyshev_basis(xs,n_moments):
    """T[n,:] = T_n(xs) for n=0..n_moments-1, via the standard 3-term
    Chebyshev recursion T_0=1, T_1=x, T_{n+1}=2x*T_n-T_{n-1}. Building this
    array once (shared by every (row,col,k) triple -- xs/n_moments never
    change within one _dm_kpm_from_needed call) instead of implicitly
    recomputing it inside a per-pair kpm.dm_ij_energy/generate_profile call
    is the difference between one O(n_moments*ne) recursion total and one
    per pair -- see _dm_kpm_from_needed's docstring for the measured
    effect."""
    ne = len(xs)
    T = np.zeros((n_moments,ne))
    T[0,:] = 1.0
    if n_moments>1: T[1,:] = xs
    for n in range(2,n_moments):
        T[n,:] = 2.*xs*T[n-1,:]-T[n-2,:]
    return T


def _estimate_kpm_scale(hk_gen,ks):
    """Shared KPM energy-rescaling estimate -- 1.1x the largest per-k
    Gershgorin bandwidth bound (kpmtk.bandwidth.estimate_bandwidth) over
    the sampled k-mesh -- used by both _dm_kpm_from_needed and
    get_fermi4filling_kpm whenever scale=None. Factored out so a caller
    that needs both on the SAME Hamiltonian (e.g. scftk.spinspin
    ._run_anisotropic_scf's integration="kpm" branch, which calls
    get_fermi4filling_kpm then _dm_kpm_from_needed every SCF iteration) can
    estimate it once and pass the same value to both, instead of each
    independently re-sweeping the whole k-mesh through estimate_bandwidth
    for an identical result."""
    return 1.1*max(estimate_bandwidth(hk_gen(k)) for k in ks)


@contextmanager
def _numba_threads(cores):
    """Run the block inside with cores numba threads, and restore the
    previous count on exit; None leaves the count alone. The KPM recursion
    runs on numba threads (pairmomentsnumba) and never on the process pool
    of parallel.pcall, so cores= of the KPM routes is a thread count. It
    used to call parallel.set_cores every iteration, which re-forked a pool
    that received no task and left the package-wide core count behind
    (bug_audit_6.md #10). parallel.set_enabled(False) still clamps it to 1,
    and numba caps it at the threads it was started with"""
    if cores is None:
        yield
        return
    import numba
    if (isinstance(cores, (bool, np.bool_))
            or not isinstance(cores, (int, np.integer)) or cores < 1):
        raise ValueError("cores, the numba threads of the KPM recursion, "
                "must be a whole number of at least 1, got %r" % (cores,))
    n = min(int(cores), numba.config.NUMBA_NUM_THREADS)
    if not parallel.enabled: n = 1
    old = numba.get_num_threads()
    numba.set_num_threads(n)
    try:
        yield
    finally:
        numba.set_num_threads(old)


# The occupied window of the density matrix and the cumulative density of
# states of the Fermi count stop at -+_WINDOW*scale,
# where the Chebyshev weight 1/sqrt(1-x^2) becomes singular, so a state
# between _WINDOW*scale and scale is never integrated. The estimated scale
# is 1.1 times the Gershgorin bound and always leaves that margin; a scale
# given by the caller is checked by _check_scale_margin
_WINDOW = 0.99


@lru_cache(maxsize=16)
def _gauss_legendre(m):
    """Gauss-Legendre nodes and weights on [-1,1], cached: numpy builds
    them from an eigenvalue problem that costs m^3, and the Fermi search
    asks for the same m at every step"""
    return np.polynomial.legendre.leggauss(m)


def _occupation_coefficients(n_moments, x0, Tr):
    """The coefficients c_n of the occupied fraction in the Chebyshev
    moments: for a density of states rho(x) on [-1,1] with moments mu_n,
    the integral of rho(x) f((x-x0)/Tr), f the Fermi function, is
    sum_n g_n c_n mu_n, with g_n the Jackson kernel. The same c_n give an
    entry of the density matrix from the moments of that entry, so the
    density matrix and the Fermi count use one rule.

    With x = cos(theta) the Chebyshev weight 1/sqrt(1-x^2) is removed, and
    the step part is a closed form, exact to rounding:
    c_0 = (pi-theta0)/pi and c_n = -2 sin(n theta0)/(n pi), theta0 =
    arccos(x0). A trapezoid rule on an energy grid, used before, lost half
    a grid cell of the density of states at the Fermi level, which is large
    when the Fermi level is in a level broadened by the kernel: 0.19
    electrons of 66 on a honeycomb flake whose Fermi level is in a
    degenerate shell, at npol=200 and at npol=3200 alike.

    At a finite reduced temperature Tr the difference f - step is nonzero
    only within 40 Tr of x0; it is integrated with Gauss-Legendre in theta,
    on each side of x0, with about eight points per period of the highest
    Chebyshev polynomial."""
    n = np.arange(n_moments)
    coef = np.ones(n_moments); coef[1:] = 2.0 # mu_0 has 1, mu_{n>=1} has 2
    th0 = np.arccos(np.clip(x0, -1., 1.))
    c = np.empty(n_moments)
    c[0] = (np.pi - th0)/np.pi
    c[1:] = -2.*np.sin(n[1:]*th0)/(n[1:]*np.pi)
    if Tr is None or Tr <= 0.: return c
    L = 40.*Tr # beyond it f and the step differ by less than 4e-18
    for (a, b) in [(x0 - L, x0), (x0, x0 + L)]: # each side of the step
        a, b = max(a, -1.), min(b, 1.)
        if b <= a: continue
        ta, tb = np.arccos(b), np.arccos(a) # theta decreases with x
        m = 64 + 4*int(n_moments*(tb - ta)/np.pi)
        m = 1 << int(np.ceil(np.log2(m))) # a power of 2, so the rule is reused
        t, w = _gauss_legendre(m)
        th = 0.5*(tb - ta)*t + 0.5*(tb + ta)
        w = 0.5*(tb - ta)*w
        x = np.cos(th)
        dw = expit(-(x - x0)/Tr) - (x < x0) # f minus the step
        c += coef*(np.cos(np.outer(n, th)) @ (w*dw))/np.pi
    return c


# the step in x0 of the centred difference of _occupation_slope. The
# coefficients vary on the scale of the kernel, 1/n_moments, so the error
# of the difference is about (n_moments*_SLOPE_STEP)^2, 3e-8 at 1600
# moments, and the rounding 1e-16/_SLOPE_STEP
_SLOPE_STEP = 1e-7


def _occupation_slope(n_moments, x0, Tr):
    """The derivative of _occupation_coefficients with respect to x0, the
    coefficients of the change of the density matrix (and of the count)
    per unit of the reduced Fermi level: at T=0 a delta function at x0
    smoothed by the kernel, a local density of states. A centred
    difference, so it is the derivative of the same rule at any T"""
    hx = _SLOPE_STEP
    return (_occupation_coefficients(n_moments, x0 + hx, Tr)
            - _occupation_coefficients(n_moments, x0 - hx, Tr))/(2.*hx)


def _moment_slope(scale, mus, T=0.):
    """The derivative of the count of _moment_count at zero energy, per
    unit of energy: the density of states per orbital at the Fermi level,
    smoothed by the kernel and by T"""
    mus = np.asarray(mus).real
    g = jackson_kernel(np.ones(len(mus)))
    Tr = (abs(T) if T is not None else 0.)/scale
    return np.sum(g*_occupation_slope(len(mus), 0., Tr)*mus)/scale


def _moment_count(scale, mus, T=0.):
    """From the Chebyshev moments mus of the density of states per orbital
    of an expansion with this scale, the occupied fraction at a chemical
    potential, count(mu), mu in the energy units of H, and the Fermi level
    of a filling, fermi(filling). The count uses the coefficients of the
    density matrix (_occupation_coefficients), so a density matrix built
    at the Fermi level fermi(f) has the trace f times the number of
    orbitals, to the tolerance of the search, also when f is not a whole
    number of states: a level at the Fermi energy is then partly occupied.
    The Jackson kernel keeps the broadened density of states positive, so
    the count is monotonic in mu and its inversion is bracketed."""
    mus = np.asarray(mus).real
    g = jackson_kernel(np.ones(len(mus)))
    Tr = (abs(T) if T is not None else 0.)/scale
    def nelec(x): return np.sum(g*_occupation_coefficients(len(mus), x, Tr)*mus)
    def count(mu): return nelec(mu/scale)
    lo, hi = -1. - 40.*Tr, 1. + 40.*Tr # nothing and everything occupied
    def fermi(filling):
        if filling <= nelec(lo): return scale*lo
        if filling >= nelec(hi): return scale*hi
        from scipy.optimize import brentq
        # the count rises by about one state per kernel width pi/len(mus)
        xtol = min(1e-14, 1e-10*Tr) if Tr > 0. else 1e-14
        return scale*brentq(lambda x: nelec(x) - filling, lo, hi, xtol=xtol)
    return count, fermi


def _check_scale_margin(ms, scale, given):
    """Raise if a scale given by the caller leaves part of the spectrum of
    H(k) between _WINDOW*scale and scale, the margin that the occupied
    window never integrates (a chain with spectrum [-2,2] at scale=2.0 lost
    0.045 of its onsite occupation there, with no error). ms are the
    matrices H(k)/scale. The Gershgorin bound settles almost every case at
    no cost; only when it reaches the margin is the spectral radius found
    exactly, so a valid scale between the radius and the bound is kept"""
    if not given: return
    from .bandwidth import estimate_bandwidth
    for m in ms:
        if estimate_bandwidth(m) <= _WINDOW: continue
        if m.shape[0] <= 200:
            r = np.max(np.abs(np.linalg.eigvalsh(m.toarray())))
        else:
            from scipy.sparse.linalg import eigsh
            r = np.max(np.abs(eigsh(m, k=1, which="LM",
                return_eigenvectors=False, tol=1e-10)))
        if r > _WINDOW:
            raise ValueError("the KPM scale=%g is within %g%% of the "
                    "spectral radius %g of H(k): the occupied window stops "
                    "at -+%g*scale, where the Chebyshev weight is singular, "
                    "so the states beyond it would be lost. Pass a scale "
                    "above %g, or leave scale=None to have it estimated"
                    % (scale, 100*(1-_WINDOW), r*scale, _WINDOW,
                       r*scale/_WINDOW))


def _check_scale_covers_spectrum(mus, scale, given, kpm_prec="double"):
    """Raise if Chebyshev moments of H(k)/scale show part of its spectrum
    outside [-1,1]. For a Hermitian matrix with its spectrum inside that
    interval every moment is bounded, |<a|T_n(H)|b>| <= 1 for unit vectors
    a and b, while T_n grows exponentially outside it, so a moment past one
    (or a NaN/inf) means that the scale is too small. This is exact rather
    than a comparison with the Gershgorin bound _estimate_kpm_scale uses,
    which is only an upper bound on the spectral radius and would refuse a
    valid scale between the two; the tolerance only absorbs the roundoff a
    spectrum edge sitting exactly at +-1 picks up along the recursion.
    given says whether the scale came from the caller or from
    _estimate_kpm_scale, which can only fail on a non-Hermitian H(k).
    kpm_prec is the precision the moments were computed in: a single
    precision recursion drifts by about n*eps, so a state near zero energy,
    where |T_2n(0)|=1, takes a moment past one by more than the double
    precision tolerance and would be refused with a valid scale."""
    from .scaleguard import moments_within_bound
    if moments_within_bound(mus, kpm_prec=kpm_prec): return
    if given:
        raise ValueError("the KPM scale=%g does not cover the spectrum of "
                "H(k): the Chebyshev expansion needs every eigenvalue inside "
                "[-scale,scale], and in a mean-field loop that is the "
                "spectrum after the Fermi shift, not the bare band "
                "structure. Leave scale=None to have it estimated on the "
                "Hamiltonian actually expanded, or pass a larger one"
                % scale)
    raise ValueError("the Chebyshev moments of H(k) diverge although the KPM "
            "scale=%g was estimated from its Gershgorin bound, which only "
            "happens when H(k) is not Hermitian; check that the Hamiltonian "
            "and any mean-field guess passed in are Hermitian" % scale)


def resolve_kpm_prec(kpm_prec):
    """The precision of the Chebyshev recursion of the KPM mean field:
    None picks single precision on the device, where the card's float32
    makes it the fast option and it agrees with double to about 1e-8 in
    the density matrix (future_development/gpu_kpm_mean_field.md), and
    double precision on the CPU. Both backends take either one explicitly,
    and the names are those of the backend in use."""
    get_precision_names = _pair_moments().get_precision_names
    if kpm_prec is None:
        from .. import gpu
        return "single" if gpu.get_gpu() else "double"
    if kpm_prec not in get_precision_names():
        raise ValueError("kpm_prec must be one of %s (or None, single on "
                "the GPU and double on the CPU), got %r"
                % (", ".join(repr(x) for x in get_precision_names()), kpm_prec))
    return kpm_prec


def _dm_kpm_from_needed(h, needed, nk=DEFAULT_NK, scale=None,
                         npol=DEFAULT_NPOL, ne=None, cores=None, T=0.0,
                         kpm_prec=None, trace=False, radius=None,
                         slope=False):
    """Shared Bloch-KPM engine: given the (direction, row, col)
    density-matrix entries to compute (in whatever index convention the
    caller's "needed" set already uses -- see required_elements/
    required_elements_eh), sample the same k-mesh the exact-diagonalization
    path uses (h.geometry.get_kmesh(nk=nk)), and get each needed
    <i|P_occ(H(k))|j> occupied-projector element from the Chebyshev
    moments of the Bloch Hamiltonian H(k) instead of diagonalizing it. A
    given (i,j) pair is computed once per k (not once per direction): every
    direction that needs it reuses the same per-k value, weighted by the
    Bloch phase exp(2*pi*i*k.d) and summed over k, exactly mirroring the
    exact-diagonalization path's own phase convention (dmtk/fulldm.py).

    T is the same finite-temperature smearing scftk/
    densitydensity.py's ED path applies via Fermi-Dirac occupation
    (densitymatrix.py's full_dm(h,T=...)): rather than a hard cutoff at
    the Fermi energy (E=0), the occupied-window integration is weighted by
    the Fermi function at temperature T, and the window is extended a bit
    above 0 so that weight isn't dropped. T=0 (the default) is treated the
    same tiny regularization (1e-15) full_dm itself uses, recovering an
    effectively-hard cutoff.

    The moments of every pair and every k-point come from a block
    recursion whose columns are the distinct starting vectors e_j, on the
    CPU with numba (kpmtk/pairmomentsnumba.py) and on the GPU with jax
    (kpmtk/pairmomentsjax.py), as the package-wide switch selects.
    kpm_prec is the precision of that recursion (see resolve_kpm_prec).
    This replaced one numba recursion per pair and per k: the per-pair
    loop ran the same recursion two or more times per site, and on a
    1728-orbital island took 27 s per evaluation against 1.6 s for the
    jax block in double precision and 0.46 s in single on a consumer card
    (future_development/gpu_kpm_mean_field.md). cores is the number of
    numba threads of that recursion during the call, see _numba_threads;
    it starts no process pool and leaves the package-wide counts alone.

    trace=True also returns the trace moments of H(k), see
    _kpm_pair_values, as (dm, trace). slope=True also returns the
    derivative of the density matrix with respect to the Fermi level, from
    the same moments, as (dm, slope) or (dm, slope, trace). radius
    truncates the recursion to the sites within that many hops of each
    starting orbital (kpmtk/truncation.py), None for the full one.

    A density-matrix entry is linear in its moments, so the energy
    integral of the Jackson-damped Chebyshev series against the Fermi
    weights is done once, on the basis, and each pair's value is the
    contraction of its moments with the resulting coefficients."""
    norb = h.intra.shape[0]
    needed = sorted(needed)
    ds = sorted({d for (d, i, j) in needed})
    # H(k) is Hermitian, and so is any function of it, so the (j,i) value
    # at each k is the conjugate of the (i,j) one. Computing both from
    # their own moments lets roundoff open an anti-Hermitian part in the
    # density matrix, which the mean-field loop amplifies by a fixed factor
    # every iteration until the recursion diverges. Only i<=j is computed
    # (_kpm_pair_values) and i>j is set by conjugation below, which makes
    # dm[-d][j,i] = conj(dm[d][i,j]) hold by construction and halves the
    # moment work. This is Hermiticity of the whole matrix, so it holds
    # just as well for an electron-hole entry of a Nambu H(k), whose
    # partner is the hole-electron entry, not another pairing one.
    pairs = sorted({(min(i, j), max(i, j)) for (_, i, j) in needed})
    pair_index = {p: idx for idx, p in enumerate(pairs)}
    out = _kpm_pair_values(h, np.array(pairs, dtype=np.int64).reshape(-1, 2),
            nk=nk, scale=scale, npol=npol, ne=ne, cores=cores, T=T,
            kpm_prec=kpm_prec, trace=trace, radius=radius, slope=slope)
    ks, vals = out[0], out[1]

    needed_by_d = dict()
    for d, i, j in needed: needed_by_d.setdefault(d, []).append((i, j))

    fac = 1./len(ks)
    phases = {d: np.array([np.exp(2j*np.pi*np.dot(k, d)) for k in ks])
            for d in ds}
    def assemble(vals):
        dm = {d: np.zeros((norb, norb), dtype=np.complex128) for d in ds}
        for d in ds:
            for (i, j) in needed_by_d.get(d, []):
                col = vals[:, pair_index[(min(i, j), max(i, j))]]
                if i > j: col = col.conj() # see the pairs above
                dm[d][i, j] = fac*np.sum(phases[d]*col)
        return dm
    if slope: res = (assemble(vals[..., 0]), assemble(vals[..., 1]))
    else: res = (assemble(vals),)
    if trace: res = res + (out[2],)
    return res[0] if len(res)==1 else res


def _pair_moments():
    """The module of the block recursion the package-wide switch selects:
    numba's on the CPU, jax's on the GPU. Both have pair_values and
    trace_moments, and agree to roundoff"""
    from .. import gpu
    if gpu.get_gpu():
        from . import pairmomentsjax
        return pairmomentsjax
    from . import pairmomentsnumba
    return pairmomentsnumba


def _pair_values_of(h, radius):
    """pair_values of the block recursion the switch selects, truncated to
    radius hops (kpmtk/truncation.py) unless radius is None; h gives the
    positions of the sites the tiles are cut from"""
    from . import truncation
    backend = _pair_moments()
    radius = truncation.check_radius(radius)
    if radius is None: return backend.pair_values
    positions = h.geometry.r
    def pair_values(ms, pairs, coef, kpm_prec="double", trace=False):
        return truncation.pair_values(backend, ms, pairs, coef, positions,
                radius, kpm_prec=kpm_prec, trace=trace)
    return pair_values


def _kpm_pair_values(h, pairs, nk=DEFAULT_NK, scale=None, npol=DEFAULT_NPOL,
        ne=None, cores=None, T=0.0, kpm_prec=None, trace=False, radius=None,
        slope=False):
    """The occupied-projector entry <c^dag_i c_j> of every pair (i,j) of
    pairs, an (npairs,2) integer array with i<=j, at every k-point of the
    mesh: returns the k-points and an (nk,npairs) array. This is the part
    of the KPM density matrix that both assemblies share, the dense one
    (_dm_kpm_from_needed) and the sparse one (get_dm_kpm_sparse), so the
    two engines compute the same numbers; see _dm_kpm_from_needed for the
    method.

    trace=True also returns (scale, mus), the scale of the expansion and
    the first 2*npol Chebyshev moments of the density of states of H(k)
    averaged over the orbitals and the k-mesh, (1/N) Tr T_n(H(k)/scale),
    which is what the Fermi search inverts (see LaggedFermi). They come
    from the same recursion as the density matrix, with the diagonal pair
    of every orbital added to the pairs, which costs little when the
    interaction already reads most diagonals.

    radius, a whole number of hops or None, truncates the recursion of
    every starting orbital to the Hamiltonian restricted to the sites
    within radius hops of its tile (kpmtk/truncation.py), so that its cost
    is the size of that region rather than of the system.

    slope=True also contracts the same moments with the derivative of the
    coefficients with respect to the Fermi level (_occupation_slope, per
    unit of energy), and the values get a last axis of two: the entry and
    its derivative. The second contraction costs little against the
    recursion."""
    kpm_prec = resolve_kpm_prec(kpm_prec)
    if ne is None: ne = npol*4
    ks = [list(k) for k in h.geometry.get_kmesh(nk=nk)]
    hk_gen = sparse_hk_gen(h)
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    diagonal = pairs[:, 0] == pairs[:, 1]

    given = scale is not None # see _check_scale_covers_spectrum
    if scale is None:
        # one global scale for every k, so the occupied-energy window
        # used below means the same thing at every k-point
        scale = _estimate_kpm_scale(hk_gen, ks)
    if scale <= 0:
        raise ValueError("H(k) has zero bandwidth on the sampled k-mesh "
                "(it vanishes at every k) -- cannot set a KPM energy "
                "scale; check that this Hamiltonian actually has "
                "hopping/onsite terms in this sector")
    # 2*npol moments, the length kpmnumba's own moment routines return
    # for n=npol, which the tests and the rest of the module assume
    n_moments = 2*npol
    jack_w = jackson_kernel(np.ones(n_moments))  # depends only on n_moments
    # the entry of a pair is conj(sum_n cint[n]*mu_n) for real cint: its
    # Jackson profile weighted by the Fermi function at T and integrated,
    # in closed form (_occupation_coefficients), with the coefficients the
    # Fermi count uses (_moment_count). T=0 is the step. ne, the energy
    # grid of the former quadrature, no longer enters
    cint = jack_w*_occupation_coefficients(n_moments, 0., abs(T)/scale)
    if slope: # the entry and its derivative with respect to the Fermi level
        cint = np.stack([cint, jack_w*_occupation_slope(n_moments, 0.,
                abs(T)/scale)/scale], axis=1)

    pair_values = _pair_values_of(h, radius)
    ms = [csr_matrix(hk_gen(k))/scale for k in ks]
    norb = ms[0].shape[0]
    # the pair (i,j) holds <e_i|T_n(H(k))|e_j>: the recursion starts from
    # e_j and is read on row i, which is the element dm[i,j] (see
    # densitymatrix.py's restricted_dm for the convention)
    with _numba_threads(cores):
        if trace:
            # every diagonal pair once, so the summed diagonal moments are
            # the trace
            keys = pairs[:, 0]*norb + pairs[:, 1]
            every = np.union1d(keys,
                    np.arange(norb, dtype=np.int64)*(norb + 1))
            both = np.stack([every//norb, every % norb], axis=1)
            vals, mumax, tr = pair_values(ms, both, cint, kpm_prec=kpm_prec,
                    trace=True)
            vals = vals[:, np.searchsorted(every, keys)]
            mus = np.mean(tr, axis=0)/norb # k-average of the moments
        else:
            vals, mumax = pair_values(ms, pairs, cint, kpm_prec=kpm_prec)
    _check_scale_covers_spectrum([mumax], scale, given, kpm_prec=kpm_prec)
    _check_scale_margin(ms, scale, given)
    vals = vals.conj()
    vals[:, diagonal] = vals[:, diagonal].real # a diagonal entry is its own conjugate
    if trace: return ks, vals, (scale, mus.real)
    return ks, vals


def get_dm_kpm_sparse(h, needed, nk=DEFAULT_NK, scale=None,
        npol=DEFAULT_NPOL, ne=None, cores=None, T=0.0, kpm_prec=None,
        trace=False, radius=None):
    """Sparse counterpart of _dm_kpm_from_needed, for a large sparse
    Hamiltonian: needed is a dictionary {direction: (rows, cols)} of index
    arrays, and the density matrix comes back as {direction: csr_matrix}
    holding those entries only, so its memory is linear in their number
    rather than norb^2 per direction. The values are those of
    _dm_kpm_from_needed, from the same _kpm_pair_values, and the
    bookkeeping is done on integer arrays (one int64 key per pair) rather
    than on Python sets and dictionaries of tuples, which at 10^5 sites
    would be millions of objects. trace=True also returns the trace
    moments of H(k), see _kpm_pair_values, as (dm, trace), and radius
    truncates the recursion, see there too."""
    return _dm_kpm_sparse(h, needed, nk=nk, scale=scale, npol=npol, ne=ne,
            cores=cores, T=T, kpm_prec=kpm_prec, trace=trace, radius=radius)


def _dm_kpm_sparse(h, needed, nk=DEFAULT_NK, scale=None,
        npol=DEFAULT_NPOL, ne=None, cores=None, T=0.0, kpm_prec=None,
        trace=False, radius=None, slope=False):
    """get_dm_kpm_sparse, and with slope=True also the derivative of the
    density matrix with respect to the Fermi level from the same
    recursion, as (dm, slope) or (dm, slope, trace), see
    _dm_kpm_from_needed. The KPM mean-field loops call it to hold the
    charge of every iteration (LaggedFermi.hold)."""
    norb = h.intra.shape[0]
    ds = list(needed)
    rows = [np.asarray(needed[d][0], dtype=np.int64) for d in ds]
    cols = [np.asarray(needed[d][1], dtype=np.int64) for d in ds]
    allr, allc = np.concatenate(rows), np.concatenate(cols)
    # one key per unordered pair, i<=j, see _dm_kpm_from_needed
    keys = np.minimum(allr, allc)*norb + np.maximum(allr, allc)
    ukeys, inverse = np.unique(keys, return_inverse=True)
    pairs = np.stack([ukeys//norb, ukeys % norb], axis=1)
    out = _kpm_pair_values(h, pairs, nk=nk, scale=scale, npol=npol,
            ne=ne, cores=cores, T=T, kpm_prec=kpm_prec, trace=trace,
            radius=radius, slope=slope)
    ks, vals = out[0], out[1]
    fac = 1./len(ks)
    def assemble(vals):
        dm = dict()
        start = 0
        for d, r, c in zip(ds, rows, cols):
            idx = inverse[start:start+len(r)] ; start += len(r)
            phases = np.exp(2j*np.pi*np.array(ks) @ np.array(d, dtype=float))
            v = vals[:, idx]
            flip = r > c # the entries below the diagonal, by conjugation
            v[:, flip] = v[:, flip].conj()
            data = fac*(phases @ v)
            dm[d] = csr_matrix((data, (r, c)), shape=(norb, norb))
        return dm
    if slope: res = (assemble(vals[..., 0]), assemble(vals[..., 1]))
    else: res = (assemble(vals),)
    if trace: res = res + (out[2],)
    return res[0] if len(res)==1 else res


def get_dm_kpm(h, v, nk=DEFAULT_NK, scale=None, npol=DEFAULT_NPOL, ne=None,
               cores=None, T=0.0, kpm_prec=None, trace=False, radius=None,
               onsite_blocks=False, **kwargs):
    """KPM-based analogue of scftk.densitydensity.get_dm: return
    a dictionary {direction: matrix} with the density matrix, but computing
    only the entries that v actually requires, each one through a sparse
    Chebyshev-moment (KPM) correlator instead of full diagonalization.
    Meant for sparse/large Hamiltonians where exact diagonalization of a
    dense k-mesh becomes the bottleneck.

    For BdG/Nambu Hamiltonians (h.has_eh) the required entries are
    determined by required_elements_eh instead of required_elements (see
    its docstring) -- both are then handed to the same per-k Bloch-KPM
    engine, _dm_kpm_from_needed. kpm_prec is the precision of its
    Chebyshev recursion, see resolve_kpm_prec. trace=True also returns the
    trace moments of H(k), see _kpm_pair_values, as (dm, trace), and radius
    truncates the recursion, see there too. onsite_blocks=True adds the
    onsite spin block of every orbital (scftk.mfconstrains.
    onsite_spin_entries), which the projection of the density matrix of
    no_net_moment reads."""
    return _dm_kpm(h, v, nk=nk, scale=scale, npol=npol, ne=ne, cores=cores,
            T=T, kpm_prec=kpm_prec, trace=trace, radius=radius,
            onsite_blocks=onsite_blocks)


def _dm_kpm(h, v, nk=DEFAULT_NK, scale=None, npol=DEFAULT_NPOL, ne=None,
            cores=None, T=0.0, kpm_prec=None, trace=False, radius=None,
            onsite_blocks=False, slope=False):
    """get_dm_kpm, and with slope=True also the derivative of the density
    matrix with respect to the Fermi level from the same recursion, as
    (dm, slope) or (dm, slope, trace), see _dm_kpm_from_needed. The KPM
    mean-field loops call it to hold the charge of every iteration
    (LaggedFermi.hold)."""
    ds = [(0, 0, 0)] + [d for d in v if d != (0, 0, 0)]
    has_eh = getattr(h, "has_eh", False)
    if has_eh:
        needed = required_elements_eh(v)
    else:
        needed = required_elements(v)
    if onsite_blocks:
        from ..scftk.mfconstrains import onsite_spin_entries
        rows, cols = onsite_spin_entries(h.intra.shape[0], has_eh=has_eh)
        needed = set(needed) | {((0, 0, 0), int(i), int(j))
                for (i, j) in zip(rows, cols)}
    out = _dm_kpm_from_needed(h, needed, nk=nk, scale=scale, npol=npol,
            ne=ne, cores=cores, T=T, kpm_prec=kpm_prec, trace=trace,
            radius=radius, slope=slope)
    dms = out[:2] if slope else ((out[0],) if trace else (out,))
    # every direction v has a key for must be present in the output, even
    # if it happened to contribute no required entries of its own
    for dm in dms:
        for d in ds:
            if d not in dm:
                dm[d] = np.zeros((h.intra.shape[0], h.intra.shape[0]),
                                  dtype=np.complex128)
    return out


def _kpm_trace(h, nk, scale, npol, cores, kpm_prec=None, radius=None):
    """The scale of the expansion and the first 2*npol Chebyshev moments of
    the density of states of H(k), averaged over the orbitals and the
    k-mesh, (1/N) Tr T_n(H(k)/scale): the trace is exact, one recursion
    started on every orbital, not a stochastic estimate. The moments are
    linear in the density of states, so their k-average is the moments of
    the k-averaged density of states.

    The trace comes from the block recursion of the density matrix
    (pairmomentsnumba on the CPU, pairmomentsjax on the GPU) with every
    orbital as a starting column and doubling, every k-point in one call.
    kpm_prec is its precision, see resolve_kpm_prec, and radius truncates
    it, see _kpm_pair_values."""
    ks = [list(k) for k in h.geometry.get_kmesh(nk=nk)]
    hk_gen = sparse_hk_gen(h)
    given = scale is not None # see _check_scale_covers_spectrum
    if scale is None:
        scale = _estimate_kpm_scale(hk_gen, ks)
    if scale <= 0:
        raise ValueError("H(k) has zero bandwidth on the sampled k-mesh "
                "(it vanishes at every k) -- cannot set a KPM energy "
                "scale; check that this Hamiltonian actually has "
                "hopping/onsite terms in this sector")
    kpm_prec = resolve_kpm_prec(kpm_prec)
    ms = [csr_matrix(hk_gen(k))/scale for k in ks]
    N = ms[0].shape[0]
    pairs = np.stack([np.arange(N), np.arange(N)], axis=1)
    with _numba_threads(cores):
        _, mumax, tr = _pair_values_of(h, radius)(ms, pairs,
                np.zeros(2*npol), kpm_prec=kpm_prec, trace=True)
    musk = tr/N
    _check_scale_covers_spectrum([mumax], scale, given, kpm_prec=kpm_prec)
    _check_scale_margin(ms, scale, given)
    return scale, np.mean(musk, axis=0).real # k-average of the moments


def get_fermi4filling_kpm(h, filling, nk=DEFAULT_NK, scale=None,
        npol=DEFAULT_NPOL, ne=None, cores=None, T=0., kpm_prec=None,
        radius=None):
    """KPM analogue of spectrum.get_fermi4filling: find the Fermi energy
    for a given filling without ever diagonalizing anything, so the KPM
    SCF (scftk/densitydensity_kpm.py) stays fully
    diagonalization-free end to end -- otherwise it would still need
    spectrum.get_fermi4filling's own per-k diagonalization just to locate
    the Fermi level, even though the density matrix itself is computed via
    KPM.

    Inverts the count of the k-averaged trace moments at the filling, at
    the temperature T, with the coefficients of the density matrix
    (_moment_count), and then refines the level on the expansion of the
    shifted Hamiltonian H - mu, the one a density matrix at this Fermi
    level is computed from, so that this density matrix holds the
    filling, a fractional number of states included. Each refinement step
    costs one more trace, three to five in a metal and one to three in an
    insulator. radius truncates the recursion of the trace, see
    _kpm_pair_values.

    For BdG/Nambu Hamiltonians (h.has_eh), mirrors spectrum.
    get_fermi4filling's own workaround (an approximation, per that
    function's comment): the Fermi energy is estimated from the
    electron-only spectrum, obtained here by projecting out the Nambu
    doubling via h.remove_nambu() before proceeding -- not by locating a
    zero-energy quasiparticle level, since there generally isn't a well
    defined "filling" of a superconductor's own BdG spectrum. That level
    is not refined: the density matrix expands the Nambu Hamiltonian,
    not the shifted electron-only one, so a refinement would cost traces
    and hold no charge."""
    kw = dict(kpm_prec=kpm_prec, radius=radius)
    if h.has_eh:
        h0 = h.copy()
        h0.remove_nambu()
        s, mus = _kpm_trace(h0, nk, scale, npol, cores, **kw)
        return _moment_count(s, mus, T=T)[1](filling)
    s, mus = _kpm_trace(h, nk, scale, npol, cores, **kw)
    mu = _moment_count(s, mus, T=T)[1](filling)
    # A density matrix at this level is that of the shifted H - mu, whose
    # expansion (with its own scale) resolves a different count: on a
    # 66-site flake at npol=400 its charge was 0.2 to 0.5 electrons off.
    # Move mu by the Fermi level of the shifted expansion until that
    # expansion holds the filling at zero energy. Each step reduces the
    # error by two orders of magnitude or more; a step that does not has
    # reached the floor of the expansion (single precision), and the best
    # level is kept. mu stays in the window of the first expansion, which
    # holds the spectrum: at a filling of 0 or 1, or within the Jackson
    # tail of a band edge, a step out of it grows the scale of the shifted
    # H, and so its broadening and its tail, and mu walked away from the
    # band step after step (to -+1586 on a chain at filling 0 or 1)
    edge = _WINDOW*s
    best, err0 = mu, np.inf
    for i in range(_FERMI_REFINE_STEPS):
        hs = h.copy()
        hs.shift_fermi(-mu)
        s, mus = _kpm_trace(hs, nk, scale, npol, cores, **kw)
        count, fermi = _moment_count(s, mus, T=T)
        err = abs(count(0.) - filling)
        if err > 0.1*err0: break # no longer converging: keep the best
        best, err0 = mu, err
        if err <= _FERMI_REFINE_TOL: break
        mu = min(max(mu + fermi(filling), -edge), edge)
        if mu == best: break # held at the edge of the window
    return best


# The refinement of get_fermi4filling_kpm stops when the filling error per
# state of the shifted expansion is below _FERMI_REFINE_TOL, or when a
# step reduces it by less than a factor 10
_FERMI_REFINE_TOL = 1e-9
_FERMI_REFINE_STEPS = 8


class LaggedFermi:
    """The Fermi level of a KPM mean-field loop at a fixed filling, taken
    from the recursion of the previous iteration instead of a search of
    its own. The trace that the Fermi search inverts, Tr T_n(H), is the
    sum of the diagonal moments, which the density-matrix recursion
    computes anyway once every orbital is a starting column, so on the CPU
    the Fermi level costs nothing beyond the diagonals the interaction
    does not read. Its price is a lag of one iteration: the Fermi level
    of the density matrix of iteration n is that of the Hamiltonian of
    iteration n-1, so the iterates are not at the requested filling
    until the mean field stops moving. The loop then reads the filling
    error of every density matrix from the same trace, and holds the
    charge error, the filling error times the number of states, to the
    convergence tolerance together with the change in the mean field.
    At convergence the Hamiltonian no longer changes, and the Fermi level
    is the exact one.

    The first Hamiltonian, which has no previous iteration, gets an exact
    search (get_fermi4filling_kpm), and so does every Hamiltonian with
    Nambu: its Fermi level is that of the electron-only Hamiltonian, which
    is a different matrix from the one the recursion runs on.

    The Fermi level a converged loop ends at is the one whose filling, read
    from the trace of the expansion of the shifted Hamiltonian, is the
    requested one to the tolerance. An exact search refines its level on
    the same shifted expansion, so the two agree: on a 16-site Hubbard
    island at npol=150 to 1.2e-7 in the Fermi level and 1.2e-6 in the mean
    field. Before that refinement the search read the unshifted
    expansion, whose scale is different, and they differed by 8e-4 and
    1.3e-2.

    The lag is undone to first order inside the iteration: the same
    recursion gives the derivative of the density matrix with respect to
    the Fermi level, and hold moves the density matrix and h to the level
    that holds the filling, see there.

    Use: shift(h) before the density matrix of h, which also sets h.fermi,
    then update(h, trace) with the trace moments of that same shifted h
    (get_dm_kpm and get_dm_kpm_sparse with trace=True), then optionally
    hold(h, dm, slope), and wants_trace(h) says whether update needs them.
    error is the filling error of the last density matrix, the occupied
    fraction at the Fermi level it was computed at minus the requested
    filling."""
    def __init__(self, filling, nk=DEFAULT_NK, scale=None, npol=DEFAULT_NPOL,
            ne=None, cores=None, T=0., kpm_prec=None, radius=None):
        self.filling = filling
        self.kw = dict(nk=nk, scale=scale, npol=npol, ne=ne, cores=cores,
                T=T, kpm_prec=kpm_prec, radius=radius)
        self.ne = npol*4 if ne is None else ne
        self.T = T
        self.mu = None # the Fermi level the next Hamiltonian is shifted by
        self.error = 0.
        self.count = None # the filling read from the last trace, if any
        self.trace = None # the (scale, moments) of the last expansion
        self.offset = 0. # the zero of the last h in that expansion

    def wants_trace(self, h):
        return not h.has_eh

    def shift(self, h):
        """Shift h by the Fermi level, searching for it when there is no
        previous iteration to take it from"""
        if self.mu is None or h.has_eh:
            self.mu = get_fermi4filling_kpm(h, self.filling, **self.kw)
        h.fermi = self.mu
        h.shift_fermi(-self.mu)
        return h

    def update(self, h, trace):
        """trace, the (scale, moments) of the shifted h of this iteration:
        records its filling error, and moves the Fermi level of the next
        iteration to the Fermi level of h"""
        self.offset = 0. # see hold
        if not self.wants_trace(h):
            self.error, self.count, self.trace = 0., None, None
            return
        scale, mus = trace
        self.trace = trace # the expansion of the last density matrix
        # the coefficients of the density matrix itself, so error is the
        # filling error of the trace of the density matrix
        count, fermi = _moment_count(scale, mus, T=self.T)
        self.count = count(0.) # the filling of this density matrix
        self.error = abs(self.count - self.filling)
        self.mu = self.mu + fermi(self.filling)

    def move(self, h):
        """Shift h, in place, from the Fermi level of its last density
        matrix to the one its expansion found for the filling, the level
        of the next iteration, and return it"""
        h.shift_fermi(-(self.mu - h.fermi))
        h.fermi = self.mu
        return h

    def hold(self, h, dm, slope):
        """The density matrix dm of the shifted h of this iteration, moved
        to the Fermi level that holds the filling, to first order: dm +
        delta*slope, with slope its derivative with respect to the Fermi
        level from the same recursion (get_dm_kpm and get_dm_kpm_sparse
        with slope=True) and delta from the slope of the count at zero
        energy. h, in place, and h.fermi move by delta with it, so that h
        is the Hamiltonian of the returned density matrix, and count and
        error are those of that density matrix. offset is delta, the zero
        of h in the expansion of trace.

        Without it the Fermi level of a density matrix is the one of the
        previous Hamiltonian. A charge error then moves the Hartree
        potential, and a level degenerate at the Fermi energy can cross
        that old Fermi level, so the count jumps by the level. With a
        narrow kernel this cycled: on a 66-state flake with a fourfold
        level at the Fermi energy, at npol=800 and mix=0.2, the density
        matrix held 14.04 electrons for 16.5 after 1000 iterations, where
        the loop with this step converges in 8. delta is kept within one
        kernel width, pi scale/(2 npol), where the first order holds; a
        Fermi level in a gap has no slope and is left as it is. When the
        charge still misses, h moved by more than the kernel width, and
        the loop takes one more recursion at the Fermi level of its
        expansion (move)"""
        scale, mus = self.trace
        dn = _moment_slope(scale, mus, T=self.T) # states per energy
        if not dn > 0.: return dm
        w = np.pi*scale/len(mus) # the kernel width
        delta = float(np.clip((self.filling - self.count)/dn, -w, w))
        if delta == 0.: return dm
        h.shift_fermi(-delta)
        h.fermi = h.fermi + delta
        self.offset = delta
        self.count = self.count + delta*dn
        self.error = abs(self.count - self.filling)
        return {d: dm[d] + delta*slope[d] for d in dm}


def get_total_energy_kpm(h, fermi=0.0, nk=DEFAULT_NK, scale=None,
        npol=DEFAULT_NPOL, ne=None, cores=None, kpm_prec=None, radius=None):
    """The band energy of the KPM density matrix of h at the Fermi level
    fermi, Tr(H rho) per unit cell and averaged over the k-mesh, without a
    diagonalization: the KPM counterpart of the sum of the occupied
    eigenvalues of spectrum.total_energy, extensive (summed over the
    orbitals). The dense KPM route of VJinteraction (scftk/spinspin.py)
    takes its final energy from it.

    rho is the Jackson-damped step of the density matrix and of the Fermi
    count, sum_n g_n c_n T_n(H/scale) with the c_n of
    _occupation_coefficients at fermi/scale, so the energy needs only the
    trace moments mu_n = (1/N) Tr T_n(H/scale) that the Fermi search
    already uses: since x T_n = (T_{n+1} + T_{|n-1|})/2,

        E = N scale sum_n g_n c_n (mu_{n+1} + mu_{|n-1|})/2

    which takes one moment beyond the 2*npol of the density matrix. This
    is the energy of get_band_energy_kpm at T=0, which contracts the
    density matrix with the hoppings instead, to rounding, and the energy,
    the density matrix and the count are one expansion. A level at the
    Fermi energy that the kernel fills in part then adds its occupation
    times its energy, so in a Hamiltonian shifted to its Fermi level it
    adds nothing. It is the energy of the occupations that the kernel
    smears, so it lies above the sum of the occupied levels: by 5.3e-3,
    5.6e-4 and 6.7e-5 at npol=200, 400 and 800 in a mean-field state of a
    66-state honeycomb flake with a gap of 0.22 and an energy of -25.45
    (the energy of get_band_energy_kpm there). With a
    truncated recursion (radius) the two routes are no longer one
    expansion and differ by the truncation. On an open 400-site chain at
    half filling (spinless, nk=1, fermi=0, npol=100, radius=8) they
    differ by 0.22 without a potential, a metal, with this one 2.6e-3
    from its untruncated value, and by 8.7e-4 with a potential of 0.8
    that alternates from site to site, with this one 6.6e-5 from it.

    Before, this integrated E times the density of states rebuilt on an
    energy grid, with a sharp cut at the Fermi level and a
    renormalization by the integral over the grid. The cut split the
    broadened peak of a level at the Fermi energy and kept the half below
    it, an error of about minus the kernel width over sqrt(2 pi) per state
    of that level, falling only as 1/npol: -7.9e-3 on an open 6-site chain
    with a half-filled level at npol=200, against 2.4e-6 now. ne, the
    number of points of that grid, no longer enters.

    A Nambu Hamiltonian is refused: its energy is not the trace over the
    negative levels alone (see get_band_energy_kpm, which takes it)."""
    if h.has_eh:
        raise NotImplementedError("get_total_energy_kpm takes a "
                "Hamiltonian without Nambu, since it reads the energy from "
                "the trace moments alone; get_band_energy_kpm gives the "
                "band energy of a Nambu Hamiltonian")
    norb = h.intra.shape[0]
    n_moments = 2*npol # those of the density matrix, see _kpm_pair_values
    # the moments 0 to 2*npol: the recursion gives them in pairs, and a
    # moment does not depend on how many follow it
    scale, mus = _kpm_trace(h, nk, scale, npol + 1, cores,
            kpm_prec=kpm_prec, radius=radius)
    cint = jackson_kernel(np.ones(n_moments))*_occupation_coefficients(
            n_moments, fermi/scale, 0.)
    n = np.arange(n_moments)
    xmus = (mus[n + 1] + mus[np.abs(n - 1)])/2. # the moments of x T_n
    return norb*scale*np.sum(cint*xmus)


def get_band_energy_kpm(h, nk=DEFAULT_NK, scale=None, npol=DEFAULT_NPOL,
        ne=None, cores=None, T=0.0, kpm_prec=None, radius=None):
    """The band energy Tr(H rho) per unit cell, from the KPM density matrix
    on the entries of H only, sum_d sum_ij H_d[i,j] dm[d][i,j], so that it
    costs memory linear in the number of hoppings: the total-energy term
    that h.get_total_energy gets by diagonalizing. For a Nambu Hamiltonian
    it is (sum_{E<0} E + Tr h_e)/2, as spectrum.total_energy explains, with
    Tr h_e averaged over the same k-mesh. It is the energy of the
    occupation the KPM density matrix describes, the Fermi function at T
    resolved with npol moments, and so it differs from the sum of the
    occupied eigenvalues by the KPM truncation, the error of the density
    matrix itself, and by the thermal smearing at a finite T."""
    from scipy.sparse import coo_matrix
    hd = {tuple(int(x) for x in d): csr_matrix(m) for (d, m) in h.get_dict().items()}
    needed = dict()
    for d, m in hd.items():
        c = coo_matrix(m)
        needed[d] = (c.row.astype(np.int64), c.col.astype(np.int64))
    dm = get_dm_kpm_sparse(h, needed, nk=nk, scale=scale, npol=npol, ne=ne,
            cores=cores, T=T, kpm_prec=kpm_prec, radius=radius)
    e = sum(m.multiply(dm[d]).sum() for (d, m) in hd.items())
    if h.has_eh:
        from ..superconductivity import get_eh_sector
        ks = np.array(h.geometry.get_kmesh(nk=nk))
        tr = 0.
        for d, m in hd.items(): # Tr h_e(k), averaged over the k-mesh
            phase = np.mean(np.exp(2j*np.pi*ks @ np.array(d, dtype=float)))
            tr += get_eh_sector(m, i=0, j=0).diagonal().sum()*phase
        e = (e + tr)/2.
    return np.real(e)
