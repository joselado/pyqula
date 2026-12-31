import warnings
from functools import lru_cache

import numpy as np
from numba import jit, prange
from scipy.integrate import quad

from .. import algebra
from ..algebra import dagger
from ..transporttk.smatrix import enlarge_hlist
# sets numba.config.THREADING_LAYER = 'workqueue' (fork-safe) before any
# parallel=True numba function in this module gets compiled/run -- must be
# imported ahead of _assemble_chain_batch_jit/_rgf_chain_batch_jit below
# (see greentk/rg.py, same pattern).
from .. import parallel
from .floquet import anomalous_part, biased_bond, floquet_hamiltonian
from .quadrature import adaptive_quad_batch

# Floquet-Keldysh DC current between two (possibly superconducting) leads,
# following San-Jose, Cayao, Prada, Aguado, New J. Phys. 15, 075019 (2013)
# (arXiv:1301.4408), Appendix A. See also src/pyqula/keldysh.py.
#
# Junctions with an explicit central region (a single dense central site or
# several block-diagonal ones) are supported, via the general dense Floquet
# inversion in _dense_floquet_integrand. That case was rejected outright for
# a while, after testing reported a "confirmed, reproducible 2-8% systematic
# error, growing at low transparency" against a static-bias Landauer
# reference whenever the central region was not structurally identical to a
# lead. It does not reproduce: rebuilt from the paper's Appendix A and
# re-measured against the same reference, a junction with a detuned central
# site agrees to within an O(ht.delta) artifact that converges away linearly
# with the broadening (9.4e-2 -> 9.5e-3 -> 9.5e-4 relative as ht.delta goes
# 1e-3 -> 1e-4 -> 1e-5, at transparency 0.1, converged in nmax and in both
# sides' quadrature; most of it was the empty bath of the comment
# _sink_lesser below, then the bath on the central blocks, a third
# terminal: with the bath on the two lead cells only, against the static
# reference at delta=1e-8, it is 1.9e-3 -> 1.9e-4). The reported
# signature is reproduced -- exactly, and only -- by detuning the central
# site as `hc.intra + eps*identity` instead of `eps*tauz`: that is not
# particle-hole symmetric, so it is not a BdG Hamiltonian, and the
# BTK/scattering-matrix reference formula it was being compared against
# does not apply to it (3.6% at transparency 1.0, 9.6% at
# 0.6, 31% at 0.3, 98% at 0.1 -- the "few percent growing at low
# transparency" shape). Detuning it correctly, with tauz or with pyqula's
# own Hamiltonian.shift_fermi, agrees. See tests/keldysh/
# test_normal_junction_gauge_invariance.py.
#
# For the common two-block case (no explicit central region), rather than
# assembling the dense (block x sideband)-space Floquet
# Hamiltonian (see floquet.py:floquet_hamiltonian, which the central-region
# path above does use, and which tests/keldysh/
# test_floquet_hamiltonian_assembly.py checks directly) and inverting it
# whole (O((2*ns)^3)), this module
# exploits its structure directly: with no explicit central region there is
# exactly one spatial bond (the AC-carrying weak link), so block 0's
# sideband n only couples to block 1's sidebands n+1 and n-1 (never to
# another block-0 site or a same-sideband block-1 site). Following that
# coupling path visits every sideband exactly once, alternating which
# block owns it -- so the whole (block, sideband) lattice splits into
# exactly two independent 1D chains of `ns` sites each (verified: zero
# cross-coupling between the two chains). Each chain is then solved with a
# standard O(ns) recursive Green's function sweep (_rgf_chain) instead of
# an O(ns^3) dense inversion. Both the chain decomposition and the RGF
# sweep were validated against the dense construction to machine precision
# before being wired in here (see the PR/commit description).
#
# _sink_lesser: the broadening of the Floquet sites. Every site of the
# Floquet problem, a block at a sideband of energy e, carries (e+i*delta)
# in its inverse Green's function, on top of the self-energies of the
# leads. That i*delta is a retarded self-energy -i*delta, a bath coupled
# to the site. Until 30 November 2026 it had no lesser part, so it was a
# bath with no particles in it: occupied states leaked into it and the
# current read at the left lead took that leak, at O(delta) per occupied
# sideband. An insulating junction biased in its gap carried a current
# of order delta against the bias, -1.1e-4 at V=+0.3 and delta=1e-4, and
# the current of a normal junction changed with nmax although only one
# sideband pair has different occupations. Now the bath has the lesser
# part 2i*delta*f(e) of an equilibrium bath at the energy of the site, in
# the gauge where the leads are at zero chemical potential: the
# retarded Green's function does not change, the insulator carries
# O(delta^2) with the sign of the bias, and a normal junction no longer
# depends on nmax. See future_development/bug_audit_11.md.
#
# The bath belongs on the two lead cells only. On a central block, which
# sits at the potential of the left lead, it is a third terminal at that
# potential, whose error grows as delta/c with the coupling c of the
# contacts: a dot at c=0.02 read at the biased bond was off by +4.9e-2 at
# delta=1e-3 with the bath on every block, and by -1.0e-3 with the bath on
# the lead cells only. So the dense inversion puts no broadening at all on
# the central blocks, neither i*delta nor its lesser part, as the S-matrix
# path of a LocalProbe does. Only a regulator i*_CENTRAL_REGULATOR stays
# there, with no lesser part, so that a central state coupled to nothing
# is not singular where a quasienergy lands on its level: its retarded
# Green's function is then 1/(i*1e-12), and it carries no current, since
# no lesser self-energy reaches it. On a state coupled to the leads it is
# an empty bath of rate 1e-12, and it moves the current by about 1e-12
# over the width the leads give the state. The current is read at
# the biased bond (the comment at the top of floquet.py).
_CENTRAL_REGULATOR = 1e-12 # in units of the smaller hopping of the leads


def _fermi_scalar(e, temperature=0.):
    """Scalar Fermi-Dirac occupation, equivalent to
    transporttk.fermidirac.fermidirac(np.array([e]),temp=temperature)[0]
    but without that function's array-wrap/extract overhead -- this
    module's hot loop (_floquet_green_functions) calls it once per
    (block,sideband) site, tens of thousands of times per dc_current
    call, where that overhead was measured to matter (~0.2s of a 3.4s
    call, see _rgf_chain_jit's docstring for the profiling context)."""
    if temperature == 0.:
        if e < 0.: return 1.0
        if e > 0.: return 0.0
        return 0.5
    x = e/temperature
    # Saturate rather than letting np.exp overflow to inf: the answer is the
    # same (1/(1+inf) is already 0.0) but a temperature far below every
    # energy scale in the problem -- a legitimate thing to ask for, e.g. to
    # check that the finite-temperature path reduces to the T=0 one -- would
    # otherwise spray RuntimeWarnings.
    if x > 700.: return 0.0
    if x < -700.: return 1.0
    return 1.0/(1.0+np.exp(x))


def lesser_from_retarded(sigma_r, energy, temperature=0.):
    """Sigma^<(energy) = i*f(energy)*A(energy) = -f(energy)*[Sigma^r-Sigma^r^dagger],
    with f the Fermi function (equilibrium leads, chemical potential 0)."""
    f = _fermi_scalar(energy, temperature)
    return -f*(sigma_r - dagger(sigma_r))


def _is_localprobe(ht):
    from ..transporttk.localprobe import LocalProbe
    return isinstance(ht, LocalProbe)


def _check_supported(ht):
    if getattr(ht, "dimensionality", 1) != 1:
        raise NotImplementedError(
            "keldysh.dc_current only supports 1D leads")
    if not ht.has_eh:
        raise NotImplementedError(
            "keldysh.dc_current needs a junction in the Nambu basis, and the "
            "embedded sample of this probe is not; build the embedding from "
            "a Hamiltonian with h.setup_nambu_spinor()")


def _nambu_matrix(m, has_spin):
    """The matrix m, square or not, in the Nambu basis with no pairing, as
    superconductivity.turn_nambu writes a Hamiltonian: on every site the
    two electron components and then the two hole ones, with
    -sigma_y m^* sigma_y between the holes. A spinless matrix is first
    copied on the two spins."""
    from ..superconductivity import time_reversal_dense
    m = np.array(algebra.todense(m), dtype=np.complex128)
    if not has_spin: m = np.kron(m, np.identity(2))
    out = np.zeros((2*m.shape[0], 2*m.shape[1]), dtype=np.complex128)
    er, ec = [np.arange(2*n)[np.arange(2*n)%4 < 2] for n in m.shape]
    out[np.ix_(er, ec)] = m
    out[np.ix_(er+2, ec+2)] = -time_reversal_dense(m)
    return out


def _nambu_junction(ht):
    """A junction in the Nambu basis: ht itself if it is in it, otherwise a
    copy of the normal junction ht with every matrix in that basis. A
    spinless junction becomes two copies of itself, one per spin, which
    _charge_operator divides out."""
    if ht.has_eh: return ht
    from copy import copy
    out = copy(ht)
    if _is_localprobe(ht):
        # the Green's function of an embedded sample is a function set on
        # its Hamiltonian, which does not follow it into the Nambu basis
        if "get_gf" in vars(ht.H): return ht # refused by _check_supported
        has_spin = ht.H.has_spin
        out.H, out.lead = ht.H.copy(), ht.lead.copy()
        for h in (out.H, out.lead): h.turn_nambu()
        out.H, out.lead = out.H.get_dense(), out.lead.get_dense()
        if ht.H.is_multicell is False: out.H = out.H.get_no_multicell()
        out.normalize_lead()
        out.get_eh_sector = out.lead.get_eh_sector
        out.gf, out._selfenergy_cache = None, {}
    else:
        has_spin = ht.Hr.has_spin
        f = lambda m: _nambu_matrix(m, has_spin)
        for name in ("left_intra", "left_inter", "left_coupling",
                     "right_intra", "right_inter", "right_coupling"):
            setattr(out, name, f(getattr(ht, name)))
        if ht.block_diagonal: # a list of lists of blocks
            out.central_intra = [[None if m is None else f(m) for m in row]
                                  for row in ht.central_intra]
        else: out.central_intra = f(ht.central_intra)
        out.Hl, out.Hr = ht.Hl.copy(), ht.Hr.copy()
        for h in (out.Hl, out.Hr): h.turn_nambu()
        out.get_eh_sector = out.Hr.get_eh_sector
    out.has_eh = True
    out.spin_copies = 1 if has_spin else 2
    return out


def _prepare_system_localprobe(lp):
    """Build the 2-block (probe, sample-site) chain and the electron/hole
    projectors for a LocalProbe, mirroring `_prepare_system` below: block 0
    is the probe's unit cell (`lp.lead`), block 1 is the single bulk site
    being probed (`lp.i` of `lp.H`), and the AC-carrying bond is the
    probe-sample tunneling link scaled by the transparency `lp.T` -- the
    same raw Hamiltonian block structure `localprobe.get_central_gmatrix`
    dresses with self-energies for the smatrix method. Unlike the smatrix
    path, the Floquet sites of both blocks carry the i*delta of every
    Floquet site, with its lesser part (the comment _sink_lesser at the
    top of this module), on top of the probe lead's delta and the
    sample's bulk_delta in the selfenergies."""
    from ..htk.extract import local_hamiltonian
    from ..transporttk.localprobe import get_intra
    oi = algebra.todense(local_hamiltonian(lp.H, get_intra(lp.H), i=lp.i))
    h01 = algebra.todense(lp.lead.inter)*lp.T  # probe -> sample-site bond
    # the pairing on this bond is the one of the probe, the source side
    hlist = [[algebra.todense(lp.lead.intra), h01],
             [dagger(h01), oi]]
    proje = algebra.todense(local_hamiltonian(
        lp.H, lp.H.get_operator("electron").get_matrix(), i=lp.i))
    projh = algebra.todense(local_hamiltonian(
        lp.H, lp.H.get_operator("hole").get_matrix(), i=lp.i))
    dim = hlist[0][0].shape[0]
    if proje.shape[0] != dim:
        raise ValueError("dimension mismatch between the probe lead and "
                          "the local sample site")
    return hlist, proje, projh, dim, None


def _dense_hlist(ht):
    """`enlarge_hlist`'s block chain for the one case it cannot build: a
    heterostructure carrying a single explicit central Hamiltonian, which
    pyqula always represents with a DENSE `central_intra` matrix rather than
    a block list (`create_leads_and_central` forces `block_diagonal=False`
    for exactly one central site). Block ordering and the placement of each
    coupling (which side stores the dagger) mirror `enlarge_hlist`'s own
    `nc>0` branch exactly -- that is the convention the validated
    scattering-matrix path uses, and `floquet.floquet_hamiltonian` reads the
    lower-triangular entry `hlist[i+1][i]` of each bond.

    The version of this function that existed before the central-region
    restriction landed stored the RIGHT bond the other way round
    (`hlist[2][1] = right_coupling` rather than its dagger). That is
    invisible for a single-orbital lead, whose coupling is real and
    diagonal, hence Hermitian -- which is why no test caught it -- but on a
    lead with a non-Hermitian coupling (a two-site unit cell, or spin-orbit
    coupling) it builds a different Hamiltonian: measured at 97.7% wrong
    against the static-bias reference on a two-orbital chain where this
    convention agrees to 2.2e-3. See tests/keldysh/
    test_normal_junction_gauge_invariance.py::
    test_central_region_with_non_hermitian_lead_coupling."""
    return [
        [ht.left_intra, dagger(ht.left_coupling)*ht.scale_lc, None],
        [ht.left_coupling*ht.scale_lc, ht.central_intra,
         ht.right_coupling*ht.scale_rc],
        [None, dagger(ht.right_coupling)*ht.scale_rc, ht.right_intra],
    ]


def _target_pairing(ht, hlist):
    """The part of the biased bond that is pairing of the condensate of the
    right side, None when there is none (see floquet.biased_bond).

    A pairing on the bond belongs to a condensate, and it has the phase of
    that condensate. The right side is the right lead, the left side is all
    the rest, since the central region is at the potential of the left lead.
    With a condensate on one side only, all the pairing of the bond is
    its own. With one on each side, each lead puts there the pairing of its
    coupling, the two-block bond being the average of the two of them. With
    none, a coupling set by hand can still have pairing, and then its
    potential is not defined."""
    dense = lambda ms: [np.asarray(algebra.todense(m)) for m in ms
                        if m is not None]
    hoppings = lambda h: dense(h.get_multihopping().get_dict().values())
    nb = len(hlist)
    left = hoppings(ht.Hl) + dense([ht.left_intra])
    right = hoppings(ht.Hr) + dense([ht.right_intra])
    center = dense([hlist[i][j] for i in range(1, nb-1)
                    for j in range(1, nb-1)])
    cl, cr = dense([ht.left_coupling, ht.right_coupling])
    # one floor for all the matrices, so that a coupling taken from a lead
    # has pairing only if the lead has it
    floor = 1e-10*max(np.max(np.abs(m)) for m in left+right+center+[cl, cr])
    paired = lambda ms: any(np.max(np.abs(anomalous_part(m)))>floor
                            for m in ms)
    if not paired([cl, cr]): return None
    on_left, on_right = paired(left+center), paired(right)
    if not on_left and not on_right:
        raise ValueError("the coupling of the junction has pairing, but no "
            "lead and no central region has it, so the potential of its "
            "condensate is not defined; give a lead or a central region "
            "with pairing")
    if nb>2 and not on_left and paired([cl]):
        raise NotImplementedError("the coupling of the left lead has pairing "
            "and only the right lead is superconducting; the phase of that "
            "pairing is implemented only on the bond of the right lead")
    if not on_right: return None
    if not on_left: return anomalous_part(hlist[-1][-2])
    scale = ht.scale_rc if nb>2 else ht.scale_rc*ht.scale_lc/2.
    return anomalous_part(dagger(cr))*scale


def _prepare_system(ht):
    """Build the tuple (hlist, proje, projh, dim, target_pairing): the block
    chain (one extra unit cell of each lead, plus any
    explicit central sites in between), the electron/hole projectors for
    the right lead, whose unit cell is the target of the AC-carrying bond,
    the size of the two lead cells, and the pairing of the right side on that
    bond (_target_pairing).

    Two blocks (no explicit central region) is the common case and the one
    the fast RGF chain decomposition below applies to; three or more blocks
    (an explicit central region) are solved by the general dense Floquet
    inversion instead, see `_dense_floquet_integrand`."""
    _check_supported(ht)
    if _is_localprobe(ht):
        return _prepare_system_localprobe(ht)
    hlist = (enlarge_hlist(ht).central_intra if ht.block_diagonal
             else _dense_hlist(ht))
    proje = algebra.todense(ht.Hr.get_operator("electron").get_matrix())
    projh = algebra.todense(ht.Hr.get_operator("hole").get_matrix())
    dim = algebra.todense(hlist[0][0]).shape[0]
    if proje.shape[0] != dim:
        raise ValueError("dimension mismatch between the lead Hamiltonian "
                          "and the heterostructure's unit cell")
    return hlist, proje, projh, dim, _target_pairing(ht, hlist)


def _prefetch_selfenergies_batch(ht, es, lead, delta, cache, keys):
    """Batch-compute every not-yet-cached selfenergy of one lead across a
    whole set of sideband energies at once (see transporttk/selfenergy.py:
    get_selfenergy_batch and greentk/rg.py:green_renormalization_jit_batch)
    instead of one sideband at a time: for a fixed quasienergy, the
    `2*nmax+1` sidebands only differ in energy for the same fixed lead, so
    they are embarrassingly parallel and are run over a numba `prange`
    loop across threads. `keys[i]` is the caller's precomputed `(lead,
    energy)` cache key for `es[i]` -- passed in rather than
    recomputed here since the caller (_batch_lead_selfenergy) needs the same
    keys again afterward to gather results.

    `get_selfenergy_batch` already returns one dense (n,dim,dim) array, so
    the misses are stored by indexing straight into it rather than passing
    each (dim,dim) slice through `algebra.todense`: that per-element call
    (a scipy `issparse` check behind an `abc.__instancecheck__`, then
    `np.array`) was profiled at ~1.2s of a 7.7s dc_current call over
    ~105000 already-dense matrices -- pure dispatch, no work."""
    if not hasattr(ht, "get_selfenergy_batch"):
        return  # no batched solve: fall back to per-energy ones in the caller
    miss = [i for i, k in enumerate(keys) if k not in cache]
    if not miss: return
    me = es[miss]
    outs = np.asarray(ht.get_selfenergy_batch(me, lead=lead, delta=delta,
                                              pristine=True))
    for j, i in enumerate(miss):
        cache[keys[i]] = outs[j]


def _is_grounded(ht, lead):
    """Whether the last cell of `lead` sits at zero energy at every
    sideband, together with its selfenergy. This is so for the normal tip
    of a LocalProbe, the lead 0 of a probe with `frozen_lead` (see
    _prepare_bias_target), as in localprobe.get_central_gmatrix."""
    return lead == 0 and getattr(ht, "frozen_lead", False)


def _batch_selfenergy(ht, es, lead, delta, cache, selfenergy_qtci=None):
    """The matrix Sigma that `lead` adds to its Floquet site at every
    energy in `es` (1D array), as one (len(es),dim,dim) array.

    Every solver writes e+i*delta-h-Sigma for the inverse Green's function
    of a site, and Sigma is the self-energy of the lead,
    _batch_lead_selfenergy. A grounded lead (_is_grounded) has
    i*delta-h-Sigma(0) there, with no energy e, so its matrix is
    Sigma(0)+e. The shift is Hermitian, so it does not enter the lesser
    self-energy. It is added only here, after the self-energy is read: the
    cache and the interpolants hold the self-energy alone, whoever built
    them."""
    out = _batch_lead_selfenergy(ht, es, lead, delta, cache,
                                 selfenergy_qtci=selfenergy_qtci)
    if _is_grounded(ht, lead):
        out = out + np.asarray(es)[:, None, None]*np.identity(out.shape[-1])
    return out


def _batch_lead_selfenergy(ht, es, lead, delta, cache, selfenergy_qtci=None):
    """Self-energy of `lead` at every energy in `es` (1D array), returned
    as one (len(es),dim,dim) array -- replaces a Python loop of per-energy
    calls (each a dict lookup + dispatch) with a
    single batched call wherever the underlying evaluator supports one.
    This matters once the per-energy evaluation itself is cheap (an AAA
    interpolant: ~2us) -- profiling a dc_current call showed the
    surrounding Python-level per-site dispatch, not that evaluation, had
    become the dominant cost (see _floquet_green_functions's docstring).

    An AAA interpolant (aaatk.selfenergy_aaa.SelfenergyAAA, `selfenergy_
    qtci`'s default contents -- see dc_current's `selfenergy_method="aaa"`)
    exposes `call_batch`, evaluating every energy in one compiled call;
    anything else sharing the `interp(energy)->matrix` contract (e.g. a
    qtcitk.selfenergy_qtci.SelfenergyQTCI interpolant, which only defines
    scalar __call__) falls back to a plain Python loop over it -- still
    correct, just without the batching win.

    With no interpolant at all (`selfenergy_qtci` not covering `lead`),
    `_prefetch_selfenergies_batch` fills `cache` with one batched Sancho-
    Rubio solve per lead -- both a Heterostructure and a LocalProbe expose
    one -- falling back to solving lazily, one at a time below, for
    anything that does not (see that function)."""
    es = np.asarray(es)
    if selfenergy_qtci is not None and lead in selfenergy_qtci:
        interp = selfenergy_qtci[lead]
        if hasattr(interp, "call_batch"):
            return interp.call_batch(es)
        return np.array([interp(e) for e in es], dtype=np.complex128)
    # The key is the energy itself, not a rounded one, which in a small unit of
    # energy would be shared by different energies. A sideband quasienergy+n*V
    # is the same float at every nmax, so the nodes that come back are found.
    # .tolist() gives Python floats, which hash faster than those of numpy.
    keys = [(lead, e) for e in es.tolist()]
    _prefetch_selfenergies_batch(ht, es, lead, delta, cache, keys)
    out = []
    for i, k in enumerate(keys):
        v = cache.get(k)
        if v is None:  # only when the batched prefetch is unavailable
            v = algebra.todense(ht.get_selfenergy(es[i], lead=lead, delta=delta,
                                                    pristine=True, numba=True))
            cache[k] = v
        out.append(v)
    return np.array(out, dtype=np.complex128)


@jit(nopython=True, cache=True)
def _assemble_chain_jit(es, sigR0, sigR1, hii0, hii1, up, dnd, delta,
                         temperature, start_block):
    """Build one Floquet chain's per-site (Es, SigLess, taus) arrays --
    the inputs _rgf_chain_jit needs -- directly from precomputed self-energy
    arrays. This
    replaces a Python-level loop over (block,sideband) sites that called
    dagger()/_fermi_scalar()/a dict-cache lookup once per site: profiling
    a dc_current call on a deep-subgap junction (large nmax) found that
    loop's own body -- not the RGF sweep, not the self-energy solve --
    was the dominant cost (~58% of total wall time), because per-call
    Python/numba dispatch overhead, paid ~150000 times per call, exceeded
    the actual arithmetic once self-energies were already cheap to obtain
    (see aaatk/selfenergy_aaa.py's _eval_matrix_batch_jit docstring for
    the same finding from the self-energy side). Compiling the whole
    per-site assembly removes that overhead instead of only the self-
    energy evaluation's own share of it.

    `sigR0`/`sigR1` are (ns,dim,dim) arrays of each lead's self-energy at
    every quasienergy `es[k]`, shared by BOTH chains: chainA and chainB
    visit the exact same sideband energies `quasienergy+n*voltage` (see
    the module docstring's chain decomposition), just with which block
    owns each site swapped between them, so both chains index into the
    same two precomputed arrays rather than needing their own. `hii0`/
    `hii1` are the two blocks' onsite Hamiltonians, `up`/`dnd` the AC bond
    hopping from a block-0 site to the next and from a block-1 site to the
    next, the up and the dagger of the dn of floquet.biased_bond. `start_block`
    (0 or 1) is which block owns site k=0; block ownership then alternates
    with k, matching the n=-nmax+k, b=(start_block if k even else
    1-start_block) convention the removed _chain_sites helper used to
    build explicitly."""
    ns = es.shape[0]
    dim = hii0.shape[0]
    iden = np.eye(dim, dtype=np.complex128)
    Es = np.empty((ns, dim, dim), dtype=np.complex128)
    SigLess = np.empty((ns, dim, dim), dtype=np.complex128)
    taus = np.empty((ns-1, dim, dim), dtype=np.complex128)
    for k in range(ns):
        e = es[k]
        is_block0 = (k % 2 == 0) if start_block == 0 else (k % 2 == 1)
        if is_block0:
            sig_r = sigR0[k]
            hii = hii0
        else:
            sig_r = sigR1[k]
            hii = hii1
        sig_r_dag = np.conjugate(sig_r).T
        Es[k] = (e+1j*delta)*iden - hii - sig_r
        if temperature == 0.:
            if e < 0.: f = 1.0
            elif e > 0.: f = 0.0
            else: f = 0.5
        else:
            f = 1.0/(1.0+np.exp(e/temperature))
        sl = -f*(sig_r - sig_r_dag)
        # the i*delta of Es is a bath at the occupation of the site, so
        # it has the lesser part 2i*delta*f too (see _sink_lesser)
        SigLess[k] = sl + (2j*delta*f)*iden
        if k < ns-1:
            taus[k] = up if is_block0 else dnd
    return Es, SigLess, taus


@jit(nopython=True, cache=True)
def _rgf_chain_jit(Es, taus, SigLess):
    """Diagonal blocks of the retarded and lesser Green's functions of a
    1D block-tridiagonal chain, and the flow along it, exact,
    via the standard O(N) two-sweep recursive Green's function
    algorithm (N = Es.shape[0]) instead of one O(N^3) dense inversion
    (see e.g. Datta, "Electronic Transport in Mesoscopic Systems";
    Lake & Datta, PRB 45, 6670 (1992) for the Keldysh
    extension). `taus[i]` is the hopping from site i to site i+1 (matrix
    convention H_{i+1,i} = -taus[i]), `Es[i]` is (energy+i*delta)*I - h_i -
    Sigma^r_i (the site's own onsite term already dressed by its local
    retarded selfenergy), `SigLess[i]` is Sigma^<_i. Callers (see
    _floquet_green_functions) build these as (N,dim,dim)/(N-1,dim,dim)
    numpy arrays directly rather than Python lists later converted with
    np.asarray -- that conversion, when this used to be wrapped in a
    separate _rgf_chain(Es, taus, SigLess) taking lists, was measured to
    cost more than the recursion below (1.1s of a 3.4s dc_current call,
    ~1680 calls -- cProfile'd after the self-energy path itself had
    already been optimized away as the bottleneck, see aaatk/
    selfenergy_aaa.py's module docstring for that earlier round).

    A forward sweep builds "left-connected" retarded/lesser Green's
    functions (site i dressed only by the embedding from sites 0..i-1), a
    backward sweep builds the mirror "right-connected" ones, and the two
    are combined at each site to get the true, fully-embedded diagonal
    block. The flow is the sum over the bonds of Re Tr{t^+ G^<_{i+1,i}},
    read at the site i+1 as Re Tr{G^r s^< + G^< s^a} with s the self-energy
    of the sites on its left. Every bond of a Floquet chain raises the
    sideband by one, so this is the current through the biased bond (the
    comment at the top of floquet.py), in both directions of the hopping.
    Validated against dense np.linalg.inv to machine precision, on
    both generic random (non-Hermitian) test chains and the actual Floquet
    chains built by _floquet_green_functions below. This recursion is
    numba-compiled: like the selfenergy computation, this call site makes
    many np.linalg.inv calls on small (dim x dim) matrices, where per-call
    Python/LAPACK-dispatch overhead dominates the actual flop count --
    compiling removes that overhead, not the math."""
    N = Es.shape[0]
    dim = Es.shape[1]
    gL = np.empty((N, dim, dim), dtype=np.complex128)
    gLessL = np.empty((N, dim, dim), dtype=np.complex128)
    gL[0] = np.linalg.inv(Es[0])
    gLessL[0] = gL[0]@SigLess[0]@np.conjugate(gL[0]).T
    for i in range(1, N):
        t = taus[i-1]
        td = np.conjugate(t).T
        sigl_r = t@gL[i-1]@td
        sigl_less = t@gLessL[i-1]@td
        gL[i] = np.linalg.inv(Es[i]-sigl_r)
        gLd = np.conjugate(gL[i]).T
        gLessL[i] = gL[i]@(SigLess[i]+sigl_less)@gLd
    gR = np.empty((N, dim, dim), dtype=np.complex128)
    gRless = np.empty((N, dim, dim), dtype=np.complex128)
    gR[N-1] = np.linalg.inv(Es[N-1])
    gRless[N-1] = gR[N-1]@SigLess[N-1]@np.conjugate(gR[N-1]).T
    for i in range(N-2, -1, -1):
        t = taus[i]
        td = np.conjugate(t).T
        sigr_r = td@gR[i+1]@t
        sigr_less = td@gRless[i+1]@t
        gR[i] = np.linalg.inv(Es[i]-sigr_r)
        gRd = np.conjugate(gR[i]).T
        gRless[i] = gR[i]@(SigLess[i]+sigr_less)@gRd
    G = np.empty((N, dim, dim), dtype=np.complex128)
    Gless = np.empty((N, dim, dim), dtype=np.complex128)
    flow = 0.
    for i in range(N):
        Eeff = Es[i].copy()
        SLtot = SigLess[i].copy()
        if i > 0:
            t = taus[i-1]
            td = np.conjugate(t).T
            sigl_r = t@gL[i-1]@td
            sigl_less = t@gLessL[i-1]@td
            Eeff = Eeff - sigl_r
            SLtot = SLtot + sigl_less
        if i < N-1:
            t = taus[i]
            td = np.conjugate(t).T
            Eeff = Eeff - td@gR[i+1]@t
            SLtot = SLtot + td@gRless[i+1]@t
        G[i] = np.linalg.inv(Eeff)
        Gd = np.conjugate(G[i]).T
        Gless[i] = G[i]@SLtot@Gd
        if i > 0:
            flow += (np.sum(G[i]*sigl_less.T)
                     + np.sum(Gless[i]*np.conjugate(sigl_r))).real
    return G, Gless, flow


def _prepare_chain_consts(system):
    """`None` for a junction with an explicit central region (three or more
    blocks), which the chain decomposition does not describe -- see
    `_dense_floquet_integrand`, which is used instead there.

    Otherwise, the per-`system` (not per-quasienergy/nmax) pieces of a Floquet
    chain -- the AC-bond hoppings `up`/`dnd` and the two blocks' onsite
    Hamiltonians `hii0`/`hii1` -- factored out of `_floquet_green_
    functions` so they can be computed ONCE per `dc_current` call (like
    `system` itself) instead of rebuilt (a `todense`/projector matmul
    each) on every one of its tens-to-hundreds of quasienergy x nmax-step
    calls: profiling a slow deep-subgap case found this rebuild was a
    real, avoidable share of `_floquet_green_functions`'s own per-call
    overhead once the self-energy and chain-assembly costs it originally
    targeted were already batched away."""
    hlist, proje, projh, dim, target_pairing = system
    if len(hlist) != 2:
        return None
    # the AC bond, <lead1 unit cell|H|lead0 unit cell>
    up, dn = biased_bond(hlist[1][0], proje, projh, target_pairing)
    up = up.astype(np.complex128)  # sideband n -> n+1
    dnd = dagger(dn).astype(np.complex128)  # dagger of sideband n -> n-1
    hii0 = algebra.todense(hlist[0][0]).astype(np.complex128)
    hii1 = algebra.todense(hlist[1][1]).astype(np.complex128)
    return up, dnd, hii0, hii1, dim


def _floquet_green_functions(ht, voltage, quasienergy, nmax, delta,
                              temperature, cache, system,
                              selfenergy_qtci=None, chain_consts=None):
    """Retarded and lesser Green's function diagonal blocks at every
    block-0 (left-lead-type) sideband, together with the flow up the
    sidebands summed over the two chains, the current through the biased
    bond (see _rgf_chain_jit). Builds
    the two decoupled Floquet chains directly instead of assembling the
    dense (2*ns*dim)^2 Hamiltonian, and solves each with the O(ns)
    recursive sweep (_rgf_chain_jit) -- exact, not an approximation (see
    module docstring). `system` is the tuple
    from `_prepare_system(ht)`, precomputed once per `dc_current` call by
    the caller: it only depends on `ht` (never on quasienergy, voltage,
    nmax or delta), but this function is called once per quadrature point
    of the current integral, so recomputing it here -- which involves
    building electron/hole projector operators over `ht` and extracting
    local Hamiltonian blocks -- would redo the same work tens to hundreds
    of times per `dc_current` call for no benefit.

    Self-energies and the per-site (Es,SigLess,taus) chain arrays are both
    built as single batched/compiled calls (_batch_selfenergy,
    _assemble_chain_jit) rather than a Python loop over (block,sideband)
    sites: profiling a dc_current call on a deep-subgap junction (large
    nmax) found that loop's own body accounted for ~58% of total wall
    time, dwarfing both the RGF sweep and the self-energy solve/evaluation
    it was calling -- ~150000 tiny per-site Python calls (a dict-cache
    lookup per self-energy, a dagger()/conjugate-transpose, a
    scalar Fermi evaluation) whose combined dispatch overhead exceeded the
    actual arithmetic once the self-energy side of this pipeline was
    already optimized (AAA interpolation, batched Sancho-Rubio) in an
    earlier round. chainA and chainB (the two decoupled chains the
    (block,sideband) Floquet lattice splits into -- see module docstring)
    visit the exact same set of sideband energies `quasienergy+n*voltage`,
    just with which block owns each site swapped between them, so one
    pair of (lead,ns)-sized self-energy arrays here is shared by both
    chains rather than each solving its own.

    `chain_consts`, if given, is `_prepare_chain_consts(system)` --
    precomputed once by the caller (see that function's docstring) instead
    of rebuilt on every call here; computed on demand if not given (e.g.
    a standalone caller, or boundary.py's validate_against_truncation)."""
    if chain_consts is None:
        chain_consts = _prepare_chain_consts(system)
    if chain_consts is None:  # explicit central region: no such chain exists
        raise NotImplementedError(
            "the Floquet chain decomposition only describes a two-block "
            "junction; a junction with an explicit central region is solved "
            "by _dense_floquet_integrand instead")
    up, dnd, hii0, hii1, dim = chain_consts
    ns = 2*nmax+1

    # Indexed by isb=n+nmax (0..ns-1), not a dict keyed by n: the sideband
    # index n ranges over a small contiguous [-nmax,nmax], so a dict here
    # only ever paid Python hashing/lookup overhead for what's really a
    # plain array index.
    es = np.array([quasienergy+(isb-nmax)*voltage for isb in range(ns)])
    sigR0 = _batch_selfenergy(ht, es, 0, delta, cache, selfenergy_qtci=selfenergy_qtci)
    sigR1 = _batch_selfenergy(ht, es, 1, delta, cache, selfenergy_qtci=selfenergy_qtci)

    Gr00 = np.empty((ns, dim, dim), dtype=np.complex128)
    Gless00 = np.empty((ns, dim, dim), dtype=np.complex128)
    flow = 0.
    for start_block in (0, 1):  # chainA (0) and chainB (1), see module docstring
        Es, SigLess, taus = _assemble_chain_jit(
            es, sigR0, sigR1, hii0, hii1, up, dnd, delta, temperature,
            start_block)
        G, Gless, f = _rgf_chain_jit(Es, taus, SigLess)
        flow += f
        # This chain owns block 0 at every other site, starting at
        # k=start_block (see _assemble_chain_jit's docstring); those are
        # exactly the entries Gr00/Gless00 need, indexed
        # by isb=k directly since both chains share the same n=-nmax+k
        # sideband-energy assignment (only which block owns each k
        # differs between them).
        Gr00[start_block::2] = G[start_block::2]
        Gless00[start_block::2] = Gless[start_block::2]
    return Gr00, Gless00, flow


def _dense_floquet_integrand(ht, voltage, quasienergies, nmax, tauz, delta,
                              temperature, cache, system,
                              selfenergy_qtci=None):
    """Integrand of the same current as `current_integrand`, the charge
    leaving the left side through the biased bond, for a
    junction WITH an explicit central region (three or more blocks), where
    the two-chain decomposition the fast path relies on does not apply: with
    more than one spatial bond, the static bonds keep two blocks at the SAME
    sideband, so the (block,sideband) lattice no longer splits into 1D
    chains of one-block sites (see the module docstring). This assembles the
    full dense Floquet Hamiltonian (`floquet.floquet_hamiltonian`, the
    repo's reference construction, tested in
    tests/keldysh/test_floquet_hamiltonian_assembly.py) and inverts it whole
    -- O((ns*(the sum of the sizes of the blocks))^3) per quasienergy
    instead of the chain path's O(ns),
    which is why the chain path is kept for the (much more common) two-block
    case rather than routing everything through here. The central blocks can
    have any size, as the island of transporttk.central.

    The AC-carrying bond is `(nb-2,nb-1)`, the one adjacent to the RIGHT
    lead. That is a physical statement, not a free gauge choice: it puts the
    whole central region in the LEFT lead's gauge region (paper's `S_L`),
    i.e. it assumes the bias drops entirely across the junction's rightmost
    bond and the central region sits at the left lead's electrostatic
    potential. A different potential profile is a different physical model
    and would give a different (also correct-for-that-model) current -- so
    when comparing against a static-bias Landauer reference, that reference
    has to shift the central region along with the left lead.

    Returns one integrand value per entry of `quasienergies`; self-energies
    for every (node, sideband) are still obtained through `_batch_selfenergy`
    in one call per lead, exactly as the chain path does."""
    hlist, proje, projh, dim, target_pairing = system
    nb = len(hlist)
    ns = 2*nmax+1
    H = floquet_hamiltonian(hlist, (nb-2, nb-1), voltage, nmax, proje, projh,
                            target_pairing)
    ntot = H.shape[0]
    dimc = algebra.todense(hlist[nb-2][nb-2]).shape[0] # block of the left side
    quasienergies = np.asarray(quasienergies)
    nq = quasienergies.shape[0]
    offsets = (np.arange(ns)-nmax)*voltage
    es2d = quasienergies[:, None] + offsets[None, :]
    es_flat = es2d.reshape(-1)
    sigR0 = _batch_selfenergy(ht, es_flat, 0, delta, cache,
                              selfenergy_qtci=selfenergy_qtci).reshape(nq, ns, dim, dim)
    sigR1 = _batch_selfenergy(ht, es_flat, 1, delta, cache,
                              selfenergy_qtci=selfenergy_qtci).reshape(nq, ns, dim, dim)
    iden = np.eye(ntot, dtype=np.complex128)
    # Block 0 (left lead cell) occupies the first ns*dim rows/columns and
    # block nb-1 (right lead cell) the last, one dim-sized diagonal block
    # per sideband, where the self-energies of the leads sit. The current
    # is read at the biased bond, between the rows sL of block nb-2 and sR
    # of block nb-1.
    off0 = np.arange(ns)*dim
    offR = ntot-ns*dim + np.arange(ns)*dim
    sL = slice(ntot-ns*(dim+dimc), ntot-ns*dim)
    sR = slice(ntot-ns*dim, ntot)
    # dH/dphi on that bond, the charge that leaves the left side: +1 where
    # the sideband goes up from left to right, -1 where it goes down (the
    # comment at the top of floquet.py)
    nL, nR = np.repeat(np.arange(ns), dimc), np.repeat(np.arange(ns), dim)
    JLR = _charge_unit(tauz)*H[sL, sR]*np.sign(nR[None, :]-nL[:, None])
    # the rows of the central blocks, between the two lead cells
    central = np.arange(ns*dim, ntot-ns*dim)
    from ..transporttk.smatrix import lead_units
    regulator = _CENTRAL_REGULATOR*np.min(lead_units(ht))
    out = np.empty(nq, dtype=np.float64)
    for iq in range(nq):
        # the central blocks carry no broadening, only a regulator with no
        # lesser part: see _sink_lesser
        A = quasienergies[iq]*iden - H
        A[central, central] += 1j*regulator
        SigLess = np.zeros((ntot, ntot), dtype=np.complex128)
        for isb in range(ns):
            e = es2d[iq, isb]
            sl, sr = sigR0[iq, isb], sigR1[iq, isb]
            a, b = off0[isb], offR[isb]
            # the two lead cells carry the bath i*delta with its lesser
            # part 2i*delta*f(e), as in the chain kernels (_sink_lesser)
            fd = 2j*delta*_fermi_scalar(e, temperature)
            for o in (a, b):
                A[o:o+dim, o:o+dim] += 1j*delta*np.eye(dim)
                SigLess[o:o+dim, o:o+dim] += fd*np.eye(dim)
            A[a:a+dim, a:a+dim] -= sl
            A[b:b+dim, b:b+dim] -= sr
            sl_less = lesser_from_retarded(sl, e, temperature=temperature)
            sr_less = lesser_from_retarded(sr, e, temperature=temperature)
            SigLess[a:a+dim, a:a+dim] += sl_less
            SigLess[b:b+dim, b:b+dim] += sr_less
        Gr = np.linalg.inv(A)
        Gless = Gr[sR]@SigLess@dagger(Gr[sL]) # only the block of the bond
        # Re Tr{J_LR G^<_RL}, which is half of Tr{J_LR G^<_RL - G^<_LR J_RL}
        # since G^< is anti-Hermitian
        out[iq] = np.trace(JLR@Gless).real
    return out


def _charge_unit(tauz):
    """The charge of one electron in `tauz`, the operator of
    _charge_operator: 1, or 1/2 for the two copies of a spinless junction.
    The sign of the charge that crosses the biased bond is not in tauz, it
    is the direction in which the sideband changes, see floquet.py"""
    return float(np.max(np.abs(tauz)))


def current_integrand(ht, voltage, quasienergy, nmax, tauz,
                       delta=1e-6, temperature=0., cache=None, system=None,
                       selfenergy_qtci=None, chain_consts=None):
    """Integrand of the DC current at a fixed quasienergy: the charge
    leaving the left side, its cells and its condensate, through the biased
    bond, Re Tr{J_LR G^<_RL} summed over the sidebands, with J the
    derivative of the bond with respect to the phase that the voltage gives
    it (the comment at the top of floquet.py). With no pairing on the bond
    it is the paper's Re Tr{[G^r Sigma_L^< + G^< Sigma_L^a]
    tauz} at the left lead, plus the bath of block 0 and the charge that the
    pairing of block 0 takes. `tauz` is the
    charge operator of a lead cell, see _charge_operator.
    `system` is the precomputed `_prepare_system(ht)` tuple, see
    `_floquet_green_functions`; computed on demand if not given (e.g. for
    standalone callers/tests) so this stays a valid entry point on its
    own. `chain_consts`: see _prepare_chain_consts, likewise computed on
    demand if not given. `selfenergy_qtci`: see _batch_selfenergy/
    build_selfenergy_qtci."""
    if cache is None:
        cache = {}
    if system is None:
        system = _prepare_system(ht)
    if len(system[0]) != 2:  # explicit central region, see that function
        return float(_dense_floquet_integrand(
            ht, voltage, np.array([quasienergy]), nmax, tauz, delta,
            temperature, cache, system, selfenergy_qtci=selfenergy_qtci)[0])
    flow = _floquet_green_functions(
        ht, voltage, quasienergy, nmax, delta, temperature, cache, system,
        selfenergy_qtci=selfenergy_qtci, chain_consts=chain_consts)[2]
    return _charge_unit(tauz)*flow


@jit(nopython=True, parallel=True, cache=True)
def _assemble_chain_batch_jit(es2d, sigR0, sigR1, hii0, hii1, up, dnd, delta,
                               temperature, start_block):
    """Batched version of _assemble_chain_jit: same per-site assembly, but
    over a whole quadrature's worth of quasienergy NODES at once (a leading
    `nq` axis added to every array), one independent chain per node, run
    over a numba `prange` loop across threads -- the same batch-over-an-
    independent-axis pattern already used for the sideband axis inside
    _batch_selfenergy's Sancho-Rubio fallback (greentk/rg.py:
    green_renormalization_jit_batch_core). `es2d[iq,k]` is quadrature
    node `iq`'s k-th sideband quasienergy (`quasienergies[iq]+(k-nmax)*
    voltage`); `sigR0`/`sigR1` are (nq,ns,dim,dim), one self-energy per
    node per sideband -- batched once, up front, for the whole node set by
    the caller (`_floquet_flow_batch`), not recomputed here.
    Only exists for `quadrature="fixed"` (see dc_current), whose node set
    is known before any integrand evaluation; `quadrature="adaptive"`'s
    node set is discovered one callback at a time by scipy.integrate.quad
    and cannot be batched this way."""
    nq = es2d.shape[0]
    ns = es2d.shape[1]
    dim = hii0.shape[0]
    iden = np.eye(dim, dtype=np.complex128)
    Es = np.empty((nq, ns, dim, dim), dtype=np.complex128)
    SigLess = np.empty((nq, ns, dim, dim), dtype=np.complex128)
    taus = np.empty((nq, ns-1, dim, dim), dtype=np.complex128)
    for iq in prange(nq):  # quadrature nodes are independent -> parallel
        for k in range(ns):
            e = es2d[iq, k]
            is_block0 = (k % 2 == 0) if start_block == 0 else (k % 2 == 1)
            if is_block0:
                sig_r = sigR0[iq, k]
                hii = hii0
            else:
                sig_r = sigR1[iq, k]
                hii = hii1
            sig_r_dag = np.conjugate(sig_r).T
            Es[iq, k] = (e+1j*delta)*iden - hii - sig_r
            if temperature == 0.:
                if e < 0.: f = 1.0
                elif e > 0.: f = 0.0
                else: f = 0.5
            else:
                f = 1.0/(1.0+np.exp(e/temperature))
            sl = -f*(sig_r - sig_r_dag)
            # the lesser part of the i*delta of Es, see _sink_lesser
            SigLess[iq, k] = sl + (2j*delta*f)*iden
            if k < ns-1:
                taus[iq, k] = up if is_block0 else dnd
    return Es, SigLess, taus


@jit(nopython=True, parallel=True, cache=True)
def _rgf_chain_batch_jit(Es, taus, SigLess):
    """Batched version of _rgf_chain_jit: identical per-node O(ns) RGF
    sweep (see that function's docstring for the algorithm itself and its
    machine-precision validation against dense inversion), just run once
    per quadrature node over a `prange` loop instead of once per node via
    a separate Python-level call -- each node's chain is fully independent
    of every other node's (different quasienergy, no coupling between
    them), so this changes nothing about the math, only how many separate
    numba dispatches/Python-callback round trips it costs to get all of
    them. `Es`/`taus`/`SigLess` carry a leading `nq` axis (node index),
    all else as in _rgf_chain_jit. Returns the flow of every node, (nq,),
    and not the Green's functions, which nothing reads."""
    nq = Es.shape[0]
    N = Es.shape[1]
    dim = Es.shape[2]
    flows = np.empty(nq)
    for iq in prange(nq):  # quadrature nodes are independent -> parallel
        gL = np.empty((N, dim, dim), dtype=np.complex128)
        gLessL = np.empty((N, dim, dim), dtype=np.complex128)
        gL[0] = np.linalg.inv(Es[iq, 0])
        gLessL[0] = gL[0]@SigLess[iq, 0]@np.conjugate(gL[0]).T
        for i in range(1, N):
            t = taus[iq, i-1]
            td = np.conjugate(t).T
            sigl_r = t@gL[i-1]@td
            sigl_less = t@gLessL[i-1]@td
            gL[i] = np.linalg.inv(Es[iq, i]-sigl_r)
            gLd = np.conjugate(gL[i]).T
            gLessL[i] = gL[i]@(SigLess[iq, i]+sigl_less)@gLd
        gR = np.empty((N, dim, dim), dtype=np.complex128)
        gRless = np.empty((N, dim, dim), dtype=np.complex128)
        gR[N-1] = np.linalg.inv(Es[iq, N-1])
        gRless[N-1] = gR[N-1]@SigLess[iq, N-1]@np.conjugate(gR[N-1]).T
        for i in range(N-2, -1, -1):
            t = taus[iq, i]
            td = np.conjugate(t).T
            sigr_r = td@gR[i+1]@t
            sigr_less = td@gRless[i+1]@t
            gR[i] = np.linalg.inv(Es[iq, i]-sigr_r)
            gRd = np.conjugate(gR[i]).T
            gRless[i] = gR[i]@(SigLess[iq, i]+sigr_less)@gRd
        flow = 0.
        for i in range(1, N): # the site 0 has no bond on its left
            t = taus[iq, i-1]
            td = np.conjugate(t).T
            sigl_r = t@gL[i-1]@td
            sigl_less = t@gLessL[i-1]@td
            Eeff = Es[iq, i] - sigl_r
            SLtot = SigLess[iq, i] + sigl_less
            if i < N-1:
                t = taus[iq, i]
                td = np.conjugate(t).T
                Eeff = Eeff - td@gR[i+1]@t
                SLtot = SLtot + td@gRless[i+1]@t
            G = np.linalg.inv(Eeff)
            Gless = G@SLtot@np.conjugate(G).T
            flow += (np.sum(G*sigl_less.T)
                     + np.sum(Gless*np.conjugate(sigl_r))).real
        flows[iq] = flow
    return flows


def _floquet_flow_batch(ht, voltage, quasienergies, nmax, delta,
                        temperature, cache, system,
                        selfenergy_qtci=None, chain_consts=None):
    """The flow of _floquet_green_functions at many quasienergies: solves
    EVERY quadrature node's pair of Floquet chains in one shot, over the
    leading node axis,
    instead of once per node via a Python callback (`current_integrand`
    called once per `scipy.integrate.quad` evaluation). Only meaningful
    with a node set known in advance (`quadrature="fixed"`, see dc_current
    and `_fixed_quasienergy_nodes`).

    Self-energies are still funneled through `_batch_selfenergy` exactly as
    before -- flattened over (node, sideband) into one (nq*ns,) array per
    lead per call, so the per-energy `cache` dict (shared across the whole
    dc_current call, including every nmax growth step) is populated/reused
    identically to the unbatched path; batching the chain solve does not
    change what gets cached or when. `quasienergies` is the fixed node
    array (nq,), and so is the returned flow."""
    if chain_consts is None:
        chain_consts = _prepare_chain_consts(system)
    if chain_consts is None:  # explicit central region, see the unbatched sibling
        raise NotImplementedError(
            "the Floquet chain decomposition only describes a two-block "
            "junction; a junction with an explicit central region is solved "
            "by _dense_floquet_integrand instead")
    up, dnd, hii0, hii1, dim = chain_consts
    ns = 2*nmax+1
    quasienergies = np.asarray(quasienergies)
    nq = quasienergies.shape[0]

    # es2d[iq,isb] = quasienergies[iq]+(isb-nmax)*voltage -- same convention
    # as _floquet_green_functions' `es`, one row per quadrature node.
    offsets = (np.arange(ns) - nmax) * voltage
    es2d = quasienergies[:, None] + offsets[None, :]
    es_flat = es2d.reshape(-1)
    sigR0 = _batch_selfenergy(ht, es_flat, 0, delta, cache,
                               selfenergy_qtci=selfenergy_qtci).reshape(nq, ns, dim, dim)
    sigR1 = _batch_selfenergy(ht, es_flat, 1, delta, cache,
                               selfenergy_qtci=selfenergy_qtci).reshape(nq, ns, dim, dim)

    flow = np.zeros(nq)
    for start_block in (0, 1):  # chainA (0) and chainB (1), see module docstring
        Es, SigLess, taus = _assemble_chain_batch_jit(
            es2d, sigR0, sigR1, hii0, hii1, up, dnd, delta, temperature,
            start_block)
        flow += _rgf_chain_batch_jit(Es, taus, SigLess)
    return flow


# Node-chunk size for current_integrand_batch below. Peak memory of one
# unchunked call is ~5-8 live (nq,ns,dim,dim) complex128 arrays across
# _floquet_flow_batch/_assemble_chain_batch_jit/_rgf_chain_batch_jit
# (sigR0/sigR1/Es/SigLess/taus, briefly ~8 while the second start_block's
# set is built before the first is released) -- nq*ns*dim^2*16 bytes each.
# So the solve goes over groups of nodes (the final weighted sum stays one
# np.dot over the whole array, so the result is bit-identical to an
# unchunked call): at most _BATCH_CHUNK_NODES of them, where prange is well
# saturated, and fewer when the chains are long or the cell is large, so
# that no array has more than _BATCH_CHUNK_ELEMENTS elements, 128 MB. The
# thermal window of a small voltage takes thousands of sidebands.
_BATCH_CHUNK_NODES = 256
_BATCH_CHUNK_ELEMENTS = 8e6


def _chunk_nodes(nmax, dim):
    """The quasienergies that current_integrand_batch solves at once, for
    chains of 2*nmax+1 sites of dimension dim"""
    fit = int(_BATCH_CHUNK_ELEMENTS/((2*nmax+1)*dim**2))
    return max(1, min(_BATCH_CHUNK_NODES, fit))


def current_integrand_batch(ht, voltage, quasienergies, nmax, tauz,
                             delta=1e-6, temperature=0., cache=None,
                             system=None, selfenergy_qtci=None,
                             chain_consts=None, chunk_size=None):
    """Batched version of current_integrand: the same per-quasienergy
    integrand, the charge leaving the left side through the biased bond
    (see current_integrand), evaluated at every quasienergy in
    `quasienergies` (nq,) via `_floquet_flow_batch`, returned
    as an (nq,) real array instead of one scalar per call. Used by dc_current's `quadrature="fixed"` path (see
    `_fixed_quasienergy_nodes`) to replace nq separate Python-callback
    evaluations (one per scipy.integrate.quad node under
    `quadrature="adaptive"`) with batched/compiled calls.

    Solved in groups of at most `chunk_size` nodes (by default
    `_chunk_nodes`, which bounds the memory), not all `nq`
    nodes in one shot: each node's chain is fully independent of every
    other node's, so splitting the node axis into chunks does not change
    any individual node's result -- only how much peak memory solving them
    costs. Every element of the returned array is computed by exactly one
    chunk, in the same order as `quasienergies`, so the result is
    bit-identical to an unchunked call regardless of `chunk_size` (verified
    in tests/keldysh/test_batched_fixed_quadrature.py)."""
    if cache is None:
        cache = {}
    if system is None:
        system = _prepare_system(ht)
    quasienergies = np.asarray(quasienergies)
    if len(system[0]) != 2:
        # Explicit central region: no chain decomposition, so no node-axis
        # numba kernel to batch into either -- the dense solve is a plain
        # loop over nodes (self-energies for all of them are still obtained
        # in one batched call per lead). Chunking would only bound a memory
        # peak the dense path never builds, so it is skipped.
        return _dense_floquet_integrand(
            ht, voltage, quasienergies, nmax, tauz, delta, temperature,
            cache, system, selfenergy_qtci=selfenergy_qtci)
    if chain_consts is None:
        chain_consts = _prepare_chain_consts(system)
    if chunk_size is None: chunk_size = _chunk_nodes(nmax, system[3])
    nq = quasienergies.shape[0]
    out = np.empty(nq, dtype=np.float64)
    for start in range(0, nq, chunk_size):
        end = min(start+chunk_size, nq)
        out[start:end] = _floquet_flow_batch(
            ht, voltage, quasienergies[start:end], nmax, delta, temperature,
            cache, system, selfenergy_qtci=selfenergy_qtci,
            chain_consts=chain_consts)
    return _charge_unit(tauz)*out


def _charge_operator(ht):
    """The charge tauz of a lead cell of a junction in the Nambu basis, +1
    for electrons and -1 for holes, divided by the copies of a spinless
    junction that _nambu_junction made."""
    lead0 = ht.lead if _is_localprobe(ht) else ht.Hl
    tauz = algebra.todense(lead0.get_operator("tauz").get_matrix())
    return tauz/getattr(ht, "spin_copies", 1)


def _prepare_bias_target(ht, delta=None):
    """The junction that the Floquet-Keldysh solver takes: in the Nambu
    basis (_nambu_junction), with the broadening `delta` and with the bias
    convention of a probe.

    A LocalProbe reads its broadening from its own attributes, in the
    selfenergy of the probe and in the Green's function of the sample, so
    an explicit `delta` is set with LocalProbe.with_delta, as
    smatrix.get_smatrix does: it gives the current of a probe built with
    that delta. A Heterostructure takes it in each get_selfenergy call.

    For a LocalProbe whose probe lead is normal (no/negligible pairing),
    ground it: force `frozen_lead=True` so its self-energy is evaluated at
    absolute energy 0 for every bias and its last cell sits at that energy
    too (_batch_selfenergy), with the entire bias dropped across the
    sample instead -- the same convention `didv(method="smatrix")` uses
    for the probe, so that the slope of `dc_current` on such a LocalProbe
    is its own `method="smatrix"` conductance, at every bias.

    For a LocalProbe whose probe lead genuinely is superconducting, do the
    opposite: force `frozen_lead=False` (unfreeze), so the probe's own
    Floquet sideband physics is evaluated at its actual, varying energy.
    Grounding it instead would pin every evaluation at the probe's own gap
    center -- confirmed to suppress the AC-Josephson/MAR current there by
    over an order of magnitude (0.025 vs the correct 0.38 for
    examples/transport/decay_constant_keldysh's parameters), since a
    grounded probe can never sample its own gap edge, where the
    quasiparticle transport that current depends on actually lives. This
    is the library's originally-validated LocalProbe Keldysh use case
    (both probe and sample superconducting, no normal lead for "smatrix"
    to reflect against) and must keep working exactly as before.

    Two-lead Heterostructures have no `frozen_lead` concept and are
    always returned untouched -- their `dc_current`/`method="keldysh"`
    behavior (validated against a normal-normal rigid two-terminal bias
    reference and an equilibrium Andreev linear-response check, see
    tests/keldysh) is unaffected by this function and must stay that
    way."""
    from ..transporttk.smatrix import require_conserved_current
    require_conserved_current(ht,"the Keldysh current")
    if delta is not None and _is_localprobe(ht) and delta != ht.delta:
        ht = ht.with_delta(delta)
    if getattr(ht, "dimensionality", 1) == 1: # otherwise it is refused
        ht = _nambu_junction(ht)
    if not _is_localprobe(ht):
        return ht
    from ..transporttk.didv import _lead_is_superconducting
    ht = ht.copy()
    ht.frozen_lead = not _lead_is_superconducting(ht.lead)
    return ht


# The largest number of sidebands at zero temperature
_NMAX_MAX = 40
# A dc_current refuses a thermal window with more sidebands than these. The
# first is for the recursive solution of a junction of two cells, linear in
# the sidebands, and the second for the dense inversion of a junction with a
# central region, cubic in them
_THERMAL_NMAX_CHAIN = 5000
_THERMAL_NMAX_DENSE = 40


def _pairing_bound(ht):
    """An upper bound of the largest superconducting gap of the junction ht:
    for each lead and for the central region, the norm of its pairing
    matrix summed over the hoppings. It is the pairing itself for an s-wave
    lead, and zero for a normal junction."""
    def bound(ms):
        out = 0.
        for m in ms:
            if m is None: continue
            m = np.abs(anomalous_part(m))
            # the bound sqrt(|m|_1 |m|_inf) of the norm, with no SVD
            out += np.sqrt(np.max(m.sum(axis=0))*np.max(m.sum(axis=1)))
        return out
    probe = _is_localprobe(ht)
    leads = (ht.lead, ht.H) if probe else (ht.Hl, ht.Hr)
    out = [bound(h.get_multihopping().get_dict().values())
           for h in leads if h.has_eh]
    if ht.has_eh and not probe: # the central region, if there is one
        hlist = (ht.central_intra if ht.block_diagonal
                 else [[ht.central_intra]])
        out += [bound(row) for row in hlist]
    return max(out, default=0.)


def thermal_nmax(ht, voltage, temperature, tol=1e-3):
    """The number of Floquet sidebands n that cover the thermal
    quasiparticles at a voltage V, zero at zero temperature.

    The sidebands take the electrons at energies up to n*V. At a
    temperature T the quasiparticles that carry the current are above the
    gap, with a weight exp(-E/T), so n*V has to reach the gap plus
    T*ln(1/tol), where the weight that is left out is tol. The gap does not
    count when its own weight exp(-gap/T) is below 1e-12, the smallest
    conductance that dc_current resolves. The number is then only
    T*ln(1/tol)/V, which is still large for V well below T."""
    if temperature == 0.: return 0
    gap = _pairing_bound(ht)
    if gap > temperature*np.log(1./_QUAD_EPSABS): gap = 0.
    window = gap + temperature*np.log(1./min(tol, 0.5))
    return int(np.ceil(window/abs(voltage)))


def _round_up(x, digits=2):
    """x > 0 rounded up to `digits` significant digits"""
    unit = 10.**(int(np.floor(np.log10(x)))-digits+1)
    return float(np.ceil(x/unit)*unit)


def largest_nmax(ht, voltage, nmax_max=None, temperature=0., tol=1e-3):
    """The largest number of sidebands of a dc_current: nmax_max if it is
    given, otherwise 40, or at a finite temperature four times the ones of
    thermal_nmax if that is larger, which leaves room for the check of the
    convergence. It raises when thermal_nmax is above the number that the
    solver of the junction can take."""
    if nmax_max is not None: return nmax_max
    thermal = thermal_nmax(ht, voltage, temperature, tol=tol)
    central = not _is_localprobe(ht) and not (ht.block_diagonal
                                              and len(ht.central_intra) == 0)
    most = _THERMAL_NMAX_DENSE if central else _THERMAL_NMAX_CHAIN
    if thermal > most:
        raise ValueError(
            f"the thermal quasiparticles at temperature={temperature} need "
            f"{thermal} Floquet sidebands at voltage={voltage}, and this "
            f"junction takes at most {most}; use a voltage of at least "
            f"{_round_up(thermal/most*abs(voltage)):.2g} (for a dI/dV at zero "
            "bias, dv of that size), or give nmax_max")
    return max(_NMAX_MAX, 4*thermal)


def build_selfenergy_qtci(ht, voltage, nmax_max, delta=None, margin=4,
                           tolerance=1e-6, **kwargs):
    """Build one qtcitk.selfenergy_qtci.SelfenergyQTCI interpolant per lead
    (0 and 1), covering every Floquet sideband energy dc_current's
    adaptive nmax loop could ever reach for this `voltage`, capped at
    `nmax_max`: the quasienergy integral ranges over [0,|voltage|] and
    sidebands add up to nmax_max more steps of |voltage| in either
    direction, so |energy| <= (nmax_max+1)*|voltage| covers it with room
    to spare. Pass the result as dc_current's `selfenergy_qtci` argument;
    building it once and sharing it across multiple dc_current calls
    (e.g. both sides of keldysh_didv's finite-difference derivative, or a
    whole iv_curve sweep) is the point -- a single dc_current call alone
    was measured to solve ~28500 distinct (lead,energy) self-energies
    from scratch with essentially no reuse, self-energy computation
    alone accounting for ~78% of total wall time.

    Measured NOT to help for a LocalProbe's Sancho-Rubio lead
    self-energy specifically (see qtcitk.selfenergy_qtci's module
    docstring for the full benchmark): building the interpolants can end
    up needing *more* true solves than the direct per-energy approach,
    because that self-energy isn't compressible enough over the energy
    range multiple Andreev reflection needs. Kept as tested, documented,
    opt-in infrastructure (not used unless a caller explicitly builds and
    passes selfenergy_qtci) for a self-energy that compresses better."""
    ht = _prepare_bias_target(ht, delta)
    _check_supported(ht)
    if delta is None: delta = ht.delta
    dim = _prepare_system(ht)[3]
    erange = (nmax_max+1)*abs(voltage)
    from ..qtcitk.selfenergy_qtci import SelfenergyQTCI
    out = {}
    for lead in (0, 1):
        def get_se(e, lead=lead): # default arg freezes the loop variable
            return ht.get_selfenergy(e, lead=lead, delta=delta,
                                     pristine=True, numba=True)
        out[lead] = SelfenergyQTCI(get_se, dim, -erange, erange, delta,
                                    margin=margin, tolerance=tolerance,
                                    **kwargs)
    return out


def _leads_share_selfenergy(ht, delta, erange):
    """Cheap empirical check (a handful of true solves, not a full AAA
    build) for whether lead 0 and lead 1 have the IDENTICAL self-energy
    as a function of energy -- so build_selfenergy_aaa can build ONE
    interpolant and reuse it for both instead of paying for two
    independent builds (each hundreds to thousands of true solves).

    Comparing the raw intra/inter/extra_delta attributes directly would
    be unsafe: heterostructures.create_leads_and_central_list stores the
    left lead's inter as dagger(h_left.inter) while the right lead's is
    h_right.inter unchanged (see heterostructures.py) -- so even a
    literally-identical physical lead built on both sides (e.g. two
    separately-constructed but equal Hamiltonians passed to
    heterostructures.build) has non-identical raw matrices whenever
    `inter` isn't Hermitian (multi-orbital, SOC, or any directional
    hopping). Only a numerical comparison of the actual self-energy
    catches the symmetric case correctly without either false negatives
    (physically-identical leads, differently-stored) or false positives.

    Also correctly returns False for a LocalProbe without any special
    case: LocalProbe.get_selfenergy's lead=0 (probe surface GF) and
    lead=1 (bulk sample-site GF, a completely different Green's-function
    calculation, `local_selfenergy`) are different physics by
    construction and will not match numerically at any sampled energy."""
    probes = np.array([0.0, 0.37*erange, -0.61*erange])
    def solve(lead): # the three probe energies, batched where that exists
        if hasattr(ht, "get_selfenergy_batch"):
            return np.asarray(ht.get_selfenergy_batch(probes, lead=lead,
                                        delta=delta, pristine=True))
        return np.array([algebra.todense(ht.get_selfenergy(e, lead=lead,
                            delta=delta, pristine=True, numba=True))
                         for e in probes])
    s0, s1 = solve(0), solve(1)
    if s0.shape != s1.shape: return False
    size = max(np.max(np.abs(s0)), np.max(np.abs(s1)))
    return bool(np.max(np.abs(s0-s1)) <= 1e-10*size)


def build_selfenergy_aaa(ht, voltage, nmax_max, delta=None,
                          tolerance=1e-3, **kwargs):
    """Build one aaatk.selfenergy_aaa.SelfenergyAAA interpolant per lead (0
    and 1), covering the same energy window as build_selfenergy_qtci
    (|energy| <= (nmax_max+1)*|voltage|) and returned in the same {lead:
    interpolant} form -- a drop-in replacement for build_selfenergy_qtci
    wherever that is used (dc_current's `selfenergy_qtci` argument,
    keldysh_didv's shared-interpolant plumbing), since both interpolant
    types share the same `interp(energy) -> matrix` call contract.

    Unlike build_selfenergy_qtci, this one *does* pay off for a
    LocalProbe's Sancho-Rubio self-energy: AAA represents a narrow
    resonance directly as a pole rather than having to bisect its width
    bit-by-bit on a quantics grid, so a rational fit to the same target
    needs on the order of hundreds of true solves rather than the tens of
    thousands qtci needed. That solve-count reduction is real, but only
    part of the story -- see aaatk/selfenergy_aaa.py's module docstring
    for the measured net wall-clock effect through the actual dc_current
    pipeline (modest for a cheap-per-solve 1D target, since evaluating the
    interpolant many times isn't free either; larger for an expensive-
    per-solve target), which is why dc_current uses this by default
    (selfenergy_method="aaa") but with a bounded build budget and a
    fallback to direct solves if that budget isn't enough to converge.

    When `ht` exposes `get_selfenergy_batch` (a Heterostructure and a
    LocalProbe both do), every candidate/validation round's true solves
    are routed through it -- the numba prange-parallel Sancho-Rubio
    iteration (transporttk.selfenergy.get_selfenergy_batch, greentk.rg.
    green_renormalization_jit_batch) instead of one Python-level call per
    energy -- via SelfenergyAAA's own `get_selfenergy_batch` argument.
    This is a pure speedup of the *build* (same solves, same rounds, same
    resulting fit -- see SelfenergyAAA.__init__'s docstring), not a change
    to the interpolant's accuracy or the number of true solves needed.

    If the two leads turn out to have the identical self-energy as a
    function of energy (checked empirically, see _leads_share_selfenergy
    -- a symmetric junction, e.g. the same physical lead on both sides of
    heterostructures.build), only ONE interpolant is actually built and
    `out[1] is out[0]` (the same object, not a copy) -- halving the build
    cost for that common case. Never true for a LocalProbe (lead 0 is the
    probe's own surface GF, lead 1 is the bulk sample-site GF it couples
    to -- different physics by construction), so this never risks handing
    a LocalProbe the wrong lead's self-energy.

    When both leads DO need independent builds, they run concurrently in
    two threads rather than one after the other: each build's actual work
    (the numba prange-parallel batched Sancho-Rubio solve above, and the
    SVD inside aaa()'s LAPACK call) releases the GIL, so two builds
    genuinely overlap instead of just interleaving Python bytecode -- the
    two SelfenergyAAA objects are fully independent (their own local
    `solved` cache, no shared mutable state), and the only shared object
    they both read from, `ht`, is not mutated by get_selfenergy/
    get_selfenergy_batch for a Heterostructure, and touches disjoint cache
    keys (keyed on `lead`) for a LocalProbe's optional reuse_selfenergy
    cache -- so this is safe with no locking needed."""
    ht = _prepare_bias_target(ht, delta)
    _check_supported(ht)
    if delta is None: delta = ht.delta
    dim = _prepare_system(ht)[3]
    erange = (nmax_max+1)*abs(voltage)
    from ..aaatk.selfenergy_aaa import SelfenergyAAA
    shared = _leads_share_selfenergy(ht, delta, erange)
    leads = (0,) if shared else (0, 1)

    def build_one(lead):
        def get_se(e, lead=lead): # default arg freezes the loop variable
            return ht.get_selfenergy(e, lead=lead, delta=delta,
                                     pristine=True, numba=True)
        get_se_batch = None
        if hasattr(ht, "get_selfenergy_batch"):
            def get_se_batch(es, lead=lead): # default arg freezes the loop variable
                return ht.get_selfenergy_batch(es, lead=lead, delta=delta,
                                                pristine=True)
        return SelfenergyAAA(get_se, dim, -erange, erange, delta,
                              tolerance=tolerance,
                              get_selfenergy_batch=get_se_batch, **kwargs)

    if len(leads) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=len(leads)) as ex:
            out = dict(zip(leads, ex.map(build_one, leads)))
    else:
        out = {leads[0]: build_one(leads[0])}
    if shared: out[1] = out[0]
    return out


def build_shared_selfenergy(ht, vmax, nmax_max=None, delta=None, dv=None,
                            temperature=0., tol=1e-3, **kwargs):
    """Build one aaatk.selfenergy_aaa.SelfenergyAAA interpolant per lead
    (see build_selfenergy_aaa), sized to cover every voltage magnitude up
    to `vmax` that an upcoming SWEEP of dc_current/didv calls could reach,
    for sharing across that whole sweep instead of each call independently
    building (and discarding) its own default fit.

    Returns None (never raises) if `ht` is not a Floquet-Keldysh-eligible
    junction (both leads, or a LocalProbe's probe+sample, superconducting
    -- see transporttk.didv._both_leads_superconducting), if it is a 2D
    junction, whose self-energies are those of its slices at each
    transverse momentum, or if the AAA fit doesn't converge within
    its default build budget; callers should fall back to their ordinary
    per-call default in either case, exactly like
    dc_current's own selfenergy_method="aaa" fallback contract. Otherwise
    returns the raw {0: interpolant, 1: interpolant} dict build_selfenergy_
    aaa itself returns -- pass it as the `selfenergy_qtci` kwarg to every
    dc_current/didv call in the sweep.

    `dv`, if the caller knows it will pass an explicit dv through to
    keldysh_didv (rather than keldysh_didv's own default dv formula), must
    be given here too: the window must cover every call's voltage+-dv, not
    just its voltage, or SelfenergyAAA -- which enforces no domain, only
    warns once -- would silently extrapolate for any call whose dv pushes
    it past vmax.
    `nmax_max`, `temperature` and `tol` are those of the calls. At a finite
    temperature a small voltage has more sidebands (thermal_nmax), up to
    the same energy, and the window covers it too.
    With dv=None (the common case) this takes keldysh_didv's own default,
    transporttk.didv.voltage_step, evaluated at the worst case (vmax itself),
    which safely covers every smaller voltage in the sweep too.

    This factors out the pattern kappa.py's _shared_selfenergy_for_branch
    originally grew for its own finite-temperature coupling/energy sweep
    (see that function, now a thin wrapper around this one); iv_curve and
    thermaldidv.finite_T_didv use it directly. It is worth doing even for
    a SINGLE finite_T_didv call: that call's own internal thermal
    quadrature alone was measured to make 147 independent didv evaluations
    (temp=0.02), each previously building and discarding its own fit --
    almost entirely redundant since all 147 share the same two leads and
    only need self-energies over one common, boundable energy window. A
    smaller-scale check sharing one build across just 8 independent
    energies (examples/transport-scale settings, nmax_max=6) still showed
    a ~1.65x wall-clock win even at that modest a multiplier; the payoff
    grows with sweep size since the fixed build cost amortizes further.
    The built interpolant is a small, plain-numpy-backed object (dict of
    SelfenergyAAA instances) that pickles cleanly through both stdlib
    pickle and the `multiprocess`/dill pickler pcall's worker pool uses,
    so it can be shared into parallel sweeps too, not just serial ones."""
    from ..transporttk.didv import _both_leads_superconducting, voltage_step
    if (getattr(ht, "dimensionality", 1) != 1
            or not _both_leads_superconducting(ht)):
        return None
    if delta is None: delta = ht.delta
    margin = dv if dv is not None else voltage_step(ht, vmax)
    vmax = vmax+margin
    if nmax_max is None:
        # up to 40 sidebands at the largest voltage, and as many as the
        # thermal window needs at every smaller one, which end at the same
        # energy
        nmax_max = largest_nmax(ht, vmax, temperature=temperature, tol=tol)
    shared = build_selfenergy_aaa(ht, vmax, nmax_max, delta=delta, **kwargs)
    if not all(s.converged for s in shared.values()):
        return None
    return shared


# Default composite-Gauss-Legendre design for `quadrature="fixed"` below:
# equal-width panels of ABSOLUTE width `_FIXED_QUAD_PANEL_WIDTH` (not a
# fixed panel COUNT -- see below for why that first design was rejected),
# each with a 16-point Gauss-Legendre rule, covering [0,|voltage|].
# `npanels = max(_FIXED_QUAD_MIN_PANELS, ceil(|voltage|/_FIXED_QUAD_PANEL_WIDTH))`
# so the node count scales with the domain size instead of staying fixed.
# The width is for a hopping of 1, and dc_current multiplies it by the one of
# the leads. It is at most _FIXED_QUAD_PANEL_PAIRING times the pairing of the
# leads, the ratio at the smallest pairing of the sweeps below, 0.1.
#
# Chosen empirically (see documentation/keldysh_sideband_decimation_plan.md
# for the fuller investigation this summarizes -- item 2b, "replace the
# adaptive quasienergy quadrature with a fixed deterministic node set") in
# two stages:
#
# 1. A first design with a FIXED panel COUNT (60 panels regardless of
#    voltage, order 16, ~960 nodes always -- panel width ~0.0092, close to
#    this constant) was validated for ACCURACY against a sweep spanning
#    delta_sc in {0.1,0.3}, transparency in {0.3,0.6,1.0}, voltage in
#    {0.05,...,1.0} (both SC-SC and normal-normal junctions, 33/33 cases
#    within 4e-4 of adaptive quad), plus three robustness sweeps holding
#    one quantity fixed at a time: panel/singularity phase alignment
#    (voltage scanned across a full panel width at fixed delta_sc/
#    transparency/nmax -- worst relative error ~4e-4 over the period, the
#    binding accuracy constraint, since a fixed uniform grid cannot choose
#    where its panel boundaries fall relative to the delta_sc-mod-voltage
#    gap-edge feature); nmax (6 to 64 -- relative error flat to <1e-8
#    variation, so the node set does not need to depend on nmax); and
#    ht.delta broadening (1e-3 down to 1e-6 -- relative error saturates
#    rather than growing, confirming the dominant error is resolving the
#    singularity's algebraic tail at the panel-width scale, not its narrow
#    core, so the design does not degrade for a smaller delta). All three
#    are evidence for why a panel-width-scaled design should generalize,
#    not a re-run against the exact constant below.
#
# 2. That fixed-count design was then rejected on COST, not accuracy:
#    since node count does not shrink for a small |voltage|, it made the
#    doc's own deep-subgap representative case (voltage=0.1*delta_sc,
#    where "adaptive" needs very few quadrature points because the
#    integration domain itself is tiny) ~20x SLOWER than "adaptive" per
#    dc_current call, and a cheap normal-normal case ~31x slower --
#    regressions on exactly the cases this whole optimization effort
#    targets. Scaling panel count with |voltage| (the design actually
#    shipped here) fixes the small-voltage blowup: re-validated on the
#    same 33-case sweep plus one de-commensurated doc-case voltage (34/34
#    within 6e-4 of adaptive quad, worst case delta_sc=0.1/transparency=
#    0.3/voltage=0.15, a ~1.7x margin), and a clean (uncontended) wall-
#    clock benchmark of dc_current itself (selfenergy_method="direct")
#    gave: ~1.4x slower on the deep-subgap case (down from ~20x), ~1.9x
#    slower on the hardest SC-SC case in the sweep, and ~45x slower on the
#    cheap normal-normal case (a normal junction has no gap-edge
#    singularity at all, so a grid sized to resolve one is pure overkill
#    there, and telling the two apart at runtime would require inspecting
#    the pairing -- the gap-introspection this design deliberately avoids;
#    this regression is a design boundary, not a tuning miss). See the
#    plan doc for the full per-case node-count and wall-clock comparison
#    of both designs, and dc_current's own `quadrature` docstring for the
#    `keldysh_didv` finite-difference amplification check.
_FIXED_QUAD_PANEL_WIDTH = 0.006
_FIXED_QUAD_PANEL_PAIRING = 0.06
_FIXED_QUAD_MIN_PANELS = 6
_FIXED_QUAD_ORDER = 16

# Relative tolerance of the adaptive quasienergy integral at the default
# tol. A tighter tol of dc_current tightens it to tol, a looser one does
# not loosen it (see `_quadrature_epsrel`).
_QUAD_EPSREL = 1e-3
# A voltage below this one, in units of the smallest hopping of the leads, is
# the rounding of zero
_ZERO_VOLTAGE = 1e-14
# Its absolute tolerance, in units of the voltage (see `_quadrature_epsabs`)
_QUAD_EPSABS = 1e-12


def _quadrature_epsabs(voltage):
    """Absolute tolerance of the quasienergy integral, a current that
    corresponds to a conductance of 1e-12. The current of a weak link is
    small by itself, so the relative tolerance has to be the one that
    ends the integral, and this is only the floor for a current that is
    zero: the roundoff of the integrand is a few 1e-15 between decoupled
    leads. In units of the voltage it does not depend on the unit of
    energy."""
    return _QUAD_EPSABS*abs(voltage)


def _quadrature_epsrel(tol):
    """Relative tolerance of the adaptive quasienergy integral for a
    dc_current called with `tol`: min(1e-3, tol). The default tol=1e-3
    gives exactly the 1e-3 used before the two were tied, so the default
    call is unchanged, and a loose tol (1e-2 or 5e-2, used for cheap
    sweeps) keeps 1e-3 instead of an integral looser than before."""
    return min(_QUAD_EPSREL, tol)


@lru_cache(maxsize=8)
def _gauss_legendre_rule(order):
    """np.polynomial.legendre.leggauss(order), memoized -- called once per
    (order) the first time `_fixed_quasienergy_nodes` needs it, not
    recomputed on every dc_current call."""
    return np.polynomial.legendre.leggauss(order)


def _fixed_quasienergy_nodes(voltage, panel_width=_FIXED_QUAD_PANEL_WIDTH,
                              min_panels=_FIXED_QUAD_MIN_PANELS,
                              order=_FIXED_QUAD_ORDER):
    """Deterministic composite Gauss-Legendre quadrature nodes and weights
    covering [0, |voltage|], the same domain `dc_current`'s adaptive
    scipy.integrate.quad call integrates current_integrand over:
    `npanels = max(min_panels, ceil(|voltage|/panel_width))` equal-width
    panels, each with its own `order`-point Gauss-Legendre rule. A pure
    function of `(voltage, panel_width, min_panels, order)` only -- NOT of
    nmax, of the integrand's values, or of anything about `ht` (e.g. no
    lead-gap lookup) -- so the exact same node set is visited every time
    `dc_current` is called at the same voltage, satisfying the hard
    determinism requirement `quadrature="fixed"` exists for (see
    documentation/keldysh_sideband_decimation_plan.md): no per-call
    adaptive refinement, and (unlike scipy.integrate.quad's adaptive
    subdivision, whose node set can differ across nmax steps of the same
    dc_current call) identical nodes at every nmax the caller's adaptive
    sideband loop visits. On the selfenergy_method="direct" path (where
    _batch_lead_selfenergy's dict cache is actually consulted -- "aaa" bypasses
    it via interp.call_batch), this means every nmax step after the first
    re-visits nodes already in that cache, where adaptive quad's per-step
    subdivision can land on different nodes and re-solve them instead;
    both quadratures' caches are already live across the whole dc_current
    call regardless, so the difference is hit RATE, not whether caching
    happens at all. This is a plausible structural difference, not a
    measured one -- the wall-clock benchmarks in dc_current's own
    `quadrature` docstring show "fixed" slower overall despite it.

    Returns (nodes, weights) as flat (npanels*order,) arrays; the integral
    is `float(np.dot(weights, f(nodes)))` for whatever integrand `f`."""
    x, w = _gauss_legendre_rule(order)
    V = abs(voltage)
    npanels = max(min_panels, int(np.ceil(V/panel_width)))
    edges = np.linspace(0., V, npanels+1)
    half = 0.5*(edges[1:]-edges[:-1])  # constant, all panels equal width
    mid = 0.5*(edges[1:]+edges[:-1])
    nodes = (mid[:, None] + half[:, None]*x[None, :]).ravel()
    weights = (half[:, None]*w[None, :]).ravel()
    return nodes, weights


def _gauss_legendre_batch(f, vmax, order):
    """The integral of f over [0,vmax] with one Gauss-Legendre rule"""
    x, w = _gauss_legendre_rule(order)
    return 0.5*vmax*float(np.dot(w, f(0.5*vmax*(x+1.))))


def _smooth_quad_batch(f, vmax, epsrel, epsabs):
    """The integral over [0,vmax] of a function that is smooth on this
    interval, with the Gauss-Legendre rules of 4, 8 and 16 points, or None
    if they do not converge. A narrow level between the points can make two
    short rules agree by accident, so the three have to agree, the last two
    ten times better than the error epsrel. The rule of 8 points is then
    enough for this function."""
    v4, v8, v16 = [_gauss_legendre_batch(f, vmax, n) for n in (4, 8, 16)]
    if (abs(v8-v4) <= max(epsrel*abs(v16), epsabs)
            and abs(v16-v8) <= max(0.1*epsrel*abs(v16), epsabs)):
        return v16
    return None


def dc_current(ht, voltage, nmax=6, nmax_max=None, tol=1e-3, temperature=0.,
               delta=None, min_consecutive=2, selfenergy_qtci=None,
               selfenergy_method="direct", nmax_growth=1.5,
               fixed_nmax=None, return_nmax=False, quadrature="adaptive",
               quad_panel_width=None,
               quad_min_panels=_FIXED_QUAD_MIN_PANELS,
               quad_order=_FIXED_QUAD_ORDER):
    """Time-averaged (DC) current through a two-terminal junction under a
    bias `voltage`, computed with the Floquet-Keldysh formalism of
    San-Jose, Cayao, Prada, Aguado, NJP 15, 075019 (2013). The junction is
    a two-lead heterostructure with one-dimensional leads, normal or
    superconducting (normal ones are written in the Nambu basis here), with or
    without an explicit central region (heterostructures.build(h1,h2),
    build(h1,h2,central=[...]) or h.get_central_heterostructure(), the last two
    solved by the dense Floquet inversion), or a LocalProbe (probe tip weakly
    coupled to a single site of a bulk sample) whose probe and sample are
    both superconducting.

    `delta` is the broadening, by default the one of the junction. For a
    LocalProbe it is the broadening of the probe, of the sample and of the
    Floquet sites, as LocalProbe(...,delta=delta).

    The current is the charge leaving the left side (the left lead, or the
    probe of a LocalProbe, with every central cell and the condensate of
    all of them) through the biased
    bond, the one next to the right lead. A pairing on that bond has the
    phase and gives the charge of the condensate of the lead it comes from,
    see the comment at the top of floquet.py. With a superconducting central
    cell under a normal left lead, the current at the bond includes what the
    pairing of that cell takes.

    The number of Floquet sidebands is increased adaptively (as in the
    paper) until the result changes by less than `tol` for
    `min_consecutive` sideband increments in a row, capped at `nmax_max`
    to guarantee termination (a warning is issued if the cap is hit
    before convergence). The cap is 40 by default at zero temperature. At a
    finite `temperature` the sidebands have to reach the quasiparticles
    above the gap, so the number starts at the one of thermal_nmax,
    (gap+7*temperature)/voltage for the default `tol`, and the default cap
    is four times that if it is above 40. The cost grows as one over the
    voltage, about a thousand sidebands at a hundredth of the gap, and a
    voltage that needs more than 5000 of them, or more than 40 with a
    central region, whose cost is cubic, raises. An explicit `nmax_max` is
    used as given, with the warning when it does not reach that energy.
    Requiring more than one consecutive agreeing
    step (rather than just the last pair) guards against sub-gap
    energies where the integral is not monotonic in nmax -- confirmed to
    dip through a near-zero crossing and even change sign before
    settling, which can otherwise make a single lucky pair of nearby
    values look converged while the sequence is still far from its true
    limit (observed: nmax=60->62 already satisfies tol=1e-3 on its own,
    while the true limit only stabilizes to machine precision by
    nmax~64).

    `nmax_growth` (default 1.5) grows each step geometrically
    (`nmax = max(nmax+2, ceil(nmax*nmax_growth))`) instead of a fixed
    `nmax += 2`: since `_floquet_green_functions` re-solves the whole
    `2*nmax+1`-site chain from scratch at every step (no incremental
    reuse across nmax -- see documentation/
    keldysh_sideband_decimation_plan.md for why that idea was
    investigated and shelved), a fixed increment makes the total
    resolved-chain-size summed over every step scale like nmax_max^2 (a
    deep-subgap case needing nmax~64 was measured to redo ~16x the work
    of a single nmax=64 solve). Geometric growth cuts that to a small
    constant factor (~3x for the same case) by visiting O(log nmax_max)
    steps instead of O(nmax_max) -- at the cost of coarser sampling of
    the nmax->current curve, which is not a robustness regression: the
    min_consecutive agreement check (previous paragraph) is if anything a
    *stronger* test of true convergence with widely-spaced steps, since a
    coincidental near-agreement between two nearby, small-Delta-nmax
    values (the failure mode min_consecutive guards against) is far less
    likely between two much-more-different windows. Pass nmax_growth<=1
    to recover the old fixed +=2 stepping exactly.

    `selfenergy_method` picks how lead self-energies are obtained:
    "direct" (default) solves Sancho-Rubio/bloch_selfenergy from scratch
    at every one of the (tens of thousands of) distinct (lead,energy)
    pairs the adaptive sideband sweep visits -- unconditionally correct,
    at the cost of not reusing work across nearby energies.

    "aaa" instead builds one aaatk.selfenergy_aaa.SelfenergyAAA
    interpolant per lead internally (see build_selfenergy_aaa), covering
    this call's voltage/nmax_max window, and evaluates that instead of
    solving from scratch at every energy -- a real speedup for a
    cheap-per-solve target like a 1D Sancho-Rubio self-energy (roughly
    break-even to ~40% faster for a single call, more when the
    interpolant is shared across several calls, e.g. keldysh_didv's
    finite difference or an iv_curve sweep -- see aaatk/selfenergy_aaa.py's
    module docstring for the performance measurements). NOT the default:
    documentation/keldysh_sideband_decimation_plan.md's "shared-nmax
    finite difference" update found a real accuracy gap (up to ~10%
    relative error in the current, growing with the sideband window
    size/nmax_max in the pre-fix implementation), root-caused in
    documentation/keldysh_aaa_selfenergy_accuracy_plan.md to
    under-resolved candidate points -- both at a lead's own gap-edge
    singularities and, more importantly for the current-error trend,
    across the fit's broader "bulk" domain -- NOT error compounding
    through the RGF chain (measured directly to attenuate, not amplify,
    a local self-energy error). SelfenergyAAA's held-out validation was
    itself confined to points near existing candidates and so did not
    detect this; both the validation sampling and the grid-refinement
    strategy were fixed accordingly (see that document's update log and
    `aaatk/selfenergy_aaa.py`'s `_refine_grid`). Still opt-in: even with
    the fix, a `converged=True` fit is only as good as `tolerance` for the
    specific system/parameters it was built for, and a hard enough target
    can still legitimately report `converged=False` (safe fallback to
    "direct" happens automatically in that case, see below) rather than
    ship a wrong answer.

    `selfenergy_qtci`, if given explicitly, overrides `selfenergy_method`
    entirely: pass a {lead: interpolant} dict (from build_selfenergy_aaa
    or build_selfenergy_qtci) built to cover at least this call's
    voltage/nmax_max, to reuse one interpolant across several dc_current
    calls instead of each one building (and immediately discarding) its
    own.

    A wide sideband window (large nmax_max/voltage packing many Andreev/
    MAR resonances into the interpolated energy range) can need enough
    AAA support points that a single, not-reused dc_current call breaks
    even with -- or even loses to -- direct per-energy solves; the
    interpolant built automatically here therefore uses a deliberately
    modest budget (build_selfenergy_aaa's defaults), and if either lead's
    fit doesn't converge within that budget, this call falls back to
    `selfenergy_method="direct"` rather than paying for an expensive,
    possibly-losing build. A caller that KNOWS it will reuse the
    interpolant across many calls (e.g. an iv_curve sweep) should build
    one explicitly with a larger budget (build_selfenergy_aaa(...,
    ncand_max=...)) and pass it as `selfenergy_qtci` instead of relying on
    this automatic, single-call-sized default.

    `fixed_nmax`, if given, skips the adaptive nmax search entirely and
    solves the chain once at exactly this nmax (nmax/nmax_max/
    min_consecutive/nmax_growth are ignored, and `tol` only sets the
    tolerance of the quasienergy integral, see below). For sharing across a
    finite-difference pair (see transporttk.didv.keldysh_didv): the two
    biases differ by only `2*dv` (~1-2% of voltage), so their converged
    nmax is almost always identical, and same-nmax differencing also
    cancels systematic truncation error that the adaptive loop's own
    tol/min_consecutive guard does not otherwise control for.

    `return_nmax=True` returns `(current, nmax)` instead of just
    `current` -- `nmax` is the converged (or fixed_nmax's own) value,
    meant to be fed into a following call's `fixed_nmax`.

    `quadrature` picks how the outer quasienergy integral over
    `[0,|voltage|]` (the paper's Floquet-zone integral, evaluated once per
    adaptive-nmax step) is carried out. `"adaptive"` (default) uses
    `keldyshtk.quadrature.adaptive_quad_batch`: the same 21-point
    Gauss-Kronrod rule with the same embedded QUADPACK error estimator
    `scipy.integrate.quad` uses, at the same tolerance (`limit=50,
    epsrel=min(1e-3,tol), epsabs=1e-12*|voltage|`), but with the refinement loop
    restructured so that every panel awaiting evaluation in a round is
    evaluated in ONE batched `current_integrand_batch` call instead of one
    scalar Python callback per node. Its node set can differ across nmax
    steps of the same call and is not reproducible without re-running the
    exact same call (use `"fixed"` if you need determinism).
    At a voltage up to the temperature the integrand is often smooth, and
    then short Gauss-Legendre rules replace this one (`_smooth_quad_batch`,
    28 points until the sidebands reach the gap, and 8 at the next ones).

    `"adaptive_scipy"` is the previous implementation -- a literal
    `scipy.integrate.quad(current_integrand, ...)` with a scalar callback --
    kept as the reference the batched rule is validated against
    (tests/keldysh/test_adaptive_quad_batch.py), not as a mode to pick for
    its own sake.

    Batching the adaptive rule is a pure cost change: it visits essentially
    the same nodes (measured node counts, batched vs scipy, summed over a
    whole dc_current call's adaptive-nmax loop: 630 vs 588 on the
    deep-subgap case, 1197 vs 1197 on the hardest SC-SC case, 3906 vs 3906
    on the worst-accuracy case, and 84 vs 210 on a normal-normal junction
    where the batched rule's per-round panel selection happens to accept
    earlier) while collapsing those hundreds-to-thousands of scalar
    dispatches into 4-54 batched ones. Returned currents matched the scipy
    path to 0.0/2.5e-16/3.5e-16 relative on the three SC-SC cases and
    1.5e-6 on the normal-normal one. Wall clock (median of 5 uncontended
    runs each, `selfenergy_method="direct"`, numba warmed): 4.312s->1.175s
    (3.67x) deep-subgap, 8.501s->1.768s (4.81x) hardest SC-SC,
    21.293s->6.063s (3.51x) worst-accuracy, 0.752s->0.111s (6.80x)
    normal-normal. Unlike `"fixed"` (below), this wins on every case shape
    benchmarked, which is why it is the default rather than opt-in.

    Those node counts and timings predate the confirmation level of
    `adaptive_quad_batch` (a panel is accepted only once its parent's
    estimate agrees with it, see its docstring), added after a gap-edge
    panel of a LocalProbe between two superconductors was accepted on a
    coincidental Gauss-Kronrod estimate and halved one point of a dI/dV
    curve. With it the same calls take 1428 nodes on the deep-subgap case
    (from 630), 5418 on the worst-accuracy case (from 3906) and 252 on the
    normal-normal junction (from 84), the currents moving by 7e-4, 5e-8
    and 2e-6 relative.

    The relative tolerance of the quasienergy integral follows `tol`:
    epsrel=min(1e-3,tol) (`_quadrature_epsrel`), for "adaptive" and
    "adaptive_scipy" alike; "fixed" has no tolerance and ignores it. The
    default tol=1e-3 gives the 1e-3 used before the two were tied, so the
    default call returns the same numbers bit for bit, and a looser tol
    keeps 1e-3. Before, the integral stayed at 1e-3 for any tol, and a
    tight tol only tightened the sideband loop. Measured at fixed nmax
    against a fine composite Gauss-Legendre reference, the error of the
    finite-difference dI/dV of `keldysh_didv` at epsrel=1e-3, 1e-4 and
    1e-5 was 4.5e-5, 7e-6 and 2e-7 on the normal-normal junction (126,
    210 and 336 nodes for the pair of currents) and 4.6e-5, 1.2e-6 and
    1.1e-6 on the STM tip of the user guide (1302, 1554 and 1848 nodes).
    The SC-SC cases were already at 1e-6 or below at 1e-3. The absolute
    floor epsabs=1e-12*|voltage| and the 50-panel limit do not follow
    `tol`. The floor only ends the integral of a current that is zero up
    to roundoff: the current of a weak link, 1e-8 or less, is converged to
    the relative tolerance like any other. When the panel limit is
    reached a warning says so.

    As with `"fixed"`, the `prange` parallelism inside the batched chain
    solver only delivers multi-threaded scaling in a single-process call:
    inside a `parallel.pcall` worker, `parallel.set_num_threads()` clamps
    numba to one thread per worker, so the win there comes only from the
    reduced dispatch count (still real -- that was the larger share).

    `"fixed"` instead uses a deterministic composite Gauss-Legendre rule
    (`_fixed_quasienergy_nodes`): equal-width panels of width
    `quad_panel_width` over `[0,|voltage|]` (at least `quad_min_panels` of
    them), each with its own `quad_order`-point Gauss-Legendre rule --
    defaulting to panel_width=0.006 times the largest hopping of the leads
    and at most 0.06 times their pairing, min_panels=6, order=16, so
    for a hopping of 1 e.g. |voltage|=0.55 uses 92 panels (1472 nodes) while |voltage|=0.03 uses
    the 6-panel floor (96 nodes); see `_FIXED_QUAD_PANEL_WIDTH`'s own
    comment for how this was chosen (and why panel width, not a fixed
    panel COUNT, is what scales with voltage). The node set is a pure
    function of `voltage` (and `quad_panel_width`/`quad_min_panels`/
    `quad_order`) only: identical across every nmax the adaptive sideband
    loop visits within one call, and reproducible call-to-call with no
    dependence on the integrand's runtime values -- what makes item 2c's
    batched-solver work (`current_integrand_batch`, see below) possible,
    since it needs the full node set in advance. Validated (documentation/
    keldysh_sideband_decimation_plan.md) to agree with "adaptive" to
    within its own epsrel=1e-3 tolerance (typically much better, ~1e-4 to
    1e-9; worst case over a 34-point sweep of SC-SC and normal-normal
    junctions, delta_sc in {0.1,0.3}, transparency in {0.3,0.6,1.0},
    voltage in {0.05,...,1.0}, was 5.8e-4, a ~1.7x margin). Robustness to
    nmax (6 to 64, flat to <1e-8 variation) and to the self-energy
    broadening `delta` (1e-3 to 1e-6, saturating rather than growing) was
    established on an earlier fixed-PANEL-COUNT design that shares this
    one's panel/order mechanism but not its exact width constant (see
    `_FIXED_QUAD_PANEL_WIDTH`'s comment for why panel width, not count,
    was the fix that shipped) -- supporting evidence for why the design
    should generalize, not a re-run of those two sweeps against this exact
    constant.

    NOT the default. Every quasienergy node's chain solve is now batched
    over a leading node axis (`current_integrand_batch` ->
    `_floquet_flow_batch` -> `_assemble_chain_batch_jit`/
    `_rgf_chain_batch_jit`, one numba `prange` call across nodes instead of
    one Python callback per node -- item 2c of documentation/
    keldysh_sideband_decimation_plan.md) rather than the one-callback-per-
    quad-evaluation loop item 2b originally shipped this mode with, solved
    in node chunks (`current_integrand_batch`'s `chunk_size`, default
    `_BATCH_CHUNK_NODES`) to bound peak memory rather than materializing
    every quadrature node's chain arrays at once. Batched per-node
    integrand values were checked bit-identical to the pre-batching
    per-node loop, and independent of `chunk_size`, in
    tests/keldysh/test_batched_fixed_quadrature.py.

    Speed, measured together (old per-node loop vs new batched-and-chunked
    vs "adaptive", same run, `selfenergy_method="direct"`, median of 5
    uncontended runs each -- the three numbers must come from one
    measurement session to be comparable; item 2b's own "fixed" vs
    "adaptive" ratios recorded elsewhere in this docstring/the plan doc do
    NOT reproduce under this session's load, e.g. its ~45x normal-normal
    slowdown measured ~8x here even before batching, so treat the two
    sessions' numbers as separate data points, not a single before/after
    series): on the doc's deep-subgap case, old-fixed 0.757s -> new-fixed
    0.606s (1.25x) vs adaptive's own 0.920s in the same run -- fixed is now
    faster than adaptive here. On the hardest SC-SC case in the validation
    sweep, old-fixed 5.566s -> new-fixed 1.466s (3.80x) vs adaptive's
    1.068s -- batching closes nearly all of the gap, fixed now ~1.4x
    slower. On a cheap normal-normal case (no gap-edge singularity, so
    "adaptive" solves it with as few as 21 points while "fixed" still pays
    for its full voltage-scaled panel count), old-fixed 1.726s -> new-fixed
    1.195s (1.44x) vs adaptive's 0.211s -- still ~5.7x slower, a real,
    structural gap for that case (telling it apart from a singular one at
    runtime would mean inspecting the pairing -- exactly the gap-
    introspection this design deliberately avoids), not a batching
    shortfall. Net: "fixed" is no longer a clear wall-clock loss on every
    case the way it was pre-batching, but "adaptive" (the default) remains
    faster on the normal-junction and hardest-SC-SC cases, so there is
    still no case where switching away from the default is a clear win by
    itself; "fixed"+batching mainly exists as infrastructure (a
    deterministic, cacheable node set) for callers that need
    reproducibility across calls, not as a general speed upgrade. A
    `keldysh_didv` finite-difference check on the deep-subgap case still
    found "fixed" and "adaptive" agreeing to 2.0e-4 relative in the
    resulting dI/dV -- no blow-up.

    The `prange` parallelism inside `_assemble_chain_batch_jit`/
    `_rgf_chain_batch_jit` only helps when numba can actually use multiple
    threads: inside a `parallel.pcall` worker (e.g. `iv_curve` with
    `cores>1`), `parallel.set_num_threads()` clamps numba to 1 thread per
    worker to avoid oversubscription, so the batching's speedup there comes
    only from fewer Python/numba dispatch round trips (still real, since
    that was a meaningful share of the old per-node-loop cost), not from
    the multi-threaded scaling the single-process benchmarks above show.

    `quad_panel_width`/`quad_min_panels`/`quad_order` are exposed for
    tuning/testing that node set, not meant to be hand-tuned per call."""
    from ..transporttk.smatrix import lead_units
    # a voltage of an array through zero can be zero only to rounding
    if abs(voltage) <= _ZERO_VOLTAGE*np.min(lead_units(ht)):
        return (0.0, nmax) if return_nmax else 0.0
    if selfenergy_qtci is None and selfenergy_method == "aaa":
        largest = (fixed_nmax if fixed_nmax is not None else
                   largest_nmax(ht, voltage, nmax_max, temperature, tol))
        selfenergy_qtci = build_selfenergy_aaa(ht, voltage, largest, delta=delta)
        if not all(s.converged for s in selfenergy_qtci.values()):
            selfenergy_qtci = None  # fall back to direct per-energy solves
    elif selfenergy_qtci is None and selfenergy_method != "direct":
        raise ValueError("selfenergy_method must be 'aaa' or 'direct', "
                          f"got {selfenergy_method!r}")
    ht = _prepare_bias_target(ht, delta)
    _check_supported(ht)
    if delta is None:
        delta = ht.delta
    tauz = _charge_operator(ht)
    cache = {}
    # _prepare_system(ht) only depends on ht (never on quasienergy, nmax or
    # voltage) but current_integrand is called once per quadrature point
    # below (tens to hundreds of times per dc_current call, across the
    # adaptive nmax loop too) -- compute it once here instead of redoing
    # the electron/hole-projector and local-Hamiltonian extraction work on
    # every single evaluation.
    system = _prepare_system(ht)
    # Same rationale as `system` above, one level down: chain_consts only
    # depends on `system`, not on quasienergy/nmax, but _floquet_green_
    # functions is called once per quadrature point x adaptive-nmax step.
    chain_consts = _prepare_chain_consts(system)

    if quadrature not in ("adaptive", "fixed", "adaptive_scipy"):
        raise ValueError("quadrature must be 'adaptive', 'fixed' or "
                          f"'adaptive_scipy', got {quadrature!r}")

    epsrel = _quadrature_epsrel(tol)
    epsabs = _quadrature_epsabs(voltage)
    if quad_panel_width is None: # in the units of the leads
        from ..transporttk.didv import smallest_scale
        quad_panel_width = smallest_scale(ht,_FIXED_QUAD_PANEL_WIDTH,
                _FIXED_QUAD_PANEL_PAIRING)

    # The sidebands sample the energies with the step V. When it is finer than
    # the thermal window, their sum can be a smooth function on [0,V], which the
    # first integrals find out. Before the sidebands reach the gap it can look
    # smooth only because the gap edges are missing, so there it stays open
    smooth = None if abs(voltage) <= temperature else False
    gap = _pairing_bound(ht)

    def integral(nmax):
        nonlocal smooth
        if quadrature == "fixed":
            nodes, weights = _fixed_quasienergy_nodes(
                voltage, panel_width=quad_panel_width,
                min_panels=quad_min_panels, order=quad_order)
            vals = current_integrand_batch(
                ht, voltage, nodes, nmax, tauz, delta=delta,
                temperature=temperature, cache=cache, system=system,
                selfenergy_qtci=selfenergy_qtci, chain_consts=chain_consts)
            return float(np.dot(weights, vals))
        if quadrature == "adaptive":
            fb = lambda es: current_integrand_batch(
                ht, voltage, es, nmax, tauz, delta=delta,
                temperature=temperature, cache=cache, system=system,
                selfenergy_qtci=selfenergy_qtci, chain_consts=chain_consts)
            if smooth: # known from fewer sidebands
                return _gauss_legendre_batch(fb, abs(voltage), 8)
            if smooth is None:
                val = _smooth_quad_batch(fb, abs(voltage), epsrel, epsabs)
                if val is None: smooth = False
                else:
                    if nmax*abs(voltage) > gap: smooth = True
                    return val
            # epsrel/epsabs/limit deliberately mirror the scipy.integrate.
            # quad call below
            val, _, info = adaptive_quad_batch(
                fb, 0., abs(voltage), epsrel=epsrel, epsabs=epsabs, limit=50,
                full_output=True)
            if not info["converged"]:
                # scipy.integrate.quad raised its own IntegrationWarning
                # here; keep the signal rather than silently returning an
                # under-refined integral.
                warnings.warn(
                    "keldysh.dc_current: the quasienergy quadrature hit its "
                    f"{info['npanels']}-panel limit without reaching "
                    f"epsrel={epsrel} at voltage={voltage}, nmax={nmax}")
            return val
        f = lambda e: current_integrand(ht, voltage, e, nmax, tauz,
                                         delta=delta, temperature=temperature,
                                         cache=cache, system=system,
                                         selfenergy_qtci=selfenergy_qtci,
                                         chain_consts=chain_consts)
        val, _ = quad(f, 0., abs(voltage), limit=50, epsrel=epsrel,
                      epsabs=epsabs)
        return val

    if fixed_nmax is not None:
        prev = integral(fixed_nmax)
        return (prev, fixed_nmax) if return_nmax else prev

    thermal = thermal_nmax(ht, voltage, temperature, tol=tol)
    nmax_max = largest_nmax(ht, voltage, nmax_max, temperature, tol)
    # the quasiparticles above the gap enter only when the sidebands reach
    # them, and before that the current looks converged
    nmax = max(nmax, min(thermal, nmax_max))
    prev = integral(nmax)
    streak = 0
    converged = False
    while nmax < nmax_max:
        nmax = min(nmax_max, max(nmax+2, int(np.ceil(nmax*nmax_growth))))
        cur = integral(nmax)
        # a change below the absolute error of the integral is roundoff
        same = abs(cur-prev) <= max(tol*max(abs(cur), abs(prev)), epsabs)
        streak = streak+1 if same else 0
        prev = cur
        if streak >= min_consecutive:
            converged = True
            break
    if not converged:
        warnings.warn(
            f"keldysh.dc_current: sidebands did not converge to tol={tol} "
            f"by nmax_max={nmax_max} at voltage={voltage}; result may be "
            "inaccurate, try a larger nmax_max"
            + (f", at least {thermal} to reach the thermal quasiparticles"
               if thermal > nmax_max else ""))
    return (prev, nmax) if return_nmax else prev


def iv_curve(ht, voltages, **kwargs):
    """Convenience wrapper: dc_current evaluated over an array of voltages,
    in parallel (see parallel.pcall).

    Unlike a single dc_current call (whose own default is
    selfenergy_method="direct" -- see its docstring for the AAA accuracy
    gap this used to raise, since fixed), a voltage sweep is exactly the
    workload the AAA fit's build cost (7-31s) is meant to amortize: this
    builds one shared AAA self-energy interpolant up front
    (build_shared_selfenergy), sized to cover every voltage in
    `voltages`, and reuses it for every dc_current call in the sweep
    instead of each call independently building (and discarding) its
    own -- so "aaa" is the default HERE, opposite of dc_current's own
    default, unless the caller explicitly passes selfenergy_method=
    "direct" to opt back out. Skipped if the caller already passed
    selfenergy_qtci explicitly (an explicit opt-out, so building a shared
    fit here would silently override the caller's own choice), or if the
    shared fit doesn't converge within budget (falls back to "direct"
    automatically, same safe-fallback contract as a plain dc_current
    call)."""
    from ..parallel import pcall
    if ("selfenergy_qtci" not in kwargs
            and kwargs.get("selfenergy_method", "aaa") == "aaa"
            and len(voltages)):
        vmax = max(abs(v) for v in voltages)
        window = {k: kwargs[k] for k in ("nmax_max", "delta", "temperature",
                                         "tol") if k in kwargs}
        shared = build_shared_selfenergy(ht, vmax, **window)
        if shared is not None:
            kwargs["selfenergy_qtci"] = shared
    return np.array(pcall(lambda v: dc_current(ht, v, **kwargs), voltages))
