# JAX-differentiable counterpart of scftk/densitydensity.py
#
# Same physical model (density-density mean field) as the numpy/numba
# engine in densitydensity.py, but the one-SCF-step map
#     mf_vector -> mf_vector_new
# is a pure, differentiable JAX function. That lets a genuine Newton
# solver (jax.jacfwd of the fixed-point residual) drive the self
# consistency condition to zero, instead of only linear mixing.
#
# Deliberately narrower in scope than densitydensity.py:
#  - normal (density-density) mean field only, no anomalous/BdG (has_eh) part
#  - no krylov/anderson/broyden1/linear scipy.optimize solvers
#  - no callback_h/callback_dm/callback_mf hooks
#  - a target filling IS supported by solver="newton": rather than resolving
#    mu(filling) with a numpy sort/root-find outside the trace (which would
#    break jax.jacfwd), mu is computed *inside* the trace each step by
#    mu_for_filling: the midpoint between the n_occ_total-th and
#    (n_occ_total+1)-th eigenvalue when that already holds n_occ_total
#    electrons at T (a gap), otherwise the root of the smeared count (the
#    cut falls inside a degenerate multiplet) - differentiable either way
#  - occupations always use a finite smearing temperature T (default 1e-4),
#    because the step must be differentiable and a step-function occupation
#    is not; T=0/None silently falls back to the default rather than
#    erroring. Degenerate levels are not a problem: the density matrix is
#    differentiated through fermi_projector, not through eigh's eigenvectors
#
# solver="newton"/"fsolve" do NOT scale to large systems: the mean field is
# parameterized as a dense vector of every entry of every mf[direction]
# matrix (no attempt to exploit physical sparsity), so for norb orbitals
# the Jacobian is O(norb^2) x O(norb^2), and jax.jacfwd builds it with
# O(norb^2) forward passes each doing an O(norb^3) batched eigh - a steep
# polynomial blowup. Measured on a 1D chain (V1 interaction, nk=8): 16
# orbitals took ~7s for 3 Newton iterations; 32 orbitals did not finish 3
# iterations in 280s. solver="fixed_point" has no such issue (it's a plain
# jitted forward pass per iteration, same asymptotic cost per iteration as
# the numpy engine) - e.g. it converged a 100-orbital, mu-fixed chain in
# 140 iterations / 3.7s, about 2x faster than the numpy engine's 7.2s for
# the same problem. Use solver="newton"/"fsolve" only for small systems
# (roughly dimer-to-tens-of-orbitals); for anything larger, use
# solver="fixed_point" regardless of whether the differentiability of
# Newton/fsolve would otherwise be preferred.
#
# solver="fsolve" wraps scipy.optimize.fsolve (MINPACK hybrj) with the same
# jax.jacfwd Jacobian as fprime, as an alternative globalization strategy to
# the hand-rolled backtracking Newton above - see fsolve_solve's docstring
# for how to check (via infodict['njev'] vs ['nfev']) whether it reuses
# Broyden updates of the Jacobian instead of rebuilding it every iteration.
#
# It does: on a 4-orbital problem njev=1 for nfev=16 (a single Jacobian,
# Broyden-updated for the rest) - but this does NOT fix the scaling problem,
# because the cost of building the Jacobian even once is already what's
# expensive (see above), and Broyden reuse only reduces the *count* of
# rebuilds, not their individual cost. Measured on the same 1D chain: 20
# orbitals converged in 53s with njev=4 (~13s/build); 32 orbitals did not
# finish even a couple of builds in 200s. So solver="fsolve" has roughly the
# same practical ceiling as solver="newton" (tens of orbitals, not ~100) -
# reaching ~100 orbitals with any Jacobian-based solver here would need a
# matrix-free approach (e.g. jax.jvp Jacobian-vector products feeding
# scipy.optimize.newton_krylov, never forming the dense O(norb^2)x O(norb^2)
# Jacobian at all).
#
# solver="newton_krylov" is exactly that matrix-free approach: the same
# damped-Newton outer loop as solver="newton", but each linear solve uses
# GMRES (scipy.sparse.linalg.gmres) with only Jacobian-VECTOR products
# from jax.jvp, never materializing the dense Jacobian. A jvp costs about
# one extra step_vec evaluation (O(norb^3), one more batched eigh), not
# O(norb^2) of those - this is the fix for the scaling problem above, as
# long as GMRES converges in a modest number of Krylov iterations. See
# newton_krylov_solve's docstring.
#
# WARNING: for solver in {"newton","fsolve","newton_krylov"}, an unbiased
# spinful Hamiltonian with an unbroken continuous spin-rotation symmetry
# leaves the Jacobian singular along that marginal direction, and the
# outer Newton loop can give up (the backtracking line search, the
# Levenberg-Marquardt fallback and the linear-mixing kicks all fail to find
# an improving step - see newton_solve's/newton_krylov_solve's "stuck"
# branch). scf.converged is False in that case, but
# scf.total_energy is still populated with whatever the unconverged state
# evaluates to (essentially the untouched initial guess) - this is easy to
# miss since no exception is raised. See the WARNING in
# densitydensity.Vinteraction's docstring; the fix used throughout this
# module's own tests is to bias the Hamiltonian itself (not just the mean
# field guess) along an arbitrary direction, e.g. h.add_exchange(0.8*v),
# or use a Hamiltonian that already breaks the symmetry physically (SOC,
# an external field, a spinless interaction).
from __future__ import annotations
import functools
from .. import keywords
from .oldnames import chemical_potential_names
from .oldnames import mean_field_names
import warnings
import numpy as np
from .. import gpu # before jax, see pyqula/gpu.py
import jax
import jax.numpy as jnp
gpu.apply() # follow the package-wide CPU/GPU switch, see pyqula/gpu.py

from .densitydensity import (SCF, set_hoppings, hamiltonian2dict,
        hermitian_mean_field,
        get_dc_energy_mf, obj2geometryarray, get_mf_normal_core)
from .mfconstrains import obj2mf, record_loop_shift
from .convergence import loop_tol, largest_coupling
from ..multicell import energy_unit
from ..multihopping import MultiHopping
from ..algebratk.reductionsjax import largest_modulus

default_T_jax = 1e-4 # in units of the largest hopping (multicell.energy_unit)


# Below this eigenvalue splitting two levels count as degenerate in
# fermi_projector's derivative. The divided difference (f_i-f_j)/(e_i-e_j)
# loses ~1e-16/|e_i-e_j| to cancellation, the f' it is replaced by errs by
# ~|f''| |e_i-e_j| ~ |e_i-e_j|/T^2, and the two balance near 1e-12 for T~1e-4
_DEGENERATE_SPLITTING = 1e-10


@jax.custom_jvp
def fermi_projector(hks, mu, T):
    """Return (P, es): the smeared projector P_k = V_k f(E_k) V_k^dagger,
    f = sigmoid(-(e-mu)/T), and the eigenvalues es of each hks[k].

    The value is what jnp.linalg.eigh plus an einsum would give. The point
    is the derivative: differentiating that composition goes through eigh's
    eigenvector tangent, which divides by e_i-e_j and is inf at an exact
    degeneracy, so jax.jacfwd of the SCF step returns NaN whenever the
    solver returns two degenerate levels bit-identical. cuSOLVER does that
    (a symmetric chain's Newton SCF stalled on the GPU only, 2026-09-17);
    LAPACK splits them by ~1e-16, giving finite but cancellation-dominated
    terms. P itself is smooth in H, and its derivative is written without
    eigenvectors' gauge in fermi_projector_jvp"""
    es, vs = jnp.linalg.eigh(hks)
    occ = jax.nn.sigmoid(-(es - mu) / T)
    P = jnp.einsum('kie,ke,kje->kij', vs, occ, jnp.conj(vs))
    return P, es


@fermi_projector.defjvp
def fermi_projector_jvp(primals, tangents):
    """Daleckii-Krein derivative of f(H): with M = V^dagger dH V,
    dP = V (G o M) V^dagger, G_ij = (f_i-f_j)/(e_i-e_j), and G_ij = f'(e)
    for (near-)degenerate pairs, which is the limit of the quotient and
    keeps the tangent finite. The mu and T tangents only move the
    occupations, so they add a diagonal term. de_i = Re M_ii as for eigh.
    Every mask depends on primals only, so the rule stays linear in the
    tangents and jax can transpose it for jax.vjp/jax.grad"""
    hks, mu, T = primals
    dh, dmu, dT = tangents
    es, vs = jnp.linalg.eigh(hks)
    occ = jax.nn.sigmoid(-(es - mu) / T)
    P = jnp.einsum('kie,ke,kje->kij', vs, occ, jnp.conj(vs))
    # jnp.linalg.eigh symmetrizes its input, so the tangent is symmetrized too
    dh = (dh + jnp.conj(jnp.swapaxes(dh, -1, -2))) / 2
    M = jnp.einsum('kie,kij,kjf->kef', jnp.conj(vs), dh, vs)
    fprime = -occ * (1. - occ) / T                         # df/de
    de = es[:, :, None] - es[:, None, :]
    df = occ[:, :, None] - occ[:, None, :]
    degenerate = jnp.abs(de) < _DEGENERATE_SPLITTING
    safe_de = jnp.where(degenerate, 1., de)
    G = jnp.where(degenerate,
            (fprime[:, :, None] + fprime[:, None, :]) / 2, df / safe_de)
    # occupation change from mu and T at fixed eigenvalues
    docc = occ * (1. - occ) * (dmu / T + (es - mu) * dT / T**2)
    GM = G * M + jnp.einsum('ke,ef->kef', docc,
            jnp.eye(es.shape[1], dtype=docc.dtype))
    dP = jnp.einsum('kie,kef,kjf->kij', vs, GM, jnp.conj(vs))
    des = jnp.real(jnp.diagonal(M, axis1=-2, axis2=-1))
    return (P, es), (dP, des)


# bisection steps for mu_for_filling: each halves a bracket a few bandwidths
# wide, so this reaches adjacent float64 values with room to spare
_MU_BISECTION_STEPS = 100


def mu_for_filling(es, n_occ, T):
    """Chemical potential holding n_occ electrons at temperature T in the
    spectrum es (any shape), traceable and differentiable. n_occ may be
    fractional: the level at the Fermi energy is then partly occupied.

    Mirrors spectrum.get_fermi_energy_T, which the numpy engine uses: the
    T=0 cut, midway between the n_occ-th and (n_occ+1)-th level, is kept
    whenever it already holds n_occ electrons at this T. That is the case
    in a gap and fails when the cut falls inside a degenerate multiplet
    (a star of k-points on a symmetric mesh), where the midpoint sits on
    the level and sigmoid(0)=1/2 half-fills every member. There the count
    sum_i sigmoid(-(e_i-mu)/T) = n_occ is solved for mu instead: bisection
    on the stopped-gradient spectrum, then one Newton step on the live one.
    At the root that step contributes exactly the implicit-function
    derivative dmu = sum_i w_i de_i / sum_i w_i, w = f(1-f), which is what
    jax.jacfwd of the SCF step needs. n_occ equal to every level, or zero,
    puts mu 40 T beyond the last level (at least 1e-5), where no count can
    be solved, as spectrum.get_fermi_energy_T does."""
    es = es.reshape(-1)
    es_sorted = jnp.sort(es)
    ntarget = jnp.asarray(n_occ, dtype=es.dtype)

    def count(mu, e):
        return jnp.sum(jax.nn.sigmoid(-(e - mu) / T))

    nlev = es_sorted.shape[0]
    # the two levels either side of the cut of the rounded count, inside
    # the spectrum at either end; the ends themselves are handled below.
    # n_occ need not be a whole number: then the midpoint does not hold it,
    # and the count is solved, which puts mu in the partly occupied level
    i_cut = jnp.round(ntarget).astype(jnp.int32)
    mu_mid = 0.5 * (es_sorted[jnp.clip(i_cut - 1, 0, nlev - 1)]
            + es_sorted[jnp.clip(i_cut, 0, nlev - 1)])
    exact = jnp.abs(count(mu_mid, es) - ntarget) < 1e-9 * ntarget
    # bisection, outside the derivative
    es_c = jax.lax.stop_gradient(es)
    T_c = jax.lax.stop_gradient(T)
    width = es_sorted[-1] - es_sorted[0]
    lo = jax.lax.stop_gradient(es_sorted[0] - width - 40. * T - 1.)
    hi = jax.lax.stop_gradient(es_sorted[-1] + width + 40. * T + 1.)

    def bisect(_, bracket):
        lo, hi = bracket
        mid = 0.5 * (lo + hi)
        below = jnp.sum(jax.nn.sigmoid(-(es_c - mid) / T_c)) < ntarget
        return (jnp.where(below, mid, lo), jnp.where(below, hi, mid))
    lo, hi = jax.lax.fori_loop(0, _MU_BISECTION_STEPS, bisect, (lo, hi))
    mu_b = jax.lax.stop_gradient(0.5 * (lo + hi))
    # one Newton step on the live spectrum carries the derivative
    f = jax.nn.sigmoid(-(es - mu_b) / T)
    dcount = jnp.sum(f * (1. - f)) / T
    # the guard only matters in the branch jnp.where discards below (a
    # gapped spectrum, where dcount underflows), and keeps its tangent finite
    safe = jnp.where(dcount > 1e-300, dcount, 1.)
    mu_count = mu_b - (jnp.sum(f) - ntarget) / safe
    mu = jnp.where(exact, mu_mid, mu_count)
    # full or empty: no finite mu holds every state (or none) at T>0, so mu
    # goes 40 T beyond the last level, at least the 1e-5 of the T=0 cut, as
    # in spectrum.get_fermi_energy_T; each level then misses exp(-40) of an
    # electron, and mu follows that level
    beyond = jnp.maximum(40. * T, 1e-5)
    mu = jnp.where(ntarget >= nlev, es_sorted[nlev - 1] + beyond, mu)
    return jnp.where(ntarget <= 0, es_sorted[0] - beyond, mu)


def normal_term_ii_jax(v, dm):
    return jnp.diag(v @ jnp.diag(dm))


def normal_term_jj_jax(v, dm):
    return jnp.diag(v.T @ jnp.diag(dm))


def normal_term_ij_jax(v, dm):
    return -v * dm.T


def get_mf_normal_jax(v, dm, dirs, compute_dd=True, compute_cross=True,
        add_dagger=True):
    """JAX version of densitydensity.get_mf_normal (normal part only) --
    shares its control flow with the numpy/numba engine via
    densitydensity.get_mf_normal_core, supplying jax term/dagger
    primitives in place of the numba-jitted ones."""
    def dag(m): return jnp.conj(m).T
    return get_mf_normal_core(v, dm, dirs, normal_term_ii_jax,
            normal_term_jj_jax, normal_term_ij_jax, dag,
            compute_dd=compute_dd, add_dagger=add_dagger,
            compute_cross=compute_cross)


def flatten_mf(mf, dirs):
    """Mean field dict -> real vector (real/imag parts concatenated)"""
    parts = [jnp.real(mf[d]).reshape(-1) for d in dirs]
    parts += [jnp.imag(mf[d]).reshape(-1) for d in dirs]
    return jnp.concatenate(parts)


def unflatten_mf(x, dirs, n):
    """Real vector -> mean field dict"""
    nt = len(dirs)
    chunk = n * n
    mf = dict()
    for i, d in enumerate(dirs):
        re = x[i * chunk:(i + 1) * chunk].reshape(n, n)
        im = x[(nt + i) * chunk:(nt + i + 1) * chunk].reshape(n, n)
        mf[d] = re + 1j * im
    return mf


def make_bloch_stack(hop0, dirs_all, n):
    """Stack the bare hopping matrices in dirs_all order (zero if absent)"""
    zero = jnp.zeros((n, n), dtype=jnp.complex128)
    return jnp.stack([jnp.asarray(hop0[d], dtype=jnp.complex128)
        if d in hop0 else zero for d in dirs_all])


@functools.lru_cache(maxsize=32)
def _get_step_core(dirs, dirs_all, n, compute_dd, compute_cross, add_dagger,
        has_filling_target):
    """Build (once per distinct STATIC/structural key) and cache the actual
    jitted SCF-step computation. build_step_function used to close over the
    concrete Hamiltonian/interaction arrays (hop0, v, ks, T) as Python
    constants, baking their VALUES into the traced program -- so two calls
    with identical shapes but different numeric values (e.g. a parameter
    sweep, or the same system solved from several random mf seeds) produced
    structurally different jaxpr/HLO and could not share a compiled
    executable: every top-level SCF call paid a fresh ~0.6-1.2s XLA
    recompile (measured on an 8-60 orbital chain), dwarfing the actual
    per-iteration compute cost (sub-ms to ~13ms in the same range).

    Here those arrays are genuine jax.jit trace ARGUMENTS of step_core
    instead (see build_step_function, which now just supplies them each
    call), and step_core itself is jitted exactly once per distinct
    (dirs, dirs_all, n, compute_dd, compute_cross, add_dagger,
    has_filling_target) key -- the only things that actually change the
    SHAPE of the computation or its Python-level control flow (e.g. the
    n_occ_total-is-not-None filling-target branch). Repeat calls sharing a
    key reuse the same jax.jit-wrapped Python object, so jax's own
    per-shape compilation cache (keyed on argument abstract shapes/dtypes,
    not on which Python closure invoked it) takes over from there:
    identical-shape calls with different concrete hop0/v/ks/T values hit an
    already-compiled executable instead of recompiling."""
    ds_arr = jnp.array([list(d) for d in dirs_all], dtype=jnp.float64)
    dir_phase = jnp.array([list(d) for d in dirs], dtype=jnp.float64)  # (nt,3)

    def step_core(x, mu, ms0, v_jnp, ks, T, n_occ_total):
        mf = unflatten_mf(x, dirs, n)
        mats = [ms0[i] + mf[d] if d in mf else ms0[i]
                for i, d in enumerate(dirs_all)]
        ms = jnp.stack(mats)

        def hk(k):
            phases = jnp.exp(1j * 2 * jnp.pi * (ds_arr @ k))
            return jnp.einsum('nij,n->ij', ms, phases)

        hks = jax.vmap(hk)(ks)                      # (nk,n,n)
        nk = ks.shape[0]
        if has_filling_target:
            es = jnp.linalg.eigvalsh(hks)            # (nk,n)
            mu_eff = mu_for_filling(es, n_occ_total, T)
        else:
            mu_eff = mu
        # P[k] = V f(E) V^dagger, differentiable at degeneracies
        P, es = fermi_projector(hks, mu_eff, T)      # (nk,n,n), (nk,n)
        occ = jax.nn.sigmoid(-(es - mu_eff) / T)     # (nk,n)
        kd = ks @ dir_phase.T                        # (nk,nt)
        phase = jnp.exp(1j * 2 * jnp.pi * kd)         # (nk,nt)
        dm_all = jnp.einsum('kt,kji->tij', phase, P) / nk  # (nt,n,n)
        dm = {d: dm_all[i] for i, d in enumerate(dirs)}
        mfnew = get_mf_normal_jax(v_jnp, dm, dirs, compute_dd=compute_dd,
                compute_cross=compute_cross, add_dagger=add_dagger)
        xnew = flatten_mf(mfnew, dirs)
        return xnew, dm, es, occ, mu_eff

    return jax.jit(step_core)


def build_step_function(hop0, v, ks, dirs, dirs_all, T,
        compute_dd, compute_cross, add_dagger, n_occ_total=None):
    """Return step(x,mu) -> (xnew, dm, es, occ, mu_eff), the pure-JAX one
    SCF step. If n_occ_total is given (a fixed number of occupied states
    out of the nk*norb total, i.e. a filling target), mu is IGNORED and
    instead computed inside the trace by mu_for_filling, which holds
    n_occ_total electrons at T - unlike resolving mu(filling) with a numpy
    root-find outside the trace, this stays fully differentiable, so
    solver="newton" can handle a fixed filling directly, not just a fixed
    mu.

    The heavy computation itself lives in a cached, once-jitted core (see
    _get_step_core) shared across every call with the same structural shape
    -- the returned step() is a thin, NOT separately jitted, wrapper that
    just supplies the concrete numeric arrays as arguments to it; callers
    should not wrap it in another jax.jit (that would reintroduce a
    fresh-compile-per-call cost for no benefit, since the actual physics
    computation is already compiled and cached inside step_core)."""
    n = hop0[(0, 0, 0)].shape[0]
    ms0 = make_bloch_stack(hop0, dirs_all, n)
    v_jnp = {d: jnp.asarray(v[d], dtype=jnp.complex128) for d in v}
    T_arr = jnp.asarray(T, dtype=jnp.float64)
    has_filling_target = n_occ_total is not None
    n_occ_arr = jnp.asarray(n_occ_total if has_filling_target else 0.,
            dtype=jnp.float64)
    core = _get_step_core(tuple(dirs), tuple(dirs_all), n, compute_dd,
            compute_cross, add_dagger, has_filling_target)

    def step(x, mu):
        return core(x, mu, ms0, v_jnp, ks, T_arr, n_occ_arr)

    return step


def diff_mf_vec(x0, x1):
    """The SCF residual max|step(x)-x| that every solver in solve_scf
    compares with maxerror, infinite when an entry is not finite. (The numpy
    engine's diff_mf is the change per site, or per stored entry of a sparse
    matrix, summed over directions)"""
    return float(largest_modulus(x0 - x1))


@keywords.renamed_keywords(maxite='maxiter')
def newton_solve(step_vec, x0, maxiter=50, tol=1e-10, damping=1.0, verbose=0,
        max_backtrack=30, max_kicks=5, kick_steps=60, kick_mix=0.1):
    """Solve x = step_vec(x) with Newton's method on r(x) = step_vec(x) - x,
    using the exact JAX Jacobian (jax.jacfwd). A full undamped step can
    overshoot into a region where jnp.linalg.eigh's gradient is numerically
    ill-conditioned (near-degenerate eigenvalues) and blow up to NaN, so each
    step is backtracked (halved) until it actually decreases the residual;
    since any comparison against NaN is False in Python, a NaN'd trial step
    is automatically rejected. The backtracking merit function is the smooth
    sum-of-squares norm, not max(|r|): max-norm is only piecewise smooth
    (its argmax component can switch between vector entries between
    iterations), which was observed to stall the line search - accepting a
    step even though a smaller one would keep decreasing it, because the max
    stops going down while the overall residual is still shrinking.

    When max_backtrack halvings of the Newton step never lower the merit (a
    nearly singular J-I gives a huge step along a soft mode), a
    Levenberg-Marquardt step is tried instead, with growing damping. When
    that fails too, x is a stationary point of the merit with a nonzero
    residual, and up to max_kicks times kick_steps linear-mixing steps
    (x -> x + kick_mix*r) move it off before Newton resumes. On a biased
    antiferromagnetic chain at half filling from random guesses this took
    Newton from 3/6 converged seeds to 12/12; at a fixed mu, where plain
    Newton already converged in ~5 iterations, none of it is reached."""
    def merit(r):
        return float(jnp.sum(jnp.abs(r) ** 2))
    jac_fn = jax.jacfwd(step_vec)
    x = x0
    n = x0.shape[0]
    fx = step_vec(x)
    r = fx - x
    err = float(largest_modulus(r))
    # every trial step from a residual with a NaN is rejected, so no step can
    # leave such a point
    if not np.isfinite(err): return x, 0, False
    eye = jnp.eye(n, dtype=x0.dtype)
    m = merit(r)
    kicks = 0
    for ite in range(maxiter):
        if verbose > 0:
            print("Newton iteration", ite, "error", err)
        if err < tol:
            return x, ite, True
        J = jac_fn(x) - eye
        # least-squares (pseudo-inverse) rather than a plain solve, so an
        # exactly singular J (an unbroken continuous symmetry) still gives a
        # step. A NEARLY singular one is not truncated at this rcond: a soft
        # mode with singular value ~3e-6 (a staggered-Sz direction of a
        # biased AF chain at fixed filling) gave |dx|~1e4, along which the
        # merit first decreases only at a step of ~2^-35
        dx = jnp.linalg.lstsq(J, -r, rcond=1e-8)[0]
        accepted = _backtrack(step_vec, x, dx, m, damping, max_backtrack,
                merit)
        if accepted is None:
            # the Newton direction is useless here: fall back to
            # Levenberg-Marquardt steps, which turn toward steepest descent
            # of the merit as lam grows (levenberg_marquardt_solve's
            # accept/reject ladder, with the dense J already in hand)
            accepted = _levenberg_marquardt_step(step_vec, x, J, r, m,
                    merit)
        if accepted is None and kicks < max_kicks:
            # x is a stationary point of the merit with r != 0 (J^T r = 0
            # along a soft mode), which no descent step can leave. Plain
            # linear-mixing steps x -> x + mix*r ignore the merit and move
            # off it; Newton then resumes from wherever they end up
            kicks += 1
            accepted = _mixing_kick(step_vec, x, r, merit, kick_steps,
                    kick_mix)
        if accepted is None:
            # no damping level improved the residual either: stuck
            return x, ite, err < tol
        x, fx, r, m = accepted
        err = float(largest_modulus(r))
    return x, maxiter, err < tol


def _backtrack(step_vec, x, dx, m, damping, max_backtrack, merit):
    """Halve the step along dx until the merit drops below m. Returns
    (x, step_vec(x), residual, merit) at the accepted point, or None. Any
    comparison against NaN is False, so a NaN'd trial step is rejected"""
    step = damping
    for _ in range(max_backtrack):
        x_try = x + step * dx
        fx_try = step_vec(x_try)
        r_try = fx_try - x_try
        m_try = merit(r_try)
        if m_try < m:
            return x_try, fx_try, r_try, m_try
        step *= 0.5
    return None


def _mixing_kick(step_vec, x, r, merit, nsteps, mix):
    """nsteps of linear mixing from x, whose residual is r. Returns
    (x, step_vec(x), residual, merit) at the end, or None if it went NaN"""
    for _ in range(nsteps):
        x = x + mix * r
        fx = step_vec(x)
        r = fx - x
    m = merit(r)
    if not np.isfinite(m):
        return None
    return x, fx, r, m


def _levenberg_marquardt_step(step_vec, x, J, r, m, merit, lam_factor=10.,
        max_tries=30):
    """One accepted Levenberg-Marquardt step for newton_solve, or None:
    dx = argmin |J dx + r|^2 + lam |dx|^2 with lam growing from a small
    fraction of |J|^2 until the merit drops. Large lam gives
    dx ~ -J^T r / lam, a short steepest-descent step, which lowers the merit
    at any point that is not a stationary point of it"""
    n = x.shape[0]
    JtJ = J.T @ J
    Jtr = J.T @ r
    lam = 1e-6 * float(jnp.max(jnp.abs(jnp.diagonal(JtJ)))) + 1e-300
    eye = jnp.eye(n, dtype=J.dtype)
    for _ in range(max_tries):
        dx = -jnp.linalg.solve(JtJ + lam * eye, Jtr)
        x_try = x + dx
        fx_try = step_vec(x_try)
        r_try = fx_try - x_try
        m_try = merit(r_try)
        if m_try < m:
            return x_try, fx_try, r_try, m_try
        lam *= lam_factor
    return None


@keywords.renamed_keywords(maxite='maxiter')
def newton_krylov_solve(step_vec, x0, maxiter=50, tol=1e-10, damping=1.0,
        verbose=0, max_backtrack=30, gmres_tol=1e-6, gmres_restart=20,
        gmres_maxiter=None, max_kicks=5, kick_steps=60, kick_mix=0.1):
    """Matrix-free (Jacobian-free) Newton-Krylov: same damped-Newton outer
    loop and backtracking as newton_solve, but the linear system
    (J_step(x) - I) dx = -r(x) at each step is solved with GMRES using only
    Jacobian-VECTOR products from jax.jvp, never forming the dense
    O(norb^2) x O(norb^2) Jacobian that makes newton_solve/fsolve_solve
    expensive at scale. A jvp costs about the same as one extra evaluation
    of step_vec (one more batched eigh), i.e. O(norb^3), not O(norb^2) of
    those - the whole point of this solver. This is the classic JFNK
    (Jacobian-free Newton-Krylov) method, except the Jacobian-vector
    products are exact (via jax.jvp / forward-mode autodiff) rather than
    the usual finite-difference approximation."""
    from scipy.sparse.linalg import gmres, LinearOperator
    n = x0.shape[0]
    # jitted once; reused for every GMRES matvec call across all outer
    # Newton iterations (x becomes a traced argument, not baked in)
    jvp_fn = jax.jit(lambda x, v: jax.jvp(step_vec, (x,), (v,))[1] - v)

    def merit(r):
        return float(jnp.sum(jnp.abs(r) ** 2))

    def gmres_solve(x_cur, rhs_np):
        def matvec(v_np):
            # np.array(..., copy=True) rather than np.asarray: a numpy view
            # of a jax array's buffer can come back read-only, and scipy's
            # gmres does in-place updates on the vectors matvec returns
            return np.array(jvp_fn(x_cur, jnp.asarray(v_np)), copy=True)
        Jop = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
        rhs_np = np.array(rhs_np, copy=True)
        try:
            dx_np, info = gmres(Jop, rhs_np, rtol=gmres_tol,
                    restart=gmres_restart, maxiter=gmres_maxiter)
        except TypeError:  # older scipy: "tol" instead of "rtol"
            dx_np, info = gmres(Jop, rhs_np, tol=gmres_tol,
                    restart=gmres_restart, maxiter=gmres_maxiter)
        return jnp.asarray(dx_np)

    x = x0
    fx = step_vec(x)
    r = fx - x
    err = float(largest_modulus(r))
    if not np.isfinite(err): return x, 0, False
    m = merit(r)
    kicks = 0
    for ite in range(maxiter):
        if verbose > 0:
            print("Newton-Krylov iteration", ite, "error", err)
        if err < tol:
            return x, ite, True
        dx = gmres_solve(x, -np.asarray(r))
        accepted = _backtrack(step_vec, x, dx, m, damping, max_backtrack,
                merit)
        # the same two fallbacks as newton_solve, matrix-free
        if accepted is None:
            accepted = _levenberg_marquardt_step_matrix_free(step_vec, x, r,
                    m, merit)
        if accepted is None and kicks < max_kicks:
            kicks += 1
            accepted = _mixing_kick(step_vec, x, r, merit, kick_steps,
                    kick_mix)
        if accepted is None:
            return x, ite, err < tol
        x, fx, r, m = accepted
        err = float(largest_modulus(r))
    return x, maxiter, err < tol


def _levenberg_marquardt_step_matrix_free(step_vec, x, r, m, merit,
        lam_factor=10., max_tries=30, lsqr_iter_lim=20):
    """_levenberg_marquardt_step with Jacobian-vector and
    Jacobian-transpose-vector products (jax.jvp/jax.vjp) and scipy's damped
    lsqr in place of the dense J, as levenberg_marquardt_solve does"""
    from scipy.sparse.linalg import lsqr, LinearOperator
    n = x.shape[0]
    r_fn = lambda y: step_vec(y) - y
    _, vjp = jax.vjp(r_fn, x)

    def matvec(v_np):
        return np.array(jax.jvp(r_fn, (x,), (jnp.asarray(v_np),))[1],
                copy=True)

    def rmatvec(u_np):
        return np.array(vjp(jnp.asarray(u_np))[0], copy=True)
    Jop = LinearOperator((n, n), matvec=matvec, rmatvec=rmatvec,
            dtype=np.float64)
    r_np = np.array(r, copy=True)
    # scale the first damping to J: |J^T r|/|r| is a cheap lower estimate
    # of its largest singular value
    g = rmatvec(r_np)
    lam = 1e-6 * (np.linalg.norm(g) / max(np.linalg.norm(r_np), 1e-300))**2
    lam = max(lam, 1e-300)
    # see levenberg_marquardt_solve for this benign warning from jax.vjp
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",
                message=".*Casting complex values to real.*")
        for _ in range(max_tries):
            dx = jnp.asarray(lsqr(Jop, -r_np, damp=np.sqrt(lam),
                    iter_lim=lsqr_iter_lim)[0])
            x_try = x + dx
            fx_try = step_vec(x_try)
            r_try = fx_try - x_try
            m_try = merit(r_try)
            if m_try < m:
                return x_try, fx_try, r_try, m_try
            lam *= lam_factor
    return None


@keywords.renamed_keywords(maxite='maxiter')
def levenberg_marquardt_solve(step_vec, x0, maxiter=200, tol=1e-8, verbose=0,
        lam0=1e-3, lam_factor=3.0, max_inner_tries=15, lsqr_iter_lim=20):
    """Matrix-free Levenberg-Marquardt on the residual r(x) = step_vec(x) - x,
    i.e. a proper nonlinear-least-squares solver for min ||r(x)||^2 - unlike
    lbfgs_solve (scipy's generic L-BFGS-B on the same objective, driven only
    by jax.grad of the scalar loss), this uses jax.jvp/jax.vjp to get actual
    Jacobian-vector and Jacobian-transpose-vector products of r itself, and
    solves the LM subproblem with scipy.sparse.linalg.lsqr's damped
    least-squares (min ||J dx + r||^2 + lam*||dx||^2, LinearOperator built
    from those jvp/vjp matvecs - never the dense O(norb^2) Jacobian). This is
    the fix for a measured failure mode of lbfgs_solve/solver="error_gradient":
    on a 30-site (60-orbital) biased Hubbard chain it did not reach
    maxerror=1e-6 even after 3000 L-BFGS-B iterations (residual stuck around
    5e-3 to 1.5e-2, including with various amounts of linear-mixing warm start
    first) while this solver converges in a handful of outer iterations, like
    solver="newton_krylov" already does on the same case - unsurprising, since
    L-BFGS-B only ever sees the scalar gradient of the squared residual and
    discards the residual VECTOR's own structure, whereas both newton_krylov
    and this solver use that structure directly (jvp of r, not of a scalar).

    Differs from newton_krylov_solve (plain Newton + GMRES on the SQUARE
    system (J-I)dx=-r) in exactly the way LM differs from Newton generally:
    the damping term lam*I (equivalently, lsqr's Tikhonov `damp`) keeps the
    subproblem well-posed even when J is singular/near-singular - e.g. the
    unbroken-continuous-spin-symmetry marginal direction documented in this
    module's own WARNING, where newton_krylov_solve's GMRES on a literally
    singular operator can fail to find any improving step at all. lsqr also
    works directly on J (not the squared, worse-conditioned J^T J a
    hand-rolled CG-on-normal-equations version would form), which is the
    standard numerically-preferred way to solve a damped least-squares
    subproblem matrix-free.

    Levenberg-Marquardt's classic adaptive-damping accept/reject loop: try a
    step with the current lam; if it decreases ||r||^2, accept it and relax
    lam (trust the linear model more); if not, grow lam (fall back toward
    steepest-descent/more-regularized behavior) and retry the SAME point
    without advancing the outer iteration count. max_inner_tries caps that
    retry loop the same way newton_solve/newton_krylov_solve's max_backtrack
    caps their own step-halving retries.

    lsqr_iter_lim caps each inner lsqr solve's own iteration count, the same
    role gmres_restart plays for newton_krylov_solve's GMRES - an exact
    solve of the LM subproblem is not needed, only a good search direction
    (standard "inexact/truncated Newton" practice), and leaving it unbounded
    is expensive: measured on a 30-site (60-orbital) biased Hubbard chain,
    lsqr_iter_lim=None took 29s for 8 outer iterations vs. 8.4s for the same
    8 iterations at lsqr_iter_lim=20 - same outer-iteration convergence,
    ~3.5x less wall time, because each lsqr call was doing far more inner
    work than the resulting step direction actually needed."""
    from scipy.sparse.linalg import lsqr, LinearOperator
    n = x0.shape[0]
    r_fn = jax.jit(lambda x: step_vec(x) - x)
    jvp_fn = jax.jit(lambda x, v: jax.jvp(r_fn, (x,), (v,))[1])

    def vjp_fn(x, u):
        _, vjp = jax.vjp(r_fn, x)
        return vjp(u)[0]
    vjp_fn = jax.jit(vjp_fn)

    x = x0
    r = r_fn(x)
    err = float(largest_modulus(r))
    if not np.isfinite(err): return x, 0, False
    m = float(jnp.sum(jnp.abs(r) ** 2))
    lam = lam0
    # jax.vjp's reverse-mode pass through step_vec's complex intermediates
    # (Hamiltonian/eigh/density-matrix arithmetic) onto a real cotangent
    # triggers numpy's ComplexWarning deep in jax's own VJP machinery on
    # every rmatvec call -- benign for the same reason documented in
    # lbfgs_solve's docstring (the discarded part is the expected zero
    # imaginary component of a real-input/real-output map's cotangent), so
    # it is suppressed here the same way, by exact message text rather than
    # a bare category filter
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",
                message=".*Casting complex values to real.*")
        for ite in range(maxiter):
            if verbose > 0:
                print("Levenberg-Marquardt iteration", ite, "error", err,
                        "lambda", lam)
            if err < tol:
                return x, ite, True

            def matvec(v_np):
                return np.array(jvp_fn(x, jnp.asarray(v_np)), copy=True)

            def rmatvec(u_np):
                return np.array(vjp_fn(x, jnp.asarray(u_np)), copy=True)

            Jop = LinearOperator((n, n), matvec=matvec, rmatvec=rmatvec,
                    dtype=np.float64)
            r_np = np.array(r, copy=True)
            accepted = False
            for _ in range(max_inner_tries):
                dx_np = lsqr(Jop, -r_np, damp=np.sqrt(lam),
                        iter_lim=lsqr_iter_lim)[0]
                dx = jnp.asarray(dx_np)
                x_try = x + dx
                r_try = r_fn(x_try)
                m_try = float(jnp.sum(jnp.abs(r_try) ** 2))
                if m_try < m:
                    x, r, m = x_try, r_try, m_try
                    err = float(largest_modulus(r))
                    lam = max(lam / lam_factor, 1e-12)
                    accepted = True
                    break
                lam *= lam_factor
            if not accepted:
                # no damping level tried improved the residual: stuck, stop early
                return x, ite, err < tol
        return x, maxiter, err < tol


@keywords.renamed_keywords(maxite='maxiter')
def fsolve_solve(step_vec, x0, maxiter=2000, tol=1e-8, verbose=0,
        kick_steps=60, xtol=None):
    """Solve x = step_vec(x) with scipy.optimize.fsolve (MINPACK hybrj),
    using the exact JAX Jacobian (jax.jacfwd) as fprime. Unlike
    newton_solve's hand-rolled backtracking, MINPACK's Powell hybrid dogleg
    method is a mature trust-region implementation, and may reuse Broyden
    rank-1 updates of the Jacobian between full recomputations instead of
    rebuilding the O(norb^2) x O(norb^2) Jacobian every iteration - compare
    infodict['njev'] to infodict['nfev'] to see whether that is actually
    happening for a given problem size (njev << nfev means yes).

    Being a trust region does not save it from the soft mode newton_solve
    meets: on a biased antiferromagnetic chain at half filling it stopped
    with ier=5 ("not making good progress") from 4 of 12 random seeds, at a
    point with |r|~4e-2 where |J^T r|~3e-4 and J-I has a singular value
    ~5e-4, a near-stationary point of the merit. Linear-mixing kicks of the
    length newton_solve uses did not move it off (it came back to the same
    point after each), so when it stalls the rest of the budget goes to
    newton_solve from where it stopped, whose Levenberg-Marquardt steps and
    kicks leave that point: 4/4 of those seeds then converge.

    MINPACK counts function evaluations, not iterations: maxiter is passed
    as maxfev, and the count returned (scf.iterations) is nfev, plus the
    outer iterations of newton_solve when it took over. kick_steps is the
    length of newton_solve's kicks there."""
    from scipy.optimize import fsolve
    jac_fn = jax.jacfwd(step_vec)
    n = x0.shape[0]
    eye = jnp.eye(n, dtype=x0.dtype)

    def func(x_np):
        return np.asarray(step_vec(jnp.asarray(x_np)) - jnp.asarray(x_np))

    def jac(x_np):
        return np.asarray(jac_fn(jnp.asarray(x_np)) - eye)

    x_sol, infodict, ier, mesg = fsolve(func, np.asarray(x0), fprime=jac,
            full_output=True, maxfev=maxiter,
            xtol=tol if xtol is None else xtol)
    nfev = infodict["nfev"]
    if verbose > 0:
        print("fsolve: nfev", nfev, "njev", infodict.get("njev"), "ier",
                ier, mesg)
    # ier 4 and 5 are the two "not making good progress" stops; any other
    # means converged (1), out of budget (2) or at xtol (3). Converged is a
    # statement on the step, relative to the vector, and not on the residual
    small = float(largest_modulus(jnp.asarray(infodict["fvec"]))) < tol
    if (ier in (4, 5) or (ier == 1 and not small)) and nfev < maxiter:
        if verbose > 0:
            print("fsolve stalled, continuing with newton_solve")
        x, ite, converged = newton_solve(step_vec, jnp.asarray(x_sol),
                maxiter=maxiter - nfev, tol=tol, verbose=verbose,
                kick_steps=kick_steps)
        return x, nfev + ite, converged
    return jnp.asarray(x_sol), nfev, ier == 1 and small


def _apply_callback(callback_mf, x, dirs, n):
    """callback_mf applied to the mean field of the vector x, on concrete
    numpy arrays, as a vector again"""
    mf = callback_mf({d: np.asarray(m) for d, m in
            unflatten_mf(x, dirs, n).items()})
    return flatten_mf({d: jnp.asarray(mf[d], dtype=jnp.complex128)
        for d in dirs}, dirs)


@keywords.renamed_keywords(maxite='maxiter')
def fixed_point_solve(step_fn, x0, mu, dirs, n, mix=0.3, maxiter=2000, tol=1e-5,
        verbose=0, callback_mf=None):
    """Linear-mixing fixed point, mirrors densitydensity.generic_densitydensity
    with solver="plain". mu is ignored by step_fn (in favor of an internally
    computed, filling-derived value) when step_fn was built with
    n_occ_total set - see build_step_function. callback_mf, if given, is
    applied on concrete numpy arrays each iteration (e.g.
    mfconstrains.enforce_constrains) - it cannot be used inside a
    jax.jacfwd trace, which is why solver="newton" rejects it."""
    x = x0
    cur_mu = mu
    for ite in range(maxiter):
        xnew, dm, es, occ, cur_mu = step_fn(x, cur_mu)
        if callback_mf is not None:
            xnew = _apply_callback(callback_mf, xnew, dirs, n)
        diff = diff_mf_vec(xnew, x)
        if verbose > 0:
            print("ERROR in the SCF cycle", ite, diff)
        if diff < tol:
            # x itself, whose residual was just measured, not the mixed one
            return x, cur_mu, ite, True
        x = (1 - mix) * x + mix * xnew
    return x, cur_mu, maxiter, False


@keywords.renamed_keywords(maxite='maxiter')
def lbfgs_solve(loss_fn, x0, maxiter=2000, tol=1e-5, verbose=0, gtol=None):
    """Minimize loss_fn (any JAX-differentiable scalar function of x) with
    scipy.optimize.minimize's L-BFGS-B, using jax.grad (via
    jax.value_and_grad) for the exact gradient.

    Reachable directly via generic_densitydensity_jax's own solver="lbfgs"
    (Vinteraction's use_jax=True path) with loss_fn(x) =
    sum((step_vec(x)-x)**2), the squared SCF residual -- NOT a physical
    free-energy functional. vjinteraction_jax's solver="error_gradient" used
    to dispatch here too but now uses levenberg_marquardt_solve instead
    (see that function's docstring and vjinteraction_jax's module docstring
    for why: this scalar-loss-only approach was found to stall on larger
    systems, where levenberg_marquardt_solve's use of the residual's actual
    Jacobian-vector products, not just the scalar loss gradient, does not).
    See vjinteraction_jax's module docstring for why minimizing the actual
    mean-field
    free energy directly (via jax.grad of a grand-potential functional) was
    tried first and abandoned after empirically finding the physical SCF
    solution is generically a *saddle point* of that functional, not a
    minimum -- L-BFGS-B reliably converged to spurious, non-self-consistent
    points instead, even from very close to the true solution. Minimizing
    the squared residual instead has no such issue, since it is a sum of
    squares whose global minimum (value 0) sits exactly at every SCF fixed
    point, by construction -- any x this converges to with a near-zero loss
    IS (to that tolerance) self-consistent, not just a stationary point of
    an unrelated functional.

    This still gets the intended scaling benefit over newton_solve/
    fsolve_solve: a jax.grad of a scalar costs about one extra pass through
    step_vec's own eigh-based computation (structurally like
    newton_krylov_solve's jax.jvp), not O(norb^2) forward passes to build a
    dense Jacobian -- so this should scale per-iteration like
    fixed_point_solve/newton_krylov_solve.

    L-BFGS-B's own gtol/success criteria measure stationarity of loss_fn
    (gradient norm), which is a necessary but not sufficient proxy for the
    SCF-residual sense of "converged" every other solver in this file uses
    (max(|step(x)-x|) < tol) -- e.g. a nonlinear least-squares loss like
    this can in principle have its own local minima with loss>0. The caller
    (solve_scf's solver="lbfgs" branch) must recompute the actual residual
    from the returned x itself and derive scf.converged from that, exactly
    as it already computes final_mu that way.

    gtol defaults to tol (the same value the caller passes as its own
    maxerror), a reasonable default tying the two together without a
    dedicated tuning knob -- add a separate gtol= passthrough later only if
    that default proves insufficient in practice."""
    from scipy.optimize import minimize
    if gtol is None:
        gtol = tol
    val_and_grad = jax.jit(jax.value_and_grad(loss_fn))

    def func(x_np):
        v, g = val_and_grad(jnp.asarray(x_np))
        # np.array(..., copy=True) rather than np.asarray: a numpy view of a
        # jax array's buffer can come back read-only, and scipy's L-BFGS-B
        # is not contractually guaranteed never to write into the gradient
        # array it receives in place (see newton_krylov_solve.gmres_solve's
        # matvec, which hits this exact issue with scipy's gmres)
        return float(v), np.array(g, dtype=np.float64, copy=True)

    # ftol=0 (scipy's default is a loose ~2.22e-9 relative-function-reduction
    # criterion) disables L-BFGS-B's OWN early-stopping-on-plateau check, so
    # it keeps iterating down to gtol -- with the default ftol, a residual
    # loss already small in absolute terms (e.g. ~1e-10 for a ~1e-5 residual)
    # can plateau in *relative* terms well before gtol is reached, capping
    # the achievable residual short of the caller's requested maxerror
    #
    # reverse-mode jax.grad through loss_fn's complex intermediates (the
    # underlying step_vec's Hamiltonian/eigh/density-matrix arithmetic) onto
    # a real scalar triggers numpy's ComplexWarning ("Casting complex values
    # to real discards the imaginary part") deep in jax's own VJP machinery
    # on every func() call above -- benign (the discarded part is the
    # expected zero imaginary component of a real-input/real-output map's
    # cotangent; confirmed by tests/scf/test_vjinteraction_jax.py's
    # solver="lbfgs" tests matching solver="newton" to <1e-6), so it is
    # suppressed once here around the whole optimization rather than
    # per-call, and by exact message text (not a bare category filter) so an
    # unrelated ComplexWarning from a genuine bug elsewhere would still show
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",
                message=".*Casting complex values to real.*")
        res = minimize(func, np.asarray(x0), jac=True, method="L-BFGS-B",
                options=dict(maxiter=maxiter, gtol=gtol, ftol=0.0))
    if verbose > 0:
        print("L-BFGS-B:", res.message, "nit", res.nit, "nfev", res.nfev)
    return jnp.asarray(res.x), int(res.nit)


# Each use_jax=True solver is one entry here. A runner takes the jitted step,
# its mu-bound vector form step_vec, the starting x0 and the SolverOptions,
# and returns (x, iterations, converged). converged=None means the solver has
# no residual-based notion of its own and solve_scf decides from the
# residual at the returned x (lbfgs, whose L-BFGS-B stops on a gradient norm).

def _run_newton(step_jit, step_vec, x0, mu, o):
    return newton_solve(step_vec, x0, maxiter=o.maxiter, tol=o.maxerror,
            verbose=o.verbose, kick_steps=o.kick_steps)


def _run_fsolve(step_jit, step_vec, x0, mu, o):
    return fsolve_solve(step_vec, x0, maxiter=o.maxiter, tol=o.maxerror,
            xtol=o.maxerror/o.unit, # relative to the vector, not an energy
            verbose=o.verbose, kick_steps=o.kick_steps)


def _run_newton_krylov(step_jit, step_vec, x0, mu, o):
    return newton_krylov_solve(step_vec, x0, maxiter=o.maxiter, tol=o.maxerror,
            verbose=o.verbose, gmres_tol=o.gmres_tol,
            gmres_restart=o.gmres_restart, kick_steps=o.kick_steps)


def _run_fixed_point(step_jit, step_vec, x0, mu, o):
    # the mu fixed_point_solve tracks is superseded by the fresh
    # step_jit(x, mu) call in solve_scf, so it is dropped here
    mix = 0.3 if o.mix is None else o.mix # mix=None means not given
    x, _, ite, converged = fixed_point_solve(step_jit, x0, mu, o.dirs, o.n,
            mix=mix, maxiter=o.maxiter, tol=o.maxerror, verbose=o.verbose,
            callback_mf=o.callback_mf)
    return x, ite, converged


def _run_lbfgs(step_jit, step_vec, x0, mu, o):
    residual_loss = jax.jit(lambda x: jnp.sum((step_vec(x) - x) ** 2))
    x, ite = lbfgs_solve(residual_loss, x0, maxiter=o.maxiter, tol=o.maxerror,
            verbose=o.verbose)
    return x, ite, None


def _run_levenberg_marquardt(step_jit, step_vec, x0, mu, o):
    return levenberg_marquardt_solve(step_vec, x0, maxiter=o.maxiter,
            tol=o.maxerror, verbose=o.verbose)


def _run_broyden_mixing(step_jit, step_vec, x0, mu, o):
    # only ever calls step_vec as a black box, which accepts numpy input
    from .broydenmixing import broyden_mixing_solve
    # mix is the mixing factor of the linear warm-up, as in the numpy
    # engine; when not given, broyden_mixing_solve's own lam applies
    bm_kwargs = dict() if o.mix is None else dict(lam=o.mix)
    x, ite, converged = broyden_mixing_solve(step_vec, x0, maxiter=o.maxiter,
            tol=o.maxerror, verbose=o.verbose, unit=o.unit, **bm_kwargs)
    return jnp.asarray(x), ite, converged


# The use_jax=True solvers, shared by both routes into this engine
# (Vinteraction through generic_densitydensity_jax, VJinteraction through
# vjinteraction_jax). Only "fixed_point" works on concrete numpy arrays
# between iterations, so it is the only one that can apply callback_mf
_JAX_SOLVERS = {
        "newton": _run_newton,
        "fsolve": _run_fsolve,
        "newton_krylov": _run_newton_krylov,
        "fixed_point": _run_fixed_point,
        "lbfgs": _run_lbfgs,
        "levenberg_marquardt": _run_levenberg_marquardt,
        "broyden_mixing": _run_broyden_mixing,
        }

# Names that describe what a solver does rather than the algorithm behind
# it, documented by spinspin.VJinteraction: "error_gradient" minimizes the
# SCF residual (currently by Levenberg-Marquardt, previously by L-BFGS-B)
# and "linear_mixing" is plain linear mixing
_JAX_SOLVER_ALIASES = {
        "linear_mixing": "fixed_point",
        "error_gradient": "levenberg_marquardt",
        }

_SOLVERS_WITH_CALLBACK_MF = ("fixed_point",)

# The solvers that read mix: fixed_point mixes with it, and broyden_mixing
# uses it for its linear warm-up. The others step on their own damping
_SOLVERS_WITH_MIX = ("fixed_point", "broyden_mixing")


def warn_if_mix_unused(solver, mix):
    """Warn when mix is given to a solver that never reads it, rather than
    dropping it in silence. mix=None means it was not given. The solver is
    resolved first either way, so a misspelled name raises here"""
    name = resolve_jax_solver(solver)
    if mix is not None and name not in _SOLVERS_WITH_MIX:
        warnings.warn("mix=%r has no effect for solver=%r (only "
                "solver=\"fixed_point\"/\"linear_mixing\" and "
                "\"broyden_mixing\" use linear mixing)" % (mix, solver),
                stacklevel=3)


def get_jax_solver_names():
    """Every solver= name the use_jax=True engine accepts, aliases included"""
    return sorted(set(_JAX_SOLVERS) | set(_JAX_SOLVER_ALIASES))


def resolve_jax_solver(solver):
    """The registry name behind a solver= value, or ValueError listing the
    accepted ones"""
    name = _JAX_SOLVER_ALIASES.get(solver, solver) \
            if isinstance(solver, str) else solver
    if name not in _JAX_SOLVERS:
        raise ValueError("unknown solver %r for use_jax=True; the accepted "
                "ones are %s" % (solver, ", ".join(repr(s) for s in
                get_jax_solver_names())))
    return name


class SolverOptions:
    """The tuning knobs solve_scf passes on to the solver runners"""
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def solve_scf(step_jit, x0, mu, dirs, n, solver, maxiter, maxerror, mix,
        verbose, gmres_tol, gmres_restart, callback_mf=None, kick_steps=60,
        unit=1.):
    """Shared solver dispatch for generic_densitydensity_jax's and
    vjinteraction_jax.generic_vjinteraction_jax's use_jax=True paths --
    drives x0 to a fixed point of step_jit with whichever solver= was
    requested (any name in get_jax_solver_names(), aliases resolved through
    resolve_jax_solver), then evaluates step_jit exactly ONCE more at the
    converged x to get everything callers need: final_mu, xfinal/dm/es/occ,
    and (solver="lbfgs" only, which has no residual-based convergence
    notion of its own) the SCF-residual convergence check.

    Passing the ORIGINAL mu (not each solver's own possibly-different
    "final" mu) into that single trailing step_jit call is exactly correct:
    when a filling target is active (step_jit was built with n_occ_total
    set) step()'s mu_eff ignores its mu argument entirely and resolves it
    from n_occ_total instead, and for a fixed mu every solver's converged x
    already has mu_eff == mu by construction.

    Returns (x, final_mu, ite, converged, dm, es, occ, residual), residual
    being the error F(x)-x at the returned x, F with callback_mf in it when
    there is one, in the norm the solver holds to maxerror: the L2 norm for
    "broyden_mixing" and the largest entry for the others. callback_mf (applied
    on concrete numpy arrays each iteration) is only possible for
    solver="fixed_point"; every other solver needs x to stay a jax value
    throughout, and raises NotImplementedError when given one. kick_steps
    is the number of linear-mixing steps in each kick that moves the Newton
    solvers (newton, newton_krylov, and newton after a stalled fsolve) off a
    stationary point of the merit; 60 was tuned on one system, a biased
    antiferromagnetic chain, so a case that stalls may want another. unit is
    the unit of energy of x, for "broyden_mixing"."""
    name = resolve_jax_solver(solver)
    if isinstance(kick_steps, bool) or not isinstance(kick_steps,
            (int, np.integer)) or kick_steps < 1:
        raise ValueError("kick_steps must be a positive integer, the "
                "number of linear-mixing steps in each kick, got %r"
                % (kick_steps,))
    if callback_mf is not None and name not in _SOLVERS_WITH_CALLBACK_MF:
        raise NotImplementedError("solver=%r cannot apply "
                "callback_mf/constraints (they need concrete numpy "
                "arrays each iteration, incompatible with jax tracing); "
                "use solver=\"fixed_point\" instead" % (solver,))
    # not wrapped in jax.jit here: step_jit already dispatches into the
    # cached, once-jitted core built by build_step_function/_get_step_core
    # (see there), and jax.jacfwd/jvp/vjp/grad trace through a plain Python
    # function calling an already-jitted one without trouble
    step_vec = lambda x: step_jit(x, mu)[0]
    options = SolverOptions(dirs=dirs, n=n, maxiter=maxiter, maxerror=maxerror,
            mix=mix, verbose=verbose, gmres_tol=gmres_tol,
            gmres_restart=gmres_restart, callback_mf=callback_mf,
            kick_steps=kick_steps, unit=unit)
    x, ite, converged = _JAX_SOLVERS[name](step_jit, step_vec, x0, mu,
            options)

    xfinal, dm, es, occ, final_mu = step_jit(x, mu)
    final_mu = float(final_mu)
    if callback_mf is not None: # the field the loop compares x with
        xfinal = _apply_callback(callback_mf, xfinal, dirs, n)
    if name=="broyden_mixing": residual = float(jnp.linalg.norm(xfinal - x))
    else: residual = float(largest_modulus(xfinal - x)) # reached SCF error
    if converged is None:
        # scf.converged still means the same thing here as for every other
        # solver -- the actual SCF residual, not L-BFGS-B's own gradient-norm
        # stopping criterion (see lbfgs_solve's docstring)
        converged = bool(residual < maxerror)
    return x, final_mu, ite, bool(converged), dm, es, occ, residual


def _projected_step(step_jit, v, dirs, n, project_dm, compute_dd,
        compute_cross, add_dagger):
    """step_jit with the mean field built from the projected density
    matrix, mfconstrains.dm_projection, as the numpy engine builds it. The
    mean field is linear in the density matrix, so the one of the
    projected dm is the one step_jit gives minus the one of the part the
    projection removes, which is computed in numpy on concrete arrays. So
    this step cannot be traced, which only the "fixed_point" solver allows,
    the same as for callback_mf"""
    from .densitydensity import get_mf_normal
    v_np = {d: np.asarray(v[d]) for d in v}
    zero = np.zeros((n, n), dtype=np.complex128)
    def step(x, mu):
        xnew, dm, es, occ, mu_eff = step_jit(x, mu)
        dm_np = {d: np.asarray(dm[d]) for d in dirs}
        pdm = project_dm(dm_np)
        removed = {d: dm_np[d] - pdm[d] for d in dirs}
        mf = get_mf_normal(v_np, removed, compute_dd=compute_dd,
                add_dagger=add_dagger, compute_cross=compute_cross)
        xr = flatten_mf({d: jnp.asarray(mf.get(d, zero),
                dtype=jnp.complex128) for d in dirs}, dirs)
        return xnew - xr, dm, es, occ, mu_eff
    return step


@chemical_potential_names
@mean_field_names
def generic_densitydensity_jax(h0, mf=None, v=None, nk=8, fermi=0.0,
        filling=None, T=None, mix=None, tol=None, maxiter=2000,
        solver="newton", compute_dd=True, compute_cross=True,
        add_dagger=True, verbose=0, callback_mf=None, load_mf=False,
        gmres_tol=1e-6, gmres_restart=20, kick_steps=60, project_dm=None,
        **kwargs):
    """JAX-differentiable analogue of densitydensity.generic_densitydensity.
    maxiter defaults to 2000 (the numpy engine's is 1000) since
    plain linear mixing from a cold/random start can need many hundreds of
    iterations at tight tolerance - see the "fixed_point" cases in the
    benchmark. solver="newton" converges in a handful of iterations when it
    converges at all, so this default is generous there too, never a
    bottleneck. solver="lbfgs" minimizes ||step(x)-x||^2 with jax.grad +
    scipy's L-BFGS-B instead of root-finding step(x)=x -- see
    vjinteraction_jax's module docstring for the "solver='lbfgs'" section
    (written for VJinteraction, but solve_scf/lbfgs_solve are the same
    generic machinery used here). solver="broyden_mixing" is a black-box
    mixing scheme (regularized, limited-memory multisecant Broyden mixing,
    arXiv:0801.3098) rather than a root-finder/gradient method -- see
    broydenmixing.py's module docstring. load_mf=True starts from an
    MF.pkl in the working directory, written by the numpy loop, when no mf
    is given and its shape fits. project_dm is the projection
    of the density matrix of the constraints, see _projected_step; it
    comes with a callback_mf, so only solver="fixed_point" takes it."""
    # the end of the use_jax=True call chain: a keyword nothing consumed
    # used to be dropped here in silence, so a misspelled kick_steps ran
    # with the default. integration="ed" is what the spinless
    # get_mean_field_hamiltonian always passes, and the only backend
    coupling = largest_coupling(density=[v]) # the unit without any hopping
    unit = energy_unit(h0,coupling)
    maxerror = loop_tol(tol,h0,coupling) # the convergence threshold of the loop
    mu = fermi # the chemical potential, when filling is None
    integration = kwargs.pop("integration", "ed")
    if integration != "ed":
        raise NotImplementedError("use_jax=True computes the density "
                "matrix by exact diagonalization only, integration=\"ed\"; "
                "integration=%r has no jax counterpart" % (integration,))
    from .densitydensity import reject_leftover_kwargs
    reject_leftover_kwargs(kwargs)
    if h0.has_eh:
        raise NotImplementedError("use_jax=True does not support the "
                "anomalous/BdG mean field yet; use the default (numpy) engine")
    # resolved up front, so a misspelled solver fails before any work
    warn_if_mix_unused(solver, mix)
    if T is None:
        T = default_T_jax*unit # in units of the hopping
    elif T <= 0:
        raise ValueError("T=%r is not usable with use_jax=True: occupations "
                "are occ=sigmoid(-(e-mu)/T), so T<=0 (including exactly 0) "
                "divides by a non-positive number and produces NaN/Inf, "
                "unlike the numpy engine's T=0 hard Fermi step -- pass a "
                "small positive T instead (e.g. this module's own default, "
                "default_T_jax=%r times the largest hopping)" % (T, default_T_jax))
    h1 = h0.copy()
    h1 = h1.get_dense()
    h1.nk = nk
    h1.temperature = T # the smearing observables read it at
    h1.filling = h1.filling_nk = None # set below at a held filling
    h1.simplex_filling = None # no simplex weights here
    h1.loop_terms = None # nor what a sum of loops left in the start
    h1.holds_filling = None # set below too
    h1.integration = "ed" # the sum over the uniform k-mesh
    hop0 = hamiltonian2dict(h1)  # numpy dict, bare hoppings
    n = hop0[(0, 0, 0)].shape[0]
    dirs = sorted(v.keys())
    if (0, 0, 0) not in dirs:
        dirs = [(0, 0, 0)] + dirs
    dirs_all = sorted(set(hop0.keys()) | set(dirs))
    ks = jnp.asarray(np.array(h1.geometry.get_kmesh(nk=nk)), dtype=jnp.float64)
    if mf is None and load_mf: # MF.pkl, if it fits
        from .densitydensity import load_cached_mf
        mf = load_cached_mf(h1)
    if mf is None:
        mf0 = dict()
        for d in dirs:
            mf0[d] = unit*np.exp(1j*np.random.random((n, n)))
        mf0[(0, 0, 0)] = mf0[(0, 0, 0)] + mf0[(0, 0, 0)].T.conjugate()
        mf = mf0
    elif isinstance(mf, str):
        from ..meanfield import guess
        mf = guess(h0, mode=mf, coupling=coupling)
    mf = obj2mf(mf,h0)
    # mf need not cover every direction in dirs (e.g. a nearest-neighbor-only
    # guess like mode="kekule" combined with a longer-range V1+V2
    # interaction): missing directions start at zero, matching the old
    # engine's implicit behavior (MultiHopping addition treats an absent
    # key as a zero contribution)
    zero_n = jnp.zeros((n, n), dtype=jnp.complex128)
    x0 = flatten_mf({d: jnp.asarray(mf[d], dtype=jnp.complex128)
        if d in mf else zero_n for d in dirs}, dirs)
    n_occ_total = None
    if filling is not None:
        n_tot = n * ks.shape[0]
        # not rounded: between two whole numbers of states the level at
        # the Fermi energy is partly occupied, as in
        # spectrum.get_fermi_energy_T
        n_occ_total = float(filling * n_tot)
        n_occ_total = min(max(n_occ_total, 0.), float(n_tot)) # every state, or none
    # not wrapped in an extra jax.jit: build_step_function's returned
    # closure already dispatches into a cached, once-jitted core shared
    # across every call with this same structural shape -- see
    # build_step_function/_get_step_core's docstrings
    step_jit = build_step_function(hop0, v, ks, dirs, dirs_all, T,
            compute_dd, compute_cross, add_dagger, n_occ_total=n_occ_total)
    if project_dm is not None: # the mean field of the projected dm
        step_jit = _projected_step(step_jit, v, dirs, n, project_dm,
                compute_dd, compute_cross, add_dagger)
    x, final_mu, ite, converged, dm, es, occ, residual = solve_scf(step_jit, x0, mu,
            dirs, n, solver, maxiter, maxerror, mix, verbose, gmres_tol,
            gmres_restart, callback_mf=callback_mf, kick_steps=kick_steps,
            unit=unit)
    mf_final = unflatten_mf(x, dirs, n)
    dm_np = {d: np.asarray(dm[d]) for d in dirs}
    mf_np = hermitian_mean_field({d: np.asarray(mf_final[d]) for d in dirs})
    v_np = {d: np.asarray(v[d]) for d in v}
    hop_final = dict()
    for d in dirs_all:
        m = np.asarray(hop0[d]) if d in hop0 else np.zeros((n, n), dtype=complex)
        if d in mf_np:
            m = m + mf_np[d]
        hop_final[d] = m
    h_final = h1.copy()
    set_hoppings(h_final, hop_final)
    # Measure the returned Hamiltonian from the Fermi level, as the numpy
    # engine's callback_h (densitydensity.densitydensity) does: a filling
    # target sets h.fermi and shifts by it, a fixed mu only shifts by mu and
    # leaves .fermi unset. The total energy then comes from the same
    # h.get_total_energy call on the shifted h, plus the fermi*N add-back for
    # a filling target, rather than from sum(occ*es) on the unshifted
    # spectrum, which is off by mu*N at a fixed nonzero mu.
    # vjinteraction_jax.generic_vjinteraction_jax does the same
    if n_occ_total is not None:
        h_final.fermi = final_mu
        # the filling the loop held, read back by the readouts
        # (temperaturetk.occupations)
        h_final.filling,h_final.filling_nk = filling,nk
    # one filling held, or a given chemical potential
    # (chitk.channelchi.holds_number)
    h_final.holds_filling = n_occ_total is not None
    from .superscf import record_loop_state
    record_loop_state(h_final,maxerror) # no condensate and no cut here
    h_final.shift_fermi(-final_mu)
    record_loop_shift(h_final, final_mu) # see obj2mf
    etot = h_final.get_total_energy(nk=nk)
    if n_occ_total is not None:
        etot += h_final.fermi * n * filling
    # the double counting of the mean field the loop used, after the
    # compute_dd and compute_cross flags and any callback_mf, as the numpy
    # engine does (densitydensity.get_dc_energy_mf)
    etot = float(np.real(etot)) + float(np.real(get_dc_energy_mf(mf_np, dm_np)))
    scf = SCF()
    scf.hamiltonian = h_final
    scf.hamiltonian.V = v
    scf.hamiltonian0 = h0
    scf.mf = mf_np
    scf.dm = dm_np
    scf.v = v
    scf.tol = maxerror
    scf.energy_unit = unit # see convergence.charge_tol
    scf.converged = bool(converged)
    if not scf.converged:
        # unconditional (not gated on verbose), matching the numpy engine's
        # own "No convergence has been reached..." print
        print("No convergence has been reached in", ite,
                "iterations (solver=%r), stopping" % (solver,))
    scf.total_energy = etot
    scf.mu = final_mu
    scf.iterations = ite
    scf.residual = residual
    from .convergence import record_charge, dm_charge, check_charge
    record_charge(scf, dm_charge(dm_np), None if n_occ_total is None
            else filling*n, T=T, nkpoints=int(ks.shape[0]), engine="jax")
    check_charge(scf) # the convergence contract, scftk/convergence.py
    if verbose > 1:
        print("##################")
        print("Total energy", etot)
        print("Converged", scf.converged, "in", ite, "iterations")
        print("##################")
    return scf


@chemical_potential_names
@mean_field_names
def densitydensity_jax(h, filling=0.5, fermi=None, verbose=0, **kwargs):
    """JAX drop-in for densitydensity.densitydensity"""
    mu = fermi # the fixed chemical potential, None finds it from filling
    if h.has_eh:
        raise NotImplementedError("use_jax=True does not support the "
                "anomalous/BdG mean field yet; use the default (numpy) engine")
    h = h.get_multicell()
    h = h.get_dense()
    if mu is not None:
        return generic_densitydensity_jax(h, fermi=mu, filling=None,
                verbose=verbose, **kwargs)
    else:
        return generic_densitydensity_jax(h, fermi=0.0, filling=filling,
                verbose=verbose, solver=kwargs.pop("solver", "fixed_point"),
                **kwargs)
