"""Exact jax.grad-based replacement for the 2-point log-log secant
transporttk.kappa.get_power uses to estimate kappa = d(log G)/d(log t),
restricted to the case where it is both cheap and provably exact: a
LocalProbe (always 1D, see LocalProbe's own docstring) at zero
temperature, whose probe lead is NOT itself superconducting (so
transporttk.didv.didv's "auto" dispatch routes through the BdG "smatrix"
formula, not the Floquet-Keldysh one).

Why this case is cheap: LocalProbe.get_central_gmatrix's only place the
probe-sample coupling `T` enters is as a scalar multiplying the coupling
block (hlist[0][1] = -P.lead.inter*P.T); neither the probe's own
selfenergy (the Sancho-Rubio iteration) nor the sample's local selfenergy
depends on T at all. So the expensive part is computed once, reusing the
library's own LocalProbe.get_selfenergy/get_central_gmatrix unchanged, and
only the cheap T-dependent tail -- a small 2N x 2N complex matrix inverse
plus a Fisher-Lee trace -- is re-expressed in jax.numpy so jax.grad can
differentiate it exactly, instead of sampling G at two nearby couplings
(T*exp(-0.1) and T*exp(0.1), see transporttk.kappa.secant_couplings)
and fitting a secant slope through them.

Because that tail is a hand-reimplementation of transporttk.smatrix's
formula (minus unitarize.check_and_fix's unitarity correction), kappa_branch cross-checks its own G(T) against
one reference get_smatrix(...,check=True) call (reusing the already-solved
selfenergies) each time and raises if they disagree beyond
`_reference_rtol`; get_kappa_ratio_jax turns that into a clean fallback
rather than ever returning a silently-wrong value.

Measured on one core, process time, interleaved runs, after the jit
compilation (bug_audit_10.md, finding 6): an s-wave chain sample (Delta=0.1,
T=0.2, delta=1e-3, 21 energies) takes 0.52 s against 0.74 s for the secant,
1.4x; a 2D d-wave square-lattice sample (examples/transport/
localprobe_kappa_2D with delta=1e-2, 2 energies) 0.56 s against 0.59 s,
1.05x, since there the sample Green's function, solved once per branch on
both paths, is nearly all of the cost. Both include the reference
cross-check above, which reuses the solved selfenergies: before the key of
the sample selfenergy was fixed it missed them, solved the sample twice per
branch, and the 2D case took 1.1 s, slower than the secant. The two paths
agree to about 3e-4 out of O(1) values (3e-3 with the old window
[0.9T,1.1T], not centred in log t) -- that residual is the secant's
own finite-difference bias (confirmed by tightening the secant window),
not error introduced here. See tests/transport/test_kappa_jax.py.

Not covered here (get_kappa_ratio_jax returns None so callers fall back to
transporttk.kappa's numeric path): finite temperature
(get_kappa_finite_temperature_energies), a superconducting probe lead
(Floquet-Keldysh dc_current on a superconducting sample, e.g.
examples/transport/decay_constant_keldysh, and the scattering matrix with
the reflection of the sample on a normal one),
and Heterostructure (as opposed to LocalProbe) objects.
"""
import numpy as np

from .. import algebra
from .localprobe import LocalProbe
from .smatrix import delta_smatrix, lead_units
from .didv import _lead_is_superconducting

dagger = algebra.dagger

# Relative tolerance for cross-checking G(T) (from the jax tail's raw
# Fisher-Lee formula) against the reference transporttk.smatrix.get_smatrix
# result (which applies unitarize.check_and_fix when the S-matrix's own
# unitarity error exceeds its threshold, ~100*delta_smatrix -- see
# kappa_branch's docstring for why this check exists).
_reference_rtol = 1e-6

from .. import gpu # before jax, see pyqula/gpu.py
import jax
gpu.apply() # follow the package-wide CPU/GPU switch, see pyqula/gpu.py
import jax.numpy as jnp


def applicable(ht):
    """Whether get_kappa_jax's exact-gradient shortcut is valid for this
    branch object (as produced by transporttk.kappa.generate_HT) --
    structural checks only, not the reference coupling T (callers check
    T!=0 themselves once T is known)."""
    if not isinstance(ht, LocalProbe): return False
    if not ht.has_eh: return False
    if _lead_is_superconducting(ht.lead): return False
    return True


def _branch_arrays(ht, energy):
    """Numpy-side prep: selfenergies (unchanged library code, computed
    once, since they don't depend on ht.T) plus the constant matrix blocks
    the jax-side T-dependent tail needs. Assumes ht.T is already the
    reference coupling to build the coupling block at (kappa_branch sets
    it before calling this)."""
    # the broadening of each lead, as smatrix.get_smatrix takes it
    delta = np.minimum(ht.delta, delta_smatrix*lead_units(ht))
    selfl = ht.get_selfenergy(energy, delta=delta[0], lead=0, pristine=True)
    selfr = ht.get_selfenergy(energy, delta=delta[1], lead=1, pristine=True)
    T0 = ht.T
    hlist = ht.get_central_gmatrix(selfl=selfl, selfr=selfr, energy=energy)
    A = np.array(algebra.todense(hlist[0][0]))
    D = np.array(algebra.todense(hlist[1][1]))
    off0 = np.array(algebra.todense(hlist[0][1]))
    C = -off0/T0  # so that hlist[0][1](t) = -C*t reproduces off0 at t=T0
    gammal = 1j*(selfl - dagger(selfl))
    gammar = 1j*(selfr - dagger(selfr))
    gl = np.array(algebra.sqrtm(gammal))
    gr = np.array(algebra.sqrtm(gammar))
    n = A.shape[0]
    from ..sctk.reorder import block2nambu_matrix
    R = np.array(block2nambu_matrix(np.zeros((n, n))).todense())
    return A, D, C, gl, gr, R, delta, selfl, selfr


def _logG(logt, A, D, C, gl, gr, R):
    """log of didv_BdG's conductance formula (2*Reh+Te, see
    transporttk.didv.btk_probabilities), restricted to the T-dependent
    tail -- see this module's docstring for why selfenergies (baked into
    A, D, gl, gr, all T-independent constants here) don't need to be
    inside this traced function."""
    n = A.shape[0]
    half = n//2
    iden_n = jnp.eye(n, dtype=jnp.complex128)
    t = jnp.exp(logt).astype(jnp.complex128)
    off = -C*t
    M = jnp.block([[A, off], [jnp.conj(off).T, D]])
    Minv = jnp.linalg.inv(M)
    g11 = Minv[:n, :n]
    g21 = Minv[n:, :n]
    s00 = -iden_n + 1j*gl@g11@gl  # reflection block, Fisher-Lee
    s10 = 1j*gr@g21@gl  # transmission out of the probe, Fisher-Lee
    Rh = jnp.conj(R).T
    rr = R@s00@Rh  # reorder into (electron,hole) block form
    reh = rr[half:n, 0:half]  # electron in, hole out
    te = (s10@Rh)[:, 0:half]  # electron columns of the transmission
    # |z|^2 as Re(conj(z) z), whose gradient is finite at z=0, where the
    # gradient of abs is not
    Reh = jnp.sum(jnp.real(jnp.conj(reh)*reh))
    Te = jnp.sum(jnp.real(jnp.conj(te)*te))
    return jnp.log(2*Reh + Te)

_grad_logG = jax.jit(jax.grad(_logG, argnums=0))
_logG_jit = jax.jit(_logG)


def _reference_G(ht, energy, T, delta, selfl, selfr):
    """G(T) from the library's own get_smatrix+didv_BdG formula, which
    (unlike _logG's raw Fisher-Lee tail) applies unitarize.check_and_fix
    whenever the S-matrix's own unitarity error exceeds threshold. Reuses
    the already-solved selfl/selfr via LocalProbe's selfenergy cache
    (keyed exactly as get_smatrix's own ht.get_selfenergy(energy,
    delta=delta,lead=...,pristine=True) calls would key it -- see
    LocalProbe.get_selfenergy) so this doesn't re-run the expensive
    Sancho-Rubio/sample-GF solve."""
    from .smatrix import get_smatrix
    prev_flag, prev_cache = ht.reuse_selfenergy, ht._selfenergy_cache
    ht.reuse_selfenergy = True
    ht._selfenergy_cache = {
        ht.selfenergy_key(energy, lead=0, delta=delta[0]): selfl,
        ht.selfenergy_key(energy, lead=1, delta=delta[1]): selfr,
    }
    try:
        s = get_smatrix(ht, energy=energy, check=True)
    finally:
        ht.reuse_selfenergy = prev_flag
        ht._selfenergy_cache = prev_cache
    from .didv import btk_probabilities
    Reh, Te = btk_probabilities(ht, s)
    return 2*Reh + Te


def kappa_branch(ht, energy=0.0, T=None):
    """d(log G)/d(log t) at t=T (default ht.T), computed exactly via
    jax.grad instead of transporttk.kappa.get_power's secant fit. Raises
    if `applicable(ht)` is False, or the jax tail's raw (uncorrected)
    G(T) disagrees with the reference get_smatrix+check_and_fix result
    by more than `_reference_rtol` -- signalling that check_and_fix
    actually intervened, so the jax tail would be differentiating a
    formula the reference path doesn't return unmodified. Callers should
    use get_kappa_ratio_jax, which checks applicability first and never
    raises."""
    if T is None: T = ht.T
    if T == 0: raise ValueError("T must be nonzero")
    ht.T = T  # so the coupling block get_central_gmatrix builds matches T
    A, D, C, gl, gr, R, delta, selfl, selfr = _branch_arrays(ht, energy)
    args = [jnp.array(x, dtype=jnp.complex128) for x in (A, D, C, gl, gr, R)]
    logt = jnp.log(jnp.array(T, dtype=jnp.float64))

    G_jax = float(jnp.exp(_logG_jit(logt, *args)))
    G_ref = _reference_G(ht, energy, T, delta, selfl, selfr)
    # relative only: with an absolute floor of 1e-10 the check passed
    # anything once G < 1e-10, deep in a gap (bug_audit_10.md, finding 7)
    if not np.isclose(G_jax, G_ref, rtol=_reference_rtol, atol=0.):
        raise RuntimeError(
            f"kappa_jax G(T)={G_jax} disagrees with reference get_smatrix "
            f"G(T)={G_ref} beyond rtol={_reference_rtol} -- likely "
            "unitarize.check_and_fix intervening on the reference path; "
            "falling back to the numeric secant.")

    return float(_grad_logG(logt, *args))


def get_kappa_ratio_jax(ht_sc, ht_normal, energy=0.0, T=1e-2, **kwargs):
    """Exact-gradient analog of transporttk.kappa.get_kappa_ratio's ks1/ks2
    for two already-built SC/normal branch objects (see
    transporttk.kappa.generate_HT). Returns None (never raises) whenever
    the fast path doesn't apply or fails to converge, so callers can
    unconditionally fall back to the numeric secant path for both
    branches on None."""
    if T == 0: return None
    if not (applicable(ht_sc) and applicable(ht_normal)): return None
    try:
        k1 = kappa_branch(ht_sc, energy=energy, T=T)
        k2 = kappa_branch(ht_normal, energy=energy, T=T)
        ratio = k1/k2
    except Exception:
        return None
    if not np.isfinite(ratio): return None
    return ratio
