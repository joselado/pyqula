"""The convergence contract of the mean-field loops, and the error raised
when a loop does not meet it.

A mean-field loop is converged when its field changes by less than tol, an
energy (1e-5 of the largest hopping by default, loop_tol),
and the density matrix it returns holds the requested charge to tol in
total, |N - N0| < tol electrons per unit cell with tol in units of the
largest hopping (charge_tol), in every engine: exact
diagonalization, KPM, the jax engines, the paired (Bogoliubov-de Gennes)
loops and the ultracell. A loop at a fixed chemical potential (fermi=) has
no requested charge and is held to the change of its field alone.

The engines record on their SCF object .iterations, .residual (the last
error of the loop) and .tol, and through record_charge the charge of the
density matrix they return: .charge, .charge0 (None at a fixed chemical
potential) and .charge_residual = |charge - charge0|. check_charge then
sets .converged=False when the charge misses and records what held it in
.held_by (one of HELD_BY), with the details in .held_message.
require_converged raises MeanFieldConvergenceError with a message that
names what held the loop and what to do about it.

The get_*_mean_field_hamiltonian methods raise it, and so do the public
engines of meanfield.py (meanfield.Vinteraction, VJinteraction, SzSz, ...),
unless they are called with check_convergence=False, which returns the SCF
object with .converged=False. The scftk engines underneath never raise it:
they return their SCF object, for the library code that handles a failed
loop itself."""
import numpy as np
from ..multicell import energy_unit


class MeanFieldConvergenceError(RuntimeError):
    """Raised when a mean-field loop stops before reaching its tol, in the
    change of its field or in the charge of its density matrix. The
    unconverged SCF object is kept as .scf (its .hamiltonian and
    .total_energy are the last iterate, not a self-consistent answer), and
    .scf.held_by says what held it."""
    def __init__(self, message, scf=None):
        super().__init__(message)
        self.scf = scf


# what can hold a loop, set by the engines in scf.held_by; None is the
# change of the field (the loop reached maxiter)
HELD_BY = ("charge", # the field converged, the charge did not
        "zero_temperature", # T=0 with a filling that is not a whole count
        "kpm_single", # the noise of the KPM trace in single precision
        "kpm_nambu", # the KPM loop of a Nambu h at a filling
        "paired", # the chemical potential of a paired state
        "stop_file", # a STOP file in the working directory
        "multipliers", # the Lagrange multipliers and the chemical potential
                # that hold the occupations of the Kondo lattice were not found
        "decaying", # the field decays towards the trivial solution zero
        )

# the causes that hold the charge whatever the loop does, so that they are
# named even when the loop also stopped at maxiter
_STRUCTURAL = ("zero_temperature", "kpm_nambu", "paired")


def dm_charge(dm, has_eh=False):
    """Electrons per unit cell held by a density matrix {d: matrix}: the
    trace of the electron block of its onsite matrix dm[(0,0,0)], dense or
    sparse. Only meaningful when every diagonal entry was computed"""
    if has_eh:
        from .superscf import get_charge_bdg
        return get_charge_bdg(dm)
    return float(np.real(dm[(0,0,0)].diagonal().sum()))


def has_full_diagonal(dm, has_eh=False):
    """Whether the onsite matrix of a sparse density matrix stores every
    electron diagonal entry, so that dm_charge counts every electron. A
    dense matrix always does"""
    from scipy.sparse import issparse
    m = dm[(0,0,0)]
    if not issparse(m): return True
    m = m.tocoo()
    idx = np.arange(m.shape[0])
    if has_eh: idx = idx[idx % 4 < 2] # the electrons of the Nambu spinor
    stored = np.unique(m.row[m.row==m.col])
    return bool(np.all(np.isin(idx, stored)))


def mesh_size(nk, dimensionality):
    """The number of k-points of the mesh nk (a number, or one per
    direction) in that many dimensions"""
    if np.ndim(nk)==0: return int(nk)**dimensionality
    return int(np.prod(np.asarray(nk)[:dimensionality]))


def couples_every_orbital(vs, n, tol=1e-10):
    """Whether the interaction dictionaries vs (one or a list) couple
    every one of the n electron orbitals, so that a KPM density matrix,
    which computes the occupation of every orbital the interaction reads,
    holds every diagonal entry even when it is stored as a dense matrix
    with zeros elsewhere"""
    from scipy.sparse import coo_matrix
    if isinstance(vs, dict): vs = [vs]
    seen = np.zeros(n, dtype=bool)
    for v in vs:
        if v is None: continue
        for m in v.values():
            m = coo_matrix(m)
            keep = np.abs(m.data) > tol
            seen[m.row[keep]] = True
            seen[m.col[keep]] = True
    return bool(np.all(seen))


def record_charge(scf, charge, charge0, T=None, nkpoints=None,
        measure="trace", engine=None):
    """Record on scf the electrons per cell of the density matrix it
    returns, charge (None when the engine cannot count them), the
    requested ones, charge0 (None at a fixed chemical potential), and
    charge_residual = |charge - charge0|, None when either is None.
    T is the temperature of the loop and nkpoints the number of k-points
    of its mesh, measure says how the charge was counted ("trace" of the
    returned density matrix, or "kpm" for the trace moments of the
    Chebyshev expansion)"""
    scf.charge, scf.charge0 = charge, charge0
    if charge is None or charge0 is None: scf.charge_residual = None
    else: scf.charge_residual = abs(charge - charge0)
    scf.temperature, scf.nkpoints = T, nkpoints
    scf.charge_measure, scf.engine = measure, engine
    return scf


def largest_coupling(exchange=(), density=()):
    """The largest coupling of the interaction dictionaries of a loop, dense
    or sparse. A V of a pair is stored halved, and a J halved and with the
    1/4 of Sz_i Sz_j too"""
    def largest(vs):
        return max([float(abs(m).max()) for v in vs if v is not None
                for m in v.values()], default=0.)
    return max(8.*largest(exchange), 2.*largest(density))


def loop_tol(tol, h, coupling=0.):
    """The tolerance of a mean-field loop of the bare Hamiltonian h, in the
    units of h: tol, or 1e-5 times its unit of energy (multicell.energy_unit,
    the largest hopping of h, or the coupling without any hopping) when it
    is None, so that the state of the default does not depend on the unit of
    energy"""
    return 1e-5*energy_unit(h, coupling) if tol is None else tol


def loop_temperature(T, unit):
    """The temperature of a mean-field loop whose unit of energy is unit: T,
    or 1e-7 of the unit when it is None, a zero temperature that shares the
    electrons of a degenerate level"""
    return 1e-7*unit if T is None else T


def charge_tol(scf):
    """The largest |N-N0| of a converged loop, in electrons: its tol, an
    energy, over the largest hopping, scf.energy_unit. A loop whose tol is
    a plain number (the Kondo and the Anderson lattices) sets no
    energy_unit and holds the charge to tol itself"""
    return scf.tol/getattr(scf, "energy_unit", 1.)


def charge_missed(scf):
    """Whether the density matrix of scf misses its requested charge by
    charge_tol or more"""
    miss = getattr(scf, "charge_residual", None)
    return miss is not None and miss >= charge_tol(scf)


def whole_count(scf):
    """Whether the requested charge is a whole number of states of the
    mesh, charge0 times the number of k-points"""
    n = scf.charge0*scf.nkpoints
    return abs(n - np.round(n)) < 1e-6


def check_charge(scf, held_by="charge", message=None):
    """The second half of the contract: a loop whose field converged but
    whose density matrix misses the requested charge (charge_tol) is not
    converged, and held_by (one of HELD_BY) with message, a sentence that
    says why, records what held it. A normal-state loop of exact
    diagonalization (engine "exact") at zero temperature that misses its
    charge is held by the temperature: its
    occupations are steps, which cannot hold a requested charge that is
    not a whole number of states of the mesh, and which split a level
    degenerate at the Fermi energy by the rounding of its energies even
    when it is (a paired loop fills its shell in part instead).
    A loop that did not converge in its field keeps held_by None, and the
    charge is reported with it. Returns scf"""
    if not hasattr(scf, "held_by"): scf.held_by = None
    if not hasattr(scf, "held_message"): scf.held_message = None
    if not charge_missed(scf) or scf.held_by=="stop_file": return scf
    if held_by=="charge" and getattr(scf, "engine", None)=="exact" and \
            scf.temperature is not None and scf.temperature==0. and \
            scf.nkpoints is not None:
        held_by, message = "zero_temperature", None
    # a loop stopped in its field keeps that cause, unless what held the
    # charge holds it whatever the loop does
    if scf.converged or held_by in _STRUCTURAL:
        scf.held_by, scf.held_message = held_by, message
    if scf.converged: # as the loops print at maxiter
        print("No convergence: %s" % _charge_sentence(scf))
    scf.converged = False
    return scf


def _fmt(x, spec):
    try: return format(float(x), spec)
    except (TypeError, ValueError): return "unknown"


def _charge_sentence(scf):
    """The charge of the returned density matrix against the requested"""
    return ("the density matrix holds %s electrons per unit cell for a "
            "requested %s, |N-N0| = %s, above %s" % (
            _fmt(scf.charge, ".10g"), _fmt(scf.charge0, ".10g"),
            _fmt(scf.charge_residual, ".2e"),
            _fmt(charge_tol(scf), ".1e")))


def _held_message(scf):
    """The message of require_converged for what held scf"""
    held = getattr(scf, "held_by", None)
    extra = getattr(scf, "held_message", None)
    ite = getattr(scf, "iterations", None)
    ite = "an unrecorded number of" if ite is None else str(ite)
    res = _fmt(getattr(scf, "residual", None), ".2e")
    tol = _fmt(getattr(scf, "tol", None), ".1e")
    if held=="zero_temperature":
        n = _fmt(scf.charge0*scf.nkpoints, ".6g")
        if whole_count(scf):
            why = ("The filling asks for %s electrons on the %s k-points of "
                    "the mesh, a whole number, but a level of the mesh is "
                    "degenerate at the Fermi energy, and at T=0 the "
                    "occupations are steps, which cannot fill it in part"
                    % (n, scf.nkpoints))
        else:
            why = ("The filling asks for %s electrons on the %s k-points of "
                    "the mesh, not a whole number, and at T=0 the "
                    "occupations are steps, so the count was rounded"
                    % (n, scf.nkpoints))
        return ("the mean field cannot hold the requested charge at T=0: "
                "%s. %s. Use a temperature T>0 (the default is 1e-7 of the "
                "hopping), at which the level at the Fermi energy is partly occupied and "
                "holds the requested charge" % (_charge_sentence(scf), why))
    if held=="kpm_single":
        return ("the KPM mean field converged in its field, but %s. The "
                "charge comes from the trace of the Chebyshev expansion, "
                "which in single precision has a noise of about 1e-8 per "
                "state, and here that noise is above tol. Use "
                "kpm_prec=\"double\", or a tol above the noise" % (
                _charge_sentence(scf)))
    if held=="kpm_nambu":
        return ("the KPM mean field of a Nambu Hamiltonian at a filling "
                "takes the Fermi level of the normal state, so it does not "
                "hold the charge of the paired state: %s. Use exact "
                "diagonalization, integration=\"ed\", which holds the "
                "charge of the paired state, or a fixed chemical potential "
                "fermi= in place of filling=" % (_charge_sentence(scf)))
    if held=="paired":
        return ("the paired mean field does not hold its charge: %s. %s"
                % (_charge_sentence(scf), extra))
    if held=="multipliers":
        miss = _fmt(getattr(scf, "multipliers_error", None), ".2e")
        return ("the mean field stopped after %s iterations: the multipliers "
                "of the constraint, the level lam of every moment, and the "
                "chemical potential could not hold one fermion on every "
                "moment and the requested number of conduction electrons "
                "for the fields of that iteration, and the error of those "
                "occupations reached %s, above tol=%s. %s. It fails when T "
                "is far below the spacing of the levels near the chemical "
                "potential, where the occupations are close to steps, or "
                "from a seed mf= far from the solution; use a larger T, a "
                "seed closer to the solution, or a larger cap of Newton "
                "steps" % (ite, miss, tol,
                "The search on them ran out of steps" if extra is None
                else extra))
    if held=="decaying":
        return ("the mean field did not converge in %s iterations: its "
                "field decays towards zero at every iteration, so the "
                "error relative to the field stays at %s, above tol=%s. %s"
                % (ite, res, tol, extra))
    if held=="stop_file":
        return ("the mean field did not converge: a STOP file in the "
                "working directory stopped it after %s iterations" % ite)
    if held=="charge":
        return ("the mean field converged in its field after %s iterations, "
                "but %s. Try a larger maxiter or a smaller mix, so that the "
                "chemical potential settles with the field%s" % (ite,
                _charge_sentence(scf), "" if extra is None else ". "+extra))
    out = ("the mean field did not converge in %s iterations: the error "
            "reached %s, above tol=%s" % (ite, res, tol))
    if charge_missed(scf): out += ", and " + _charge_sentence(scf)
    return out + (". Try a larger maxiter, a smaller mix (or a larger one, "
            "if the loop is only slow), another initial guess mf=, or fix "
            "the random seed with np.random.seed() before the call, so that "
            "a random guess is reproducible")


def require_converged(scf):
    """Raise MeanFieldConvergenceError unless scf.converged, with a message
    that names what held the loop (scf.held_by) and the remedy; the error
    keeps scf as .scf"""
    if scf.converged: return
    raise MeanFieldConvergenceError(_held_message(scf), scf=scf)
