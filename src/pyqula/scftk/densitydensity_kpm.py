# KPM-based (Chebyshev, sparse) alternative to scftk/densitydensity.py
#
# This is a parallel implementation of the density-density mean-field SCF:
# same interaction dictionary "v" (U, V1, V2, V3, Vr), same mean-field
# update rule (get_mf/normal_term_ii/jj/ij/ji), same mixing/convergence
# logic -- reused directly from densitydensity.py -- but the density
# matrix itself is computed with kpmtk.densitymatrix_kpm.get_dm_kpm (which
# samples the same k-mesh as the exact-diagonalization path and gets each
# needed element via Chebyshev recursion on the small Bloch Hamiltonian
# H(k), instead of diagonalizing H(k)). Intended for large/sparse
# Hamiltonians where the diagonalization in the exact-diagonalization path
# becomes the bottleneck; only the "plain" (fixed-point mixing) solver is
# supported.
from .. import filewrite
from .oldnames import chemical_potential_names
from .oldnames import mean_field_names
import numpy as np
import os
from .. import filesystem as fs
import time
from ..multicell import energy_unit
from .convergence import loop_tol,loop_temperature,largest_coupling
from copy import copy, deepcopy

from .. import inout
from .. import algebra
from ..kpmtk.densitymatrix_kpm import get_dm_kpm, DEFAULT_NK, DEFAULT_NPOL

mf_file = "MF.pkl"  # same filename densitydensity.py uses

# NOTE: densitydensity.py itself is imported by meanfield.py, which this
# module is in turn imported from (meanfield.py exposes Vinteraction_kpm/
# hubbard_kpm) -- so densitydensity.py, this module, and meanfield.py form
# an import cycle. A module-level import of densitydensity.py's helpers
# anywhere in this file -- even at the bottom -- is only safe for entry
# orders where densitydensity.py has already fully finished loading by the
# time that line runs; it breaks if densitydensity.py itself is the first
# of the three modules touched (its own bottom import of ..meanfield fires
# before its *own* SCF class/obj2geometryarray are defined, and unwinding
# back through meanfield.py to this file's top-level import would then see
# a still-partial densitydensity module). Importing these names inside
# each function body instead (executed only when the function is actually
# *called*, long after every module involved has finished its own initial
# load) sidesteps the cycle regardless of which module a caller happens to
# import first.


# the keywords that tune the Chebyshev expansion of the density matrix. A
# loop that computes its density matrix in another way (exact
# diagonalization, the states of an ultracell) refuses them, since they
# would have no effect there; None is the default of each one
KPM_KEYWORDS = ("scale", "npol", "ne", "cores", "kpm_prec", "kpm_radius")


# the number of iterations in a row a KPM loop may spend with its field at
# rest (its change below tol) and the charge of its density matrix above
# tol, before it gives up (kpm_charge_stop). In single precision the trace
# is noise of about 1e-8 per state, which at a few times 1e4 states is
# above tol on most iterations, so without this the loop ran to maxiter,
# or stopped only on a dip of the noise (future_development/
# mean_field_survey.md). In double precision only the stops count, where
# the charge still misses after the extra step: a field that wanders
# below a loose tol leaves a lagged charge above it for a while (the
# 66-state flake at tol=3e-2 stopped after ten such iterations, 3.6e-2 off,
# where it converges with 1.7e-4 a few iterations later)
KPM_CHARGE_PATIENCE = 10


def kpm_single(kpm_prec):
    """Whether the Chebyshev recursion runs in single precision"""
    from ..kpmtk.densitymatrix_kpm import resolve_kpm_prec
    return resolve_kpm_prec(kpm_prec) == "single"


def kpm_charge_stop(scf, ite, diff, single):
    """The SCF object of a KPM loop whose field stopped moving while the
    charge of its density matrix, read from the trace of the expansion,
    stayed above tol: not converged, held by the noise of the trace in
    single precision, by the charge otherwise (scftk/convergence.py)"""
    scf.converged = False
    scf.iterations, scf.residual = ite, diff
    scf.held_by = "kpm_single" if single else "charge"
    scf.held_message = None
    return scf


def refuse_kpm_keywords(given, integration):
    """Raise a TypeError if any of the KPM keywords (KPM_KEYWORDS) in the
    dictionary given {name: value} was passed, i.e. is not None, to a loop
    whose density matrix comes from integration, which does not use them"""
    passed = [k for k in KPM_KEYWORDS if given.get(k) is not None]
    if passed:
        raise TypeError("the keyword(s) %s tune the Chebyshev expansion of "
                "integration=\"kpm\" and have no effect with integration=%r, "
                "which does not use it; leave them out, or use "
                "integration=\"kpm\"" % (", ".join(passed), integration))


@mean_field_names
def generic_densitydensity_kpm(h0, mf=None, mix=0.3, v=None, nk=DEFAULT_NK,
        tol=None, callback_mf=None, callback_dm=None, load_mf=False,
        compute_cross=True, compute_dd=True, verbose=1,
        compute_anomalous=True, compute_normal=True, maxiter=1000,
        T=None, callback_h=None,
        scale=None, npol=DEFAULT_NPOL, ne=None, cores=None, write=None,
        kpm_prec=None, fermi=None, kpm_radius=None, backend=None,
        project_dm=None, **kwargs):
    """KPM analogue of scftk.densitydensity.generic_densitydensity.
    Only the "plain" mixing solver is implemented (the alternate
    root-finding solvers there are not KPM-specific and are not needed for
    this backend). write=False keeps the converged mean field out of MF.pkl
    in the working directory. kpm_prec is the precision of the Chebyshev
    recursion, None for single on the GPU and double on the CPU (see
    kpmtk.densitymatrix_kpm.resolve_kpm_prec). fermi is a
    kpmtk.densitymatrix_kpm.LaggedFermi that shifts every Hamiltonian by
    its Fermi level, after callback_h, and whose filling error enters the
    convergence check as a charge, times the number of states, so the
    returned density matrix holds the requested charge to tol in total
    whatever the floor of the field. kpm_radius truncates the recursion of
    every starting orbital to the sites within that many hops
    (kpmtk/truncation.py), None for the full recursion. backend, for a
    sparse h0, replaces the KPM density matrix by backend.dm(h,needed),
    the ultracell states of ultracelltk.meanfield.SparseBackend, which is
    then also the fermi object when a filling is held. project_dm is the
    projection of the density matrix of the constraints, applied before
    the mean field is built and only there, as in
    densitydensity.generic_densitydensity; the onsite block of every site
    is then computed too, since the projection reads it."""
    coupling = largest_coupling(density=[v]) # the unit without any hopping
    unit = energy_unit(h0,coupling) # makes a charge an energy, for tol
    tol = loop_tol(tol,h0,coupling)
    T = loop_temperature(T,unit)
    maxerror = tol # the convergence threshold of the loop
    write = filewrite.resolve(write,True) # the call, else the global switch
    from .densitydensity import (get_mf, mix_mf, diff_mf, update_hamiltonian,
            hamiltonian2dict, set_hoppings, SCF, random_hermitian_guess,
            load_cached_mf, number_of_sites, reject_leftover_kwargs, stop_file,
            manual_stop)
    reject_leftover_kwargs(kwargs) # the end of the KPM call chain
    from .mfconstrains import obj2mf
    # a sparse Hamiltonian goes through the sparse counterparts of the
    # density matrix and the mean field (scftk/sparsemeanfield.py), so that
    # no n x n matrix is ever built; a dense one through the dense ones
    sparse = h0.is_sparse
    from . import sparsemeanfield
    if sparse:
        from scipy.sparse import csr_matrix
        v = {d: csr_matrix(m) for (d, m) in v.items()}
    h1 = h0.copy()
    h1.nk = nk
    h1.temperature = T # the smearing observables read it at
    h1.filling = h1.filling_nk = None # set by the caller at a held filling
    h1.simplex_filling = None # no simplex weights here
    h1.loop_terms = None # nor what a sum of loops left in the start
    h1.holds_filling = None # set by the caller too, which knows mu
    # how the density matrix is summed: the Chebyshev expansion, or the
    # ultracell states of backend
    h1.integration = "kpm" if backend is None else "ultracell"
    if mf is None:
        if load_mf: mf = load_cached_mf(h0) # MF.pkl, if it fits
        if mf is None:
            if sparse: mf = sparsemeanfield.random_guess(v,h1,scale=unit)
            else: mf = random_hermitian_guess(v,h1.intra.shape,scale=unit)
    elif type(mf) == str:
        from ..meanfield import guess
        mf = guess(h0, mode=mf, coupling=coupling)
    else: pass
    mf = obj2mf(mf,h0)
    if sparse: mf = sparsemeanfield.as_sparse(mf) # the loop stays sparse
    fs.rmfile(stop_file)
    hop0 = hamiltonian2dict(h1)
    # the density-matrix entries the mean field reads, once
    norb = h1.intra.shape[0]
    needed = sparsemeanfield.needed_entries(v,norb,has_eh=h0.has_eh,
            onsite_blocks=project_dm is not None)
    if sparse:
        from ..kpmtk.densitymatrix_kpm import get_dm_kpm_sparse
        def get_dm(h, trace=False, slope=False):
            if backend is not None: # no trace: its Fermi level is exact
                out = backend.dm(h, needed)
            else: out = get_dm_kpm_sparse(h, needed, nk=nk, scale=scale,
                    npol=npol, ne=ne, cores=cores, T=T, kpm_prec=kpm_prec,
                    trace=trace, radius=kpm_radius, slope=slope)
            dms = out[:2] if slope else ((out[0],) if trace else (out,))
            for dm in dms:
                for d in list(v)+[tuple(-x for x in d) for d in v]: # every one
                    if d not in dm: dm[d] = csr_matrix((norb,norb),dtype=np.complex128)
            return out
        def mf_from_dm(dm):
            return sparsemeanfield.get_mf(v, dm, compute_cross=compute_cross,
                    compute_dd=compute_dd, has_eh=h0.has_eh,
                    compute_anomalous=compute_anomalous,
                    compute_normal=compute_normal)
    else:
        from ..kpmtk.densitymatrix_kpm import _dm_kpm_from_needed
        def get_dm(h, trace=False, slope=False):
            out = _dm_kpm_from_needed(h, needed, nk=nk, scale=scale,
                    npol=npol, ne=ne, cores=cores, T=T, kpm_prec=kpm_prec,
                    trace=trace, radius=kpm_radius, slope=slope)
            for dm in (out[:2] if slope else ((out[0],) if trace else (out,))):
                for d in v: # every one
                    if d not in dm: dm[d] = np.zeros((norb,norb),dtype=np.complex128)
            return out
        def mf_from_dm(dm):
            return get_mf(v, dm, compute_cross=compute_cross,
                    compute_dd=compute_dd, has_eh=h0.has_eh,
                    compute_anomalous=compute_anomalous,
                    compute_normal=compute_normal)
    def f(mf, h=h1):
        # Shallow copies, not deepcopy -- see the same two changes in
        # scftk/densitydensity.py's generic_densitydensity for the full
        # reasoning: `mf` is never mutated here, and set_hoppings rebinds
        # h.intra/h.hopping to fresh matrices on the next line, so nothing
        # deep-copied would have survived. Each iteration still gets a
        # distinct Hamiltonian object.
        h = copy(h1)
        h.data = dict(h1.data)
        hop = update_hamiltonian(hop0, mf)
        set_hoppings(h, hop)
        if callback_h is not None: h = callback_h(h)
        if fermi is not None:
            h = fermi.shift(h)
            if verbose>1: print("Fermi energy",h.fermi)
        t0 = time.perf_counter()
        if fermi is not None and fermi.wants_trace(h):
            # the Fermi level of h is one iteration old, so the charge of
            # this density matrix misses; its derivative with respect to
            # the Fermi level comes from the same recursion, and a first
            # order step holds the charge (LaggedFermi.hold). When h moved
            # by more than the kernel width it does not, and one more
            # recursion at the Fermi level of this h does
            dm, slope, trace = get_dm(h, trace=True, slope=True)
            fermi.update(h, trace)
            dm = fermi.hold(h, dm, slope)
            if fermi.error*nstates*unit>maxerror:
                h = fermi.move(h)
                dm, slope, trace = get_dm(h, trace=True, slope=True)
                fermi.update(h, trace)
                dm = fermi.hold(h, dm, slope)
        else:
            dm = get_dm(h)
            if fermi is not None: fermi.update(h, None)
        if callback_dm is not None: dm = callback_dm(dm)
        t1 = time.perf_counter()
        mf = mf_from_dm(dm if project_dm is None else project_dm(dm))
        if callback_mf is not None: mf = callback_mf(mf)
        t2 = time.perf_counter()
        if verbose>1:
            print("Time in KPM density matrix = ",t1-t0)
            print("Time in the normal term = ",t2-t1)
        scf = SCF()
        scf.hamiltonian = h
        scf.hamiltonian.V = v
        scf.hamiltonian0 = h0
        scf.mf = mf
        scf.dm = dm
        scf.v = v
        scf.tol = maxerror
        scf.energy_unit = unit # see convergence.charge_tol
        return scf
    ite = 0
    nsites = number_of_sites(h1) # the check is per site
    # the filling error is per state, so the charge error of the cell is
    # that times the number of electron states, and it is held to tol in
    # total whatever the floor of the field (mean_field_survey.md)
    nstates = nsites*(2 if h1.has_spin else 1)
    def charge_error(): return fermi.error*nstates*unit # an energy, for tol
    single = backend is None and kpm_single(kpm_prec)
    misses = 0 # stops with the field at rest and the charge off
    while True:
        scf = f(mf)
        mfnew = scf.mf
        diff = diff_field = diff_mf(mfnew, mf, nsites)
        # the iterates are at the requested filling only once the Fermi
        # level stops lagging behind the mean field, see LaggedFermi
        if fermi is not None: diff = max(diff, charge_error())
        mf = mix_mf(mfnew, mf, mix=mix)
        if callback_mf is not None: mf = callback_mf(mf)
        if verbose>0: print("ERROR in the KPM SCF cycle",ite,diff)
        if diff_field>=maxerror: misses = 0 # the field moves again
        elif diff>=maxerror and single: # the field at rest and the charge
            # off in single precision, in a
            misses += 1 # row, see KPM_CHARGE_PATIENCE
            if misses>=KPM_CHARGE_PATIENCE:
                return kpm_charge_stop(scf, ite, diff, single)
        if diff<maxerror:
            scf = f(mfnew)
            # the density matrix of the unmixed mean field was built at the
            # Fermi level of the previous Hamiltonian; when its charge
            # misses tol, one more step on the same mean field takes the
            # Fermi level of this Hamiltonian, so the returned density
            # matrix holds the requested charge (7.6e-5 per state off
            # before, at tol=2e-5 on a 66-state flake)
            if fermi is not None and charge_error()>maxerror: scf = f(mfnew)
            if fermi is None or charge_error()<maxerror:
                scf.converged = True
                scf.iterations, scf.residual = ite, diff
                if write: inout.save(scf.mf, mf_file) # MF.pkl, unless write=False
                return scf
            # the field is at rest and the charge still misses tol: the
            # loop goes on, see KPM_CHARGE_PATIENCE
            misses += 1
            if misses>=KPM_CHARGE_PATIENCE:
                return kpm_charge_stop(scf, ite, diff, single)
        if os.path.exists(stop_file): # stopped by hand, not converged
            return manual_stop(scf, ite, diff)
        if maxiter is not None and ite>=maxiter:
            scf.converged = False
            scf.iterations, scf.residual = ite, diff # for the error
            print("No convergence has been reached in",maxiter,"iterations, stopping")
            return scf
        ite += 1


def _record_kpm_charge(scf, h, fermi, filling, T=None, engine="kpm"):
    """Record on scf the charge of the density matrix it returns
    (convergence.record_charge): from the trace moments of the last
    expansion when the Fermi level is a LaggedFermi that read them, since
    the loop computes only the entries of the density matrix the
    interaction reads, otherwise from the diagonal of the density matrix
    when every electron entry of it was computed, and None when not. A
    charge off by tol or more makes the loop not converged
    (convergence.check_charge)"""
    from .convergence import (record_charge, dm_charge, has_full_diagonal,
            check_charge, couples_every_orbital, mesh_size)
    from .densitydensity import electron_dimension
    nstates = electron_dimension(h)
    count = getattr(fermi, "count", None)
    if count is not None:
        charge, measure = count*nstates, "kpm"
    elif has_full_diagonal(scf.dm, has_eh=h.has_eh) and \
            couples_every_orbital(scf.v, nstates):
        charge, measure = dm_charge(scf.dm, has_eh=h.has_eh), "trace"
    else: charge, measure = None, None
    charge0 = None if filling is None else float(np.mean(filling))*nstates
    record_charge(scf, charge, charge0, T=T,
            nkpoints=mesh_size(h.nk, h.dimensionality), measure=measure,
            engine=engine)
    # the convergence contract, see scftk/convergence.py: a Nambu h at a
    # filling keeps the Fermi level of the normal state in the KPM loop
    nambu = h.has_eh and engine=="kpm" and filling is not None
    check_charge(scf, "kpm_nambu" if nambu else "charge")


def hold_charge_on_levels(h, filling, T=0.):
    """Shift the dense Hamiltonian h that a KPM loop returns at a held
    filling, in place, to the Fermi level that holds its charge on its own
    levels, as the exact engine returns its Hamiltonian, and return its
    band energy per unit cell there, with the rule of the exact engine
    (densitydensity.densitydensity): the levels of h on its k-mesh below
    zero.

    The loop leaves h at the Fermi level of the KPM count. A degenerate
    level at the Fermi energy then sits where the kernel gives it its
    occupation, within the kernel width of zero and not at zero unless it
    is half filled. A reader of h, which takes its occupations from the
    levels (the density matrix, the filling, a response), then saw that
    level full or empty: on a 66-state honeycomb flake with a fourfold
    level at the Fermi energy the density matrix of h held 18 electrons
    where the loop held 16.5, and 14 where it held 16, at npol=200. The
    sum of the levels below zero was off for the same reason, 2.2e-2 at
    npol=200 and 1.1e-2 at npol=400 with 16.5 electrons.

    The shift is mu_T, the Fermi level that holds the charge, filling
    times the number of states, on the levels of h with the Fermi-Dirac
    weight at the temperature T of the loop
    (spectrum.get_fermi_energy_T with fractional=True, the search of the
    exact engine). h.fermi moves by the same amount, a fraction of the
    kernel width in a metal and up to half the gap in an insulator, so that h.fermi times the charge still undoes the
    shift. Zero energy of h then holds the charge of the loop at T, which
    is what the readers check before they take the occupations of the
    loop from h.filling (temperaturetk.occupations), and the two engines
    return one Hamiltonian for one mean field. At T=0 mu_T is the level
    that holds the fraction of the charge (filling.get_fermi_energy), and
    the energy is that of the levels filled from the lowest one to the
    charge, the last one in part. With the Fermi level in a gap the
    density matrix and the energy do not change, and the zero of h moves
    inside the gap to where the exact engine puts it.

    The energy of these levels is within 1.2e-5 of the mean-field energy
    of the same field on that flake. The trace of H with the KPM density
    matrix, the energy of the sparse loop (get_band_energy_kpm), is the
    energy of the occupations smeared by the kernel, 4.2e-3 and 2.7e-4
    above on that state and 5.3e-3 above at npol=200 in a state with a
    gap of 0.22. The sparse loop takes the same step without its energy,
    see hold_charge_sparse (future_development/sparse_kpm_mean_field.md)."""
    from ..spectrum import eigenvalues
    es = eigenvalues(h, nk=h.nk, notime=True) # the whole mesh
    mu = _fermi_on_levels(es, filling, T)
    h.shift_fermi(-mu) # zero energy holds the charge
    h.fermi = h.fermi + mu
    return np.sum(es[es<mu] - mu)*h.intra.shape[0]/len(es)


def _fermi_on_levels(es, filling, T):
    """The Fermi level that holds filling on the levels es at T, with the
    search of the exact engine"""
    from ..spectrum import get_fermi_energy_T
    from ..filling import get_fermi_energy
    T = 0. if T is None else abs(T)
    if T>0.: return get_fermi_energy_T(es, filling, T=T, fractional=True)
    return get_fermi_energy(es, filling, fractional=True) # its limit


def hold_charge_sparse(h, filling, fermi, T=0., nk=None):
    """Shift the sparse Hamiltonian h that a sparse KPM loop returns at a
    held filling, in place, to the Fermi level that holds its charge on
    its own levels at T on the k-mesh of the loop (nk, None is h.nk), as
    hold_charge_on_levels does for the dense loop, without changing its
    energy. fermi is the LaggedFermi of the loop, whose last expansion is
    that of h. Returns whether h was moved.

    When the mesh costs at most one diagonalization of dimension
    limits.densedimension, the number of k-points times the cube of the
    dimension of H(k), every H(k) is diagonalized, one at a time. This
    costs less than the window below: 0.2 s at 1536 states, where the
    window of a metal took 1 to 23 s. A larger one takes the levels of a
    window around zero energy and counts the rest from the expansion
    (window_fermi_level), and raises NotImplementedError when that
    window needs more than _WINDOW_MAX_LEVELS levels at a k-point, a
    metal whose levels are much closer than the kernel width, where the
    Fermi level of the KPM count misses the charge on the levels by up to
    a few electrons (a choice of the maintainer, 17 December 2026)"""
    from .. import limits
    from ..kpmtk.densitymatrix_kpm import sparse_hk_gen
    from scipy.sparse import csr_matrix
    if nk is None: nk = h.nk
    ks = h.geometry.get_kmesh(nk=nk) # the mesh of the expansion
    n = h.intra.shape[0]
    if len(ks)*float(n)**3<=float(limits.densedimension)**3:
        hk_gen = sparse_hk_gen(h)
        es = np.concatenate([np.linalg.eigvalsh(
                csr_matrix(hk_gen(k)).toarray()) for k in ks])
        mu = _fermi_on_levels(es, filling, T)
    else:
        mu = window_fermi_level(h, filling, fermi.trace, T=T,
                offset=fermi.offset, nk=nk)
        if mu is None: # a metal with its levels closer than the kernel
            raise NotImplementedError("the sparse KPM mean field converged, "
                    "but the Fermi level that holds its charge on the levels "
                    "of its Hamiltonian needs a window of more than "
                    +str(_WINDOW_MAX_LEVELS)+" levels at a k-point, a metal "
                    "whose levels are closer than the kernel width (npol="
                    +str(len(fermi.trace[1]))+"); at the Fermi level of the "
                    "KPM count the levels miss the charge by up to a few "
                    "electrons. Use more polynomials (npol), which shrinks "
                    "the window, or a dense Hamiltonian (is_sparse=False)")
    h.shift_fermi(-mu) # zero energy holds the charge
    h.fermi = h.fermi + mu
    return True


# The window of levels of the readout of a sparse KPM loop
# (window_fermi_level): the levels outside it are counted from the
# expansion, and the kernel tails they leave in that count may sum to at
# most _WINDOW_TAIL electrons, so that rounding it to a whole number is
# exact; a window that takes more than _WINDOW_MAX_LEVELS levels at one
# k-point is not built, and the Hamiltonian stays where the loop left it
_WINDOW_TAIL = 0.1
_WINDOW_MAX_LEVELS = 256


def window_fermi_level(h, filling, trace, T=0., offset=0., nk=None,
        max_levels=None, info=None):
    """The Fermi level mu_T that holds the charge, filling times the
    number of states of the mesh of h, on the levels of the sparse h at
    the temperature T, as the exact engine finds it on every level, from
    the levels of a window around zero energy and the Chebyshev count of
    the last expansion of the loop, without a full diagonalization.
    trace is (scale, moments) of that expansion, of h + offset, on the
    k-mesh of nk (None is h.nk). Returns
    None when the window needs more than max_levels levels at a k-point
    (None is _WINDOW_MAX_LEVELS). info, a dictionary, receives the size
    of the window.

    The count of the expansion at zero energy is the sum over the levels
    of each one smeared by the kernel, k(e), with the coefficients of the
    density matrix. So the levels of the window, from a partial
    diagonalization at zero energy (algebra.partial_eigh), are taken out
    of it exactly, and what is left is the count of the levels outside
    the window. These are steps up to the tails of the kernel, so the
    number of levels below the window is that count rounded. The window
    grows until an estimate of the tails, from the density of states of
    the same moments, and the distance of that count from a whole number
    are both below _WINDOW_TAIL, five times below the half electron at
    which the rounding would fail. No gap is needed. mu_T then holds the charge on the levels of the window plus
    the levels below it, with the search of the exact engine
    (spectrum.get_fermi_energy_T with fractional=True, or the level that
    holds the fraction at T=0), and the window reaches 36 T beyond mu_T,
    where a level outside it is full or empty to rounding.

    The cost is that of the levels of the window. A gap takes about ten
    of them at any size. A metal with its levels closer than the kernel
    width takes about 9 per kernel width per 1000 states (honeycomb
    islands at npol=200), so its window grows with the size; the density
    of states of the moments says beforehand when it would pass
    max_levels, and then nothing is diagonalized"""
    from ..algebra import partial_eigh
    from ..spectrum import get_fermi_energy_T
    from ..filling import get_fermi_energy
    from ..kpmtk.densitymatrix_kpm import (sparse_hk_gen,
            _occupation_coefficients)
    from ..kpmtk.kernels import jackson_kernel
    if max_levels is None: max_levels = _WINDOW_MAX_LEVELS
    T = 0. if T is None else abs(T)
    scale, mus = trace
    mus = np.asarray(mus).real
    nm = len(mus)
    x0 = offset/scale # the zero of h in the expansion
    g = jackson_kernel(np.ones(nm))
    c = g*_occupation_coefficients(nm, x0, T/scale) # of the count
    if nk is None: nk = h.nk
    ks = [list(k) for k in h.geometry.get_kmesh(nk=nk)]
    hk_gen = sparse_hk_gen(h)
    ms = [hk_gen(k) for k in ks]
    n = ms[0].shape[0]
    ntot = n*len(ms) # the states of the mesh
    width = np.pi*scale/nm # of the kernel
    count = ntot*np.sum(c*mus) # the count of the expansion at zero
    # the tails the kernel leaves on a level at x, on a grid in the angle,
    # and the density of states of the expansion there, per unit angle
    th = (np.arange(2*nm) + 0.5)*np.pi/(2*nm)
    cos_nth = np.cos(np.outer(np.arange(nm), th))
    w = np.ones(nm); w[1:] = 2.
    dos = np.maximum(ntot/np.pi*((g*w*mus) @ cos_nth), 0.)*np.pi/(2*nm)
    tails = np.abs(c @ cos_nth - (np.cos(th) < x0))
    e_grid = np.cos(th)*scale - offset # in the energies of h
    def tail_bound(W): # of the levels further than W from zero
        return np.sum((dos*tails)[np.abs(e_grid) >= W])
    def expected(W): # the levels of a window at each k-point
        return np.sum(dos[np.abs(e_grid)<W])/len(ms)
    need = 2.*width + 36.*T # the half width of the window
    kk = [min(n, 16)]*len(ms)
    while True:
        if expected(need)>max_levels: return None # before diagonalizing
        guess = int(1.5*expected(need)) + 8 # so that it rarely grows
        kk = [min(n, max_levels, max(x, guess)) for x in kk]
        levels, edges = [], []
        for ik, m in enumerate(ms):
            while True:
                es = np.sort(partial_eigh(m, kk[ik], sigma=0.,
                        which="nearest", return_eigenvectors=False).real)
                # every level closer than the farthest one returned is in
                # es, a multiplet cut at that distance is not
                if kk[ik]>=n: r = np.inf
                else: r = np.max(np.abs(es))*(1. - 1e-9)
                if r>need: break
                if kk[ik]>=max_levels: return None
                kk[ik] = min(max_levels, n, 2*kk[ik])
            levels.append(es[np.abs(es)<r]); edges.append(r)
        edge = min(edges)
        bound = tail_bound(edge) if np.isfinite(edge) else 0.
        if bound>_WINDOW_TAIL: # a wider window
            need = 1.5*edge
            continue
        win = np.concatenate(levels)
        x = np.clip((win + offset)/scale, -1., 1.)
        inside = np.sum(c @ np.cos(np.outer(np.arange(nm), np.arccos(x))))
        nbelow = int(round(count - inside)) # the levels below the window
        if abs(count - inside - nbelow)>_WINDOW_TAIL: # the tails, measured
            need = 1.5*edge
            continue
        # the levels outside the window, far below and far above, with the
        # levels of the window, so that the search of the exact engine
        # sees every level of the mesh
        far = np.max(np.abs(win)) + 100.*T + 1. if len(win) else 1.
        if np.isfinite(edge): far = max(far, edge + 100.*T + 1.)
        nabove = ntot - nbelow - len(win)
        if not 0<=nabove<=ntot: return None # the window did not close
        es = np.concatenate([np.full(nbelow, -far), win, np.full(nabove, far)])
        if T>0.: mu = get_fermi_energy_T(es, filling, T=T, fractional=True)
        else: mu = get_fermi_energy(es, filling, fractional=True)
        if info is not None:
            info.update(levels=len(win), kmax=max(kk), edge=edge,
                    width=width, bound=bound, deviation=count-inside-nbelow)
        if edge - abs(mu) > 36.*T + width: return mu
        need = max(need, abs(mu) + 36.*T + 2.*width)


@chemical_potential_names
@mean_field_names
def densitydensity_kpm(h, filling=0.5, fermi=None, verbose=0, nk=DEFAULT_NK,
        scale=None, npol=None, ne=None, cores=None, kpm_prec=None,
        kpm_radius=None, backend=None, **kwargs):
    """KPM analogue of scftk.densitydensity.densitydensity. npol=None is
    kpmtk.densitymatrix_kpm.DEFAULT_NPOL. kpm_radius truncates the
    recursion to that many hops (kpmtk/truncation.py), for the density
    matrix, the Fermi level and the energy alike. backend
    (ultracelltk.meanfield.SparseBackend) replaces the KPM by the states
    of an ultracell in the sparse loop, for the density matrix, the Fermi
    level and the band energy alike; h is then made sparse, and the KPM
    keywords (scale, npol, ne, cores, kpm_prec, kpm_radius) raise a
    TypeError, since nothing would use them"""
    mu = fermi # the fixed chemical potential, None finds it from filling
    if backend is not None: # integration="ultracell", see Vinteraction
        refuse_kpm_keywords(dict(scale=scale, npol=npol, ne=ne, cores=cores,
                kpm_prec=kpm_prec, kpm_radius=kpm_radius), "ultracell")
    if npol is None: npol = DEFAULT_NPOL
    from ..checkclass import is_iterable
    if is_iterable(filling): # see VJinteraction's docstring
        raise NotImplementedError("A per-site (array) filling is only "
                "supported by VJinteraction (h.get_mean_field_hamiltonian "
                "with integration=\"ed\" or \"kpm\") for a spinful Hamiltonian; "
                "the KPM density-density engine (Vinteraction_kpm) "
                "takes a single scalar filling, got %r" % (filling,))
    from .densitydensity import electron_dimension, require_hermitian
    require_hermitian(h,"the KPM mean field (Vinteraction_kpm)")
    from ..kpmtk.densitymatrix_kpm import LaggedFermi
    from ..kpmtk.truncation import check_radius
    kpm_radius = check_radius(kpm_radius)
    # one temperature for the Fermi level here and for the loop below
    T = loop_temperature(kwargs.get("T"),energy_unit(h,
            largest_coupling(density=[kwargs.get("v")])))
    kwargs["T"] = T
    h = h.get_multicell()
    if backend is not None: h.turn_sparse() # the loop of the sparse engine
    if not h.is_sparse: h = h.get_dense() # a sparse one stays sparse
    if backend is not None: # the ultracell states, see SparseBackend
        backend.filling = filling
        backend.set_temperature(T)
        fermi = backend if mu is None else None
        def callback_h(h):
            if mu is not None: h.shift_fermi(-mu)
            return h
    elif mu is None:
        # the KPM Fermi level, from the trace of the previous iteration's
        # recursion (LaggedFermi), so this never diagonalizes anything,
        # at T, not T=0: the density matrix this Fermi level feeds is built
        # with Fermi-Dirac occupations, so locating it with a step count
        # makes the converged electron count drift away from `filling` as
        # T grows
        fermi = LaggedFermi(filling, nk=nk, scale=scale, npol=npol, ne=ne,
                cores=cores, T=T, kpm_prec=kpm_prec,
                radius=kpm_radius)
        callback_h = None
    else:
        fermi = None
        def callback_h(h):
            h.shift_fermi(-mu)
            return h
    scf = generic_densitydensity_kpm(h, callback_h=callback_h, fermi=fermi,
            verbose=verbose, nk=nk, scale=scale, npol=npol, ne=ne,
            cores=cores, kpm_prec=kpm_prec, kpm_radius=kpm_radius,
            backend=backend, **kwargs)
    h = scf.hamiltonian
    # one filling held, or a given chemical potential
    # (chitk.channelchi.holds_number)
    h.holds_filling = None if np.ndim(filling)>0 else (mu is None)
    from .superscf import record_loop_state
    record_loop_state(h,scf.tol) # a condensate or not, an energy cut or not
    if mu is None and backend is None and not h.has_eh: # the filling the
        # loop held, read back by the readouts (temperaturetk.occupations)
        h.filling,h.filling_nk = filling,h.nk
    _record_kpm_charge(scf, h, fermi, None if mu is not None else filling,
            T=T,
            engine="ultracell" if backend is not None else "kpm")
    if backend is not None: # the occupied ultracell levels, at T=0
        etot = backend.band_energy(h)
        backend.release()
    elif h.is_sparse: # Tr(H rho) from KPM, rather than diagonalizing
        from ..kpmtk.densitymatrix_kpm import get_band_energy_kpm
        # at T=0, as the sum of the occupied levels the dense engine takes
        etot = get_band_energy_kpm(h, nk=h.nk, scale=scale, npol=npol,
                ne=ne, cores=cores, T=0., kpm_prec=kpm_prec,
                radius=kpm_radius)
    elif mu is None and not h.has_eh: # a held filling: h goes to the
        # Fermi level of its charge on its own levels at T, where the
        # exact engine leaves it, and the energy is read there
        etot = hold_charge_on_levels(h, filling, T=T)
    else:
        etot = h.get_total_energy(nk=h.nk)
    # electron_dimension, not h.intra.shape[0] -- see the identical
    # comment in densitydensity.densitydensity
    if mu is None: etot += h.fermi*electron_dimension(h)*filling
    # the double counting of the mean field the loop used, after the flags
    # and the constraints, see the identical step in
    # densitydensity.densitydensity. The density matrix of the loop holds
    # every entry that mean field has, also when it is sparse
    from .densitydensity import get_dc_energy_mf
    etot += get_dc_energy_mf(scf.mf, scf.dm, has_eh=h.has_eh)
    etot = np.real(etot)
    scf.total_energy = etot
    if h.is_sparse and backend is None and mu is None and not h.has_eh:
        # after the energy, which is read on the expansion: h goes to the
        # Fermi level of its charge on its own levels, as in the dense loop
        hold_charge_sparse(h, filling, fermi, T=T,
                nk=nk)
    from .mfconstrains import record_loop_shift
    record_loop_shift(h, mu) # after every shift of h, see obj2mf
    if verbose>1:
        print("##################")
        print("Total energy (KPM)",etot)
        print("##################")
    return scf


@mean_field_names
def hubbard_kpm(h, U=1.0, constraints=[], **kwargs):
    """KPM analogue of scftk.densitydensity.hubbard"""
    from .densitydensity import (obj2geometryarray, reject_spinless_U,
            require_one_orbital_per_site, refuse_embedding)
    refuse_embedding(h, "the KPM mean field (hubbard_kpm)")
    h = h.copy()
    h.turn_multicell()
    U = obj2geometryarray(U, h.geometry)
    reject_spinless_U(h, U) # the same refusal as Vinteraction_kpm
    n = len(h.geometry.r)
    i = np.arange(n)
    U = np.asarray(U, dtype=np.complex128)
    if h.has_spin: rows, cols, dim = 2*i, 2*i+1, 2*n # U on (2i,2i+1)
    else: rows, cols, dim = i, i, n
    if h.is_sparse:
        from scipy.sparse import csr_matrix
        zero = csr_matrix((U, (rows, cols)), shape=(dim,dim))
    else:
        zero = np.zeros((dim,dim),dtype=np.complex128)
        zero[rows,cols] = U
    v = dict()
    v[(0,0,0)] = zero
    require_one_orbital_per_site(h, v)
    callback_mf = _constrains_callback(h, constraints)
    if h.has_spin:
        return densitydensity_kpm(h, v=v, callback_mf=callback_mf,
                project_dm=_dm_projection(h, constraints), **kwargs)
    else:
        return densitydensity_kpm(h, v=v, compute_cross=False,
                callback_mf=callback_mf, **kwargs)


@mean_field_names
def Vinteraction_kpm(h, V1=0.0, V2=0.0, V3=0.0, U=0.0, constraints=[],
        Vr=None, rcut=None, **kwargs):
    """KPM analogue of scftk.densitydensity.Vinteraction: mean
    field with density-density interactions (U onsite, V1/V2/V3 first/
    second/third neighbor), computed via sparse KPM instead of exact
    diagonalization -- see kpmtk.densitymatrix_kpm.get_dm_kpm.

    As the exact loop, it converges to the stationary point of the
    mean-field energy that its initial guess mf leads to, which may be a
    symmetric saddle when the guess keeps a symmetry; a state that breaks
    a symmetry needs a guess that breaks it, see VJinteraction. mf=None
    starts from a random Hermitian guess, which breaks the
    symmetries inside the cell.

    Performance: the density matrix is one block Chebyshev recursion over
    every orbital and k-point, with numba on the CPU
    (kpmtk/pairmomentsnumba.py) and with jax on the GPU when
    pyqula.gpu.set_gpu(True) (kpmtk/pairmomentsjax.py), in single
    precision there unless kpm_prec says otherwise, and the Fermi level of
    each iteration comes from the trace of the previous one
    (kpmtk.densitymatrix_kpm.LaggedFermi), so an iteration is one
    recursion. An iteration on honeycomb islands at npol=200 takes 1.1 s
    on six desktop cores and 0.37 s on a consumer RTX A2000 at 1728
    orbitals, where exact diagonalization takes 4.1 s, and 5.7 s and
    1.8 s for a 3456-orbital Nambu island, which still searches the Fermi
    level of its electron-only Hamiltonian every iteration, against 36 s;
    with the jax engine on both backends and a Fermi search of its own
    these were 6.2 s and 20 s on the CPU and 0.8 s and 1.9 s on the card
    (future_development/sparse_kpm_mean_field.md). For a small cell on a
    k-mesh exact diagonalization stays the faster choice.

    A sparse Hamiltonian (built with is_sparse=True) goes through the
    sparse engine of scftk/sparsemeanfield.py, which holds the interaction,
    the density matrix and the mean field as sparse matrices with only the
    entries the interaction couples, so that the memory is linear in the
    number of orbitals, above working buffers that are fixed up to 65,536
    orbitals and take 2 kB per orbital beyond (kpmtk/pairmomentsnumba.py);
    it gives the dense engine's mean field to roundoff. The time per
    iteration grows as the square of the number of orbitals, unless
    kpm_radius truncates the recursion of every orbital to the sites within
    that many hops (kpmtk/truncation.py), which makes it linear, with an
    error that falls exponentially with the radius in a gapped state or at
    a finite temperature and slowly in a metal at zero temperature. Its
    total energy is Tr(H rho) from the KPM density matrix rather than the
    sum of the diagonalized occupied levels, which it reaches as npol
    grows (5.3e-3 above it at npol=200 and 6.7e-5 at npol=800 in a state
    with a gap of 0.22 on a 66-state flake, while the dense engine
    diagonalizes once at the end and reads the energy as the exact
    engine does, hold_charge_on_levels), and Vr on a finite system needs
    an explicit rcut (future_development/sparse_kpm_mean_field.md).

    Both engines return their Hamiltonian at the Fermi level that holds
    the charge on its own levels at the temperature of the loop, where the
    exact engine leaves it, so that its readouts hold the charge of the
    loop. The dense engine diagonalizes it once. The sparse engine does
    so while its k-mesh costs at most one diagonalization of dimension
    limits.densedimension, one H(k) at a time, and otherwise takes the
    levels of a window around the Fermi level from a partial
    diagonalization and counts the rest from the expansion
    (hold_charge_sparse). A metal whose
    levels are much closer than the kernel width needs too many levels in
    that window (more than 256 at a k-point, at a few thousand sites and
    npol=200), and the loop then raises NotImplementedError rather than
    return a Hamiltonian at the Fermi level of the KPM count, whose levels
    miss the charge by up to a few electrons.

    The Fermi level of an iteration is the one of the expansion of the
    previous Hamiltonian, and the loop moves each density matrix to the
    Fermi level of its own Hamiltonian: to first order with the
    derivative from the same recursion, and with one more recursion when
    the charge still misses tol, a Hamiltonian that moved by more than the
    kernel width (kpmtk.densitymatrix_kpm.LaggedFermi.hold). Without it a
    level degenerate at the Fermi energy cycled with the charge when the
    kernel is narrow: at npol=800 and mix=0.2 on a 66-state flake with a
    fourfold level there the density matrix held 14.04 electrons for 16.5.

    A level that is degenerate at the Fermi energy limits the loop in two
    more ways, measured on that flake
    (future_development/sparse_kpm_mean_field.md). A splitting below the
    kernel width, pi scale/(2 npol), is smeared out: at npol=200 the
    width is 0.049, and the loop loses a moment whose level splitting is
    0.048 and ends 7.7e-3 above the state that has it, while npol=800
    converges on that state. And from a guess with the symmetries of the
    flake the loop at npol=400 and 800 holds the charge but stays 1.2e-3
    per site from rest over 1000 iterations, on a state between the
    symmetric one and the one that breaks the symmetries, and raises."""
    from .densitydensity import (obj2geometryarray, reject_legacy_kwargs,
            reject_spinless_U, require_one_orbital_per_site,
            refuse_embedding)
    kwargs = reject_legacy_kwargs(kwargs) # the same refusals as Vinteraction
    refuse_embedding(h, "the KPM mean field (Vinteraction_kpm)")
    h = h.get_multicell()
    if h.is_sparse: # the interaction as sparse matrices, from a KD-tree
        from .sparsemeanfield import interaction
        U = obj2geometryarray(U, h.geometry)
        reject_spinless_U(h, U)
        v = interaction(h, V1=V1, V2=V2, V3=V3, U=U, Vr=Vr, rcut=rcut)
        return densitydensity_kpm(h, v=v,
                callback_mf=_constrains_callback(h, constraints),
                project_dm=_dm_projection(h, constraints), **kwargs)
    h = h.get_dense()
    nd = h.geometry.neighbor_distances()
    from .. import specialhopping
    v = specialhopping.shell_interaction(h.geometry,[V1/2.,V2/2.,V3/2.],nd)
    vself = 0. # Vr(r_i,r_i), an onsite U
    if Vr is not None: # every pair within rcut, halved as in Vinteraction
        from .densitydensity import add_pair_interaction, take_self_pair
        add_pair_interaction(v,h.geometry,Vr,rcut=rcut)
        vself = take_self_pair(v)
    U = obj2geometryarray(U, h.geometry)
    reject_spinless_U(h, U)
    if h.has_spin: U = U + vself # spinless: a one-body term, dropped
    if h.has_spin:
        for d in v: # the same coupling between every spin of the two sites
            v[d] = np.kron(np.asarray(v[d],dtype=np.complex128),
                    np.ones((2,2)))
        n = len(h.geometry.r)
        for i in range(n):
            v[(0,0,0)][2*i,2*i+1] += U[i]/2.
            v[(0,0,0)][2*i+1,2*i] += U[i]/2.
    require_one_orbital_per_site(h,v)
    return densitydensity_kpm(h, v=v,
            callback_mf=_constrains_callback(h, constraints),
            project_dm=_dm_projection(h, constraints), **kwargs)


def _dm_projection(h, constraints):
    """The projection of the density matrix that goes with the
    constraints, or None (mfconstrains.dm_projection)"""
    from . import mfconstrains
    return mfconstrains.dm_projection(h, constraints)


def _constrains_callback(h, constraints):
    """The callback that enforces the constraints on the mean field, or None"""
    if not constraints: return None
    from . import mfconstrains
    def callback_mf(mf):
        return mfconstrains.enforce_constrains(mf, h, constraints)
    return callback_mf
