"""Wannierize a subset of the bands of a pyqula Hamiltonian using
wannierpy (github.com/joselado/wannierpy)'s pure-Python Wannier90 port,
bundled in this repo at ``pyqula.wanniertk.wannierpy``.

The default is the "fixed band subset, no disentanglement" case
(``num_wann == len(band_indices)``, matching wannierpy's own
``examples/pyqula_ladder.py`` demo): pick the contiguous band range
``bands=[a,b]`` (0-indexed into ``eigh``'s ascending output, both ends
inclusive) at every k-point on a Monkhorst-Pack mesh, Wannierize that
whole subspace jointly, and
Fourier-transform the resulting smooth-gauge Bloch Hamiltonian back into
real-space hoppings for a new pyqula Hamiltonian.

Passing ``num_wann`` smaller than that band range instead switches on
Souza-Marzari-Vanderbilt disentanglement (PRB 65, 035109 (2001)):
``bands=[a,b]`` then only says which bands are *offered* to the
extraction, and the optional energy windows ``dis_win_min``/
``dis_win_max`` (outer) and ``dis_froz_min``/``dis_froz_max`` (frozen,
inner) narrow it further per k-point. No algorithm is implemented here
for that -- wannierpy's own ``_engine/disentangle.py`` is a complete port
of the SMV engine and ``wannierpy.run`` dispatches to it automatically as
soon as it is handed more bands than ``num_wann``; all this module adds
is the band/window bookkeeping on either side of that call (see
``_disentangled_gauge``). What changes for the caller: the result no
longer reproduces the selected bands, only the states inside the frozen
window -- those exactly, at every mesh k-point -- while outside it the
extracted subspace is a deliberately different, smoother one. That is
the trade disentanglement makes, not an accuracy loss. Disentanglement is
not combined with ``h.has_eh`` or ``auto_split_clusters``, and with
``symmetries=`` only for ``symmetric_functions=True`` (see
:func:`get_wannier_hamiltonian`).

Superconducting (Nambu/BdG, ``h.has_eh=True``) Hamiltonians are also
supported, with electron-hole (particle-hole) symmetry *enforced* on the
result, for the full band manifold and for any group of bands that holds
both partners of every pair and is separated from the other bands. The
symmetry holds when the gauge is electron-hole *covariant*: the operator
that the Wannier functions carry, ``C_wan(k) = W(k)^dagger @
particle_hole_operator @ conj(W(-k))``, is the same matrix at every mesh
k. The default trial vectors are pairs of orbitals, each one with its
electron-hole partner (:func:`_default_nambu_trial_vectors`), and a gauge
that starts from them is covariant. The free minimization can end at another
operator or outside the covariant gauges, so it is finished from the closest
covariant gauge with the gradient of the spread projected onto its covariant part
(:func:`_localized_start`, and :func:`_particle_hole_gradient_projector`, handed
to the engine as ``project_gradient``). wannierpy's own symmetry-adapted mode
(``lsitesymmetry``/``.dmn``, ``_engine/sitesym.py``; R. Sakuma, PRB 87,
235109 (2013)) is not used for this, since it combines eigenvectors with
unitary matrices ``D(R,k)`` only, and the electron-hole conjugation ``C =
tau_x sigma_y K`` is antiunitary. At the end the operator is computed from
the converged gauge and checked
(:func:`_wannier_particle_hole_operator_from_gauge`), and
:func:`_enforce_particle_hole_symmetry` removes what roundoff left.

Point-group symmetries (``symmetries=`` argument, see
``symmetrytk/pointgroup.py`` and ``_resolve_symmetries``/
``_enforce_point_group_symmetry`` below) are enforced on the result, after
the minimization. A point-group operation is unitary, not antiunitary like
the electron-hole conjugation, and this makes it simpler: once the selected
bands are validated as a genuine union of symmetry-related multiplets, the
reconstructed Hamiltonian's spectral symmetry is automatic for *any* CG
gauge -- see ``_enforce_point_group_symmetry``'s docstring for the
derivation. So ``symmetries=`` is mainly a validation gate plus numerical
cleanup, and it leaves the Wannier functions as the minimization gives them.

With ``symmetric_functions=True`` the Wannier functions themselves go into
each other under the symmetries, time reversal included. The engine is not
used there: ``symmetricgauge.py`` holds the constraint, the test of whether
the bands allow it and the minimizer, which also minimizes the quartic
spread (``functional="quartic"``), with symmetries or without them. The
formalism is the one of arXiv:2612.38492.

Gauge note: pyqula's own ``get_hk_gen()`` uses the "periodic gauge" --
Bloch phases enter only via integer lattice-vector directions
(``exp(i 2*pi R.k)``, see ``htk/bloch.py``), never via intra-cell atomic
positions. Wannier90's centre/spread formulas assume the opposite
convention (phases include the orbital's intra-cell position), so the
eigenvectors used to build the overlap matrices below are regauged by
``exp(-i 2*pi k.tau_orbital)`` before handing them to wannier90 (the minus
sign: this multiplies eigenvector *coefficients*, which pick up the
opposite phase from the basis vectors they're coefficients of -- see
``_build_overlaps``'s inline derivation) -- exactly the same regauging
wannierpy's own ``pyqula_ladder.py`` example does (see its
``orbital_positions_frac`` argument) -- so the reported Wannier centres
are physically meaningful (relative to the real orbital positions) rather
than always landing on the cell origin. This regauging only affects which
smooth gauge U(k) wannier90's CG search converges to and how the centres
are interpreted; the Hamiltonian reconstruction below (``H_W(k) =
U(k)^dagger @ H_bands(k) @ U(k)``, with ``H_bands`` the Hamiltonian in the
basis of the selected bands, Fourier-transformed with
pyqula's own bare convention) is self-consistent regardless, since U(k)
only ever acts within the abstract num_wann-dimensional band manifold,
never referencing the orbital basis again. The trial projections are
overlaps of the Bloch states with orbitals of the home cell, so they are
taken with the bare eigenvectors, see ``_build_overlaps``.
"""
import itertools
import warnings
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import symmetricgauge, wannierpy
from .wannierpy._engine.wannierise import wann_omega
from ..keywords import canonical
from ..kpointstk.kmesh import nk_per_direction
from ..symmetrytk import pointgroup

# largest variation over the mesh of the electron-hole operator of a gauge that
# counts as electron-hole covariant
_COVARIANCE_ATOL = 1e-3
# starts of the minimization besides the trial functions themselves, and the weight of
# the random part in each one (:func:`_localized_start`)
_NUM_RANDOM_STARTS = 4
_RANDOM_WEIGHT = 1.0
# spreads that differ by less than this fraction are the same minimum
_SAME_SPREAD = 1e-6


def _mp_grid(h, nk):
    """(3,) int32 array: ``nk`` sample points (one number, or one
    per direction) along each of ``h``'s periodic directions, a single
    (Gamma) point along the rest."""
    grid = np.ones(3, dtype=np.int32)
    grid[:h.dimensionality] = nk_per_direction(nk, h.dimensionality)
    return grid


def _monkhorst_pack(mp_grid):
    """Uniform Gamma-centred fractional k-mesh, shape (3, prod(mp_grid))
    -- same convention as wannierpy's own examples/_tb_utils.py."""
    n1, n2, n3 = (int(n) for n in mp_grid)
    pts = [[i / n1, j / n2, k / n3]
           for i in range(n1) for j in range(n2) for k in range(n3)]
    return np.array(pts, dtype=np.float64).T


def _real_lattice(h):
    """(3,3) array, rows = direct lattice vectors -- matches both
    pyqula's own convention (geometrytk/fractional.py) and wannierpy's
    (see io_helpers.reciprocal_lattice's docstring).

    Non-periodic rows (index >= h.dimensionality) are replaced with clean,
    mutually orthogonal, artificially large dummy vectors instead of
    trusting whatever ``h.geometry.a2``/``a3`` happen to hold. Some 1D/2D
    geometry constructors already pad these consistently (e.g.
    ``honeycomb_zigzag_ribbon``'s ``a2=[0,100,0]``, per this module's own
    docstring), but others (``triangular_ribbon``, and anything built via
    ``ribbon.py``'s ``geometry_bulk2ribbon``, e.g. ``lieb_ribbon``,
    ``kagome_ribbon``) leave a genuine, lattice-scale, non-orthogonal
    in-plane vector there instead -- harmless for pyqula's own physics
    (``geometrytk/fractional.py``'s ``get_fractional`` never even reads
    ``a2``/``a3`` for ``dim==1``, nor ``a3`` for ``dim==2``: it hardcodes
    the non-periodic axes as untransformed cartesian coordinates), but
    fatal for wannierpy's b-vector shell search (``kmesh_get``), which
    needs a well-conditioned 3x3 cell and raises ``unable to satisfy the
    B1 completeness relation`` on a near-degenerate one. Substituting
    clean padding here fixes every such geometry uniformly, without
    depending on each constructor happening to follow the padding
    convention. Scale matches ``Geometry``'s own default padding
    (``geometry.py``'s ``self.a2 = [0,100,0]``/``self.a3 = [0,0,100]``)
    exactly, rather than scaling with ``a1``: ``kmesh_get``'s shell/
    neighbour-degeneracy tolerance is an absolute distance, so padding
    much larger than this (tried 1000x the norm of ``a1`` first) can
    itself break the neighbour-shell search on some meshes."""
    a1 = np.array(h.geometry.a1, dtype=np.float64)
    a2 = np.array(h.geometry.a2, dtype=np.float64)
    a3 = np.array(h.geometry.a3, dtype=np.float64)
    dim = h.dimensionality
    if dim >= 3:
        return np.array([a1, a2, a3])
    scale = 100.0
    if dim == 2:
        normal = np.cross(a1, a2)
        a3 = normal / np.linalg.norm(normal) * scale
        return np.array([a1, a2, a3])
    # dim == 1: both a2 and a3 are non-periodic padding
    e1 = a1 / np.linalg.norm(a1)
    seed = np.array([1.0, 0.0, 0.0]) if abs(e1[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e2 = seed - np.dot(seed, e1) * e1
    e2 = e2 / np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    return np.array([a1, e2 * scale, e3 * scale])


def _orbital_positions_frac(h, num_orbitals):
    """(num_orbitals,3) fractional positions, one row per row/column of
    ``h.intra`` -- not one row per geometry site, since a spinful
    Hamiltonian has two (spin) or four (spinful Nambu/BdG) basis rows per
    site. Matches pyqula's own basis conventions: spin-doubling
    (``increase_hilbert.m2spin_sparse``) interleaves site i's up/down at
    basis indices 2*i/2*i+1; the further electron-hole doubling
    (``sctk/reorder.py::block2nambu``) regroups each site into one
    contiguous block of 4 (electron up/down, hole down/up) at indices
    4*i..4*i+3. Either way, all of a site's basis rows share that site's
    position, so site positions are simply repeated in place.

    The fractional coordinates are computed here, from the present sites
    and lattice vectors."""
    h.geometry.get_fractional()
    frac_r = np.array(h.geometry.frac_r, dtype=np.float64)
    n_sites = frac_r.shape[0]
    if num_orbitals == n_sites:
        return frac_r
    if h.has_eh and h.has_spin and num_orbitals == 4 * n_sites:
        return np.repeat(frac_r, 4, axis=0)
    if h.has_spin and not h.has_eh and num_orbitals == 2 * n_sites:
        return np.repeat(frac_r, 2, axis=0)
    raise NotImplementedError(
        "get_wannier_hamiltonian only supports spinless Hamiltonians, spinful "
        "ones, or spinful electron-hole (Nambu/BdG) ones; got "
        f"num_orbitals={num_orbitals} for {n_sites} geometry sites "
        f"(has_spin={h.has_spin}, has_eh={h.has_eh})")


def _particle_hole_operator(h, num_orbitals):
    """Unitary ``C`` (num_orbitals,num_orbitals) implementing pyqula's
    fixed, k-independent electron-hole (particle-hole) symmetry of a
    Nambu/BdG Hamiltonian: ``C @ conj(m) @ C^-1 == -m`` holds exactly for
    ``h.intra`` and every real-space hopping matrix ``m`` (this is a
    stronger, purely-local identity than the usual C H(k)* C^-1 = -H(-k)
    -- it holds matrix-by-matrix, before any Fourier sum over k, because
    pyqula's ``superconductivity.build_eh``/``turn_nambu`` build the hole
    block of *every* hopping matrix independently via the same fixed
    spin-time-reversal map, with no extra R-dependence).

    Derivation: before ``sctk.reorder.block2nambu``'s per-site
    regrouping, the natural operator swapping the electron/hole blocks
    and applying spin time-reversal (``superconductivity.time_reversal``,
    i.e. ``sigma_y`` per site) within each is ``i*tau_y (x) sigma_y``
    (``[[0, sigma_y],[-sigma_y, 0]]`` in block form); reordered into
    pyqula's actual per-site-block-of-4 basis via the same
    ``block2nambu`` transform applied to Hamiltonians, and verified
    numerically against ``h.intra``/``h.hopping`` for representative
    chains with Rashba SOC, exchange and s-wave pairing (see PR
    discussion) -- not (yet) derived from first principles inside this
    module."""
    from ..hamiltonians import sy
    from ..sctk.reorder import block2nambu
    import scipy.sparse as sp
    # Only the site *count* is needed here (not positions), so use
    # geometry.r rather than frac_r: this function runs before
    # get_wannier_hamiltonian's own get_fractional() call further down,
    # so frac_r may not exist yet, or -- the actual bug this replaced --
    # may hold a stale cached array from an earlier, different-sized
    # geometry (e.g. an intermediate supercell during island construction)
    # if has_fractional was reset to False without clearing frac_r itself.
    n_sites = len(h.geometry.r)
    if num_orbitals != 4 * n_sites or not (h.has_eh and h.has_spin):
        raise NotImplementedError(
            "_particle_hole_operator only supports spinful Nambu/BdG "
            f"Hamiltonians (has_eh=True, has_spin=True); got num_orbitals="
            f"{num_orbitals} for {n_sites} sites (has_spin={h.has_spin}, "
            f"has_eh={h.has_eh})")
    isy = np.array(sp.block_diag([sy] * n_sites).todense())
    zero = np.zeros((2 * n_sites, 2 * n_sites), dtype=complex)
    c_unreordered = np.block([[zero, isy], [-isy, zero]])
    return block2nambu(c_unreordered)


def _validate_eh_band_indices(band_indices, num_orbitals):
    """For Nambu/BdG Hamiltonians, a band selection can only be made
    electron-hole symmetric if it is closed under the index pairing
    ``n -> num_orbitals-1-n`` implied by :func:`_particle_hole_operator`
    (ascending-``eigh``-sorted bands at any k: band n's exact
    particle-hole partner is band ``num_orbitals-1-n``, since the full
    spectrum at every k is its own negation under that reindexing --
    picking one forces picking the other). Since ``band_indices`` is a
    contiguous range, this holds exactly when the range is centred on
    ``(num_orbitals-1)/2``."""
    pairs_to = lambda n: num_orbitals - 1 - n
    if sorted(pairs_to(n) for n in band_indices) != sorted(band_indices):
        raise ValueError(
            "get_wannier_hamiltonian: bands must be closed under the "
            f"electron-hole pairing n -> {num_orbitals - 1}-n to enforce particle-hole "
            f"symmetry (pick a band, pick its exact partner too); got {band_indices}")


def _dagger(m):
    """Conjugate transpose of each matrix of ``m``"""
    return np.swapaxes(m.conj(), -1, -2)


def _unitary_polar_factor(m):
    """Closest unitary (or isometry) to each matrix of ``m``, an array
    (...,rows,columns) with at least as many rows as columns."""
    u, _, vh = np.linalg.svd(m, full_matrices=False)
    return u @ vh


def _trial_particle_hole_operator(trial_vectors, particle_hole_operator, atol=1e-8):
    """Unitary ``p`` with ``C conj(T) = T p`` for the trial vectors T (C is
    :func:`_particle_hole_operator`), or None if they do not close under the
    electron-hole conjugation.

    For a band group that contains both partners of every pair, the projector
    on the group satisfies ``P(k) = C conj(P(-k)) C^-1``, and then the starting
    gauge ``W(k) = P(k) T (T^dagger P(k) T)^(-1/2)`` is covariant,
    ``C conj(W(-k)) = W(k) p`` with the same p at every k."""
    image = particle_hole_operator @ trial_vectors.conj()
    p = np.linalg.pinv(trial_vectors) @ image
    if (np.allclose(trial_vectors @ p, image, atol=atol)
            and np.allclose(p.conj().T @ p, np.eye(p.shape[0]), atol=atol)):
        return p
    return None


def _particle_hole_gradient_projector(p, kpt_latt):
    """Function that projects the gradient of the spread, an array
    (num_wann,num_wann,num_kpts), onto the electron-hole covariant one.

    In a covariant gauge ``C conj(W(-k)) = W(k) p`` with the same matrix p at
    every k. A step ``W(k) -> W(k) exp(X(k))`` keeps this property when
    ``X(k) = p conj(X(-k)) p^dagger``. The exact gradient has this symmetry in
    a covariant gauge, since the spread is invariant under the conjugation, but
    its roundoff does not, and it can grow by orders of magnitude along the
    minimization. With the projected gradient the operator stays equal to p."""
    neg_idx = _negative_k_index(kpt_latt)
    def project(gradient):
        mirrored = np.einsum("ij,jlk,ml->imk", p, gradient[:, :, neg_idx].conj(), p.conj())
        return 0.5 * (gradient + mirrored)
    return project


def _closest_covariant_gauge(W_k_mesh, kpt_latt, particle_hole_operator):
    """The electron-hole covariant gauge closest to ``W_k_mesh``, and its
    operator p, ``C conj(W(-k)) = W(k) p``.

    p is the unitary closest to the average over the mesh of the operators
    ``C_wan(k)`` that the gauge carries, and the new gauge is the unitary part
    of ``W(k) + C conj(W(-k)) p^dagger``. The two terms go into each other
    under the conjugation, since ``C conj(C) = 1`` and p is symmetric."""
    p = _unitary_polar_factor(np.mean(
        _induced_particle_hole_operators(W_k_mesh, kpt_latt, particle_hole_operator), axis=2))
    W = np.moveaxis(W_k_mesh, 2, 0) # (num_kpts,num_orbitals,num_wann)
    mirrored = particle_hole_operator @ W[_negative_k_index(kpt_latt)].conj() @ p.conj().T
    return np.moveaxis(_unitary_polar_factor(W + mirrored), 0, 2), p


def _particle_hole_steps(states, kpt_latt, particle_hole_operator, p):
    """The projections on the gauges U(k) of the bands ``states``
    (num_kpts,num_orbitals,num_bands) with ``C conj(W(-k)) = W(k) p`` for
    ``W(k) = states(k) U(k)``, and on the steps between them (see
    :func:`_particle_hole_gradient_projector`), for ``symmetricgauge.minimize``."""
    neg_idx = _negative_k_index(kpt_latt)
    bands = _dagger(states) @ particle_hole_operator @ states[neg_idx].conj()
    return SimpleNamespace(
        average_gauge=lambda U: (U + bands @ U[neg_idx].conj() @ p.conj().T) / 2,
        average_functions=lambda X: (X + p @ X[neg_idx].conj() @ p.conj().T) / 2)


def _randomized_trial_vectors(trial_vectors, seed, particle_hole_operator=None, p=None):
    """The trial vectors with a random part of weight ``_RANDOM_WEIGHT``, the same
    one for the same seed, and rotated by a random unitary among themselves. Trial
    vectors that close under the electron-hole conjugation with the matrix p
    (:func:`_trial_particle_hole_operator`) still do."""
    rng = np.random.default_rng(seed)
    def random_part(shape):
        m = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        return _RANDOM_WEIGHT * m / np.linalg.norm(m, axis=0)
    num_orbitals, num_wann = trial_vectors.shape
    extra = random_part((num_orbitals, num_wann)) * np.linalg.norm(trial_vectors, axis=0)
    if p is not None:
        extra = (extra + particle_hole_operator @ extra.conj() @ p.conj().T) / 2
    rotation = _unitary_polar_factor(np.eye(num_wann) + random_part((num_wann, num_wann)))
    return (trial_vectors + extra) @ rotation


def _localized_start(mesh, states, kpt_latt, positions, trial_vectors, num_iter, conv_tol,
                     conv_window, particle_hole_operator=None):
    """Gauge U(k) (num_kpts,num_bands,num_wann) of the bands ``states`` with the
    smallest spread that is reached from the trial vectors, its centres
    (num_wann,3), and for a Nambu Hamiltonian the operator p of the gauge,
    ``C conj(W(-k)) = W(k) p`` (None otherwise).

    Trial functions on the orbitals often have a symmetry that the functions with the
    smallest spread do not have, such as two partners with the same centre. The
    gradient keeps this symmetry, so a minimization from there stops at a saddle point, or
    leaves it along a direction that only the rounding decides. An overlap
    <w(k)|w(k+b)> close to zero does the same, since its phase, and with it the
    spread, jumps there. So the minimization runs from the trial vectors and from
    ``_NUM_RANDOM_STARTS`` sets with a fixed random part
    (:func:`_randomized_trial_vectors`), each one with a line search that never
    increases the spread (``symmetricgauge.minimize``). The smallest spread of these
    runs is kept, and among equal ones the first. A run can also stop at a phase jump, so
    this is not always the smallest spread that the engine finds, and
    :func:`_wannierize_one_group` compares the two. The functions are in the order of the
    trial vectors on which they have most weight.

    For a Nambu Hamiltonian the trial vectors have to close under the
    electron-hole conjugation. Each run is first free, since a fixed p can keep the
    functions away from the minimum. It goes on from the closest covariant gauge
    with the steps that keep p. A run whose spread is above the smallest one so far
    is not continued, to save time."""
    p_trial = None
    if particle_hole_operator is not None:
        p_trial = _trial_particle_hole_operator(trial_vectors, particle_hole_operator)
    free = SimpleNamespace(average_gauge=lambda U: U, average_functions=lambda X: X)
    def descend(U, centres, steps):
        U, _, info = symmetricgauge.minimize(
            mesh, U, steps, centres, "spread", num_iter=num_iter, conv_tol=conv_tol,
            conv_window=conv_window)
        return float(np.sum(info.spreads)), U, info.centres

    smallest, best = np.inf, None
    for seed in range(_NUM_RANDOM_STARTS + 1):
        start = trial_vectors if seed == 0 else _randomized_trial_vectors(
            trial_vectors, seed, particle_hole_operator, p_trial)
        weight = np.abs(start) ** 2
        centres = (weight / np.sum(weight, axis=0)).T @ positions
        limit = smallest * (1 - _SAME_SPREAD) # an equal spread does not replace the first one
        p = None
        spread, U, centres = descend(_unitary_polar_factor(_dagger(states) @ start), centres, free)
        if particle_hole_operator is not None and spread < limit:
            W, p = _closest_covariant_gauge(
                np.moveaxis(states @ U, 0, 2), kpt_latt, particle_hole_operator)
            spread, U, centres = descend(
                _dagger(states) @ np.moveaxis(W, 2, 0), centres,
                _particle_hole_steps(states, kpt_latt, particle_hole_operator, p))
        if spread < limit:
            smallest, best = spread, (U, centres, p)
        if smallest <= conv_tol: break # atomic functions, nothing is below
    U, centres, p = best
    # function n is the one with the largest weight on the trial vector n
    trial = _dagger(states) @ (trial_vectors / np.linalg.norm(trial_vectors, axis=0))
    weight = np.mean(np.abs(_dagger(trial) @ U) ** 2, axis=0)
    order = linear_sum_assignment(-np.round(weight, 6))[1] # rounded, for a tie to be one
    return U[:, :, order], centres[order], None if p is None else p[np.ix_(order, order)]


def _default_trial_vectors(hamiltonian_k, kpt_latt, band_indices, num_orbitals, num_wann):
    """Default (num_orbitals,num_wann) trial projection matrix for a fixed
    band range (no disentanglement): ``num_wann`` of ``h``'s own orbitals,
    the ones the SCDM column selection (Damle, Lin and Ying,
    arXiv:1507.03354, Algorithm 3) picks for the selected bands on the whole
    wannierization mesh -- :func:`_default_disentanglement_trial_vectors`
    with every selected state weighted by one -- in ascending orbital order,
    so that Wannier function n starts from the n-th picked orbital (the
    identity for a full band manifold).

    Projecting the bands on a picked orbital, A(k) = C(k)^dagger e_i, is
    the column P(k)e_i of the band projector that SCDM-k orthonormalizes
    into a localized function, and the spread minimization starts from
    there. A random start stops in a local minimum in about one call out of
    four for the gapped honeycomb valence band: a total spread of 2.5
    instead of 0.32, centred away from the site with the lower onsite
    energy, where the band lives and which SCDM picks.

    A Nambu Hamiltonian starts from electron-hole pairs of orbitals instead,
    see :func:`_default_nambu_trial_vectors`."""
    no_window = dict.fromkeys(("dis_win_min", "dis_win_max", "dis_froz_min", "dis_froz_max"))
    picked = _default_disentanglement_trial_vectors(
        hamiltonian_k, kpt_latt, band_indices, num_orbitals, num_wann, no_window)
    orbitals = sorted(int(np.argmax(np.abs(picked[:, j]))) for j in range(num_wann))
    trial_vectors = np.zeros((num_orbitals, num_wann), dtype=complex)
    for j, i in enumerate(orbitals):
        trial_vectors[i, j] = 1.0
    return trial_vectors


def _default_nambu_trial_vectors(projections, M_matrix, kmesh, positions, particle_hole_operator,
                                 tie_tol=1e-8, singular_tol=1e-6):
    """Default (num_orbitals,num_wann) trial projection matrix of a Nambu
    Hamiltonian: pairs of its orbitals, each one with its electron-hole
    partner, so that the trial vectors close under the conjugation (see
    :func:`_trial_particle_hole_operator`). The identity for a full band
    manifold.

    The pairs are picked one by one. The next pair is the one that, together
    with the pairs already picked, gives the starting functions with the
    smallest spread. A set whose projections on the selected bands are linearly
    dependent at a k-point is left out, since the starting gauge is arbitrary
    there. If they are close to it somewhere between the mesh points, the
    starting gauge changes fast and its spread is large, so such a set is not
    picked either. The first pair wins a tie.

    ``projections`` (num_wann,num_orbitals,num_kpts) are the overlaps of the
    selected bands with all the orbitals, ``M_matrix`` the overlaps of
    neighbouring k-points, ``kmesh`` the b-vectors of the engine and
    ``positions`` (num_orbitals,3) the Cartesian positions of the orbitals, from
    which the phases of the starting functions are measured, see
    :func:`_wannierize_one_group`."""
    num_wann, num_orbitals, num_kpts = projections.shape
    if num_wann == num_orbitals:
        return np.eye(num_orbitals, dtype=complex)
    a = np.moveaxis(projections, 2, 0) # (num_kpts,num_wann,num_orbitals)
    m = np.moveaxis(M_matrix, (2, 3), (0, 1)) # (nntot,num_kpts,num_wann,num_wann)
    neighbours = kmesh.nnlist.T - 1 # (nntot,num_kpts)
    sheet = np.einsum("oi,ibk->obk", positions, kmesh.bk) # b.r of every orbital
    def starting_spread(orbitals):
        u, s, vh = np.linalg.svd(a[:, :, orbitals], full_matrices=False)
        if np.min(s) < singular_tol:
            return np.inf
        gauge = u @ vh
        overlaps = np.swapaxes(gauge.conj(), 1, 2) @ m @ gauge[neighbours]
        return wann_omega(np.exp(1j * sheet[orbitals]), sheet[orbitals],
                          np.moveaxis(overlaps, (0, 1), (2, 3)),
                          kmesh.bk, kmesh.wb, None).om_tot
    partner = np.argmax(np.abs(particle_hole_operator), axis=0)
    pairs = [[i, int(partner[i])] for i in range(num_orbitals) if i < partner[i]]
    chosen = []
    for _ in range(num_wann // 2):
        spreads = np.array([starting_spread(chosen + pair) for pair in pairs])
        first = int(np.nonzero(spreads <= np.min(spreads) * (1.0 + tie_tol))[0][0])
        chosen += pairs.pop(first)
    trial_vectors = np.zeros((num_orbitals, num_wann), dtype=complex)
    trial_vectors[sorted(chosen), np.arange(num_wann)] = 1.0
    return trial_vectors


def _default_disentanglement_trial_vectors(hamiltonian_k, kpt_latt, band_indices,
        num_orbitals, num_wann, dis_window, outside_weight=1e-2, tie_tol=1e-8):
    """Default (num_orbitals,num_wann) trial projection matrix for a
    disentangling run: ``num_wann`` of ``h``'s own orbitals, picked
    deterministically by the column selection of the SCDM method (Damle,
    Lin and Ying, arXiv:1507.03354; for entangled bands, Damle and Lin,
    arXiv:1703.06958), a QR decomposition with column pivoting of the
    weighted target states.

    The target states are the selected bands inside the outer window on the
    whole wannierization mesh (not only at Gamma, so that a frozen window
    that misses Gamma still picks the orbitals), weighted by a two-level
    version of SCDM's quasi-density-matrix weight: 1 inside the frozen
    window, whose states the optimal subspace has to contain, and
    ``outside_weight`` elsewhere in the outer window, so that the other
    states only break ties or complete a frozen window that spans fewer
    than ``num_wann`` orbitals. Without a frozen window every state in the
    outer window has weight 1.

    The pivoting runs as a pivoted Cholesky factorization of the Gram
    matrix ``G = X^dagger X`` of the weighted states ``X`` (same pivots,
    ``num_orbitals`` wide instead of one row per state), and an orbital
    within a relative ``tie_tol`` of the largest remaining weight counts as
    tied, the lowest index winning, so that symmetry-equivalent orbitals
    (the two sublattices of graphene) do not get picked by rounding noise."""
    eigvals, eigvecs = [], []
    for k in kpt_latt.T:
        e, v = np.linalg.eigh(hamiltonian_k(k))
        eigvals.append(e[band_indices])
        eigvecs.append(v[:, band_indices])
    eigvals = np.array(eigvals)  # (num_kpts, num_bands)
    # the same defaults the disentanglement engine applies to the windows
    win_min = dis_window["dis_win_min"]
    win_max = dis_window["dis_win_max"]
    win_min = float(eigvals.min()) if win_min is None else win_min
    win_max = float(eigvals.max()) if win_max is None else win_max
    froz_max = dis_window["dis_froz_max"]
    froz_min = dis_window["dis_froz_min"]
    froz_min = win_min if froz_min is None else froz_min

    gram = np.zeros((num_orbitals, num_orbitals), dtype=complex)
    for e, v in zip(eigvals, eigvecs):
        in_window = (e >= win_min) & (e <= win_max)
        if froz_max is None:
            w = in_window.astype(float)
        else:
            frozen = in_window & (e >= froz_min) & (e <= froz_max)
            w = np.where(frozen, 1.0, np.where(in_window, outside_weight, 0.0))
        x = v * w  # columns are the weighted states
        gram += np.conj(x) @ x.T  # sum of |w psi|^2 in the orbital basis

    residual = np.real(np.diag(gram)).copy()
    factor = np.zeros((num_orbitals, num_wann), dtype=complex)
    chosen = []
    for j in range(num_wann):
        available = [i for i in range(num_orbitals) if i not in chosen]
        rmax = max(residual[i] for i in available)
        if rmax <= tie_tol * max(1.0, np.real(np.trace(gram))):
            i = available[0]  # rank exhausted: the lowest unused orbital
        else:
            i = next(i for i in available if residual[i] >= rmax * (1.0 - tie_tol))
            factor[:, j] = (gram[:, i] - factor[:, :j] @ np.conj(factor[i, :j])) / np.sqrt(residual[i])
            residual -= np.abs(factor[:, j]) ** 2
        chosen.append(i)
    trial_vectors = np.zeros((num_orbitals, num_wann), dtype=complex)
    for j, i in enumerate(chosen):
        trial_vectors[i, j] = 1.0
    return trial_vectors


def _mesh_index_of(kpt_latt, targets, atol, on_miss):
    """For each column of ``targets`` (fractional k-points, any real
    values -- not necessarily pre-reduced to ``[0,1)``), the column index
    of the matching point (mod 1) on mesh ``kpt_latt``, matched by
    minimum-image (periodic, wrap-around) distance -- i.e. a component
    difference of ``0.999999...`` (as roundoff can produce for a
    mathematically exact ``0``/``1`` boundary case, e.g. from
    ``np.linalg.inv`` in :meth:`pointgroup.CompiledSymmetry.k_image`) is
    treated as the ``~0`` it actually is on the torus, not as ``~1``.
    Plain ``np.mod(np.abs(diff), 1.0)`` alone does *not* do this: once
    both operands are already reduced to ``[0,1)`` that outer ``mod`` is
    a no-op, so it silently reports such a roundoff-wrapped near-integer
    as maximally far instead of maximally close -- confirmed to cause
    spurious "mesh is not closed" failures on genuinely closed meshes for
    3D lattices whose symmetry-induced integer matrices are not sparse
    (e.g. ``geometry.pyrochlore_lattice()``).

    ``on_miss(k)`` builds the ``ValueError`` message for column ``k`` if
    no match is found within ``atol``."""
    num_kpts = kpt_latt.shape[1]
    targets = np.mod(targets, 1.0)
    idx = np.empty(num_kpts, dtype=int)
    for k in range(num_kpts):
        diff = np.mod(np.abs(kpt_latt - targets[:, k:k + 1]), 1.0)
        diff = np.minimum(diff, 1.0 - diff)  # minimum-image distance on the torus
        d2 = np.sum(diff ** 2, axis=0)
        j = int(np.argmin(d2))
        if d2[j] > atol:
            raise ValueError(on_miss(k))
        idx[k] = j
    return idx


def _negative_k_index(kpt_latt, atol=1e-8):
    """For each column of ``kpt_latt`` (fractional mesh k-points), the
    column index of ``-k`` (mod 1) on the same mesh -- a Gamma-centred
    Monkhorst-Pack mesh is always closed under negation, which the
    electron-hole symmetrization below relies on."""
    return _mesh_index_of(
        kpt_latt, -kpt_latt, atol,
        lambda k: "get_wannier_hamiltonian: k-mesh is not closed under k -> -k, "
                  "needed to enforce electron-hole symmetry")


def _induced_particle_hole_operators(W_k_mesh, kpt_latt, particle_hole_operator):
    """(num_wann,num_wann,num_kpts) array of the electron-hole operators
    ``C_wan(k) = W(k)^dagger @ particle_hole_operator @ conj(W(-k))`` that a
    gauge ``W_k_mesh`` carries."""
    return np.einsum("ink,ij,jmk->nmk", W_k_mesh.conj(), particle_hole_operator,
                     W_k_mesh[:, :, _negative_k_index(kpt_latt)].conj(), optimize=True)


def _particle_hole_variation(C_wan_all):
    """Largest change over the mesh of the operators of
    :func:`_induced_particle_hole_operators`, zero in a covariant gauge."""
    return np.max(np.abs(C_wan_all - C_wan_all[:, :, :1]))


def _check_closed_under_particle_hole(C_bare, kpt_latt, particle_hole_operator, atol=1e-4):
    """Raise unless the selected bands, the columns of ``C_bare``, are closed
    under the electron-hole conjugation at every mesh k-point.

    They are when the operator that they carry
    (:func:`_induced_particle_hole_operators`) is unitary, which does not depend
    on the gauge. It is not unitary when the band selection slices *through* a
    degenerate multiplet (picking some, not all, of it), since eigh's choice of
    basis within that multiplet is arbitrary."""
    operators = np.moveaxis(
        _induced_particle_hole_operators(C_bare, kpt_latt, particle_hole_operator), 2, 0)
    deviation = np.max(np.abs(np.swapaxes(operators.conj(), 1, 2) @ operators
                              - np.eye(C_bare.shape[1])), axis=(1, 2))
    if np.max(deviation) > atol:
        k = int(np.argmax(deviation))
        raise ValueError(
            "get_wannier_hamiltonian: the selected band group's induced "
            f"electron-hole operator is not unitary at k={kpt_latt[:, k]} (deviation "
            f"{deviation[k]:.3g}), so exact particle-hole symmetry cannot be enforced -- this band "
            "selection likely slices through a degenerate multiplet (picks some, not all, "
            "of a degenerate cluster), which has no well-defined electron-hole-covariant "
            "subspace; pick a band range that is a union of whole degenerate "
            "multiplets")


def _wannier_particle_hole_operator_from_gauge(W_k_mesh, kpt_latt, particle_hole_operator):
    """The *actual* particle-hole operator induced on the converged Wannier
    gauge, ``C_wan(k) = W(k)^dagger @ particle_hole_operator @
    conj(W(-k))``, unitary since the selected bands are closed under the
    conjugation (:func:`_check_closed_under_particle_hole`).

    The real-space Hamiltonian is electron-hole symmetric with one matrix
    ``C_wan`` only if ``C_wan(k)`` is the *same* at every k, a gauge that is
    electron-hole covariant. The minimization ends in such a gauge when it
    starts from one (:func:`_wannierize_one_group`), so the check fails for
    trial vectors that do not close under the conjugation, or whose
    projections on the selected bands are linearly dependent at some
    k-point."""
    C_wan_all = _induced_particle_hole_operators(W_k_mesh, kpt_latt, particle_hole_operator)
    variation = _particle_hole_variation(C_wan_all)
    if variation > _COVARIANCE_ATOL:
        raise ValueError(
            "get_wannier_hamiltonian: the electron-hole operator induced by the converged "
            f"Wannier gauge is not the same matrix at every mesh k-point (max variation "
            f"{variation:.3g}), so the Wannier Hamiltonian would not be electron-hole "
            "symmetric. The gauge has to start from trial vectors that contain the "
            "electron-hole partner of each one, and their projections on the selected "
            "bands have to be linearly independent at every k-point; the default "
            "trial_vectors=None picks such orbitals. More iterations or a denser nk do "
            "not change this")
    return C_wan_all[:, :, 0]


def _enforce_particle_hole_symmetry(H_k_mesh, kpt_latt, C_wan):
    """Symmetrize a Wannier-gauge Bloch Hamiltonian mesh so the
    reconstructed real-space Hamiltonian has *exact* electron-hole
    symmetry: ``H_sym(k) := 1/2 [H(k) - C_wan H(-k)* C_wan^-1]`` at every
    mesh k (both terms Hermitian, so is the average); Fourier-transforming
    this satisfies ``C_wan @ conj(h_R) @ C_wan^-1 == -h_R`` for every
    real-space hopping matrix h_R, mirroring
    :func:`_particle_hole_operator`'s identity for the original ``h``.
    The gauge is already covariant to ``_COVARIANCE_ATOL`` or better, so the
    average only removes what is left."""
    neg_idx = _negative_k_index(kpt_latt)
    C_inv = C_wan.conj().T
    num_kpts = H_k_mesh.shape[2]
    H_sym = np.empty_like(H_k_mesh)
    for k in range(num_kpts):
        mirrored = -C_wan @ H_k_mesh[:, :, neg_idx[k]].conj() @ C_inv
        H_sym[:, :, k] = 0.5 * (H_k_mesh[:, :, k] + mirrored)
    return H_sym


def _resolve_symmetries(h, symmetries, symmetric_functions=False):
    """Turn ``get_wannier_hamiltonian``'s ``symmetries`` argument
    (``None``, ``"auto"``, or a list of ``pointgroup.SymmetryOperation``)
    into a group-closed list of ``pointgroup.CompiledSymmetry``, ready for
    :func:`_enforce_point_group_symmetry`.

    ``"auto"`` only ever *narrows* ``h.geometry``'s detected point group
    down to the operations verified against ``h`` itself (see
    ``pointgroup.find_point_group`` -- a Hamiltonian's symmetries are
    always a subset of its geometry's, never a superset); an explicit
    list is verified the same way, but raises instead of silently
    dropping an operation the caller explicitly asked for, since that
    almost always means a mistake in the requested operation rather than
    something to quietly ignore.

    With ``symmetric_functions`` the group can contain time reversal, and
    "auto" includes it when it is a symmetry of ``h``. The symmetrization of
    the Hamiltonian alone only takes unitary operations."""
    if symmetries is None:
        return []
    if h.has_eh:
        raise NotImplementedError(
            "get_wannier_hamiltonian: symmetries= is not implemented for Nambu/BdG "
            "Hamiltonians (h.has_eh=True) -- see wanniertk/../symmetrytk/pointgroup.py's "
            "module docstring")
    if isinstance(symmetries, str):
        if canonical(symmetries, ["auto"]) != "auto":
            raise ValueError(
                f"get_wannier_hamiltonian: symmetries={symmetries!r} is not one of the accepted "
                'values, which are "auto", None or a list of pointgroup.SymmetryOperation')
        found = pointgroup.find_point_group(h.geometry, h=h)
        if symmetric_functions:
            theta = pointgroup.compile_symmetry(h, pointgroup.time_reversal_operation())
            if theta is not None: found.append(theta)
        return pointgroup.close_group(h, found)
    ops = list(symmetries)
    if not ops:
        return []
    for op in ops:
        if op.time_reversal and not symmetric_functions:
            raise ValueError(
                f"get_wannier_hamiltonian: {op!r} contains time reversal, which requires "
                "symmetric_functions=True; symmetries= alone enforces unitary operations")
        if pointgroup.compile_symmetry(h, op) is None:
            measured = pointgroup.symmetry_deviation(h, op)
            if measured is None:
                reason = "it does not take the sites of the geometry to other sites. Check"
            else:
                reason = ("the largest element of H(gk) - g H(k) g^-1 is {:.2g}, above the "
                          "tolerance {:.2g}. If H comes from a mean-field calculation, converge "
                          "it further, with a smaller tol=, otherwise check").format(*measured)
            raise ValueError(
                f"get_wannier_hamiltonian: symmetries= includes {op!r}, which is not a "
                f"verified symmetry of this Hamiltonian: {reason} the operation, "
                'or use symmetries="auto" to only ever use genuinely-present ones')
    return pointgroup.close_group(h, ops)


def _symmetry_target_index(compiled, kpt_latt, atol=1e-6):
    """For each mesh index ``k``, the mesh index of
    ``compiled.k_image(kpt_latt[:,k])`` (mod 1) -- generalizes
    :func:`_negative_k_index` (the ``k -> -k`` case used for
    electron-hole symmetry) to an arbitrary point-group operation's
    ``k -> k'`` action. Requires the k-mesh to be closed under this
    action, true for a Gamma-centred Monkhorst-Pack mesh as long as the
    operation doesn't need to relate periodic directions sampled with
    different densities."""
    dim = kpt_latt.shape[0]
    num_kpts = kpt_latt.shape[1]
    images = np.array([compiled.k_image(kpt_latt[:, k])[:dim] for k in range(num_kpts)]).T
    return _mesh_index_of(
        kpt_latt, images, atol,
        lambda k: "get_wannier_hamiltonian: k-mesh is not closed under symmetry "
                  f"{compiled.op.name}'s k -> k' action (needed to enforce it) -- likely an "
                  "anisotropic nk mismatched with a symmetry that mixes periodic directions "
                  "sampled at different densities; use a uniform nk instead")


def _point_group_wannier_operators(compiled, W_k_mesh, kpt_latt, target_idx,
                                    unitarity_atol=1e-4):
    """``(num_wann,num_wann,num_kpts)`` array of the Wannier-gauge
    intertwiners ``D(R,k) = W(Rk)^dagger @ P(R,k) @ W(k)`` induced by one
    compiled symmetry -- the point-group analogue of
    :func:`_wannier_particle_hole_operator_from_gauge`, without the
    complex conjugation that function needs for its antiunitary operator
    (a point-group operation is unitary, so none appears here).

    ``D(R,k)`` is unitary at every mesh k whenever the selected band
    subspace is a genuine union of ``R``-related multiplets (proof:
    unitarity of ``P(R,k)``, ``W(Rk)`` and ``W(k)`` alone gives this) --
    so a unitarity failure means the band selection slices through a
    symmetry-related degenerate multiplet, checked here and raised on,
    exactly mirroring the electron-hole case. Unlike that case, no
    separate "same matrix at every k" check is needed: ``D(R,k)``
    genuinely depends on k by construction, and the family
    ``{D(R,k)}_{R,k}`` automatically satisfies the group cocycle
    condition ``D(R2,R1 k) D(R1,k) = D(R2 R1,k)`` given only the
    per-(R,k) unitarity checked here (each ``P(R,k)`` maps the selected
    subspace at k isomorphically onto the one at ``Rk``, so composing two
    such maps composes their group elements) -- which is exactly what
    makes the group-averaging in :func:`_enforce_point_group_symmetry`
    exactly covariant rather than merely unitary."""
    num_kpts = kpt_latt.shape[1]
    num_wann = W_k_mesh.shape[1]
    D_all = np.empty((num_wann, num_wann, num_kpts), dtype=complex)
    for k in range(num_kpts):
        P, _ = compiled.orbital_operator(kpt_latt[:, k])
        kdst = target_idx[k]
        D = W_k_mesh[:, :, kdst].conj().T @ P @ W_k_mesh[:, :, k]
        err = np.max(np.abs(D.conj().T @ D - np.eye(num_wann)))
        if err > unitarity_atol:
            raise ValueError(
                "get_wannier_hamiltonian: the selected band group's induced operator for "
                f"symmetry {compiled.op.name} is not unitary at k={kpt_latt[:, k]} (deviation "
                f"{err:.3g}) -- this band selection likely slices through a symmetry-related "
                "degenerate multiplet (picks some, not all, of it), which has no well-defined "
                "symmetry-covariant subspace for this operation; pick a band range that is a "
                "union of whole such multiplets, drop this symmetry from `symmetries`, or "
                "increase num_iter/nk if this is a convergence issue")
        D_all[:, :, k] = D
    return D_all


def _enforce_point_group_symmetry(H_k_mesh, W_k_mesh, kpt_latt, group):
    """Symmetrize a Wannier-gauge Bloch Hamiltonian mesh over a
    group-closed list of ``pointgroup.CompiledSymmetry`` (see
    :func:`_resolve_symmetries`) via the Reynolds/group-averaging
    operator ``H_sym(k) = (1/|G|) sum_R D(R,k_src) H(k_src) D(R,k_src)^dagger``,
    ``k_src`` the mesh point ``R`` maps to ``k`` -- the point-group
    analogue of :func:`_enforce_particle_hole_symmetry`. A no-op (returns
    ``H_k_mesh`` unchanged) when ``group`` is empty.

    Unlike the electron-hole case, this is *not* generally correcting a
    real violation: for a genuine unitary symmetry (no conjugation, unlike
    electron-hole's antiunitary ``C``), one can show algebraically that
    ``D(R,k) H(k) D(R,k)^dagger == H(k_dst)`` *already* holds exactly for
    *any* per-k gauge ``W(k)`` built from true eigenvectors of the
    selected subspace -- the projector ``W(k) W(k)^dagger`` onto that
    subspace is gauge-independent, and the whole identity reduces to the
    original Hamiltonian's own symmetry once the per-(R,k) unitarity in
    :func:`_point_group_wannier_operators` holds (confirmed empirically:
    a deliberately non-covariant, per-k-random gauge on a genuine
    invariant subspace already satisfies this to machine precision,
    before this function is even called). So this averaging step is
    mainly a numerical-residual cleanup + a strong validation gate (via
    the unitarity check) rather than a correction. What this does *not* guarantee: that the *Wannier
    functions themselves* (``W_k_mesh``, hence ``wannier_functions`` and
    ``wannier_centres``) go into each other under the symmetries -- that needs
    ``D(R,k)`` to depend on k only through the lattice vectors by which the
    functions are translated, a constraint on the gauge that the minimization
    has to keep. This is what ``symmetric_functions=True`` does, with the
    minimizer of ``symmetricgauge.py`` and without this function.
    The operations here are unitary: ``D(R,k)`` has no conjugation.

    Accumulates by looping over each group element's *source* k (scatter-
    adding each term straight into its destination ``tgt[k_src]``) rather
    than looping over destination k and inverting ``tgt`` first -- same
    sum (``tgt`` is a bijection on the mesh, checked by
    :func:`_symmetry_target_index`), one array instead of two."""
    if not group:
        return H_k_mesh
    num_kpts = kpt_latt.shape[1]
    H_sym = np.zeros_like(H_k_mesh)
    for compiled in group:
        tgt = _symmetry_target_index(compiled, kpt_latt)
        D_all = _point_group_wannier_operators(compiled, W_k_mesh, kpt_latt, tgt)
        for k_src in range(num_kpts):
            D = D_all[:, :, k_src]
            H_sym[:, :, tgt[k_src]] += D @ H_k_mesh[:, :, k_src] @ D.conj().T
    return H_sym / len(group)


def _degeneracy_tolerance(eig_full, rel_tol):
    """Largest distance of two levels that count as degenerate: ``rel_tol``
    times the width of the widest band over the mesh, so that it follows the
    unit of energy and is the same after a rigid shift of the energies or
    with a level far away from the others (a site removed with a large onsite
    energy). It is never below the roundoff of the eigenvalues."""
    width = np.max(np.ptp(eig_full, axis=1)) # (num_orbitals,num_kpts)
    return max(rel_tol * width, 1e-12 * np.max(np.abs(eig_full)))


def _smooth_degenerate_gauge(C_full, eig_full, nnlist, rel_tol=1e-6):
    """Re-rotate each mesh k-point's (near-)degenerate eigenvector
    clusters so they vary smoothly across the mesh, instead of the
    arbitrary orthonormal basis ``np.linalg.eigh`` happens to return
    within a degenerate subspace (any rotation within it is an equally
    valid set of eigenvectors, but an uncorrelated, k-by-k-independent
    choice is *not* smooth).

    Why this matters even for a *fixed* band-index selection: the
    Marzari-Vanderbilt overlap matrices ``M(k,k+b) = C(k)^dagger C(k+b)``
    (see :func:`_build_overlaps`) are gauge-covariant -- built from any
    smoothly-varying eigenbasis of the same selected subspace, they carry
    the same physical information, and the CG spread minimization is
    designed to optimize away whatever smooth gauge choice was made. But
    at an isolated band touching/crossing, an *unaligned* per-k
    diagonalization can rotate wildly between neighboring mesh points
    with no relation to each other, which the finite-difference M-matrix
    construction has no way to distinguish from a genuine, physical
    band-character discontinuity. Left uncorrected, this corrupts the CG
    optimization specifically around the touching point, showing up as a
    couple of pathologically large Wannier spreads and wild real-space
    interpolation ringing far from that point, even though the selected
    subspace itself is perfectly smooth (its total projector is
    continuous through the touching point).

    Fixed by an orthogonal-Procrustes alignment: process mesh k-points in
    breadth-first order over the ``nnlist`` neighbor graph (so every
    k-point except the root has an already-processed neighbor to align
    against, regardless of mesh dimensionality), and within each
    near-degenerate cluster (:func:`_degeneracy_tolerance`), rotate the
    cluster's eigenvectors by the unitary that maximizes their overlap
    with the same cluster at that neighbor -- the standard closed-form
    solution (``rot = Vh^dagger @ U^dagger`` from the overlap's SVD).
    Non-degenerate bands need no correction: a lone eigenvector's
    arbitrary overall phase doesn't create the same ill-conditioning (the
    CG's own per-k gauge freedom already absorbs it)."""
    num_orbitals, _, num_kpts = C_full.shape
    tol = _degeneracy_tolerance(eig_full, rel_tol)
    parent_of = {0: None}
    order = [0]
    qi = 0
    while qi < len(order):
        k = order[qi]; qi += 1
        for nn in range(nnlist.shape[1]):
            k2 = int(nnlist[k, nn]) - 1
            if k2 not in parent_of:
                parent_of[k2] = k
                order.append(k2)
    if len(order) != num_kpts:
        raise ValueError("get_wannier_hamiltonian: k-mesh neighbor graph (nnlist) is not "
                          "connected, cannot align degenerate gauges across it")

    C_aligned = C_full.copy()
    for k in order[1:]:
        kp = parent_of[k]
        e = eig_full[:, k]
        start = 0
        while start < num_orbitals:
            end = start + 1
            while end < num_orbitals and e[end] - e[end - 1] < tol:
                end += 1
            if end - start > 1: # a (near-)degenerate cluster [start,end)
                overlap = C_aligned[:, start:end, kp].conj().T @ C_full[:, start:end, k]
                U, _, Vh = np.linalg.svd(overlap)
                rot = Vh.conj().T @ U.conj().T
                C_aligned[:, start:end, k] = C_full[:, start:end, k] @ rot
            start = end
    return C_aligned


def _build_overlaps(hamiltonian_k, num_orbitals, kpt_latt, nnlist, nncell,
                     num_periodic, orbital_positions_frac, band_indices):
    """Diagonalize ``hamiltonian_k`` on the wannierization mesh and build
    the M/eigenvalue arrays ``wannierpy.run`` needs, restricted to a
    fixed band subset. A pyqula-local port of the
    relevant part of wannierpy's examples/_tb_utils.py::build_overlaps
    (that module is example code, not part of wannierpy's installable
    package, so it isn't imported directly).

    Also returns ``C_bare``, the same selected-band eigenvectors *before*
    the position regauging below, in pyqula's own orbital-basis
    convention -- needed by :func:`_wannierize_one_group` for the
    projections on the trial orbitals and to reconstruct
    actual real-space Wannier functions (as opposed to just the
    Wannier-gauge Hamiltonian, which -- per the module docstring --
    doesn't care which convention U(k) is applied to), and ``H_bands``, the
    Hamiltonian C_bare(k)^dagger @ hamiltonian_k(k) @ C_bare(k) in this basis,
    shape (num_selected,num_selected,num_kpts)."""
    num_kpts = kpt_latt.shape[1]
    nntot = nnlist.shape[1]
    num_selected = len(band_indices)

    H_full = np.array([np.asarray(hamiltonian_k(k), dtype=complex) for k in kpt_latt.T])
    atol = 1e-8 * min(1.0, np.max(np.abs(H_full))) # in the unit of energy of H
    C_full = np.empty((num_orbitals, num_orbitals, num_kpts), dtype=complex)
    eig_full = np.empty((num_orbitals, num_kpts))
    for k, Hk in enumerate(H_full):
        if not np.allclose(Hk, Hk.conj().T, atol=atol):
            raise ValueError(f"hamiltonian_k(k={kpt_latt[:, k]}) is not Hermitian")
        w, v = np.linalg.eigh(Hk)
        eig_full[:, k] = w
        C_full[:, :, k] = v

    C_full = _smooth_degenerate_gauge(C_full, eig_full, nnlist)

    # bare (un-regauged) selected-band eigenvectors -- pyqula's own
    # orbital-basis convention, kept aside so the projections and the actual real-space
    # Wannier functions can later be built in that same convention (see
    # _wannierize_one_group); the M matrices below need the
    # position-regauged C instead (see module docstring), so both are
    # computed off the same eigh call but diverge from here on.
    C_bare = C_full[:, list(band_indices), :].copy()
    H_bands = _bloch_hamiltonian_from_gauge(C_bare, np.moveaxis(H_full, 0, 2))

    # Regauging from pyqula's periodic-gauge basis states (|k,b>_perio =
    # (1/sqrt N) sum_R exp(i2*pi*k.R)|R,b>) to Wannier90's convention I
    # (|k,b>_conv1 = (1/sqrt N) sum_R exp(i2*pi*k.(R+tau_b))|R,b> =
    # exp(i2*pi*k.tau_b) |k,b>_perio) needs the *coefficient* transform, not
    # the basis-vector one: writing the same physical state as sum_b c_b
    # |k,b>_perio = sum_b c'_b |k,b>_conv1 and substituting
    # |k,b>_perio = exp(-i2*pi*k.tau_b) |k,b>_conv1 gives
    # c'_b = c_b * exp(-i2*pi*k.tau_b) -- the OPPOSITE sign from the basis
    # vectors' own phase (the usual covariant/contravariant flip for
    # coordinates vs. basis vectors under a phase rescaling). C_full's
    # columns store eigenvector *coefficients* (eigh's output), so this
    # regauging phase must carry the minus sign.
    tau = np.asarray(orbital_positions_frac, dtype=np.float64)  # (num_orbitals,3)
    phase = np.exp(-1j * 2 * np.pi * (tau @ kpt_latt))  # (num_orbitals,num_kpts)
    C_full = C_full * phase[:, None, :]  # regauge each orbital row, see module docstring

    C = C_full[:, list(band_indices), :]
    eigenvalues = eig_full[list(band_indices), :]

    # Wrap-around phase correction. A mesh neighbor k+b that leaves the
    # first BZ is written as k2+G on the mesh (k2 = nnlist-1, G = nncell,
    # an integer reciprocal-lattice shift). In the position-regauged
    # ("convention I") gauge used for the M matrices, eigenvector
    # *coefficients* obey C(k2+G)_alpha = exp(-i 2*pi G.tau_alpha)
    # C(k2)_alpha (same sign as the regauging phase above, by the same
    # coefficient-vs-basis-vector argument -- see it for the derivation),
    # so the true overlap is
    # M(k,b) = C(k)^dagger @ diag(exp(-i 2*pi G.tau)) @ C(k2). The bare
    # C(k2) (missing that phase) is what the old code used, which silently
    # dropped the G-dependent phase whenever a neighbor wrapped -- the
    # bug behind huge, mesh-dependent spreads on ribbon geometries.
    #
    # Only G components along genuinely periodic directions are physical:
    # pyqula pads non-periodic directions with dummy lattice vectors
    # (e.g. a2=[0,100,0]) whose tiny reciprocal vectors make kmesh_get
    # emit spurious b-vectors with nncell!=0 there, while tau along those
    # directions is a raw cartesian coordinate (get_fractional leaves
    # non-periodic axes untransformed), not a meaningful fractional
    # position -- so their tau.G product is meaningless. Masking G to the
    # periodic directions keeps those self-neighbors at M = C^dagger C
    # (as before) while applying the correct phase where it belongs.
    G_mask = np.zeros(3, dtype=np.float64)
    G_mask[:num_periodic] = 1.0
    M_matrix = np.empty((num_selected, num_selected, nntot, num_kpts), dtype=complex)
    for k in range(num_kpts):
        for nn in range(nntot):
            k2 = int(nnlist[k, nn]) - 1
            G = nncell[:, k, nn].astype(np.float64) * G_mask
            wrap_phase = np.exp(-1j * 2 * np.pi * (tau @ G))  # (num_orbitals,)
            M_matrix[:, :, nn, k] = C[:, :, k].conj().T @ (wrap_phase[:, None] * C[:, :, k2])

    return M_matrix, eigenvalues, C_bare, H_bands


def _bloch_hamiltonian_from_gauge(gauge, H_bands):
    """H_W(k) = V(k)^dagger @ H_bands(k) @ V(k), the Hamiltonian of the
    selected bands in the Wannier gauge V(k). ``gauge[m,n,k]``: m = index
    into the selected bands, n = Wannier index. ``H_bands`` is the
    Hamiltonian in the basis of :func:`_build_overlaps`, and not only its
    eigenvalues, since the states of a cluster that
    :func:`_smooth_degenerate_gauge` rotates are not exactly eigenstates. For a
    square V(k) the energies of the selected bands on the mesh do not change.
    They are those of ``h``, up to the tolerance of
    :func:`_smooth_degenerate_gauge` when the selection cuts a group of nearly
    degenerate levels, since the rotation then mixes states of both sides."""
    v, m = np.moveaxis(gauge, 2, 0), np.moveaxis(H_bands, 2, 0)
    return np.moveaxis(np.swapaxes(v.conj(), 1, 2) @ m @ v, 0, 2)


def _disentangled_gauge(U_matrix, U_matrix_opt, lwindow):
    """The full gauge V(k) of a disentangled run, shape
    (num_bands,num_wann,num_kpts), which comes in two pieces: the
    optimal-subspace matrix ``U_matrix_opt(k)`` (outer-window states ->
    ``num_wann`` optimally-connected states) and the Wannierisation
    rotation ``U_matrix(k)`` (``num_wann`` -> ``num_wann``). Their
    product V(k) has the role that ``U_matrix`` has with a fixed window.

    The bookkeeping this exists for: ``U_matrix_opt``'s rows are
    *window-relative*, i.e. row i of column k is the i-th band that
    ``lwindow`` marks as inside the outer window at that k-point, not
    band i. The outer window generally holds a different number of bands
    (and starts at a different band) at different k, so the rows have to
    be looked up per k-point, and V(k) is zero on the bands outside it."""
    num_bands, num_kpts = lwindow.shape
    gauge = np.zeros((num_bands, U_matrix.shape[1], num_kpts), dtype=complex)
    for k in range(num_kpts):
        rows = np.nonzero(lwindow[:, k])[0] # bands inside the outer window at k
        gauge[rows, :, k] = U_matrix_opt[:len(rows), :, k] @ U_matrix[:, :, k]
    return gauge


def _fourier_coefficients(M_k_mesh, kpt_latt, cells):
    """``(1/N) sum_k M(k) exp(-i 2*pi R.k)`` over the N mesh k-points, for
    every row R of ``cells`` (integer lattice coordinates), shape
    (num_cells,dim1,dim2). Only fixed by the mesh up to a translation of R
    by a supercell vector (``mp_grid`` cells along each direction): which
    representative of each such class is kept is decided by the callers,
    :func:`_mesh_to_real_space` and :func:`_mesh_to_wannier_functions`."""
    phase = np.exp(-1j * 2 * np.pi * (cells @ kpt_latt))  # (num_cells,num_kpts)
    return np.einsum("rk,ijk->rij", phase, M_k_mesh) / M_k_mesh.shape[2]


def _wigner_seitz_cells(mp_grid, real_lattice, dim, ws_distance_tol=1e-5):
    """Cells R of the Wigner-Seitz cell of the Born-von Karman supercell
    (``mp_grid`` unit cells of ``real_lattice`` along each periodic
    direction, distances measured with the real metric of the lattice), as
    an (nrpts,3) integer array, and their degeneracies ``ndegen``: the
    number of supercell-equivalent images of R at the same, smallest
    distance from the origin.

    This is the set of cells and degeneracies of Wannier90's
    ``hamiltonian_wigner_seitz`` (ported in
    ``wannierpy/_engine/ws_vectors.py``, with the same tolerance on
    distances), found one class of cells at a time rather than by
    Wannier90's search over a fixed box of two supercells in every
    direction. That box misses part of the cell, and the port raises, when
    the mesh is much denser along one lattice vector than along another of
    a non-orthogonal lattice (``nk=[12,2]`` on the honeycomb lattice);
    here the search range follows from the lattice itself. Both give the
    same cells wherever Wannier90's search succeeds.

    The range: the closest image of a cell is no farther from the origin
    than the corresponding cell of the supercell box centred on the
    origin, and so no farther than its farthest corner, ``rho``; its
    coordinate along a_i is then at most ``rho*|b_i|``, with b_i the dual
    vectors (a_i.b_j = delta_ij), and one more supercell covers the offset
    of the cell each class starts from."""
    mp = np.asarray(mp_grid, dtype=np.int64)[:dim]
    lattice = np.asarray(real_lattice, dtype=np.float64)[:dim]
    metric = lattice @ lattice.T
    corners = np.array(list(itertools.product([-0.5, 0.5], repeat=dim))) * mp
    rho = np.sqrt(np.max(np.einsum("ci,ij,cj->c", corners, metric, corners)))
    dual_norm = np.sqrt(np.diag(np.linalg.inv(metric)))
    reach = np.ceil(rho * dual_norm / mp).astype(int) + 1
    shifts = np.array(list(itertools.product(*[range(-t, t + 1) for t in reach]))) * mp
    irvec, ndegen = [], []
    for cell in itertools.product(*[range(n) for n in mp]): # one cell of every class
        images = np.array(cell) + shifts
        dist = np.einsum("pi,ij,pj->p", images, metric, images)
        closest = images[np.abs(dist - dist.min()) < ws_distance_tol ** 2]
        irvec.extend(closest)
        ndegen.extend([len(closest)] * len(closest))
    irvec = np.array(irvec, dtype=np.int64)
    padded = np.zeros((len(irvec), 3), dtype=np.int64) # non-periodic directions: R=0
    padded[:, :dim] = irvec
    return padded, np.array(ndegen)


def _mesh_to_real_space(M_k_mesh, kpt_latt, mp_grid, real_lattice, dim, centres=None):
    """Inverse-Fourier-transform a Hermitian (dim1,dim1,num_kpts) Bloch
    matrix sampled on a Monkhorst-Pack mesh into a ``{R: (dim1,dim1)
    ndarray}`` dict of real-space hoppings, in pyqula's own Bloch
    convention (H(k) = sum_R m_R exp(i 2*pi R.k), see htk/bloch.py's
    evaluate_bloch_matrix_jit), such that the resulting H(k) reproduces
    ``M_k_mesh`` exactly at every mesh k-point and is Hermitian at every
    k, on the mesh or not.

    The mesh fixes m_R only up to a supercell translation of R (see
    :func:`_fourier_coefficients`), so a set of cells has to be chosen.
    The cells are those of the Wigner-Seitz cell of the Born-von Karman
    supercell, each hopping divided by the degeneracy ``ndegen`` of its
    cell (:func:`_wigner_seitz_cells`), which is Wannier90's
    construction (the cells of ``hamiltonian_wigner_seitz``, and the
    H(R)/ndegen(R) its band interpolation, ``plot_interpolate_bands``,
    sums over):

    - every class of cells equivalent modulo the supercell carries a total
      weight sum(1/ndegen) = 1, so the mesh is reproduced exactly;
    - the Wigner-Seitz cell is symmetric under R -> -R, with
      ndegen(-R) = ndegen(R), and m_{-R} = m_R^dagger for a Hermitian
      M(k), so H(k) is Hermitian at every k. A plain box of ``nk`` cells
      per direction is not: for an even ``nk`` it holds R = -nk/2 but not
      +nk/2, and H(k) away from the mesh picks up an anti-Hermitian part
      (2e-2 for the gapped honeycomb valence band on an 8x8 mesh);
    - the cells are the ones closest to the origin in real space, so on a
      non-orthogonal lattice the hoppings sit on a hexagon rather than on a
      skewed parallelogram, and the interpolation between mesh points is
      better even where the box is Hermitian (odd ``nk``): a largest band
      error of 4.7e-4 rather than 2.0e-3 away from the mesh for that
      band on an 11x11 mesh.

    Without ``centres`` the distance is measured from the origin for every pair
    of Wannier functions. With ``centres`` (num_wann,3), the Cartesian centres c
    of the functions, it is the distance R + c_n - c_m between the two
    functions of each element (:func:`_closest_images`), which is Wannier90's
    ``use_ws_distance``. The operations of a symmetry group that map the centres
    onto each other then map the hoppings onto each other too, so H(k) has the
    symmetry at every k, on the mesh or not."""
    if centres is not None:
        return _closest_images(M_k_mesh, kpt_latt, mp_grid, real_lattice, dim, centres)
    irvec, ndegen = _wigner_seitz_cells(mp_grid, real_lattice, dim)
    M_R_all = _fourier_coefficients(M_k_mesh, kpt_latt, irvec) / ndegen[:, None, None]
    return {tuple(int(x) for x in irvec[idx]): M_R_all[idx] for idx in range(len(irvec))}


def _closest_images(M_k_mesh, kpt_latt, mp_grid, real_lattice, dim, centres, tol=1e-5):
    """The ``{R: matrix}`` of :func:`_mesh_to_real_space` with the element (m,n)
    of each class of cells on the images R where the distance
    ``|R + c_n - c_m|`` between the two functions is smallest, with equal
    weights when several images have this distance up to ``tol``.

    The element (n,m) of the class of -R has the same distances, so H(k) is
    Hermitian at every k. The range of the search follows from the lattice, as
    in :func:`_wigner_seitz_cells`: the smallest distance is not above
    the largest one inside the supercell box, ``rho``, so the coordinate of
    R + c_n - c_m along a_i is at most ``rho*|b_i|``."""
    mp = np.asarray(mp_grid, dtype=np.int64)[:dim]
    lattice = np.asarray(real_lattice, dtype=np.float64)[:dim]
    dual = np.linalg.pinv(lattice).T # a_i.b_j = delta_ij, in the periodic directions
    offsets = np.asarray(centres) @ dual.T # periodic coordinates of the centres
    offsets = offsets[None, :, :] - offsets[:, None, :] # (m,n,dim)
    corners = np.array(list(itertools.product([-0.5, 0.5], repeat=dim))) * mp
    rho = np.max(np.linalg.norm(corners @ lattice, axis=1))
    reach = (rho * np.linalg.norm(dual, axis=1) + np.max(np.abs(offsets), axis=(0, 1))) / mp
    reach = np.ceil(reach).astype(int) + 1
    shifts = np.array(list(itertools.product(*[range(-t, t + 1) for t in reach]))) * mp
    cells = np.zeros((int(np.prod(mp)), 3), dtype=np.int64)
    cells[:, :dim] = list(itertools.product(*[range(n) for n in mp])) # one of every class
    hopping = {}
    for cell, m in zip(cells, _fourier_coefficients(M_k_mesh, kpt_latt, cells)):
        images = cell[:dim] + shifts
        distance = np.linalg.norm((images[:, None, None, :] + offsets) @ lattice, axis=3)
        closest = distance < np.min(distance, axis=0) + tol
        weight = closest / np.sum(closest, axis=0)
        for i in np.nonzero(np.any(closest, axis=(1, 2)))[0]:
            R = tuple(int(x) for x in images[i]) + (0,) * (3 - dim)
            hopping[R] = weight[i] * m
    return hopping


def _mesh_to_wannier_functions(W_k_mesh, kpt_latt, mp_grid):
    """Real-space Wannier function coefficients ``{R: (num_orbitals,
    num_wann) ndarray}`` from the Bloch-gauge ones ``W_k_mesh`` (see
    :func:`_wannierize_one_group`), with ``c_R[o,n]`` the amplitude of
    Wannier function n, translated to cell R, on orbital o.

    The sign is the opposite of :func:`_mesh_to_real_space`'s: W_k_mesh is
    a Bloch expansion coefficient substituted directly into pyqula's
    convention |k,o> = (1/sqrt(N)) sum_R exp(+i*2*pi*k.R) |R,o>, not a
    Fourier-series coefficient like a hopping matrix, so
    c_R = (1/N) sum_k W_k_mesh(k) exp(+i*2*pi*k.R) (every
    examples/wannier/*/main.py plotting script assumes
    wannier_functions[R][o,n] sits at h.geometry.r[o] + R*a1).

    The cells are not the weighted Wigner-Seitz ones of the hoppings: a
    Wannier function is a function on the lattice, so every class of cells
    equivalent modulo the supercell has to appear exactly once. Splitting
    a boundary amplitude a among ndegen images would still reproduce
    W_k_mesh on the mesh, but with a total weight |a|^2/ndegen rather than
    |a|^2, and the function would no longer be normalized. The cells are
    the box of ``nk`` cells along each periodic direction around the home
    cell, from -(nk-1)//2 to nk//2."""
    axis_ranges = [-np.fft.fftfreq(int(n)) * int(n) for n in mp_grid]
    cells = np.array(list(itertools.product(*axis_ranges)), dtype=np.float64)
    coefficients = _fourier_coefficients(W_k_mesh, kpt_latt, -cells)
    return {tuple(int(round(x)) for x in cells[idx]): coefficients[idx]
            for idx in range(len(cells))}


def _drop_negligible_cells(R_to_matrix, cutoff):
    """Keep only cells whose matrix has an element above ``cutoff``
    (always keeping the home cell (0,0,0)) -- used to truncate both the
    real-space hoppings and the real-space Wannier function coefficients
    to their numerically significant range."""
    return {R: M for R, M in R_to_matrix.items()
            if R == (0, 0, 0) or np.max(np.abs(M)) > cutoff}


def _default_hopping_cutoff(H_k_mesh, rel_cutoff=1e-6):
    """Size below which a hopping of the Wannier Hamiltonian is negligible:
    ``rel_cutoff`` times the width of its widest band on the mesh, and at most
    ``rel_cutoff`` in the unit of energy of the Hamiltonian. The gaps between the
    bands do not count, since they can be much larger than the hoppings. The
    size is never below the roundoff of the energies, for bands without
    dispersion."""
    energies = np.linalg.eigvalsh(np.moveaxis(H_k_mesh, 2, 0))
    width = np.max(np.ptp(energies, axis=0))
    return max(rel_cutoff * min(1.0, width), 1e-12 * np.max(np.abs(energies)))


def _hopping_from_bloch(H_k_mesh, kpt_latt, mp_grid, real_lattice, dim, cutoff, centres=None):
    """Inverse-Fourier-transform a (num_wann,num_wann,num_kpts) Bloch
    Hamiltonian sampled on a Monkhorst-Pack mesh into real-space hopping
    matrices -- so plugging the result into
    set_multihopping()/get_hk_gen() exactly reproduces H_k_mesh at every
    mesh k-point, and gives a Hermitian trigonometric interpolation
    elsewhere (see :func:`_mesh_to_real_space`)."""
    return _drop_negligible_cells(
        _mesh_to_real_space(H_k_mesh, kpt_latt, mp_grid, real_lattice, dim, centres), cutoff)


def _offmesh_validation_kfracs(mp_grid):
    """Midpoint mesh -- every wannierization mesh point offset by half a
    grid step, in every periodic direction -- exactly where trigonometric
    interpolation error from a poorly-converged CG gauge is largest.
    Used by :func:`_offmesh_reproduction_error` to pick between the joint
    and split-cluster candidates in ``get_wannier_hamiltonian`` on actual
    reconstruction accuracy, since the wannier90 spread functional (a
    real, gauge-dependent number) is not always a reliable stand-in for
    interpolation smoothness -- confirmed empirically: a joint-vs-split
    comparison based on total spread alone picked a candidate with worse
    off-mesh accuracy in at least one tested case."""
    n1, n2, n3 = (int(n) for n in mp_grid)
    pts = [[(i + 0.5) / n1, (j + 0.5) / n2, (k + 0.5) / n3]
           for i in range(n1) for j in range(n2) for k in range(n3)]
    return np.array(pts, dtype=np.float64).T


def _offmesh_reproduction_error(H_k_mesh, kpt_latt, mp_grid, real_lattice, dim,
                                 hamiltonian_k, band_indices, val_kfracs, cutoff,
                                 centres=None):
    """Max eigenvalue deviation, at the :func:`_offmesh_validation_kfracs`
    points, between ``hamiltonian_k``'s true selected-band spectrum and
    the Fourier-interpolated reconstruction from ``H_k_mesh`` -- the
    direct accuracy measure used to choose between Wannierization
    candidates (see ``_offmesh_validation_kfracs``). The reconstruction is
    the same one :func:`get_wannier_hamiltonian` returns
    (:func:`_hopping_from_bloch`), Hermitian at these points, so
    ``eigvalsh`` sees the whole matrix rather than its lower triangle."""
    hopping = _hopping_from_bloch(H_k_mesh, kpt_latt, mp_grid, real_lattice, dim,
                                  cutoff=cutoff, centres=centres)
    cells = np.array(list(hopping.keys()), dtype=np.float64)
    ms = np.array(list(hopping.values()))
    bands = sorted(band_indices)
    maxerr = 0.0
    for start in range(0, val_kfracs.shape[1], 500): # blocks, to bound the memory
        ks = val_kfracs[:, start:start+500].T
        phases = np.exp(2j * np.pi * (ks @ cells.T))
        e_w = np.linalg.eigvalsh(np.tensordot(phases, ms, axes=1))
        e_full = np.array([np.linalg.eigvalsh(hamiltonian_k(k))[bands] for k in ks])
        maxerr = max(maxerr, float(np.max(np.abs(e_full - e_w))))
    return maxerr


def _checked_interpolation_error(H_k_mesh, kpt_latt, mp_grid, real_lattice, dim,
                                 hamiltonian_k, band_indices, cutoff,
                                 rel_tol=0.1, centres=None):
    """The largest error of the bands at the midpoints of the mesh, with a
    warning when it is above rel_tol of the width of the widest band. The
    energies on the mesh are exact for any gauge, so a mesh too coarse for
    wide Wannier functions does not show there"""
    kfracs = _offmesh_validation_kfracs(mp_grid)
    error = _offmesh_reproduction_error(H_k_mesh, kpt_latt, mp_grid, real_lattice,
                                        dim, hamiltonian_k, band_indices,
                                        kfracs, cutoff, centres)
    energies = np.linalg.eigvalsh(np.moveaxis(H_k_mesh, 2, 0))
    # not the range of all the bands, which contains the gaps between them
    width = np.max(np.ptp(energies, axis=0))
    # a flat band has no width, and there the error is rounding
    if error > max(rel_tol*width, 10.*cutoff, 1e-8*np.max(np.abs(energies))):
        warnings.warn("the bands of the Wannier Hamiltonian are off by up to "
            "%.3g between the points of the mesh, and the widest band has a "
            "width of %.3g. The Wannier functions are too wide for this mesh: "
            "raise nk or num_iter, or give other trial_vectors"%(error, width))
    return error


def _split_gapped_clusters(hamiltonian_k, kpt_latt, band_indices, rel_tol=0.1,
                           num_orbitals_nambu=None):
    """Partition ``band_indices`` (sorted) into maximal runs that stay
    gapped from each other across the *whole* wannierization mesh: split
    right after index i if ``min_k(eig[i+1](k) - eig[i](k))`` exceeds
    ``rel_tol`` times the total energy span covered by ``band_indices``.

    Why this matters even though it doesn't change what's mathematically
    achievable: a composite group of ``J`` isolated bands in 1D is
    *always* exactly as localizable as the direct sum of its gapped
    pieces (any complex vector bundle over a circle is trivial, so no
    topological obstruction ever blocks this) -- but wannierpy's
    unconstrained, single-shot CG spread minimization has no way to
    "know" a joint selection decomposes like this, and can get stuck far
    from that readily-achievable solution when asked to solve the joint
    problem directly (empirically: a couple of pathologically large
    Wannier spreads and wildly-oscillating off-mesh interpolation,
    confirmed to persist across thousands of extra CG iterations,
    preconditioning, and multiple random trial-vector seeds -- verified
    fixed by Wannierizing each gapped piece independently and recombining
    block-diagonally, see :func:`get_wannier_hamiltonian`'s
    ``auto_split_clusters``). In 2D/3D this in-1D-always-true triviality
    argument doesn't hold (a gapped group's topological invariant is
    additive over any smooth splitting, so a jointly-trivial selection
    can split into individually-obstructed pieces) -- see
    ``auto_split_clusters``'s docstring for why it defaults to off.

    For a Nambu Hamiltonian, ``num_orbitals_nambu`` is its number of bands
    N, and the partner of band n is band N-1-n. The bands above zero energy
    are split, and each cluster takes the partners of its bands, so that
    every cluster is closed under the electron-hole pairing."""
    if num_orbitals_nambu is not None:
        upper = [n for n in band_indices if n >= num_orbitals_nambu // 2]
        clusters = _split_gapped_clusters(hamiltonian_k, kpt_latt, upper, rel_tol=rel_tol)
        return [[num_orbitals_nambu - 1 - n for n in reversed(c)] + c for c in clusters]
    bi = sorted(band_indices)
    num_kpts = kpt_latt.shape[1]
    eig = np.empty((len(bi), num_kpts))
    for k in range(num_kpts):
        w = np.linalg.eigvalsh(hamiltonian_k(kpt_latt[:, k]))
        eig[:, k] = w[bi]
    span = np.max(eig) - np.min(eig)
    clusters = [[bi[0]]]
    if span > 0:
        for i in range(1, len(bi)):
            min_gap = np.min(eig[i, :] - eig[i - 1, :])
            if min_gap > rel_tol * span:
                clusters.append([])
            clusters[-1].append(bi[i])
    else:
        clusters[0] = bi
    return clusters


def _particle_hole_pairs(trial_vectors, particle_hole_operator):
    """The columns of ``trial_vectors`` as electron-hole pairs, an array
    (num_pairs,2) of column indices with the second column of each row the
    conjugate ``C conj(t)`` of the first one up to a phase."""
    p = _trial_particle_hole_operator(trial_vectors, particle_hole_operator)
    columns = np.arange(trial_vectors.shape[1])
    if p is not None:
        partner = np.argmax(np.abs(p), axis=0)
        if np.allclose(np.abs(p[partner, columns]), 1.0) and np.all(partner != columns):
            return np.array([[i, partner[i]] for i in columns if i < partner[i]])
    raise ValueError(
        "get_wannier_hamiltonian: auto_split_clusters=True shares the trial_vectors of a "
        "Nambu/BdG Hamiltonian between the band clusters in electron-hole pairs, so each "
        "vector needs its electron-hole partner, up to a phase, as another column")


def _share_trial_vectors(trial_vectors, clusters, hamiltonian_k, kpt_latt,
                         particle_hole_operator=None):
    """One array of trial vectors per band cluster, taken from the columns
    of ``trial_vectors``: each cluster gets as many columns as it has bands,
    and the assignment is the one with the largest total weight of the
    columns in the bands of their own cluster, averaged over the mesh.

    With ``particle_hole_operator`` (a Nambu Hamiltonian) the columns are
    assigned in electron-hole pairs (:func:`_particle_hole_pairs`). Every
    cluster holds the bands at E and their partners at -E, so the two columns
    of a pair have the same weight in it, and the trial vectors of each
    cluster close under the conjugation."""
    if particle_hole_operator is None:
        groups = np.arange(trial_vectors.shape[1])[:, None] # every column alone
    else:
        groups = _particle_hole_pairs(trial_vectors, particle_hole_operator)
    weight = np.zeros((len(clusters), trial_vectors.shape[1]))
    for k in kpt_latt.T:
        v = np.linalg.eigh(hamiltonian_k(k))[1]
        overlap = np.abs(v.conj().T @ trial_vectors) ** 2
        weight += np.array([np.sum(overlap[c], axis=0) for c in clusters])
    weight = np.sum(weight[:, groups], axis=2) # (clusters,groups)
    owner = np.repeat(np.arange(len(clusters)), [len(c) // groups.shape[1] for c in clusters])
    rows, columns = linear_sum_assignment(weight[owner], maximize=True)
    return [trial_vectors[:, np.sort(groups[columns[owner[rows] == i]], axis=None)]
            for i in range(len(clusters))]


def _drop_padded_self_neighbours(setup_result, num_periodic):
    """Set to zero, in place, the weight of the b-vectors that run along
    the padded non-periodic directions of a 1D or 2D Hamiltonian.

    ``_real_lattice`` pads those directions with vectors of length 100,
    so the shell search of ``kmesh_get`` picks their tiny reciprocal
    vectors first, with weight 1/(2|2*pi/100|^2) ~ 127 each. With a
    single k-point along the padding they connect every k-point to itself
    (k+b = k+G, G along the padding), and since ``_build_overlaps`` masks
    G to the periodic directions their M(k,b) is the identity. They add
    nothing to Omega, to its gradient or to the centres, but they do
    enter the Z matrix of the disentanglement as wb times the projector
    on the current subspace, and the step of the conjugate gradient
    through wbtot, which damped every update by wbtot/wbtot_periodic
    (about 36 for a two-site chain at nk=12), so the disentanglement
    needed thousands of iterations and its result depended on the
    arbitrary padding length. A b-vector is dropped
    only if it is a self-neighbour at every k-point, has no component of
    G along a periodic direction (so its M is exactly the identity) and
    has one along a padded direction, so that a genuine b-vector along a
    periodic direction sampled by a single k-point (``nk=[12,1]``) keeps
    its weight."""
    if num_periodic >= 3:
        return
    nnlist, nncell = setup_result.nnlist, setup_result.nncell
    num_kpts = nnlist.shape[0]
    self_neighbour = np.all(nnlist - 1 == np.arange(num_kpts)[:, None], axis=0)
    no_periodic_G = np.all(nncell[:num_periodic] == 0, axis=(0, 1))
    padded_G = np.any(nncell[num_periodic:] != 0, axis=(0, 1))
    drop = self_neighbour & no_periodic_G & padded_G
    if not np.any(drop):
        return
    kmesh = setup_result._engine_state["_kmesh"]
    wb = np.array(kmesh.wb, dtype=np.float64)
    wb[drop] = 0.0
    kmesh.wb = wb


def _require_spread_with_minimum(setup_result, mp_grid, num_periodic, real_lattice):
    """Refuse a mesh on which the spread has no minimum.

    The spread is a sum over the b-vectors of w_b times a positive number, so
    it is bounded when no weight w_b is negative. With a negative one, the
    finite differences replace R^2, the cost of the weight that a Wannier
    function has at a lattice vector R, by K(R) = 2 sum_b w_b (1-cos(b.R)). A
    small phase eps*cos(k.R) of the Bloch states changes the spread by
    eps^2 K(R)/2, so there is a minimum only if K(R)>0 for every R of the
    supercell of the mesh except R=0. This holds for the small negative
    weights of a uniform mesh of a triclinic cell, and fails when the k-points
    are much closer along one direction than along another one."""
    kmesh = setup_result._engine_state["_kmesh"]
    wb, b = np.asarray(kmesh.wb), np.asarray(kmesh.bk)[:, :, 0]
    if np.min(wb) > -1e-6 * np.max(np.abs(wb)): # up to roundoff
        return
    cells = np.indices(mp_grid).reshape(3, -1)[:, 1:] # without R=0
    cost = 2 * (1 - np.cos(cells.T @ real_lattice @ b)) @ wb
    if np.any(cost < 1e-10 * np.sum(np.abs(wb))):
        nk = [int(n) for n in mp_grid[:num_periodic]]
        raise ValueError(
            f"get_wannier_hamiltonian: the spread has no minimum on the k-mesh nk={nk}, "
            "since its finite differences have negative weights; it requires a mesh with "
            "a similar spacing of the k-points along every periodic direction")


def _centres_with_padded_components(h, wann_centres, W_k_mesh, real_lattice):
    """(num_wann,3) Cartesian Wannier centres, with the components along
    the padded non-periodic directions of a 1D or 2D Hamiltonian taken
    from the Wannier functions themselves.

    The engine's centres come from the b-vector formula
    r_n = -(1/N) sum_kb w_b b Im ln M_nn(k,b), and along a padded
    direction the only b-vectors connect each k-point to itself with
    M(k,b) the identity (see :func:`_drop_padded_self_neighbours`), so
    that component is always zero, whatever the geometry. Along such a
    direction the position is not periodic and the centre is just the
    expectation value of the position, sum_R sum_o |c_R[o,n]|^2 r_o,
    since a lattice translation R does not move it. By Parseval, with
    the Wannier functions on the full box of cells of
    :func:`_mesh_to_wannier_functions`, sum_R |c_R[o,n]|^2 is the mesh
    average of |W_k_mesh[o,n,k]|^2, so no Fourier transform is needed.
    The orbital positions are the Cartesian ``h.geometry.r``, repeated
    per spin or Nambu row like :func:`_orbital_positions_frac`, and the
    padded unit vectors are the rows of ``real_lattice`` beyond
    ``h.dimensionality``, which ``_real_lattice`` makes orthogonal to the
    periodic ones."""
    dim = h.dimensionality
    wann_centres = np.array(wann_centres, dtype=np.float64)
    if dim >= 3:
        return wann_centres
    padded = np.array(real_lattice[dim:], dtype=np.float64)
    padded /= np.linalg.norm(padded, axis=1)[:, None]
    num_orbitals = W_k_mesh.shape[0]
    r_sites = np.array(h.geometry.r, dtype=np.float64)
    r_orbitals = np.repeat(r_sites, num_orbitals // r_sites.shape[0], axis=0)
    weight = np.mean(np.abs(W_k_mesh) ** 2, axis=2) # (num_orbitals,num_wann)
    weight /= np.sum(weight, axis=0)[None, :]
    centroid = weight.T @ r_orbitals # (num_wann,3)
    in_plane = wann_centres - (wann_centres @ padded.T) @ padded
    return in_plane + (centroid @ padded.T) @ padded


def _spread_mesh(kmesh, M_matrix):
    """The b-vectors ``kmesh`` of the engine and the overlaps of the bands in the
    shape that ``symmetricgauge`` takes"""
    weights = np.asarray(kmesh.wb)
    used = weights != 0. # not the directions without periodicity
    return SimpleNamespace(
        weights=weights[used], b=np.asarray(kmesh.bk)[:, used, 0].T,
        neighbours=(np.asarray(kmesh.nnlist) - 1)[:, used].T,
        overlaps=np.moveaxis(M_matrix, (2, 3), (0, 1))[used])


def _wannierize_one_group(seedname, mp_grid, kpt_latt, real_lattice,
        atom_symbols, atoms_cart, num_orbitals, num_periodic, hamiltonian_k,
        orbital_positions_frac, band_indices, trial_vectors, keywords,
        particle_hole_operator=None):
    """Run one full setup/overlaps/CG-run/reconstruction cycle for a
    single band group -- the inner loop body shared by the single-group
    and auto-split-into-clusters paths of :func:`get_wannier_hamiltonian`.

    The engine starts from the trial vectors and from the gauge of
    :func:`_localized_start`, the smallest spread of several fixed starts around
    them. This gauge itself is the last candidate, since the conjugate gradient of the engine can
    end above its start. The smallest spread is kept, and among equal ones the first. Only the
    trial vectors are used to disentangle, with ``slwf_num`` (the engine then minimizes
    the spread of some of the functions only), and with ``num_iter=0``, which asks
    for the starting functions.

    With ``particle_hole_operator`` (a Nambu Hamiltonian) ``trial_vectors``
    can be None, for the pairs of :func:`_default_nambu_trial_vectors`, and
    the gauge has to end electron-hole covariant, and only such candidates count. When
    the engine leaves the covariant gauges from the trial vectors, two minimizations with
    the projected gradient follow, one from the closest covariant gauge and one from the
    trial vectors. The gauge of :func:`_localized_start` is covariant, and the engine keeps it
    with the projected gradient. Trial vectors that do not close under the conjugation go
    only to the plain engine, and the caller refuses a result that is not
    covariant."""
    setup_result = wannierpy.setup(
        seedname, mp_grid, kpt_latt, real_lattice, num_orbitals,
        atom_symbols, atoms_cart, win_keywords=keywords, backend="python",
    )
    _drop_padded_self_neighbours(setup_result, num_periodic)
    _require_spread_with_minimum(setup_result, mp_grid, num_periodic, real_lattice)
    M_matrix, eigenvalues, C_bare, H_bands = _build_overlaps(
        hamiltonian_k, num_orbitals, kpt_latt, setup_result.nnlist,
        setup_result.nncell, num_periodic, orbital_positions_frac, band_indices,
    )
    # The spread takes Im ln M_nn(k,b), about -b.r_n for a function centred at
    # r_n, on the branch between -pi and pi, so r_n has to be close to the
    # origin compared with the size of the nk supercell. With the guiding centres
    # of the engine the phase of each function is measured from a point of its
    # own instead, and minimize() puts it where the function starts
    kmesh = setup_result._engine_state["_kmesh"]
    periodic = np.arange(3) < num_periodic # M_nn has no phase along the padding
    positions = (orbital_positions_frac * periodic) @ real_lattice
    if particle_hole_operator is not None:
        _check_closed_under_particle_hole(C_bare, kpt_latt, particle_hole_operator)
    # Projections <psi_mk|o> on the orbitals o of the home cell. The amplitude
    # of psi_mk on orbital o of that cell is the bare coefficient C_bare[o,m] of
    # pyqula's convention. The position-regauged one is the coefficient of the
    # periodic part u_mk, and with it each projection would carry an extra
    # exp(i 2*pi k.tau_o), which jumps at the zone boundary.
    projections = np.swapaxes(C_bare.conj(), 0, 1) # (num_bands,num_orbitals,num_kpts)
    if trial_vectors is None:
        trial_vectors = _default_nambu_trial_vectors(
            projections, M_matrix, kmesh, positions, particle_hole_operator)

    def band_gauge(result):
        """V(k), from the selected bands to the Wannier functions"""
        if result.U_matrix.shape[0] == len(band_indices):
            return result.U_matrix
        return _disentangled_gauge(result.U_matrix, result.U_matrix_opt, result.lwindow)

    params = setup_result._engine_state["_params"] # the keywords as the engine reads them

    def minimize(A_matrix, centres, project_gradient=None):
        """Result of the engine, Wannier gauge W(k) and warnings of one run.
        ``centres`` (3,num_wann) are the Cartesian guiding centres"""
        # the engine takes them from the sites of its projections
        setup_result._engine_state["projections"] = [
            SimpleNamespace(site_frac=site) for site in np.linalg.solve(real_lattice.T, centres).T]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = wannierpy.run(
                seedname, setup_result, mp_grid, kpt_latt, real_lattice,
                atom_symbols, atoms_cart, M_matrix, A_matrix, eigenvalues, backend="python",
                project_gradient=project_gradient,
            )
        # W(k) = C_bare(k) @ V(k): rotate the *bare* (un-regauged, see
        # _build_overlaps) selected-band states into the smooth Wannier
        # gauge -- the real-space Fourier transform of this (done by the
        # caller, alongside H_k_mesh's) gives the actual Wannier function
        # coefficients in pyqula's own orbital basis. H_bands(k) is
        # hamiltonian_k(k) in the basis C_bare(k), so
        # W(k)^dagger @ hamiltonian_k(k) @ W(k) == H_k_mesh(k) exactly at
        # every mesh k-point -- i.e. Fourier-transforming both sides gives
        # <w_n,0| h |w_n',R> == hopping[R][n,n'] for the Hamiltonian
        # get_wannier_hamiltonian returns.
        gauge = np.einsum("omk,mnk->onk", C_bare, band_gauge(result))
        return result, gauge, caught

    def is_covariant(run):
        return particle_hole_operator is None or _particle_hole_variation(
            _induced_particle_hole_operators(run[1], kpt_latt, particle_hole_operator)
        ) <= _COVARIANCE_ATOL

    p_trial = None # also when the trial vectors do not close under the conjugation
    if particle_hole_operator is not None:
        p_trial = _trial_particle_hole_operator(trial_vectors, particle_hole_operator)
    trial_centres = positions.T @ (np.abs(trial_vectors) ** 2
                                   / np.sum(np.abs(trial_vectors) ** 2, axis=0))
    A_matrix = np.einsum("mok,on->mnk", projections, trial_vectors)
    runs = [minimize(A_matrix, trial_centres)]
    if p_trial is not None and not is_covariant(runs[0]):
        gauge, p = _closest_covariant_gauge(runs[0][1], kpt_latt, particle_hole_operator)
        runs += [minimize(np.einsum("mok,onk->mnk", projections, gauge), runs[0][0].wann_centres,
                          _particle_hole_gradient_projector(p, kpt_latt)),
                 minimize(A_matrix, trial_centres,
                          _particle_hole_gradient_projector(p_trial, kpt_latt))]
    if (params.num_iter > 0 and not params.selective_loc
            and trial_vectors.shape[1] == len(band_indices)
            and (particle_hole_operator is None or p_trial is not None)):
        U, centres, p = _localized_start(
            _spread_mesh(kmesh, M_matrix), np.moveaxis(C_bare, 2, 0), kpt_latt, positions,
            trial_vectors, params.num_iter, params.conv_tol, params.conv_window,
            particle_hole_operator)
        start = (np.moveaxis(U, 0, 2), centres.T,
                 None if p is None else _particle_hole_gradient_projector(p, kpt_latt))
        runs.append(minimize(*start))
        # the start itself, since the engine can end above it. Whether it is converged is
        # what the engine says from there
        num_iter, params.num_iter = params.num_iter, 0
        runs.append(minimize(*start)[:2] + (runs[-1][2],))
        params.num_iter = num_iter
    # without a covariant one the first result stays, and the caller refuses it
    runs = [run for run in runs if is_covariant(run)] or runs[:1]
    smallest = min(run[0].spread_total for run in runs)
    run_result, W_k_mesh, caught = next(
        run for run in runs
        if run[0].spread_total <= smallest + _SAME_SPREAD * abs(smallest) + 1e-12)
    for w in caught:
        warnings.warn(w.message)
    H_k_mesh = _bloch_hamiltonian_from_gauge(band_gauge(run_result), H_bands)
    return setup_result, run_result, H_k_mesh, W_k_mesh


def _wannierize_with_symmetric_steps(h, mp_grid, kpt_latt, real_lattice, hamiltonian_k,
        orbital_positions_frac, band_indices, num_wann, group, trial_vectors, target_centres,
        dis_window, functional, num_iter, conv_tol, conv_window, num_starts, seedname):
    """The Wannier functions of the band range that minimize ``functional``
    and go into each other under the operations of ``group`` (only the identity
    for functions without symmetry), with the minimizer of ``symmetricgauge``.

    Returns ``(setup_result, run_result, H_k_mesh, W_k_mesh, target)``, the first
    four as :func:`_wannierize_one_group`. ``run_result`` holds
    ``wann_centres`` (3,num_wann), ``wann_spreads``, ``spread_total``,
    ``quartic_spread``, ``symmetry_error``, ``smallest_overlap``,
    ``iterations`` and ``converged``.

    The minimization starts from the projections of the bands on the trial
    functions. Where they are singular at some k-point, ``num_starts`` random
    completions with fixed seeds are tried, and the lowest functional is kept
    among the ones where every diagonal overlap is above
    ``symmetricgauge.SMALL_OVERLAP``."""
    dim = h.dimensionality
    num_orbitals = len(orbital_positions_frac)
    if target_centres is None:
        target, vectors = symmetricgauge.target_from_vectors(group, h.geometry, trial_vectors)
    else:
        target = symmetricgauge.target_from_centres(group, h.geometry, target_centres, h.has_spin)
        vectors = None

    def windows(energies):
        """Masks of the states in the outer window and in the frozen one"""
        low, high, frozen_low, frozen_high = (
            dis_window[k] for k in ("dis_win_min", "dis_win_max", "dis_froz_min", "dis_froz_max"))
        inside = np.ones(energies.shape, dtype=bool)
        if low is not None: inside &= energies >= low
        if high is not None: inside &= energies <= high
        frozen = np.zeros(energies.shape, dtype=bool)
        if frozen_high is not None: frozen = inside & (energies <= frozen_high)
        if frozen_low is not None: frozen &= energies >= frozen_low
        return inside, frozen

    setup_result = wannierpy.setup(
        seedname, mp_grid, kpt_latt, real_lattice, num_orbitals, ["X"] * num_orbitals,
        orbital_positions_frac @ real_lattice, backend="python",
        win_keywords={"num_wann": num_wann, "search_shells": 5000})
    _drop_padded_self_neighbours(setup_result, dim)
    _require_spread_with_minimum(setup_result, mp_grid, dim, real_lattice)
    kmesh = setup_result._engine_state["_kmesh"]
    weights = np.asarray(kmesh.wb)
    if functional == "quartic" and np.min(weights) < -1e-6 * np.max(np.abs(weights)):
        raise ValueError(
            'get_wannier_hamiltonian: functional="quartic" requires a k-mesh whose finite '
            "differences have positive weights, since the quartic spread is not bounded by "
            f"zero otherwise, and nk={[int(n) for n in mp_grid[:dim]]} gives a negative one on "
            "this lattice; use a mesh with a similar spacing along every periodic direction")
    M_matrix, eigenvalues, C_bare, H_bands = _build_overlaps(
        hamiltonian_k, num_orbitals, kpt_latt, setup_result.nnlist, setup_result.nncell,
        dim, orbital_positions_frac, band_indices)
    mesh = _spread_mesh(kmesh, M_matrix)
    kpts, energies, states = kpt_latt.T, eigenvalues.T, np.moveaxis(C_bare, 2, 0)

    inside, frozen = windows(energies)
    for mask, wrong, message in (
            (inside, np.sum(inside, axis=1) < num_wann, "fewer states in the outer window"),
            (frozen, np.sum(frozen, axis=1) > num_wann, "more states in the frozen window")):
        if np.any(wrong):
            k = int(np.argmax(wrong))
            raise ValueError(
                f"get_wannier_hamiltonian: {message} than Wannier functions at "
                f"k={kpts[k].tolist()}, {int(np.sum(mask[k]))} states for num_wann={num_wann}")
    images = [_symmetry_target_index(compiled, kpt_latt) for compiled in group]
    action = symmetricgauge.SymmetryAction(target, kpts, images, states)
    action.require_closed(energies, inside, frozen)
    symmetricgauge.check_feasibility(target, kpts, dim, hamiltonian_k, band_indices, windows)

    projections = np.swapaxes(states.conj(), 1, 2) # on the orbitals of the home cell
    if vectors is None:
        trial = symmetricgauge.orbitals_at_centres(h.geometry, target.centres, h.has_spin, kpts)
    else:
        trial = vectors
    trial = projections @ trial
    def random_projections(seed):
        """Of random functions around the centres, smooth in k, for an even
        seed, and random at each k for an odd one, which reach other minima"""
        rng = np.random.default_rng(seed)
        if seed % 2 == 1:
            return rng.normal(size=trial.shape) + 1j * rng.normal(size=trial.shape)
        return projections @ symmetricgauge.orbitals_at_centres(
            h.geometry, target.centres, h.has_spin, kpts, rng=rng)
    starts = [symmetricgauge.covariant_start(action, trial, inside, frozen)]
    if starts[0][1] < symmetricgauge.SINGULAR_START:
        starts = [symmetricgauge.covariant_start(action, trial, inside, frozen,
                                                 random_projections(seed))
                  for seed in range(num_starts)]
    free = inside & ~frozen if num_wann < len(band_indices) else None
    runs = []
    for U, _ in starts:
        error = np.max(np.abs(action.average_gauge(U) - U))
        if error > 1e-6:
            raise ValueError(
                "get_wannier_hamiltonian: the projections of the bands on the trial functions "
                f"are too close to singular to start with exact symmetries (error {error:.2g}); "
                "give other trial_vectors= or target_centres=")
        for name in dict.fromkeys(("spread", functional)): # the quartic one from the spread
            U, value, info = symmetricgauge.minimize(
                mesh, U, action, target.centres, name, free=free, num_iter=num_iter,
                conv_tol=conv_tol, conv_window=conv_window)
        runs.append((value, U, info))
    reliable = [r for r in runs if r[2].smallest_overlap > symmetricgauge.SMALL_OVERLAP]
    value, U, info = min(reliable or runs, key=lambda run: run[0])
    if not reliable or info.largest_phase > symmetricgauge.LARGE_PHASE:
        warnings.warn(
            "get_wannier_hamiltonian: the overlaps <w(k)|w(k+b)> of the Wannier functions have a "
            f"smallest modulus of {info.smallest_overlap:.2g} and a phase of up to "
            f"{info.largest_phase / np.pi:.2f} pi around their centres, so their spread is not "
            "reliable on this k-mesh: raise nk")
    if not info.converged:
        warnings.warn(
            f"get_wannier_hamiltonian: the minimization of the {functional} functional did not "
            f"converge, it stopped after {info.iterations} iterations")
    H = np.swapaxes(U.conj(), 1, 2) @ np.moveaxis(H_bands, 2, 0) @ U
    H = action.average_functions((H + np.swapaxes(H.conj(), 1, 2)) / 2) # removes the rounding
    run_result = SimpleNamespace(
        wann_centres=info.centres.T, wann_spreads=info.spreads,
        spread_total=float(np.sum(info.spreads)), quartic_spread=float(info.quartic),
        symmetry_error=float(action.error(U)), smallest_overlap=float(info.smallest_overlap),
        iterations=info.iterations, converged=info.converged)
    return (setup_result, run_result, np.moveaxis(H, 0, 2), np.moveaxis(states @ U, 0, 2), target)


def get_wannier_hamiltonian(h, bands=None, nk=12,
        trial_vectors=None, num_iter=None, conv_tol=1e-10, conv_window=3,
        cutoff=None, seedname="pyqula_wannier", win_keywords=None,
        auto_split_clusters=False, cluster_rel_tol=0.1, symmetries=None,
        num_wann=None, dis_win_min=None, dis_win_max=None,
        dis_froz_min=None, dis_froz_max=None, dis_num_iter=200,
        symmetric_functions=False, target_centres=None, functional="spread",
        num_starts=5):
    """Wannierize a subset of ``h``'s bands and return a new pyqula
    Hamiltonian whose real-space hoppings reproduce that band subspace on
    the wannierization mesh (and interpolate smoothly elsewhere).

    By default the subspace is the fixed band range ``bands=[a,b]`` and
    the reproduction is exact. Passing a smaller ``num_wann`` instead
    disentangles ``num_wann`` optimally-connected states out of that
    range, and then only the states inside the frozen energy window are
    reproduced -- see ``num_wann``/``dis_froz_max`` below.

    Parameters
    ----------
    h : Hamiltonian
        Must be periodic (``h.dimensionality>=1``).
    bands : sequence of two int
        ``[a,b]``, the first and last band to Wannierize (0-indexed into
        ``eigh``'s ascending output, both ends inclusive) -- every band
        in between is Wannierized jointly as a single group
        (``band_indices = list(range(a,b+1))``, ``num_wann = b-a+1``
        unless ``num_wann`` is given explicitly, see below).
        For a Nambu/BdG Hamiltonian (``h.has_eh=True``) this range must be
        closed under the electron-hole pairing ``n -> num_orbitals-1-n``,
        i.e. centred on the gap (``a+b == num_orbitals-1``) -- otherwise a
        ``ValueError`` is raised.
    nk : int or sequence of int, optional
        k-points per periodic direction for the Monkhorst-Pack
        wannierization mesh (default 12). A sequence must have
        ``h.dimensionality`` entries. A mesh much denser along one
        direction than along another one can be refused with a
        ``ValueError``, see :func:`_require_spread_with_minimum`.
    trial_vectors : (num_orbitals, num_wann) complex ndarray, optional
        Fixed (k-independent) trial projection matrix seeding the CG
        minimization. Default: ``num_wann`` of ``h``'s own orbitals, the
        ones where the selected bands live, picked deterministically by the
        column selection of the SCDM method (see
        :func:`_default_trial_vectors`), so that repeated calls return the
        same result. When
        disentangling (``num_wann`` below the selected range) the orbitals
        are picked
        from the frozen-window states instead (see
        :func:`_default_disentanglement_trial_vectors`), and for a Nambu/BdG
        Hamiltonian they are picked in electron-hole pairs (see
        :func:`_default_nambu_trial_vectors`). Vectors given by hand have to
        contain the electron-hole partner of each one in that case.
        Without disentanglement the minimization also starts from
        ``_NUM_RANDOM_STARTS`` mixtures of these vectors with random ones,
        with fixed seeds, since the trial vectors alone can lead to a saddle
        point (see :func:`_localized_start`). The smallest spread that was
        reached is kept, never a larger one than from the trial vectors
        alone. This costs about 2 to 4 times the minimization from the trial
        vectors alone, and up to 20 times (about a second) in a small model
        where that one stops after a few iterations.
        With ``slwf_num`` in ``win_keywords`` only the trial vectors are
        used. With ``num_iter=0`` the result is the one
        of the trial vectors, orthonormalized and without any minimization.
    num_iter, conv_tol, conv_window : optional
        Maximum number of iterations of each descent, and the relative
        change of the spread over ``conv_window`` iterations that counts as
        converged. They are Wannier90's parameters, and the minimizer of
        ``symmetric_functions=True`` and ``functional="quartic"`` reads them in
        the same way. ``num_iter=None`` is 200 for the first and 1000 for the
        second, since the quartic spread converges slowly.
    cutoff : float, optional
        Real-space hopping matrices with max element below this energy are
        dropped (except the intracell (0,0,0) term, always kept), and so are
        the cells where every amplitude of ``wannier_functions`` is below it.
        Default None: everything is kept with ``symmetric_functions=True``.
        Otherwise 1e-6 for the amplitudes, and for the hoppings 1e-6
        times the width of the widest band of the result, at most 1e-6
        (see :func:`_default_hopping_cutoff`), so that the bands are as
        accurate in any unit of energy. With 0 everything is kept.
    seedname : str, optional
        Passed to ``wannierpy.setup``/``run`` (only used for logging by
        the pure-Python backend).
    win_keywords : dict, optional
        Extra/overriding Wannier90 ``.win`` keywords. Refused with
        ``symmetric_functions=True`` and ``functional="quartic"``, which do not
        use that engine.
    auto_split_clusters : bool, optional
        Default False -- by default all of ``band_indices`` is always
        Wannierized as a single joint group, exactly as requested. If
        True and the selected bands decompose into two or more groups
        that stay gapped from each other across the whole wannierization
        mesh (see :func:`_split_gapped_clusters`), also try Wannierizing
        each group independently and recombining block-diagonally, as an
        alternative to the single joint CG run -- this works around a
        real weakness of the unconstrained single-shot spread
        minimization getting stuck in a bad local minimum (see
        ``_split_gapped_clusters``'s docstring), and the split
        alternative is only kept if it reproduces the selected spectrum
        more accurately off-mesh than the joint run (see
        ``_offmesh_reproduction_error``).

        This is **not safe for topologically nontrivial band groups**,
        and is why it defaults to off: a composite group's topological
        invariant (Chern number and the like) is additive over any
        smooth energy-gap splitting, so a *jointly trivial* selection can
        still split into pieces that are *individually* obstructed (no
        exponentially localized Wannier functions exist for them at
        all -- e.g. two energy-gapped sub-bands with opposite nonzero
        Chern number, canceling only when treated jointly). The
        off-mesh accuracy check above is an eigenvalue-reproduction
        test, not a topological one, and is not guaranteed to catch this
        (a genuine obstruction shows up reliably as Wannier spread
        diverging with mesh density -- see ``_split_gapped_clusters``'s
        PR discussion -- which is a much more expensive check than the
        sparse validation grid used here). Only turn this on for band
        groups you know decompose into topologically trivial pieces
        (guaranteed always true in 1D, not in 2D/3D).

        For a Nambu/BdG Hamiltonian each group holds the bands at E
        together with their electron-hole partners at -E. With
        ``trial_vectors=`` each group takes the vectors with the largest
        weight in its own bands (:func:`_share_trial_vectors`), in
        electron-hole pairs for a Nambu/BdG Hamiltonian. Not implemented
        with disentanglement (raises ``NotImplementedError``).
    cluster_rel_tol : float, optional
        Default 0.1. Split threshold for ``auto_split_clusters``: a gap
        between adjacent selected bands must exceed this fraction of the
        selected bands' total energy span, at every mesh k-point, to
        count as a cluster boundary.
    symmetries : None, "auto", or list of ``symmetrytk.pointgroup.SymmetryOperation``, optional
        Default None (no symmetry enforcement, current behaviour
        unchanged). ``"auto"`` detects ``h.geometry``'s point group
        (``symmetrytk.pointgroup.find_point_group``, a best-effort,
        dependency-free heuristic -- see its docstring for what it can
        and can't find) and keeps only the operations verified as actual
        symmetries of ``h`` (a Hamiltonian's symmetries are always a
        subset of its geometry's). A list enforces exactly those
        operations instead, after the same per-operation verification
        (raises ``ValueError`` if one doesn't verify -- construct it with
        ``symmetrytk.pointgroup.SymmetryOperation`` and pass a ``center``
        if the relevant rotation axis doesn't pass through the origin). The
        largest element of H(gk) - g H(k) g^-1 has to be below about 1e-6
        (``pointgroup.compile_symmetry``), so a mean-field Hamiltonian has
        to be converged to that accuracy.
        Either way the requested/detected operations are closed into a
        full group (``pointgroup.close_group``), and the selected bands
        are validated as a genuine union of symmetry-related multiplets
        under every element (raises ``ValueError`` otherwise, the same
        failure mode ``h.has_eh``'s enforcement has for electron-hole
        pairs -- see ``_point_group_wannier_operators``). Not implemented
        for ``h.has_eh`` Hamiltonians (raises ``NotImplementedError``).

        Note what this does and does not guarantee: for a genuine
        (unitary) point-group symmetry, unlike electron-hole's antiunitary
        one, the reconstructed Hamiltonian's spectral symmetry is already
        automatic once the validation above passes -- *any* CG gauge on a
        valid selection reproduces it exactly (see
        ``_enforce_point_group_symmetry``'s docstring for the algebra), so
        this option mainly acts as that validation gate plus numerical
        cleanup, not a correction. It does *not* make the *Wannier
        functions/centres themselves* (``wannier_functions``,
        ``wannier_centres``) symmetric: this is ``symmetric_functions=True``.
    symmetric_functions : bool, optional
        Default False. With True the Wannier functions themselves go into each
        other, exactly, under the group generated by ``symmetries=``, which
        is then required. The group can contain time reversal
        (``pointgroup.time_reversal_operation()``, or
        ``SymmetryOperation(..., time_reversal=True)``), and "auto" includes it
        when ``h`` has it. How the functions go into each other (the target) is
        that of the ``trial_vectors``, which have to be closed under the
        group, or that of ``target_centres``. Raises ``ValueError`` when the
        representations of the bands at some momentum do not allow
        functions with this symmetry, at the points of the mesh or at the
        high-symmetry points that it misses, and when the bands or the
        energy windows cut a degenerate group of levels. Between the
        mesh points the returned Hamiltonian has the symmetries too: its
        hoppings are placed according to the distance between the
        target centres (``_closest_images``), and none is dropped unless
        ``cutoff`` is given. Works with energy windows (the gauge and the
        subspace are then minimized together, and ``dis_num_iter`` has no
        effect), not with ``h.has_eh`` nor ``auto_split_clusters``.
        See ``symmetricgauge.py``.
    target_centres : (n,3) array, optional
        Cartesian positions of the Wannier functions, instead of
        ``trial_vectors``: one s-like orbital at each one, two for a spinful
        ``h``, up and down in this order. A position can be anywhere, also where ``h``
        has no site, such as the center of a hexagon, and in any cell. Only for
        ``symmetric_functions=True`` and ``functional="quartic"``.
    functional : "spread" or "quartic", optional
        What is minimized: the Marzari-Vanderbilt spread (default), or
        the quartic spread, the mean over k of the squared local spread
        density. For bands whose topology forbids localized functions
        with the symmetry the first one grows only as the logarithm of the number
        of k-points, and the second one as the number of k-points in 2D. The
        quartic one can be used without symmetries as well, for comparison.
        A quartic spread that grows with the mesh is not a proof of the
        topology: another start (``trial_vectors``) can end in another, lower
        minimum. The invariants are computed in ``topology.py``, such as
        ``topology.z2_invariant``.
    num_starts : int, optional
        Default 5. Where the projections of the bands on the trial functions are
        singular at some k-point, the minimization of
        ``symmetric_functions=True`` or ``functional="quartic"`` runs from this
        number of random completions with fixed seeds, and the best result is
        kept. Without singular projections there is one start.
    num_wann : int, optional
        Default None, i.e. ``b-a+1`` -- the whole selected band range is
        Wannierized as a fixed subspace and reproduced exactly, the
        behaviour of every other argument above. A *smaller* value turns
        on Souza-Marzari-Vanderbilt disentanglement: ``bands=[a,b]`` then
        only says which bands are offered to the extraction, and
        ``num_wann`` optimally-connected states are extracted out of them
        (via ``wannierpy``'s own SMV engine, see the module docstring).
        The selected bands are then *not* reproduced any more -- only the
        states inside the frozen window are, see ``dis_froz_max``.
        Disentanglement is not implemented together with ``h.has_eh``,
        ``auto_split_clusters``, or ``symmetries=`` without
        ``symmetric_functions=True`` (each raises ``NotImplementedError``).
    dis_win_min, dis_win_max : float, optional
        Outer energy window: only bands falling inside it at a given
        k-point are offered to the extraction there (so the number of
        bands available varies across the mesh, which is the point of a
        window rather than a band range). Default None, i.e. the full
        energy range spanned by ``bands`` -- every selected band is
        available at every k-point. Every eigenvalue of the returned
        Hamiltonian lies inside this window, since the extracted subspace
        is a compression of the window states only.
    dis_froz_min, dis_froz_max : float, optional
        Frozen (inner) energy window: states inside it are kept exactly
        rather than optimized, so the returned Hamiltonian reproduces
        them to numerical precision at every wannierization-mesh k-point
        -- that is the invariant to test a disentangled result against,
        not reproduction of the original bands, which disentanglement
        deliberately gives up outside this window. ``dis_froz_max`` alone
        is enough (``dis_froz_min`` then defaults to ``dis_win_min``);
        ``dis_froz_min`` alone raises. Default None, no frozen window.
        Only the part of the frozen window inside the outer one counts, so
        ``dis_froz_min`` can lie below ``dis_win_min``.
        The window must hold at most ``num_wann`` states at every
        k-point, and the outer window at least ``num_wann`` (the engine
        raises a ``ValueError`` naming the k-point otherwise).
    dis_num_iter : int, optional
        Default 200, Wannier90's own. Maximum iterations of the Omega_I
        minimization. Not reaching convergence within them is a warning,
        not an error -- the frozen window is reproduced exactly either
        way, it is the smoothness of the rest of the subspace that
        suffers, and the warning gives the relative change of Omega_I
        reached. A larger cap costs nothing where the minimization
        converges early. One Wannier function out of graphene's two pz
        bands with ``dis_froz_max=-1`` converges in 90 to 170 iterations
        for nk from 6 to 12 at Wannier90's default mixing,
        ``dis_mix_ratio=0.5``, and the two-site chain of the tests in
        about 80. In 1D and 2D this needs the b-vectors along the padded
        non-periodic directions to carry no weight (see
        :func:`_drop_padded_self_neighbours`); with their weight the same
        cases needed 2000 to 4800 iterations. Wannier90 notes that
        ``win_keywords={"dis_mix_ratio":1.0}`` (no mixing) often
        converges faster but can make the minimization unstable, which
        is why 0.5 stays the default.

    Returns
    -------
    WannierHamiltonian
        A new, multicell ``Hamiltonian`` subclass (see
        ``wanniertk.wannierhamiltonian.WannierHamiltonian`` -- every
        ordinary Hamiltonian method works unchanged) with ``num_wann``
        orbitals per cell, positioned at the computed Wannier centres
        (Cartesian; along the non-periodic directions of a 1D or 2D
        ``h`` they are the expectation value of the position in the
        Wannier function, see :func:`_centres_with_padded_components`,
        while ``wannier_spreads`` only hold the spread along the periodic
        directions). Its hoppings sit on the cells of the Wigner-Seitz cell of the
        ``nk`` supercell, each divided by its degeneracy (Wannier90's
        construction, see ``_mesh_to_real_space``), so that its Bloch
        Hamiltonian is Hermitian at every k, not only on the mesh.
        Also carries ``wannier_functions`` -- ``{R: (num_orbitals,
        num_wann) ndarray}``, the real-space Wannier function
        coefficients in ``h``'s own orbital basis (column n, row o: the
        amplitude of Wannier function n, translated to cell R relative
        to the home cell, on orbital o of ``h``) -- along with
        ``wannier_band_indices``, ``wannier_clusters`` (the
        ``auto_split_clusters`` decomposition actually used -- a single
        one-element list when splitting didn't trigger), ``wannier_centres``,
        ``wannier_spreads``, ``wannier_spread_total``, ``wannier_num_wann``,
        ``wannier_interpolation_error`` (the largest error of the bands
        halfway between the mesh points, None when disentangling; a warning
        is given when it is above a tenth of the energy range of the bands),
        ``wannier_disentanglement_window`` (the four ``dis_*`` window
        values actually used, or None when not disentangling),
        ``wannier_setup_result``, ``wannier_run_result`` for diagnostics
        (each a single wannierpy result, or a list with one entry per
        cluster when ``auto_split_clusters`` engaged), plus
        ``wannier_particle_hole_operator`` (the unitary ``C_wan``
        with ``C_wan @ conj(h_R) @ C_wan^-1 == -h_R`` for every real-space
        hopping ``h_R`` of the result) when ``h.has_eh``, and
        ``wannier_symmetries`` (the group-closed list of
        ``pointgroup.CompiledSymmetry`` actually enforced) when
        ``symmetries`` was given.

        With ``symmetric_functions=True`` or ``functional="quartic"`` it also has
        ``wannier_functional``, ``wannier_quartic_spread`` (whatever is
        minimized), ``wannier_smallest_overlap`` (the smallest
        ``|<w_n(k)|w_n(k+b)>|`` between neighboring k-points, where a small
        one means that the spread is not reliable on this mesh, with a warning
        below 0.1 or for a phase close to pi around the centres), ``wannier_converged``, and ``wannier_symmetry_error``, the
        largest deviation from the constraint, for symmetric functions. They are
        None otherwise. ``wannier_run_result`` then holds the result of that
        minimizer and not of wannierpy.

        For a Nambu/BdG Hamiltonian it raises ``ValueError`` when the bands
        cut a degenerate group, or when ``trial_vectors`` given by hand do
        not lead to an electron-hole covariant gauge (see the module
        docstring).
    """
    if h.dimensionality < 1:
        raise NotImplementedError(
            "get_wannier_hamiltonian needs a periodic Hamiltonian (h.dimensionality>=1)")

    num_orbitals = h.intra.shape[0]
    if bands is None:
        raise ValueError(
            "get_wannier_hamiltonian: pass bands=[a,b], the first and last band "
            "(0-indexed, inclusive) to Wannierize")
    a, b = bands
    if a > b:
        raise ValueError(f"get_wannier_hamiltonian: bands=[{a},{b}] needs a<=b")
    band_indices = list(range(a, b + 1))
    num_selected = len(band_indices)
    if a < 0 or b >= num_orbitals:
        raise ValueError(
            f"get_wannier_hamiltonian: bands=[{a},{b}] must lie between 0 and "
            f"{num_orbitals - 1}, the first and the last band of this Hamiltonian")
    if num_wann is None:
        num_wann = num_selected
    num_wann = int(num_wann)
    if num_wann < 1 or num_wann > num_selected:
        raise ValueError(
            f"get_wannier_hamiltonian: num_wann={num_wann} must be between 1 and the "
            f"{num_selected} bands selected by bands=[{a},{b}]")
    disentangling = num_wann < num_selected

    dis_window = {"dis_win_min": dis_win_min, "dis_win_max": dis_win_max,
                  "dis_froz_min": dis_froz_min, "dis_froz_max": dis_froz_max}
    window_given = sorted(k for k, v in dis_window.items() if v is not None)
    if window_given and not disentangling:
        # wannierpy only disentangles when it is handed more bands than
        # num_wann, so without this the windows would be accepted and then
        # silently ignored, returning the plain fixed-window Hamiltonian
        raise ValueError(
            f"get_wannier_hamiltonian: {'/'.join(window_given)} given, but num_wann="
            f"{num_wann} is the whole band range bands=[{a},{b}] -- an energy window "
            "only does something when num_wann is smaller than the selected range "
            "(otherwise there is nothing to disentangle and the window would be "
            "silently ignored); pass a smaller num_wann")
    if dis_froz_min is not None and dis_froz_max is None:
        raise ValueError(
            "get_wannier_hamiltonian: dis_froz_min given without dis_froz_max -- the "
            "frozen inner window needs its upper end; dis_froz_max on its own is fine "
            "(dis_froz_min then defaults to dis_win_min)")
    for low, high in (("dis_win_min", "dis_win_max"), ("dis_froz_min", "dis_froz_max")):
        if None not in (dis_window[low], dis_window[high]) and dis_window[low] > dis_window[high]:
            raise ValueError(
                f"get_wannier_hamiltonian: the energy window needs {low} <= {high}, got "
                f"{low}={dis_window[low]} and {high}={dis_window[high]}")
    functional = canonical(functional, symmetricgauge.FUNCTIONALS)
    if functional not in symmetricgauge.FUNCTIONALS:
        raise ValueError(
            f"get_wannier_hamiltonian: functional={functional!r} is not one of "
            f"{sorted(symmetricgauge.FUNCTIONALS)}")
    # the minimizer of symmetricgauge instead of the engine
    symmetric_steps = symmetric_functions or functional != "spread"
    if symmetric_steps:
        chosen = "symmetric_functions=True" if symmetric_functions else f"functional={functional!r}"
        if h.has_eh:
            raise NotImplementedError(
                f"get_wannier_hamiltonian: {chosen} is not implemented for Nambu/BdG "
                "Hamiltonians (h.has_eh=True)")
        if auto_split_clusters:
            raise NotImplementedError(
                f"get_wannier_hamiltonian: {chosen} is not implemented together with "
                "auto_split_clusters=True")
        if win_keywords:
            raise ValueError(
                f"get_wannier_hamiltonian: win_keywords={sorted(win_keywords)} are options of the "
                f"Wannier90 engine, which {chosen} does not use")
    if target_centres is not None:
        if not symmetric_steps:
            raise ValueError(
                "get_wannier_hamiltonian: target_centres= requires symmetric_functions=True or "
                "functional=\"quartic\"")
        if trial_vectors is not None:
            raise ValueError(
                "get_wannier_hamiltonian: give either target_centres= or trial_vectors=, not both")
        target_centres = np.array(target_centres, dtype=float)
        per_centre = 2 if h.has_spin else 1
        if target_centres.ndim != 2 or target_centres.shape[1] != 3 or \
                len(target_centres) * per_centre != num_wann:
            raise ValueError(
                f"get_wannier_hamiltonian: target_centres must have shape (n,3) with "
                f"{per_centre}*n equal to the {num_wann} Wannier functions, got "
                f"{target_centres.shape}")
    if num_iter is None:
        num_iter = 1000 if symmetric_steps else 200
    if num_starts < 1:
        raise ValueError(f"get_wannier_hamiltonian: num_starts={num_starts} must be at least 1")
    if disentangling:
        if h.has_eh:
            raise NotImplementedError(
                f"get_wannier_hamiltonian: disentanglement (num_wann={num_wann} < the "
                f"{num_selected} bands selected) is not implemented for Nambu/BdG "
                "Hamiltonians (h.has_eh=True) -- the electron-hole post-processing needs "
                "a pair-closed band selection, which a disentangled subspace is not")
        if auto_split_clusters:
            raise NotImplementedError(
                "get_wannier_hamiltonian: auto_split_clusters=True is not implemented "
                f"together with disentanglement (num_wann={num_wann} < the {num_selected} "
                "bands selected) -- the gapped-cluster split assumes one Wannier function "
                "per selected band; pass num_wann=None or auto_split_clusters=False")
    if h.has_eh: # Nambu/BdG: band selection must be electron-hole-pair-closed
        _validate_eh_band_indices(band_indices, num_orbitals)

    # resolved/verified/group-closed up front (before the expensive CG
    # run) so a bad symmetries= argument fails fast -- see _resolve_symmetries
    symmetry_group = _resolve_symmetries(h, symmetries, symmetric_functions)
    if symmetric_functions and not symmetry_group:
        raise ValueError(
            "get_wannier_hamiltonian: symmetric_functions=True requires the symmetries that the "
            "Wannier functions obey, symmetries=\"auto\" or a list of "
            "symmetrytk.pointgroup.SymmetryOperation")
    if disentangling and symmetry_group and not symmetric_functions:
        raise NotImplementedError(
            "get_wannier_hamiltonian: symmetries= without symmetric_functions=True is not "
            "implemented together with "
            f"disentanglement (num_wann={num_wann} < the {num_selected} bands selected) "
            "-- the symmetrization of the Hamiltonian alone needs the selected bands to be a "
            "union of whole multiplets; symmetric_functions=True works with energy windows")

    particle_hole_operator = None
    if h.has_eh:
        particle_hole_operator = _particle_hole_operator(h, num_orbitals)

    mp_grid = _mp_grid(h, nk)
    kpt_latt = _monkhorst_pack(mp_grid)
    real_lattice = _real_lattice(h)
    orbital_positions_frac = _orbital_positions_frac(h, num_orbitals) # ensures fractional coords itself
    atoms_cart = orbital_positions_frac @ real_lattice
    atom_symbols = ["X"] * num_orbitals

    hk_gen = h.get_hk_gen()
    dim = h.dimensionality
    def hamiltonian_k(k_frac):
        k = np.zeros(3)
        k[:dim] = k_frac[:dim]
        m = hk_gen(k) # sparse for an is_sparse h, such as a supercell
        return m.toarray() if hasattr(m,"toarray") else np.asarray(m)

    keywords = {"num_wann": num_wann, "num_iter": num_iter,
                # the guiding centres stay where _wannierize_one_group puts them
                "guiding_centres": True, "num_guide_cycles": 10**9,
                "conv_tol": conv_tol, "conv_window": conv_window,
                # shells of k-points searched for the b-vectors. The search stops at the
                # first set that is complete, and a mesh much denser along one direction
                # needs more than Wannier90's default of 36 to reach it
                "search_shells": 5000}
    if disentangling:
        keywords["dis_num_iter"] = dis_num_iter
        keywords.update({k: v for k, v in dis_window.items() if v is not None})
    if win_keywords:
        keywords.update(win_keywords)

    default_trial_vectors = trial_vectors is None and target_centres is None
    if default_trial_vectors and disentangling: # SCDM orbitals of the windows
        windows_used = {k: keywords.get(k) for k in dis_window}
        trial_vectors = _default_disentanglement_trial_vectors(
            hamiltonian_k, kpt_latt, band_indices, num_orbitals, num_wann, windows_used)
    elif default_trial_vectors and not h.has_eh: # SCDM orbitals of the selected bands
        trial_vectors = _default_trial_vectors(
            hamiltonian_k, kpt_latt, band_indices, num_orbitals, num_wann)
    if trial_vectors is not None: # None for the electron-hole pairs of a Nambu Hamiltonian
        trial_vectors = np.asarray(trial_vectors, dtype=complex)
        if trial_vectors.shape != (num_orbitals, num_wann):
            raise ValueError(f"trial_vectors must have shape ({num_orbitals},{num_wann}), "
                             f"got {trial_vectors.shape}")

    hopping_centres = None # the hoppings on the cells closest to the origin
    if symmetric_steps:
        group = symmetry_group if symmetric_functions else pointgroup.close_group(h, [])
        setup_result, run_result, H_k_mesh, W_k_mesh, target = _wannierize_with_symmetric_steps(
            h, mp_grid, kpt_latt, real_lattice, hamiltonian_k, orbital_positions_frac,
            band_indices, num_wann, group, trial_vectors, target_centres, dis_window,
            functional, num_iter, conv_tol, conv_window, num_starts, seedname)
        if symmetric_functions: hopping_centres = target.centres
    else:
        setup_result, run_result, H_k_mesh, W_k_mesh = _wannierize_one_group(
            seedname, mp_grid, kpt_latt, real_lattice, atom_symbols,
            atoms_cart, num_orbitals, dim, hamiltonian_k, orbital_positions_frac,
            band_indices, trial_vectors, keywords, particle_hole_operator,
        )
    clusters_used = [band_indices]
    wann_centres = run_result.wann_centres.T
    wann_spreads = run_result.wann_spreads
    setup_results, run_results = setup_result, run_result
    if cutoff is not None:
        hopping_cutoff = cutoff
    elif symmetric_functions: # leaving out whole cells would break the symmetry
        hopping_cutoff = 0.
    else:
        hopping_cutoff = _default_hopping_cutoff(H_k_mesh)

    if auto_split_clusters:
        clusters = _split_gapped_clusters(
            hamiltonian_k, kpt_latt, band_indices, rel_tol=cluster_rel_tol,
            num_orbitals_nambu=num_orbitals if h.has_eh else None)
        if len(clusters) > 1:
            # gapped-cluster split: Wannierize each independently, recombine
            # block-diagonally -- only kept if it reproduces the selected
            # spectrum more accurately off-mesh than the joint solution
            # (splitting isn't always better, see _split_gapped_clusters's
            # docstring: it rescues cases where the joint CG gets stuck, it
            # doesn't reliably improve on ones that already converge fine;
            # compared by actual reconstruction accuracy, not total spread
            # -- the latter is gauge-dependent and not always a reliable
            # stand-in, see _offmesh_validation_kfracs)
            num_kpts = kpt_latt.shape[1]
            H_k_mesh_split = np.zeros((num_wann, num_wann, num_kpts), dtype=complex)
            W_k_mesh_split = np.zeros((num_orbitals, num_wann, num_kpts), dtype=complex)
            centres_parts, spreads_parts = [], []
            setup_results_split, run_results_split = [], []
            offset = 0
            if not default_trial_vectors:
                cluster_trial_vectors = _share_trial_vectors(
                    trial_vectors, clusters, hamiltonian_k, kpt_latt, particle_hole_operator)
            elif h.has_eh: # the default pairs of each cluster
                cluster_trial_vectors = [None] * len(clusters)
            else:
                cluster_trial_vectors = [
                    _default_trial_vectors(hamiltonian_k, kpt_latt, cluster, num_orbitals,
                                           len(cluster))
                    for cluster in clusters]
            for cluster, tvc in zip(clusters, cluster_trial_vectors):
                nwc = len(cluster)
                kwc = dict(keywords); kwc["num_wann"] = nwc
                sres, rres, Hk_c, Wk_c = _wannierize_one_group(
                    seedname, mp_grid, kpt_latt, real_lattice, atom_symbols,
                    atoms_cart, num_orbitals, dim, hamiltonian_k, orbital_positions_frac,
                    cluster, tvc, kwc, particle_hole_operator,
                )
                H_k_mesh_split[offset:offset + nwc, offset:offset + nwc, :] = Hk_c
                W_k_mesh_split[:, offset:offset + nwc, :] = Wk_c
                centres_parts.append(rres.wann_centres.T)
                spreads_parts.append(rres.wann_spreads)
                setup_results_split.append(sres)
                run_results_split.append(rres)
                offset += nwc
            val_kfracs = _offmesh_validation_kfracs(mp_grid)
            err_joint = _offmesh_reproduction_error(
                H_k_mesh, kpt_latt, mp_grid, real_lattice, dim, hamiltonian_k,
                band_indices, val_kfracs, hopping_cutoff)
            err_split = _offmesh_reproduction_error(
                H_k_mesh_split, kpt_latt, mp_grid, real_lattice, dim, hamiltonian_k,
                band_indices, val_kfracs, hopping_cutoff)
            if err_split < err_joint:
                clusters_used = clusters
                wann_centres = np.concatenate(centres_parts, axis=0)
                wann_spreads = np.concatenate(spreads_parts)
                H_k_mesh = H_k_mesh_split
                W_k_mesh = W_k_mesh_split
                setup_results, run_results = setup_results_split, run_results_split

    # along the padded directions of a 1D or 2D Hamiltonian the engine's
    # centres are always zero, take them from the Wannier functions
    wann_centres = _centres_with_padded_components(h, wann_centres, W_k_mesh, real_lattice)
    if symmetric_functions: # the rounding would leave them slightly off
        wann_centres = target.average_centres(wann_centres)

    particle_hole_perm = None
    if h.has_eh:
        # the operator carried by the converged Wannier functions
        particle_hole_perm = _wannier_particle_hole_operator_from_gauge(
            W_k_mesh, kpt_latt, particle_hole_operator)
        H_k_mesh = _enforce_particle_hole_symmetry(H_k_mesh, kpt_latt, particle_hole_perm)

    if symmetry_group and not symmetric_functions:
        H_k_mesh = _enforce_point_group_symmetry(H_k_mesh, W_k_mesh, kpt_latt, symmetry_group)

    hopping = _hopping_from_bloch(H_k_mesh, kpt_latt, mp_grid, real_lattice, dim, hopping_cutoff,
                                  hopping_centres)
    interpolation_error = None
    if not disentangling: # the bands of h are exact on the mesh only
        interpolation_error = _checked_interpolation_error(
            H_k_mesh, kpt_latt, mp_grid, real_lattice, dim, hamiltonian_k,
            band_indices, hopping_cutoff, centres=hopping_centres)
    # W_k_mesh is already C_bare(k) @ U_matrix(k) (see _wannierize_one_group);
    # its Fourier transform, without the negligible cells, gives the real-space
    # Wannier function coefficients (with the opposite sign and on a different
    # set of cells, see _mesh_to_wannier_functions)
    wannier_functions = _drop_negligible_cells(
        _mesh_to_wannier_functions(W_k_mesh, kpt_latt, mp_grid),
        1e-6 if cutoff is None and not symmetric_functions else hopping_cutoff)

    from .. import geometry as geometry_module
    from .wannierhamiltonian import WannierHamiltonian
    from ..multihopping import MultiHopping

    g2 = geometry_module.Geometry()
    g2.dimensionality = h.dimensionality
    g2.a1 = np.array(h.geometry.a1, dtype=float)
    g2.a2 = np.array(h.geometry.a2, dtype=float)
    g2.a3 = np.array(h.geometry.a3, dtype=float)
    g2.r = wann_centres
    g2.r2xyz()
    g2.get_fractional()

    h2 = WannierHamiltonian(g2)
    h2.has_spin = False
    h2.is_sparse = False
    h2.is_multicell = True
    h2.set_multihopping(MultiHopping(hopping))

    h2.wannier_band_indices = band_indices
    h2.wannier_num_wann = num_wann
    h2.wannier_disentanglement_window = dict(dis_window) if disentangling else None
    h2.wannier_clusters = clusters_used
    h2.wannier_centres = wann_centres
    h2.wannier_spreads = wann_spreads
    h2.wannier_spread_total = float(np.sum(wann_spreads))
    h2.wannier_setup_result = setup_results
    h2.wannier_run_result = run_results
    h2.wannier_functions = wannier_functions
    h2.wannier_interpolation_error = interpolation_error
    if symmetric_steps:
        h2.wannier_functional = functional
        h2.wannier_quartic_spread = run_result.quartic_spread
        h2.wannier_symmetry_error = run_result.symmetry_error if symmetric_functions else None
        h2.wannier_smallest_overlap = run_result.smallest_overlap
        h2.wannier_converged = run_result.converged
    if particle_hole_perm is not None:
        h2.wannier_particle_hole_operator = particle_hole_perm
    if symmetry_group:
        h2.wannier_symmetries = symmetry_group
    return h2
