---
name: wannierization
description: pyqula's Wannierization (wanniertk/), what h.get_wannier_hamiltonian() returns, the disentanglement window keywords and which combinations raise NotImplementedError, and the bundled pure-Python wannierpy port. Load this before working on anything under src/pyqula/wanniertk/, before changing or calling get_wannier_hamiltonian, and whenever a task mentions Wannier functions, Wannier90, disentanglement, frozen windows, num_wann, or building a smaller real-space Hamiltonian that reproduces a subset of bands.
---

# Wannierization

## What `get_wannier_hamiltonian` does

`h.get_wannier_hamiltonian(bands=[a,b], nk=...)`
(`src/pyqula/wanniertk/wannierize.py`) Wannierizes a fixed, contiguous range of `h`'s bands
-- 0-indexed, both ends inclusive, Wannierized jointly as one group -- and returns a new,
smaller multicell `Hamiltonian` whose real-space hoppings exactly reproduce that band
subspace on the wannierization k-mesh.

## The default initial guess

Without `trial_vectors=`, the minimization starts from `num_wann` of `h`'s own orbitals,
the ones the SCDM column selection (Damle, Lin and Ying, arXiv:1507.03354) picks for the
selected bands on the mesh (`_default_trial_vectors`), in ascending orbital order (the
identity for a full manifold). It is deterministic, so repeated calls give the same
Wannier functions. Do not go back to a random draw: for the gapped honeycomb valence band
it stopped in a local minimum (spread 2.5 instead of 0.32) in a quarter of the calls
(`tests/wannier/test_default_trial_vectors.py`). Disentanglement picks from the frozen
window instead (`_default_disentanglement_trial_vectors`), and Nambu Hamiltonians keep
their own defaults (identity for the full manifold, otherwise the electron-hole pairs of
orbitals whose starting gauge has the smallest spread, `_default_nambu_trial_vectors`).

Without disentanglement these vectors are only the first of five starts (`_localized_start`).
They often have a symmetry that the minimum does not have, so a minimization from them alone
stops at a saddle point (0.5581 instead of 0.5499 for a triangular superconductor, 0.7547
instead of 0.7459 for four kagome bands), or the rounding decides where it ends. The other four
mix them with random vectors of fixed seeds. Each start is minimized with
`symmetricgauge.minimize`, whose line search never increases the spread, and not with the
conjugate gradient of the engine, which goes up at the phase jumps of small overlaps and
amplifies the rounding. The line search can also stop at such a jump, where the engine passes
over it, so no route is always the lowest (in random models each of them loses in some percent of
the calls). `_wannierize_one_group` therefore compares three candidates: the engine from
the trial vectors, the engine from the best gauge, and this gauge itself, since the engine can end above its
start. Do not leave one out. Among equal spreads the first wins, so that degenerate minima (a full
manifold) keep the orbitals. A Nambu
run is free first and then finished from the closest covariant gauge with the projected
gradient, since a fixed electron-hole operator can keep it away from the minimum. The projections use the bare eigenvectors: an
extra phase exp(i 2 pi k.tau) in them jumps at the zone boundary and gave spreads of 2.5
instead of 0.31.

## Where the hoppings sit

The mesh fixes each hopping only up to a translation by the `nk` supercell, so
`_mesh_to_real_space` puts them on the cells of the Wigner-Seitz cell of that supercell
(real lattice metric, `_wigner_seitz_cells`), each divided by its degeneracy `ndegen`:
Wannier90's `hamiltonian_wigner_seitz` construction, with the same cells as the bundled
port `wannierpy/_engine/ws_vectors.py` but found class by class, so it also covers a
skewed, anisotropic supercell (`nk=[12,2]` on the honeycomb lattice) where Wannier90's
two-supercell search, and the port, fail. The cell set is inversion symmetric, so
`H_wan(k)` is Hermitian at every k. Do not go back to a plain `fftfreq` box of cells: for
an even `nk` it holds `R=-nk/2` without `+nk/2`, and `H_wan(k)` off the mesh is not
Hermitian (`tests/wannier/test_wigner_seitz_hoppings.py`).

`wannier_functions` is different on purpose (`_mesh_to_wannier_functions`): a Wannier
function is a function, so every class of cells appears once (the `fftfreq` box), since
splitting an amplitude over degenerate images would break its normalization.
Wannier90's `use_ws_distance` refinement (the Wigner-Seitz test on `R + tau_n - tau_m`
per pair of Wannier functions) is `_closest_images`, used only with
`symmetric_functions=True` and with the target centres, so that H(k) keeps the symmetry between
the mesh points. For the other calls it would change their numbers, which is a decision of
the maintainer (`future_development/symmetric_wannier.md`).

How far the interpolation between mesh points is converged depends on the Wannier
functions, not on these cells: a band group that comes close to the rest of the spectrum
somewhere (the low-energy BdG pair of a chain with a small gap to the next band) has
wide Wannier functions and needs a dense mesh, and its `wannier_spread_total` keeps
growing with `nk` until the mesh resolves that region. `wannier_interpolation_error` holds
the largest error of the bands halfway between the mesh points, and a warning is given when it
is above a tenth of the width of the widest band.

## Disentanglement

Passing `num_wann=` smaller than the selected range, together with the `dis_win_min`,
`dis_win_max`, `dis_froz_min` and `dis_froz_max` window keywords, turns on
Souza-Marzari-Vanderbilt disentanglement, which the bundled port already implements.

In 1D and 2D the b-vectors of the padded non-periodic directions carry zero weight
(`_drop_padded_self_neighbours`, 6bb88ed4) and the centres along those directions come
from the Wannier functions (e7e8e784); do not undo either, since with that weight the
disentanglement needed 2000 to 4800 iterations instead of 60 to 200, and centres set to
zero put the orbitals of the returned Hamiltonian at the wrong positions.

Outside a frozen window the reproduction is of the *optimal subspace* rather than exact.
That is the correct behaviour and what the tests assert -- do not treat it as a bug to fix.

Disentanglement combined with `has_eh`, `auto_split_clusters`, or `symmetries=` without
`symmetric_functions=True` raises `NotImplementedError` naming the combination.
`auto_split_clusters=True` works with `trial_vectors=` (each cluster takes the vectors with the
largest weight in its bands), for a `has_eh` Hamiltonian (a cluster holds the bands at E and
their partners at -E), and for both at once. Then the trial vectors go to the clusters in
electron-hole pairs (`_particle_hole_pairs`), since the two vectors of a pair have the same weight
in every cluster, and a set where a vector has no partner as another column, up to a phase,
raises `ValueError`. Do not go back to one column at a time: two halves of different pairs in one
cluster have no electron-hole symmetric Wannier functions.

## Symmetric Wannier functions and the quartic spread

`symmetries=` alone only validates the bands and symmetrizes the Hamiltonian; the functions stay as
the engine leaves them. `symmetric_functions=True` makes the functions themselves obey the
group, time reversal included (`pointgroup.time_reversal_operation()`), and
`functional="quartic"` minimizes Q4, with or without symmetries. Both use the minimizer of
`symmetricgauge.py` (arXiv:2612.38492, the mathematics is in its docstring) and not the engine, so
`wannier_run_result` is not a wannierpy result there. Six things not to undo:

- The phase of `P_g(k)` holds the image momentum k', not k. With k the constraint fails away from
  the little group.
- The group needs the identity, and the average over it is the projector on the allowed steps. The
  averaged gradient is then the exact one, and no Schur blocks are needed.
- The start has a random part where the projections are singular (a Kramers pair in the Z2 phase at K).
  Without it the SVD at K and at K' picks unrelated vectors and breaks the symmetry. Half of the
  seeds are smooth in k and half are not, since each kind misses minima that the other finds.
- The feasibility test refuses a target only when 8 random maps lack the rank. One map alone falls below
  the threshold by accident in some percent of the calls with 8 to 16 functions.
- A phase of an overlap that is pi or -pi by symmetry, or undefined, enters the centres as zero and the
  spread as pi^2 (`localization`), otherwise both follow the rounding.
- The feasibility test also visits k-points with coordinates in multiples of 1/12. A mesh that misses K
  accepts wrong centres otherwise.

It raises `ValueError` for a target that the group does not close, for bands that do not have the
representations of the target, for a band range or window edge that cuts a degenerate group, for
`win_keywords=`, and for the quartic spread on a mesh with a negative weight. Nambu and
`auto_split_clusters=True` raise `NotImplementedError`. On coarse meshes check
`wannier_smallest_overlap`: a spread with an overlap near zero means nothing. A quartic spread that grows with the mesh is no proof of the
topology, since the result depends on the start; use the same start for the cases that are compared.

## The backend

It is built on [wannierpy](https://github.com/joselado/wannierpy)'s pure-Python Wannier90
port, bundled directly in this repo at `src/pyqula/wanniertk/wannierpy/`. There is no
Fortran source and no compiled extension: the pure-Python backend needs neither, and its
only dependency is numpy, which pyqula already requires. `wannierize.py` imports it
normally, not as an optional backend.

## Where to look

- `examples/wannier/get_wannier_hamiltonian/main.py` -- a runnable demo
- `examples/wannier/symmetric_functions/main.py` -- symmetric functions and the quartic spread
- `tests/wannier/` -- correctness tests, exact-reproduction checks against the original
  spectrum
