# Long scattering regions and reused leads

This record says how the cost of a two-terminal conductance grows with the length of the
scattering region, what was changed on 2 December 2026, and what is still open.

## What exists

The conductance needs only the corner blocks of the Green's function of the central region,
G_1N for the transmission and G_11, G_NN for the reflection. With the central region as a
list of L blocks of the lead dimension n, `algebratk/gaussinv.py` builds them with one sweep
from each side, so the cost is L n^3. This was already the default (`green.mode_block_inverse
= "gauss"`) for `central=[h1,...,hL]`, for `landauer` and for `didv`.

What was not linear before this change:

- A central region given as one supercell, `central=[h.get_supercell(L)]`, was a single dense
  block, at cost (L n)^3. It also needed the leads to be the same supercell, so the lead
  decimation ran at dimension L n as well.
- `enlarge_hlist` deep-copied the whole junction at every energy, half of a `didv` at L=160.
- `landauer` deep-copied the list of lists of blocks and ran a double loop over it, so it was
  quadratic in L: 2.2 s at L=2560 against 0.19 s at L=640.

## What was changed

- `transporttk/slicing.py`: a central Hamiltonian bigger than the lead cell is cut into
  slices of the lead cell in `create_leads_and_central_list`, so the leads can be the
  primitive cell. It refuses, with a `ValueError`, a dimension that is not a multiple of the
  lead's and a matrix that couples slices that are not neighbors (a supercell whose sites are
  not ordered cell by cell, or a 2D supercell across the junction).
- `enlarge_hlist` makes a shallow copy; `landauer` builds E - H - Sigma through
  `effective_tridiagonal_hamiltonian`; the lists of blocks are allocated in C.
- `transporttk/selfenergy.surface_green`: the surface Green's functions of the leads are kept,
  keyed on a hash of the lead matrices, the energy, the broadening and the backend, up to
  `lead_cache_bytes = 2e8`, on by default (`selfenergy.set_lead_cache(False)` turns it off).
  Past the limit nothing new is kept and nothing is evicted, the policy of `localprobe._keep_gf`.
- Explicit `left_coupling`/`right_coupling` are matrices of the size of the central region, so
  with them a big central Hamiltonian stays one dense block, as before.

Measured on a spinful armchair ribbon (lead dimension 32), one `didv` at E=0.3, four threads,
on a shared workstation while other jobs ran. The scaling is reliable, the absolute numbers
are not a clean timing:

| L | list of cells, before | list of cells, after | one supercell, before (supercell leads) | one supercell, after (primitive leads) |
|---|---|---|---|---|
| 10 | 0.016 s | 0.020 s | 1.5 s | 0.013 s |
| 40 | 0.019 s | 0.023 s | 70 s | 0.017 s |
| 160 | 0.060 s | 0.049 s | | 0.036 s |
| 640 | | 0.14 s | | 0.12 s |
| 2560 | | 0.73 s | | |

On the junction of the spiral-magnet maps (triangular ribbon of 32 sites, spinful, a 6-cell
supercell as the central region, `delta=1e-3`) a `didv` went from 0.79 s with supercell leads
to 0.02 s with primitive leads. `landauer` agrees to 1e-13 between the two constructions.
`didv` differs by a term linear in the broadening (8.8e-2 at `delta=1e-3`, 8.3e-5 at 1e-6),
because the S-matrix adds one lead cell with the broadening to the central region, a supercell
in one case and a primitive cell in the other. Both converge to the same limit.

The same junction on one core of a compute node, BLAS and numba at one thread, 51 energies:
supercell leads 1.03 s per conductance; primitive leads 0.032 s for `didv` and 0.022 s for
`landauer` at `delta=1e-3`, 0.040 s and 0.030 s at `delta=1e-6`. The numba decimation
(`greentk.rg.use_numba`) gains 2 to 3% on a 64-dimensional lead; it is the default since 5 December 2026, see
`sancho_rubio_decimation.md`. That timing also set
`smatrix.delta_smatrix = delta`, which is not the default, and its errors (0.40 for `didv` at
`delta=1e-3`, 3.8e-4 at 1e-6) belong to that setting: it puts the lead broadening at delta
and the unitarity threshold at 100 delta, so the unitarization acts only where the
unitarity error passes 100 delta, at some energies of a map and not at others. With the default
`delta_smatrix=1e-12` the `didv` error on that junction is 1.4e-3 at `delta=1e-3`, 1.4e-7 at
1e-5 and 6.5e-9 at 1e-6, see the next section.

After the change the two lead selfenergies are 71% of a `didv` at L=10 and 23% at L=160, which
is what the cache saves in a loop over disorder realizations.

With the cache warm, the junction of the maps takes 7.7 ms per `didv` and 3.6 ms per
`landauer` on four threads of the workstation. A `didv` splits into the recursive sweep (47%),
the square roots of the two Gamma matrices (24%), the unitarity check and fix (14%) and the
hash of the cache key (5%). Building the junction is 43 ms per flux.

## The square roots of Gamma and the sweep

The square roots of the two Gamma matrices depend only on the lead, the energy and the
broadening, so they are now kept in a cache too (`selfenergy.cached_sqrtm`, keyed on the
content of Gamma, with its own byte limit), and `algebra.sqrtm_rotated` builds its diagonal
with numpy instead of a Python double loop. The result is the same bit for bit.

The recursive sweep is at its arithmetic cost. On one core of a compute node, eight blocks of
dimension 64 take 5.3 ms, against 4.2 ms predicted from the time of one 64x64 matrix product
(36 us) and one inversion (120 us), each counted once. An inversion costs three products, so the
inversion and not the call overhead dominates, and stacking the two sweeps or several energies
into batched arrays gained nothing (4.9 ms), nor did replacing the inverse by LU solves (4.7
ms). What did gain is numpy's inverse in place of `scipy.linalg.inv`: 4.4 ms at dimension 64,
1.07 against 1.40 ms at 32, 24 against 29 ms for 40 blocks, and the same at 128. It changes
the last digits, 1e-17 on blocks of order one. On four threads of the workstation it gained 19
to 30%.

Together, on one core of the compute node with the cache warm, a `didv` of the junction of the
maps went from 15.9 to 11.6 ms (a repeat: 18.6 to 13.6 ms), and `landauer` stayed at 5 ms. The
conductances of the two trees differ by at most 3.6e-14. With the cache warm, the sweep is then
about 60% of a `didv`, and the hash of the cache keys (six per `didv`) about 8%.

## The unitarity fix of the S-matrix

The S-matrix is evaluated with the leads at `delta_smatrix=1e-12` and the central region, with
the one lead cell added on each side, at the junction's `delta`. This broadening makes S lose
unitarity linearly in delta: about 60 delta in the largest element of S S^dag - 1 on the
junctions below. `unitarize.check_and_fix` replaces S by its polar factor when that error
passes 100 times the lead broadening, so in practice at every energy with an open channel.
Measured on six junctions (the spiral-magnet one, a clean and a disordered armchair ribbon,
an NS chain, a spinful NS ribbon with Rashba and exchange, and a 2D square-lattice junction at
one k), against the raw S-matrix at `delta=1e-10`: the fixed `didv` has errors of 1e-9 to 1e-7
from `delta=1e-5` down, against 1e-4 to 1e-3 for the raw one; the raw Tr(t t^dag) and
`landauer` are one to five times worse than the raw `didv`. (The armchair grids contained E=0,
where the reference itself was wrong, see the next section; the errors quoted leave
`landauer` on those two out.) At `delta=1e-3` the fix still
gives 1.4e-3 on the spiral-magnet junction and 1e-4 on the NS chain. So the fix takes the error
from linear to roughly quadratic in delta, and its 14% of the cost is not to be skipped. The
one junction where it did worse is the disordered ribbon at `delta=1e-3` (0.46 against 0.29),
where the broadening is no longer small against the level spacing of a 40-cell region.

On one cluster build of scipy (OpenBLAS with LAPACK 3.9), the divide-and-conquer SVD (gesdd)
of `make_unitary` refused a benign 128x128 S-matrix of the maps, with singular values between
0.998 and 1, with "SVD did not converge". numpy's SVD failed on it as well. The same matrix passes on
the workstation. `make_unitary` falls back to gesvd, which gives the same polar factor, so a
result where gesdd converges does not change.

## A state of the lead at the energy

The semi-infinite lead of a metallic armchair ribbon has an end state at E=0, a pole of its
surface Green's function. The decimation at `delta_smatrix=1e-12` diverges there, and
`_lead_selfenergies` raised the lead broadening by factors of 100. At 1e-10 the decimation
passes its own Dyson check, but the central Green's function has to cancel a selfenergy of
order 1/delta, and the roundoff of that cancellation closed the open channel: `didv` gave 0
instead of 1, at E=0 and at E=1e-9, on clean and disordered ribbons alike, while `landauer` at
`delta=1e-6` gave 0.99998. The trace form Tr[Gamma_L G Gamma_R G^dag] and the square-root form
gave the same 0, so the loss is in the Green's function, not in the square root. The error
against the lead broadening is not monotonic: on the disordered ribbon it is 1.0 at 1e-10,
5e-5 at 1e-9, 3e-2 at 1e-8, 1.2e-7 at 1e-7 and 2e-5 at 1e-6. From 1e-7 on it was below 2e-5 on
every junction tried, so the escalation now goes straight to `delta_lead_state`, 10 times the
square root of the machine epsilon (1.5e-7), bounded by the junction's delta. The end state
belongs to where the lead is cut, so the conductance is continuous across it, and the test
compares with the mean at +-1e-5.

The decimation does not always fail near such a state. A scan of |E| from 1e-12 to 1e-6, on
spinless and spinful, clean and disordered armchair ribbons, found `didv` wrong by the whole
channel count at E=3e-10 and 3e-9 (spinless) and at +-1e-9 (spinful), where the decimation at
1e-12 passes its check. So the escalation also starts when a lead selfenergy is larger than
|t|^2/`delta_lead_state`, with t the largest hopping of the lead, meaning a state of the lead
closer than about 1.5e-7 to the energy. After that, every point of the scan was within 5e-5
of the reference. Away from a state of the lead neither trigger fires, and the S-matrix is
evaluated at 1e-12 as before.

## Smaller costs removed

- `get_no_multicell` checked its result by building the multicell form again and subtracting
  the two, 0.94 s on a dense supercell of dimension 2560, all in copies. It now compares the
  hoppings directly (`multicell.no_multicell_mismatch`).
- The slicing cut a sparse supercell with one sparse slice per block, 190 slices for 64 cells,
  at every k of a 2D junction. It now reads the matrix once (`slicing._tridiagonal_blocks`),
  with the same numbers bit for bit. On a spinful honeycomb junction with nk=20, the rebuild
  of the 1D junction at each k (`generate`) went from 0.44 s to 0.25 s of 0.52 s and 0.33 s.
  What is left of it is `get_1dh` and the deep copies of `Hamiltonian.copy`, 0.2 s, general
  costs of the Hamiltonian object rather than of transport.

## The pass of 6 December 2026

The assembly with `np.block` and the dropped copies cannot change a number. The compiled fixed
point does its products with numba and not with numpy, so it could differ in the last digits,
and it gave the same numbers on every case tried. These were checked on
D22 against HEAD (d7af2b8d) on a spinful triangular ribbon with a spiral (51 energies,
`delta_smatrix` 1e-12 and 1e-6, lead cache on and off), a BdG N-S ribbon through its gap
edges, and a 2D junction with `quad`, `grid` and `kdidv`, in the normal and in the Nambu
basis.

Timed on one core of a compute node (Xeon Gold 6248, BLAS and numba at one thread), second of
two repetitions, old against new:

- the junction of the maps (16-site triangular ribbon, 6-cell supercell, three fluxes, 51
  energies, `delta=1e-6`), per `didv`: 53.0 and 51.5 ms with the lead cache cold, 12.4 and
  11.4 ms warm; with `delta_smatrix=1e-6`, 33.8 and 32.7 ms cold, 9.6 and 8.0 ms warm. With
  the cache cold the decimation of the leads dominates and this pass does not touch it;
- a BdG N-S ribbon, 21 energies through both gap edges: 5.90 and 2.04 s;
- a 2D square-lattice junction with `quad`, 5 energies: 7.69 and 4.03 s;
- a 2D spinful honeycomb junction, `grid` with nk=20, 2 energies: 0.82 and 0.37 s.

What changed is the following.

- `unitarize.check_and_fix` assembled the S-matrix from its four dense blocks with
  `csc_matrix` and `bmat`. With the lead cache warm that sparse assembly was half of a `didv`
  on a lead of dimension 12. It uses `np.block` now. The polar factor still acts at every
  energy with an open channel when the junction `delta` is above `delta_smatrix`, which is the
  decision of "The unitarity fix of the S-matrix".
- At E = Delta of a superconducting lead the decimation gives a surface Green's function that
  fails its own Dyson equation: a residual of 0.2 to 0.3 at delta = 1.5e-7 and 1.7e-3 at
  delta = 1e-6, against 1e-8 at 1e-4 and 1e-14 at E = Delta/2. So the check is right to
  refuse it. The fixed point of the Dyson equation that replaces it (`rg.surface_green_dyson`)
  was a Python loop of up to 20000 steps. It is compiled now, with the same steps and the
  same stopping rule, and the Python loop stays as `surface_green_dyson_python`. A
  decimation called with `numba=False` keeps its fixed point in Python too.
- At the gap edge the fixed point also ran all of its 20000 steps. Its step drops to a plateau
  within about 100 steps and then falls by a factor of about 5 in the next 19900, while the
  Dyson residual goes from 1.7e-6 to 3.3e-7 at delta = 1.5e-7; at delta = 1e-12 the residual
  never comes below the acceptance of 1e-3. So the fixed point now stops when its step has not
  halved over 200 steps (`rg.stall_window`, `rg.stall_factor`), a choice of the maintainer.
  The fixed points that converge, such as the one at the end state of a metallic armchair
  ribbon (about 150 steps), are not affected. This one does change numbers: on the BdG N-S
  ribbon the conductance at E = -Delta moved by 3.6e-7 at `delta=1e-6` and 3.5e-6 at
  `delta=1e-8`, out of 11.9, below the error of up to 5e-5 that the lead broadening of 1.5e-7
  already gives there. Every other energy and every other junction gave the same numbers bit
  for bit. The 21-energy sweep went from 1.02 to 0.23 s on D22.
- `zero_T_didv_2D` and `didv_kmap` build the k-independent part of the slices once per call
  (`builder.PreparedSlices`): the non-multicell form of each 2D Hamiltonian, its prepared
  chain and a 1D template. A slice at k is a shallow copy of the template with the `kchain`
  matrices at k. They also decide `method="auto"` once when the two 2D leads are not both
  superconducting, since then no slice is, instead of extracting the pairing at every k.
- `create_leads_and_central_list` no longer copies the central Hamiltonians that are already
  non-multicell, since it only reads them, and stores the leads it gets from
  `get_no_multicell` without a second copy.
- `get_tmatrix` refused a block-diagonal central part, which is what `build` gives for two
  or more central cells. `get_smatrix` handles both forms, so the refusal is gone, and a test
  checks Tr(t t^dag) against `landauer`.
- `build_effective_hlist` called `get_surface_selfenergies` without importing it. The branch
  is reached only without selfenergies, which no caller does, so it never fired.

## The eviction of the cache

Past its limit the cache kept its first entries and nothing else. A sweep that is not repeated
(a field sweep, where each flux is a new lead) filled it with entries never used again, and a
later loop gained nothing. Evicting the oldest entries is worse: a loop over realizations visits
the same points in the same order at each pass, so it evicts every entry just before it is
asked for again. The cache now remembers the keys that did not fit, without their arrays. A key
that misses a second time belongs to a loop, and it takes the place of the oldest entries never
hit. A loop that comes after a sweep then replaces the sweep's entries from its second pass on,
and a loop bigger than the cache keeps what it stored in its first pass.

## What is open

- A lead given as a supercell is not reduced to its primitive cell. Detecting the period of a
  lead from its matrices is possible but was not built; the user passes the primitive cell.
- The cache lives in one process. A `pcall` pool or a cluster array job has one cache per
  worker, so a sweep gains from it only when one process visits the same (lead, energy,
  delta) more than once, for instance several disorder realizations or several magnetic
  configurations on the same energy grid.
- `get_selfenergy_batch` (the Keldysh route) does not go through the cache; Keldysh has its
  own energy-keyed caches.
- A central Hamiltonian built from the geometry, `g.get_supercell(L).get_hamiltonian()`, is a
  dense matrix below `limits.densedimension`. The round trip of `get_no_multicell` is gone, but
  the dense matrices are still copied by `Hamiltonian.copy`. The guide tells the reader to use
  the sparse `h.get_supercell(L)`.
- `get_central_heterostructure` (a 0d central region with leads at sites i and j) is still one
  dense block.
- A 2D junction still builds its 1D junction at every (k, E). Since 6 December 2026 the
  slices come from `builder.PreparedSlices`, see "The pass of 6 December 2026", so the
  rebuild is two copies of a lead Hamiltonian per slice and no longer fourteen. Building the
  1D junctions once per k for all energies was not tried: `quad` picks its k-points per
  energy, so only `imode="grid"` and `kdidv` could share them.
- The cache key hashes the lead matrices at every call. Remembering the hash per junction would
  save about 8% of a warm-cache `didv`, but has to see a lead modified in place.
- The Gamma square roots have a budget of their own, `sqrtm_cache_bytes = 1e8`, so they never
  push out a lead Green's function, which costs a decimation where they cost an eigh. On the
  grid of the maps (51 fluxes, 51 energies, two square roots per point, 340 MB) only the first
  part of the grid keeps its square roots; `set_lead_cache(True, sqrtm_bytes=4e8)` keeps them
  all.
- With a junction `delta` below 1.5e-7 the escalation stops at that delta, and near a state of
  the lead the old wrong answer can come back.
- Near a state of the lead the S-matrix is evaluated at a lead broadening of 1.5e-7, so the
  conductance there carries an error of up to 5e-5. Removing the pole of the end state from
  the selfenergy, which belongs to the cut and not to the junction, would avoid it, and was not
  tried.
