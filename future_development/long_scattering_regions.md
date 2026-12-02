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

The same junction on one core of a compute node, BLAS and numba at one thread, 51 energies,
errors against `didv` at `delta=1e-7`: supercell leads 1.03 s per conductance; primitive leads
0.032 s for `didv` and 0.022 s for `landauer` at `delta=1e-3`, with errors up to 0.40 and 0.46;
0.040 s and 0.030 s at `delta=1e-6`, with errors 3.8e-4 and 5.5e-4. The numba decimation
(`greentk.rg.use_numba`) gains 2 to 3% on a 64-dimensional lead. So the broadening, not the
cost, is what limits a map at `delta=1e-3`, and a small delta is now affordable.

After the change the two lead selfenergies are 71% of a `didv` at L=10 and 23% at L=160, which
is what the cache saves in a loop over disorder realizations.

## What is open

- A lead given as a supercell is not reduced to its primitive cell. Detecting the period of a
  lead from its matrices is possible but was not built; the user passes the primitive cell.
- The cache lives in one process. A `pcall` pool or a cluster array job has one cache per
  worker, so a sweep gains from it only when one process visits the same (lead, energy,
  delta) more than once, for instance several disorder realizations or several magnetic
  configurations on the same energy grid.
- `get_selfenergy_batch` (the Keldysh route) does not go through the cache; Keldysh has its
  own energy-keyed caches.
- Past its limit the cache keeps its first entries. A sweep where the leads change at every
  step (a field sweep, where each flux is a new lead) fills it once with entries that are never
  used again, and a later loop in the same process gets no hits. An eviction by lead, or
  clearing when the leads change, was not built.
- A central Hamiltonian built from the geometry, `g.get_supercell(L).get_hamiltonian()`, is a
  dense matrix below `limits.densedimension`, and `get_no_multicell` copies it several times
  in its round-trip check: 1.4 s at L=80 (1280 sites), against 0.01 s for the sparse
  `h.get_supercell(L)`. The guide tells the reader to use the second.
- `get_central_heterostructure` (a 0d central region with leads at sites i and j) is still one
  dense block.
- A 2D junction rebuilds and reslices its 1D junction at every (k, E) through `generate(k)`.
  This is linear in L, but its cost against the inversion was not timed.
