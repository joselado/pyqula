# The grid sum of chi and the RPA: review of 6 December 2026

This note records a review of the response functions and of the RPA
(`chi.py`, `chitk/chiAB.py`, `chitk/rpa.py`, `chitk/spinchi.py`,
`chitk/densitychi.py`, `chitk/pairchi.py`, `chitk/chijax.py`), what was
found, what the maintainer decided, and the new grid kernel
`chitk/gridchi.py` that came out of it. What is left open is at the end.

## What was found

Five things were confirmed with a calculation on the workstation.

- The pole finders `rpa_kernel_poles`, `rpa_kernel_poles_ops` and
  `rpa_kernel_ops` with `q=None` do not compute at Gamma, as the docstring
  said. They average the bare chi0 over the q of the k-mesh and dress it
  with V(Gamma). On a gapped two-site chain at `nk=20` the off-diagonal
  entry of chi0 at w=0 is 0.057 after the average and 0.155 at Gamma.
  The maintainer kept the behaviour and the docstrings now say what it is.
- `chiAB_q` with `T=0` raised `ZeroDivisionError`, from `beta=1/T` in the
  numba kernels. The maintainer chose step occupations with f'=0, the
  convention of `pairchi`. A degenerate pair then has no weight, so a metal
  at q=0 loses its Pauli term at T=0.
- `ij_mode="accelerated"` returned the full matrix of the 2x2 site blocks
  for `mode="trace"` and `"diagonal"`. It now refuses those modes.
- The sign of the Bloch phase of `interaction_at_q` is right, but
  `test_densitychi_convention.py` ran only at q=1/2, where V(q)=V(-q). At
  q=(1/3,0,0) V(q) gives the zero of the Hartree BSE charge mode (the
  smallest singular value goes from 7.3e-5 to 7.3e-6 when delta goes from
  1e-5 to 1e-6), while V(-q) stays at 4.2e-2. That q is now a case of the
  test.
- The local response diagonalized each k-point once per q: `get_chi` on
  the honeycomb at `nk=6` made 2592 calls to `eigh` for 36 k-points.

Read in the code and fixed: `chargechi_reciprocal` used the site index as
an orbital index on a spinful Hamiltonian, and transformed over the 2N
orbitals as if they were 2N positions; it now sums the orbitals of every
site. `chi_AB_RPA_scf` (no callers, and it dressed the N-site response
with the 2N spin-orbital `scf.v`) and the stub `chiABmap` are gone. The
mode error of `chiAB_q` named a mode "full" that does not exist; the modes
are now a registry, `chiAB.get_mode_names()`, read in any case.

## The grid kernel

`chitk/gridchi.py` is the Lindhard sum of `chiAB_q` with
`integration="grid"` and `imode="mesh"` on the CPU, for the modes
`"matrix"`, `"trace"` and `"diagonal"`. Three changes make it cheap.

- The bands at k come from one diagonalization of the mesh, a
  `simplexchi.MeshEigen`, the object the triangle integration already
  used. The k-mesh has no endpoint and H(k+G)=H(k), so for a q on the mesh
  the bands at k+q are those of the mesh reindexed (`mesh_shift`). The
  local response (`chiAB` with `q=None`, `chi_AB_RPA`, `chi_ops_RPA`, the
  local pair response) shares one MeshEigen over all its q. The q-path
  scans (`magnon_bands` on both routes, `plasmon_bands`, `get_qdos_iets`)
  share the k side and diagonalize only k+q. The products
  <a|A|b><b|B|a> do not depend on the phase of a state, and a degenerate
  multiplet is summed whole, so the reindexed bands give the same number.
- A site projector times a local operator has only the rows of its site,
  so the matrix elements cost 2 r n^2 per operator instead of 2 n^3
  (`simplexchi._sandwich`).
- The sum over the pairs that survive the cutoff `PAIR_TOL*delta`,
  gathered over a batch of k-points, is one matrix product per chunk,
  X[(i,j),p] D[p,w], as in `chijax` and `pairchi._accumulate`.

`chiAB_matrix` keeps its signature and is now this kernel at one k-point.
The adaptive integration, the GPU path and `ij_mode="accelerated"` keep
their own kernels.

### Memory

The maintainer asked for a guard, since fine k and q meshes are common.
The shared diagonalization is used only when the energies and the
eigenvectors of the whole mesh fit `simplexchi.max_memory_gb` (2 GB),
`gridchi.cache_fits`. A finer mesh is summed batch by batch, each batch
diagonalized at k and at k+q on its own, which is the old cost of the
diagonalizations with the memory of one batch. The bands at k+q of a q off
the mesh are never kept. A batch holds about 2^22 complex entries of
matrix elements (`gridchi._BATCH_ENTRIES`, 64 MB). The scans over a q-path
do not share the mesh under the process pool of `parallel.set_cores`,
which would pickle it into every task. `tests/chi/test_chi_grid_cache.py`
checks that the streamed and the cached sums agree.

### Measured

Old tree 9161b6df against the new one, 17 cases on the workstation (the
local, one-q, diagonal, sparse, 0d, Mermin, single-precision and per-
direction-nk responses, the dressed local responses on both routes, the
site and pair magnons, the plasmons and `get_qdos_iets`): 5e-14 relative or
better, and 1.4e-7 in single precision, the rounding of float32.

Timing on a Xeon Gold node of the cluster, 4 numba threads, BLAS at one
thread, the same node for both trees, twice each (the two repetitions
agree to 7%):

| case | old (s) | new (s) |
| --- | --- | --- |
| `get_chi()` local, spinless honeycomb, `nk=12`, 51 energies | 3.5 | 0.37 |
| one q, 54 spin operators, 18-site spinful cell, `nk=8` | 12.5 to 13.4 | 3.7 |
| `get_spinchi_full()` local, Neel honeycomb, `nk=8` | 2.6 | 0.23 |
| `get_magnon_bands()` site basis, `nq=12`, `nk=12` | 1.10 | 0.09 |
| `get_magnon_bands(method="pair")`, `nq=12`, `nk=12` | 0.8 | 0.48 |
| `get_spinchi_full()` local, pair basis, `nk=6` | 1.25 | 1.00 |

The largest difference between the trees in these runs is 4.5e-13
relative. The peak memory of the whole run is the same, 640 to 720 MB,
most of it the imports.

## What is left open

- The pair basis gains least, since its contraction (`pairchi._accumulate`)
  was already a matrix product and its band pairs are still built in a
  Python loop over k. Batching that loop is the next step there.
- The GPU path (`chijax.chi_matrix_kmesh_gpu`) used to diagonalize k and
  k+q at every q, and to build H(k) of the whole mesh at once, with no
  memory budget. Closed on 16 December 2026: it shares the mesh like the
  CPU grid and works under `chijax.max_memory_gb`; the measurements are in
  the December 2026 section of `documentation/gpu_porting_plan.md`.
- The triangle integration keeps the energies of the whole mesh in its
  MeshEigen whatever their size, as before this review; only its
  eigenvectors are under the budget.
- The RPA dressing used to form `inv(1 - V chi)` and a product at every
  frequency. Closed on 16 December 2026: `chitk/rpadress.py` does one
  batched solve, 1.1 to 1.6 times faster on the CPU at 32 to 512
  operators.
- Not measured: a mesh above the budget, where the batches diagonalize at
  k and at k+q, and cells above 36 bands.
