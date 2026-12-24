# A Krylov eigensolver of our own: reflection and plan, 29 November 2026

Stages 0 and 1 are built (29 November 2026, the section "Built: stages 0
and 1" below), and stage 2, the block solver as an option, is built and
passed its go/no-go (30 November 2026, "Built: stage 2"). The maintainer
then agreed to keep ARPACK with the check as the default, the block solver
opt-in and stage 4 unbuilt (the decisions at the end). A test written after
that found a shift on a level up to rounding to fail with ARPACK too; it is
repaired ("A level on the shift up to rounding", in stage 2). The same day
the maintainer asked for stage 4 after all, the Chebyshev filter with a GPU
kernel. It is built as a third opt-in solver ("Built: stage 4"), and ARPACK
with the check stays the default. On 16 December 2026 the maintainer asked
for the method with two Chebyshev expansions, DACP. It is the fourth opt-in
solver ("Built: stage 5"), faster than ARPACK for hundreds of states. The
question was whether pyqula should write its own
Arnoldi routines instead of calling ARPACK through scipy, so that the ARPACK
problems can be dealt with inside the package and newer algorithms can go in.
This file has the answer, the measurements behind it, and a staged plan for
the implementer.

## The answer in short

1. **There is a live wrong number, and it is worse than the records say.**
   `h.get_bands(num_bands=...)` and every other partial diagonalization
   return the wrong set of levels when a wanted level is degenerate: copies
   of the level are missing and levels further away come back in their
   place, with no error and no warning. On pristine supercells at symmetric
   k-points the bands are off by 0.2 to 1.0 t. At the looser of the two
   tolerances the package uses it happened in 40 of 40 start vectors, in
   each of the three cases tried.
2. **The cheapest repair is not a new solver.** ARPACK at `tol=0` with a
   Krylov space of `4k` vectors gave the right levels in every case
   measured, up to N=3600. That, one entry point for all the call sites,
   and an independent check that no copy was missed, is stage 1. It is
   small and should be done whatever is decided about the rest. The check
   flagged 76 of 76 wrong results with no false alarm in 84 right ones,
   and costs about as many solves as ARPACK itself.
3. **A solver of our own makes sense, but as a Hermitian block
   thick-restart Lanczos, not as a port of ARPACK's Arnoldi**, and its gain
   is correctness and control, not speed. A 70-line prototype with locking
   returned the right levels wherever ARPACK failed, at 0.8 to 2.3 times
   the linear solves of ARPACK at `tol=0`, with its check inside. That is
   no more than ARPACK plus the separate check of stage 1. A plain block
   without locking is not enough: it stalled inside a 30-fold level.
4. **Speed does not come from the Krylov loop.** In 3D the sparse LU is 75%
   of the time and all of the memory, and in 2D the loop is 40% of one
   second. New capability (larger 3D systems, a device) would come from a
   polynomial filter that needs no factorization, built on the Chebyshev
   kernels the package already has. That is a later stage with its own
   deciding measurement, and by the estimate below it does not pay at the
   sizes pyqula runs today.
5. **A true Arnoldi solver, for non-Hermitian matrices, is not worth
   building.** Five call sites use `eigs`. They share the wrong number (20
   of 20 start vectors at `tol=1e-8` on a supercell with a uniform loss)
   and the same settings repair it (0 of 20 at `tol=0`), so they get the
   settings of stage 1 and no solver of their own.

## Built: stages 0 and 1

What went in, against the plan below.

- **Stage 0.** `tests/bandstructure/test_num_bands_degenerate_levels.py`
  (7 k-points on the honeycomb 9x9, triangular 6x6 and square 8x8 spinful
  supercells) and `tests/algebra/test_degenerate_levels_sparse.py`
  (`smalleig`, and the occupied states of `occstates` for the "below"
  selection). All 15 failed on the source before stage 1 and pass after it.
  The rows of `occupied_states` are bra vectors `<v|`, which a test that
  computes `<v|H|v>` from them has to conjugate first.
- **The entry point** is `algebra.partial_eigh(m,k,sigma=None,
  which="nearest",solver=None,return_eigenvectors=True,v0=None,check=None)`,
  a thin wrapper of `algebratk/krylov.py`. The selections (`nearest`,
  `below`, `above`, `lowest`, `highest`) and the solvers (`arpack`,
  `dense`) are registries, and their error messages list the names from
  them. Every key of a selection is a monotonic function of ARPACK's order
  on `1/(e-sigma)`, so a Ritz value and a level are compared through it.
  `k>=n-1` goes to the dense diagonalization.
- **The settings.** ARPACK runs at `tol=0`, with `ncv=min(n,max(4k,2k+1))`
  (not `n-1`: at `k=n-2` that gives `ncv=k+1`, which `eigs` refuses) and
  `maxiter=max(10000,10n)`. Since bug audit 12 the space has at least 20
  vectors, ARPACK that does not converge gets more states first, and a
  level on the moved shift up to rounding moves it once more (see
  "Repaired after bug audit 12" below). The factorization is ours, handed to ARPACK as
  `OPinv`, and the check reuses it. A shift exactly on a level (a zero
  pivot, `RuntimeError: Factor is exactly singular`) is moved by `1e-12`
  and then `1e-9` times the norm, and only then raises. The zero level of
  the 6x6 honeycomb supercell at Gamma, which is zero only up to rounding,
  is such a case: SuperLU finds a zero pivot there, and the shift is moved
  to 3e-12. (This bullet said at first that it factorizes without
  complaint; the trace of stage 2 showed otherwise.)
- **The check** is a thick-restart block Lanczos with a seeded random block
  of 4, on the shift-invert operator restricted to the space orthogonal to
  the states returned. It ends in three ways. (1) A state is missing as soon
  as the leading Ritz value outside beats the k-th state returned by the
  margin. A Ritz value lies inside the spectrum, so this proves it,
  converged or not. (2) The cheaper end of "Not measured": nothing is
  missing when that Ritz value, plus its residual, is behind the k-th
  state. (3) Otherwise, nothing is missing when the energy of the leading
  pair is known to the margin. The margin is `1e-6` relative to the
  distance of the k-th state to the shift, plus a floor of `1e-10` times the
  norm, so that the copies of a level on the shift tie and are not missed
  states. Convergence is measured in energy, `r/(|theta|(|theta|-r))`, not
  in `theta`. A first version that measured it in `theta` ran its 200
  restarts on a shift on an 8-fold level, where `theta` is 1e15 and never
  settles. A missed state means one more solve for `2k` states, and if
  the check fails again a `PartialDiagonalizationError` (a `RuntimeError`)
  that names the energy. If the check does not end in its 200 restarts,
  it warns and returns the states unchecked. The check is on by
  default, `krylov.set_check(False)` switches it off, and `check=` sets
  it for one call.
- **Routed** through the entry point: every site of the first three classes
  of "The call sites" below, and also `bandstructure.smalleig` (a second copy,
  now a wrapper of `algebra.smalleig`, used by `ldos.py`). The `eigs`
  sites go through `krylov.eigs`, which has the same settings and a seeded
  start vector, and no check. The spectral bounds stay on ARPACK
  (`spectrum_bottom` keeps its own `tol=1e-5`).
- **`smalleig`** catches only `ArpackError` and
  `PartialDiagonalizationError`, warns with the cause, and then returns
  the `numw` nearest states of the dense diagonalization. Before, a bare
  `except:` printed "Switch to dense" and returned every state. A `numw`
  larger than the dimension is clamped to it, since callers relied on
  that fallback for it (the Fermi surface of a 4-orbital sparse
  Hamiltonian asks for 20 states). `total_energy` with `nbands` clamps
  its `4*nbands` the same way. `partial_eigh` itself refuses `k>n`.
- The whole suite on one core, after these changes: 5265 passed and 11
  failed. Two failures were the `k>n` cases above and pass after the
  clamp. Four are the thread-count tests that fail under the one-core
  cap. Five, in `tests/chi` (`test_magnon_bands`, three in
  `test_pairchi_gpu`, `test_spinchi_rotation[True]`), fail identically on
  the source before stage 1, so they are not from it.

### The go/no-go of stage 1

Five matrices (the three supercells above, and the honeycomb 30x30, N=3600,
and the square 40x40, N=3200, at a generic k), "nearest" and "below", one
pinned core.

- `partial_eigh`, 40 start vectors each: 0 wrong sets in 400 runs, and
  the second solve was never needed. Mean ARPACK solves: 57 to 291. Check
  solves: 32 to 49 with the cheaper end, against 32 to 192 when the leading pair
  is converged instead.
- The check on ARPACK results made wrong on purpose (`algebra.arpack_eigh`
  at `tol` 1e-5, 1e-8 and 0, default `ncv`, 20 start vectors each): it
  flagged 360 of 360 wrong sets and none of 239 right ones, with both ends.
  That includes the 30-fold level and "below", which measurement 2b did not
  cover. One run of raw ARPACK at `tol=0` with the default `ncv` and
  `maxiter` raised `ArpackNoConvergence` on the 30-fold level, and a rerun
  with the same start vectors did not. Why was not looked at.
- Wall time of one call, k=12 and k=20 (best of 2):

  | | old (`tol=1e-8`) | `tol=0`, `ncv=4k` | with the check |
  |---|---|---|---|
  | honeycomb 30x30, Gamma, N=3600 | 0.04 s | 0.08 s | 0.10 s |
  | honeycomb 150x150, generic k, N=45000 | 1.30 s | 1.70 s | 2.48 s |

  So a partial diagonalization now costs 1.9 to 2.5 times what it did,
  and the check is a third of the new time at N=45000. The remaining
  overhead of the check is the orthogonalization of a basis of 32 vectors
  of length 45000 in numpy. Conjugating the narrow block instead of
  copying the basis took it from 0.95 to 0.78 s.

### What users see change

- The numbers of `get_bands(num_bands=)`, `lowest_bands`,
  `get_eigenvectors(numw=)`, the ARPACK LDOS (`ldos0d_wf`, `ldos_arpack`,
  `ldos_finite`, the sparse `ldos_waves`), the sparse DOS, the sparse gap
  routines, the `lowest` Fermi surface, the total energy with `nbands`,
  the eigenvalues of a junction's central part, the band window of
  `kubowindow` and `ultracell` `nearest_eigenstates` change wherever a
  level was cut, which is the repair. So do the occupied states of the
  sparse topology routines (`max_waves`).
- The non-Hermitian bands with `num_bands`, the `robust` ARPACK LDOS and
  the effective eigenvalues of a junction run at `tol=0` with `ncv=4k` and
  a seeded start vector.
- The keyword `tol=` is gone from `ldos0d_wf`, `ldos_arpack` and
  `algebra.smalleig`. None of them takes `**kwargs`, so passing it raises
  Python's own `TypeError`. Nothing in `examples/`, the notebooks, the
  guide or the tests passed it.
- The module constants `algebra.arpack_tol`, `algebra.arpack_maxiter`,
  `bandstructure.arpack_tol` and their copies in five other modules are
  gone.
- A partial diagonalization takes about twice as long.

## Built: stage 2

The maintainer answered the report of stage 1, which listed stages 2 to 4
as waiting on decisions 3 to 6, with "go ahead" (30 November 2026). That
was read as stage 2 as the plan describes it: the solver of our own in
numpy and scipy (decision 3, the option the plan argues for), opt-in, up
to its go/no-go. It does not cover the default (stage 3), stage 4, numba,
or PRIMME, which was neither installed nor compared (decision 5 stays
open). The thick restart follows Shimizu et al., arXiv:1902.02064
(its Algorithm 4, read from the TeX source).

- **The solver** is `solver="block"` of `algebra.partial_eigh`
  (`krylov._block` and `krylov._block_lock`). ARPACK stays the default,
  through a module switch `krylov.default_solver = "arpack"`. It is a
  thick-restart block Lanczos on the shift-invert operator (or on the
  matrix, for the edges), with preallocated `Q` and `AQ = op(Q)`, the
  projected matrix `Q^dagger AQ`, locking in order from the top, restarts
  that keep the leading Ritz vectors and expand with the residuals of the
  leading pairs that have not converged, and the probe at the end. The
  probe is the check of stage 1, `_missing_state`, unchanged: a fresh
  random block outside the locked states. Each state it finds is locked
  in a new round, and the probe runs again. For this solver the check and
  the `2k` second solve of the ARPACK path are not run, since the probe is
  the check. The energies and vectors come from a last Rayleigh-Ritz with
  the matrix itself, and the largest residual `|m v - e v|` is kept in
  `krylov._stats["block_residual"]`. When `block_maxrestart` (2000
  restarts) or `block_maxprobe` (50 rounds of the probe) run out it raises `PartialDiagonalizationError`, so the dense
  fallback of `smalleig` still works. The probe always runs:
  `check=` and `set_check(False)` switch off the check of ARPACK only.
  With the probe off, a first version returned the wrong set in 15 of 20
  runs on the honeycomb 9x9. The dense path (`solver="dense"`, or
  `k>=n-1`) selects with the same moved shift as the other two solvers
  (see "A level on the shift up to rounding" below).
- **The settings**, from a sweep on the 2D N=45000 case and the five
  degenerate cases of measurement 2: a block of 2 vectors, a basis of
  `max(4a, a+4b)` vectors for `a` states still wanted, `max(a+b, ncv/2)`
  kept at a restart, and a lock at a residual `|m x - e x|` of `1e-10`
  times the norm of `m`. At equal settings a block of 4 took 0.9 to 1.5
  times the solves of a block of 2, and 1.2 times on the 2D case. A basis
  of 5a made the 2D case faster (132 solves instead of 171). It made the
  degenerate ones slower: in 10 runs on the honeycomb 30x30 the probe
  found 18 and 34 missing states. So 4a it is. Adding a fresh random
  vector to the block at each lock lets more copies of a level in. At
  these settings it cost nothing on the 2D case (171 solves either way),
  but 235 against 160 solves on the honeycomb 30x30 and 215 against 162 on
  the square 8x8 "below", so it was taken out.

Five things the prototype and the plan did not have are listed below,
each found by a failure. A sixth, that the probe runs with the check off,
is in the first bullet above. That one and the last item below came from
a review after the go/no-go.

- **The lock is on the residual of `m`, not of the operator.** With the
  shift on a level the computed solve is not Hermitian inside the level
  (its eigenvalues are 3e11, and the two blocks of `Q^dagger AQ` differ by
  4e6). A Ritz pair of the operator never reaches a small relative
  residual there, while every vector of the level is an eigenvector of
  `m`. For the same reason both blocks of `Q^dagger AQ` are computed and
  averaged, rather than one being filled from the other. With one filled
  from the other the zero level of the 6x6 honeycomb supercell stalled at
  residuals of 2e-6.
- **A restart recomputes `X^dagger AX` for the kept vectors.** It does not
  reuse their Ritz values on the diagonal. After that level is locked, the
  kept image `AX = AQ S` still carries a rounding error of eps times 3e11
  (7e-5), so in that case the operator is applied to the kept vectors
  again. Without both, the levels at -1 and +1 stalled at a residual of
  5e-5, with Ritz values above the spectrum.
- **A third pass of Gram-Schmidt, when a column lost most of its norm in
  the projection.** Without it a converging basis lost its orthogonality,
  and a spurious Ritz value at -1.629982, between the 30-fold level at
  -1.63 and zero, sat at the top for ever. That is the stall of the
  prototype on the 30-fold level. The pass costs 10% of the 2D time when
  it is always on, and is only run when needed.
- **A shift exactly on a level is moved to the side asked for**: up for
  "below" and "nearest", down for "above". The selection and the check use
  the moved shift. Before, with ARPACK too, `which="below"` on the zero
  level of that supercell returned 4 of its 8 copies and 8 of the level
  at -1, instead of 8 and 4: the copies at +1e-16 counted as above the
  original shift and were dropped after the solve. This is a repair of
  stage 1 as well. A level at the Fermi energy is an occupied one for the
  "below" of `occstates`. The shift was then moved only on a zero pivot;
  it is now always moved (next section).
- **The room of the basis follows the complement, which shrinks with each
  lock.** It was fixed when the solve started. On matrices of dimension
  26 to 48 with many degenerate levels, 14 of 675 runs then did not
  converge: the basis filled the space left, and the orthogonalization
  returned columns of rounding noise. After the fix the same 675 runs
  were all right. `test_block_solver_on_small_matrices_with_ties` holds
  it.

### The go/no-go of stage 2

- **The five degenerate matrices, 40 start blocks each, "nearest" and
  "below":** 0 wrong sets and 0 failures to converge in 400 runs. That
  includes the 30-fold level of the triangular 6x6 (N=72, a basis of 56
  out of 72), which were the two defects of the prototype. The block
  solver, probe included, took these mean solves, against ARPACK plus the
  check in brackets:
  - honeycomb 9x9: 323 (337) and 353 (333);
  - triangular 6x6: 88 (89) and 88 (94);
  - square 8x8: 114 (107) and 162 (158);
  - honeycomb 30x30: 160 (179) and 164 (178);
  - square 40x40: 112 (111) and 162 (171).

  Over the 40 runs on the honeycomb 9x9 the probe found 48 and 88
  missing states, and the next rounds locked them. There the block of 2
  is far smaller than the 8-fold level. On the honeycomb 30x30 it found
  one. The numbers are the same after the two fixes of the review. The
  largest residual `|m v - e v|` was 4.5e-10.
- **Wall time**, k=20 at sigma=0.21, best of 3, interleaved, on one core:

  | | N | LU | ARPACK + check | block |
  |---|---|---|---|---|
  | 2D honeycomb 150x150, generic k | 45000 | 0.39 s | 3.27 s, 170 solves | 3.34 s, 171 solves |
  | 3D cubic 22^3, generic k | 10648 | 5.47 s | 8.07 s, 113 solves | 7.74 s, 112 solves |

  So 1.02 and 0.96 times ARPACK with the check, against the go/no-go of
  1.5. The levels agree to 6e-16. In numpy, without numba. These were
  timed before the two fixes of the review. Neither changes what runs at
  these sizes: the probe was on, and the basis is far smaller than the
  complement.
- **The suite with the block solver as the default.** A scratch pytest
  plugin, not committed, set `krylov.default_solver = "block"`. With it,
  `tests/algebra`, `bandstructure`, `spectrum`, `dos`, `fermisurface`,
  `topology`, `ldos`, `ultracell`, `conductivity`, `transport` and
  `nonhermitian` ran on one core with `-W error::UserWarning`. The result
  was 1540 passed and 3 skipped, with 278 calls of the block solver.

The tests are in `tests/algebra/test_partial_eigh.py`:
- the whole levels for 10 start blocks on the three degenerate supercells;
- the agreement with ARPACK for every selection;
- the shift on the 8-fold level for each side, with both solvers;
- the shift exactly on a level.

- the probe with the check off;
- random Hermitian matrices of dimension 12 to 60 with many ties.

Each one asserts that the block path ran, since the dense diagonalization
would pass the same checks.

### Small matrices and the shift on a level, 24 December 2026

`krylov.default_solver` is None now, and `partial_eigh` picks the solver by size: dense for a
matrix of dimension n up to 160+10k for k states, at most 1300, and ARPACK above. The measured
crossover is near n=200, 260, 460, 800 and 1200 for k=4, 10, 30, 60 and 100. The shift on a level
of many copies, which the block solver did not finish and where the vectors of ARPACK had a
residual of 1e-4, is closed for both. One case is slower: `which="below"` with the shift 1e-9
below a flat band takes 2.5 s and took 0.25 s. The measurements are in `bug_audit_15.md`.

### A level on the shift up to rounding

The maintainer agreed to the recommendation after the go/no-go: "ok, go
ahead with your recommendation" (30 November 2026). Part of it was a test
of levels with more copies than the block, with the shift on the level.
That test found a failure of the default path, not of the block solver
alone. The repair below is the consequence of that test. It was not a
decision of the maintainer.

- **The failure.** A level on the shift up to rounding, 1e-15 of |m| away
  and not exactly on it, gives SuperLU no zero pivot. So the shift was not
  moved, and the level sat at 1e15 in the inverse. The test used random
  complex Hermitian matrices of dimension 102, with levels of 30, 12, 8,
  5, 3 and 2 copies and 40 other levels. There were 12 matrices, the
  shift on the 30-, 12- and 8-fold levels, k = 4, 14 and 34, and the three
  selections: 324 runs. ARPACK with the check raised in 152 of them (143
  times the check, 5 no convergence, 4 vectors that do not span an
  invariant subspace). In 16 more it returned the level split by the sign
  of its rounding. The same happens in a real Hamiltonian: an onsite
  energy added as 0.1 and then 0.2 puts the 8-fold level of the honeycomb
  6x6 supercell at Gamma at 0.30000000000000004, and `sigma=0.3` then
  failed for "below" and "above".
- **The repair.** The shift is always moved by `shift_move = 1e-12` of
  |m|, toward the side asked for, and the dense path selects with the same
  moved shift. That is the move a zero pivot already had, so a level within
  1e-12 of |m| of the shift counts as on the side asked for, as before. With
  it ARPACK passed all 324 runs. The 400 runs of the go/no-go gave the same
  result, 0 wrong and 0 failures, and the solves moved by a few percent at
  most.
- **What it leaves to the block solver.** With the move, the block solver
  raised `PartialDiagonalizationError` in 33 of the 324 runs. Most were
  with k smaller than the level (k=4 on the 30-, 12- and 8-fold levels),
  where the residuals |m x - e x| of the copies stopped at 1e-6, against a
  tolerance of 1.6e-9. On the honeycomb 9x9 and the triangular 6x6 with
  the onsite added as 0.1 and 0.2 it raised in some cases too, where ARPACK
  did not. None of these is a wrong set: each one raised. (The sweep of
  18 December 2026 found wrong sets with no raise, all with 4k >= n, where
  the basis is the whole space and every pair was locked with no residual
  test. Such a call now goes to the dense path, and a returned state with
  a residual above 1e-3 of |m| raises, `bug_audit_13.md`, B2.)
  A move of 1e-10
  of |m| gave 0 failures of 216 runs, but a move of 1e-8 gave 19, so it is
  not only the conditioning, and the cause is not understood. This is a
  known limit of the opt-in solver, and one more reason why it is not the
  default.

Tests in `tests/algebra/test_partial_eigh.py`:
- the honeycomb 6x6 case with the onsite added as 0.1 and 0.2, with ARPACK
  and with the dense path;
- two of the random matrices, with ARPACK.

They fail without the move (5 of the 7). "Nearest" passes either way, and
asks for k=8, the level alone: the levels around it are at the same
distance on both sides, so a larger k has no single answer.

On another machine (numpy 2.4.6, scipy 1.18.0, MKL) the block cases of
`test_a_shift_on_an_8_fold_level_on_each_side` raise for "nearest", and at
one thread for "above" too, so their outcome depends on rounding. They are
marked `xfail`, not strict, limited to `PartialDiagonalizationError`. The
ARPACK cases stay strict.

## Built: stage 4

The maintainer reversed decision 6 on 30 November 2026, after stage 2:
"implement after the chebyshev filter, and make sure it works in gpu". A
Fable agent chose the design from the two papers, read from their TeX
(Pieper et al., arXiv:1510.04895, and Li, Xi, Vecharynski, Yang and Saad,
arXiv:1512.08135). An Opus session built it, and a second Fable agent
reviewed the code.

- **The solver** is `solver="chebyshev"` of `algebra.partial_eigh`
  (`krylov._chebyshev`, with the filter in `algebratk/chebfilter.py` and
  the device kernel in `algebratk/chebfilterjax.py`). It needs no
  factorization. It is opt-in, no call site is routed to it, and ARPACK
  with the check stays the default.
- **The window.** The k states asked for become a target window of radius r
  around the moved shift, or from an edge of the spectrum for "lowest" and
  "highest". At first r is set so that a KPM count puts k+max(4,k/4) states
  inside. The window widens when the k-th converged state is not inside it
  by the margin of the check of stage 1.
- **The filter** is the Chebyshev expansion of the window, damped by the
  Lanczos kernel (mu=2) and normalized to a maximum of 1, on the matrix
  rescaled by its Gershgorin interval. The coefficients printed in the
  paper have the overall sign flipped. With theta = arccos(x) they are
  c_0 = (theta_lo-theta_hi)/pi and
  c_n = 2(sin(n theta_lo)-sin(n theta_hi))/(pi n). The degree starts at the
  rule of the paper, 6.23 over the angular margin of the search interval.
  It then grows until |p| outside the search interval is below 1e-2 of its
  minimum in the window, which is the damping factor of the paper.
- **The block** has three times the target states, and at least 24
  vectors. Each pass filters it, orthonormalizes it and makes a
  Rayleigh-Ritz with the matrix itself. As in ChebFD, only the pairs in the
  window have to converge, to a residual |m v - e v| of 1e-10 of |m|.
- **The cover.** The block covers the window when at least max(2, NS/16)
  Ritz values have |p| below 0.1 of the window. A state of the window then
  gains at least a factor 10 per pass. So a pair of the window that gains
  less than 3 in one pass, with a residual above 1e-5, is a ghost, and it
  is left out. A ghost is a mixture of states far apart whose energy falls
  in the window. A block that does not cover grows by 1.5, at most 8 times.
- **The probe** is the check of stage 1 with p(m) in the place of the
  shift-invert solve. A block Lanczos runs on p(m) outside the whole block,
  and a Ritz value that reaches the minimum of p in the window is a missed
  state. The cover gives it a gap of 10.
- **The count** uses the Jackson moments of 8 random vectors, 2048 of
  them at first. The moments double while the margin of the search
  interval is below four times their resolution, up to 2^15.
- **The device.** The jax kernel uses the ELL form of
  `kpmtk/pairmomentsjax.py`. The degree and the coefficients are traced, the
  coefficients padded to a power of two, so one compiled kernel serves a
  bucket of degrees. It routes on `gpu.get_gpu()`. `eigh_prec="single"`
  runs the passes in single precision on the device and finishes them in
  double, so the answer does not change. The CPU kernel is numba, double
  only, and refuses single precision.
- **Limits.** With fewer than k states on the side asked for ("below" near
  the bottom of the spectrum) it raises, where the dense path wraps around
  to the other side. It also raises after 8 windows, 8 probes or 8 growths
  of the block. A block that reaches the dimension of the matrix goes to
  the dense diagonalization, and only below `algebra.maxsize`.

### Defects found by failure

Each one was found by a measurement or a test, and is repaired.

1. The search interval was counted in rescaled units by a count that takes
   energies. The degree came out several times too low.
2. The degree rule of the paper alone fits a window about as wide as its
   margin. For a narrow window in a dense spectrum it gave a degree of 20
   to 25 at n=1000, a filter 15 times wider than the window, with 300 of
   1000 states above half its peak. Hence the damping criterion.
3. The design asked every pair with p above half the window minimum to
   converge. Those of the flanks converge slowly, and a solve at n=1000
   took 29 passes. Only the window pairs converge now.
4. With a level larger than the block on the shift, a rule that narrowed
   the window did so until the cap of windows. No window can hold fewer
   states than the level, so the window narrows now only when that takes
   states out.
5. The cover was first measured at |p| below the value outside the search
   interval. The directions beyond it mix the states just outside, their
   Ritz values sit at its edge, and the block grew in every case.
6. A rule that put a pair in the window when its residual reached it caught
   ghosts with a residual of 0.7 and grew the block to the dimension.
7. For 20 states of the 3D lattice at n=10648 the margin was 0.003 rad,
   about the smearing of 2048 moments. The block of 75 held no Ritz value
   below a tenth of the window, and the solve took 14 passes instead of 4.
   Hence the refinement of the count.

The review found the first defect too. It also found a rule for the size of
the block written in the angle, which grows the block linearly with n
across a gap or from a loose Gershgorin bound. The rule is now in states.
It also found the uncapped growth, the dense exits without a size guard, a
rescaled matrix kept in single precision, and a window over the whole
spectrum that asked for an infinite degree. Several of its tests also
passed through the dense path. Every test of the solver now asserts that
the call ended in the filter.

### Measurements

- **The kernels.** The numba and the jax kernels agree with the exact filter
  V p(Lambda) V^dagger X to 1e-15 in double precision and 1e-6 in single.
- **The tests**, 49 in `tests/algebra/test_partial_eigh_chebyshev.py`:
  - whole levels on the three degenerate supercells for three seeds,
    including the 30-fold level;
  - every selection against the dense path and against ARPACK;
  - random matrices with levels of 30, 12 and 8 copies, with the shift on
    them, for k = 4, 14 and 34;
  - a level larger than the block, and a shift on a level up to rounding;
  - a symmetric spectrum at zero, a real matrix, a shift in a gap, and the
    scale of the matrix, which changes no pass;
  - the probe against a block with one state of the window removed, a copy
    of the level on the shift and the state at the edge, for five seeds;
  - the kernels, the column chunks, the compiled buckets, the count and
    the plan;
  - the precision keyword, too few states on the side, and the cap.
- **Where the time goes**, on an RTX A2000 12 GB, a consumer card whose
  double precision is a small fraction of its single: the filter calls are
  92% of a solve and the probe 5%. The filter runs at 1.5 ns per row,
  column and step in double precision on the card, and at 1.5 to 2.0 ns on
  six performance cores with 12 threads. That is about 44 GFLOP/s on the
  card.
- **Time against ARPACK with the check**, on the 3D cubic lattice with
  twisted boundaries, sigma=0.21, on the same card and cores. Every run
  returned the exact levels, to 3e-15. The filter times at n=4096, and the
  two card times of the k=20 row at n=10648, are the code as committed.
  The other filter times are an earlier version, before the refinement of
  the count, which took 5 to 26 passes. The times of ARPACK and of the LU
  do not depend on the filter.

  | n | k | card, double | card, single | numba, CPU | ARPACK + check | LU |
  |---|---|---|---|---|---|---|
  | 4096 | 20 | 4.0 s | 3.8 s | 3.9 s | 1.7 s | 0.4 s |
  | 4096 | 200 | 8.5 s | 9.2 s | 10.2 s | 15.8 s | |
  | 10648 | 20 | 44.5 s | 40.8 s | 47.5 s (earlier) | 6.5 s | 3.3 s |
  | 10648 | 200 | 36.5 s | 40.3 s | 50.8 s | 44.3 s | |
  | 27000 | 20 | 248 s | 205 s | | 24.8 s | 15.0 s |

  The peak memory of the filter was 1.2 to 2.6 GB, against 0.2 to 1.7 GB
  for ARPACK, and 2.5 GB for the LU alone at n=27000.

So, at these sizes:
- ARPACK with the check is 2 to 10 times faster for 20 states.
- The filter is faster for 200 states, by 1.9 at n=4096 and by 1.2 at
  n=10648.
- On a consumer card the device gives nothing in double precision.
- Single precision gains at most 1.2, because the passes have to finish
  in double.

The refinement of the count roughly halved the filter work at n=10648, k=20
(1.44e6 filter columns times degree, against 2.43e6). The wall time stayed
at 44 s, since the degree doubled and the host work weighs more. That
split was not measured.

### Not measured

- The deciding measurement of stage 4: the 3D case at n=1e5, the memory and
  the time of the LU against the filter, for 20 and 200 states. The runs
  were stopped before it.
- A data-centre card, whose double precision is at full rate. The cluster
  was down that day.
- The split of the time between the filter, the count and the host work
  after the refinement of the count.
- Any comparison with EVSL or ChASE.

## Built: stage 5, two Chebyshev expansions (DACP)

On 16 December 2026 the maintainer asked for the method that uses the
Chebyshev recursion twice to find many eigenvalues, Guan and Zhang,
arXiv:2011.02107, "go ahead" and then "keep working". It is built as
`solver="dacp"` of `algebra.partial_eigh`, in `algebratk/dacp.py`. It is
opt-in, and ARPACK with the check stays the default.

- **The idea.** The filter of stage 4 has to converge each state, so every
  pass costs the block times the degree. Here the filter only has to remove
  the rest of the spectrum. A second recursion, T_x(m) applied to the
  filtered vectors at orders x spaced by 2 pi over the angular width of the
  window, then gives as many independent vectors as states in the window.
  One Rayleigh-Ritz in that space gives all of them. The number of products
  is roughly D p/2, with D the states to resolve and p the spacing of the
  orders, so it is nearly independent of k.
- **What differs from the paper.** The paper keeps moments only and takes the
  eigenvalues from a generalized problem, with errors up to 9e-7 in our
  test with its settings. We store the basis, which costs memory, and get
  the eigenvectors and levels exact to rounding. The window is around any
  energy. The filter is stronger, a gain of exp(28+log(n)/2), since the
  leakage of the states outside limited the residuals.
- **Degenerate levels.** A block of b vectors can return at most b copies of a
  level. The converged states are locked, the block doubles, and a check
  with fresh filtered vectors looks for what is missing, until it finds
  nothing.
- **The window** is the cheapest of a few, from a KPM count of the states. It
  can be wider than the k states asked for.
- **Dense exit.** A basis that reaches half the dimension goes to the dense
  path, below `algebra.maxsize`, and raises above it.
- **Reference code.** pyDACP (BSD, the Kwant group) has the eigenvalues only.
  On the same 60 levels at n=2744 it took 1.16e5 products with an error of
  5.5e-8, against 1.4e4 to 2.0e4 products and 5e-15 here.
- **The option** `solver=` goes through `h.get_bands(num_bands=...)`,
  `h.get_ldos(num_bands=...)`, `h.get_eigenvectors(numw=...)`,
  `waves.get_waves` and `algebra.smalleig`.
  `krylov.set_default_solver("dacp")` reaches every other call.

### Defects found by failure

1. A single round returned only as many copies of a level as the block.
   Hence the locking.
2. The residuals stopped at 1e-6. The first guess, the overlap matrix,
   was wrong. The cause was the leakage of the filter.
3. A level on the shift gave a very narrow window and 1.4e7 products. The
   window is now chosen by its cost, so it can be wider.
4. One pair just above the tolerance started a new round for nothing. A
   short filter pass on such pairs repairs them ("polish").
5. Where part of the window is empty, at the edge of the spectrum or
   around a gap, the number of states underestimates the orders needed.
   The size of the basis now follows the largest density per angle in the
   window, at most twice the average one.
6. Orders adapted to the edge of the spectrum were tried and gave no gain.
   They were removed.
7. Found on 18 December 2026 (`bug_audit_13.md`, M1). With the shift
   outside the interval of the spectrum, the window, its resolution and its
   widening were measured from the shift and saw nothing. Three states
   nearest to a shift at -50, next to a level of 50 copies, took 2.5e8
   products in the first round, against 4e4 as the lowest states. The shift
   is now replaced by the nearer end of the interval inside the solver.

### Measurements

Every case below gave the exact levels, to 1e-14 or better inside the
spectrum and to 2e-12 at its edge. The times are a
first look on a shared six-core workstation with 4 threads, not a benchmark.

On the 3D cubic lattice with twisted boundaries, sigma=0.21, and on the
square lattice:

| lattice | n | k | dacp | ARPACK + check | products of dacp | memory of dacp |
|---|---|---|---|---|---|---|
| 3D | 10648 | 20 | 3.7 s | 6.8 s | 6.0e4 | 0.7 GB |
| 3D | 10648 | 200 | 3.6 s | 39.5 s | 5.5e4 | 0.9 GB |
| 3D | 10648 | 1000 | 18.5 s | | 6.0e4 | 3.0 GB |
| 3D | 27000 | 20 | 21.3 s | 21.9 s | 1.6e5 | |
| 3D | 27000 | 200 | 16.5 s | 98.8 s | 1.4e5 | |
| 3D | 27000 | 1000 | 40.4 s | | 1.6e5 | 6.0 GB |
| 3D | 97336 | 200 | 207 s | | 5.7e5 | 6.9 GB |
| 3D | 97336 | 1000 | above 10 GB | | | |
| 2D | 10000 | 20 | 3.3 s | 0.7 s | 6.0e4 | |
| 2D | 10000 | 200 | 3.2 s | 22.0 s | 5.4e4 | |
| 2D | 40000 | 20 | 37.2 s | 4.5 s | 2.1e5 | |
| 2D | 40000 | 200 | 43.7 s | 56.0 s | 4.0e5 | |

The filter of stage 4 took 1.0e6 to 1.2e6 products for 20 and 200 states at
n=10648, against 5.5e4 to 6.0e4 here. So, at these sizes:
- dacp is the faster one for 200 states, by 2 to 11 times in 3D, and in 2D
  at n=10000.
- For 20 states ARPACK is as fast or faster, 5 to 8 times in 2D.
- The products barely change from k=20 to k=1000. At k=1000 the time is in
  the QR of the basis.
- The levels at the edge of the spectrum, 1 to 60 of them at n=27000 in 3D
  and n=16200 on the honeycomb lattice, took one round and 3 to 5 s each.
- The level statistics of the new example, 300 levels for 8 disorders at
  n=2744, take 7 s. ARPACK takes 34 s for one of them.

- A scan over random spectra (uniform, multiplets, split levels, gaps,
  peaks, outliers, flat levels), n from 600 to 5000, gave no wrong answer.
  With the settings as committed it is 40 spectra. With earlier settings it
  is 221 more.
- Of those 40 spectra, 20 ended in the dense path.

### Open

- **Few states next to a dense or degenerate part of the spectrum.** With
  k of 1 to 10 at the edge of a spectrum with flat levels, multiplets or a
  gap, the answer is right, but it took up to 1 minute at n=5000, several
  rounds and then the dense path. ARPACK is the solver to use there.
- **No window found.** In the scan over random spectra, a few states at the
  edge of a uniform spectrum or of one with outliers went to the dense path
  at once (k=3 and k=10, n=5000). The untwisted cubic lattice at n=4096, with
  levels of many copies, and a level on the shift also end there, with the
  settings as committed and not with over=1.3. Above `algebra.maxsize` this
  path raises where ARPACK works.
- **Outliers.** A spectrum with a few states far from the rest took 0.8e6 to
  1e6 products, since the rescaled window is narrow. One strong impurity
  gives such a spectrum.
- **k of 1000 and more.** The time is in the QR of the basis. Cutting the
  window in slices would reduce it, and is not built.
- **Memory.** The basis is stored. k=1000 at n=97336 needs more than 10 GB,
  and the route with moments only would not.
- A timing on an idle machine, and ARPACK at n=1e5.
- A GPU version. The filter could use the kernel of `chebfilterjax.py`. The
  evolution needs the memory of the whole basis. Not started, since it needs
  the maintainer's sign-off.
- The route with moments only, for a basis that does not fit in memory.
- The default solver, or an automatic choice from k and the dimension.

## Repaired after bug audit 12: split levels and levels at the shift

Bug audit 12 left two failures of the default path open (`leaves-3`): with
k=1, "nearest" did not converge on a level split into copies 3e-8 apart,
and "above" with k=4 raised on a metal ("missed the state at 1.80 twice").
Both came from the honeycomb 3x3 supercell with an onsite 0.3, spinless,
n=18, during the walk of `get_gap`. Three causes were found, each repaired.

- **A split level cut by k.** Near a point of symmetry, for instance a
  k-point 1e-9 away from Gamma of a supercell, a level splits into copies
  1e-8 apart. When k cuts the copies, ARPACK at `tol=0` must resolve one
  copy from the others to machine precision, and a Krylov space grown from
  one vector does that only after thousands of restarts, or never. Two
  things made it worse. First, `ncv=max(4k,2k+1)` gave 4 vectors for one
  state, below the floor of scipy itself (its `choose_ncv` is
  `max(2k+1,20)`), and with 4 vectors the six copies of the case never
  converged, while 6 vectors or more took 20 to 30 solves. Second, with
  thirty copies (the triangular 6x6 supercell, spinful, 1e-9 away from
  Gamma) a space of 20 vectors did not converge either, while a request of
  4 or more states converged in 70 to 170 solves. Even the exact 8-fold
  level of the honeycomb 9x9 supercell at Gamma with an onsite 0.37 did not
  converge for k=1 before. So the repair has two parts. The space has at
  least 20 vectors (`arpack_minncv`), also in `krylov.eigs`. ARPACK that
  does not converge in 300 restarts (`arpack_budget`) is run again with
  twice the states, at most three times (`arpack_doublings`), the last time
  with its full `maxiter`, and the selection keeps the k wanted. If that
  fails too it raises `PartialDiagonalizationError` with what to do, which
  `smalleig` catches as before; before, the error was ARPACK's own
  `ArpackNoConvergence`. With a shift a healthy solve took 1 to 4
  restarts, and the slowest that converged with k alone about 80.
- **A level just across the shift, for "below" and "above".** The states
  on the side not asked for are not among the states returned, so the
  check works with them in its operator. A state d below the shift of
  "above" has `theta=1/(e-sigma)` of about -1/d, and the rounding of the
  solve along it, eps/d, is the size of the margin of the check for d up
  to about 3e-10 of |m|. On three matrices of the Fermi line of the metal,
  with a level placed d from 1e-13 to 3e-10 below the shift, the check then
  did not converge in its 200 restarts and returned the states unchecked
  with a warning, in 0 to 17 of 99 calls for each k from 1 to 5. The
  states themselves were right. Now a short block iteration (2 vectors, 4
  steps, 8 solves) first finds the states on that side whose `|theta|` is
  more than `1e-3*check_tol/eps` times that of the k-th state, and the
  check runs outside them too. They are not wanted, so this cannot hide a
  missed state. With it the same scan gave no warning.
- **A level on the moved shift up to rounding.** The shift is moved by
  1e-12 of |m| (stage 2), and a level can sit on the moved shift, within
  1e-15 of |m|. Its side is then decided by rounding. At a Fermi point of
  the metal on the kx axis, found by bisection, with a level 1e-15 below
  the moved shift of "above", k=4 raised "missed the state at energy
  1.254 twice", the message of the record, with 1.254 no level. On other
  matrices of the Fermi line "below" raised in the same way (-0.83,
  -0.08), and once "above" with k=4 returned the level on the moved shift
  in the place of the fourth state, a set that matched the dense set for
  neither side, with no error. Along the walk of `get_gap` itself, at
  random k-points and on the Fermi line, the raise did not come back in
  about 40000 calls, and 15 minimizations of the lowest state above zero
  never brought a level nearer than 4.6e-12 to the moved shift. So it is
  likely, but not shown, that the walk met this case. Now
  three steps of inverse iteration after the factorization (3 solves)
  measure the distance of the nearest level to the shift, and a level
  within 1e-13 of |m| (`shift_round`) moves the shift once more, to 2e-12
  of |m|. The level is then on the side asked for, as a level on the
  original shift is. The dense path applies the same rule with its exact
  levels. A zero pivot at both moves still goes to 1e-9 of |m|, as before.
  The Chebyshev filter applies the same rule to its converged levels: its
  window for "below" and "above" reaches 1e-13 of |m| past the first moved
  shift, so that a level on it is among them, and when the rule moves the
  shift the filter runs once more at the new shift, whose window holds
  every copy of that level. Before, on random matrices with a level of 1
  or 3 copies within 3e-14 of |m| of the first moved shift, the filter
  matched neither the dense set nor the old rule in 42 of 360 calls (it
  split the 3-fold level by rounding), and the old rule but not the dense
  set in 136; now all 360 match the dense set. The test
  `test_a_level_on_the_moved_shift_selects_as_the_dense_path` in
  `tests/algebra/test_partial_eigh_chebyshev.py` holds it. The estimate of the
  factorization and the exact levels of the dense path can still disagree
  for a level at 1e-13 of |m| from the moved shift, the threshold itself.
  The review scanned 0.5, 0.9, 0.99, 1.01, 1.1, 1.5 and 2 times 1e-13, 480
  calls each with complex and with real input, and found the same set as
  dense everywhere, so the band of disagreement is narrower than 1% of the
  threshold; just above it the eigenvalues lose precision, 2e-9 to 1.4e-8.
  Such a level is 1.1e-12 of |m| from the shift given, and each answer
  counts it on one side of it.
- **A real symmetric matrix.** scipy hands a real matrix to the real
  symmetric driver of ARPACK. With a level of 4 or more copies on the shift,
  or 1e-14 to 2e-12 of |m| from it, that driver raised `ValueError` ("do
  not span an invariant subspace"), which `smalleig` does not catch, or
  returned eigenvalues off by up to 5e-5 with no warning. The complex
  driver has neither problem, and every Hamiltonian of pyqula is complex,
  so this reached only a matrix of the user. So ARPACK and the block solver
  now take a real matrix as a complex one, and the real and imaginary parts
  of the vectors give real orthonormal eigenvectors again, level by level.
  (Level by level failed when the copies of one level came back split by
  more than its threshold of 1e-10 of |m|. Since 18 December 2026 the real
  vectors come from one Rayleigh-Ritz in the real span of all the vectors,
  `bug_audit_13.md`, B1.)
  On the real part of the spinless honeycomb 6x6, triangular 4x4 and
  square 6x6 supercells at Gamma, with the shift on each level of 4 or
  more copies, `nearest`, `below` and `above` and k from one less to one
  more than the copies, 45 of 162 calls raised before and none now, with
  the same differences from the dense set as the complex matrix gives on
  the source before the repairs (ties of "nearest", and precision, see
  below). On random real matrices with a level of 1 to 6 copies placed
  around the moved shift (12 matrices, levels from 1e-16 to 1e-12 of |m|
  away), ARPACK went from 426 raises and 212 wrong or imprecise sets in
  2112 calls to no raise and 77; 71 of the 77 have the level at 1e-13 of
  |m|, the threshold above, and the 6 others, at 5e-13, are of the
  precision kind.
  The block solver went from 120 raises and 95 mismatches to 127 and 90.
  It costs 1.0 to 2.5 times the time of the real driver on matrices of
  n=1600 to 22500, and once 15 times: k=1 at Gamma of the honeycomb 30x30,
  which cuts an exact 6-fold level, where the complex driver needs the
  larger request and the real one does not. That is the cost every
  Hamiltonian of pyqula pays there.
- **What the margin still allows.** Copies split by less than the margin
  of the check (1e-6 of the distance to the shift) tie by the decision of
  stage 1. On the honeycomb 9x9 supercell 1e-9 away from Gamma, k=2 and
  k=4 returned a copy 2e-10 and 1.4e-9 away from the one of the dense
  diagonalization. That is unchanged.
- **What is left.** A level of many copies just across the shift can still
  make the check warn. On the triangular 6x6 supercell at Gamma, spinful,
  with the level placed 1e-11 below the shift of "above" and k from 1 to
  6, the 30-fold level warned in 5 of 6 calls, and the three 12-fold
  levels in 1, 4 and 0 of 6. At 1e-10 and 1e-8 none warned. The states
  returned were right to 1e-10. Larger blocks and more rounds of the block
  iteration removed only some of these. With the shift on a level of many
  copies, the other levels lose precision: the shift on the 9-fold level
  of the triangular 4x4 supercell at Gamma gave the tenth state off by 8e-8
  from the dense one, the same as on the source before the repairs.

Measurements, on a laptop with two threads, solves of the factorization
counted (ARPACK, the check and the new steps):

- On the near-degenerate cases (triangular 6x6 and honeycomb 9x9, spinful,
  1e-9 from Gamma, and the honeycomb 9x9 at Gamma), k=1, 2, 3, 4 and 8,
  "nearest", "below" and "above". Before, 28 of 72 calls with k from 1 to
  4 and three shifts raised on the first two, and a call on the honeycomb
  took 1.4 to 3 s on average at n=324. After, none of 150 calls raised or
  warned, and a call took 0.02 to 0.8 s on average.
- On the honeycomb 30x30 at a generic k (n=1800) and the spinful square
  40x40 (n=3200), k=1, 4 and 12, the three selections: the same states,
  and the solves changed by -50% to +22%. The honeycomb 9x9 at Gamma with
  an onsite 0.37 raised before for k=1, and gives the dense states now.
- At an edge of the spectrum ("lowest" and "highest", no shift) the
  restarts grow with n: 16 to 65 at n=1800 and 3200, 150 to 270 at the
  honeycomb 100x100 (n=20000). There "highest" with k=1 passed 300
  restarts and was enlarged twice, and gave the same states in 27 s instead
  of 80 s. So the budget of 300 restarts does depend on the size at the
  edges; it made that call cheaper, and no healthy call with a shift came
  near it.
  No call site of the package uses the edges through `partial_eigh`.

No wall time was taken above n=20000. The test
`test_a_level_split_into_close_copies_and_a_level_across_the_shift` in
`tests/algebra/test_partial_eigh.py` has the six copies, the thirty copies,
four distances across the shift, two levels just below the moved shift
of "above" at the Fermi point, and the real square 6x6 supercell at Gamma
with the shift on a 4-fold level. On the source before the repair all nine
fail (the two split levels, the two at the Fermi point and the real
matrix raise, the four across the shift warn). On the commit before the second move of the shift the two at the Fermi
point fail (one raises, one warns) and the six before them pass. The real
matrix raised `ValueError` on every commit before the cast to complex.

## Why "Arnoldi" becomes "block Lanczos" here

For a Hermitian matrix the Arnoldi recursion is the Lanczos recursion. All
but five of pyqula's call sites are Hermitian, and most of the matrices are
complex Hermitian: every H(k) away from the time-reversal points. That is
the case scipy serves worst. ARPACK has no complex Hermitian driver, so
`eigsh` hands a complex matrix to the non-Hermitian `eigs`
(`scipy/sparse/linalg/_eigen/arpack/arpack.py`, line 1655 in scipy 1.18.1,
checked for this plan; the port of ARPACK from Fortran to C in scipy 1.17
did not change it). The Hermitian structure is then thrown away: the
eigenvectors of a degenerate level are not orthonormal, the limit is
`k<N-1`, and the solver works with a Hessenberg matrix.

ARPACK also starts from one vector. A Krylov space grown from one vector
holds each distinct eigenvalue once in exact arithmetic, so the other copies
of a degenerate level appear only through rounding, late, and a convergence
test that looks at the first `k` Ritz values stops before they do. Lattices
with symmetry have degenerate levels everywhere (spin without spin-orbit
coupling, valleys, stars of k-points folded on one point of a supercell).

So the solver that fits the package is a Hermitian one that iterates on a
block of vectors and checks that no copy is left. A block also pays in the
shift-invert solve: with scipy's SuperLU a solve inside a block of four cost
0.6 to 0.7 of a single solve (0.0056 against 0.0094 s at N=45000 in 2D,
0.016 against 0.024 s at N=10648 in 3D).

## What was already known and already repaired

- Non-orthonormal eigenvectors inside a degenerate level: repaired by the
  Rayleigh-Ritz step of `algebra.arpack_eigh` (`unfolding.md`, "Orthonormal
  ARPACK eigenvectors").
- The unseeded start vector: `arpack_eigh` and `smalleig` seed it.
- `num_bands=N-1` raising inside scipy: clamped at the call sites
  (`unfolding.md`).
- Missing copies of a degenerate level: known, and worked around in two
  places only. The iterative BSE left ARPACK for LOBPCG because of it
  (`bse_excitons.md`, "ARPACK is fast, its eigenvalues are exact, and it
  still cannot be used"), and the impurity QPI grows `num_waves`
  (`qpitk`). Nothing was done for the general call sites, and
  `tests/algebra/test_arpack_eigh.py` takes whole levels with a wide
  margin, so it does not see the problem.

## Measurements

All on scipy 1.18.1 and numpy 2.5.2, one pinned core, on a machine shared
with other jobs, so the times are rough and the counts are exact. The floor
in `pyproject.toml` is scipy 1.13.1, with the Fortran ARPACK; nothing was
measured there. The reference in every case is the dense `eigvalsh` of the
same matrix, and "wrong" means that the sorted `k` levels differ from the
`k` levels nearest to the shift by more than 1e-6.

### 1. ARPACK misses copies of degenerate levels

Through `algebra.arpack_eigh(m,k=k,which="LM",sigma=sigma,tol=tol,v0=...)`
with 40 seeded start vectors. Runs with a wrong set of levels:

| matrix | N | k | wanted levels | tol=1e-5 | tol=1e-8 | tol=0 |
|---|---|---|---|---|---|---|
| triangular 6x6 supercell, spinful, Gamma, sigma=-1.3 | 72 | 14 | 14 of a 30-fold level | 40/40 | 40/40 | 14/40 |
| honeycomb 9x9 supercell, spinful, Gamma, sigma=0.03 | 324 | 12 | 8-fold and 4-fold | 40/40 | 40/40 | 0/40 |
| honeycomb 20x20 at a generic k, times a 4x4 identity, sigma=0.21 | 3200 | 10 | 4-fold levels | 40/40 | 0/40 | 0/40 |

The worst deviations are 2.0, 1.29 and 0.059: a level far from the shift is
returned in the place of a missing copy. The tolerances in use are 1e-5
(`algebra.arpack_tol`, `spectrum`, `fermisurface`, `singlefs`, the occupied
states of the topology code) and 1e-8 (`bandstructure`, the non-Hermitian
bands). On the honeycomb case at `tol=1e-8`, `ncv=25` (the default) was
wrong in 20 of 20 seeds and `ncv=40` and `ncv=80` in none.

The same at the user level, `h.get_bands(kpath=...,num_bands=nb)` against
`h.get_bands(kpath=...)` on spinful supercells with `add_onsite(0.37)`, so
that the shift is on no level:

| supercell | nb | Gamma | [0.5,0,0] | [1/3,1/3,0] | [0.11,0.23,0] |
|---|---|---|---|---|---|
| honeycomb 9x9 | 12 | 6.8e-1 | 5e-15 | 2.5e-1 | 4e-15 |
| triangular 6x6 | 14 | 1.0 | 4.6e-1 | 6e-15 | 4e-15 |
| square 8x8 | 12 | 5.9e-1 | 3.3e-1 | 2.8e-1 | 1.6e-1 |

The square lattice is wrong at a generic k too, where the only degeneracy
is the spin. A reproduction:

```python
import numpy as np
from pyqula import geometry
h = geometry.honeycomb_lattice().get_supercell(9).get_hamiltonian(has_spin=True)
h.add_onsite(0.37)
(k1,e1) = h.get_bands(kpath=[[0.,0.,0.]],write=False)
(k2,e2) = h.get_bands(kpath=[[0.,0.,0.]],num_bands=12,write=False)
e1 = np.array(e1) ; ref = np.sort(e1[np.argsort(np.abs(e1))[:12]])
print(np.max(np.abs(np.sort(e2)-ref))) # 0.684, it should be 1e-14
```

The same calls with `algebra.arpack_eigh` patched to `tol=0` and
`ncv=4k`: all twelve entries of the table are between 6e-16 and 6e-15.

It is not an effect of small matrices. With 20 start vectors:

| matrix | N | k | tol=1e-5 | tol=1e-8 | tol=0 | tol=0, ncv=4k |
|---|---|---|---|---|---|---|
| honeycomb 30x30, spinful, Gamma, sigma=0.03 (8-fold, then 4 of a larger level) | 3600 | 12 | 20/20 | 20/20 | 0/20 | 0/20 |
| square 40x40, spinful, generic k, sigma=0.37 (spin pairs 3e-4 to 6e-3 apart) | 3200 | 12 | 20/20 | 16/20 | 0/20 | 0/20 |

The one-sided selection of `topologytk/occstates.py` (`which="SA"` with a
shift, the `k` states just below it, at `tol=1e-5`) has it too: wrong in
20 of 20 start vectors on the honeycomb 9x9 case and in 4 of 20 on the
square 8x8 one, and in none at `tol=0`. An occupied manifold with a copy
missing gives a wrong invariant.

So do the non-Hermitian sites. `slg.eigs` with the settings of
`nonhermitiantk/bandstructure.py` (`tol=1e-8`, `which="LM"`, a shift), on
the honeycomb 9x9 matrix with a uniform loss `-0.1i` on every site, against
the dense `eigvals`: wrong in 20 of 20 start vectors, and in none at
`tol=0`. The square 8x8 matrix with the same loss was right at both.

A trap for whoever writes the tests: "the `k` levels nearest to the shift"
is not defined when two levels sit at the same distance on both sides of
it. Without the onsite shift the honeycomb spectrum is symmetric, the
levels at +0.684 and -0.684 tie, and a comparison with a sorted reference
fails on a right answer. Put the shift off the symmetric point, or compare
whole levels.

### 2. A block prototype against ARPACK

The prototype is in the appendix. It runs on the shift-invert operator with
the same LU. 20 seeds; "solves" is the mean number of solves with the LU.

| case (as above, plus square 8x8 at a generic k) | ARPACK tol=1e-8 | ARPACK tol=0 | ARPACK tol=0, ncv=4k | block b=1, probe | block b=4, no probe | block b=4, probe |
|---|---|---|---|---|---|---|
| honeycomb 9x9, wrong | 20/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| honeycomb 9x9, solves | 66 | 178 | 190 | 113 | 122 | 150 |
| triangular 6x6, wrong | 20/20 | 5/20 | 0/20 | 1/20 | 0/20 | 0/20 |
| triangular 6x6, solves | 41 | 121 | 69 | 109 | 90 | 122 |
| square 8x8, wrong | 16/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| square 8x8, solves | 38 | 70 | 75 | 101 | 92 | 120 |
| honeycomb 20x20 x 4, wrong | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| honeycomb 20x20 x 4, solves | 82 | 116 | 105 | 122 | 126 | 150 |

What this says:

- ARPACK at `tol=0` with `ncv=4k` was right everywhere. It is still a
  setting and not a guarantee: at `tol=0` with the default `ncv` it missed
  copies of the 30-fold level in 5 of 20 runs.
- The block with locking and a probe was right with blocks of 2 and 4
  everywhere, also where the block is much smaller than the level (4
  against 30). With a single vector the probe let one run in 20 through
  on the 30-fold level, so one clean probe with one vector is not proof.
- Without the probe a single vector missed copies in 14 of 20 runs on the
  30-fold level. Locking alone does not find the copies; the probe does.
- A first prototype without locking returned the right values and then
  stalled at residuals of 1e-8 inside the 30-fold level, since the Ritz
  vectors of a cut multiplet rotate at each restart. Locking removed it.
- The prototype did not converge on the N=72 case with a block of 8, and
  with a block of 4 at `tol=1e-6`. It raised and returned nothing, and
  both are counted as defects of the prototype (the appendix lists them).
- scipy's `lobpcg` was not compared fairly. It takes the largest algebraic
  eigenvalues, the shift-invert operator needs the largest in magnitude,
  and the run that was made asked for the wrong set. It stays the solver
  of `bsetk/iterative.py`, where the wanted states are the lowest ones.

### 2b. The check of stage 1, on its own

After `arpack_eigh` returned its vectors `v`, the prototype was run for one
state on the deflated shift-invert operator (`P op P` with `P = 1 - v v^dagger`),
block of 4, to a residual of 1e-6, and its value compared with the smallest
`1/|e - sigma|` returned. A larger one, by more than 1e-6 relative, is a
missed state. On the two matrices of N=3600 and N=3200 above, over the four
settings and 20 start vectors each: it flagged every one of the 76 wrong
results and none of the 84 right ones. It took 40 solves when a state was
missing on the honeycomb case and 70 on the square one, and 76 to 80 when
nothing was missing, since then it has to converge on the first state
outside. ARPACK at `tol=0` takes 70 to 180 solves on matrices like these,
so the check about doubles the cost of a right answer. On the honeycomb
case the next state outside is a copy of the last level returned (the cut
goes through a level), and the margin of 1e-6 is what kept it from being
flagged.

### 3. Where the time goes

`k=20` at `sigma=0.21`, complex matrices: the honeycomb 150x150 supercell
at a generic k (2D), and a cubic lattice with twisted boundaries (3D).

| | N | fill of L+U | LU | one solve | ARPACK tol=0 | block b=4, probe |
|---|---|---|---|---|---|---|
| 2D | 45000 | 36 | 0.37 s | 0.0094 s | 1.17 s, 76 solves | 4.05 s, 172 solves |
| 3D | 4096 | 135 | 0.48 s | 0.0048 s | 0.47 s, 90 solves | 0.72 s, 172 solves |
| 3D | 10648 | 272 | 5.5 s | 0.024 s | 1.89 s, 76 solves | 3.41 s, 172 solves |

The two solvers returned the same levels to 7e-16. In 3D the solves are 96%
of the ARPACK time and the LU is three times the whole iteration, so the
solver in use changes little and the factorization decides. In 2D the
solves are 61% of the ARPACK time and 40% of the prototype's: the rest of
the prototype is Python overhead (it copies the whole basis at each
append, forms all the Ritz vectors at each restart and orthogonalizes
three times). That overhead is what an implementation has to remove, and
the go/no-go of stage 2 is set on it.

### 4. A warm start gave nothing

The eigenvectors of the previous k-point as the start block of the next
one, honeycomb 60x60 (N=7200), `k=20`, steps of 0.02 and 0.005 in k: 307
and 319 solves per k-point, against 183 from a random block and 80 for
ARPACK. The levels were right. As prototyped, a warm start does not pay, so
it is not an argument for the solver. Presumably a start block as wide as
`k` spends its first sweep on directions that are almost converged; a
Rayleigh-Ritz on the old vectors followed by locking of what passes was not
tried.

### 5. Not measured

- The polynomial filter of stage 4. Its numbers below are an estimate.
  Built and measured since, in "Built: stage 4".
- A shift exactly on a level. Measured since, in stage 2 ("A level on the
  shift up to rounding").
- Anything on scipy below 1.17.
- SLEPc was not run. For PRIMME see decision 5.
- The second solve for `2k` states after the check finds a missed copy
  (stage 1, point 4).
- A cheaper end for the check, for example stopping when the Ritz value
  plus its residual is already below the last level returned.
- The check and the block solver for a one-sided selection.
- Matrices above N=45000, and anything in 3D with degenerate levels.

## The call sites

One class per site, since the stages touch different ones.

- **Hermitian, the states nearest to a shift on both sides, through
  `algebra.arpack_eigh`** (the target): `bandstructure.py` (lines 151, 232,
  255, 284), `algebra.smalleig` and its callers (`waves.py`,
  `fermisurface.py`, `gap.py`, `qpitk/ldosmap.py`, `dos.py`, which passes
  its own tolerance `delta/1e3`), `spectrum.py:119`, `htk/eigenvectors.py`,
  `ldos.py` (135, 159, 821), `conductivitytk/kubowindow.py:179`,
  `ultracelltk/matrix.py:122`.
- **Hermitian, the states on one side of a shift**:
  `topologytk/occstates.py` (lines 18 and 61), `which="SA"` with
  `sigma=0.0`, the occupied states nearest to the Fermi level.
  `spectrum.py:370` asks for `4*nbands` states on both sides and keeps
  those below the Fermi level, which is the same need written another
  way.
- **Hermitian, states near a shift, calling `eigsh` directly** (to route
  through the entry point in stage 1): `bandstructure.py:230` (values) and
  `:270`, `spectrum.py:370`, `gap.py:24` and `:46`,
  `heterostructures.py:539`, `fermisurfacetk/singlefs.py:113`.
- **Spectral bounds, `k` of 1 to 3 at the edge of the spectrum** (leave on
  ARPACK, a degenerate edge does not change a bound):
  `algebra.spectrum_bottom`, `conductivitytk/kpmkubo.py:268`,
  `kpmtk/densitymatrix_kpm.py:321`, `bsetk/realspace.py:379`.
- **Non-Hermitian `eigs`** (no solver of ours, but the settings of stage 1,
  since they share the wrong number): `nonhermitiantk/bandstructure.py:75`,
  `ldos.py:131` and `:155` (the `robust` branch: a Hermitian matrix with a
  complex shift, summed over states), `heterostructures.py:509` and
  `:533`.
- **LOBPCG** (leave): `bsetk/iterative.py`.

Two things found on the way. `smalleig` wraps the ARPACK call in a bare
`except:` that prints "Switch to dense" and diagonalizes the dense matrix,
so an ARPACK failure of any kind is hidden below `maxsize`. And the
tolerance is defined in six modules with two values (`algebra`,
`bandstructure`, `spectrum`, `fermisurface`, `fermisurfacetk/singlefs`,
`nonhermitiantk/bandstructure`).

## The plan

Each stage ends with a measurement and a decision. Load `error-conventions`
before stage 1 (it adds a string-selected option and several `raise`), and
`new-feature` before stage 2.

### Stage 0: pin the wrong number

Tests in `tests/algebra/` and `tests/bandstructure/` that fail on the
present source, from the cases of measurement 1: the levels of
`arpack_eigh` and of `get_bands(num_bands=)` equal the nearest levels of the
dense diagonalization, for several start vectors, on the honeycomb 9x9 and
the square 8x8 supercells. Use small matrices, a shift off every level and
off the symmetric point, and several seeds, since one seed can pass by
luck. Add the item to `open_items.md` under "Wrong numbers a user can get"
(done with this plan).

### Stage 1: one entry point, safe ARPACK settings, a completeness check

No new solver. Everything goes in `algebra.py` and a new
`algebratk/krylov.py`.

1. **One entry point**, `algebra.partial_eigh(m,k,sigma=None,
   which="nearest",solver=None,return_eigenvectors=True,v0=None)`, that
   returns orthonormal eigenpairs in ascending order. `algebra.arpack_eigh`
   stays as the name of the ARPACK backend. The accepted `solver` names
   come from one registry (a dict from name to function), and the error
   for an unknown one lists them from it. `which` says which states in
   words of the spectrum of H, from a registry too, and each one fixes an
   ordering that the backend, the check and the tests all use:
   `"nearest"` to the shift on both sides (ARPACK's `"LM"` in shift-invert
   mode, order by `|1/(e-sigma)|`); `"below"` the shift (ARPACK's `"SA"`
   with a shift, order by `-1/(e-sigma)`, the selection of `occstates`);
   `"above"` it (`"LA"`); `"lowest"` and `"highest"` of the whole spectrum,
   with no shift. ARPACK's names are ambiguous here, since with a shift
   they refer to `1/(e-sigma)` and not to `e`.
2. **It makes the LU itself** for a shift (`splu` of `m - sigma`) and hands
   ARPACK the solve as `OPinv`. The same LU then serves the check, and a
   singular factorization can be caught in one place and reported with the
   shift in the message. Look at what SuperLU returns for a shift on a
   level before choosing between raising and moving the shift.
3. **Settings**: ARPACK always runs at `tol=0` (its machine precision)
   with `ncv=min(n-1,max(4*k,2*k+1))`. The six `arpack_tol` definitions go.
   A caller's own tolerance (`dos.py` passes `delta/1e3`, the ARPACK LDOS
   routines take a `tol`) is not passed down: a loose one saved 30% to 65%
   of the solves in measurement 2 and returned the wrong levels. Whether a
   public keyword disappears with it is a question for `error-conventions`
   and `keywords.py`. The `eigs` sites take the same two settings.
   Two other tolerances are separate numbers with their own names: the one
   of the check below (1e-6 relative, as measured), and the residual
   tolerance of the block solver of stage 2 (1e-10 relative in the
   prototype). Neither can be zero.
4. **The completeness check**, the piece that is ours. After ARPACK
   returns the vectors `L`, run a few steps of the block iteration on the
   deflated operator (a random seeded block of 4, made orthogonal to `L`
   after every application) until its leading Ritz value, in the ordering
   of `which`, has a residual below the check tolerance, and compare it
   with the `k`-th value returned. A larger one, by more than the check
   tolerance, is a missed state; an equal one is a further copy of the
   last level, which `k` cut, and is not. Measurement 2b is this check for
   `"nearest"`. Then solve again for `2k`
   states and keep the nearest `k`, and raise a `RuntimeError` naming the
   level if the second check fails too. It is a probabilistic check: a
   random block overlaps a missed copy with probability one, but the
   measurement above shows a single vector letting one case through, so
   the block is 4 and the test of this stage runs many seeds.
5. **Route the direct `eigsh` calls** of the second class above through
   the entry point.
6. **Replace the bare `except:` of `smalleig`** by the exceptions ARPACK
   and the factorization raise, with a warning that names the cause before
   the dense fallback.

Go/no-go: the stage 0 tests pass for 40 seeds per case, for `"nearest"`
and `"below"`; the check flags every wrong result of measurement 1 when
ARPACK is run at `tol=1e-8` on purpose, and no right one; the suite is
green. The check doubled the solves as prototyped. Try the cheaper end
listed under "Not measured" once, and then bring the cost to the
maintainer (decision 2): the check on by default, or the settings alone
with the check as an option. The numbers of `get_bands(num_bands=)`, the ARPACK LDOS, the
`lowest` Fermi surface and the sparse topology routines change wherever a
level was cut, which is the repair, and goes in the list of user-visible
changes of the record.

### Stage 2: the block solver, opt-in

`solver="block"` in the same entry point, in `algebratk/krylov.py`, pure
numpy and scipy. ARPACK stays the default until stage 3.

The algorithm is a block Krylov method with a Rayleigh-Ritz restart (thick
restart, which for a Hermitian matrix is the Krylov-Schur restart), on the
operator `op`: the shift-invert solve for states near a shift, the matrix
itself for the edges of the spectrum.

- Keep the basis `Q` and its image `AQ = op(Q)` in preallocated arrays.
  The projected matrix is `Q^dagger AQ` and the residuals `AQ s - theta Q s`
  are true residuals. This costs twice the memory of the three-term Lanczos
  recursion and survives a probe, a lock and a warm start, which the
  recursion does not.
- Expand with `op` on the last block, made orthogonal to the locked
  vectors and to `Q` with two passes of block Gram-Schmidt and a QR that
  drops dependent columns.
- At a restart keep the leading Ritz vectors. **The next block is made
  from the residuals of the leading Ritz pairs that have not converged,**
  leading in the ordering of `which`.
  In a Krylov basis these span the Lanczos residual block, and they stay
  the right directions when the basis is not a Krylov space. The prototype
  that kept the old residual block instead did not converge from a warm
  start.
- **Lock** a Ritz pair when its residual is below the residual tolerance
  times the largest Ritz value seen, in order from the top, and deflate
  it. Lock a whole multiplet when it passes; returning a level cut in the
  middle is the caller's choice (`k`), not the solver's.
- **The rule at the cut.** Once `k` pairs are locked, an active pair is
  wanted only if it is above the `k`-th locked value by more than a margin
  several times the residual tolerance. A pair equal to it within the
  margin is one more copy of the last level and is not wanted. The
  prototype used a margin of ten times the tolerance on values known only
  to that tolerance, and at `tol=1e-6` it kept a 30-fold level wanted for
  ever.
- **Probe** when nothing wanted is left: a fresh seeded random block,
  orthogonal to the locked vectors, iterated until its leading Ritz value
  is known to the check tolerance of stage 1. Lock whatever is above the
  `k`-th locked value and probe again; stop after a probe that finds nothing. This is the
  check of stage 1, now inside the solver.
- A seeded random start block. Not a structured one: `smalleig` records why
  (a symmetric vector never leaves its symmetry sector).
- Return the eigenvalues from a last Rayleigh-Ritz with the matrix itself,
  the vectors, and the largest residual `|m v - e v|`; raise when `maxiter`
  ends without convergence. Fall back to the dense `eigh` when `k` is not
  small against `n` (the prototype fails there).

References. None of the papers below was read in full for this plan: the
arXiv numbers, titles and authors were checked by search, and what is said
of each comes from its abstract or from what is commonly known of it. Read
the one a stage builds on before building.

The thick restart: Wu and Simon, SIAM J. Matrix Anal. Appl. 22, 602 (2000),
and Stewart's Krylov-Schur, SIAM J. Matrix Anal. Appl. 23, 601 (2001); the
block form for Hermitian matrices: Zhou and Saad, Numer. Algorithms 47, 341
(2008). These three are journal papers quoted from memory, with no arXiv
version found, so check them. On arXiv: Shimizu et al., arXiv:1902.02064, a
thick-restart block Lanczos written for nearly degenerate levels (the
KSHELL shell-model code), the closest to what stage 2 needs; and
arXiv:2001.07428, on Hermitian J-symmetric matrices, a special case, of use
here only for its statement of the Krylov-Schur restart for Hermitian
matrices and of why a single vector cannot find degenerate pairs. Fetch
the TeX source of the first before writing the restart.

Newer results worth using, each small:

- Kressner and Shao, arXiv:2407.04634: a block smaller than the
  multiplicity gives erratic counts of a degenerate level, and a small
  random perturbation of the matrix removes the effect of the repeated
  eigenvalue. It is the theory for what measurement 2 shows, and an
  alternative to the probe to compare with it.
- Meyer, Musco and Musco, arXiv:2305.02535, and Chen, Epperly, Meyer, Musco
  and Rao, arXiv:2508.06486: results on low-rank approximation, not on
  eigenvalues near a shift, saying that small blocks cost no more matrix
  products than large ones, so the block need not grow with `k`. It agrees with the
  measurement: a block of 8 took 1.5 to 2 times the solves of a block of 4
  in the three cases where it converged.
- Tropp, arXiv:2110.00649: bounds for randomized block Krylov methods for
  the extreme eigenvalues, the base for an error estimate that does not
  depend on the gap.
- Nakatsukasa and Tropp, arXiv:2111.00113: sketched Rayleigh-Ritz, which
  replaces the full orthogonalization. Only if the orthogonalization is
  what remains of the 2D overhead after the obvious repairs.

Open-source codes to check against, as the `new-feature` rule asks: PRIMME
(BSD, block methods with locking, interior eigenvalues, a Python wrapper
`primme`; latest release found 3.2.3, and whether its wheels work with
numpy 2 is not known) and SLEPc's Krylov-Schur (`slepc4py`). The tests of
the suite need neither: their oracle is the dense `eigh`.

Tests, as invariants: the levels equal those of the dense diagonalization
on whole degenerate levels; they do not depend on the seed of the start
block (40 seeds, block smaller than the multiplicity); the vectors are
orthonormal and their residuals are below the tolerance; `solver="block"`
and `solver="arpack"` agree on a matrix with no degeneracy.

Go/no-go, on the cases of measurements 2 and 3: no wrong set and no failure
to converge in 40 seeds per case, including the two defects of the
prototype; total time within 1.5 times ARPACK at `tol=0` with the stage 1
check, on the 2D N=45000 and the 3D N=10648 cases. If the time cannot be
reached in numpy, stop and keep stage 1; do not move the loop to numba
without asking.

### Stage 3: the default

Decided on 30 November 2026: ARPACK with the check stays the default (decision 4).
The question was, with the stage 2 numbers: `solver="block"`
by default for the Hermitian sites, or ARPACK with the check. The block
solver has no `k<N-1` limit, returns orthonormal vectors without the extra
Rayleigh-Ritz, and reports a residual. ARPACK with the check is less code
to own.

### Stage 4, conditional: interior states without a factorization

The operator of stage 2 becomes a Chebyshev polynomial of H peaked at the
shift, and the eigenvalues come from the last Rayleigh-Ritz with H. This is
Chebyshev filter diagonalization (Pieper et al., arXiv:1510.04895, written
for topological insulators and graphene, 102 inner states of a matrix of
dimension 1e9; Kreutzer et al., arXiv:1803.02156, for GPUs) and the
polynomial-filtered thick-restart Lanczos of Li, Xi, Vecharynski, Yang and
Saad, arXiv:1512.08135, with the EVSL library, arXiv:1802.05215, as the
open-source reference. For the lowest states of a sequence of nearby
matrices (a mean-field loop) the matching method is ChASE, arXiv:1805.10121.
The recursion is the one `kpmtk` already runs.

An estimate, not a measurement: for 20 states of the 3D N=10648 case the
window is about 0.02 wide in a band of width 12, so the polynomial has a
degree of a few thousand, and filtering a block of 40 two or three times
takes 2e5 to 3e5 products, 30 to 40 s at 0.15 ms each. The shift-invert
route took 7.4 s. Both scale as N^2 in 3D for a fixed number of states, so
the filter does not catch up in time; it wins in memory (the LU holds 272
times the entries of H at N=10648, growing as N^(4/3)), when hundreds of
states are wanted (the degree falls as the window widens), and on a device,
where there is no sparse LU. In 2D the LU scales as N^1.5 and stays ahead.

So build it only if someone needs interior states of a 3D system above
about 1e5 orbitals, or on the GPU. The deciding measurement is the 3D case
at N=1e5: the memory and time of `splu` against the filter for 20 and for
200 states. Any GPU part is a proposal to the maintainer first
(`gpu-backend`).

### Not to build

- A port of ARPACK's implicitly restarted Arnoldi. The thick restart does
  the same work for a Hermitian matrix with a Rayleigh-Ritz step, and the
  problems are in the single vector and the missing Hermitian driver, not
  in the restart.
- A non-Hermitian solver of our own. The five `eigs` sites are repaired by
  the settings of stage 1.
- A replacement of LOBPCG in `bsetk/iterative.py`, which works and is
  measured.
- A warm start along a k-path, until a measurement shows a gain
  (measurement 4 shows none).

## Decisions for the maintainer

1. Stage 1 changes numbers that users get today (it repairs them). Go
   ahead with it alone, before any decision on a solver? Settled: the
   maintainer said go ahead on 29 November 2026, and it is built.
2. The check of stage 1: on by default, or the safe settings alone with the
   check as an option? Built on by default, with the cheaper end. It costs
   32 to 49 solves where nothing is missing, against 57 to 291 for ARPACK, and
   a third of the wall time of a call at N=45000. The settings were right
   in every case measured, and at `tol=0` with the default `ncv` ARPACK
   still missed copies in 5 of 20 runs, so the settings are not a
   guarantee. Settled: the check stays on by default. The recommendation was
   to keep it, since it is the only guard against the copies ARPACK drops,
   and a slower right answer is better than a quick wrong one in a
   mean-field loop or an invariant. The maintainer answered "ok, go ahead
   with your recommendation" (30 November 2026). `check=False` and
   `krylov.set_check(False)` remain for a spectrum known to have no
   degeneracies.
3. Stage 2: a solver of our own in numpy, or PRIMME as an optional
   dependency behind the same entry point? The second is less code and a
   compiled dependency, which the package has avoided so far. With the
   check on by default, the block solver costs no more than ARPACK plus
   the check, which is the argument for building it. Built in numpy on
   30 November 2026, after the maintainer's "go ahead" to the report of
   stage 1 (read as this option). PRIMME was not tried.
4. After stage 2, which solver is the default (stage 3). Open. The
   numbers are in "The go/no-go of stage 2": the same solves and the same
   time as ARPACK with the check, within 5%. ARPACK without the check
   took 1.70 s on the 2D case of stage 1, against 2.48 s with it. The
   block solver cannot drop its probe, so if decision 2 switches the
   check off, ARPACK is the faster one again. The block solver has no
   `k<n-1` limit and needs no second solve. ARPACK with the check is less
   code of our own to keep. Settled with the same answer as decision 2:
   ARPACK with the check stays the default and `solver="block"` stays
   opt-in. It gives no gain in time, and its safety net is the same probe,
   so a switch would trade a solver in use for decades for a new one. It
   had five defects found by failure while it was built, and one more limit
   since ("A level on the shift up to rounding"). To be looked at again
   when the whole suite passes with it as the default, it agrees with an
   independent code, and it has been used on real workloads for a while.
5. Whether a comparison against PRIMME or SLEPc may be written in a tracked
   file, or stays internal. Settled with the same answer: internal, outside the
   tracked files.
6. Stage 4 only on a concrete need. Settled with the same answer: not
   built. The time is in the solves and not in the loop (a block solver in
   numpy at 0.96 to 1.02 times ARPACK), so numba would make a second
   implementation to keep and nothing more right. Reversed the same day:
   the maintainer asked for the filter with a GPU kernel ("implement after
   the chebyshev filter, and make sure it works in gpu"), and it is built,
   opt-in ("Built: stage 4").

## Appendix: the prototype

The routine that produced measurements 2 to 4, with its tracing removed,
as a starting point and not as the implementation. `op` applies the Hermitian operator to a block and
the routine returns the `k` eigenpairs of largest magnitude, so for a shift
`op` is the LU solve and the energies are `sigma + 1/theta`. Known defects:
it does not converge when `ncv` is a large part of `n` (N=72 with a block
of 8) or at `tol=1e-6` on the 30-fold level, where the rule that compares
with the `k`-th locked value keeps a tied multiplet wanted for ever; it
copies the basis at every append; it forms every Ritz vector at every
restart; it takes one clean probe as proof.

```python
import numpy as np
import scipy.linalg as dlg

def _orth(W,bases,drop=1e-10):
    for _ in range(2):
        for Q in bases:
            if Q.shape[1]>0: W = W - Q@(Q.conj().T@W)
    if W.shape[1]==0: return W
    q,r,_ = dlg.qr(W,mode="economic",pivoting=True)
    d = np.abs(np.diag(r))
    q = q[:,d>drop*max(d.max(),1e-300)]
    for Q in bases:
        if Q.shape[1]>0: q = q - Q@(Q.conj().T@q)
    return dlg.qr(q,mode="economic")[0] if q.shape[1]>0 else q

def block_eigh(op,n,k,block=4,ncv=None,tol=1e-10,maxrestart=500,seed=0,
               probe=True,X0=None):
    """k eigenpairs of largest |theta| of the Hermitian op (n x b -> n x b)"""
    rng = np.random.RandomState(seed)
    rand = lambda b: rng.randn(n,b)+1j*rng.randn(n,b)
    if ncv is None: ncv = max(2*k+block,k+4*block)
    ncv = min(ncv,n)
    L = np.zeros((n,0),complex) ; thL = np.zeros(0) # locked pairs
    Q = np.zeros((n,0),complex) ; AQ = np.zeros((n,0),complex)
    V = _orth(rand(block) if X0 is None else X0.astype(complex),[L,Q])
    napply = 0 ; nprobe = 0 ; scale = 0. ; probing = False ; ok = False
    for it in range(maxrestart):
        while Q.shape[1]+V.shape[1]<=ncv and V.shape[1]>0: # expand
            AV = op(V) ; napply += V.shape[1]
            Q = np.hstack([Q,V]) ; AQ = np.hstack([AQ,AV])
            V = _orth(AV,[L,Q])
        if Q.shape[1]==0: ok = True ; break # the whole space is locked
        T = Q.conj().T@AQ ; T = (T+T.conj().T)/2.
        th,S = dlg.eigh(T)
        order = np.argsort(-np.abs(th)) ; th = th[order] ; S = S[:,order]
        scale = max(scale,np.abs(th[0]),np.abs(thL).max() if len(thL) else 0.)
        X = Q@S ; res = np.linalg.norm(AQ@S-X*th[None,:],axis=0)
        # the k-th locked value so far: an active pair below it is not wanted
        kth = np.sort(np.abs(thL))[-k] if len(thL)>=k else 0.
        wanted = np.abs(th)>kth*(1.+10*tol)
        conv = res<=tol*scale
        lock = wanted&conv
        nlead = 0 # lock only a leading run, so that no wanted pair is skipped
        while nlead<len(th) and lock[nlead]: nlead += 1
        if nlead>0:
            L = np.hstack([L,X[:,:nlead]]) ; thL = np.concatenate([thL,th[:nlead]])
            L = dlg.qr(L,mode="economic")[0] # keep the locked set orthonormal
        if not np.any(wanted[nlead:]) and (len(thL)>=k or L.shape[1]+Q.shape[1]>=n):
            # nothing wanted is left in this subspace
            if not probe or (probing is True and nlead==0): ok = True ; break
            probing = True ; nprobe += 1 # a fresh block, deflated: any copy left?
            Q = np.zeros((n,0),complex) ; AQ = np.zeros((n,0),complex)
            V = _orth(rand(block),[L,Q]) ; continue
        if nlead>0: probing = "found"
        rest = np.arange(nlead,len(th))
        keep = rest[:max(0,min(max(k+block,(k+ncv)//2),ncv-2*block))]
        # the next block: residuals of the leading pairs that are not converged
        lead = rest[~conv[rest]][:block]
        Rl = AQ@S[:,lead]-X[:,lead]*th[None,lead]
        Q = Q@S[:,keep] ; AQ = AQ@S[:,keep]
        V = _orth(Rl,[L,Q])
        if V.shape[1]==0: V = _orth(rand(block),[L,Q])
    top = np.argsort(-np.abs(thL))[:k]
    return thL[top],L[:,top],dict(napply=napply,restarts=it,probes=nprobe,
                                  converged=ok,nlocked=len(thL))
```
