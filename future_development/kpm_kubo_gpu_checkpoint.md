# The KPM Kubo conductivity on the GPU: checkpoint of 16 December 2026

This is a work in progress, stopped on purpose so that another session can continue it. The
device kernel is written and agrees with the CPU kernel in double precision. The switch is wired
into the moments but that wiring was never run. Nothing was measured on a card. The public
keyword, the test, the timing and the single precision question are all open.

## The goal

The maintainer signed off on 16 December 2026 to put the KPM Kubo conductivity on the GPU,
behind the package-wide switch `gpu.get_gpu()`. It closes the first open item of
`kpm_optical_conductivity.md`, "What is open": the cost is a sparse product and a dense complex
matrix product per block, the natural path is the block recursion of `kpmtk/pairmomentsjax.py`
with a zgemm on the device, and whether single precision is enough for the double moments was
not measured.

The task also asks for `kpm_prec="single"` per call through `gpu.resolve_prec` if it is accurate
enough, one test that the device route equals the CPU route in double precision, and a timing
table on a consumer card (orbitals, moments, vectors, CPU at 6 threads, device double, device
single, single against double relative to the peak). The CPU results must not change.

## What kpmkubo.py computes

Everything comes from one object, the double moment

    mu^ab_nm = g_n g_m Tr[v_a T_n(H~) v_b T_m(H~)] / V,

with H~ = (H - b)/a the rescaled Hamiltonian, g_n the kernel and V the volume. The generator
`moments()` yields one array (nd, nd, M, M) per random vector, with M = 2 npol and nd the number
of Cartesian directions that carry a current. The trace is estimated in `_vector_moments`. For a
block X of probe vectors (one random phase vector, or 64 basis vectors of the exact trace) it
builds the right set R_m = v_b T_m X and the left set L_n = T_n v_a X with the Chebyshev
recursion, and mu_nm = L_n^dagger R_m is one dense matrix product per pair of directions a <= b.
The pair (b, a) is the transpose of (a, b). The cost is 2M sparse products plus N M^2 operations
in the matrix product, which dominates.

Three consumers read the moments on the host, and none of them depends on N: `absorptive()` (the
Kubo-Greenwood part at finite frequency), `reactive_part()` (its Kramers-Kronig transform) and
`bastin()` (the DC tensor, with the Fermi sea). So `h.get_optical_conductivity(integration="kpm")`
and `h.get_dc_conductivity(mode="bastin")` both go through `moments()`, and one device kernel
serves both.

Two routes do not use the double moments: `singleshot()` (the DC Kubo-Greenwood formula, one
Chebyshev series of Im G per Fermi level, linear in the number of moments) and
`sum_rule_weight()`.

## The design

The seam is `moments()` alone. The random vectors are still made on the host with the same
generator, so the same X feeds both backends, and the device route gives the CPU sample vector by
vector. The device kernel returns complex128 arrays (nd, nd, M, M) on the host, so the three
consumers do not change. The estimator is the one of the CPU: only a <= b is computed, the pair
(b, a) is the transpose, and nothing is symmetrized in (n, m), since that symmetry holds only for
the exact trace.

The device kernel is the new module `kpmtk/doublemomentsjax.py`.

- H and the velocities are in ELL form, as in `pairmomentsjax.py`, so a sparse product is a sum
  of whole-row gathers. The velocity v_a(k) has the entries of H(k) times the bond vector, so H
  and every v_a share one pattern at every k-point. One gather per slot then serves H and all
  the velocities in the right recursion, and the kernels compile once per call. The pattern is
  built from the entries of `_Operators` directly, with no sparse matrix. Two entries (i, j) of
  different lattice vectors keep one slot each, so the pattern does not depend on k.
- The right set stays on the device in blocks of Br polynomials. The left set is never stored
  whole: it runs in strips of Bl = 32 polynomials, and each strip is contracted with the right
  block as soon as it is built. So nearly all of the budget goes to the right set. The left
  recursion is repeated once per right block, M/Br times. The CPU kernel splits the budget in two
  equal blocks, so for the same memory it repeats the left recursion about twice as often.
- Every block has the same shape, so nothing compiles twice. The last block runs a few
  polynomials beyond M and they are dropped. The last block of the exact trace is padded with
  zero columns for the same reason.
- The products run in the precision of the recursion, with `Precision.HIGHEST`, and the moments
  are summed on the host in double precision.
- The k-points are a loop on the host, with H(k) and the velocities of one k-point on the device
  at a time. A vmap over k would multiply the stored set.
- `memory=` (GB, default 2) is reused as the budget of the device arrays. `block_sizes()` counts
  the right block, the left strip twice (the strip and the copy that the product may make), six
  vectors for the two recursions, and the ELL arrays. This count is a guess. It has to be
  calibrated against the measured peak of the card.

The rescaling is folded into the data on the host in double precision (H/a), and the shift b/a
goes to the device as a scalar of the real type of the precision. A float64 scalar would promote
the complex64 vectors to double without any sign of it.

## What is written and what works

- `src/pyqula/kpmtk/doublemomentsjax.py`, the device kernel: `Pattern`, `operators`,
  `block_sizes`, `vector_moments`.
- `src/pyqula/conductivitytk/kpmkubo.py`: `moments()` takes `kpm_prec` and routes to the device
  when the switch is on and at least one direction carries a current. The CPU branch makes the
  same calls as before.

The kernel was compared with `kpmkubo._vector_moments` by calling `vector_moments` directly, on
jax's CPU backend, with 4 threads. No card was used. The model is the Haldane model
(t2 = 0.2) in a supercell with onsite disorder of width 0.3, with one random phase vector. The
error is the largest difference of a raw moment, divided by the largest moment.

| orbitals | nk | M | columns | blocks (Bl, Br) | double | single |
| --- | --- | --- | --- | --- | --- | --- |
| 18 | 2 | 46 | 1 | (23, 46) | 6.2e-16 | 6.9e-7 |
| 18 | 2 | 46 | 1 | (3, 23) in double, (10, 46) in single | 6.2e-16 | 6.6e-7 |
| 8 | 1 | 40 | 5 | (20, 40) | 5.2e-16 | 2.5e-7 |

The second row has a budget of 3e-5 GB, which forces several blocks on both sides and a padded
last strip (16 strips of 3 for 46 polynomials). So the block bookkeeping, the padding and the
complex hoppings are covered in double precision. The single precision numbers are for 18
orbitals and for the raw moments. They say nothing yet about the conductivity of a large cell.

## What is untested

- The routing inside `moments()` was written after the comparison above and was never run, not
  even imported. This includes the closure that holds the operators of one k-point, the padding
  of the exact trace, and the case with several k-points per sample.
- Nothing ran on a card: no timing, no peak memory, no check that the single precision route
  stays in complex64 on the device.
- The existing KPM conductivity tests and the GPU tests that touch the KPM were not run after
  the change.

## Next steps, in order

1. Run the wired route once: `kpmkubo.moments` under `gpu.set_gpu(True)` against the CPU, in
   double precision, with a seeded stochastic trace, nk = 2 and a small `memory=`. Then run
   `tests/conductivity/test_kpm_conductivity.py` and `test_kpm_finite_temperature.py`, to see that
   the CPU path gives what it gave.
2. On the card, read the peak memory (`jax.devices()[0].memory_stats()`) for one large case in
   each precision and set the constants of `block_sizes()` from it. Check on the way whether the
   strip of 32 is a good size (16, 32, 64, M).
3. Measure single against double on the card, at the largest N and M of the timing table and
   with the same seed: the absorptive spectrum relative to its peak, and the Bastin tensor apart
   from it (sigma_xy on the plateau of the disordered Haldane supercell, sigma_xx in the gap).
   The Bastin integral weights the high moments with n and with 1/(1 - e^2)^2, so it is the
   sensitive one.
4. Decide the default from that number and finish `_resolve_prec`. Then add `kpm_prec=None` to
   `optical_conductivity`, `dc_conductivity` and `_dc_bastin`, with their docstrings, and refuse
   `kpm_prec="single"` in `_dc_singleshot` (see the open questions). Add a line on the device
   route to the Cost section of the module docstring.
5. Add the test, `tests/conductivity/test_kpm_conductivity_gpu.py`: the raw arrays of `moments()`
   on both backends in double precision at about 1e-10, on a small disordered Haldane supercell,
   with a seeded stochastic trace, nk = 2, and a tiny `memory=` so that Br < M and M is not a
   multiple of the block. Add a spy on `doublemomentsjax.vector_moments`, as
   `test_excitonic_optics_gpu.py` does, since a switch that never took effect also passes.
6. The timing table: disordered gapped honeycomb supercells of about 1e4, 1e5 and 1e6 orbitals,
   npol of 86 and 171, one vector, the second vector timed so that the kernels are compiled. Time
   `moments()` alone, since the Lanczos bounds and the energy integrals stay on the host. The CPU
   column is at 6 threads; check `numba.get_num_threads()` after `parallel.set_num_threads()`.
7. Run the KPM conductivity tests and the GPU tests that touch the KPM again, then write the
   documentation surfaces from the results.

## Open questions

- Single precision. On the card the dense product in double precision is expected to be about
  as fast as the CPU, since a consumer card does float64 at a small fraction of float32. So the
  port pays mainly in single precision, and its accuracy decides the interface. The only numbers
  so far are the 2.5e-7 to 6.9e-7 of the raw moments at 18 orbitals above. If plain single is not
  enough for a large cell, the next thing to try is the product over chunks of rows in complex64
  with the M x M partial sums added in complex128, before giving up on single.
- The default precision on the device. `gpu.resolve_prec(None)` gives single on the device. For
  now `_resolve_prec(None)` returns double everywhere, so that the unfinished code never changes
  a number without being asked. The rule of the accurate defaults decides it once the error is
  measured: single as the default if it is good to about 1e-6 of the peak, or stated in the
  docstring if double costs more than about 3 times as much.
- `singleshot()` and `sum_rule_weight()` stay on the CPU in this design. They are linear in the
  number of moments, so the dense product that fits the card is not there. With the switch on
  they would then run on the CPU in double precision, and `kpm_prec="single"` with
  `mode="singleshot"` has to raise. Whether the single-shot route should also go to the device
  is not decided.
- Small systems. There is no size floor that keeps a small cell on the CPU when the switch is on.
  The crossover has to come from the timing table.
- With the moments on the device, the energy integrals on the host (0.7 to 11 s per vector for 81
  frequencies in the earlier measurements, more for the reactive part) may become the largest
  cost. They do not depend on N and were left alone.
- This file is not yet in the index of `future_development/README.md`.
