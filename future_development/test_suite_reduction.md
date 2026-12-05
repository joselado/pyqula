# The reduction of the test suite, 5 December 2026

The question was which tests we can remove so that the whole suite runs in 15 to 20 minutes
and still checks that the physics of the code is correct as it is now. The suite then
collected 6106 tests and took about 62 minutes at four threads, the examples included. After
the reduction it collects 1272 tests and takes 18 minutes at four threads on an idle
six-core workstation (1260 passed, 3 skipped, and the 2 failures of 015559c0 described at
the end). The rule that followed, that a new test checks physics
and the suite stays under 30 minutes, is in the Tests section of `CLAUDE.md`.

## How the tests were sorted

Every test function got one tier and one action (keep, keep N of its parametrized cases, or
remove), from a reading of the code, and then the measured time of each test was attached.

- Core: a physical invariant that no other kept test checks. An analytic limit, a sum rule,
  a symmetry, a quantized invariant, two independent methods that agree, independence from
  the initial guess, or agreement with a paper. Every user-facing feature keeps at least one.
- Redundant: physics that a kept test already checks. A second route to the same number, the
  same invariant on one more lattice, a regression of a narrow past bug. Removed.
- Guard-physics: a refusal that prevents a silently wrong number. Thinned to one case.
- Api and legacy: error wording, unknown-keyword refusals, option names in any case,
  registries, aliases, renamed keywords, return shapes, the file-writing switch, thread
  counts. Removed, with a few exceptions that are the only test of a mechanism
  (`check.require_sublattice`, `keywords.canonical`, `filewrite.resolve`, `gpu.set_gpu`,
  `parallel.set_enabled`, the cross-registry case check).

| tier | tests before | tests kept | minutes before | minutes kept |
|---|---|---|---|---|
| core | 2370 | 1077 | 18.6 | 12.8 |
| redundant | 1771 | 5 | 17.1 | 0.0 |
| guard-physics | 372 | 141 | 0.5 | 0.3 |
| api | 1221 | 32 | 5.2 | 0.4 |
| legacy | 50 | 0 | 0.3 | 0.0 |
| examples | 322 | 16 | 11.0 | 0.5 |

The minutes are a sum over three shards that ran at the same time, so they are inflated by
contention. What matters is the ratio: the kept tests take 27% of the time. Note that the
time was in the redundant physics and in the examples. The api tests were many but cheap.

Each removed test named the kept test that covers it, and these names were checked across
all folders. One link was broken (the up/down symmetry of the magnons), and that test was
kept, together with one non-collinear Goldstone test.

## What changed besides deleting tests

- `tests/examples` runs 15 `smoke` examples, one or two per topic folder. The rows `run` of
  `examples_status.tsv` run too with `PYQULA_FULL_SUITE=1`, the sweep to do before a release.
- `tests/qutecipy` is vendored and must stay verbatim, so its conftest deselects all but 12
  cases, the parts of the port that pyqula calls. `PYQULA_FULL_SUITE=1` runs all of it.
- The parametrizations were shrunk in place, keeping the cases each reason named. The corner
  charge keeps the 3/4 stack case of the paper, because 0.5 alone cannot see the sign.

## What is left untested on purpose

- The registries of string options lose their only test: the BSE (`solver=`, `screening=`,
  `gauge=`, `metric=`, `unfolding=`), the magnons (`by=`, `method=`, `convention=`), chi
  (`integration=`, `kernel=`, `broadening=`), the transport (`component=`, `integration=`,
  `selfenergy_method=`, the didv `method=`), the DOS mode, the guess and jax solver names,
  the AHC and QGT options and the k-point labels. A typo still raises, but nothing checks that
  the message lists the accepted names. The maintainer chose this over one loop test.
- The refusals of renamed keywords (`Q` to `q`, `nrand` to `ntries`, `mu=`, the verbose
  aliases).
- Small code paths with no physics: `__radd__`, `print_hamiltonian`, `enforce_eh`,
  `reduce`, `refine_delta`, `scale_left_coupling`, the LAPACK SVD fallback, keyword
  forwarding in `get_tmatrix`.

## Gaps found that the reduction did not create

- `get_cotunneling_didv` and `kondo_spectrum` were tested only on the chain and a 0D
  cluster. A 2D and a 3D case would have to be written, in `tests/kondolattice`.
- No test checks the spinon response at 200 sites. The 200-site condition is a design rule,
  not a test.
- The whole-suite run before the reduction found three physics failures from 015559c0 (the
  basis of degenerate levels in operator-resolved quantities): the two ribbon helical-edge
  tests and the TBG in-plane field test. They pass at 8384bade. Each operator now fixes its
  own basis inside a degenerate level, so the products of y, sz and the velocity taken from
  separate passes lose their meaning in a symmetric ribbon. Open. The armchair ribbon test
  (`test_quantum_spin_hall_armchair_ribbon_has_helical_edge_states`) was removed as
  redundant with the zigzag one, which fails on the same bug; it is still the cleanest probe
  of it, so the repair can run it from `git show 077e60e2:tests/ribbon/test_armchair_ribbon_bands.py`.
