# What can still be improved in the mean field, 30 November 2026

The maintainer asked whether anything about the self-consistent mean field can be
improved or fixed. In the following we first list what the audit records already
leave open for the mean field, then what this survey found that no record has. The
survey was made at `f55ca77`. It read the main loops of `scftk/densitydensity.py`
and `scftk/spinspin.py`, the helpers of `meanfield.py` and `scftypes.py`, and ran
one probe. The new findings were repaired the same day, at the maintainer's
request; the section "Repaired" at the end says how, and what it measured.

## Already recorded as open

These are in `open_items.md` with the measurements in the record each one names.
They are repeated here only as pointers, so that the mean field has one list.

- The qtci density matrix of the mean field interpolates the raw band energies,
  without the `centred=` that the qtci DOS needed. Read, never run
  (`open_items.md` item 3).
- The KPM mean field has a second fixed point held by the Chebyshev broadening, on
  the 66-state honeycomb flake (`sparse_kpm_mean_field.md`, item 4). Diagnosed on
  14 December 2026 as two stationary points that both engines hold; what is left is
  the cycle of the lagged Fermi level and, for the sparse loops, the readout of the
  returned Hamiltonian
  (`open_items.md` item 1).
- `get_fermi4filling_kpm` called alone expands the unshifted Hamiltonian, so in a
  degenerate shell its density matrix is up to 0.5 electrons off. The loop itself
  does not see it (`sparse_kpm_mean_field.md`).
- The jax Newton solvers: `kick_steps=60` was tuned on one system, and
  `newton_krylov` crawls on damped steps (`bug_audit_3.md`).
- The exact mean field on the 66-state flake stalls at a residual of 5e-6
  (`sparse_kpm_mean_field.md`).
- How far a fractional charge should reach beyond the normal-state mean field
  (`sparse_kpm_mean_field.md`).
- Never run: `constraints=["no_magnetism"]` and its in-plane variants, a converged
  paired KPM loop, the jax density matrix in single precision (`bug_audit_6.md`).
- A Broyden or Anderson step in `_run_anisotropic_scf` would remove the need to
  tune `mix` by hand (`guide_figures_followups.md`).

## The dense convergence check gets weaker as the system grows

This is the one finding of the survey that gives wrong numbers. The plain loop of
`generic_densitydensity` and the loop of `_run_anisotropic_scf` (every spinful
`h.get_mean_field_hamiltonian()`) stop when `diff_mf` is below `tol`. For a dense
mean field, `diff_mf` is the mean of the change over all $N^2$ entries of each
matrix (`scftk/densitydensity.py`, `diff_mf`). A Hubbard $U$ mean field has about
$2N$ nonzero entries, the onsite and the spin-flip ones, so the mean is diluted by
roughly $N/2$, meaning that the change per entry allowed at `tol=1e-5` grows
linearly with the number of orbitals.

`mean_field_tolerance_probe.py` measures it on spinful honeycomb islands, with
$U=2$ at half filling from an antiferromagnetic guess. It converges each island at
`tol=1e-5` and at `tol=1e-10` and compares the local moments.

| sites | iterations at 1e-5 | largest entry change at the stop | largest error of a moment |
|---|---|---|---|
| 36 | 35 | 1.0e-3 | 1.1e-3 |
| 144 | 22 | 5.3e-3 | 4.6e-3 |
| 324 | 16 | 1.8e-2 | 9.8e-3 |

The number of iterations falls as the island grows, which is the dilution and not
faster physics: at `tol=1e-10` the three islands take 125, 144 and 147
iterations. A local moment of 0.75 is then wrong in its second digit at 324
sites, and the loop reports `converged=True`.

The shipped example `examples/0d/scf` (576 sites, $U=1$, ferromagnetic guess) is
milder. At `tol=1e-5` its largest moment is 0.6637 and at `tol=1e-8` it is 0.6642,
and the moments differ by at most 1.3e-3. The error depends on how slowly the
loop approaches its fixed point, not only on the size, so a small error on one
example does not bound it on another.

The two earlier records that touch `diff_mf` do not cover this. The sparse branch
was changed in `sparse_kpm_mean_field.md` to average over the stored entries,
exactly because of this dilution, and kept the dense branch "as before" without
measuring it. `tetrahedron_density_matrix.md` ("The norms of the solvers") calls
the three norms of the solvers deliberate, but compares them on an 8 x 8 matrix at
fixed size, so the growth with size was not part of that decision.

What a repair could be, for the maintainer to choose:

- Average a dense matrix over its nonzero pattern, as the sparse branch does, for
  instance over the entries where either mean field is above a small fraction of
  its largest entry. This keeps `tol` per entry, so the meaning of `tol` stays
  what the sparse loop already uses.
- Use the largest change of any entry, the max-norm that the scipy solvers and
  `scf.residual` already report. This makes all loops hold the same number, at
  the price of more iterations for a bulk mean field where many entries move.
- Keep the check and scale the default `tol` with the size. This is a gate on the
  system size, and the maintainer has rejected a measured size threshold
  before in favour of fixing the slow operation itself, so it is listed only
  for completeness.

Any of the first two makes large dense loops take more iterations, so tests with
a fixed `maxiter` and the timings in the guide may move.

## A spinless and a spinful mean field treat MF.pkl differently

`generic_densitydensity` (every spinless `h.get_mean_field_hamiltonian()`, and
the qtci and triangle routes) has `load_mf=True` by default, so it starts from an
`MF.pkl` left in the working directory by an earlier run of the same shape, and
it writes one. `VJinteraction`, the spinful route, neither reads nor writes the
file and refuses `load_mf=` with a `TypeError`. So the same call depends on the
working directory for a spinless Hamiltonian and not for a spinful one. The write
side is already recorded in `audit_open_decisions.md`; the read side is not. The
choice is whether `load_mf` should default to `False` everywhere, or be accepted
by `VJinteraction` too.

## Code with no caller

None of these is reached by a public call, and since 15 November 2026 the
maintainer's rule is that such code can be deleted without a decision. They were
not deleted here.

- `scftk/mixing.py`, the class `Mixing`, whose only use is a commented line in
  the plain loop of `generic_densitydensity`.
- `meanfield.broyden_solver`, whose only use is a commented line in
  `scftypes.py`. `solver="broyden_mixing"` is the working Broyden step.
- `meanfield.enforce_pwave`, with no caller.
- `scftypes.scfclass` and `scftk/updatescf.py`, the old SCF object. Its only
  caller is `tests/scf/test_removed_coulomb_interaction.py`, which checks that
  `setup_interaction` refuses a Coulomb mode. The class itself was not read or
  run by this survey, so whether it still works is not known. `bug_audit_9.md`
  lists `updatescf.py` as reached only from it.

## Smaller items

- The guess of `generic_densitydensity` loads `MF.pkl` inside a bare `except:`,
  so a corrupt file falls back to a random guess, as intended, but so does a
  `KeyboardInterrupt` during the load. `except Exception:` is enough.
- `tests/scf/test_hubbardscf_collinear_constraint.py` still names the deleted
  `scftypes.hubbardscf` in its docstring. The test itself calls
  `meanfield.hubbardscf`, which exists.

## Repaired

The maintainer chose the repairs on 30 November 2026: "normalize to number of
sites" for the check, then "fix also the other items", with `load_mf=False` as the
default for `MF.pkl`.

**The check per site.** For a dense matrix `diff_mf` now sums the modulus of the
change over the entries and divides by the number of sites (`number_of_sites`, the
electron states over the spin degeneracy), and the three loops that call it pass
it. The sparse branch keeps its mean over the stored entries, which was already
intensive and was measured against the floor of single precision of the KPM loop
(`sparse_kpm_mean_field.md`); dividing it by the sites instead would make it
stricter by the number of stored entries per site and could put the default `tol`
at that floor. The same probe, on the repaired code:

| sites | iterations at 1e-5 | largest entry change at the stop | largest error of a moment |
|---|---|---|---|
| 36 | 74 | 9.0e-6 | 8.5e-6 |
| 144 | 85 | 9.9e-6 | 2.1e-5 |
| 324 | 85 | 2.0e-5 | 4.8e-5 |

The largest change of an entry at the stop is now `tol` at every size, and the
number of iterations no longer falls as the island grows. The error of a moment
still grows slowly, from 8.5e-6 to 4.8e-5, because the slowest mode of the map
becomes slower in a larger island. This is the convergence rate and not the
check. The price is more iterations at the default `tol`, 2 to 5 times more on
these islands, and 1.3 to 1.7 times more at `tol=1e-10`.

**MF.pkl.** `load_mf` defaults to `False` in `generic_densitydensity` and in
`generic_densitydensity_kpm`, and `VJinteraction` accepts it (its jax route refuses
it). One helper, `load_cached_mf`, reads the file, checks the shape and returns
`None` when the file is missing, unreadable or of another shape, which replaces
the two bare `except:` blocks. The spinful loop still writes no `MF.pkl`. The five
KPM benchmark examples lost their `kpm_only = dict(load_mf=False)` workaround.

**Code with no caller.** Deleted: `scftk/mixing.py`, `scftk/updatescf.py`,
`scftypes.scfclass` with the helpers only it used, and `meanfield.expectation_value`,
`enforce_pwave`, `enforce_eh` and `broyden_solver`. `scftypes.py` keeps
`selfconsistency` and `guess`, which 18 examples call. The docstring of the test that
named the deleted `scftypes.hubbardscf` was corrected.

Tests: `tests/scf/test_mean_field_tolerance_per_site.py` (the check reads the same
at 10, 100 and 1000 sites, and a 36-site island at the default `tol` is within 1e-4
of the converged moments, 1.1e-3 before) and `tests/scf/test_load_mf_default.py`.

## What the per-site check changed in the suite

The check per site is stricter than the old mean by the matrix dimension squared over
the number of sites, n²/N: 4N for a spinful mean field and 16N for a Nambu one. So
the same `tol` is stricter also for a small cell, 4 times for one spinful site and 16
times for one Nambu site, and not only for a large one. A `tol` set close to the floor
of a loop can no longer be reached. Twelve tests that pass on HEAD failed on the
working tree, and so did the new KPM `load_mf` test, whose parameters were wrong. We
ran each case on both trees at the old `tol` and at the `tol`
converted by n²/N, and they fall into three groups.

**An early stop hid a different answer.** These tests passed because the loop stopped
before it reached the state it was converging to.

- `test_island_hubbard_scf`: the recorded -2.99749 was 2.5e-3 from the converged
  moment, -2.9999999998, which both trees give at a tight `tol`. It is re-recorded.
- `test_ansatz_holds_the_uniform_chain` (spinon): with `hold="phases"` the two-site
  cell leaves the uniform chain, a saddle point, for the dimers at -J/4 per site.
  HEAD does the same at `tol=1e-9`. The test passed because the loop stopped at
  iteration 23, near the saddle. It now holds the uniform family with
  `hold="pattern"`.
- `test_polarized_chain_converges_with_a_small_temperature` (SzSz): its reference at
  nk=40 has the same pair of states at the Fermi level as nk=60 and nk=100, and at
  the default T it locks into a two-cycle from iteration 50 on, on HEAD as well. It
  passed because the loop stopped at iteration 31. The reference is now taken at
  T=1e-2 too.
- `test_sc_gap_vs_temperature_is_bcs_like_and_mesh_independent`, now
  `..._solves_the_gap_equation_on_every_mesh`: the gap equation
  on the same mesh gives Tc = 0.5002 Delta(0) at nk=20, 60 and 200, so T=Delta(0)/2
  is at Tc. The exact gap there is 0.031 (nk=20) and 0.037 (nk=60). The 0.078 and
  0.109 measured before were stops in the critical slowing down, and the asserted
  gap of more than 0.05 Delta(0) does not exist. The test now compares the loop with
  the gap equation at T = Delta(0)/4, 0.4 Delta(0) and 3 Delta(0)/4. The curve is
  mesh independent because two k-points sit exactly at the Fermi level on every one
  of these meshes, so r = tanh(r Delta(0)/2T), a two-level gap equation and not the
  flat-density BCS one. `bug_audit_2.md` and `bug_audit_4.md` still quote the old
  numbers as they were measured then.

**A `tol` set at an old floor.** We converted these by n²/N, so the loop stops where it
stopped before: the spiral of `tests/magnon/test_realspace_tdhf.py` (factor 4L²), the
Weiss field of `tests/spinon/test_spinon_bond_rpa.py` (8, a slow tail that falls like
the iteration count to the power -1.5), `test_qtci_bdg_random_guess.py` (16, the slow tail
needs 1083 iterations at the default) and the exact loop of
`test_fractional_filling.py` (132).

**The KPM loop shares its `tol` between two measures.** `generic_densitydensity_kpm`
stops when both the change of the field and the filling error of its lagged Fermi
level are below `tol`. On the 33-site flake of `test_fractional_filling.py` at 400
polynomials, the field wanders between 1e-4 and 1e-2 per site and never settles,
while the charge bound needs a filling error below 7.6e-5. HEAD stopped there after
73 iterations, because its field change was diluted 132 times and the filling error
was not. No single `tol` does both now, so the KPM half of that test runs a fixed 400
iterations and asserts the charge. This is left open: a `tol` above the floor of the
field also loosens the charge. No keyword was added for it. Decided and built on 1
December, see "The charge of the KPM loop, 1 December 2026" below.

All five KPM benchmark examples run. `examples/2d/kpm_scf_benchmark` needed
`maxiter=400` instead of 150: its exact loop on the spinful honeycomb, 8 times stricter
per site, reached 1.15e-4 against `tol=1e-4` at the old cap. The U case there now
agrees between the exact and the KPM loop to 6.9e-7 in energy, 9.5e-6 before.

Of the other 20 examples that set `tol` or `maxiter` for a mean field, one failed:
`examples/1d/spin_stiffness`, where the spiral at the smallest angle, 0.011, relaxes
slowly and needs 1004 iterations at `tol=1e-4` per site, as many as HEAD needs at the
equivalent 2.5e-5. Its `maxiter` is now 3000.
The mean-field snippets of nine guide pages (mean field, exchange, pseudofermions,
superconductivity, Hamiltonian, excitons, ultracell, topological invariants, spin
response) were run in order. All run, except the first one in a field on the
pseudofermion page, which also fails on HEAD from its random guess, as that page says.

## The time-reversal constraint, 1 December 2026

The maintainer decided on 1 December a full time-reversal projection of the mean field,
as a constraint of its own, `constraints=["time_reversal"]` (`open_items.md`, "Decided on
1 December 2026, to build"). The split that kept Im(b_i) of every spin component in
`no_magnetism` failed because it also kept Im(b_0), the imaginary spin-independent part of
a bond, which is odd under time reversal (`overnight_2026_12_01.md`, "Decided").

The constraint replaces the mean field at every lattice vector R by the average with its
time-reversed copy. For a spinful mean field the time reversal is i s_y K on every
orbital, so the block is (m + s_y m^* s_y)/2, meaning that of every spin block
b_0 + b.s it keeps Re(b_0) and i Im(b) and removes Im(b_0) and Re(b). For a spinless one
it is (m + m^*)/2. The map m -> s_y m^* s_y squares to one, so the average is a
projection, and it keeps the hopping at -R the Hermitian conjugate of the one at R.

With Nambu, in the spinor (c_up, c_dn, c_dn^dag, -c_up^dag) of each site, the anomalous
block transforms with the same s_y (.)^* s_y as the electron block, so both anomalous
blocks are projected in the same way and the hole block is rebuilt from the projected
electron block. This fixes the gauge of the pairing: a real s-wave gap is kept, and of a
complex one only the real part stays. A state with a common phase of its pairing is time
reversal symmetric up to a gauge rotation, and the constraint turns it into the real
gauge. We did not refuse Nambu for this, since the fixed points of a loop under the
constraint are exactly the time-reversal symmetric states in that gauge.

Measured, `tests/scf/test_mfconstrains_time_reversal.py`:

- On a random spinful and spinless mean field, the projection applied twice equals the
  projection to 1e-13, the pairing of R and -R holds to 1e-13, a sparse mean field gives
  the dense result, and every spin block keeps exactly Re(b_0) and i Im(b).
- An independent oracle: the Bloch matrix of the projected random mean field has
  E(k) = E(-k) to 1e-12, and in the spinful case every level twice at k=0 and at
  (1/2,0), where the random mean field differs by more than 1e-2. The same Kramers pairs
  hold for the Bogoliubov-de Gennes matrix at k=0 of a Nambu mean field with Rashba,
  an exchange field and an s-wave gap, whose hole block stays minus the time reversal of
  the electron block.
- The case of the record, honeycomb with real hoppings, V1=3, filling 0.3, nk=12 and a
  ferromagnetic guess, ends under `["time_reversal"]` with a moment below 1e-6 and no
  imaginary spin-independent term on any bond (below 1e-12). The unconstrained run is a
  magnet, and the projection changes its mean field by more than 1e-3.
- The Kane-Mele model with V1=1 and V2=0.5 at half filling, converged from a Kane-Mele
  guess, is left unchanged to 1e-9. Its mean field holds the Fock renormalization of the
  spin-orbit hopping, an imaginary bz above 1e-3, which `no_magnetism` removes.

## The charge of the KPM loop, 1 December 2026

The maintainer decided on 1 December that the KPM loop checks the filling error of its
lagged Fermi level against `tol` over the number of states, so that the charge stays
within `tol` whatever the floor of the field, with no new keyword (`open_items.md`,
item 17). `generic_densitydensity_kpm` now compares the charge error, the filling error
times the number of electron states, with `tol`, both in the convergence check and in
the extra step on the same mean field taken when the returned density matrix misses the
charge. The change of the field is still measured per site, as before.

On the 33-site flake of `test_fractional_filling.py` (66 states, V1=1, mix=0.2,
npol=400, maxiter=600), the charge of the returned density matrix, before and after:

| tol | filling 0.25, before | iterations | after | iterations | filling 16/66, before | after |
|---|---|---|---|---|---|---|
| 3e-2 | 0.50 | 41 | 1.7e-4 | 52 | 0.51 | 1.1e-6 |
| 1e-2 | 0.16 | 50 | 5.6e-5 | 60 | 0.16 | 3.6e-7 |
| 3e-3 | 2.3e-2 | 64 | 1.5e-5 | 68 | 3.5e-2 | 1.1e-7 |
| 1e-3 | 3.2e-5 | 79 | 3.2e-5 | 79 | 6.3e-3 | 4.3e-8 |
| 3e-4 | | | 2.0e-6 | 98 | | 4.8e-9 |
| 1e-4 | | | 6.1e-7 | 122 | | 9.2e-9 |
| 1e-5 | | | not converged | 600 | | not converged |

So the charge is now within `tol` at every `tol` that converges, at the price of up to 27%
more iterations, and before it was off by up to 0.5 electrons at a loose `tol`. The field
of this flake does not settle: at `tol=1e-5` its change per site is still 1.2e-3 and
7.6e-4 after 600 iterations, while the charge error is already below 1.2e-4. So the
loops down to `tol=1e-4` stop on an iteration where the change of the field dips below
`tol`, and `tol=1e-3` sits at the level of the wander rather than clearly above it.
Before, the loop stopped at `tol=3e-2` with the charge 0.5 off, since its filling error,
7.5e-3 per state, was below `tol` and the extra step did not fire. The KPM half of
`test_fractional_filling.py` now converges at `tol=3e-2` and `tol=1e-3` and asserts the
charge to `tol`, instead of running a fixed 400 iterations.

The single precision of the card sets a floor on the charge itself. On the card, a
spinful honeycomb island with U=2 at filling 0.4, npol=200 and the default `tol=1e-5`:

| states | precision | iterations | charge error at the end | lagged charge, last 10 iterations |
|---|---|---|---|---|
| 1600 | double | 82 | 5.1e-7 | 9e-7 to 3e-7, falling smoothly |
| 1600 | single | 82 | 5.6e-6 | 2e-7 to 2.8e-5, noisy |
| 6400 (sparse) | single | 80 | 3.5e-6 | 3.5e-6 to 1.0e-4, noisy |

Both converged in the same number of iterations as the field, but in single precision
the lagged charge is noise of about 1e-8 per state, and the 6400-state loop stopped on
an iteration where the noise dipped below `tol`. Extrapolated, not measured: at a few
times 10^4 states the noise is above 1e-5 on most iterations, so the default `tol` on
the card in single precision would stop only by chance, and at 10^5 states not at all,
while `kpm_prec="double"` or a `tol` above about 1e-8 times the number of states
converges. This is not decided. The four rules point two ways, double precision as the
accurate default or a refusal of a `tol` below the floor of single precision, and the
choice is the maintainer's. Double precision took 1.7 times longer at 1600 states on
the consumer card, but there the overhead dominates, and this card runs float64 at
about 1/70 of float32, so at a large size the cost is far above the 3 times of the
rule; it was not timed.

## The convergence contract, 1 December 2026

The maintainer decided on 1 December: a mean-field loop is converged when its field
changes by less than `tol` and the density matrix it returns holds the requested charge
to `tol` in total, |N-N0| < `tol` electrons per unit cell, in every engine. A loop that
cannot reach both raises `MeanFieldConvergenceError` with a message that names what held
it. This replaces the per-state check of the KPM loop of `VJinteraction`, the warning of
the paired loops and their raise without an SCF object.

**What we built.** Every engine records the charge of the density matrix it returns,
`scf.charge`, `scf.charge0` (None at a fixed `fermi=`) and `scf.charge_residual`. The
exact engines take the trace of `scf.dm[(0,0,0)]`, the KPM loops the trace moments of
the last expansion, since they store only the entries the interaction reads.
`scftk/convergence.py` holds the one predicate, `check_charge`: a miss makes the loop
not converged and sets `scf.held_by` to what held it, `"zero_temperature"` (an exact
loop at T=0), `"kpm_single"` (the noise of the trace in single precision), `"kpm_nambu"`
(the KPM loop of a Nambu Hamiltonian at a filling, which takes the Fermi level of the
normal state), `"paired"` (the chemical potential of a paired state, with the message of
`BdGFermiLevel.held_message`), `"charge"` or `"stop_file"`; None is the field.
`require_converged` is the one raise site, it writes the remedy (`kpm_prec="double"`,
T>0, `fermi=`, a finer `nk`, `maxiter`) and keeps the SCF object as `.scf`, so
`check_convergence=False` also returns the object of a paired loop that misses. The
paired plain loops hold |N-N0| itself next to the step of the offset (option (b) of
`bug_audit_6.md`), except once the step gave up or crawls, where the loop stops on its
field and the final check names the cause. Both KPM loops now hold the charge in total
and take the extra step on the same mean field. In single precision they give up after
ten iterations in a row with the field below `tol` and the charge above it. In double
precision only the stops count, where the charge still misses after the extra step:
counting every iteration stopped the 66-state flake of `test_fractional_filling.py` at
`tol=3e-2` with the charge 3.6e-2 off, where the loop converges with 1.7e-4 a few
iterations later, since a field that wanders below a loose `tol` leaves a lagged charge
above it for a while. The message of the paired loops
named `mu=`, which the loops refuse; it now names `fermi=`.

**Dry run, before any raise.** We logged |N-N0| of every loop at the end of the loop,
with the final-check predicate, before option (b) went into the paired loops. The
typical call, `get_mean_field_hamiltonian(U=2.0, filling=0.15, mf="ferro")` on five
lattices at fillings 0.15, 0.3 and 0.5, holds the charge to 1.1e-9 or better.

| run | loops | tests with a loop | converged, charge missed |
|---|---|---|---|
| `tests/scf`, 751 passed | 571 | 309 | 7 tests: 2 exact at T=0 (5.7e-4), 1 KPM Nambu (2.8e-2), 1 paired crawl (the flat band test, which raised already), 1 paired "flips" (0.1), 2 paired "window" (3.5e-3 at `tol=1e-10`, 0.15) |
| `tests/ultracell`, `spinon`, `kondolattice`, 272 passed | 131 | 65 | 3 tests: 2 paired ultracell loops at a tight `tol` (2.7e-11 for 1e-11, 2.7e-7 for 1e-7), 1 ultracell held by the window (0.133) |
| 19 examples | 46 | 19 | 1: `examples/2d/kpm_scf_benchmark_SC`, its KPM Nambu loop (4.4e-3) and its exact triplet loop held by the window (7.0e-2) |

Loops already not converged that also missed: 16 KPM tests that stop after a few
iterations, 2 paired and 1 exact. `examples/1d/zigzag_ribbon_SCF` already fails in its
field (3.6e-5 against `tol=1e-5` at 1000 iterations), before any change, and
`examples/2d/ultracell_meanfield` crashed in the logging hook of the dry run (a mesh
given per direction), which is repaired.

**What changed in the tests.** With the contract built, `tests/scf`, `tests/ultracell`,
`tests/spinon` and `tests/kondolattice` gave 3 failures in 1032 (run `contract-suite1`).
The T=0 reference of `test_densitydensity_bdg_energy.py` is now checked as not converged
with `held_by="zero_temperature"`; the KPM Nambu loop of `test_bdg_total_energy.py`
runs with `check_convergence=False` and checks `held_by="kpm_nambu"`, since it tests the
double counting; the ultracell state with no level at zero energy is checked as raising
with the window of the pairing; the unit tests of `warn` became tests of `cause` and
`held_message`. The two paired ultracell loops at a tight `tol` now converge, since the
loop holds |N-N0| itself. `tests/scf/test_convergence_contract.py` checks the contract in
each engine. Two reference tests trip, see below. On the final tree `tests/scf` and
`tests/ultracell` gave 882 passed and 4 failed (run `contract-suite2`): the two
reference tests, repaired after that copy and passing in `contract-refs` (13 passed
with the ultracell shell file), and the KPM half of `test_fractional_filling.py`, which
the count of the double-precision loop above stopped. After that repair every test of
`tests/scf` that matches kpm, fractional, contract, lagged and the two reference tests
passes, 193 tests (run `contract-kpm`); the rest of `tests/scf` and `tests/ultracell`
was not rerun on that last change, which touches only the KPM loops.

**Measured.** At T=0 an exact loop misses also with a whole count: on the square
lattice with U=2 at filling 0.25 (32 electrons on 64 k-points) it holds 0.5035 and
0.4740 for 0.5 in the spinful and the density-density engines, since the steps split a
level degenerate at the Fermi energy by the rounding of its energies; at filling 0.15
(19.2 electrons) 0.2909 and 0.3066 for 0.3. So every miss of an exact loop at T=0 is
named `"zero_temperature"`, with the message for a whole count or for a fraction. The KPM
loops in double precision hold 33.6 electrons on an 84-state island to 9e-6 at
`tol=1e-5` and to 9e-8 at `tol=1e-7`; on the CPU in single precision a 432-state island
holds 5.4e-8 at `tol=1e-7`, so the floor is not reached there. On the card, in single
precision (the default) at `tol=1e-5`, npol=200, spinful honeycomb islands with U=2 at
filling 0.4: 1728 states converge in 138 iterations with |N-N0| = 5.2e-6, 6164 states in
130 with 6.5e-6. The paired KPM chain at filling 0.4 holds 0.772 for 0.8 and raises
`"kpm_nambu"`; at `fermi=-0.5` it converges. The exact paired triangular lattice
(U=-1.5, filling 0.2, nk=8) holds 0.4000005 and converges.

**Not checked.** The 25,000-state island on the card, where the noise of the trace is
expected above `tol` on most iterations, was stopped by the end of the session, and the
card run that did reach 6164 states used the code before the ten-iteration stop; so
whether the card ends with `held_by="kpm_single"` there is not measured. That stop is
checked only on the CPU, with a noise put in by hand. The double-precision island of
the same size was not run. Two reference tests tripped the contract and now use a
finer mesh: the ferromagnetic Nambu chain of
`test_unconventional_superconductivity_ferro_chain_matches_reference` held 0.5 for 0.4
at nk=6 (the changes of sign); at nk=20, its value before it was made coarse, it holds
0.40000001 with the same symmetry breaking and band sums. The triplet triangular lattice
of `test_triplet_scf_dvector_non_unitarity_matches_reference` held 0.75 for 0.6 at nk=4
(the window); at nk=8 it holds 0.6, and the non-unitarity, re-recorded, is -0.00674967
for seeds 0 and 1, parallel to the magnetization. It is far from converged in the mesh,
-0.00059 at nk=12, so the test is a regression check and not a physical number. Not run
on the built tree: the 2D `kpm_scf_benchmark_SC`, now
compared at a fixed `fermi=` and whose header still quotes the gaps of the old run,
`examples/0d/kpm_scf_sparse`, whose superconductor is a KPM Nambu loop at filling 0.3 and
will raise, `examples/1d/unconventional_superconductivity`, the snippet of
`documentation/guide/exchange.md` on superconductivity from exchange, the test files
outside these suites that run a mean field at T=0 (in `tests/chi`, `tests/magnon`,
`tests/embedding`, `tests/superfluid` and `tests/kondotunneling`), and the quasi-Newton
solvers of a paired loop, which have no charge term and can end with |N-N0| of about
kappa times `tol` and the message of a slow loop.

## The speed of the loops, 6 December 2026

The maintainer asked to optimize and debug the mean field. We first asked where the time
of a loop goes, then how many iterations it takes, and then why four examples do not
converge. Every number below is a count of density-matrix evaluations. A count does not
depend on the machine, and the cost of one evaluation does not depend on `mix`, so a ratio
of counts is a ratio of times. No wall-clock timing was taken for the record.

**Where the time goes.** cProfile on five typical calls (spinful honeycomb with U, with U
and V1, a 3x3 supercell, a spinless V1, a 648-state island) shows that an iteration is
almost only the diagonalization and the density matrix. On the island, half of an
iteration is `parallel_diagonalization` and a third is the accumulation of the density
matrix. The loop around them is lean. The one overhead was the scalar `shift_fermi`, which
built a sparse matrix of the sites and expanded it through `spinless2full` at every
iteration, 23% of the loop on the 36-state supercell. A scalar shift of a normal
Hamiltonian now adds a sparse identity, which gives the same matrix and the same type
(`numpy.matrix` for a dense `intra`, sparse for a sparse one). The first call in a fresh
copy of the tree spends most of its time compiling numba kernels. 256 of the 260 jits have
`cache=True`, so in principle a user pays this once, but that a second process loads the
cache was not checked.

**The number of iterations is the lever.** Both plain loops, `generic_densitydensity` and
`_run_anisotropic_scf`, mix linearly with `mix=0.3` by default. The counts at `tol=1e-5`:

| case | states | 0.3 | 0.5 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| honeycomb, U=3, half filling, AF guess, nk=20 | 4 | 131 | 77 | 64 | 47 | 37 |
| Kane-Mele with U=2, V1=1, random guess | 4 | 160 | 96 | 80 | 60 | 50 |
| spinless honeycomb, V1=2, half filling (CDW) | 2 | 109 | 61 | 49 | 35 | 26 |
| spinless honeycomb, V1=2, filling 0.3 | 2 | 58 | 35 | 34 | 28 | 24 |
| spinless triangular 3x3, V1=3, filling 1/3 | 9 | 84 | 51 | 43 | 36 | 24 |
| square s-wave, U=-2, V1=0.5, filling 0.3 | 4 | 105 | 62 | 51 | 38 | 29 |
| square s-wave, U=-2, filling 0.3 | 4 | 113 | 66 | 55 | 40 | 31 |
| triangular 3x3, U=6, random guess (120 degrees) | 18 | 980 | 617 | 499 | 403 | no |
| zigzag ribbon, U=2, ferro guess, nk=40 | 80 | 120 | 71 | 59 | 44 | 34 |
| honeycomb island, U=2, AF guess | 648 | 85 | 50 | 41 | 30 | 24 |

Every converged entry of a row is the same state, and the energies agree to 1e-5 or
better. At `mix=1.0` the frustrated triangle does not converge in 1000 iterations. The
branches of `_run_anisotropic_scf` that the table does not reach behave the same at half
filling: dense KPM 134 to 53 evaluations (0.3 to 0.8), sparse KPM on a 4x4 supercell 124
to 48, the ultracell 31 to 8, the per-site filling 219 to 80.

The limit is set by the loops with an extra unknown. On the 84-state island of
`test_convergence_contract.py` at filling 0.4 (U=2, `tol=1e-7`) the KPM loop takes 145,
109, 87 and 71 evaluations at 0.3 to 0.6, and from 0.7 on it diverges with the charge 2.4
electrons off. The exact loop on the same island takes 92 to 37 from 0.3 to 0.7, and 650 at
0.8. The paired bichain of `test_rotational_symmetry_sc.py` (V1=-2, exchange 0.3 along x,
filling 0.3) converges at every factor when each guess is reseeded, 489 at 0.3 and 177 at
0.8, but the second random guess of the test diverges at 0.8 to a residual of 12. With the
default at 0.8 the folders that run a mean field (`scf`, `chi`, `magnon`, `kondolattice`,
`ultracell`, `spinon`, `bse`, `kondotunneling`, `nonhermitian`, `embedding`) gave these
2 failures in 480. With the default at 0.6 all 480 pass. So 0.6 is the largest factor with
a margin on every case measured, and it halves the iterations.

**Anderson mixing finds the saddle point.** We tried an Anderson (Pulay) step on the mean
field, with real coefficients so that the mixed mean field stays Hermitian, a memory of 5
and a reset when the residual grows by a factor 4. It was put in from outside, in place of
`mix_mf`, without changing the library. Where it reaches the state of plain mixing it is
fast: 13 evaluations for the s-wave (113 at 0.3), 16 for the zigzag ribbon (120), 4 for a
square-lattice ferromagnet (36). But on the honeycomb with U=3 it converges in 8
evaluations to the nonmagnetic state, E=-1.64930 and m=0, while plain mixing finds the
antiferromagnet, E=-1.68132 and m=0.444. The 3x3 supercell goes to m=0.006 in 469
evaluations, the Kane-Mele case also ends in another state, and the frustrated triangle
does not converge. The reason for this is that the nonmagnetic state is an unstable fixed
point of the map, with an eigenvalue of the Jacobian above 1. Linear mixing is repelled by
it at any `mix`, while a quasi-Newton step converges to any fixed point. scipy's
`solver="anderson"` in `generic_densitydensity` ends in a different state on the spinless
CDW, 2.15 away in the largest entry of the mean field; its energy was not compared.

A warm-up of linear mixing before the first Anderson step, as `broydenmixing.py` does,
avoids the saddle when it lasts long enough. With the switch at a per-site residual of
1e-2 every case above ends in the state of plain mixing. With the switch at 1e-1 the
honeycomb goes to the nonmagnetic state again. So the safety margin is one decade, and
where the warm-up is safe it takes most of the evaluations: 39 for the honeycomb against
47 at plain 0.8, 40 against 35 for the CDW. This is the conclusion `broydenmixing.py`
already records for its own solver, about as fast as well-tuned linear mixing.

**The examples that do not converge are soft modes.** `examples_status.tsv` lists four
mean-field examples as failing and one over the timeout. None of them is a bug of the code.

- `0d/rpa_finite_chain`, a 16-site bichain with U=3, an exchange field 0.01 along y and a
  random guess. The residual is flat at 3.20e-4 from iteration 1300 to 3000. Consecutive
  steps of the mean field are parallel (cos=1.000) and of equal size, so the loop drifts at
  a constant speed: the canted antiferromagnet rotates slowly, along a direction where the
  energy barely changes. The gap is 1.93, so the Fermi level plays no role. From an
  antiferromagnetic guess it converges, 1156 evaluations at 0.3 and 580 at 0.6, to
  E=-8.9831832. The warm-up Anderson step converges from the random guess in 436
  evaluations to the same energy, and a random kick of 1e-4 relaxes back to it in 14 to 17
  plain steps, so that state is a minimum. jax `solver="broyden_mixing"` does not converge
  in 4000.
- `2d/tbg_kekule` (spinless, V1=2, V2=1, Kekule guess) and `2d/renormalized_AF_QAH`
  (V1=V2=3 with a Kane-Mele term 0.01) reach about 5e-5 and creep back up, at 0.3 and at
  0.8. The phase of the Kekule order, and the spin direction pinned only by the Kane-Mele
  term, are soft modes of the same kind. `solver="broyden_mixing"` of
  `generic_densitydensity` converges both. Whether it reaches the lowest state was not
  checked, since the energy of an unconverged loop cannot be compared with it.
- `2d/triangular_spiral_scf` (3x3 triangle, U=6, random XY guess, nk=6) is only slow: at
  `mix=0.8` it converges in 1939 iterations, and `solver="broyden_mixing"` converges too.
- `1d/zigzag_ribbon_SCF` (U=1, nk=100, random guess) is only slow: 1420 evaluations at 0.3
  and 708 at 0.6, to the state with antiparallel edges, E=-52.24463. A ferromagnetic guess
  converges in 37, but to the state with parallel edges, E=-52.24403.

The scripts (the profile, the sweep of `mix`, the Anderson prototype with and without
warm-up, the kick test, the branch test, the residual histories of the examples) were run
from the session scratchpad and are not kept.

**Decided the same day.** The maintainer chose `mix=0.6` as the default of both plain
loops and of `Jinteraction`. The KPM loops keep 0.3: the one of
`generic_densitydensity_kpm`, and `integration="kpm"` of `VJinteraction`, whose default is
chosen by the integration. The Kondo lattice and the jax solvers keep their own 0.3 too. Anderson mixing is recorded here and not
built. The five examples got a better guess or the Broyden solver that already exists:
`mf="antiferro"` for the chain and the zigzag ribbon, `solver="broyden_mixing"` for
`tbg_kekule`, `renormalized_AF_QAH` and `triangular_spiral_scf`. All five run now (3.7 to
20.6 s), and the ribbon from the antiferromagnetic guess ends with edge moments of +-0.275
at E=-52.2446323, the state the random guess reached in 1420 iterations. The snippet of
the canted antiferromagnet in `mean-field.md`, where 2 of 40 random seeds did not
converge at 0.3, converges for all 40 at 0.6.

The guide was checked for sentences that state how a loop converges at the default. The
spinon loop in a Zeeman field (`pseudofermions.md`, triangular lattice, J1=1, field 0.3,
nk=12) converged from 2 of 5 random seeds at 0.3 and from none at 0.6, so the maintainer
chose that `SpinonHamiltonian.get_mean_field_hamiltonian` keeps 0.3 when no `mix` is
given; the page said 1 of 5 and now says 2 of 5. Two passages of `exchange.md` were
already stale before this change, since they give the same numbers at 0.3 and at 0.6,
and were rewritten to them. The combined U=5, J1=-1 chain at filling 0.2 gives a moment
of -0.4 at nk=8 and nk=100 and -0.05 at nk=40 (the page said -0.375, and no convergence
at nk=100, U=10 or J1=-3, which all converge now to -0.4). The magnetic superconductor
converges at nk=8 with no gap, and its gap is 0.163 and 0.144 at nk=20 and nk=40 (the
page said 0.14 and 0.15). Of the 54 examples that run a mean field without `mix=`, 53 run
at 0.6; the one that fails, `0d/kekule_scf`, already failed for a reason outside the mean
field.

Open: the default `mix` was chosen on counts of evaluations, and no wall-clock timing on
Triton was taken. `integration="kpm"` of `VJinteraction` stays at 0.3, although at half
filling its dense and sparse loops converge at 0.8 and the island at filling 0.4 up to 0.6,
one step below its divergence at 0.7. Single precision on the card and the large sparse
loop were not run above 0.3. Closed on 6 December 2026 by the choice of the maintainer: the
KPM loops keep 0.3, and these runs are not needed.

## The cost of one iteration, 6 December 2026

A tricky system can need a small `mix`, and then the count of iterations cannot go down,
so we made each iteration cheaper. A profile of ten loops showed that small cells spend
most of an iteration on calls, not on arithmetic. These are the changes:

- H(k) is built for a whole batch of k-points as one product, the sum over d of
  exp(2 pi i k.d) times M_d (`htk.eigenvectors.bloch_sum_batch`). Before, it was one Python
  call and one numba call per k-point, 44% of building and diagonalizing a honeycomb cell
  even without a profiler.
- The 2D k-mesh is built with `meshgrid` and not point by point.
- The density-density loop at a filling (`Vinteraction`, `hubbard` and the SzSz family,
  spinless or spinful, a normal Hamiltonian with `integration="ed"`) diagonalizes once per
  iteration. The same eigenvalues give the Fermi level and the density matrix
  (`full_dm_accumulate_sparse_with_fermi`, as the loop of `VJinteraction` does). Before, it
  ran one sweep for the Fermi search and one for the density matrix. This holds the
  eigenvectors of the whole k-mesh at once, where the old route held one batch: above
  `max_memory_gb=2.0` it goes back to the two sweeps. The search keeps its own temperature (`search_T`), so a loop at T=0 still
  rounds the count. The multiplets at the Fermi level get one occupation each
  (`group_degenerate_levels`), as in the spinful loop.
- The Nambu reordering of a dense matrix is an index permutation (`sctk/reorder.py`), and
  `build_nambu_matrix` of a dense matrix is put together densely. The products with the
  sparse permutation matrix were a third of an iteration of a superconducting loop.
- The k-points are diagonalized in batches sized to the matrix (`kpoint_batch`, 2^18
  entries and at least 16), not in batches of 16. A 4x4 cell at nk=20 made 25 calls per
  iteration, each mostly overhead.

The check: each loop was run for 10 iterations from the same seed with the old and the new
code, and the final Hamiltonians were compared. Nine of ten agree to 2e-15. The spinless
cubic lattice at filling 0.4 differs by 2e-12, from the grouping of the degenerate levels
at the Fermi energy. The Nambu helpers give the old entries bit for bit on random
matrices. The whole suite passes, apart from the two failures of 015559c0 that also fail
on the old tree.

Cost of one iteration, one compute node, numba at 4 threads and BLAS at 1, old and new
code back to back, mean of two passes (each within 5% of the other except the 6x6
supercell, within 10%):

| loop | states | old (ms) | new (ms) | gain |
|---|---|---|---|---|
| honeycomb, U=3, nk=20, spinful | 4 | 10.0 | 1.9 | 5.2 |
| honeycomb, spinless V1=2, filling 0.3, nk=40 (Vinteraction) | 2 | 56.3 | 4.0 | 14 |
| the same at T=0, nk=12 | 2 | 6.6 | 1.6 | 4.2 |
| cubic, spinless V1=1, filling 0.4, nk=8 | 1 | 16.5 | 2.6 | 6.3 |
| square BdG, U=-2, V1=0.5, nk=20 | 4 | 34.2 | 7.1 | 4.8 |
| chain of 4, spinless, fixed mu, nk=30 | 4 | 1.5 | 1.1 | 1.4 |
| zigzag ribbon of 10, U=2, nk=40 | 40 | 21.6 | 16.2 | 1.3 |
| 3x3 honeycomb, U=2, V1=1, nk=8 | 36 | 15.5 | 10.7 | 1.5 |
| 6x6 honeycomb, U=3, nk=4 | 144 | 42.5 | 34.0 | 1.25 |
| honeycomb island of 324 sites, U=2 | 648 | 192.5 | 192.9 | 1.0 |

So the gain is large where calls dominated, the small cells with many k-points, and small
where the diagonalization itself dominates. On the island and the large supercells the
iteration is now eigh plus the density matrix, and only a cheaper diagonalization helps
there. A collinear state is block diagonal in spin, and two blocks of dimension N cost
about a quarter of one of dimension 2N. This is built as `collinear=True`, see the next
section.

## The collinear loop, 6 December 2026

In a spinful loop H(k) has dimension 2N, with the index 2i+s. When every spin is along z
and nothing flips a spin, H(k) has no entry between an even and an odd index, so it is one
matrix per spin. We asked whether the loop should use this, and how.

**The prototype.** The route was first put in from outside the library, in place of
`peigh_bloch` and of `full_dm_accumulate_sparse_with_fermi`, with an automatic rule: take
the blocks when the spin-flip block of H(k) is below 1e-12. On the same Hamiltonian the
block density matrix is the full one to 1e-15 to 3e-15, on islands of 64, 144 and 1296
states at half filling, at one electron less, at 0.37 electron less and at filling 0.3.
With one electron less the Fermi level sits in a level that is degenerate between up and
down. The full diagonalization mixes the two spins inside such pairs completely, an
eigenvector has 0.49 of its weight on the other spin, and the density matrix is still the
same, because `group_degenerate_levels` gives the pair one occupation. The Fermi level
agrees to 9e-16: the spectrum of H(k) is the union of the two blocks, and the search only
sorts and sums the pooled energies. A loop that stays collinear gives the same mean field
to 4e-15 in the same number of iterations (79 on the 1296-state island, 100 on the 6x6
supercell, 65 with V1=0.5, 73 with J1=1).

**The dynamics is what differs.** The block density matrix has exactly no entry between
the spins, so a collinear guess can never leave the collinear states. The full route
leaves a rounding of 1e-16 there, and an unstable collinear state amplifies it.

- Honeycomb cell, U=3, a field 0.6 along z, `mf="antiferro"`, nk=10. At `tol=1e-8` the
  full route goes in 289 iterations to moments of 0.55 in the plane, canted by 0.30 along
  the field, E=-1.82764. The block route stops in 201 at a state with no antiferromagnetic
  order and a moment of 0.12 per site, E=-1.69632. At the default `tol=1e-5` both stop at
  this second state after 107 iterations, so the escape of the full route is not reliable
  either. In a field of 0.3 both stay collinear down to `tol=1e-8`.
- Islands at filling 0.3 from `mf="antiferro"`, U=2: after 60 iterations the full route
  has a spin-flip density matrix of 5e-2 on 144 states and 4e-3 on 1296.
- A 72-state island with one electron less than half filling, `tol=1e-8`: the full route
  does not converge in 1000 iterations, and the block route converges in 384, 4e-9 lower
  in energy.

From a random guess the automatic rule never fires. With U alone the moment ends along a
random axis (the spin-flip block of H is 0.4 at convergence), with a Kane-Mele term in the
plane (0.9), in a field along z it flops (1.0), and with an Ising J1z=1 the block decays
only to 1.7e-9 when the loop stops at `tol=1e-5`. Along a collinear loop of the full route
the block is exactly zero only at the first call, and 5e-17 to 2e-15 after it (2e-15 with
J1, from the x and y rotations), so an exact-zero rule would not work. With the automatic
rule patched in, the 183 tests of `tests/scf`, `tests/magnon`, `tests/ultracell` and
`tests/kondolattice` that use no KPM, jax, qtci or simplex all pass, so the suite does not
see the change of the dynamics.

**Decided.** The block route can converge to a state that plain mixing leaves, which is
the objection to Anderson mixing above. So the maintainer chose a declared restriction:
`collinear=True` on `get_mean_field_hamiltonian` (the `VJinteraction` engine), default
off. The automatic rule is not built.

**What is built.** `htk/eigenvectors.py` has `spin_flip_norm`, `require_spin_blocks`,
`peigh_spin_blocks` and `peigh_bloch_spin_blocks`. The two spins go through
`parallel_diagonalization` as one stack of 2nk matrices, so an exactly real H(k) takes the
real driver too. `full_dm_accumulate_sparse_with_fermi`, `full_dm_accumulate_sparse` and
the per-site one take `collinear=`. They pool the energies of the two spins for the Fermi
search and for the grouping, and run the density-matrix kernels once per spin on the views
`outd[d][s::2,s::2]`, with the pairs of that spin. `_run_anisotropic_scf` hands the keyword
down, checks the Hamiltonian and the guess before the loop, and draws the random guess with
no spin-flip entry. A Nambu or non-Hermitian Hamiltonian, `"kpm"`, `"ultracell"`,
`use_jax=True` and the device raise `NotImplementedError`. `Vinteraction` does not take the
keyword: a spinful Hamiltonian with `integration="ed"` always goes to `VJinteraction`, and
its other integrations do not diagonalize H(k) as a stack.

The threshold is `limits.degeneracy_tolerance`, 1e-12, the same number that
`group_degenerate_levels` uses. The test is the Frobenius norm of the spin-flip entries of
H(k), the largest over the k-points, against 1e-12 times max(1, largest |entry|). The
Frobenius norm bounds the spectral norm, so by Weyl a block below the threshold moves no
level by more than the threshold. Above it the loop raises a `ValueError`, at every
diagonalization, so a callback or a constraint that brings a spin-flip entry is caught
too. What the threshold hides: with an up and a down level both within T of the Fermi
level, a dropped block of 1e-12 can move the density matrix by 1e-12/(4T), 2.5e-6 at
T=1e-7. The mean field of a block density matrix has no spin-flip entry in any channel,
also for an x or y exchange, whose Fock term between collinear spins keeps the spin; what
is left is the rounding of the x and y rotations, 2e-15.

**Measured on the built code.** With the keyword off, the ten loops of the equivalence
check of the section above give the Hamiltonian of the parent commit bit for bit after 10
iterations. With the keyword on, eight loops (U, U with J1, U with V1 at filling 0.4, a
fixed chemical potential, a field along z, the 6x6 supercell, a per-site filling, the
1296-state island) give the mean field of the default loop to 4e-15 or better in the same
number of iterations; the one at a fixed chemical potential converges in neither. Cost of
one iteration, development numbers on a shared workstation at four threads, both loops
already with the real driver, the median of three runs of 11 iterations minus one of 1:

| loop | states | default (ms) | collinear (ms) | gain |
|---|---|---|---|---|
| 6x6 honeycomb, U=3, nk=4 | 144 | 25.0 | 12.6 | 2.0 |
| honeycomb island of 324 sites, U=2 | 648 | 52.1 | 35.1 | 1.5 |
| honeycomb island of 648 sites, U=2 | 1296 | 315.7 | 174.0 | 1.8 |

On the large island the real eigh goes from 133 to 47 ms, so about 100 ms of the 174 are
now outside the diagonalization and the density matrix.

The timing for the record, on one compute node with numba at 4 threads and BLAS at 1, the
tree before the real driver (c03e0b39) and the tree with both, back to back, mean of two
passes that agree within 2%:

| loop | states | before the real driver (ms) | real driver (ms) | real driver and collinear=True (ms) |
|---|---|---|---|---|
| honeycomb island of 288 sites, U=2 | 576 | 150.4 | 94.8 | 55.0 |
| honeycomb island of 324 sites, U=2 | 648 | 202.6 | 123.5 | 70.4 |
| 6x6 honeycomb, U=3, nk=4 | 144 | 28.5 | 29.7 | 22.0 |

So on an island the real driver alone gives 1.6, and the blocks another 1.7, together 2.8
to 2.9. The 6x6 cell is complex at most k-points, so the real driver does nothing there,
and the blocks give 1.35 on the node against 2.0 on the shared workstation, where BLAS also
had four threads.

Before the real driver the complex eigh of 1296 states took 4.8 times longer than its two
blocks, and the density-matrix call of the island was 4.2 times cheaper with the blocks
(2.7 times with the block eigenvectors embedded in full arrays, which is why the kernels
run per spin). Below about 64 states the two blocks gain 1.1 to 1.3 on the eigh and
nothing on the call.

**Alternatives that were measured and not built.** A partial solver for the occupied
states: LAPACK `evr` for the lower half of 1296 complex states took 0.61 of the time of
all eigenvectors with `evd`, and for a real matrix it was slower than `evd` for all of
them. It also needs the Fermi level before the eigenvectors and cannot be called from the
numba `prange` kernel. `evr` for all eigenvectors was 1.5 times slower than `evd`.

**Open.**

- Done, see "The sparse storage of the exact loop, 6 December 2026" below: the tail of a
  call diagonalized the full H(k) twice, for the dense `scf.dm` and for the total energy.
  With `collinear=True` both now come from the levels of each spin.
- Done, see the same section: after the blocks, about 100 ms of an iteration of the
  1296-state island was outside the density matrix (the mean field, the hoppings and the
  mixing on dense matrices). It was profiled, and from 256 states on the loop keeps these
  matrices sparse.
The three items below are options. On 6 December 2026 the maintainer chose to record them
and build none of them now.

- A Nambu Hamiltonian. In the Nambu order of pyqula (4i up electron, 4i+1 down electron,
  4i+2 down hole, 4i+3 up hole) a singlet state with collinear z has the same even-odd
  pattern, and the two blocks are particle-hole partners, so one eigh of half the size
  would do. The shell filling and the Fermi level of the paired state were not examined.
- A stability test at the end of a collinear loop: a small spin-flip kick and a few full
  iterations would say whether the collinear state is a minimum. With it an automatic rule
  would be safe, and it would also answer the objection to Anderson mixing.
- A collinear state along an axis other than z, as a random guess of a spin-isotropic
  model gives, would need a global rotation first.

## The sparse storage of the exact loop, 6 December 2026

After the spin blocks, where does an iteration of a large island go? We profiled the
1296-state island of the section above (648 sites, U=2, `mf="antiferro"`,
`collinear=True`), 208 ms per iteration. About 100 ms were outside the density matrix:

| call | ms per iteration |
|---|---|
| `get_mf_normal_core`, the numba loops over all n^2 entries of v | 52 |
| `mix_mf` | 25 |
| `MultiHopping.add_hopping_dict`, the mean field added to the hoppings | 22 |
| `numpy.array` and `ndarray.copy` | 27 |
| `numpy.matrix.__rmul__` | 11 |
| `diff_mf` | 6.5 |

All of these walk dense n x n matrices. An onsite U fills 4 entries per site of the mean
field, and a short-range V or J a few more per bond. The KPM loop already stores only
those (`scftk/sparsemeanfield.py`).

**Decided.** The maintainer chose to keep the interaction, the density matrix and the mean
field sparse on the coupled pairs in the exact loop too, above a size, with the functions
of `sparsemeanfield.py`. The Hamiltonian and H(k) stay dense, since the diagonalization
needs them dense.

**What is built.** In `_run_anisotropic_scf` the flag `sparse_ed` is true for
`integration="ed"` on a normal Hermitian Hamiltonian of dimension
`limits.sparse_mean_field_dimension` or more. Then:

- The channels are converted once to csr matrices, and the decoupling is
  `sparsemeanfield.get_mf`. The Hamiltonian keeps the dense `h.V` and `h.Vchannels`.
- The density matrix is asked at the same pairs as before (`_build_sparse_pairs`), from the
  same kernels, with `sparse_output=True` of `full_dm_accumulate_sparse_with_fermi`,
  `full_dm_accumulate_sparse` and the per-site one. The container is
  `densitymatrix.PairAccumulator`. It keeps one value per pair and returns csr matrices,
  so no n x n matrix is allocated. The entries are the same bit for bit. A direction above
  `dense_fraction` still takes the dense kernel: its n x n matrix is computed whole and
  read at the pairs. With `collinear=True` the entries between the two spins are not
  stored.
- The mean field is added to the hoppings by `sparsemeanfield.update_dense_hamiltonian`:
  one copy of each dense hopping matrix, and the stored entries added in place.
- The mixing and the constraints work on the csr matrices as they are.
- `scf.mf` is handed back dense. `scf.dm` is the dense matrix of the last Hamiltonian, as
  before.

**The convergence check.** `diff_mf` measures a sparse mean field by the mean of its
change over the stored entries, which is another number than the summed change per site
of the dense loop. A Hubbard mean field stores 4 entries per site, so the mean is 4 times
smaller. So the exact loop does not use it. `diff_mf` has `per_site=True`, the summed
modulus over the number of sites for sparse matrices as well. An entry that is not stored
is zero, so this is the number of the dense loop, and `tol` means the same in both
storages. The KPM loop keeps its own measure.

**The random start.** Without `mf` the dense loop draws random numbers on all n^2 entries
of every direction. We first drew the guess on the coupled pairs, as the KPM loop does.
This is another guess, and it matters: on a 324-state island with `collinear=True` the
local guess ran into a cycle with a residual of 4e-2 in 2 of 3 seeds, in the dense storage
as well, where the full guess converged in 62 to 168 iterations. So the start is kept as it
was. Plain mixing never reads the entries away from the coupled pairs, it only multiplies
them by 1-mix per iteration. The iterate of the dense loop is S + c G, with G the start, c
= (1-mix)^k and S the part that lives on the coupled pairs. `sparsemeanfield.DenseStart`
holds G once as dense matrices with the number c. It adds c G to the hoppings, adds its
part to the convergence check, and takes the constraints, which are real-linear
maps. When c is below 1e-20 it is dropped, after 51 iterations at `mix=0.6`. What
this hides: the dense loop keeps entries of 1e-21 and smaller there, below the rounding of
the diagonalization.

**What keeps the dense storage.** A Nambu Hamiltonian, whose exact density matrix is the
full one and not built on pairs. A non-Hermitian Hamiltonian. A `callback_mf` of the
caller, which was written for dense matrices, so the bond loop of the spinons stays dense.
A starting mean field that fills more than a tenth of a matrix (`_is_dense_guess`), since
mixing never empties an entry. KPM, the ultracell, jax and qtci are not touched.

**The tail of a collinear call.** With `collinear=True` the dense `scf.dm` now comes from
`full_dm_accumulate_sparse(..., collinear=True)` and the band energy from the eigenvalues
of each spin (`htk.eigenvectors.peigvalsh_bloch_spin_blocks`). `scf.dm` has the same type
and the same content to 4e-15, with exact zeros between the two spins, and the energy
agrees to 2e-13 on -162.

**The threshold.** `limits.sparse_mean_field_dimension = 256`. It is the measured
crossover of the cost of one iteration, dense storage over sparse storage, both in one
process, on honeycomb islands and on honeycomb supercells at nk=4, from `mf="antiferro"`:

| loop | 100 | 144 | 196 | 256 | 400 | 576 | 1296 |
|---|---|---|---|---|---|---|---|
| island, U=2 | 0.54 | 1.0 | 0.92 | 1.08 | 1.18 | 1.33 | 1.34 |
| island, U=2, `collinear=True` | 0.64 | 0.83 | | 1.47 | 1.66 | 2.05 | 2.03 |
| island, U=2, J1=0.5 | 0.55 | 0.79 | 0.80 | 1.30 | 1.57 | 1.80 | |
| island, U=2, V1=0.5 | | 0.85 | 1.03 | 1.23 | 1.38 | | |
| supercell, U=2, nk=4 | 0.83 | 1.01 | 1.0 | 1.01 | 1.05 | | |
| supercell, U=2, nk=4, `collinear=True` | 0.97 | 0.94 | 1.03 | 0.99 | 1.02 | | |
| supercell, U=2, J1=0.5, nk=4 | 0.67 | 0.84 | 1.03 | 1.17 | 1.20 | | |

The columns are the number of states, and a number above 1 means that the sparse storage
is faster. At 196 states it loses up to 20% on the islands, and at 256 states it wins in
every island and is even on the supercells. Below 100 states it is 2 times slower, 0.6
to 1 ms of sparse algebra per iteration. On a supercell with a k-mesh the diagonalization of
16 k-points dominates, so the storage changes little there at any size. Two numbers of
the table are rounded to 1.0 because their two passes disagreed by more than 20%.

**Equivalence.** 27 loops were run for 10 iterations from the same seed on the parent
commit and on the new tree, and the final Hamiltonian, `scf.mf`, `scf.dm` and the energy
were compared: the ten loops of the check of the sections above, and islands of 648 and
1296 states and the 6x6 supercell with U, with J1, with V1, with a fixed chemical
potential, with a per-site filling, with a constraint, with a Kane-Mele term, with
`collinear=True`, and from a random start.

- With the dense storage forced, every loop gives the Hamiltonian and the mean field of
  the parent commit bit for bit. `scf.dm` and the energy differ only with
  `collinear=True`, from the tail above.
- With the default threshold, the loops below 256 states are bit for bit. Above it, the
  loops with U alone and with V1 are bit for bit, the one with J1 agrees to 2e-15, and the
  two random starts to 4e-14 and 1e-13.
- With the sparse storage forced on every size, a given guess agrees to 3e-15 and a random
  start to 1e-13. The 3x3 supercell at filling 0.3 is a metal: its Hamiltonian agrees to
  1e-15 and its dense `scf.dm` to 5e-12, from the levels at the Fermi energy.

On a 324-state island with U=2 the two storages converge in the same number of iterations
and to the same energy to 1e-10: 48 from `mf="antiferro"`, 94 at `tol=1e-8`, 729 from a
random start, 65 from a random start with `collinear=True`, 764 with J1=0.3 from a random
start, 558 with a per-site filling.

**The cost of one iteration.** Development numbers on a shared workstation at four
threads, the parent commit and the new tree back to back, the median of three runs of 11
iterations minus one of 1, mean of two passes:

| loop | states | before (ms) | after (ms) | gain |
|---|---|---|---|---|
| honeycomb island of 648 sites, U=2 | 1296 | 303 | 204 | 1.5 |
| the same with `collinear=True` | 1296 | 168 | 71 | 2.4 |
| honeycomb island of 324 sites, U=2 | 648 | 51.3 | 33.5 | 1.5 |
| the same with `collinear=True` | 648 | 33.6 | 15.7 | 2.1 |
| 6x6 honeycomb, U=3, nk=4 | 144 | 23.7 | 24.4 | 1.0 |
| the same with `collinear=True` | 144 | 11.9 | 11.9 | 1.0 |

The two passes agree within 3%, except the collinear island of 1296 states, 65 and 77 ms.
The 6x6 supercell is below the threshold and does not change.

The timing for the record, on one compute node with numba at 4 threads and BLAS at 1, the
tree before the sparse storage (ff8eaf35) and the tree with it, back to back, mean of two
passes that agree within 10%, in ms per iteration:

| loop | states | default before | default after | collinear before | collinear after |
|---|---|---|---|---|---|
| honeycomb island of 648 sites, U=2 | 1296 | 692 | 514 | 347 | 157 |
| honeycomb island of 324 sites, U=2 | 648 | 122 | 80 | 74 | 31 |
| honeycomb island of 288 sites, U=2 | 576 | 95 | 62 | 59 | 26 |
| 6x6 honeycomb, U=3, nk=4 | 144 | 29 | 30 | 23 | 22 |

So the sparse storage gives 1.3 to 1.5 on the default loop and 2.2 to 2.4 with
`collinear=True` on the islands, and nothing below the threshold. On the node the
1296-state island is slower than on the workstation (692 against 303 ms before), since
BLAS has one thread there, but the gains agree. With the sparse storage, `collinear=True`
is 2.6 times faster than the default loop on the 324-site island and 3.3 times on the
648-site one.

**What is left of an iteration.** A profile of the collinear island of 1296 states after
the change, about 89 ms per iteration under the profiler, a development number:

| call | ms per iteration |
|---|---|
| the two eigh of the spin blocks | 45 |
| building H(k) and its stack (`get_hk_gen`, `hk_matrix_batch`) | 15 |
| the check of the spin-flip entries (`spin_flip_norm`) | 9 |
| the density-matrix kernels | 8 |
| `shift_fermi`, a sparse diagonal added to the dense matrix, which copies it | 9 |
| the hoppings with the mean field (`update_dense_hamiltonian`, `set_dictionary`) | 5 |
| the sparse decoupling, the mixing and the convergence check | 1 |

So about 15 ms are now outside the density matrix, where 100 ms were. What is left
outside the eigh, about 35 ms, is passes over the dense Hamiltonian.

**Open.**

- The passes over the dense Hamiltonian of the table above: `shift_fermi` copies the
  matrix to shift its diagonal, H(k) is copied when its generator is built and again into
  the stack, and the spin-flip check walks it once more. They were not touched, since
  they are shared with the loops below the threshold and with the rest of the library.
- A Nambu Hamiltonian keeps the dense storage. `sparsemeanfield.py` has the decoupling of
  the paired state, so what is missing is the exact density matrix on the pairs and a
  shell filling that reads it.
- A `callback_mf` of the caller keeps the dense storage. The bond projection of the
  spinons turns every matrix dense itself, so it would need its own sparse form first.
- The interaction is still built dense, n x n per direction, once per call (`_build_v`,
  `_build_density_v` and the masks of `_build_sparse_pairs`). `sparsemeanfield.interaction`
  builds it from a KD-tree, but then `h.V` and `h.Vchannels` would be sparse matrices.
- The user guide says that `collinear=True` makes an iteration about 1.7 times faster on an
  island of 300 sites. With the sparse storage the development number is 2.1. The guide
  number waits for the timing on a compute node.
