# The twenty-first sweep: default meshes, units of energy and functions that nobody called, 31 December 2026

On 31 December 2026 we took what the twentieth sweep had left open, and we searched in four ways that the
earlier sweeps had not used:
- We ran the examples and the notebooks in full, and not only the quick ones. Three examples did not end in 300 s, and two
  notebooks could not run: one needs dmrgpy, the other one a system of 10^7 atoms.
- We changed every matrix of a Hamiltonian by one part in 1e15 and called all the methods. A number that moves is
  decided by the rounding.
- We compared the default k-mesh of each method with a converged one, for six models.
- We recorded which functions the tests and the examples reach. Of 4955 functions 493 were never called, and two
  agents called the public ones of these and compared them with a reference.

Each patch was read by an agent that did not write it, and every reading of a whole group found something to correct. Most
of the corrections are refusals that were too wide: calls that were right before and raised in the first version of the
repair. The reading of the Wannier repair found that its first version ended at a larger spread than the old code in
about one of ten random models. The entry topo-5 was not read in depth, only its test was.

## What users will see

Numbers that change with the default options:
- The Fermi level of `h.set_filling()` and `h.get_fermi4filling()`, and `h.get_filling()`, for a metal with a small
  cell. The default had 10 points per direction, and the level was off by up to 0.4 t. The total energy, the density
  matrix and the expectation values take the same finer mesh.
- The KPM of a cell with few orbitals, which has no random vector any more, and the orbital magnetization of a flake,
  which was a random number.
- `h.get_spin_splitting_density()`, with a broadening of 0.05 t for 0.01 t.
- `topology.chern_density()`, whose default integral missed the Chern number by a factor of several.
- The Chern number of a metal, which is not quantized, on a finer mesh.
- The spread and the functions of `h.get_wannier_hamiltonian()`, where the minimization stopped at a saddle point. The call
  takes 2 to 4 times longer, and up to 20 times (one second) for a small model.
- The DOS under a superconducting tip at a strong coupling, by 15 to 19 percent.
- The surface DOS of a junction whose hoppings reach two cells, which is now the one of the first cell.
- The Hall conductivity of a 2D lattice that is tilted in space.
- The names of a broken symmetry, `identify_symmetry_breaking`. The threshold is per site now, so in a cell with n sites an
  order has to be n times larger than before to be named, and a supercell gives the same names as the primitive cell.
- The islands of buckled and AB stacked lattices, which have the symmetry that was asked.
- Every default broadening and the default frequencies, when the largest hopping is not one. This holds for the
  Green's functions, the leads, the exciton maps and the Kondo response.
- The sign of the pairing after a gauge transformation, the sign of the spin imbalance in the written hopping, and the
  Fibonacci potential, which is now a piece of the infinite sequence.
- `dos.dos3d()`, which took 20 random k-points. Its `nk` was the total number of k-points and is the number per direction
  now, so an old call with a large `nk` becomes very long.
- The lowest energy of the multistart of the lattice gas and of the Ising model.

Calls that raise now:
- the excitons of a Hamiltonian with a term added after its mean-field loop, when the term changes the occupied states
- `h.get_polarizability()` on a mesh that holds a Dirac point, which gave 1e14
- `h.get_chern(mode="Green")` and an operator-weighted Chern number, when the gap closes where the operator has weight
- a Rashba, Haldane or Kane-Mele term, or a pairing between first neighbors, on a strained lattice where only some of
  the bonds have length one
- the default hopping of a strained lattice where it would keep only some of the bonds, or none
- a Kekule term on a lattice without hexagons, and a pairing or an operator on sublattice A or B of a lattice with three
- the sum of two geometries with different lattices
- the exchange mean field of a spinless Hamiltonian, which returned None

Calls that work now: the surface DOS and the leads with hoppings beyond the first cell, a Kondo or an Anderson lattice
from a matrix supercell, a junction with a replaced center, `mode=` in the dressed responses, and `energies=` in the
IETS map.

Functions that are gone. The ones that raised on every call: `h.enforce_eh()`, `ldos.ldos_defect` and `ldos.ldos_potential`,
`sculpt.build_ribbon`, `green.full_inverse`, the module `skeleton.py`, and the rest of the two lists at the end of this file. The four that
did not raise: `superconductivity.superconductivity_type`, `kpm.python_kpm_moments_clear`, `symmetry.retain_generators` and
`ribbonizate.remove_repeated`. The example `0d/read_image` imported `skeleton` without using it. A script with such a line has to
drop it.

## Choices, with their reasons

- **The default mesh of a count follows the size of the cell**, and not a fixed number: 90000 k-points for one orbital and
  n^2 times fewer for n, since a k-point of a large cell holds more states and costs more. Every reading of the same
  quantity takes the same mesh, so the energy, the filling and the density matrix agree with each other. After a
  mean-field loop the mesh of the loop comes first.
- **A level at zero energy is half full at T=0.** This is the limit of T going to zero, and what the density matrix gave.
- **A first-neighbor term is refused on a strained lattice where only some bonds have length one.** The
  default hopping of `g.get_hamiltonian()` is refused there too, decided by the maintainer on 31 December 2026, and not a
  wider window, which would change the model of every strained lattice.
- **A term added after a mean-field loop is accepted when the density matrix does not change.** The rule was that every
  added term is refused, also a field along the moments of an antiferromagnet, where the old number was right. The state is
  self-consistent with the new term in that case. The rule is the same for the magnons and for the excitons.
- **The Chern number of a metal keeps its definition and takes a finer mesh.** It is not the Hall conductivity, since the
  positions of the sites in the cell do not enter, and the docstring sends the reader to the method for a metal.
- **The Wannier functions take the smallest spread of the old call and of five fixed starts.** The seeds are fixed, and the
  spread is never above the one of the old call. The two functions of a spin pair can have slightly different centers, and `symmetric_functions=True` gives the
  symmetric ones.
- **Functions that raised on every call are removed when nothing calls them**, and repaired when a user can reach them. Four
  that did not raise are removed too, since their result was wrong or empty: `superconductivity.superconductivity_type`,
  `kpm.python_kpm_moments_clear`, `symmetry.retain_generators` and `ribbonizate.remove_repeated`.

## What stays open

For the maintainer to decide:
- `add_kekule` on a cell without the period of the pattern, one function for the unit of energy, and the origin of a
  supercell with an even n, as before this sweep. The second one has one more argument now: the unit is the largest
  matrix element, which depends on the axis of the spin when there is a Rashba coupling. A rotation of all the spins moves
  a default dI/dV by 0.3 percent and the default Berry curvature dipole by 3 to 8 percent.

Decided by the maintainer on 31 December 2026:
- The default hopping of a strained lattice raises (the entry builders-5).
- The five starts of the Wannier functions stay the default, although the median cost for superconductors is 3.9 times the
  old call, above the limit of about 3.
- `h.get_chern()` keeps its method for a metal. `mode="Green"` is more accurate there, and the docstring says it.

Limits of the repairs:
- The error of the default Fermi level is about 0.01 t in three dimensions, and 0.03 t for a cell of 36 sites, as before.
- The default Chern number of a metal is 1 to 10 percent too small in the primitive cell, and 40 percent in a 3x3 cell.
  `mode="Green"` is within 1 percent on the same mesh. The default mode also raises
  for a metal whose Fermi line is too small for the mesh.
- `chern_density` misses 1 to 2 times delta/gap in the gap, from the broadening. `exact_at` gives the exact value.
- `chern_density` with an operator is slower for a large cell, by about 10 times for 50 orbitals. One product over all the
  energies in place of two for each of them is about 5 times faster in a first version, which is not in the code.
- Five starts do not prove the global minimum of the spread. For a superconductor with almost no gap on a coarse mesh the
  rounding still decides between two minima (0.838 to 1.185 on a 5x5 mesh), and the disentanglement still has one start.
- A lattice stretched along z only is not refused by the check of the bonds, and planes of a crystal closer than 0.66 are.
- A term added to a supercell that does not fit the mesh of the loop is not seen by the excitons.

Met on the way and not repaired:
- The example `2d/honeycomb_kekule_SC`, a random start in a 3x3 cell, does not converge in 1000 iterations. With a linear
  mixing of 0.6 and 0.3 the error stays at 4e-4 to 8e-4 for three seeds, and with the Broyden mixing the charge is not
  held. The primitive cell converges, and so does the 3x3 cell without the normal channel. The cause was not searched.
- The example `2d/tbg_kekule` starts from a random guess, and the Broyden loop does not converge for two of four seeds. The
  old code gives the same digits.
- The example `2d/rpa_triangular` starts from a random guess too, and does not converge for one of six seeds, on the code
  before the change of the default hopping and after it.
- The grids of the spin and charge kernels (`chitk/kernelchern.py`, `STATIC_DELTA` of `channelchi.py`) and the occupations of
  `kondotk/spinonspectrum.py` have absolute tolerances, and `pyqula2dmrgpy.py` drops the hoppings below 1e-5. Read in the code,
  not measured.
- A magnon calculation with the default meshes on a 2x2 cell of the square lattice used more than 8 GB. The call was not found.
- The Slurm backend of `parallelslurm` waits for ever for a task that fails before it starts, for instance when the folder of the
  call is on the disk of one node only. The example `2d/parallel_triton` met this when the quick examples ran inside
  a Slurm job, where it submits ten small tasks by itself.
- The KPM loop from a uniform start ends in a density wave whose phase the rounding picks.

## Tests

The suite has 2378 tests, 48 more than before this sweep. It ran twice in full:
- On a cluster node, four threads per process, on the merged code before the last corrections: 2366 pass, none fails, and
  three files are skipped for packages that are missing there.
- On a workstation, two threads per process, on the final code: all of them pass. The comparison of thread counts needs four
  threads and ran alone with six. The benchmark against wannierberri is skipped, since that package is missing.

The new tests add about 2 minutes to 65 minutes of tests on the same nodes.

The quick examples (`PYQULA_FULL_SUITE=1`, `2d/parallel_triton` with the local backend), the examples of the README and 110 of
the 112 notebooks ran on the merged code before the last corrections, and the ones on Wannier functions on the final code. The other two notebooks need
dmrgpy and more memory than the 8 GB of the run. Of the slow examples, the 145 that take less than 30 s ran too, and they end
except `2d/tbg_kekule`, which depends on its random start, as on the old code. The other 33 slow ones ran only on the old code. The website builds.

The new tests that are written for a wrong number of the old code fail there, except the one of the default mesh of the
Chern number, whose old value is in the table of its entry. The test of the KPM loop with a narrow kernel starts from the
density wave that it ends in, and the test that said that the most localized pair of the trivial Kane-Mele model
is symmetric, which is not true, says now that the symmetric pair is a stationary point.

After the default hopping was made to raise on a strained lattice, the whole suite ran again on a workstation: 2377 tests
pass, and the comparison of thread counts is not possible with the two threads of the run. Every example and notebook was started
for 12 s, and none of them meets the new error. 257 of the 620 had not ended by then.

Nothing ran on a GPU, and no timing was taken on an idle machine, so the times in this file give only the order of
magnitude.

## Default meshes, traces and the rounding

### kpm-trace-1. The KPM of a small cell has the noise of random vectors that it does not need

`h.get_dc_conductivity()` of a honeycomb cell with four orbitals changed by 12 percent between two equal calls, and the
KPM response by 2.5 percent. The trace took ten random vectors, where the four basis vectors give it exactly and cost less.
`trace=None` is the new default: the exact trace when the cell has at most `ntries` orbitals, and random vectors otherwise.
The exciton spectra had this rule already. It holds for the optical and DC conductivity, the sum rule, the response, the
orbital magnetization, the density of states, the band-resolved one, and the total energy with the KPM. The mean energy of the
band-resolved density of a two-site cell was off by a tenth of its value.

Test: `tests/kpm/test_exact_trace.py`.

### orbital-magnetization-1. The orbital magnetization of a flake is a random number with the defaults

The operator grows with the distance to the center, so one random vector has an error of the order of the moment. For a
Haldane flake of 600 sites with the Fermi level at -0.3 the exact moment is -33.78, and four default calls gave 34.5, 28.0,
-34.9 and -17.6, with no message. For 384, 1176 and 2400 sites the standard error of the default was 21.7, 65.9 and 131 for a
moment of 12.4, 48.2 and 93.7.

The default is now the sum over the eigenstates up to 3000 orbitals (0.4 s for 1176 sites, 2.7 s for 2400). Above, or when a
keyword of the expansion is given, it is the expansion, with a warning when the statistical error is above 10 percent.

Test: `test_streda_slope_is_the_chern_number` takes the default now, and also asks that the moment is odd in the Fermi level.

### kekule-1. A Kekule term on a lattice without hexagons

`h.add_kekule()` on a chain or on a square, cubic or Lieb lattice changed nothing, with no message, and `h.add_chiral_kekule()` on a lattice with
one site ended in an IndexError. Both raise a `ValueError` that says what is missing. A very
sheared honeycomb cell, [[3,0,0],[24,1,0],[0,0,1]], was silent too, and it gets the term of the square one now. A first version of the check looked for pairs of sites
at the distance of two opposite corners, which a square lattice has too, so it never raised. It asks now for a first-neighbor bond that
joins the cell to a hexagon of the pattern.

### default-meshes-1. The Fermi level and the filling of a metal with the default k-mesh

`h.set_filling()` and `h.get_filling()` counted the states on 10 points per direction, and `h.get_fermi4filling()` on 8. The states of a metal
are counted one by one, so the Fermi level was off by up to 0.38 t: at filling 0.13 of the triangular lattice, 0.32 t at 0.42 of the square
lattice, 0.22 t at 0.3 of the cubic one, 0.14 t at 0.42 of the honeycomb one. `h.get_filling()` of a chain at filling 0.42 gave 0.5.

The default mesh follows the size of the cell now (`kpointstk.kmesh.filling_nk`): 90000 k-points for one orbital, and n^2 times fewer for n
orbitals, with at most 300 and at least 10 per direction. The error is about 0.001 to 0.003 t for a small cell in one and two
dimensions and 0.01 t in three, and a call takes 20 to 40 ms in two and three
dimensions, and 0.2 s with a pairing. A square supercell of 16 sites or more keeps 10 points or a few more, and it has the error it had, 0.03 t for
36 sites of the triangular lattice. A chain takes 144 points for 25 sites.

The density matrix and the total energy take the same mesh, and the expectation values take it with at least the 30 points they had. For a
square lattice in a field of 0.2 the moment was off by 0.0013 and is off by 0.0001. `total_energy(use_kpm=True)` and `set_filling(mode="KPM")`
keep 10 points. The mesh of a loop, or of `set_filling`, still comes first.

The second reading corrected these things. The holes of a Nambu Hamiltonian are not counted, so the two forms of one state have the same mesh and
the same energy. A filling per site is fitted on the mesh of `h.get_vev()`. `set_filling` and `get_fermi4filling` take the mesh of the loop,
so that the filling of the loop leaves the state as it is. `h.get_vev()` of the valley or the Berry operator, which are applied to one state at a
time, takes 2 to 16 s for a cell of one or two sites, where it took 0.1 to 3 s, and a paired `set_filling` of the square lattice 1.2 s for 0.07 s. And the 3D default of the spin splitting density took about 5 minutes and 9 GB.

Test: `tests/spectrum/test_default_filling_mesh.py`, against the filling of the chain and of the square lattice from an integral.

### filling-zero-1. A state exactly at zero energy is full or empty by its rounding error

At half filling the square lattice has a line of states at zero energy, which the diagonalization returns at 1e-16. `h.get_filling(nk=6)` gave
0.528 or 0.556, depending on a change of the Hamiltonian by one part in 1e15, where the occupation of `h.get_vev()` was right. A level at zero
within the rounding of the energies is half full now, the limit of T going to zero. Found by changing every matrix by one part in 1e15 and
calling all the methods.

Test: `test_a_level_at_the_fermi_energy_is_half_full` in `tests/spectrum/test_default_filling_mesh.py`.

### default-meshes-2. The spin splitting density is a set of spikes with its defaults

`h.get_spin_splitting_density()` took 20 points per direction with a broadening of 0.01 t, and in a metal the curve differed from the converged
one by several times its height. The mesh and the broadening follow from each other now, as for the density of states: 0.05 t by default, on
the mesh that resolves it. The diagonalizations are batched, 10 s for the default of a cubic lattice.

### polarizability-gap-1. The static polarizability of graphene is 1e14 on a mesh that holds K

`h.get_polarizability(nk=6)` divides by the difference of the two levels at K, which is 1e-15, so the result was 4e13 or 2e13 depending on the
rounding. The check for a gap, shared by the excitons, asked for a gap above zero, and rounding passed it. The gap has to be above
1e-10 of the largest energy now, and the call is refused. `nk=5` works as before.

Test: `test_a_dirac_point_on_the_mesh_has_no_static_polarizability` in `tests/bse/test_bse_guards.py`.

### Seen and left

- The default temperatures and broadenings follow the largest hopping, which is the largest matrix element. With a Rashba coupling
  it depends on the axis of the spin, so a rotation of all the spins by 0.3 pi moves a default dI/dV by 0.3 percent and the default
  Berry curvature dipole by 3 to 8 percent. With `T` given the numbers are equal to all digits. This belongs to the open choice of one unit
  of energy for the package (`bug_audit_19.md`).
- Checked with no finding: 200 public methods of the Hamiltonian on 20 kinds of input (0D to 3D, spinless, spinful, Nambu, sparse,
  supercell, after a loop) for accidental exceptions, and the same methods on six models written in up to eight ways (sparse, empty Nambu
  space, rotated spin axis, a site moved to another cell, another unit of energy, rotated lattice) for numbers that should be equal.
- Removed: `skeleton.py`, `sculpt.build_ribbon`, `green.full_inverse` and `inout.writefile`, which raised a NameError or an AttributeError on every
  call (recorded in `bug_audit_2.md`).

## Responses and excitons

### resp-1. The excitons of a Hamiltonian changed after its mean-field loop

A term added after a mean-field loop, when it changes the occupied states, is not in the state that the loop
converged, and the dressed responses refuse it. The excitons read the same interaction `h.V` and did not. For the antiferromagnet of the honeycomb
lattice (U=4, half filling, nk=4) with a sublattice mass of 1, which keeps the rotation of the spin, the lowest
exciton at Q=0 is the Goldstone mode and has to be at zero.

| mass added | full equation | Tamm-Dancoff, iterative | with `screening="rpa"` |
|---|---|---|---|
| before the loop | 4.3e-5 i | 1.053 | 0.989 |
| after the loop, before the repair | 1.436 | 1.689 | 1.792 |

The optical conductivity with excitons at w=3 and delta=0.3 was 0.046+0.105i in place of 0.087+0.058i.

Cause: `exciton_interaction` and `single_frame_interaction` of `bsetk/interaction.py`, through which every
exciton routine takes its interaction, read the record of the loop without looking at the matrices.

Repair: both call `require_loop_state`, the check of the dressed responses, when the interaction is the one of
the loop. This covers the three solvers, the screening, the bands, the spectral functions and the excitonic
optics. The following is accepted as before, with the same numbers: an interaction given with `V=`,
`kernel="none"`, another `nk`, a rotation of the spin, a supercell, another unit of energy, and a shift inside
the gap.

The check compared only the levels, so it refused also a term that leaves the occupied states as they are, for the
excitons and for the magnons. The mean field is a function of the density matrix, so such a state is still
self-consistent. Now, when the levels moved and the cell, the basis and the mesh are those of the loop, the density
matrix is compared at every k-point, and the state is accepted when no element moves by more than 1e-6. A Zeeman field
of 0.1 along the moments of the antiferromagnet, or in any direction in a semiconductor without moments (U=2 or U=1
with J1=0.5, a mass of 1.5), gives the same excitons to six digits after the loop and inside it: -0.2, 0.2, 2.672684
and 3.138149 for the antiferromagnet. A mass of 1 or of 1e-3, a Rashba coupling, a field across the moments and a field
of 3 that closes the gap are refused. The cost is one more diagonalization of the mesh, only after a change that moves
the levels.

A cell cut out of a converged bulk is refused for any width, also with `nk` given. A ribbon of width 4 of the
antiferromagnet had a mode at -0.33+0.26i. `h.remove_spin()` and `h.turn_spinful()` drop the interaction, and now also
the matrices of the loop, so the message is that there is no interaction.

Record to correct: `loop_state.md` says that the excitons have no zero mode that shows the error. The full
equation has it at Q=0 (`tests/bse/test_bse_goldstone.py`). Its first open point is closed.

Tests: `test_a_mass_added_after_the_loop_is_refused` in `tests/bse/test_bse_goldstone.py`, and
`test_a_field_along_the_moments_keeps_the_state` in `tests/chi/test_term_after_the_loop.py`.

What users will see: the excitons raise `ValueError` for a term that changes the occupied states and is added after the
loop, and for a ribbon or a flake cut from a converged bulk. The magnons and the dressed responses accept a term that
does not change the occupied states, which they refused. `h.loop_matrices = None` turns the check off, and `V=` gives
the interaction by hand.

What stays open: a supercell that does not fit the mesh of the loop has no mesh on which the levels can be compared, so
a term added to it is not seen. The antiferromagnet at nk=4, in 3x3 cells with a mass of 1 added, gives 0.673 at nk=2
without an error, the number of before. A term that keeps the occupied states, added together with a rotation of the
spin or a supercell, is refused, since the two density matrices cannot be compared.

### resp-2. `h.get_iets_ldos(energies=...)` ends in a TypeError

The argument for the energy is `e`, and `energies=`, the name of every sibling, ended in "got multiple values
for keyword argument 'energies'". So did `imode="mesh"`, the only value it has.

Repair: `energies` is a second name of `e` for several energies, and giving both is refused. `imode` goes
through. On an antiferromagnetic honeycomb lattice (U=4, nk=4) `energies=[0.2,0.7,1.5]` and `e=[0.2,0.7,1.5]`
give the same map, and the numbers of `e=` are the ones of before.

Siblings: `get_qdos_iets`, `get_magnon_bands` and `get_plasmon_bands` scan a q-path, and a `q` ended in the same
TypeError. The magnons and the plasmons refused it with a message only for an interaction between sites. The
three refuse it now with that message.

Test: `test_the_iets_map_adds_up_to_the_trace_of_the_spin_response` in `tests/chi/test_local_rpa_response.py`. The
sum of the map over the sites is the imaginary part of the trace of the spin tensor.

### resp-3. `mode=` of a dressed response ends in a TypeError

`get_spinchi_full`, `get_spinchi_ladder`, `get_densitychi_RPA` and `chi_AB_RPA`, `chi_ops_RPA` of `chitk/rpa.py`
pass their keywords to `chiAB` next to a fixed `mode="matrix"`, so `mode="trace"`, which `h.get_chi` takes, was a
TypeError. For an interaction between sites it was a ValueError.

Repair: the dressing needs the whole matrix, and the local response is a mean of matrices, so the matrix is
always computed and reduced at the end (`takes_mode` in `chitk/rpa.py`). The definitions are the ones of `chiAB`:
`"diagonal"`, and `"trace"` as the mean of the diagonal. For the full spin response this is the mean over the
three components and the sites. Without interaction, and with V=0, the result equals the Lindhard sum of `chiAB`
to 2e-16 in the three modes, at a finite q and for q=None. The default is `"matrix"` as before, with the same
numbers in 18 cases compared.

The routines that read the matrix themselves (`get_iets_ldos`, `get_qdos_iets`, `get_magnon_bands`,
`get_plasmon_bands`) refuse `mode`.

Test: the same as in resp-2.

### resp-4. Absolute energies in the excitons, the Kondo response and the degenerate pairs

If every energy of a Hamiltonian is multiplied by s, a susceptibility is divided by s. Four energies did not
follow the hopping.

1. The broadening of the exciton maps (`get_exciton_structure_factor`, `get_exciton_kdos_bands`), 0.05. On a
   honeycomb lattice with a mass (nk=4, V1=0.6t) the map in units of the hopping was wrong by 1.0 times
   its maximum for t=1e-3 and by 26 times for t=1e3. The Chebyshev route stopped at t=1e3, since it would need
   926063 moments.
2. The broadening 0.05 and the frequencies 0 to 3 of the response in real space (`TruncatedTDHF`).
3. The frequencies 0 to 4 of the two `get_moment_spinchi`, of the Kondo and of the Anderson lattice. Their
   broadening followed the hopping before.
4. `DEGENERATE_TOL=1e-8` of `chitk/chiAB.py`, the distance below which two states count as degenerate. A
   degenerate pair has the weight f' in place of (f_a-f_b)/(e_a-e_b-w+i delta). For a chain in a Zeeman field of
   1e-6 t, at q=0 and w=0, the transverse response is zero up to 1e-6, since the broadening is much larger than
   the splitting. With t=1e-3 the splitting is below 1e-8, and the transverse response became 0.0419/t, the one of
   a degenerate pair, the same as the longitudinal one.

Repair: `None` as the default, and the old number times the largest hopping, by `scaled_energy` of
`topologytk/green.py`. For the Kondo and Anderson lattices it is the hopping of the conduction electrons, by
`scaled_energy` of `kondotk/pairs.py`. The tolerance is `degenerate_tol(h)`, passed to every kernel: the Lindhard
sum of the two CPU routes and of the device, the local spin response, the pair basis on the CPU and on the device,
the kernel of the spinon response, and the check of the state of the loop. The static limit of
`broadening="mermin"` had a broadening of 1e-10, which scales too, so that it stays below the tolerance.

The tolerance is at least 1e-13 times the largest matrix element, the rounding of a level. Without this floor it fell
below the rounding for an onsite energy above roughly 1e6 times the hopping, and at a hopping of 1e-8 with onsite
energies of order one the static charge response was -9.286 in place of -10.625. At a hopping of one it changes nothing
for onsite energies below 1e5.

In the kernel of the spinon response at T=0, a level 1e-6 t below the Fermi energy had the occupation 1/2 for
t=1e-3 and has 1 now, as for t=1.

The interval of the Chebyshev expansion had an absolute margin of 2e-5, which moved the default energies of the
exciton maps by roughly one percent at t=1e-3 and changed the map on its grid by 0.15. It scales too.

After it, the maps and the responses in units of the hopping are the same for t=1e-3, 1 and 1e3. The largest
difference is 4e-14 of the maximum for the exciton maps and 6e-12 of the largest element for the Lindhard sums. When the largest hopping is one all of them are the ones of before to the 14 printed digits.

Test: four rows of `tests/conductivity/test_response_energy_units.py`, the excitons by the two
methods, the response in real space and two spins almost degenerate. They fail on the old code.

What users will see: `delta=None` and `energies=None` in the signatures. A Hamiltonian whose largest hopping is
not one has another default broadening in these routines. The largest hopping is the one of the converged matrices, so
an interaction between neighbors changes it also for t=1: with U=2, V1=0.5 and a mass of 1 it is 1.106, the default
`delta` of the exciton maps goes from 0.05 to 0.0553, and the maximum of the map at Q=[0.25,0,0] goes down by 9%. The
spin and charge responses do the same already.

What stays open: these energies are still absolute, read in the code and not measured. `STATIC_DELTA=1e-12` in
`channelchi.py`, the 1e-9 for a level at the Fermi energy at T=0 in `_occupations` of `kondotk/spinonspectrum.py`, and
`degenerate_tol=1e-9` and `xtol=1e-12` of `_poles`, `kernel_modes` and `_groups` in `chitk/kernelchern.py`.

### resp-5. The same absolute energies in the charge response of a finite system and in the time evolution

`chargechi` and `chargechi_row` of `chi.py` compared the levels, and the frequency with zero, with the absolute
1e-8. `evolve_chi` of `timeevolution.py` did the same with the levels, and its temperature of 1e-7 was absolute.

Case: a ring of 4 sites with two levels at the Fermi energy split by 5e-7 t.

- `chargechi` at w=5e-6 t (delta=1e-5 t, temp=1e-2 t) is -0.156/t for t=1 and 1e3. For t=1e-3 it was -6.406/t, the
  static value, since w was taken as zero. In `chargechi_row` with its default delta and temp it was -1.66e4/t.
- `evolve_chi` at the same times in units of 1/t was different by 0.097 of its maximum for t=1e-3 and by 1.5e-3 for
  t=1e3. With a splitting of the levels of 5e-5 t the difference was 0.038 for t=1e-3.

Repair: `degenerate_tol(h)`, and the temperature is 1e-7 times the largest hopping. The numbers are now the same in
the three units, to 4e-15 for the response and to 3e-10 for the evolution. At a hopping of one they do not change.

The excitonic optics with `method="kpm"` pass the unit of energy to the Chebyshev interval. The result was right to
4e-10 before, and it agrees to 2e-15 now.

Test: the row "ring with two close levels" of `tests/conductivity/test_response_energy_units.py`. It fails on the old
code.

### resp-6. A momentum given to a scan over a q-path ends in a TypeError

`h.get_exciton_bands(Q=...)` and `h.get_magnon_bands(method="tdhf",q=...)`, and with `Q=` and `by="weight"`, ended in
the "got multiple values for keyword argument" of Python. So did `method="pair"` with `q=`.

Repair: a `ValueError` that names the keyword, as in `get_magnon_bands` with `method="rpa"`: "get_exciton_bands scans
a q-path, pass qpath or nq rather than Q". No test, since no number was wrong.

### Met on the way

Not repaired.

- `LocalSpinKernel` of `chitk/kernelchern.py` takes absolute tolerances for a Hermitian vertex (1e-8) and for a
  mean field that conserves Sz (1e-10). `STATIC_DELTA=1e-12` of `channelchi.py` is absolute.
- `internal_consistency.md` lists `get_iets_ldos` among the routines whose single energy is `e=`. It still is, and
  `energies=` is accepted for several.
- `test_kpm_loop_holds_the_charge_with_a_narrow_kernel` of `tests/scf/test_densitydensity_kpm.py` failed on a
  cluster node on the code before this patch and after it, with the same number: the loop does not converge in 300
  iterations and the error stays at 3.1e-5, above tol=1e-5. The docstring says 34 iterations, so the result may
  depend on the processor or on the versions of the libraries. The cause was not searched.

## Transport, Green's functions and surfaces

### transport-1. The Floquet-Keldysh current depends on the unit of energy when the hoppings are small

Wrong behaviour: the DC current between two superconducting chains (pairings 0.2 and 0.3, onsite energy 0.1 in one,
coupling 0.5, V=0.25, delta=1e-3, `selfenergy_method="direct"`), with every energy multiplied by s, divided by s:

| s | adaptive, before | fixed, before | both, after |
|---|---|---|---|
| 1 | 0.238799 | 0.238799 | 0.238799 |
| 1e-6 | 0.238803, with three warnings of the quadrature | 0.238799 | 0.238799 |
| 1e-9 | 0.197119 | 0.226874 | 0.238799 |

Cause: the cache of the selfenergies in `keldyshtk/current.py` had the energy rounded to 1e-10 as its key, so
different energies shared one selfenergy. Two more absolute numbers of the same file had the same root. The
regulator of the central cells was 1e-12, and a junction with a central cell (V=0.3, nmax=4) gave 1.3793, 1.3232
and 0.1420 at s=1, 1e-9 and 1e-11. The check whether the two leads are equal had an absolute part of 1e-12, so at
s=1e-12 two different leads counted as one.

Repair: the key is the energy itself. The regulator is 1e-12 times the smaller hopping of the leads
(`lead_units`), and the check of the leads is relative to the size of the selfenergy. The three are now equal at
every s to 1e-13. The rounding saved no work: the number of solved energies at s=1 is the same, 28014 for the
adaptive and 38976 for the fixed quadrature, and the current at s=1 is the same to the last digit.

Test: `test_floquet_current_does_not_depend_on_the_unit_of_energy` in `tests/transport/test_energy_units.py`, with
and without a central cell. It fails on the old code.

Users see: nothing at a hopping of order one. The repair is for the direct route, the default of `get_dc_current`. The
default route of `get_iv_curve` is under "Met on the way".

### transport-2. A lead with gain is refused when the hoppings are small

The record says that the causality check of `greentk/rg.py` has an absolute scale. The check itself does not:
`causality_violation` is relative to the size of the Green's function, and the Dyson residual has no units. With
hoppings of 1e-3, 1 and 1e3 a healthy two-orbital lead gives the same Green's function to 1e-8 in units of the
hopping, and a lead that double precision cannot resolve (six orbitals, no onsite matrix, E=0, delta=1e-12 t) is
refused, in the three backends.

What was not relative is the test before it, whether the lead has to be causal at all. It asked for a Hermitian onsite
matrix, up to 1e-8 and to 1e-5 of each element. A chain with a gain of 1e-6 t in its cells and delta=1e-7 t gave its
Green's function at t=1 and t=1e3, and at t=1e-3 it counted as Hermitian and was refused with a ValueError. The same
chain at t=1 with an onsite energy of 0.5 t, which only moves the zero of energy, was refused too.

Repair: the anti-Hermitian part of the onsite matrix is compared with delta, in `_causal_sign` and in its compiled copy
`_accept_jit`. When the norm of (H-H^dag)/2i, bounded by the largest sum of a row, is below delta, the Green's function
has to be causal. When it is not, nothing can be asked. Both are energies, so there is no tolerance and no unit.

A first version of this repair used 1e-8 of the largest element of the lead. The second reader found that it refused a
lead that was solved before, a cell with an orbital at 1000 t next to the one with the gain, since the far level sets
the largest element. The comparison with delta gives the exact value there.

After: the lead with t of 1e-3, 1 and 1e3, with the onsite energy of 0.5 t, and with the far level at 1000 t gives
0.15000+0.98869i, the solution of the quadratic equation of the chain, to 1e-6.
Test: `test_a_lead_with_gain_in_any_unit_of_energy` in `tests/green/test_rg_accept_check.py`. It fails on the old code.

Users see: nothing for a Hermitian lead. A lead that is not Hermitian by more than delta, also when this is only
rounding, for instance at delta=1e-12 with elements of 1e4, is now accepted on its Dyson residual only.

### transport-3. A Green's function without delta depends on the unit of energy

`bloch_selfenergy` (0.01), `green.supercell_selfenergy` (1e-3), `green.interface` (0.01), `dysonNNN`, `dysonLR` and
`green_chain` (0.01) had an absolute broadening when none was given. With H and the energy multiplied by s, the
product s G changed by these fractions of its largest element:

| routine | s=1e-3, before | s=1e3, before | both, after |
|---|---|---|---|
| `bloch_selfenergy`, chain at E=0.3 | 0.81 | 7.7e-4 | 2e-15 |
| `supercell_selfenergy`, two cells of it | 0.45 | 5.1e-4 | 1e-14 |
| `interface`, honeycomb and massive honeycomb | 0.97 | 1.6e-2 | 3e-16 |
| `green_chain` | 0.81 | 1.0e-3 | 9e-15 |
| `dysonNNN` | 0.89 | 4.1e-3 | 2e-15 |
| `dysonLR` | 0.90 | 4.9e-3 | 2e-15 |

Repair: `delta=None` is the old number times the largest hopping. Where there is a Hamiltonian it is
`topologytk.green.scaled_energy`, and where there are only the matrices of a chain it is
`transporttk.selfenergy.lead_unit`. For a chain at a transverse momentum the hopping is read from the crystal, since
the matrices of the chain change with the momentum. For an interface it is the smaller one of the two crystals, as
for the broadening of a junction. The same was done for the siblings: `bloch_selfenergy_batch`,
`supercell_selfenergy_batch`, `supercell_green`, `green_kchain` and its variants, `interface_multienergy`,
`surface_multienergy`, `green_surface_cells`, `green_triangle`, the three backends of `green_renormalization` (1e-3)
and the lead routines of `transporttk/selfenergy.py` (1e-5). In all, 22 routines agree in the three units to 2e-13,
and in these 22 cases the numbers at a hopping of one are bit for bit the ones of before.

Test: `tests/green/test_default_broadening_units.py`, seven routines at 1e-3 and 1e3.

Users see: another default broadening when the largest hopping is not one. Every call inside the package passes its
own `delta`, so nothing changes there. Two cases can change also with a hopping of one. The routines that take only
the matrices of a chain count every element between two orbitals of a cell, so a transverse field or an s-wave
pairing larger than the hopping sets their unit. And `interface` between two crystals takes the smaller of their
two hoppings.

Open: `green.dyson` (the old loop with `gf_convergence`) has an absolute `eps` of 1e-3. Nothing in the package
calls it. `effective_tridiagonal_hamiltonian` (1e-5) and `build_effective_hlist` (1e-4) of `transporttk/smatrix.py`, and
`generate_function` (1e-2) of `dostk/adaptivedos.py`, have absolute defaults too, and their callers pass `delta`.

### transport-4. The surface DOS refuses hoppings that reach two cells

`dos.surface_dos` raised a ValueError ("turn_no_multicell only works for Hamiltonians with first-neighbor-cell
hoppings") for a hopping to the second cell, in 2D and in 1D. The existing pieces compose, so no new formalism was
needed. `green_kchain` already writes a chain with longer hoppings in its larger layer and returns the Green's
function of the outermost cell, and only the conversion of the Hamiltonian before it refused.

Repair: the conversion is made only for hoppings to the neighboring cells, and a longer range goes to `green_kchain`,
for both surfaces. The ordinary calls run the same code as before, and the ones compared (chain and honeycomb
lattice, both surfaces, with an operator) give the same digits.

The reference is the same crystal written with a cell of n of its cells, which has hoppings to the neighboring cell
only and which the old code takes. Its DOS is projected on the outermost of the n cells. Two different sites per
cell, complex hoppings, delta=0.1, at E=-0.7 and 0.2:

| crystal | surface | reference | `surface_dos` |
|---|---|---|---|
| chain, range 3 | first cell | 1.15464732, 5.52361369 | 1.15464732, 5.52361369 |
| chain, range 3 | `reverse=True` | 1.11429346, 0.88824168 | 1.11429346, 0.88824168 |
| 2D, range 2 | first cell | 0.84548412, 3.73456998 | 0.84548424, 3.73456998 |
| 2D, range 2 | `reverse=True` | 0.96064329, 0.70323386 | 0.96064336, 0.70323386 |

A hopping to the second or to the third cell across the chain, along the first lattice vector, was refused too and
works now. The reference is the cell repeated across the chain, with its DOS divided by the number of cells. For
ranges 2 and 3 and both surfaces the two agree to 4e-7 or better.

Test: `tests/dos/test_surface_dos_long_range.py`, the four rows. It fails on the old code.

Users see: a surface DOS where there was an error. For `HT.surface_dos` see transport-7.

Open: `dos.surface2bulk` still refuses a hopping to the second cell along the chain, with a message that says to
repeat the cell.

### transport-5. LocalProbe.get_dos takes a superconducting tip at the center of its gap

Measured, and it is wrong for the user. The tip has a pairing of 0.3, the sample is a chain with a pairing of 0.1
and an onsite energy of 0.2, delta=0.02, and the coupling is T=1. The reference is made of two finite chains of 3000
cells, put together cell by cell:

| E | before | after | finite chains |
|---|---|---|---|
| 0 | 0.034014 | 0.034014 | 0.034014 |
| 0.05 | 0.042386 | 0.044715 | 0.044715 |
| 0.2 | 0.247397 | 0.292677 | 0.292677 |
| 0.35 | 0.259630 | 0.231275 | 0.231275 |
| 0.6 | 0.264145 | 0.221596 | 0.221596 |

So the error was 15 percent inside the gap of the tip and 19 percent outside. At T=0.3 it was 0.4 and 4 percent at
the same energies, and it vanishes for a weak coupling, where the tip does not change the sample.

Cause: `get_dos` froze the tip at zero energy, which is right for a normal tip, a wide-band metal, and not for one
with a gap. The scattering matrix of the same probe already took such a tip at the energy of the calculation.

Repair: `get_dos` takes the tip of `with_scattering_tip`, the one of the conductance. A normal tip is still frozen
and gives the same digits as before.

Test: `test_the_dos_under_a_superconducting_tip` in `tests/transport/test_localprobe_dos.py`. It fails on the old
code.

Users see: another DOS under a superconducting tip at a strong coupling.

### transport-6. The range of the hoppings is read relative to the largest one

Measured, and it was a silent wrong number in small units. Every hopping below an absolute 1e-7 was dropped. For a
chain with hoppings s and s/2 to the first and the second cell, at E=0.3 s and delta=0.1 s, the Green's function
times s is

| s | before | after | average over the zone |
|---|---|---|---|
| 1 | 0.246570-0.310137i | 0.246570-0.310137i | 0.246567-0.310134i |
| 1e-6 | 0.246570-0.310137i | 0.246570-0.310137i | the same |
| 1e-8 | 0.003865-0.505032i | 0.246570-0.310137i | the same |
| 1e-10 | 0.003865-0.505032i | 0.246570-0.310137i | the same |

The value at 1e-8 is the chain without its second hopping. A square lattice with three hoppings goes in the same way
from 0.3323-0.3696i to 0.2882-0.3374i, and now it stays.

Repair: `hopping_cut` in `htk/kchain.py` is 1e-7 times the largest element between two different orbitals, the unit
of `energy_scale`. It is never below the rounding of the largest element of all, so cells coupled by rounding only
are still decoupled. The same cut is used in:

- `detect_longest_hopping`, which every decimation and every junction reads,
- `neighbor_hopping`, the form that `get_1dh` returns, also for its test of the backward hopping, which was an
  absolute 1e-6,
- `chain_range` of `greentk/supercell.py`,
- `multicell.turn_no_multicell`, which had a second test with an absolute 1e-5. That test is removed, and so is its
  argument `tol`, which nothing in the package gave,
- `multicell.no_multicell_mismatch`, the check of `get_no_multicell`. It does not count a far hopping that
  `turn_no_multicell` drops as negligible, so such a hopping is not refused in large units.

The slicing of a central region (`transporttk/slicing.py`) had an absolute 1e-10. A supercell whose sites are not
ordered cell by cell is refused, and at s=1e-10 it was not refused and gave a conductance of 0. The cut is now 1e-10
times the largest element of the central Hamiltonian.

Test: `test_the_second_hopping_counts_in_any_unit_of_energy` in `tests/green/test_adaptive_selfenergy_panels.py`,
against the average over the zone. It fails on the code before.

Users see: nothing at a hopping of 1. When the largest hopping is not 1, the cut moves with it, so in a crystal with
a largest hopping of 3 a hopping between 1e-7 and 3e-7 is now dropped. The unit counts every element between two
orbitals, so an onsite field of 1000 hoppings that mixes the two spins moves the cut to 1e-4 hoppings.

A tail of the hoppings is refused by `get_no_multicell` from the same size as before at a hopping of 1. With a tail to
the second cell of 3e-5, 5e-6, 1e-6, 3e-7 and 1.5e-7 both codes raise, and with 9e-8 and 1e-8 both work, in a chain
and in a square lattice. In a cell of 30 sites the tail of 9e-8 raised before, since its elements add up to more than
1e-5, and it works now.

`Hamiltonian.get_no_multicell` compared the hoppings with an absolute 1e-6. A chain whose backward hopping is 1.7 times
the forward one was refused at s=1, and at s=1e-6 it was made reciprocal in silence. The number is in the same unit now.

Open:

- `pyqula2dmrgpy.generate_fermionic_chain` drops every hopping below 1e-5, by reading the code. It was not run.

### transport-7. The surface DOS of a junction is the one of one cell

Measured, and it was wrong for hoppings beyond the neighboring cell. The junction writes its leads in layers of n
cells, and `HT.surface_dos` gave the DOS of the whole layer. Two different sites per cell, delta=0.1, at E=-0.7 and
0.2:

| junction | lead | before | after | `dos.surface_dos` of the lead |
|---|---|---|---|---|
| chain, range 2 | right | 3.85497889, 6.38536446 | 1.17137947, 5.64230038 | 1.17137947, 5.64230038 |
| chain, range 2 | left | 3.49980691, 1.26859231 | 1.08311576, 0.87866792 | 1.08311576, 0.87866792 |
| chain, range 3 | right | 6.60879765, 7.25395565 | 1.15464732, 5.52361369 | 1.15464732, 5.52361369 |
| 2D, range 2 | right | 2.22986498, 4.90407119 | 0.92652527, 3.51190912 | 0.92652522, 3.51190912 |
| 2D, range 2 | left | 2.26091014, 1.38097759 | 1.05312130, 0.74579219 | 1.05312130, 0.74579219 |

A lead of range 1 next to one of range 2 or 3 was wrong too, since both are written in the same layer, and it is
right now. With hoppings to the neighboring cell only, the digits are the ones of before.

Repair: `principal_layers` gives also the number of cells of the layer, the junction keeps it as `lead_cells`, and
`surface_dos` takes the first cell of the layer for the right lead and the last one for the left lead. The junction at
one momentum of a 2D junction keeps it too. The operators "sz" and "electron" give the numbers of `dos.surface_dos`.
An operator given as a matrix is one of the layer, as everywhere in a junction, and its block on that cell enters.

Test: `test_the_surface_of_each_lead_is_the_end_at_the_junction` in `tests/transport/test_junction_ends_and_center.py`
has a second row, with hoppings to the second cell, against a finite chain of 300 cells. The two agree to 1e-5, and
the row fails on the code before.

Users see: a smaller surface DOS for a junction with long hoppings, the one of one cell.

### transport-8. The fitted selfenergies in small units

Measured, and it was wrong in two routines. `aaatk/selfenergy_aaa.py`, the fit that `get_iv_curve` takes by default,
and `qtcitk/selfenergy_qtci.py` store the solved selfenergies under the energy rounded to 1e-12. In small units several
energies of the fit then share one selfenergy. A chain with hopping s, delta=1e-3 s, in the window from -s to s, the
largest error of the selfenergy in units of s at 41 energies between, against the direct solve:

| s | fit | before | after |
|---|---|---|---|
| 1 | rational | 9.1e-6 | 9.1e-6 |
| 1 | tensor train | 5.8e-7 | 5.8e-7 |
| 1e-9 | rational | 9.1e-6 | 9.1e-6 |
| 1e-9 | tensor train | 4.3e-4 | 5.5e-7 |
| 1e-11 | rational | 5.7e-2 | 9.2e-6 |
| 1e-11 | tensor train | 4.2e-2 | 4.9e-7 |

It was also the reason why the current with `selfenergy_method="aaa"` did not end in small units. With hoppings of 1e-9
and `fixed_nmax=4` it had not ended after five minutes, and now it gives 0.17677664 in 0.7 s, the value at s=1.

Repair: the key is the exact energy, one line in each, as in transport-1. The points that a round of the fit keeps
from the round before are the same numbers, so no solve is repeated: 328 solves at s=1 before and after. The count of
the tensor train changes from one run to the next, also in the code before.

Test: `test_the_interpolated_selfenergy_follows_the_energy_between_grid_points` in `tests/qtci` has a second row, the
unit 1e-11, and the rational fit. The row fails on the code before.

### Met on the way, not repaired

- The default energies of `dos.surface_dos`, from -0.5 to 0.5, are absolute, and the default broadening is not.
- `chitk/pmchi.py` rounds the energies to 1e-10 for the occupations, an absolute number. This is by reading the code, it
  was not run in small units.

## Topology and symmetries

### topo-1. topology.chern_density with its defaults does not give the Chern number in the gap
`topology.py`, `topologytk/green.py`. The default energies were 40 points between -1 and 1, with a step of 0.051 and
a width of 0.02. The record names the step. There was a second defect: the first energy, -1, is inside the band, so
the states below it were left out. Spinless Haldane model, `nk=10`, integral up to zero energy, for C=1: 5.911 with
t2=0.05 and -1.806 with t2=0.1. Now 0.933 and 0.965 with the new defaults.

Repair:
- The default energies go from one hopping below the lowest level of the mesh to one hopping above the highest one,
  with a step of delta/3.
- The cumulative integral always takes steps of at most delta/3, also between two given energies that are further
  apart. With a step of delta/2 the error was 1e-3, with delta/3 it is below 1e-5. So `es=np.linspace(-4,4,41)` gives
  0.96510, the same as the default.
- `nk` is 20 by default (10 before), and delta stays at 0.02 hoppings.
- The density at all the energies comes from one diagonalization per k-point (`green.energy_curvature`), and not from
  five Green's functions per k-point and energy. This is what pays for the 1201 energies. A non-Hermitian Hamiltonian,
  and an operator that is not linear or that depends on the energy, take one inversion per energy.
- `dk` is now the step of the derivatives of H(k), and not of the Green's function, so it does not have to follow
  delta. The default is 1e-4. `green.default_dk` is gone.
- Further than two hoppings, and 100 delta, from every level the step is 1/300 of the distance to the closest level, since
  the density is a smooth tail there. So a level at a very large energy costs little: with a decoupled copy of the model
  at 1e4 hoppings the default takes 8561 energies and 0.4 s, and the integral is 0.96510 as without the copy.
- The call is refused by its memory, 2 GB for the energies times the k-points. This is 24 million energies at `nk=20`, for
  delta=1e-6. The message gives the smallest delta that works. The energies `np.linspace(-4,4,40)` with delta=1e-3 at
  `nk=10` take 0.2 s.
- `dk=None` is the default step in `chern_density`, `dOmega_dE_generator` and `dOmega_dE_kmap`.

Against the old code at the same `es`, `delta` and `nk`, with a Haldane model with an imbalance, one with Rashba and a
tilted exchange weighted with sz, and one with gain and loss: the density agrees to 1e-5 relative or better, which is
the finite difference of the old one.

What is left is the broadening. The integral misses between 1 and 2 times delta/gap for C=1: 0.035 for a gap of 0.9,
and 0.06 for a gap of 0.45. The docstring says it, and `exact_at` removes it: 1.00006 at `nk=20` and 1.00000 at `nk=40`.
A smaller default delta was not taken, since the density itself then shows the points of the mesh.

Time: 0.1 to 0.2 s for the default call of a cell with two orbitals, about 1 s before. A cell of 50 orbitals without an
operator is faster too. With an operator that cell takes roughly 3 times longer per k-point, so the default call is
roughly ten times slower, for 30 times the energies. This is above the factor of three. A non-Hermitian cell of two orbitals takes
0.6 s, and 0.8 s before.

Test: `test_default_energies_reach_the_chern_number_in_the_gap`. Users see other numbers from the default call, and
`dOmega_dE`, `dOmega_dE_kmap` move in the seventh digit. The guide section "Berry curvature density in energy" is
rewritten with the numbers of this code. Its figure was not redrawn: the values at zero energy are 1.699 and 2.000, for
1.70 and 1.999 in the old text. An explicit large `dk` gives another number than before. The notebook `03_frequency_resolved_topological_density.ipynb` uses `dk=0.005`: its stored output is 1.9077, 1.9537 and
1.9997, and the code gives now 1.9080, 1.9540 and 2.0000. It was not run again.

### topo-2. has_time_reversal_symmetry does not see a small exchange next to a strong onsite energy
`htk/symmetry.py`. The limit was 1e-10 times the largest element of H. Kane-Mele with Rashba, one sublattice at 1e6: an
exchange of 1e-5 on the other sublattice, or on the same one, counted as symmetric. The same with 1e-8 at an onsite
energy of 1e3.

Repair: the limit is 1e-10 times the largest hopping, plus 1e-13 times the largest element between the same two sites,
plus the error of a mean-field loop as before. A limit for each element alone does not work: a rotation of the spin
leaves rounding of the size of the onsite energy in an element that should be zero. That rounding stays inside the pair
of sites, so the scale is the one of the pair. This is the rule that `symmetrytk/pointgroup.py` uses for the whole
matrix.

After: with an onsite energy of 0, 1e3 and 1e6 the exchange of 1e-5 is seen on either sublattice, and 1e-8 on the other
one. At 1e9 an exchange of 1e-5 on the same site is still not seen, since the last digit of 1e9 is 1e-7. The symmetric
Hamiltonians stay symmetric: three rotations of the spin axis in a row at onsite energies up to 1e9, supercells of 8x8
(256 states) and 6x6 cells, sparse, and Nambu with a phase of the pairing. Test:
`test_a_strong_onsite_energy_does_not_hide_a_small_exchange`.

### topo-3. The anomalous Hall conductivity of a tilted 2D lattice
`topologytk/anomaloushall.py`. The record says that the pairs of bands between two sectors are left out. They are, and
their contribution is zero. Between two sectors the velocity has no part in the plane of the lattice, so for a tilted
lattice v_x and v_y of such a pair are two numbers c_x and c_y times the same velocity across the plane, and the
product c_x c_y |v|^2 has no imaginary part.

There was another defect. For a 2D lattice the current was taken along x and y of space, and not in the plane of the
lattice. So the result was the flat one times the cosine of the tilt: a Haldane layer with
C=1 gave 0.5000 at a tilt of 60 degrees, with a warning to increase `nk`, and 0 at 90 degrees, and a metal at 0.8 gave
0.2279 for 0.4559. "triangle" and the uniform mesh "grid", which has no sectors, gave the same, also for an AA
bilayer (1.0000 for 2.0000), so no pair was missing.

Repair: in 2D the two axes of the current are x and y turned with the plane, by the smallest rotation that takes z to its
normal. Honeycomb Haldane layer, AA bilayer and AB bilayer with an interlayer bias, at Fermi energies 0 and 0.8, tilted
by 60 degrees: all are equal to the flat one to the seven printed digits, with "triangle" and "grid", and in the 2x2
supercell. The sign is the one of a1 x a2 along the normal that points up (to positive y or x for a vertical plane), so
a layer turned by more than 90 degrees changes sign, as a left-handed cell does in the xy plane. The docstring says it. A lattice in the xy
plane is unchanged. 3D is unchanged. Test: `test_a_tilted_layer_has_the_hall_conductivity_of_the_flat_one`.

### topo-4. h.get_chern(mode="Green") returns a number when the gap is closed
`topology.py`, `topologytk/directgap.py`. Neither the mode without an operator nor the one with an operator had a guard.
At `nk=10` and 12: a Haldane model at its transition 0.484 and 0.476, the same weighted with the valley 0.133 and
0.141, Kane-Mele at its transition weighted with sz 0.958 and 0.985, graphene 0 with the valley and with sz.

Repair: `directgap.require_green_gap`, used by `get_chern` with the grid and with "qtci", and by
`topology.precise_chern`, which had no guard in any mode. A gapless total can be right, so the
operator decides, and without one it is the identity. Around a Dirac or a quadratic touching the states rotate at a
rate X that grows as 1/q, and the curvature of the gap that would open there is made of X. The call is refused when
q^2 |X| |O X|/|O| is above 1e-3 close to a touching. Refused: graphene and the AB bilayer with valley and sz, the two
transitions above, and the flat band of the Lieb lattice at zero energy with sz. Not refused: the projector on a Chern
insulator that is decoupled from a gapless layer (0.976 at `nk=10`, unchanged), two bands of opposite spin that cross
along a line, metals, and all the gapped models. In the cases that are not refused the number is the one before.

A touching away from zero energy is not refused. It is inside of a Fermi line, with both bands on the same side of zero, so
it is a metal, also when the line is too small for the 14x14 mesh of the search. The Haldane model at its transition with
`add_onsite(0.05)` gives 0.4990, 0.4986 and 0.4990 at `nk=14`, 20 and 41, and its Hall conductivity is 0.498. Graphene with
0.02 or 0.05 gives 0 with the valley. A flat level at zero energy counts only when it rotates into the other states, so a
site without hoppings does not: Kane-Mele in a 2x2 cell with one site cut off gives 1.02304 with sz at `nk=8`, with that site
at 0 or at 0.7. Graphene next to such a level is still refused, since the bands of graphene touch there.

The guard takes up to 0.1 s for a cell with four orbitals, 0.3 s when two sectors cross along a line and 0.5 s in one metal.
A partial k-mesh and a non-Hermitian Hamiltonian are not checked here, as before.

Test: `test_green_chern_number_of_an_operator_needs_a_gap_where_it_has_weight`.

Left as it is:
- The plaquettes, the default mode, still refuse a metal whose Fermi line is too small for their mesh, when the bands touch
  inside of it. The Haldane model at its transition and graphene, both with `add_onsite(0.05)`, raise in the default mode,
  as before, and the first one gives 0.487 with 0.3.
- With a `dk` given by hand the plaquettes do not tile the zone, so there is no integer sum to keep and nothing to divide.
  It has the guard.
- The Green's function curvature is not divided close to a small gap. Kane-Mele 0.05 with sz gives 1.560 and 2.591 at
  `nk=10` and 12 for 2, and a Haldane model at one percent from its transition 933 at `nk=12`, which holds K. A division
  of the cells around the minima of the gap would repair it. It would also change the section of the guide on the
  valley Chern number, which is about the mesh that resolves the peak, and the reason to use "qtci" there. So it is a
  change of its own.

### topo-5. identify_symmetry_breaking depends on the size of the cell
`meanfield.py`. Three measures were sums over the sites: the size of the difference, its projection on each order, and
what is left without the Fermi level and the hoppings. Honeycomb, tol=1e-3: a ferromagnet of 3e-4 was "No symmetry
breaking" in the primitive cell and "ferroZ" in the 2x2 and 3x3 cells, a Haldane term of 1e-4 was named only in the 3x3
cell, and a second-neighbor hopping of 2e-4 was a mean field of no known order in the 2x2 cell.

Repair: the projections are divided by the number of sites, and the two sizes are the largest one over the sites, as in
`identify_superconductivity`. The label "magnetic" used the projection on a random field, so it changed from call to
call. An antiferromagnet of 2e-3 had it or not. Now it is the exchange field of each site projected on its own
direction, the mean over the sites.

After: the primitive, 2x2 and 3x3 cells give the same names for all the orders and sizes tried. In a cell with one
site nothing changes, apart from "magnetic". In a cell with n sites an order has to be n times larger than before to be
named: on the honeycomb lattice a ferromagnet of 7e-4 was named before and is not now. An order on a few sites of a large
cell can fall below the limit of its name, and then it is called a mean field of no known order. Test:
`test_the_orders_are_the_same_in_a_supercell`.

### topo-6. The default mesh of h.get_chern() in a metal
`topology.py` (`mesh_chern`), `kpointstk/kmesh.py` (`filling_nk`, the same text as in the group of the filling). The default of 10 points per direction gave a number far from the converged one when a band crosses the
Fermi energy. Now `nk=None` is 10 for an insulator, and in a metal without an operator the mesh of a count of electrons:
150 for the honeycomb lattice, 300 for one site per cell, at least 10. The occupied numbers of the first mesh decide.
A sector of an operator, a non-Hermitian Hamiltonian, `kmesh=` and "qtci" keep their mesh.

The reference is the Hall conductivity with the triangles (`nk=100`). Haldane model with t2=0.1, and a ferromagnet with
Rashba 0.3 and exchange 0.3, at a Fermi energy mu:

| model | mu | reference | `nk=10` | default | time |
|---|---|---|---|---|---|
| Haldane | -1.5 | 0.0346 | 0.0105 | 0.0321 | 0.4 s |
| Haldane | -0.8 | 0.4517 | 0.2795 | 0.4339 | 0.4 s |
| Haldane | 0.55 | 0.7868 | 0.5097 | 0.7606 | 0.4 s |
| Haldane | 1.2 | 0.0982 | 0.0499 | 0.0914 | 0.4 s |
| square | -3.9 | 0.2225 | 0.0891 | 0.2202 | 0.5 s |
| square | -3 | 0.0859 | 0.0000 | 0.0822 | 0.6 s |
| square | 0.2 | -0.4683 | -0.2952 | -0.4601 | 1.5 s |
| square | 1.5 | -0.0150 | 0.0000 | -0.0143 | 1.7 s |
| triangular | -1 | -0.0929 | 0.0000 | -0.0873 | 1.2 s |

The error is 1 to 8% in these cells and 10% in the 2x2 cell of the Haldane model at 0.8 (0.407 for 0.452). It
is always too small, and it goes down slowly: at mu=-0.8 the values are 0.401, 0.427, 0.434 and 0.439 for 50, 100, 150
and 200 points. The likely reason is that a plaquette cut by the Fermi line has corners with different numbers of states.
`mode="Green"` on the same mesh is within 1% in all of them (0.4533 at mu=-0.8, 0.0858 at mu=-3), so a metal
could take that curvature by default. This was not done, since it changes the method and not the mesh.

In a supercell the mesh is smaller and the error is larger. The same metal (Haldane, t2=0.1, mu=0.8, reference 0.4523) gives
0.4074 in the 2x2 cell with 38 points, 0.2806 in the 3x3 cell with 16, and 0.1490 in the 5x5 cell with 10, which is the old
default. `mode="Green"` on these meshes gives 0.4489, 0.4542 and 0.4524. The docstring says it.

The time was about 0.01 s before. The insulator is unchanged: 1.0000 in 0.02 s, also in the 2x2 cell, and so is an
explicit `nk`. Test: `test_the_default_mesh_of_a_metal_reaches_its_hall_conductivity`, on the square lattice at -3.9.

There is a second error that no mesh repairs. The curvature has every orbital at the origin of its cell. In a metal with
several sites per cell and a low symmetry the number depends on the cell of each site. A honeycomb lattice with one of the
three bonds 1.4 times stronger, t2=0.1, an imbalance of 0.3 and mu=0.9 has a Hall conductivity of 0.320, and
`get_chern(nk=150)` gives 0.266, or 0.202 when one site is moved by a lattice vector. The Haldane model with its three-fold
symmetry does not have this. The docstring and the reference page say it, and send the reader to
`h.get_anomalous_hall_conductivity()`. A curvature at the positions of the sites would repair it, and this stays open.

### Met on the way
- `chern_density` of a Hamiltonian with gain: some levels are above the real axis, so the path of the energies at
  height delta passes between the poles, and the integral is not the Chern number. The spinless Haldane model with
  t2=0.1 and an onsite energy of +0.1i and -0.1i gives 9.79 with the defaults. The density is the one of the old code
  at the same energies, so this is not new.
- The Kubo conductivities of `conductivity.py` and `conductivitytk/kpmkubo.py` take x and y of space, so for a tilted 2D
  lattice they are not minus the anomalous Hall conductivity over 2 pi any more. Read, not run. The docstring of the
  anomalous Hall conductivity limits the relation to a lattice in the xy plane.
- `bsetk/spinflip.py` (`_spin_axis`) and `chitk/magneticresponse.py` take their tolerance from the largest element of H,
  1e-10 times `htk.symmetry._largest_element`, which is the root of topo-2. Read, not run.
- `g.get_fractional()` refuses a 2D lattice whose vectors are not in the xy plane.
- `examples/2d/chern_density` is listed as `slow` (30 s) in `tests/examples/examples_status.tsv`. It takes 1.0 s now, and
  100 s before, on the same kind of node with four cores.

## Geometries, pairings and model builders

### builders-1. swaveA, swaveB and swavesublattice on a lattice with three sublattices

Wrong: on the kagome lattice `add_pairing(mode="swaveA",delta=0.3)` gave the onsite pairing (0, 0.3, 0),
`mode="swaveB"` gave (0, 0, 0) with no message, and `mode="swavesublattice"` gave (0, 0.3, 0).

Cause: the package labels two sublattices with the sign +1 and -1, and three or four with the index 0,1,2,...
(`g.sublattice_number`). The modes compare the label with +1 and -1.

Repair: the modes go through `check.require_staggering`, the guard for a term that follows the sign, and a
geometry with three or four sublattices is refused. A pairing on one of three sublattices has no letter A or B,
and `delta` given as a function of the position covers it.

Test: the kagome lattice is one more case of `test_sublattice_modes_need_a_sublattice`
(`tests/superconductivity/test_pairing_modes.py`). It fails on the old code.

Siblings with the same root:

- Repaired: `specialgeometry.multilayer` multiplies the labels of a layer by -1 when its atoms are on top of the
  same sublattice. Three kagome layers got the labels 0,1,2,0,-1,-2,0,1,2, and `add_antiferromagnetism` on them
  stopped with "list.index(x): x not in list". The sign is now changed only for two sublattices. Test:
  `test_a_stack_of_kagome_layers_keeps_the_frustrated_order` (`tests/geometry/test_stacked_layers.py`), where two
  uncoupled layers with the 120-degree order have the bands of one layer twice. It fails on the old code.
- Right already: `add_sublattice_imbalance`, `add_antiferromagnetism`, the valley operator, the modified Haldane
  and the anti Kane-Mele couplings.

What users see: a ValueError in place of a pairing on the wrong sites.

### builders-2. The sum of two geometries

The recorded AttributeError no longer appears when one of the two has no sublattice, since commit fd1fe2a9. It was
still there when `has_sublattice` was set to True by hand without labels. The attributes that the sum joins had
other problems:

- The labels of two sublattices (+1,-1) and of three (0,1,2) were joined in one list. A honeycomb and a kagome
  lattice gave (1,-1,0,1,2) with `sublattice_number=3`, where the label 1 has two meanings.
- When the sum had no sublattice, the labels of the first geometry stayed, 2 labels for 3 sites.
- The lattice vectors were those of the first geometry, also when the second had others. The honeycomb plus the
  kagome lattice put the kagome sites in the cell of the honeycomb lattice, which is not a kagome lattice.
- `primal_geometry` of the first geometry stayed, although the sum is not a supercell of it (item 4).

Repair: `geometrytk/sublattice.join_sublattices` joins the labels when every site has one and the numbers of
sublattices agree, and otherwise the sum has no sublattice and no labels. The twisted multilayer of different
layers uses it too. The sum of geometries with different lattices is refused. The same lattice in another
choice of the unit cell is accepted: the honeycomb lattice plus a second layer with a1 and a2 exchanged, with a1 -> -a1 or with
a2 -> a1+a2 has the bands +-1.94803 twice at k=(0.13,0.21), as with equal vectors. The honeycomb lattice plus the triangular one, the
kagome one, its own 2x2 supercell or itself rotated by 30 degrees is refused. Two flakes are added as before.

`test_the_sublattice_sign_of_a_union` (`tests/hopping/test_kane_mele_paths.py`) added a honeycomb and a kagome
lattice with different cells. It takes two flakes now, checks that two honeycomb flakes have the sublattice
operator (1,-1,1,-1), and that a honeycomb and a kagome flake have none. It fails on the old code, where that operator was
(1,-1,0,1,2). There is no new test.

What users see: a ValueError for two different lattices, and no sublattice in a union of a lattice with two
sublattices and one with three.

### builders-3. HT.write_heff() before an effective Hamiltonian is computed

It ended in "'NoneType' object has no attribute 'shape'". It is a ValueError now that names the call that computes
it, `heterostructures.effective_central_hamiltonian(HT,energy=0.)`, for a junction built with `central=`. After that call the file is written (checked for a
block-diagonal central part of three cells). No test, since it is an error message.

### builders-4. KondoLatticeHamiltonian(hc.get_supercell(M)) with a matrix M

Wrong: NotImplementedError "adding two geometries that both keep a primal geometry is not implemented", for every
matrix M, while an integer worked. The Anderson lattice uses the same builder and stopped in the same way.

Cause: the lattice is built with the sum of the geometry of the conduction electrons and a copy of it for the
moments. A matrix supercell stores its primitive cell in `primal_geometry`, and the sum refused two of them.

Repair: the sum forgets the primitive cell, as it already forgot the record of the supercell. Unfolding needs
`g0=` then, and says so without it. With `g0=` the unfolding weights are 0, 1 and 2, as they have to be (the
f levels are degenerate).

Numbers, square lattice with Rashba 0.2, M=[[1,1],[-1,1]], J=(3,0.6,0.4,0.3) on the first shells, nk=8, energy
per unit cell:

    KondoLatticeHamiltonian(hc).get_supercell(M)   -2.1197914782471017
    KondoLatticeHamiltonian(hc.get_supercell(M))   -2.1197914782471017
    unit cell, nk=8                                -2.1197901837

The last one is another k-mesh. The Anderson lattice gives -1.76643547076762 both ways.

Test: `test_the_supercell_of_the_conduction_electrons` (`tests/kondolattice/test_supercell_of_the_lattice.py`), the
energy and the hybridizations of the converged loop with a coupling between different sites. It fails on the old
code.

### builders-5. A strained lattice, where only some of the bonds have length 1

Wrong: `g.add_strain(s)` on the honeycomb lattice leaves one of the three bonds at length 1. The first neighbors
of the package are 0.99<d^2<1.01, so from s=0.006 on two of the three bonds are left out, with no message. With
the hopping given on all the bonds:

    s        gap of add_haldane(0.05), right is 9 t2 = 0.45    norm of the Rashba term at one k, c=0.3
    0        0.45000                                           0.8882
    0.004    0.44999                                           0.8865
    0.006    0.00000                                           0.6000
    0.03     0.00000                                           0.6001

Cause: `check.require_bonds` was satisfied with one bond of length 1 in the whole geometry.

Repair: for the first neighbors `require_bonds` also calls the new `check.require_every_bond`. It refuses a geometry
where one site has a neighbor at distance 1 and another one between 0.8 and 1.2 that is out of the window. This
covers the Rashba, Haldane, modified Haldane, Kane-Mele and anti Kane-Mele couplings, every pairing on the first
neighbors, the valley operator and the valley exchange. A pairing with nn>1 or with `dist2` keeps its own shell.

Why a refusal and not a wider window: the window is written in more than ten places of the package, among them the
default hopping, and the Haldane coupling also depends on the product of two bonds. A wider window would change the
model of every strained lattice. The maintainer chose the refusal, also for the default hopping (see "Met on the way").

Geometries with several bond lengths on purpose, all of them pass:

- Every built-in lattice has its second neighbors at sqrt(2) or farther, the buckled honeycomb at 1.633.
- Two layers with different bonds, `specialgeometry.mismatched_lattice` with 1 and 1.25, since only the bonds of
  the same site are compared.
- Bilayers and twisted bilayers with the layers at 0.6, 0.9, 1.0, 1.1 and 3, since below three dimensions the sites at a height that
  differs by 0.5 or more are not compared.
- Layered 3D crystals, since in three dimensions the vertical pairs out of the window are not compared. Square planes at
  the distances 0.7 to 1.4 with a Rashba coupling have the energies 1.42818 and 2.88288 at
  one k as before, and an AA stack of honeycomb planes with add_haldane(0.1) and a vertical hopping 0.1 the gap 0.5.
- Relaxed twisted bilayers. The bonds are between 0.9974 and 1.0026 with 5044 sites (m0=20), inside of the window.

The check takes 0.12 s with 45,000 sites and 0.3 ms with 2.

Test: `tests/hopping/test_bonds_of_a_strained_lattice.py`, the gap 9 t2 with a strain of 0.3 percent, the refusal with
3 percent, and the gap of a twisted bilayer with the layers at 0.9 and 1.1. It fails on the old code.

What users see: a ValueError on such a lattice. `h.add_strain`, which changes the hoppings and leaves the sites, is
the way to a strained Hamiltonian with these terms.
The reference page of the Hamiltonian says it for `h.add_rashba`,
`h.add_haldane` and the pairings.

A 3D lattice stretched by 3 percent along x (diamond, cubic, pyrochlore, hyperhoneycomb) is refused.

What stays open: a cubic or a diamond lattice stretched along z only, made by hand, is not found, because its vertical bonds
are not compared. Planes of a 3D crystal closer than 0.663 are refused although the term was right before, since the
diagonal between two planes, sqrt(1+c^2), is then below 1.2 and is taken for a first neighbor. A
bilayer with its two flat layers closer than 0.5 is refused, although each layer has all its bonds. A site whose bonds are all out of the window, next to sites whose bonds are all inside, is not
found, since only the bonds of one site are compared. It is what lets two layers with different bonds pass.

The record is wrong in one point. The current operator is dH/dk of the hoppings that the Hamiltonian has, and takes
no bonds of length 1. The Kekule terms do, see below.

### builders-6. The flower island of a buckled honeycomb lattice

Wrong: `islands.get_geometry(shape="flower",geo=g,nedges=6,r=8,clean=False)` had 91 and 84 sites in the two
sublattices for the buckled lattice, and 82 and 84 with the default `clean=True`. The flat one has 84 and 84 in both. The hexagonal island had the same
defect, 27 and 25 sites with n=3 and 75 and 73 with n=5.

Cause: the island is cut again around the point where the lattice has the rotation of the shape. The search took
rotations in the plane only. The buckled lattice has the sixfold rotation around a hexagon together with z -> -z,
since its two sublattices are at different heights, so the search found only the threefold one, which a site has too.

Repair: `islands.rotation_centers` tries each order alone and then together with z -> -z.

Numbers for the buckled lattice, sublattice A and B: the flower with r=4 goes from 19+21 to 21+21, with r=8 from 82+84 to
84+84 with both values of `clean`, the hexagon with n=3 from 27+25 to 27+27. The reference is the flat island. Seen from above the buckled bond is
sqrt(8)/3, so the same shape in units of that length has to keep the same sites. The flower with r=8 has 168 sites in both
cases, with positions equal to 1e-6 after the scaling. The old code gave 145.

The flat lattices (honeycomb, triangular, square, Lieb, kagome) give the same islands as before. AB and ABC stacks
move, since they have the sixfold rotation only with z -> -z as well: the flower with r=8 of an AB bilayer had 144 and 157
sites in its two layers and has 157 and 157. The one with r=4 had 48 and 13 and has 13 and 13, so 26 sites in place of
61: the sixfold axis goes through the two sites on top of each other, and around a site that shape keeps 13 sites after
the cleaning. AA and ABA do not move. The islands of every buckled lattice and of every AB or ABC
stack, also of triangular and kagome layers, change for `nedges` 2, 4, 6 and 12: with 2 and 4 they move to a point where the
lattice has the twofold rotation with z -> -z. With `nedges=3` the flat island has 73 and 75 sites itself, so there the two
sublattices do not have to agree.

Test: `test_a_buckled_flower_is_the_flat_one` (`tests/island/test_island_rotation.py`). It fails on the old code.

### builders-7. Sublattice operators, the charge density wave and the Kekule terms

The same two causes were in other places. On the kagome lattice `h.get_operator("sublatticeA")` had the diagonal 0.5, 1, 1.5
and "sublatticeB" 0.5, 0, -0.5, which are no projectors, and `h.extract("CDW")` dropped one sublattice and counted another one twice. These,
and the sublattice lowering operator, are refused for three sublattices now. `h.add_kekule` and `h.add_chiral_kekule` refuse a strained
lattice where only some bonds have length one. Labels with a negative one are signs written by hand, and
they are accepted, as [-1,1,0] on the kagome lattice. The guess mf="CDW" keeps the labels 0, 1, 2, since it is only a start of the loop.

### Met on the way

- The default hopping of a strained lattice depends on the storage. For the honeycomb lattice with `g.add_strain(0.03)`
  the bands at Gamma are -1 and 1 with `g.get_hamiltonian()`, which takes 0.99<d^2<1.01, and -3 and 3 with
  `g.get_hamiltonian(is_multicell=True)`, which takes 0.9<d^2<1.1. The first one is a set of dimers. At a strain of
  0.01 it is the same. From 0.05 on the second one loses bonds too, and at 0.2 the first one has no bond at all.
  Repaired after the sweep: the maintainer chose on 31 December 2026 that it raises. `get_hamiltonian` calls
  `require_every_bond` with the window of the storage that it builds, so 0.03 with `is_multicell=True`, where the three
  bonds are kept, still works. A site whose bonds have several lengths, none of them in the window, is refused too. The
  guard looks at distances from 0.8 to 1.2, so a strain above about 0.2 is not seen (0.3 still gives zero hopping, or
  one bond). The sites at random positions of `geometry.amorphous_lattice()` are refused as well: the default hopping
  joined only 0.04 bonds per site there, and the model of these lattices has its own hopping function.
- `test_nambu_wannier_functions_do_not_depend_on_the_starting_pair` (`tests/wannier/test_get_wannier_hamiltonian.py`)
  fails on one machine and not because of these repairs: the code before gives the same total spreads there, 2.2420
  for the default start and 0.9783 for the other pair, so the default start stops at a stationary point with a larger
  spread than the one that the other pair of orbitals reaches.

## Wannier functions and the KPM loop

### rounding-1. The KPM loop test with a narrow kernel starts from a charge density wave

`tests/scf/test_densitydensity_kpm.py::test_kpm_loop_holds_the_charge_with_a_narrow_kernel` (6-site ring,
V1=0.5, 2.5 electrons, `npol=800`, `mix=0.5`, `tol=1e-5`) started from a zero mean field. It converged in 34
iterations on one machine and raised `MeanFieldConvergenceError` on another one. With every hopping multiplied by
1+1e-15*(small integer), one of 11 cases raises on a single machine too (error 1.13e-5 after 300 iterations).

Cause. There is no cycle and the loop is right. The uniform state is a stationary point with energy -3.234375, and it is
unstable towards a charge density wave of period three, which splits the twofold level at the Fermi energy. From a zero
field the error first falls to 1e-5 to 1e-4, and then the rounding grows into a wave with an arbitrary phase. The phase costs almost
no energy: with the maximum on a site the energy is -3.25109646, with the minimum on a site -3.25108265. So a phase between the
two relaxes by about 1e-3 per iteration, and its error stays just above or just below `tol`. The converged cases ended in
six different phases with energies from -3.2510824 to -3.2510963. The exact loop from a zero field stays on
the uniform state.

Repair, in the test only. The loop starts from a wave of 0.1 with its maximum on a site. The tolerances are the same. It
converges in 17 iterations for 12 of 12 perturbations, always to -3.25109646, and the test now also compares this
with the energy of the exact loop (the two agree within 1e-8). The defect that the test guards is still caught: with a loop that only follows
the Fermi level of the previous Hamiltonian, the new start gives 6*0.49999=2.99994 electrons and does not converge.

What stays open. A KPM loop from a uniform guess ends in a wave whose phase the rounding picks. This is the
convention of the loops, a loop returns the stationary point that its guess leads to, and the way out is a guess
that has the order.

### rounding-2. The Wannier functions stopped at a saddle point, or where the rounding led them

Wrong behaviour. `get_wannier_hamiltonian(bands=[1,2], nk=8)` of a square superconductor (Rashba 0.3, exchange
(0.1,0.05,0.3), onsite 3, s-wave pairing 0.3) gives a total spread of 0.97822. With every matrix of the Hamiltonian
multiplied by 1+1e-15*(small integer) the same call gives 0.97822, 0.97842, 0.97856, 1.384, 1.904 or 2.242.
A model where the rounding decides nothing can be wrong too: the triangular superconductor with onsite 4 always
gives 0.55809, and a start from the same two orbitals rotated among themselves gives 0.54991. The same happens in
the normal state: four bands of a spinful kagome lattice (Rashba 0.3, exchange (0.1,0,0.3), onsite 3 on one site, `nk=6`)
give 0.75468 instead of 0.74589, and two bands of a spinful honeycomb lattice with an exchange field gave 15 different spreads
between 0.52868 and 0.52951 for 31 perturbations, where the minimum is 0.52846.

Cause. There are two, and they add up.
1. The trial functions are orbitals, and they have a symmetry that the minimum does not have. The two partners of an
   electron-hole pair have the same centre, for example. The gradient keeps this symmetry, so the minimization goes to a
   saddle point. It stays there (triangular), or the rounding grows along the unstable direction and leaves it.
2. The conjugate gradient of the engine can go up. On the square lattice the smallest overlap <w(k)|w(k+b)> of the start is
   0.02, its phase jumps, and the spread goes 1.47, 1.76, 1.35 and up to 10 on the way. So a difference in the last digit
   ends in another minimum.

Repair, in `wannierize.py`, for superconductors and for the normal state (`_localized_start`). The minimization starts from
the trial vectors and from four mixtures of them with random vectors of fixed seeds, which keep the electron-hole
pairs. Each start is minimized with the L-BFGS method of `symmetricgauge.minimize`, whose line search never increases the
spread. A superconductor goes on from the closest electron-hole covariant gauge with the steps that keep it.

This route alone is not always the lowest. The line search can stop at a phase jump that the engine passes over, and the
engine can end above the start that it receives. In 350 random models with small meshes and small gaps it ended above the old call in 29. So the
candidates are the old call (from the trial vectors, with its projected gradient for a superconductor), the engine from the
best start, and this start itself. Only covariant ones count for a superconductor. The smallest spread is kept, and among equal ones the first, so
that a full manifold keeps the orbitals. The functions of the starts are put in the order of the trial vectors.
The numbers of iterations and the tolerances are read as the engine reads them (strings are cast, and `conv_window` below 1 is 5, also for
`symmetric_functions=True`). `wannier_run_result` is the same object as before. The bundled engine is not touched.
Disentanglement, `slwf_num`, `num_iter=0`, `symmetric_functions=True` and trial vectors without their electron-hole partners go the same way as before.

Numbers, for 31 calls each (the model and 30 perturbations of 1e-15). "Range" is the difference between the largest and the
smallest spread. The column "after" is from the five starts alone, without the old call among the candidates, and its seconds too.

| model | bands, nk | before | range | s | after | range | s |
|---|---|---|---|---|---|---|---|
| square superconductor, default start | [1,2], 8 | 0.97822 to 2.24205 | 1.3 | 1.1 | 0.97822 | 1e-12 | 0.7 |
| the same, start from orbitals 0 and 3 | [1,2], 8 | 0.97822 to 1.91417 | 0.94 | 2.8 | 0.97822 | 1e-9 | 0.6 |
| triangular superconductor, default start | [1,2], 8 | 0.55809 | 1e-11 | 0.25 | 0.54991 | 1e-13 | 0.26 |
| the same, start from orbitals 0 and 3 (4 calls before) | [1,2], 8 | 0.55021 to 0.55804 | 8e-3 | 9 | 0.54991 | 2e-13 | 0.7 |
| four-site chain superconductor (4 calls before) | [6,9], 12 | 24.79236 | 5e-10 | 0.3 | 24.78368 | 6e-7 | 0.4 |
| kagome, normal state | [0,3], 6 | 0.75467 to 0.75468 | 1e-5 | 1.1 | 0.74589 | 6e-12 | 0.5 |
| honeycomb with exchange, normal state | [0,1], 8 | 0.52868 to 0.52951 | 8e-4 | 1.6 | 0.52846 | 9e-12 | 0.3 |

The reference is the lowest spread of 16 random starts, minimized alone. It is reached in every row where it was
computed (square, triangular, kagome). The largest violation of the electron-hole symmetry of the hoppings is
6e-14 after, and 6e-13 before. For the examples of `examples/wannier` the spread stays the same or goes down (12.847 to 12.637 for the ribbon,
0.6489 to 0.6454 for the Rashba chain, 2.7935 to 2.7910 for the superconducting chain). 

Random models with default arguments against the old call, counted from 1e-3 of the spread:

| models | calls | higher | lower | equal | seconds before, after |
|---|---|---|---|---|---|
| superconductors (chain, honeycomb, square, triangular) | 200 | 0 | 105 | 95 | 79, 258 |
| normal state (Lieb, kagome, honeycomb, chain, square, triangular) | 150 | 0 | 59 | 91 | 64, 171 |

Cost. The old call is one of the candidates, so a call costs always more than before, about 3 times in the sum over these models (the
times are from a shared machine, the two columns at different load). The median ratio is 3.9 for the superconductors and 2.3 for the normal state. In small models where the old call
stopped after a few iterations it goes up to 20, about 1 s instead of 0.06 s. This is above the limit of about 3, and the docstring of
`get_wannier_hamiltonian` states it.

Tests. `test_nambu_wannier_functions_do_not_depend_on_the_starting_pair` has now the square and the triangular lattice, and
the rotated pair as a third start. `test_default_start_does_not_stop_at_a_saddle_point` is the kagome case. The
triangular and the kagome case fail on the old code without any dependence on the rounding.
`test_spread_is_not_above_the_one_from_the_trial_vectors_alone` is a triangular superconductor where the five starts stop at a phase jump.
`test_trivial_pair_obeys_the_group_at_the_spread_of_the_free_minimum` said that the most localized pair of the trivial
Kane-Mele model is symmetric, and this is not true: the free minimum is 0.84421, and the symmetric functions, 0.84483, are a
stationary point of the free spread. The test now checks this, under the name
`..._at_a_stationary_point_of_the_free_spread`.

What users will see. Default spreads go down where the old call stopped at a saddle point or before its convergence, by 0.02 % to 2 % in the
models that we ran. The functions of a spin pair can then have slightly different centres. If they should have the symmetry, there is
`symmetric_functions=True`. The energies at the mesh points do not change. A smaller spread does not always
give better energies between the mesh points: 6.1e-3 instead of 3.2e-3 in the four-site chain.

Notebook. `jupyter-notebooks/functionalities/wannierization/04_dimensionality_and_bdg.ipynb` was executed again, and its outputs and
last text are updated. The spreads of the superconducting chain with 24, 48, 96 and 192 k-points go from 2.793, 4.311, 5.962 and 6.951
to 2.791, 4.309, 5.960 and 6.947. The densest mesh converges now, so the warning about the convergence and the sentence about
it are gone. The two figures look the same, and the saved ones are kept.

What stays open.
- In the hardest models (almost no gap and a coarse mesh) the rounding still decides, since the old call is there the lowest candidate
  and it is sensitive to it. A square superconductor on a 5x5 mesh gives 0.838 to 1.185 for six perturbations. No start, and no candidate
  that we have, reaches its lowest value each time.
- Five starts are not a proof of the global minimum. For the square lattice 10 of 16 random starts reach the lowest spread from
  the default pair, and 6 of 16 from the other one.
- The tests of the two repairs pass on a workstation. On the kind of cluster node where the old ones failed they pass with the
  five starts alone, and the last version, with the old call among the candidates, did not run there.
- The disentanglement still starts from one set of trial vectors with the conjugate gradient. It was not studied.

## Functions that nothing had called, first half

### gauge-1. A gauge transformation changes the sign of the pairing

`gauge.hamiltonian_gauge_transformation(h,phis)` built the phases of the holes with the map of a Hamiltonian, which gives minus the phase factor.
For a chain with an s-wave pairing of 0.4, all phases zero returned -0.4, and the phase 1/8 returned -0.4i instead of 0.4i. Without pairing it
was right. The generator, the phases themselves, goes through that map now, so a hole has the opposite phase of its electron and the pairing
turns with exp(4 pi i phi).

Test: `tests/superconductivity/test_gauge_transformation.py`.

### exchange-spinless-1. The exchange mean field of a spinless Hamiltonian is None

`h.get_szsz_mean_field_hamiltonian()`, the `sxsx`, `sysy`, `exchange` and `combined` ones, and `meanfield.VJinteraction`, returned None or
NotImplemented for a spinless Hamiltonian, with no message, so the next line failed on a None. They raise the `ValueError` of
`check.require_spin` now. No test, since it is a refusal and gives no number.

### replace-center-1. A junction with a replaced center

`ht.replace_center(ht2)` copied the matrices of the central part and not their form, one matrix or a list of blocks. With one central cell
replaced by two, `ht.didv()` ended in a matmul error. For a two-dimensional junction, which builds its slices from the central Hamiltonians,
the method raised an AttributeError. Both give the conductance of the junction built with the new center now. Two junctions whose
couplings have different shapes are refused, and so are two-dimensional ones whose leads have cells of another size. The
coupling between the central cells, `coupling=`, comes with the new center in both dimensions.

Test: `tests/transport/test_replace_center.py`, a chain and a square lattice against the junction built directly.

### write-hopping-1. The spin imbalance of the hopping is written without its sign

`h.write_hopping(spin_imbalance=True)` says that it writes |t_up|-|t_dn|, and with the default mode it wrote the absolute value. For
t_up=0.8 and t_dn=1.2 the file had 0.4 and has -0.4 now.

Test: `test_the_imbalance_has_the_sign_of_the_larger_spin` in `tests/hopping/test_written_hopping_spin_axis.py`.

### operator-sum-1. A sparse operator plus a dense one gives a row and not a state

`(h.get_operator("sz") + h.get_operator(m))(w)`, with m a dense matrix, had shape (1,n), since scipy gives an `np.matrix` for the sum, so
`op.inv()` of the result failed. The sum is an array now, and an operator built from an `np.matrix` too.

Test: `test_a_sparse_operator_plus_a_dense_one_acts_on_a_state` in `tests/operators/test_operator_columns.py`.

### alloy-1. The minimization of an alloy with one species never ends

`Alloy(g).minimize_energy()` before `set_species` looked for two sites with different species for ever, since a new alloy has a single one. It
raises a `ValueError`. The mode `"brute"` stopped when a pass changed the energy by less than 0.01, whatever the unit of energy, and stops now
when a pass does not lower it, relative to the energy. In the cases tried (25 and 100 sites, couplings of 1 and of 1e-4) the old
threshold gave the same energies. `dict2array(d)` without the number of species counted one too few.

### dos3d-1. The DOS of a 3d crystal from 20 random momenta

`dos.dos3d(h)` took 20 random k-points in all with a broadening of 0.1 t. On the cubic lattice the error was 0.27 to 0.30, where the largest DOS is
0.142 (tetrahedra, `nk=30`). It is the DOS of `h.get_dos()` now, with an error of 0.0006, and its default window holds the whole spectrum, from
-6.5 to 6.5 and not from -5.5 to 3.9. `nk` was the total number of k-points and is the number of points per direction now, as in `h.get_dos()`, so `nk=1000` asks for 1e9 points. Nothing in the package calls it. A
call takes about 3 s. No new test, since `h.get_dos()` has its own.

### Small ones

- `extract.spin_channel(m,spin_row=,spin_column=)` returned a matrix of twice the size of the block, half of it zeros, with the two spins
  exchanged. It gives the block now.
- `h.load("file.pkl")` did not take the name of the file, as `h.read("file.pkl")` does.
- `g.write_function(f)` failed for a function that returns a number.
- `ht.read_green()` failed for a lead with one orbital, and `green.read_sparse` for a matrix with one element, both from a table with one row.
- `geometry.remove_duplicated(g)` removed the sites and kept their names and sublattice, so 2 sites had 3 names.
- `replicas.replicate_site` and `replicas.get_distance2closest` failed for a finite geometry.
- `indexing.bulk(g)` returned None for a two- or three-dimensional crystal, and raises `NotImplementedError` now.
- `classicalspin.regroup(pairs,js)` added into the array js of the caller. `sm.regroup()` was right.

### Removed

- `h.enforce_eh()` and `algebra.angle`: they raised NotImplementedError on every call, and nothing called them.

`g.get_lattice_name()` stays as it was. It names every orthogonal cell "square", a rectangular one too.

### Called

A trace of the scripts shows that 171 of the 184 names of the list were entered at least once, directly or through the function that uses them.
Most were compared with a sum by hand, an analytic limit or a sibling route. These ran without a reference, or with a weak one: `print_hamiltonian`
and `print_hopping`, `get_ncells`, `get_orders`, `get_qmd_conventions`, `nsolved`, `periodic_zrotation`, the `bulk` functions of `indexing.py`,
`filesystem.py` and `get_ipr`. No separate count of the compared ones was kept.

Two of them converge slowly and are right. `spin_response_chern` for the lower magnon band of a honeycomb ferromagnet (U=8, Kane-Mele 0.15) gives
1.16 with `nq=6`, 0.987 with 10 and 1.0005 with 14, for a Chern number of 1. The state count of the solver `dacp` is a stochastic trace: 64.1 +- 0.8 over 20
seeds, for 64 states.

Not entered: `run_dmrg`, `build_mpo` and `_Sites.length`, `si` and
`dim` of `bsetk/qtt.py` and `exact_pair_moments` (there are tests that name them), `_Dense.bounds`, the two removed ones that raise
(`enforce_eh`, `angle`) and `get_lattice_name`, which were read only, and `full_inverse`, `writefile` and `write_heff`, looked at with other functions.

### Met on the way

- `green.write_sparse`, the writer of `ht.write_heff()`, writes 8 decimals whatever the unit of energy, so with hoppings of 1e-6 only two digits stay.
- `alloytk.single_update`: the temperature `T=1e-7` of the alloy minimization is a number and not in units of the couplings.

## Functions that nothing had called, second half

### deadb-1. A cluster calculation with `batch_size` loses the last inputs

`parallelslurm.pcall(f, xs, batch_size=b)` closed a batch when the index of the input was a multiple of b, so the first batch had
one input, and the inputs after the last multiple were in no batch. With 9 inputs and `batch_size=3` it returned 7 values, with no
message. Each batch now has b inputs and the last one what is left. A job that fails gives `error` for all its inputs, where it
ended in "NoneType object is not iterable".

Test: `tests/parallel/test_batched_jobs.py`.

### deadb-2. `parallelslurm.pcall` of a function of a module of the user returns None for every input

The jobs run in the folder `.parallel` and searched only the path of pyqula, so a function that the user imports from a file next
to the script could not be loaded, and the output was `[None, None, None]`. A function defined in the script itself worked. The jobs
now search the same folders as the process that starts them. `pcall(mymodule.square, [1,2,3])` gives `[1, 4, 9]`.

### deadb-3. `optimize_energy_multistart()` does not keep the lowest energy it finds

The lattice gas and the Ising model compared the last configuration of each run, which at a fixed temperature is a thermal one. For a
ferromagnetic ring of 16 spins at `temp=4`, ten runs of 3000 moves gave -24, where the ground state has -32 and the runs visit it. For
the lattice gas on 4x4 sites with a repulsion of 1 at `temp=2` it gave 6, where the checkerboard has 0. Each run now gives the
lowest energy it visits, as `anneal()` does.

Test: `test_multistart_of_hot_runs_finds_the_ground_state` in `tests/latticeising/test_latticeising.py`.

### deadb-4. The Fibonacci potential depends on the length of the chain

`potentials.fibonacci(n)` joined the two previous words in the reversed order, so the start of the sequence changed with n: the first
five numbers were 0,1,0,0,1 for n=8, and 0,0,1,0,1 for n=5, 13 and 20. Two pieces taken with `n0` did not belong to the
same sequence. It gives now the numbers of the infinite sequence 0,1,0,0,1,0,1,0, which is its own inflation.

Test: `tests/hopping/test_fibonacci_potential.py`.

### deadb-5. The hopping between the two sublattices alone

`operators.get_sigma_minus(h)` kept each bond between cells in one direction and took its adjoint for the other, so at Gamma of the
honeycomb lattice it gave 2 from A to B and 1 from B to A, instead of 3 and 0. The two directions are kept apart now, and with its
adjoint it is H(k).

Test: `tests/operators/test_sublattice_lowering.py`.

### deadb-6. Smaller ones, without a test

- `spectrum.lowest_energies(h,k=k)` with the default n=4 ended in a ValueError when H(k) has fewer than 8 states. It gives all the
  energies when there are fewer than n.
- `sculpt.retain_unit_cell(r,a1,a2,a3,dim=2)` ignored `dim` and removed the sites at another height.
- `ribbonizate.reflect(g)` moved the y of the geometry it was given and not its r, and left the sublattice with the number of sites
  before the reflection. It returns a new geometry with the sublattice and the names of the sites. The helper `remove_repeated`, which
  compared with the wrong site (positions 0,0,2,2 gave three sites), is not needed any more.
- `integration.simpson(f,xlim=[1.,0.])` gave the integral from 0 to 1 without the change of sign. Its only caller integrates from 0 to 1.
- `neighbor.neighbor_cells` said that the cells are ordered by distance and they are not. The docstring says the order it has.
- `specialhamiltonian.chain_1OTI` was described as a second-order insulator in the square lattice. It is the dimerized chain.

### deadb-7. Removed, nothing calls them

- Raised on every call: `superconductivity.enforce_multihopping_eh_symmetry`, `kdos.write_surface_3d` (`write_surface` says itself that it
  takes 1d and 2d), `phasediagram.boundary2d`, `klist.path_GKMKG`, `ldos.ldos_potential`, `ldos.ldos_defect`, `sctk.dvector.dvector2deltas_old`,
  `sctk.extract.extract_custom_pairing`, `multicell.clean`, `topologytk.occstates.positive_wf`.
- Returned nothing: `symmetry.retain_generators`.
- Gave a wrong result, without a docstring that says more and with another function that does it: `superconductivity.superconductivity_type`
  (it printed "Even pairing" for a p-wave pairing with the d-vector along x, `identify_superconductivity` names it),
  `kpm.python_kpm_moments_clear` (a copy of `python_kpm_moments`, right for a vector given as an `np.matrix`, and wrong for an
  array, mu_1 = 0.010 instead of 0.306), and `ribbonizate.remove_repeated` (`geometry.remove_duplicated_positions`).

`specialhopping.real_graphene` stays. Its second-neighbor hopping is 0.69 t, where graphene has about 0.1 t, and
`multilayer_graphene(real=True)` is the function to use.

`superconductivity_type`, `python_kpm_moments_clear`, `retain_generators` and `remove_repeated` did not raise. They
are removed because of a wrong or empty result, and an outside script that calls one of them now gets an AttributeError.

`write_surface` of a 3d Hamiltonian raised NotImplementedError before and raises it now.

After `parallelslurm.pcall` the process has again its own reaction to an interruption. Before, a later Ctrl-C of an interactive
session printed "Local jobs killed" and ended the session.

What users will see: `parallelslurm.pcall` with `batch_size` returns a list of another length than before (the full one), the
Fibonacci potential changes for the lengths where the word was reversed, and the multistart energies are lower or equal. No default
value of a keyword moves.

### Checked and right

`topology.write_spin_berry` and `operator_berry` with S_z, for the honeycomb lattice with spin-orbit coupling 0.1: 79.866 at
k=(0.3,0.4), the same in size as the sum over the two pairs of bands with the sites at their positions. With each orbital at
the origin of its cell the sum is 91.52, and the docstring says which of the two it is.

### Met on the way

- `interpolatetk.atomicinterpolation.compute_interpolation` with a single center makes a grid whose points are all the same, since the
  margin is a tenth of the distance between the centers. Not repaired.
- `klist.tr_path` returns None, and with `write=False` it does nothing. It only writes a file.
- The Slurm backend of `parallelslurm` was not run. Its list of excluded nodes belongs to one cluster, so on another one the
  submission can be refused.

### Not checked

- The magnon Chern number and the magnon thermal Hall conductivity of a spinon mean field were called on a ferromagnet of one
  site on the square lattice, where they refuse because two magnon bands touch, so no number was compared. The magnon energy of the
  same state is right, 1.79098 at q=0.1, which is the field gap 1.6 plus 1-cos(0.2 pi).
- `get_goldstone_residual` gave 0.444 on that state. The state has an exchange field of 0.8, which opens the magnon gap, so this
  number says nothing on the Goldstone theorem.
- A run that asked for the same quantities with their default meshes, on a cell of 2x2 sites with `nk=6`, was stopped for memory. Which
  of the calls takes the memory is not known.
- The multistart, the batches, and the functions above were compared with a reference on small systems only.
