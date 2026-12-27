# The nineteenth sweep: the open points of the eighteenth, and three new searches, 26 to 27 December 2026

This sweep ran in the night of 26 to 27 December 2026. It started from the list "What stays open" of
`bug_audit_18.md`. Three groups took the points of that list: mean field and embedding, band touchings, and
transport and optics. At the same time three searches read areas that were not on the list: topology and model
builders, the responses, and the order of operations. The last search asked which operations should commute, for
example a supercell and an added term, or two choices of the lattice vectors. A group on folded optics and
broadenings started from what the first groups had met.

So there are seven groups: mean field and embedding, band touchings, transport and optics, topology, responses,
folded optics and broadenings, and order of operations. Each wrong number was first reproduced against a route
that does not share the code: an analytic limit, a sum rule, a supercell, a finite difference or a sum written
by hand. Each repair was then read by an agent that did not write it, with scripts of its own. The reader found
something to correct in every group. The corrections were read again in six of the seven groups. Where the
numbers of the author and of the reader differ, this record gives the one of the reader and says so.

There are 64 findings, and each one has an entry below. The count is one entry per defect, with its siblings in
other files inside the same entry. An error that only existed in a first version of a repair is not counted. 18
findings come from the list of `bug_audit_18.md`, 15 from the three searches, and 31 were met on the way by the
authors and by the readers. By group they are 10, 13, 9, 13, 6, 7 and 6, in the order given above. 63 are
repaired, and one is repaired in part (`mf-3`).

The runs were small and on a machine that was loaded with other jobs. So a time below is only an indication, and
the number of diagonalizations is what can be compared.

## What users will see

Spectra and density of states:
- The default broadening of the DOS, the LDOS, the k-resolved DOS, the Fermi surface and the spin splitting is
  in units of the largest hopping t. It is 5t/`nk` for a DOS on a mesh, 0.001 t for the LDOS in 0D and 1D, and
  0.01 t for most of the others. For a hopping of one the numbers are the ones of before.
- The same holds for an Embedding (0.01 t), the quasiparticle interference (0.1 t, and 0.05 t for the map of an
  impurity), the ultracell, `green_operator` and the five response functions of a Kondo lattice (0.01 to 0.05
  t).
- `dos.bulkandsurface` and `embedding.bulk_and_surface` in 2D take a mesh that resolves the broadening, 0.05 t.
  The error goes from 0.20 of the largest value to about 1e-3.
- `integration="triangle"` and `"qtci"` in a supercell. At E=0 the cubic lattice in a 2x2x2 cell gave 0.003 per
  site, and now it gives 0.1430 for 0.1427 in the primitive cell. The default Green's function in 3D has the
  same repair.
- The window of the KPM is 10 t, and more when the spectrum can be larger. Before it was the absolute number 10.

Optics and transport:
- The Drude peak in 2D. The default mesh is `nk=58` (before 34) and the weight is a sum over the occupied
  states. The error goes from 4 to 13 percent to 2 percent or less.
- The optical conductivity and the second harmonic of a supercell with `"triangle"` and `"qtci"`. The 2x2
  honeycomb cell gave 0.4438 at `nk=16`, and now 0.33668, as the primitive cell.
- The default broadening of a junction is 1e-4 of the smaller lead hopping and at most 1e-2 of the smallest
  pairing. The one of the local probe is 1e-6 of the hopping. In units of meV or keV the conductance does not
  change any more.

Topology:
- The Chern number, the Z2 invariant and the Wannier winding of a system with a small gap. A plaquette that does
  not resolve its flux is divided. In 36 random models the default grid gave 14 wrong integers, and with this
  rule none.
- The operator `szberry`, `topology.operator_berry` and `spin_chern` when the spin is not conserved. The first
  band of a Kane-Mele model with Rashba coupling had -2.37 or 1.59 for two choices of the lattice vectors, and
  now it has -0.39 in both.
- `h.get_chern(mode="Green")` of a metal. A Haldane model in a field of 1.0 gave -34.05 at `nk=20`, and now it
  gives 0.596.
- `topology.berry_phase` has `nk=60` (before 20), and the thermal Hall conductivity of the spin waves takes
  `method="derivative"`. The kagome ferromagnet of the guide goes from 0.0635 to 0.0619.
- `h.get_orbital_magnetization()` has a resolution of 0.01 t. The Streda slope at a hopping of 0.01 was 5.58 for
  13.12.
- `triangular_pi_flux(g)` in a cell with more than one site has the flux of the one-site cell.

Responses:
- `h.get_densitychi_RPA()` and `h.get_plasmon_bands()` of a mean field with an interaction between sites take
  the interaction, the temperature and the mesh of the loop. For U=1.5 and V1=0.4 the static response goes from
  -0.963 to -0.469, and the derivative of the loop is -0.469.
- The split of the superfluid weight, `decompose=True`. It is the same in every supercell, and it does not raise
  at a band touching. Its two parts and their sum come from meshes shifted inside their step, so the sum differs
  from `h.get_superfluid_weight()` by the error of the mesh. For kagome at the Dirac point with `nk=21` it is
  0.1252 and 0.1283, and both go to 0.1257.
- The scans of the plasmons and of the magnons go up to 3 t with a broadening of 0.1 t (0.01 t in the pair
  basis). Before, a Hamiltonian with a hopping of 1e-3 or 1e3 gave empty arrays.

Mean field:
- `integration="triangle"` of a doped lattice on a mesh that holds the Dirac point. The honeycomb at U=1.5 and
  filling 0.52 had a charge order of -8.7e-3 at `nk=12` that does not exist. Now it is zero.
- `integration="triangle"` of a supercell or a collinear magnet. The 2x2 square cell with U=8 at filling 0.2 had
  a false moment of 0.063 per site, and now it has none.
- The default temperature, the tolerance and the random start of the Kondo, Anderson, spinon, KPM and jax loops
  are in units of the hopping, and of the coupling for a system without hopping.
- A partly filled level keeps its charge in a Nambu Hamiltonian without pairing. A filling of 0.3 was read as
  0.28125.
- `2*h-h` of a mean field is again `h`, with its interaction and its record. Before, the interaction was twice
  the one of `h`.
- The temperature of `0.5*h1+0.5*h2` of two loops at T is T. Before, it was T/2.

Calls that raise now:
- `h.get_chern()`, the Z2 invariant, the Chern vector, the parity Z2, the Z4 indicator, `get_chern_mod_n`, the
  corner charge, the quadrupole moment and the invariants in 1D, when the occupied bands touch the ones above
  them. A flat band at the Fermi energy raises too. Plain graphene returned a parity Z2 of 1 before.
- `mode="Green"` for a non-Hermitian Hamiltonian at a k-point where an occupied and an empty band have the same
  real part.
- An `Embedding` whose defect Hamiltonian has other hoppings between the cells than the crystal.
- A named guess of the mean field that is zero, such as `mf="kekule"` on a lattice without such bonds.
- The dielectric function of a semimetal at w=0, at any temperature. Before, graphene gave a number that grows
  with `nk`.
- The conductivity of a metal at w=0 with `delta=0`.
- The valley operator when the cell was changed after the magnetic field, or for the sum of two different
  fields.
- `heterostructures.build` with a coupling of the wrong shape, or a center that is not a multiple of the lead.
- `LatticeIsing.add_field` with a column, a wrong length, a complex number or a function.
- `geometry.get_geometry` with a name that it does not know. Before, it returned `None`.
- The charge response with another interaction between sites than the one of the loop, and the one of a Nambu
  loop with V1.
- `get_energy_ingap_state` of an embedding in a crystal without a gap, with a message that says it.

New warnings: a Drude weight that comes out negative, a KPM expansion above 10000 polynomials with the default
broadening, a metal at T=0 with a band window or `integration="qtci"`, the mesh error of the second harmonic
with `"triangle"`, a Hall conductivity in a gap that the mesh does not resolve, and a gap search that ends
without an answer.

Calls that are slower:
- `h.get_chern()` of a small cell takes 4 to 5 times longer, because of the search for a closed gap and of the
  divided plaquettes. For 50 sites the time is nearly the one of before, 0.81 s for 0.76 s. For a Haldane
  model at `nk=10` the reader counts 805 diagonalizations for the search, and 1454 for an s-wave
  superconductor.
- `dos.bulkandsurface` in 2D takes 5 to 7 times longer at its defaults.
- The optical conductivity in 2D has 2.9 times the k-points at its default.
- The charge response with an interaction between sites. For 18 sites, `nk=4` and 100 energies it takes 1.6 s,
  and 21 s for a collinear magnet. The bare response of before took roughly 0.5 s.
- The energy of an in-gap state in 2D takes about 10 s (before 5 to 6 s), and 29 s when the level crosses zero.
- An insulator in 3D with a small gap along a whole surface, on a coarse mesh. For a cell of 8 sites with a gap
  of 0.06 and `nk=10` the conductivity takes 8.6 s, and before 0.1 s.

Calls that are faster: the density matrix of an embedded vacancy in 2D (1 to 3 s, before 26 to 77 s), and the
split of the superfluid weight (0.26 s for the honeycomb at `nk=30`, before 3.2 s).

Keywords and functions that went away: `error=` of the `Device` with several terminals and of
`calculate_surface_green`, `delta=` of `berry_green_kfunction`, `superfluid_weight_conventional_closed`,
`kubo.insulator_edge`, `setup_selfenergy_interpolation`, `interpolation.intermatrix`, `scale=` of `dos.dos3d`,
which had no effect, and `heterostructures.plot_central_dos`, which could only raise.

## Choices, with their reasons

- A gapless system raises for the Chern number, the Z2 invariant and the symmetry indicators. For any set of
  states the sum over the plaquettes is an integer, also when the bands touch. That integer changes with `nk`
  and has no meaning.
- A metal with a pocket keeps its number, which is not quantized. The user sees that it is not an integer, and
  it is used on purpose, for example the 0.33 to 0.39 of a Haldane metal. The Z2 invariant of a metal raises,
  since it is always an integer.
- The Bott index has no guard. It is also defined for a disordered sample without a spectral gap, when the
  states at the Fermi energy are localized. The docstring asks to compare two sizes of the supercell.
- The division of a plaquette stops when two divisions in a row leave the flux as it is. This is a criterion and
  not a proof.
- The charge response and the plasmons take V, T, `nk` and the ensemble from the loop. Then the static response
  is the derivative of the self-consistent state, as it was already for the spin. An interaction that is not the
  one of the loop is refused.
- The spin Berry curvature is the antisymmetric part of the spin Hall response. This is one number per state,
  the same for every choice of the lattice vectors with one orientation. The Cartesian component xy depends on
  the direction of x. The cost of the operator is about twice.
- The default broadenings of the spectra are 0.01 of the largest hopping. A result then does not depend on the
  unit of energy. The price is that a small gap in a crystal with a large hopping can be hidden. For t=2.7 and a
  pairing of 0.02, the k-resolved DOS at zero is 0.96 of its maximum, and before it was 0.38. In this case
  `delta` has to be given, and the guide says it.
- `dos.bulkandsurface` in 2D is accurate and 5 to 7 times slower. The default of before was off by 0.20. In 3D
  it keeps 30 random momenta, and the docstring gives the error.
- The default Chern number of a small cell is 4 to 5 times slower, because the guard and the division of the
  plaquettes run. A wrong integer looks like a right one, so the check is worth its time. For a cell of
  200 orbitals the guard adds only 31 to 34 diagonalizations.
- The default mesh of the conductivity in 2D is 58 and not 60. With a multiple of 3 the point K is on the mesh,
  and undoped graphene at T=0 gets 0.148 for 0.125.
- A negative Drude weight is replaced by its positive part, with a warning. The Drude weight is a positive
  matrix, and its positive part is never farther from the converged one. The f-sum rule does not hold on such a
  mesh.
- A named guess that is zero raises. The loop would start without the order that was asked for, and it would end
  in the state without it.
- The temperature of a sum of loops at one T is |W| T, with W the sum of the weights. So the average of two
  loops is at T, and `h+h` is at 2T as `2*h`. This is the only rule with a(h1+h2) = a h1 + a h2. A term without
  an interaction, such as a Zeeman field, does not count. Loops at different temperatures give T=0, as before.
- The gap search has a ceiling on the number of diagonalizations, between 200 and 1e6, some ten seconds. When it
  is reached, a 3D system is taken as an insulator with a warning. In 490 random nodal cases the node was always
  found, with at most 871 diagonalizations. What reaches the ceiling is an insulator in 3D with a small gap on a
  whole surface, and an error would refuse it.
- Two bands belong to one sector when their coupling is above 1e-6 of the hopping. The threshold was not raised
  to the default tolerance of the loop, 1e-5, since a real gap of that size has to stay.
- A Nambu Hamiltonian keeps the order of its bands by energy in the density matrix of the triangle, because
  there the triangle has to be the step of exact diagonalization.

## What stays open

The twentieth sweep, `bug_audit_20.md`, closed three points below: the default mesh of the second harmonic
(`nonlinear-optics-1`), the width of the DOS and the LDOS with `nk` alone (`dos-default`), and the hidden minima
of the gap that the search did not see (`gap-berry-1`).

Of the list of `bug_audit_18.md` these points are closed:

- Mean field and embedding: the mean field of an Embedding with a named guess, V or J (`mf-1`, the KPM route is
  refused), the absolute units of the Kondo and spinon loops and of the temperature of the sparse loops
  (`mf-2`), `moment_rpa_kernel` at T=0 (`mf-4`), and the level close to zero (`mf-5`). A filling per site in a
  narrow band is closed for the case of the list, not in general (`mf-3`).
- Band touchings: `triangle` and folded bands (`tri-1`), the Green's function in 3D (`tri-2`), the flat triangle
  (`tri-3`), `operator_berry_bands` (`tri-4`), and the bulk and surface DOS in 2D (`tri-5`).
- Transport and optics: the absolute broadenings (`tr-1`), the Drude peak in 2D (`tr-2`), the valley in a
  magnetic field (`tr-3`), the spinful Wannier file (`tr-4`), the mesh error of the second harmonic (`tr-5`),
  the dielectric function at w=0 (`tr-6`), the single coupling of `build` (`tr-7`), and `LatticeIsing.add_field`
  (`tr-8`).
- Closed without a change: the nonlinear component xy at `order=1` is right, it equals the Kubo route in three
  insulators. The starting panels of the adaptive DOS in 2D have a worst error of 1.5e-2, and other panels do
  not improve it.

These points of that list stay open: Dirac points and nodal lines in the tetrahedra, the static part of
`get_moment_spinchi`, and the 3D case of `bulkandsurface`, all with numbers below. The rule of `h.get_ldos()`
with `nk` and no `delta` stays, now with 5t/`nk`. Not looked at: the rotated kagome cells of the spin-wave
comparison, the selfenergy sites of a finite Lieb flake, and a magnon at the edge of the continuum. The notes do
not speak of `delta_dm` of the sparse loops.

What the notes and the readings leave open now, by group.

Mean field and embedding:
- A filling per site in a very narrow band. 9 of 42 random cases do not converge, two of them with U/t of 67 and
  100. They end with the error and not with a wrong state.
- The static part of `get_moment_spinchi` has a broadening. A doped Kondo chain gives chi(q=0.1) of -0.1802,
  -0.2002, -0.2067 and -0.2069 for `delta` of 0.05, 0.01, 1e-3 and 1e-6. A broadening that keeps the static
  response is a new formalism.
- An occupied site at -1e6 in an embedding needs 3754 energies on the contour, for 138 without it. A vacancy in
  a superconductor has such a level, and one density matrix takes 100 s in the honeycomb lattice.
- The in-gap level in 3D has the error of the mesh. The cubic lattice gives -0.12 at `nk=8` and -0.20 at `nk=12`
  for 0.27.
- An in-gap level in the last 5 percent of the gap is refused.
- A loop at fixed chemical potential can end on a level of the mesh. The honeycomb with U=3 and V1=0.5 has a
  residual of 4.2e-2 at `nk=6` and 7.9e-3 at `nk=60`. It converges with T=0.02.

Band touchings:
- A Dirac point or a nodal line loses weight in the tetrahedra. For diamond at E=0 the DOS is 18 percent low at
  `delta=0.05` and 29 percent at 0.02.
- The response to an order parameter that couples two sectors has a smaller slope below 1e-6 of the hopping.
  For the nested square lattice in its 2x2 cell at T=0.05 the slope is -0.535 below and -1.26 above at
  `nk=12`, and -0.672 and -1.00 at `nk=24`. The converged one is -0.87. So a loop with a seed of 1e-7 can lose
  an order that a seed of 1e-5 finds, for U=1.2 at `nk=8`.
- A noise in the Hamiltonian above 1e-8 can join the sectors of a large cell, and then its bands are ordered by
  energy as before. The sectors of the 10x10 honeycomb cell hold for a noise from 1e-10 to 1e-8. A
  folding potential of 1e-5 brings back an error of 1.5 percent.
- The energy of the kagome lattice and its density matrix differ by 6e-4 to 1.5e-3 of 0.65 at `nk=12` in the
  derivative with an onsite field. Before, the difference without the Bloechl term was 0.
- The anomalous Hall conductivity of the triangle, with the Fermi level in a gap that the mesh does not
  resolve, is finite and not quantized, and there is a warning. It is 1.27 for 1 at `nk=12` with a Haldane
  term of 1e-6 to 1e-3. A honeycomb lattice with a field of 0.8 and a Rashba coupling of 0.1 has -1.36 at
  `nk=12` and 24, for -0.998 at `nk=200`.
- Two equal copies of a metal do not give exactly twice the anomalous Hall conductivity when two doublets nearly
  touch. For a spinful Haldane model with a gap of 0.2 at a Fermi energy of 0.3 and `nk=12` the difference is
  0.059 per copy. In the gap it is zero. The four pairs of two doublets enter the network of `h-resp-5` as four
  conductances. A weight by the degeneracy would remove it, and then a small field that splits the doublet gives
  a step.
- In a weakly disordered cell half of the k-points can enter the average of `tri-9`. The static response is
  better with it in every case of the reader. The dynamic one at one energy is up to 50 percent worse, for an
  error of 0.036.
- `dos.bulkandsurface` in 3D has 30 random momenta. The error of the cubic lattice is about 0.2 on average and
  up to 0.6 at one energy.
- A magnetic flux and the jax route of the response were not run with the sectors.

Transport and optics:
- In 3D the default `nk=28` of the conductivity leaves 2.3 percent where bands touch at the Fermi level
  (diamond, number of the reader).
- A band window and `integration="qtci"` keep the Drude weight as a sum over the Fermi surface. For a pocket of
  graphene at `nk=512` it is 1.18 of the exact one, and the sum rule gives 1.01. At T=0 it is zero, with a
  warning.
- A semimetal in 3D whose bands are closer than about 1e-3 of the hopping on a whole surface can be taken as an
  insulator, with a warning. With such a mass of 0.001 and `nk=6`, 13 of 25 random models had no answer. With
  0.01 and 0.1 it was none of 100.
- The band edges are not searched above `limits.densedimension`, so there the dielectric function at w=0 of a
  semimetal is not refused.
- The second harmonic at its default `nk=20` can be far off for a small gap. A Haldane model has 0.3175 for
  0.1097 at w=0, and there is a warning.
- A Wannier file with all the up orbitals first has to be reordered by the user, and an hr file without
  `wannier.win` needs `has_spin=True`.

Topology:
- The guard is a search from a finite mesh, and not a proof. It missed 1 of 240 random Dirac points on a mesh
  of 10, and none of 240 on a mesh of 25. A join with the search by subdivision of `tr-6`, which is a proof,
  was built and left out. It follows the whole Fermi line of a superconductor, so an s-wave pairing of 0.001
  needs 225102 diagonalizations for 1983, and three of six gapped superconductors of 25 sites reach the
  ceiling.
- With four real bands, 11 of 84 calls of `h.get_chern()` gave an integer that is not zero. All of them are
  metals whose pocket is not on the mesh, and they are not refused.
- `h.get_chern()` with a `dk` given by hand has the guard and no divided plaquettes, and `mode="Green"` with an
  operator has neither.
- `mode="Green"` close to a gap closing, on a mesh that holds K, is far from an integer. At 1 percent below the
  transition it gives 150 at `nk=30` and roughly 0.5 at `nk=31`, and the plaquettes give 1. At 0.01 percent it
  is 3.0e5, and before it was 5.8e4.
- The anomalous Hall conductivity of a Weyl semimetal is 4.5 percent off at the default `nk=100` and goes up and
  down with `nk`.

Responses:
- The two parts of the superfluid weight converge more slowly than the total. With a potential of 0.1 on one
  site of the 2x2 square cell and a pairing of 0.4 the conventional part is 0.738, 0.732 and 0.726 at `nk` of
  12, 24 and 60, and the total stays at 0.749. The guide says it.
- An interaction changed by hand on a Hamiltonian that is still Nambu, with J, is read as it is, without its
  density part.
- The charge response of a Nambu loop with V1 is refused. `h.remove_nambu()` gives the one of a normal state.

Folded optics and broadenings:
- `bloch_selfenergy` (1e-2), `supercell_selfenergy` (1e-3), `green.interface` (0.01), `dysonNNN`, `dysonLR` and
  `green_chain`, called directly without `delta`, have an absolute broadening.
- The anomalous Hall conductivity of a 2D lattice that is not in the xy plane leaves out the pairs of bands
  between two sectors.

Order of operations:
- A paired state whose pairing goes to zero jumps. With a filling of 0.3 set before, a pairing of 1e-5 to 1e-11
  reads 0.27778, and below 1e-12 it reads 0.3. This is a partly filled level of the mesh, and
  `sparse_kpm_mean_field.md` has it.
- A mixing written by hand, `g=.7*g+.3*n` in a loop of 60 steps, keeps the 60 states. It takes 2.2 s, and before
  0.16 s.
- `h.get_chern(mode="Green")` counts a level at zero energy as occupied or empty by the rounding. One k-point
  makes the difference between 0.5964 and 0.5910 for a Haldane model in a field.

The package as a whole:
- Six functions give the largest hopping as the unit of energy: `multicell.energy_unit`,
  `multicell.hopping_scale`, `htk.symmetry.largest_hopping` with `topologytk.green.scaled_energy`,
  `htk.kchain.energy_scale`, the one of `sctk/superfluidweight.py` and `transporttk.selfenergy.lead_unit`. For
  a normal Hamiltonian with hoppings they agree. For a d-wave pairing of 2 t three of them give 2 and the
  others 1, and without any hopping some give the onsite term and some give 1. One function for all would move
  default broadenings, so it is a change of its own.
- A chain with U=10, the Fermi energy at U/2 and the guess `"ferroZ"` does not converge, in the old code too.
- By reading only: an `Embedding` of a crystal without any hopping refuses the default temperature of its loop
  for a coupling above 1e3.

## Tests

The whole suite ran on the final code in 88 parts, with two threads per process: 2262 tests passed and one
file was skipped, since its optional package is not installed. The comparison of thread counts needs more
threads than two. It was run alone with six, and it passes. The suite has 2263 tests, 114 more than before the
sweep. No timing of the suite was taken, since the machine was shared. Nothing ran on a GPU.

All 326 quick examples of `examples/` (`PYQULA_FULL_SUITE=1`) run on the final code.

At the end one agent that had not seen the work read the whole change as code. It found one wrong number of
our own: a hopping that is only rounding, as in 0.1 h + 0.1 h + 0.1 h - 0.3 h, was the unit of the default
broadening, and the DOS had an integral of 8e13. Such a hopping counts as none now, in `largest_hopping` and
in `hopping_scale`. The other points were code without a caller, repeated helpers and texts.

One old test was not reproducible. `test_sparse_density_matrix_gives_the_same_mean_field` starts from a random
mean field, and it failed for about one start in ten, in the old code too. It compared the density matrix that
holds the filling of a loop with the one of the levels below zero, which are not equal at T=1e-3. It drops the
filling now.

In one run on the old code 62 of the 79 new test functions fail. The 12 of `tests/topology/test_direct_gap.py`
cannot run there, since they import a new module. The other 5 pass there: they protect against errors of the
first versions of the repairs.

The new tests by group. The notes count cases, where a test with several parameters is several cases, and not
every note gives a count. So the number of new test functions in the merged code is given too.

- Mean field and embedding: 9 functions. The reader counts 13 cases that fail on the old code.
- Band touchings: 14 functions. For the second part 11 cases fail on the old code. Four more tests came with
  the last corrections.
- Transport and optics: 15 functions. The reader counts 15 new or changed tests that fail on the old code, and
  one more came in the last round.
- Topology: 14 functions, 11 of them in `tests/topology/test_direct_gap.py`. The notes have no count. The file
  `test_z2_gap_warning.py`, with 2 tests of a warning that is an error now, is removed.
- Responses: 9 functions, and one that asked for a refusal is removed. The notes have no count.
- Folded optics and broadenings: 8 functions, one of them over 30 routines. The notes give 19, 16 and 3 new
  cases, 38 in all.
- Order of operations: 6 functions. The reader counts 8 new or changed cases that fail on the old code.

## Mean field and embedding

### mf-1. The mean field of an embedded cell stops with an AttributeError for V, J and the named guesses
`embedding.py:19`, `scftk/spinspin.py:425`, `scftk/densitydensity.py:391`, from the list of `bug_audit_18.md`.
`mf="ferro"` ended on `clean`, and V or J on `is_sparse`. Now the loop runs. The mean field equals the one of a
hand-written Green's function to 6e-6 to 2e-5 for a chain cell with Rashba coupling, a tilted field and a
complex defect, and to 2e-7 with Nambu. Repair: the loops ask the Embedding for its cell. `fermi=` sets the
chemical potential, `scf.total_energy` is `None`. A filling, V1 or J1 between cells, KPM, `triangle`, `qtci`, an
ultracell, jax and T=0.05 are refused. Test: `test_the_loop_of_a_cluster_is_the_one_of_its_levels`

### mf-2. The Kondo, Anderson, spinon and KPM loops have a temperature and scales in absolute energy
`scftk/convergence.py:129`, `:148`, `scftk/kondolattice.py:338`, `scftk/andersonlattice.py:404`, from the list.
The states of the three lattices of moments are equal to 1e-9 for units of energy of 1, 1e-3 and 1e3, also at
the default T. The density loops, the Nambu loop, the Embedding and the loops with a constraint give one state
at 1, 1e-6 and 1e5 (energy to 3e-8). Repair: the default temperature, the tolerance and the scales of the
solvers follow the largest hopping, or the largest coupling when there is no hopping. Test:
`test_the_lattices_of_moments_do_not_depend_on_the_unit_of_energy`

### mf-3. A filling per site in a band much narrower than U does not converge
`scftk/spinspin.py:1124`, `:2017`, from the list. Repaired in part. Hopping 0.03, U=0.5, fillings 0.4 and 0.6:
no convergence in 1000 iterations, now 170 iterations, with the energy of the antiferromagnetic start
(0.057065). In 42 random cases none got worse, one more converges and 9 still do not. Repair: when the error of
the occupations changes sign also at the smallest step of the site potentials, the mean field itself goes from
one side to the other. The loop then halves its mixing. Test:
`test_the_filling_per_site_of_a_band_much_narrower_than_U`

### mf-4. moment_rpa_kernel and moment_rpa_chern take the occupations at T=0 and not at the temperature of the loop
`chitk/kernelchern.py:783`, `:830`, from the list. Kondo chain, J=3, `nk=12`, q=0.25, w=0.4, loop at T=0.3:
-0.28823 before, now -0.28378, the number of `get_moment_spinchi`. Repair: `T=None` is the temperature of the
loop. Test: `test_moment_kernel_takes_the_temperature_of_the_loop`

### mf-5. An in-gap level of an Embedding close to zero is returned as zero, and in 2D its energy is good to 1e-5 only
`embeddingtk/ingap.py:14`, `:99`, from the list. Shiba state of a square lattice, exact level 0.299434394:
-0.299421868 before, now -0.299434394. Close to the crossing, exact 2.07666e-4: -2.02933e-4 before, now
-2.07665e-4. In 1D the error goes from 8.5e-6 to 1e-11. Repair: the search goes on down to 1e-9 of the gap, with
a tighter Green's function (keyword `error=`). The peak is placed with the inverse of the DOS, which is exact
for a Lorentzian. The error in 2D is 1e-10, and 1.4e-9 at 2e-4 from zero. Test:
`test_the_shiba_state_of_a_square_lattice`

### mf-6. The jax loops without any hopping converge to a wrong state in small units, and say that they converged
`scftk/densitydensity_jax.py:1148`, `scftk/vjinteraction_jax.py:342`, found by the reader. Two sites, U=t,
V1=0.3t, filling 0.4. The mean field is (1.2, 0.6, 1.36, 0.36) t. At t=1e-3 the loop gave (0.628, 1.172, 1.360,
0.360) t with `converged=True`. Now it gives the right one at t=1, 1e-3, 1e-5 and 1e3. Repair: the coupling is
the unit for the temperature, the tolerance, the start and the solver. Test:
`test_the_jax_loop_without_any_hopping_does_not_depend_on_the_unit`

### mf-7. Of two in-gap levels of nearly the same weight the search returns the farther one
`embeddingtk/ingap.py:83`, found by the reader. Levels at 2.426e-4 and -8.08e-5: 2.375e-4 before, now -8.084e-5.
Repair: two heights count as the same within 1e-2, and then the level closest to zero is returned. Test:
`test_the_ingap_state_is_the_closest_of_two_levels_of_the_same_height`

### mf-8. The density matrix of an embedded vacancy takes a minute, and its mean field does not end
`embeddingtk/embedded.py:207`, found by the reader. Honeycomb lattice, one site at 1e6: 26 to 77 s before, now 1
to 3 s, with the occupations of the removed site to 2e-6. The loop with U=2 converges in 42 s, and before it did
not end in 240 s. Repair: the energy contour started at the lower bound of the spectrum minus a quarter of the
whole width. The empty states now count only up to as far above the Fermi energy as the lower bound is below it.
Test: `test_a_vacancy_ends_the_chain`

### mf-9. A named guess that is zero on the given lattice starts the loop without the order, with no message
`meanfield.py:408`, found by the reader. `kekule`, `Haldane`, `kanemele`, `antihaldane` and `valley` are zero on
the embedded two-site honeycomb cell. Now they raise a ValueError. The other guesses are identical in the old
and the new code, in 648 cases. Test: `test_a_bond_order_that_the_embedded_cell_cannot_have_is_refused`

### mf-10. Two refusals of the embedding give a message about something else
`scftk/spinspin.py:1047`, `embeddingtk/ingap.py:14`, found by the reader. `collinear=True` on an Embedding asked
for `fermi=`, which was given. The in-gap state in a metal ended with "Matrix is singular" or with an error of
the lead. Now the first names `collinear`, and the second says that the crystal has no gap at zero energy. No
test, a message.

## Band touchings

The linear interpolation on triangles and tetrahedra takes the bands by the order of their energies. When two
bands cross, this order exchanges them, and the interpolated band never reaches the crossing. The repair is in
two new modules. `dostk/bandsectors.py` finds the parts of the Bloch Hamiltonian that never mix, such as the
folded momenta of a supercell and the spins of a collinear magnet, and it orders the bands inside each part.
`dostk/bandtouching.py` treats the k-points where a small mass opens a touching. `tetrahedron_density_matrix.md`
and `tetrahedron_susceptibility.md` have the constructions.

### tri-1. The DOS and the LDOS with triangle and qtci lose weight where the folded bands of a supercell cross
`dostk/simplexdos.py:594`, `:726`, `dostk/bandsectors.py:128`, from the list. Cubic lattice in a 2x2x2 cell at
E=0, per site: 0.003 before, now 0.1430, and 0.1427 in the primitive cell. Lieb 2x2 cell at the flat band edge
E=-2: 0.914 for 1.829 before. Now all three are the number of the primitive cell. Repair: the bands are
ordered inside each sector. After the review: the groups of sectors are joined until a translation takes each
one into another one, so a noise far below 1e-6 does not remove them. The setup of a disordered cell of 450
sites takes 1.0 s. A weak spin-orbit coupling is not taken as noise any more, see `tri-11`. Test:
`test_the_dos_of_a_folded_cell_at_a_crossing_surface`

### tri-2. The default Green's function in 3D has the same error in a supercell
`dostk/simplexdos.py:804`, from the list, where it was expected and not measured. Cubic lattice in a 2x2x2 cell,
E=0, `delta=0.1`, onsite element: 0.2215 at `nk=10` and 0.3105 at `nk=20` before, now 0.4427 and 0.4399. The
exact number is 0.4390. Repair: with `tri-1`. Test:
`test_the_3d_green_function_of_a_supercell_is_that_of_the_crystal`

### tri-3. The Fermi level of the triangle mesh is wrong when the search starts on a flat triangle
`dmtk/simplexdm.py:640`, from the list. Triangular lattice, `nk=8`, filling 0.14: the charge was off by 0.063.
Honeycomb, `nk=4`, filling 0.29: off by 0.17. Now both are 0. Repair: a triangle that is flat to rounding has a
huge DOS, so the Newton step is small while the charge is still wrong. The search then goes on with a bisection.
Test: `test_a_flat_triangle_does_not_stop_the_search`

### tri-4. operator_berry_bands diverges inside a degenerate level
`topologytk/operatorberry.py:95`, `topology.py:1281`, from the list. The curvature was 6e10 at a Kramers
doublet, and now it is 0.0029. Kane-Mele with a rotated spin axis: +-3.52 and +-2.14 before, now +-3.80 for
both, the value of the Haldane model. Repair: the curvature of a level is a matrix, with only the states of the
other levels in the sum. Its eigenvalues are the values of the bands, and they do not depend on the basis. Test:
`test_the_curvature_of_a_degenerate_level_has_no_basis`

### tri-5. dos.bulkandsurface and embedding.bulk_and_surface do not resolve their broadening
`dos.py:629`, `embedding.py:343`, from the list. Default error of `bulkandsurface` 0.20 and of
`bulk_and_surface` 0.04 to 0.13, relative to the largest value. Now the bulk agrees with a mesh of 1500^2 points
to about 1e-3, and the surface of the square lattice with the analytic chain to 5 digits (numbers of the
reader). Repair: in 2D a uniform mesh along the edge that follows `delta`, which is 0.05 t by default. Test:
`test_the_default_momenta_resolve_the_broadening`

### tri-6. The response chi with integration="triangle" is wrong in a supercell
`chitk/simplexchi.py:1505`, met on the way. Static density response at q=0 and T=0, per primitive cell: kagome
2x2 -5.756 and Lieb 2x2 -8.253 for -1.0725 and -1.8286 in the primitive cell. Now the two cells agree to all
printed digits. The square 2x2 cell at half filling was 9 and 3 percent off at the nesting vector for `nk=32`
and 64, and now it equals the primitive cell to 1e-15. Repair: the bands are ordered in the sectors, at k and at
k+q. A reciprocal vector only exchanges the sectors, so a scan over q takes one mesh. Test:
`test_the_response_of_a_supercell_with_a_flat_band`

### tri-7. A triangle with an edge on the Fermi level loses its Fermi surface, or it is counted twice
`chitk/simplexchi.py:288`, met on the way. Static response of the primitive square lattice at half filling, 32
and 48 k-points per direction: 0.367 and 0.367 for a DOS of 0.4348 and 0.4755. Now it equals the DOS to 1e-6.
Repair: each of the two triangles at the edge takes half of its limit from inside. Test:
`test_the_response_of_a_supercell_is_that_of_the_primitive_cell`

### tri-8. The density matrix and the Fermi level of the triangle order crossing bands by energy, and a loop finds a moment that is not there
`dmtk/simplexdm.py:881`, `:826`, `qtcitk/densitymatrix_qtci.py:109`, found by the reader. Square 2x2 cell,
U=8, filling 0.2, `nk=10`: a moment of 0.0632 per site before, now 0. The energy per site is -0.4090157, the
one of the primitive cell at `nk=20`. Honeycomb with a spin splitting D=1, `nk=20`: moment 0.0600 against
0.0458 for D times the transverse response, now 0.045814 for both. The exact value is 0.0481. The Goldstone
residual of a collinear metal goes from up to 0.24 to 1e-14. Repair: the density matrix, the Fermi level, the
band energy, `qtci` and the readouts after a loop take the sectors. A Nambu Hamiltonian keeps the order by
energy. A coupling between two sectors below 1e-6 stays in the states, so an order can grow, with the smaller
slope of "What stays open". Test: `test_the_moment_is_the_splitting_times_the_transverse_response`

### h-resp-5. With integration="triangle" an infinitesimal field at a Dirac point on the mesh gives a finite charge order
`dmtk/simplexdm.py:577`, `dostk/bandtouching.py:200`, `dostk/simplexdos.py:453`, from the search of the
responses. Honeycomb, U=1.5, filling 0.52: n_A-n_B of -6.2e-3 at `nk=9` and -8.7e-3 at `nk=12`, and zero on
the meshes without K. Now it is below 1e-15 on six meshes. With V1=0.5 the loop did not converge on these two
meshes, and now it does. Repair: at such a k-point the interpolation gave the polarization of one point to all
the triangles around it. The difference of the weights of the two levels is reduced to the part of the
triangles where the states keep the character of the point. After the review: a third level near the two that
touch gave them different weights. The Bernal bilayer with an interlayer hopping of 0.2 had a slope of -6.9e5
at a potential of 1e-9. Every close pair is now a conductance between the weights, and the weights solve this
network. The slope is -0.601 at 1e-9 and -0.599 at 1e-2, and exact diagonalization gives -0.507. The reader
confirms the network for the bilayer, Lieb, kagome and a chain of 16 sites. Test:
`test_the_charge_of_a_small_mass_is_linear_in_it`

### tri-9. The response chi with integration="triangle" has the same jump with a small mass
`chitk/simplexchi.py:581`, `dostk/bandtouching.py:254`, met on the way. The reader confirms it: a honeycomb
ferromagnet has a Goldstone residual of 1e-10 with it, and of 0.05 without it at `nk=6`. Honeycomb, Fermi
energy 0.6, T=0.02, `nk=12`, q=(1/3,1/3): chi_AA-chi_BB over the mass was -466 at a mass of 1e-6 and -0.128 at
0.1. Now it is between -0.127 and -0.137 from 1e-9 to 0.1, and a fine mesh gives -0.14. Repair: the products
of matrix elements are averaged over the neighbours of the point. This enters where the splitting is below a
quarter of the one of the neighbours. Test: `test_the_response_of_a_small_mass_is_linear_in_it`

### tri-10. The width of the Hubbard poles of an Anderson lattice has the same jump
`kondotk/rotorspectrum.py:192`, met on the way. Honeycomb 3x3 cell, `delta=0.05`, E=0.1, slope of the
difference of the widths of A and B with a mass: 61.5 at 1e-6 and 0.204 at 1e-2 before, now 0.2026 and 0.2020.
Repair: the average of `h-resp-5`. Test: `test_width_of_the_hubbard_poles_with_a_small_mass`

### tri-11. A folded cell with a weak spin-orbit coupling loses its sectors
`dostk/bandsectors.py:79`, found by the reader in the third round. Square 2x2 cell, Rashba coupling x, onsite
energy 0.7, `nk=6`, T=0.02. The bond that flips the spin, divided by x, was -0.0454 for x of 1e-4 and -0.0174
for 1e-3. Now it is -0.0174 for both. The two spins of a folded band are as close as x, so their coupling was
taken as noise. Repair: the noise is measured against the distance of the two energies in H(k). Test:
`test_a_weak_rashba_coupling_of_a_folded_cell_has_a_linear_response`

### tri-12. The anomalous Hall conductivity of the triangle diverges for a small mass at a Dirac point on the mesh
`topologytk/anomaloushall.py`, met on the way. Haldane model, Fermi energy 0.3, `nk=12`, T=0, conductivity
over the Haldane coupling: 12.5 at a coupling of 1e-9, 1.7e14 at 1e-6 and 338 at 1e-2. Now it is 15.5, 15.5
and 18.0, and a mesh of 301 gives 14.6. The curvature of the point is 1/(2m^2), and it does not cancel when
the Fermi level cuts the triangles around it. Repair: the weights are those of `h-resp-5`, and the curvature
of the point is reduced to the part that its triangles represent. The reader finds the old numbers for every
resolved gap and for ordinary metals. Test: `test_small_mass_at_a_dirac_point_on_the_mesh`

## Transport and optics

### tr-1. The broadenings of the junctions, the local probe and the thermal conductance are absolute energies
`heterostructures.py:224`, `transporttk/smatrix.py:31`, `transporttk/localprobe.py:16`, `multiterminal.py:83`,
`topology.py:1433`, `:1481`, from the list. In numbers, with H times 1e-3, 1 and 1e3: dI/dV of the default tip
in the gap 0.0577, 0.0112 and 4.0e-6; thermal conductance of the probe 1.183, 2.0005 and 2.0050; a device with
one impurity 0.8493, 0.8844 and 0.8844. Now the three are equal to 1e-6 or better, and the numbers at t=1 do not
change. Repair: the default broadening follows the hopping of the leads, and the leads are solved in units of
it. The default tip has the hopping of the sample. Test:
`test_conductance_does_not_depend_on_the_unit_of_energy`

### tr-2. The Drude peak of a 2D metal is off by up to 20 percent at the default mesh
`conductivitytk/kubo.py:849`, `:904`, from the list. The reader finds 4 to 13 percent in the old code for the
usual lattices, and the author up to 20 percent for the triangular lattice with three hoppings. Now the largest
error is 2.0 percent, for undoped graphene, and below 0.3 percent for the others. Repair: the weight is W-I, the
f-sum rule minus the interband part, which is a sum over the occupied states. After the review: on a very coarse
mesh W-I can be negative. A 4x4 disordered cell at `nk=1` had -0.533, and the positive part is 0.063 for a
converged 0.102. Test: `test_drude_peak_of_a_metal_at_the_default_mesh`

### tr-3. The valley operator has no Peierls phase in a magnetic field, so the valley depends on the gauge
`peierls.py:136`, `operatortk/valley.py:50`, `operatortk/inplane_valley.py:290`, from the list. The valley of
the zeroth Landau level with a mass is 0.93, and before it was 0.70 to 0.87. Two gauges on an island differed by
0.078, and now by 5e-14. Repair: the Hamiltonian keeps the phase of each field with its cell, and the hoppings
of the operator get the same phase. Test: `test_valley_does_not_depend_on_the_gauge`

### tr-4. A Wannier file of a spinful system is read as spinless
`wannier.py:199`, `:81`, from the list. A Kane-Mele model written and read back has Z2 = -1. Before, the call
with `wannier.win` raised, and without it the system was spinless. Repair: `has_spin=` in the three readers, by
default the keyword `spinors` of `wannier.win`. Test: `test_the_invariant_of_a_spinful_file`

### tr-5. The second harmonic with integration="triangle" gives no warning for its mesh error
`conductivitytk/shg.py:462`, `conductivitytk/nonlinearkernel.py:580`, from the list. Haldane model with a mass,
w=0, `nk=40`: the error is 2.3e-2 and the response 8.6e-5, with no message. Now the error is estimated with the
triangles themselves, 2.3e-2, and there is a warning. Test:
`test_mesh_error_of_the_triangles_at_zero_frequency_is_reported`

### tr-6. The dielectric function of a semimetal at w=0 is a number that grows with the mesh
`conductivity.py:1417`, `kpointstk/bandsearch.py:145`, from the list. `bug_audit_18.md` has 11.86 at `nk=20` and
26.09 at `nk=50` for graphene at T=0.005. Now it raises at any temperature. Repair: the search follows the band
edges between the points of the mesh. It divides the cells of the mesh and drops a cell when a bound on the
velocity excludes a level at the Fermi energy. So the answer "no level" is a proof, up to rounding. After the
review: the first search stopped on a point between two Dirac points that are about to merge, and the function
returned 85087. The new one missed none of 480 such cases and none of 600 anisotropic nodes, in the check of the
reader. Test: `test_dirac_points_about_to_merge_have_no_static_constant`

### tr-7. heterostructures.build with only one of the two couplings ends with an error of numpy
`transporttk/builder.py:7`, `transporttk/slicing.py:137`, from the list. Now the other coupling is the hopping
of the lead on the cell that touches it. The reader compared 33 junctions with a Caroli formula of its own, and
they agree to 1e-6. Test: `test_one_given_coupling_leaves_the_other_one_as_it_is`

### tr-8. LatticeIsing.add_field accepts a field of the wrong shape
`latticeising.py:61`, from the list. One number per site was already right, with an energy of -b.s. A column
gave a wrong shape in silence. A column, a wrong length, a complex number or a function now raise a ValueError.
No test, a refusal.

### tr-9. The default broadening of a junction fills a gap that is much smaller than the hopping
`transporttk/didv.py:119`, found by the reader. Two superconducting chains, t=1 and a gap of 1e-3. The
broadening was 0.1 of the gap and now it is 0.01. dI/dV at 1.5 gaps is 1.877 before and 1.839 now, for 1.817 at
a broadening of 1e-3 gaps. The thermal conductance of the probe for a gap of 1e-5 is 1.51 before and 2.019 now,
as for a gap of 0.1. Repair: the broadening is also at most 1e-2 of the smallest pairing of the leads, and 1e-5
of it for the local probe. Test: `test_default_broadening_does_not_fill_a_small_gap`

## Topology

### h-topo-1. The symmetry indicators and the Z2 invariant in 3D are returned for a semimetal
`topologytk/symmetryeigenvalues.py:152`, `topology.py:1131`, `topologytk/directgap.py:297`, from the search.
Plain graphene had `h.get_parity_z2()` = 1, a quantum spin Hall insulator. Three gapless diamond lattices had
a Z4 indicator of 2, 3 and 3. Now they raise. Repair: `directgap.py` searches the direct gap over the
continuous k, and all the invariants of an insulator call it. After the review: the first search missed 10 to
20 percent of random Dirac points on a mesh of 10. It now starts at every point that is a minimum along one
axis. The bound on the slope is the one of the search by subdivision of `tr-6`. Test:
`test_symmetry_labels_do_not_make_an_insulator`

### h-topo-2. h.get_chern() of a nodal system is an integer that changes with nk
`topology.py:486`, `:601`, from the search. Nodal d-wave superconductor, `nk` = 10, 20, 21, 30, 40: 1, -2, 0, 1,
0. Spinless graphene, `nk` = 20, 30, 40, 41: 0, 1, -1, 1. Now both raise, also with `integration="wannier"` and
`"qtci"`, and in the sectors of an operator. A metal keeps its number. Test:
`test_touching_bands_have_no_chern_number`

### h-topo-3. triangular_pi_flux(g) puts the wrong flux in a cell with more than one site
`specialhamiltonian.py:349`, from the search. The fourth moment of the energy per site is 42 in the one-site
cell. Other cells gave 66 and 78. Now the reader finds 42 in seven cells. Repair: one flux quantum per site of
the cell that is doubled. Test: `test_the_flux_does_not_depend_on_the_cell`

### h-topo-4. The search of site permutations depends on the unit of energy
`symmetrytk/localsymmetry.py:12`, from the search. For bilayer graphene in units of 1e-3 the exchange of the
layers was missed. In units of 1e-4 three false symmetries were found, with a relative commutator of 1.0 to 1.9.
Now the result is the same in every unit. Repair: the matrices are in units of the largest hopping. A matrix
with entries -1 was also accepted as a permutation, and now its modulus is taken and checked. Test:
`test_exchange_of_the_layers_in_any_unit`

### h-topo-5. The warning that the Z2 gap closes fires for a gapped system in small units
`topology.py:1046`, `topologytk/directgap.py:290`, from the search. Kane-Mele times 1e-6 gave the right -1 with
a warning that it has no meaning. The warning is now the error of `h-topo-1`, with a tolerance in units of the
hopping, and the reader finds no false refusal from 1e-6 to 1e3. Test: `test_the_gap_of_the_kane_mele_model`

### h-topo-6. The sum of a geometry with sublattice and one without it raises in one order
`geometrytk/galgebra.py:17`, from the search. Honeycomb plus triangular raised an AttributeError, and triangular
plus honeycomb worked. Now both work, and the sum has no sublattice. The notes have no test.

### h-topo-7. get_geometry returns None for a name that it does not know
`geometrytk/lattices.py:749`, from the search. It returned `None`, and now it raises a ValueError that lists the
names. No test, a refusal.

### topo-8. The default grid gives a wrong integer when several small gaps are inside one plaquette
`topologytk/berry.py:169`, `topologytk/overlap.py:38`, `topology.py:932`, met on the way. 36 random models with
gaps of 0.01 to 0.16, against a mesh of 200x200. Wrong integers in the old code: 14 at the default `nk=10` and 6
at `nk=20`, and 11 for the Wannier winding at `nk=nt=20`. With the present criterion there is none at `nk=10`,
in a calculation of the reader. Repair: a plaquette with a phase of a state above pi/2, or an overlap along a
side below 0.7, is divided in four. The phase alone is not enough, since two cones in one plaquette have a phase
close to 0 or 2 pi. Test: `test_two_gaps_folded_onto_the_same_plaquette`

### topo-9. The invariants in 1D and the quadrupole moment are returned at a closed gap
`topology.py:116`, `:230`, `:287`, `topologytk/nestedwilson.py:33`, met on the way. `square_2OTI(delta=0.)` is
at the transition, and its quadrupole moment came out as 0. Now it raises, and so do the Berry phase, the
winding number and the Z2 invariant of a gapless chain. Test: `test_a_gapless_chain_has_no_invariant`,
`test_the_transition_has_no_quadrupole_moment`

### topo-10. topology.berry_phase is not converged at its default mesh
`topology.py:116`, noted by the search. Rice-Mele chain, dimerization 0.05 and mass 0.05: 0.691 pi at `nk=20`
for 0.711 pi at `nk=4000`. The default is `nk=60`. The error falls as 1/nk^2, and it is 2.5e-3 pi for a gap of
0.09. The notes have no test.

### topo-11. The thermal Hall conductivity of the spin waves is a few percent off at its default
`spinwavestk/topology.py:184`, noted by the search. Kagome ferromagnet, `nq=24`: 3.2 percent off at T=0.3 and
1.5 percent at T=2. With `method="derivative"`, now the default, it is converged. Test:
tests/magnon/test_magnon_thermal_hall.py, with the new default.

### topo-12. The Chern vector is returned for a Weyl semimetal
`topology.py:1172`, found by the reader. Nodes away from the planes k_i=0 gave (0,0,1), while the Chern number
of the planes changes from 1 to 0 with k3. Now it raises. The search missed none of 60 random Weyl points. Test:
`test_a_weyl_semimetal_has_no_chern_vector`

### topo-13. States with two real components give a wrong Chern number when a plaquette has a flux of exactly pi
`topologytk/berry.py:169`, found by the reader in the second round.  H = (cos kx + 0.2 cos ky + 1 - m) sz +
sin kx sy has C=0. The old code gave 1 in 15 of 36 calls. With the divided plaquettes it is 2 in 14 of 36. In
3D the Chern vector was (1,0,0), and it is (1,0,1) now, for (0,0,1). The reason: the triangle between a side
and its middle has a flux of exactly pi. The rounding can give the same sign to the two plaquettes that share
the side, and then the two do not cancel. Repair: the flux of the triangle of a side is one number, which its
two plaquettes take with opposite signs. Now there is no wrong integer in 36 calls of the grid, and in 9 of
the Wannier winding, of a k-mesh and of `"qtci"`. Test:
`test_states_with_two_real_components_have_no_chern_number`

## Responses

### h-resp-1. The KPM orbital magnetization has an absolute resolution, so its slope in the gap depends on the unit of energy
`topologytk/orbitalmagnetization.py:107`, from the search. Honeycomb island with a Haldane term, slope of M
between two Fermi levels in the gap, 13.1249 by diagonalization. The defaults gave 13.1253, 13.817, 5.576 and
1.353 for a hopping of 1, 0.1, 0.01 and 0.0027. Repair: `delta=None` is 0.01 of the largest hopping. Test:
`test_the_default_resolution_follows_the_unit_of_energy`

### h-resp-2. The docstring of kpm_chi offers an operator "density" that does not exist
`chitk/kpmchi.py:237`, from the search. The text only. The density is `None`. No test.

### h-resp-3. The split of the superfluid weight refuses the supercells of a honeycomb superconductor
`sctk/superfluidweight.py:801`, `:720`, `:765`, from the search. The 2x2 and 3x3 cells raised at every mesh. Now
they give the parts of the primitive cell to 4e-16. A sibling, `superfluid_weight_conventional_closed`, gave
0.139 for 0.177 in silence. It had no caller besides a test and is deleted. Repair: the geometric part is a sum
over pairs of bands with a smooth weight, and the conventional part comes from the bands alone. Both are on
shifted meshes that are averaged over the symmetries of the lattice. After the review: the first repair treated
an exact crossing only. A potential of 1e-3 on one site gave 0.498 at `nk=12` and 0.6215 at `nk=24` for 0.7720,
and a vacancy written as an energy of 1e6 gave a negative part. Now these are 0.7720 at `nk=24`, and the vacancy
equals the removed site. Test: `test_split_does_not_depend_on_the_cell` and
`test_split_with_a_potential_on_one_site`

### h-resp-4. The charge response of a mean field with V1 is the bare one, at another temperature than the loop
`chitk/densitychi.py:226`, `:375`, `chitk/pairchi.py:977`, from the search. Honeycomb charge order, U=1.5 and
V1=0.4, q=0, w=0: -0.96314 before, now -0.46907, the derivative of the loop. For V1=0.4 alone: -1.18637 and
-0.91251. The plasmons of a chain with V1=0.8 were an empty list, and now every sharp mode is where the TDHF has
it, to 1e-4 in ten cases. Repair: a loop with an interaction between sites goes to the pair basis, with the
Hartree and the Fock term, the temperature, the mesh and the ensemble of the loop. Test:
`test_static_charge_response_is_the_derivative_of_the_loop`

### resp-5. After h.remove_nambu() the responses miss the density interaction of the loop
`bsetk/interaction.py:6`, `:93`, found by the reader. Bichain, U=1.5 and V1=0.4, loop in the Nambu basis without
pairing: the charge response at q=1/8 was -0.25701, the bare one. Now it is -0.23278, as after the normal loop.
Repair: a Nambu loop stores its density part in another place than the exchange. `remove_nambu` and the sum of
two Hamiltonians now store the full interaction. Test: `test_response_after_removing_the_nambu_spinor`

### resp-6. The scans of the plasmons and of the magnons have an absolute window
`chitk/rpa.py:283`, `chitk/pairchi.py:862`, found by the reader. A spinless chain with V1=1.5 has a mode at
2.6147. The same Hamiltonian times 1e-3 or 1e3 gave empty arrays. Now the modes scale with the hopping to 1e-15.
The pair basis had a window of 1 t, which misses a magnon at 1.0985 in a honeycomb antiferromagnet. It is 3 t
now. Test: `test_plasmons_of_the_pair_basis`

## Folded optics and broadenings

### fold-1. The optical conductivity of a supercell with triangle is up to 45 percent too large above the van Hove energy
`conductivitytk/kubosimplex.py:1320`, `:1340`, found by the group on band touchings. Honeycomb with an imbalance
of 0.3, sigma_xx at 2.1, 2x2 cell: 0.4877, 0.44380 and 0.37331 at `nk=12`, 16 and 32. Now 0.33668 and 0.33650
for the last two, equal to the primitive cell. The reference is 0.33638. Repair: the transition energies are
interpolated inside the sectors of `tri-1`. After the review: the first version dropped the pairs of bands
between two sectors. This is right for folded momenta and wrong for a mirror, since the velocity across a ladder
joins its two sectors. The response across a ladder was 0 for 1.0659. The pairs are kept now. Test:
`test_supercell_gives_the_conductivity_of_the_primitive_cell` and `test_absorption_across_a_ladder`

### fold-2. The second harmonic of a supercell with triangle has the same error
`conductivitytk/shgsimplex.py:1363`, `:1391`, found by the group on band touchings. Component xxx at 1.0, 12
k-points per direction: -0.0023+0.0501i in the cell for -0.0085+0.0617i. Now both are equal to all printed
digits. Test: `test_supercell_gives_the_response_of_the_primitive_cell` and
`test_response_across_a_ladder_agrees_with_the_grid`

### fold-3. The anomalous Hall conductivity of a metal changes in a supercell
`topologytk/anomaloushall.py:220`, `:293`, met on the way. Haldane metal at 0.8 in a 3x3 cell: 0.492990 for
0.509967 at 12 k-points per direction. Now they are equal to 1e-15. Test:
`test_supercell_of_a_metal_gives_the_primitive_cell`

### fold-4. The default broadenings and windows of the DOS, the LDOS and the k-resolved DOS are absolute energies
`dos.py:510`, `ldos.py:300`, `kdos.py:206`, `fermisurface.py`, `kpmtk/bandwidth.py`, met on the way. With the
energies times 1e-3 and 1e3 the results are the same to 1e-13, and to 1e-9 with the KPM. After the review: a
field that is much larger than the hopping makes the KPM expansion long, 21158 polynomials for t=0.01 and a
Zeeman field of 1, and before 1850. Above 10000 there is a warning. A lattice that discretizes a continuum, with
t=1000 and levels of order one, needs `delta`, since the default hides them. Test:
`test_default_broadening_follows_the_hopping`

### fold-5. The same for the Embedding, the quasiparticle interference, the ultracell, the Kondo lattice and green_operator
`embedding.py:663`, `qpitk/tmatrix.py:91`, `ultracelltk/observables.py:41`, `kondotk/pairs.py`, `green.py:486`,
met on the way. In numbers, largest relative change with the energies times 1e-3 or 1e3: the Embedding 0.4 to
2.4, `green_operator` up to 130, the ultracell up to 3e3, the quasiparticle interference 0.85 to 1, the Kondo
lattice up to 2.7. Now all are below 1e-12, and 1e-10 with the KPM. Test: the one of `fold-4`.

### fold-6. ldos_finite and the surface KPM read the hopping from before the Hamiltonian was scaled
`ldos.py:1031`, `kdos.py:465`, met on the way. After `h*s` a multicell Hamiltonian kept its old `h.inter`, and
these two routines read it. They now ask for the Hamiltonian without the multicell form, as the 1D LDOS does.
Test: `test_the_edge_dos_of_a_rescaled_chain_has_its_own_hopping`

### fold-7. The surface KPM writes complex numbers in its file and raises on the triangular lattice
`kdos.py:459`, met on the way and found by the reader. `KDOS.OUT` of a 1D system could not be read by `loadtxt`.
The window of 4 t is smaller than the spectrum of the triangular lattice, so the call raised. The window is now
the larger of 4 t and the bound of the spectrum. Test: `test_the_window_of_the_surface_dos_holds_the_spectrum`

## Order of operations

### h-order-1. The spin Berry curvature changes, also in sign, with the choice of the lattice vectors
`topologytk/green.py:533`, `topologytk/operatorberry.py:41`, from the search. Honeycomb with Kane-Mele, Rashba,
imbalance and a tilted exchange, first band at one k-point: -2.3703, 1.5910, -0.2590 and -4.1365 for four
choices of the lattice vectors of the same crystal. A Cartesian sum by hand gives -0.3896 for all. Now the
operator equals this sum in every cell, to 3e-11. Repair: the mean of the two terms where the spin current
replaces the velocity along the first and along the second lattice vector. When the spin is conserved the two
are equal, and nothing changes. Test: `test_the_spin_curvature_does_not_depend_on_the_lattice_vectors`

### h-order-2. The difference 2*h-h of a mean field keeps the interaction of 2*h
`algebratk/hamiltonianalgebra.py:9`, `algebratk/loopterms.py:91`, from the search. Honeycomb antiferromagnet,
U=4: the matrices of `2*h-h` are the ones of `h`, and its interaction was twice as large. The Goldstone residual
was 0.59180 for 8.3e-11, and the lowest magnon was at -0.984 instead of 0. Now the interaction, the filling and
the mesh are the ones of `h`. Repair: a sum is a list of terms, each with its weight and the state of its loop.
The difference of two different loops is the state of no loop, and it shows no interaction. Test:
`test_a_combination_that_gives_back_a_mean_field_keeps_its_goldstone_mode`

### h-order-3. A partly filled level loses its charge when the electron-hole degree of freedom is added
`temperaturetk/occupations.py:212`, `spectrum.py:763`, `vev.py:146`, from the search. Square lattice,
`set_filling(.3,nk=8)`, then `setup_nambu_spinor()`: `get_filling` gave 0.28125 and `get_vev` 0.328125. Now the
filling, the density matrix, the magnetization and the energy equal the ones of the normal state to 1e-16, at
T=0 and T>0. Repair: a Nambu Hamiltonian without pairing takes the occupations of its electron block. Test:
`test_the_electron_hole_doubling_keeps_a_partly_filled_level`

### order-4. An Embedding leaves out the changed hoppings between cells of the defect Hamiltonian, without a word
`embedding.py:19`, seen by the search. Only the matrix of the cell is used, as the guide says, and a changed
bond to the next cell was dropped. Now a relative difference above 1e-8 raises a ValueError that asks for a
larger cell. Test: `test_a_defect_that_changes_the_bonds_between_cells_is_refused`

### order-5. The Berry curvature from the Green's function is zero with a very high or very deep level, and has no meaning in a metal
`topologytk/green.py:139`, `:171`, `:331`, found by the group on mean field and by the author. Haldane model
with one empty site at 1e6, the curvature at one k-point was 0.000000 for 3.528. A Haldane model in an exchange
field of 1.0, `h.get_chern(mode="Green")` at `nk=20` and 40: -34.05 and -8.15 before, now 0.596 and 0.512.
Repair: a Hermitian Hamiltonian has no energy integral any more, it takes the closed form with smooth
denominators. For a non-Hermitian one the integral is split next to the Fermi energy and ends in the middle of
the gap at each k. The reader compared 274 k-points of 11 models with a sum over residues, and the worst
relative error is 3e-5. Test: `test_a_level_far_away_does_not_change_the_energy_contour` and
`test_levels_that_cross_the_fermi_energy_do_not_enter_the_curvature`

### order-6. The average of two loops at one temperature is at half of it
`algebratk/loopterms.py:107`, found by the reader. `.5*h+.5*h` of an antiferromagnet at T=0.3 has the matrices
of `h`, and it was at T=0.15, with a moment of -0.664682 for -0.661069. Now it is at 0.3. Repair: see "Choices,
with their reasons". Test: `test_a_combination_that_gives_back_a_mean_field_keeps_its_goldstone_mode`
