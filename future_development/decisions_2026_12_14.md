# The decisions of 14 December 2026, as built

On 14 December 2026 the maintainer took five decisions that settle most of the open
choices, recorded in `open_items.md`, "Five decisions that settle most of the rest". In
this record we see what was built for decisions 1 to 4 the same day, what was
measured, and what is left. Each decision went to its own agent on its own branch. The
branches were merged into master as 63e1399d (decision 4), 0bad1d55 (decision 1),
d8b74d42 (decision 3) and 85d97c8c (decision 2). Two conflicts in the defaults of the pair
route were resolved by keeping both changes: the k-mesh of the loop and the grid from zero
of the pole search. The whole suite on d8b74d42 gave 1417 passed and 3 skipped on a
cluster node, apart from the test that reads `README.md`, which the launcher does not copy
and which passes locally. Decision 5 leaves everything until a user project asks.

## Decision 1: the k-mesh and the record of the loop

Commits f98c3f99, 519259b3, 3b079189, aae2c968, fd4a9623, 774cc24f and 4a9caec0.

- **The mesh.** A response dressed on a converged mean field takes `nk` from the loop
  (`h.nk`) when `nk` is not given, and refuses another `nk` with a `ValueError`
  (`chitk.channelchi.loop_nk`). The mesh is compared per periodic direction, and 0D is
  exempt. This covers the site and channel RPA, the pair-basis ladder (the `pairchi`
  functions, whose defaults are None), the magnon scans, `get_iets_ldos` and
  `get_qdos_iets` when they dress the response, and the TDHF magnons (`magnon_problems`,
  `goldstone_residual`). A Hamiltonian that comes from no loop keeps the old default of
  each routine. A state from a loop that has no mesh any more is refused for any `nk`: a
  supercell whose repetitions do not divide the `nk` of the loop, a supercell that is not
  diagonal, a ribbon from `bulk2ribbon`. Before, such a state ran on nk=60 at the
  temperature of the loop. The suite shows that this refusal does not fire where it
  should not, but no test exercises it.
- **The integration.** The response stays the grid sum. A triangle loop is not mapped
  onto `integration="triangle"` of the bubble, since `nambu_generalized_rpa.md` measured
  that quadrature as the derivative of no loop.
- **The record.** It says what the state is: `h.condensate` and `h.energy_cut`, written at
  the end of every engine by `scftk.superscf.record_loop_state`, with no dense copy of a
  sparse Hamiltonian. `require_grid_sum` serves a gap set by hand after a Nambu loop that
  ended without a condensate, and the ultracell without a cut. It refuses a condensate
  from "triangle", "qtci" or "kpm", and the ultracell with a cut. A normal state from any
  loop is served.
- **The Kondo moments.** `moment_spinchi` reads the temperature of the loop through
  `mean_field_temperature`. Its `nk` stays 60, by entry 4 of `open_items.md`.
- **Left out of the mesh rule.** The spinon saddle (`site_spin_vertex`), the bare
  responses (`RPA=False`), `get_rpa_kernel_poles`, which takes a V of the call,
  `kernelchern`, `responsewinding`, the excitons and the BSE.

Measured on the ferromagnetic chain (U=4, onsite 1.0, nk=40, `fermi=0.`, loop tolerance
1e-11): the residual of 1 - chi0 V on the generator of the spin rotation is 2.1e-12 on
the mesh of the loop and 4.3e-4 on nk=60 at T=0.1, and 7.7e-13 and 2.4e-2 at T=0.02. A
gap of 0.1 set by hand after a Nambu triangle loop with no condensate is served, with
|chi_nn(q=0)| of 0.0128 and 0.0153 at w=0.02 and 0.3. On the Kondo chain of the guide,
the magnon of the moments is at 3.47 and 1.95 at the loop temperature T=0.02, the same as
at T=delta=0.05.

Tests: `test_magnet_response_takes_the_mesh_of_its_loop` is new.
`test_superconductor_response_needs_the_sum_of_its_loop` gained the order where the
spinor is created before the loop. `test_nambu_mean_field_every_state_is_the_supercell`
gained the ultracell without a cut against "ed" at q=1/2 and w=0.3, and the refusal of
the paired state with a cut. All three fail on eb0f2ad5. The snippets of the guide, the
figure scripts `spin_rpa.py` and `spin_magnons.py`, the Lieb example of the README,
notebook 09 and `test_kernel_chern.py` were put on one mesh for the loop and its
response.

## Decision 3: repairs that change a sign or a number

**The handedness (5fa5f4e9).** The search of `supercell.target_angle_volume` keeps only
matrices with a positive determinant, so a supercell has the orientation of the cell it
is built from. Every 2D factory is right-handed, so every searched cell is right-handed
too. The condition does not depend on the frame, so a 2D cell tilted in 3D behaves the
same. The 3D factories, of which diamond and pyrochlore are left-handed, are not touched,
since the search is 2D only. The cells that changed:

- `honeycomb_lattice(n)`, `triangular_lattice(n)` and `kagome_lattice(n)` for n=4, 7, 9, 13;
- the sqrt(7) supercell of the honeycomb, triangular, kagome, square and Lieb lattices;
- the sqrt(3) supercell of the square and Lieb lattices;
- the orthogonal cell of the triangular lattice, and so `specialhamiltonian.flux2d` on it;
- every twisted multilayer.

On these cells `get_chern` and the Bott index change sign and equal the primitive cell
now. On the Haldane model with t2=0.1, `honeycomb_lattice(4)` and (7),
`g.get_supercell(np.sqrt(7))` and `h.get_supercell(np.sqrt(7))` go from -1 to +1, the Bott
index of the n=4 cell from -1 to +1, and `twisted_bilayer(1)` with decoupled layers from
-2 to +2. The Hall conductivity stays +1 and +2. The primitive cell and n=3 stay +1. A
changed cell keeps a1 and both lengths. On the hexagonal lattices a2 is mirrored. On the
square and Lieb lattices a2 is reversed, so the angle goes from 71.6 to 108.4 degrees
(sqrt 3) and from 81.9 to 98.1 degrees (sqrt 7).

The twisted builders relied on the left-handed pair. Their supercell
`[[m0,m0+r],[-m0-r,2m0+r]]` with the clockwise `rotate_layer` gives a periodic layer
only on a layer cell with a1 x a2 along -z. So `twisted_layer_cell` asks the search for
that pair through the keyword `orientation=-1`, and the three builders
(`twisted_multilayer`, `generalized_twisted_multilayer`, `twisted_multimultilayer`)
relabel the finished cell to (a1, a1 - a2) and move each site into it by a lattice
vector. On eight twisted cells the positions differ from eb0f2ad5 by lattice vectors to
1e-10, with the same order of the sites. A first design rebuilt the layers on a
right-handed cell and changed the interlayer registry of the double bilayer and of the
generalized builder, so it was dropped.

The default k-path of these cells is the mirror image of the old one, so the angle of
the in-plane field in `tests/moire/test_tbg_inplane_bfield_bands.py` and in
`examples/2d/tbg_inplane_b` goes from 0.828 to 0.172. Of the two Berry map examples,
`berry_valley_map_tbg` changes sign exactly. `berry_map_tbg` changes sign, with the
sorted values equal to minus the old ones to 7e-3 on a maximum of 0.28, and this 3% was
not looked into. Tests: `tests/geometry/test_lattice_handedness.py`, rewritten, and
`tests/moire/test_twisted_cell_periodic.py`, new, which counts the bonds of every layer
through the boundary of the cell.

**The shift (d7d25977).** `Geometry.shift(r0)` rebuilds the positions from the wrapped
fractional coordinates without recentering, through `fractional2real(center=False)`.
The default of `fractional2real` is unchanged. Every site ends at r - r0 up to a lattice
vector, with fractional coordinates between -1/2 and 1/2. On the honeycomb lattice a
shift by (0.3, 0.1, 0) left the positions unchanged before, and now gives (-0.8, -0.1)
and (0.2, -0.1). Mode "th" of `decorated_triangular` calls `g.shift(g.r[2])`, so site 2
sits at the origin. Before, the potential sat on site 1 by an accident of the wrapping.
The onsite energies go from (t2, t1, t2) to (t2, t2, t1), and the spectrum is the same to
1e-8 at two k-points, since the three sites are equivalent. Test:
`tests/geometry/test_shift_periodic.py`, with the positions after a shift and the
placement of mode "th": site 2 at the origin, decoupled at t1=0, and the honeycomb bands
of the other two sites at Gamma and K.

**The grids (d633ef1d).** The default grid of `pair_rpa_poles` is 100 points from 0 to
1, and that of `get_magnon_bands(method="rpa")` with an interaction between sites is 100
points from 0 to 3. The response functions of the pair route keep -3 to 3, since they
have no channel, and the site route is unchanged. On the Lieb ferrimagnet (U=3, nk=6) at
Q=0 in the acoustic channel, the poles were -0.906, 0 and 0.725 and are 0 and 0.725 now,
and the exchange channel gives 0.906 alone. On the honeycomb antiferromagnet with U and
V1 each magnon comes once, and not at plus and minus its energy. A magnon at negative
energy, the sign of an unstable state (-0.39 at q=1/4 on the saturated chain), no
longer shows with the default grid, and the docstrings say so. The Goldstone zero of the
ferrimagnet sits at +0.9 delta^2, so a grid from zero finds it; that this sign is
general was not shown. A guard point below zero was tried and removed, since the
exchange channel then showed the image of the Goldstone mode at Q=0. Tests in
`tests/chi/test_pair_tdhf_channels.py` and `tests/chi/test_pair_magnon_sectors.py`.

The whole suite of the branch passed on a cluster node, 1417 passed and 3 skipped, and of
the 42 examples that call the changed routines 38 exit 0 and 4 time out at 330 s, the same
4 as on eb0f2ad5 (`fermi_surface_tbg`, `kdos_tbg`, `scf_twisted_bilayer_graphene`,
`twisted_hybrid`).

## Decision 4: choices that change only the speed

All timings at four threads, the old tree against the new one in the same job, the
minimum of three runs.

**The triangle `get_dm` with several directions (7cf42c3a).** The contraction alone, one
product per direction against one projector for all, in ms:

| cell | D=1 | D=2 | D=3 | D=5 | D=9 |
|---|---|---|---|---|---|
| square spinful, n=2, nk=192 | 4.3 / 10.7 | 8.7 / 11.9 | 13.8 / 13.1 | 23.6 / 15.6 | 44.3 / 20.8 |
| square 2x2 spinful, n=8, nk=96 | 7.2 / 11.2 | 14.1 / 11.4 | 21.9 / 11.9 | 36.1 / 12.2 | 62.6 / 14.0 |
| honeycomb 3x3 spinful, n=36, nk=48 | 44.8 / 43.0 | 75.8 / 44.9 | 106 / 44.9 | 169 / 45.0 | 295 / 46.9 |
| square 6x6 spinful, n=72, nk=32 | 77 / 57 | 178 / 68 | 265 / 67 | 444 / 67 | 801 / 68 |

The two routes agree to 1e-14, and at one BLAS thread the picture is the same. The
projector wins from two directions at n of 8 or more, up to 12 times. With one direction
the product per direction is 2.5 and 1.6 times faster at n=2 and 8, the same at n=36 and
1.35 times slower at n=72. So the branch on one direction stays, and only its comment
changed to these numbers.

**The shift of the iterative BSE (0d613b6f).** `shift=None` is the default. The first
chunk of LOBPCG uses 0.1 of the spread of the diagonal, and every later chunk uses
min(d) - e[-1], the binding energy of the highest wanted exciton from the Ritz values of
the chunk before, with a floor of 0.01 of the spread. A bound state gets the Davidson
shift at its own energy, and states in the continuum get the floor. A number for `shift`
is still a fixed fraction. A first form that started at the floor lost 2.2 times on a
lone bound state, which converges in the first chunk.

| case | old (0.1) | new (None) | fixed 0.01 |
|---|---|---|---|
| spinless chain nk=4096 neig=4, Q=0 | 3.34 s | 1.25 s | 1.17 s |
| same, Q=(0.05,0,0) | 3.89 s | 1.31 s | 1.30 s |
| spinless honeycomb, Coulomb tail, nk=96, neig=4 | 1.90 s | 0.97 s | 0.88 s |
| spinful honeycomb, U and tail, nk=48, neig=4 | 1.12 s | 0.86 s | 0.60 s |
| Rashba chain with exchange, nk=512, neig=6 | 1.58 s | 0.67 s | 0.40 s |
| spinless chain nk=4096 neig=1 | 0.13 s | 0.13 s | 0.28 s |
| spinless chain nk=1024 neig=1, Q=0 | 0.04 s | 0.04 s | 0.09 s |
| spinful chain, fourfold bound state, nk=1024, neig=4 | 0.31 s | 0.30 s | 0.32 s |
| weak honeycomb, V1=0.05, nk=48, neig=1 | 0.05 s | 0.04 s | 0.03 s |
| spinless chain nk=65536 neig=1 | 2.23 s | 2.23 s | 4.96 s |
| spinless chain nk=65536 neig=4 | 84.9 s | 85.9 s | not run |

The energies are the same to the ten digits printed, and at nk=65536 with neig=4 they
differ by 4e-10, where the levels of the continuum are 1e-9 apart. The warnings at 15 s
and 181 s of `bse_excitons.md` did not reproduce on the old tree here. No case covers a
lone bound state that needs more than the first chunk.

**The pairing registry on arrays (4a892ee5, entry 20 of `open_items.md`).** Each builder
of the registry in `sctk/pairing.py` returns weights(R1,R2) of shape (P,2,2), each with
its own distance window and order of operations. `pairing_block` evaluates a whole cell
at once through a `batch` attribute of the function that `pairing_generator` returns, and
that function still takes one pair. A d-vector or an amplitude given as a function, the
sublattice modes and a callable `mode` still go pair by pair. The Hamiltonians are the
same bit for bit over 504 builds (every mode on honeycomb, 2x2 square, triangular,
chain, kagome and a honeycomb island, with the same 180 refusals). `add_pairing` on a
honeycomb cell of 3200 spinful sparse sites:

| case | old | new |
|---|---|---|
| s-wave | 0.225 s | 0.081 s |
| dx2y2 | 0.356 s | 0.090 s |
| p-wave, constant d | 0.352 s | 0.096 s |
| s-wave, callable delta | 0.230 s | 0.089 s |
| callable mode | 0.156 s | 0.153 s |

**A cutoff for the classical spin tensors (e5e1a14e, entry 21).** `add_tensor` and
`add_tensor_2d` take `cutoff=None`. With a number, the pairs at most that far apart are
found in one array operation, in the order of the loop, and the function of the user is
called only on them. On a triangular cell of 196 spins with the Heisenberg function,
`add_tensor_2d` takes 5.47 s before, 4.12 s with `cutoff=None` and 0.031 s with
`cutoff=1.5`, and `add_tensor` 0.46, 0.46 and 0.018 s, with the same pairs and tensors.
The test is `test_a_cutoff_beyond_the_range_of_the_coupling_keeps_every_pair`.

The route of the response in time against the pair loop is not built, so it was not part
of this work.

## Decision 2: the loop follows its guess

Commits 7a0520bc, c9b4dfd5, b4dce8ab, fca83708 and c06651ea.

The docstrings of `VJinteraction`, `Vinteraction` and `Vinteraction_kpm` and the
mean-field page of the guide say that the loop converges to the stationary point its
guess leads to, that a guess that keeps a symmetry can end on the symmetric saddle, and
that the default random Hermitian guess breaks the spin rotation and the symmetries
inside the cell, but not the translations of the cell.

Of the comparisons between engines in `tests/scf`, `tests/ultracell` and the jax tests,
only the fractional-filling test of the 66-state flake
(`test_the_two_engines_hold_the_requested_charge`) started from a symmetric guess. It now
starts from an exchange field of 0.3 on one site and reaches the broken state at
-25.632806 in 773 iterations at mix=1.0 and tol=1e-6, against -25.562054 from the
symmetric guess. At a loose tol of 2.6e-3 the exact loop can stop on the soft mode at
-25.6015, so it runs at 1e-6. The KPM loop at 400 polynomials, seeded with the exact
field, holds 16.499994 electrons and is 8.4e-4 from the exact energy at tol=1e-3. From the
broken guess itself the KPM loop took 439 iterations and 63 s at tol=1e-3 and did not
converge at 1e-5, which is entry 1 of `open_items.md`.

The magnon fixture of `tests/chi/test_pair_tdhf_channels.py` is the chain with U=10 and
J1=-1 at half filling, nk=6. A TDHF scan at nk=6 on 25 points from q=0 to 1/2 gives:

| chain at half filling | q=0 | q=1/4 | q=1/2 |
|---|---|---|---|
| U=10 | 0 | -0.392 | -0.771 |
| U=10, J1=-1 | 0 (residual 1.5e-16) | 0.598 | 1.128 |

J1=-0.5, and U=6 with J1=-1, are stable too. Chains off half filling are metals, which the
pair basis refuses on a partly filled level. The new test
`test_the_routes_agree_on_a_ferromagnet` compares the acoustic magnon of the two routes
at q=1/4, 0.5982.

`kondo_spectrum` takes the mesh of the loop through `loop_nk(h,nk,20)`, and a Hamiltonian
from no loop keeps 20. The guide snippet, `examples/spinon/kondo_spectrum`, notebook 24 and
the zero-bias test read on a finer mesh than their loop, and now converge their loops on
the mesh they read, nk=400 (nk=200 in the test). The numbers of the guide are the same to
the printed digits, except the hopping between isolated trimers, 1.5e-5 instead of 2e-4.

On the final tree `tests/scf`, `chi`, `kondolattice`, `kondotunneling`, `magnon` and
`ultracell` gave 426 passed and 14 skipped on a cluster node.

## The leftovers of entry 30, 17 December 2026

Four items of entry 30 of `open_items.md` were closed on 17 December 2026. Three are repairs
and one is a trace with no bug.

**The double bilayer with the first layer rotated.** `twisted_multimultilayer` took the
lattice vectors of the finished cell from its first layer. `rotate_layer` turns the lattice
vectors of a rotated layer too, while it folds the sites back into the unrotated cell. So
with `rot=[1,0]`, the default, the cell was the rotated one and the layers had broken bonds:
at m0=1, 2 to 28 sites of 28 had 1 to 5 first neighbors in their layer instead of 3. With
`rot=[0,1]` the first layer is not rotated, which is why it was right. The cell now comes
from an unrotated supercell, and every site has 3 neighbors in both orders, for the
honeycomb layers and for `[["AB","BA"],rot]`. The double bilayer case of
`tests/moire/test_twisted_cell_periodic.py` now rotates the first layer.

**Mode "tri" of `decorated_triangular`, removed.** It centered the cell on the centroid of
its three sites. That point is a hollow of the triangular lattice, and a threefold rotation
about it maps each site onto the next one. So a threefold potential takes the same value on
the three sites, and only the bonds could tell the triangles apart. Before the refusal of
13 December 2026 (8f0ab19d), the rescaling turned rounding noise into the amplitude, and
the threshold then decided the Hamiltonian. The maintainer chose to remove the mode.

**The mesh and the temperature of two readouts.** The maintainer chose these on
17 December 2026. `get_cotunneling_didv` of the Kondo lattice reads by default on the k-mesh
and at the temperature of its loop (`h.nk`, `h.temperature`), and 20 and T=0 for a
Hamiltonian from no loop. Another `nk` or `T` is read as given, since dI/dV is a density of
states of the converged H(k), with no zero mode that ties it to the mesh of the loop. The
guide, notebook 24, the example and the tests all pass `nk` and `T`, so their numbers do not
move. A default call now has the thermal broadening of the loop, T=2e-2 by default. The
dressed spin response of the bond spinon saddle (`site_spin_vertex`: `get_spinchi_full`
with `RPA=True`, `get_rpa_stiffness`, the site route of the IETS) reads by default on the
mesh of its loop too, and keeps another `nk`
(`chitk.channelchi.default_loop_mesh_kwargs`). The callers in the guide, the figures, the
examples and the tests pass `nk`, so their numbers do not move.

**The shift of `tbg_frustrated`, traced: no bug.** The example gives the spin spiral
`qspiral=[1/3,1/3]` and the shift `a2/4+a1/8` in units of the lattice vectors. Decision 3
made the old a2 into a1-a2 of the new cell, so the same numbers now name another
wavevector and another shift. Rewritten in the new basis, `[1/3,0]` and `3a1/8-a2/4`, the
spectrum at three k-points agrees with the tree before decision 3 (0bad1d55) to 1e-14. With
the old numbers it differs by up to 0.26. The spiral is added with a Zeeman field of zero,
so it is a gauge that shifts the two spins by plus and minus q/2 in k, and the spectrum on
the full 6x6 mesh agrees to 1e-14 even with the old numbers. The example was left as it is.

**The 3% of `berry_map_tbg`, a wrong number of the valley Berry density.** The spectra of
the two cells agree to 2e-14 and the Berry density without an operator is minus the old one
on every site to 1e-7. With `operator="valley"` it was not: the sum over the sites went from
-0.0155 to -0.112. The reason is the gauge. `berry_green_rmap_kpoint` and the two routes of
`dOmega_dE` build the Green's function in the canonical Bloch gauge, where the phase of an
orbital comes from the position of its site. The valley operator came in the gauge of
`h.get_hk_gen()`, where the phase comes from the cell the site sits in. The valley
operator is a second-neighbor hopping, so in that gauge it changes when a site is folded
into another cell, and the product of the two depended on the choice of the cell. On a 2x2
supercell of the gapped honeycomb (mass 0.3, k=(0.1,0.27), energy 0, delta=0.05) the old
code gave values from -0.25 to 0.20, with both signs on one sublattice, where translation
symmetry asks for one value per sublattice. The operator is now moved to the canonical
gauge, U^dagger O U (`topologytk.green.canonical_operator`). The density is then -0.0482 and
+0.0482 on the two sublattices, and the same when a site is moved by a lattice vector. With
the repair in both trees, the map of the twisted bilayer of m0=9 is minus the old one on
every site to 6e-8, the rounding of the K point, and the minus sign is the orientation of
the cell, as for `get_chern`. An operator that is diagonal in the sites (sz, a layer)
commutes with U and gives the same numbers as before. The same repair reaches
`topology.chern_density` with an operator. No guide page, notebook or figure uses it, and
only the example `berry_map_tbg` uses the valley map. Test:
`test_valley_berry_density_does_not_depend_on_the_cell` in
`tests/topology/test_berry_valley.py`.

Left in entry 30: the BLAS threads of the triangle `get_dm`, the time of `add_pairing` on 800
dense sites, the mesh of a qtci loop rounded to 2^R, and the figures `spin_rpa` and
`spin_magnons` with their readings on the old meshes.
