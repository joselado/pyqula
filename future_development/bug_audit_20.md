# The twentieth sweep: a hunt with fifty readers, and two defaults, 27 December 2026

On the morning of 27 December 2026 fifty agents looked for bugs, 38 that searched and 12 that checked what the
first ones had found. Each of the 38 took one part of the package and compared its numbers with a reference
that does not share the code: an analytic limit, a sum rule, a sum written by hand, a supercell, another unit
of energy. They reported 30 findings, and the checkers confirmed all of them with their own scripts. One was
already recorded as an open choice (`add_kekule` on a cell without its period). None came from the nineteenth
sweep.

The 29 others are repaired here, together with two defaults that the checkers had met on the way, the DOS of a
chain and the moment of an ultracell. So there are 31 repairs, and a few more that came out of the second
readings. They are in five groups: topology, optics and response functions, mean-field states, transport, and
geometries and model builders.

Each patch was read by an agent that did not write it. The reader found something to correct in every group,
and the corrections were read again. The entries below give the final numbers, and they say where a first
version of the repair was wrong, since the same error can be made again.

The runs were small, on a machine loaded with other jobs, so a time below is only an indication.

## What users will see

Numbers that change with the default options:
- The Chern number, the Wannier winding, the Z2 invariant and the spin Chern number of a system with a small
  gap. The default could give 1 for a trivial superconductor.
- The mean of the map of the Berry curvature on a hexagonal lattice with an even `nk`, which is now the Chern
  number.
- The density of states. With `nk` alone the width is the one that the mesh resolves, 0.099t for a chain and
  0.10t for the triangular lattice at `nk=100`, where it was 0.05t. With `delta` alone the mesh follows, so a
  small `delta` costs more. The curve of a chain had an error of 17 percent, and it has 1.4 percent.
- The second harmonic, the shift and the injection current, on a mesh 5 times larger in 1D and 8.4 times in 2D.
- The default broadening of the optical and magnetic responses, in units of the largest hopping. For a hopping
  of one nothing changes.
- The longitudinal DC conductivity with the KPM, which was 1.5 to 2.9 times too large for a clean metal.
- The excitons of a mean field, on the mesh of its loop.
- The energy of a mean field with the Nambu spinor at T>0, by up to 1e-3 when the pairing is zero.
- The moment of a metal in an ultracell.
- The thermal dI/dV of a junction between superconductors close to zero bias, which was zero.
- `h.get_tails()`, by 1 to 4 percent at the end of a chain, and the surface DOS of the KPM, which counts the
  orbitals of its region.
- `add_haldane` with a strength per site, and the energy of an alloy with a small cell.

Letters: in `BANDLINES.OUT` the corners K and K' of the default path are exchanged. The path and the energies
are the same.

Calls that raise now:
- a high order of the nonlinear Drude response that does not converge with the mesh at a band touching, and a
  Laurent coefficient that is not resolved
- a DOS whose `delta` asks for more than 1e8 k-points when `nk` is not given
- a thermal current at a voltage that needs more than 5000 sidebands, or 40 with a central region
- a KPM DC conductivity with `kernel="lorentz"` and `lorentz_lambda` below 1.705
- the magnons after a loop with `integration="qtci"`, when `nk` is not the power of two that the loop used
- the excitons without `nk`, for a ribbon cut from a converged bulk and for a supercell that does not fit the
  mesh of the loop, as five cells after `nk=6`
- `g.set_finite(periodic=True)`, twisted layers with different lattices, a strength per site with the wrong
  shape, an alloy with more shells than there are within the cutoff

Calls that are slower: the thermal dI/dV at zero bias (about 5 times), the nonlinear optics at the default
mesh, the DOS with a small `delta`, `u.get_dos()` and `u.get_ldos()` of a small ultracell, the excitons after
a loop with a large `nk`, and the default Chern number (about 2 times the diagonalizations).

## Choices, with their reasons

- **The DOS keeps `nk` times `delta` fixed, with the velocity of the bands.** The other way was to keep 0.05t
  with `nk` alone, and to make it wider only where the curve shows the mesh. That rule gives the same width in
  the cases that matter. The constant is 7 in 1D and 5 in 2D and 3D, for an error of about 1 percent.
- **The excitonic optics does not take the mesh of the loop.** The rule is that a response takes `nk` from the
  loop, and the exciton energies do. A spectrum needs a mesh that resolves `delta`. After a loop at the
  default nk=8 the optical conductivity of a gapped honeycomb layer would have an error of 111 percent of the
  maximum, and it has 18 percent at `nk=20`.
- **The excitons accept another `nk`, and the magnons do not.** A Wannier exciton converges with a finer mesh
  than a gapped mean field needs.
- **A nonlinear response next to a band touching is judged by the change with the mesh.** The share of the sum
  that sits at the touching is only the suspicion.
- **The letters of the default path moved, and not the path**, so every array of a default path is the one of
  before.
- **The nonlinear optics takes the mesh of the linear one**, although it costs more than three times. The
  errors were 16 to 89 percent in 2D.
- **The valley operator is -1 at K on the buckled honeycomb lattice**, the opposite of the flat one. The
  letter comes from the reciprocal vectors and the sign from the two sublattices. This was so before, and it
  is left.

## What stays open

Limits of the repairs:
- A gap or an avoided crossing that the mesh does not resolve can still give a wrong high order of the
  nonlinear Drude response, without a message. A chain with a gap of 0.2 gives 9.7e4 at nk=100 for 2.2e4 at
  order 5. The docstring says it.
- The default shift current of a metallic magnet in 2D is still off by 16 percent.
- `optical_conductivity(integration="kpm")` at zero frequency keeps the height of the Jackson line, 1.5 to 2.9
  times D/delta. The repair of the DC conductivity would break its sum rule by up to 14 percent.
- The thermal dI/dV with a central region is slow at a small bias, 2 to 6 minutes for one current. A recursive
  solution over the sidebands would remove the limit of 40, since only the last bond joins two of them. Two
  different gaps with `delta=1e-6` are slow too.
- An atomic map of the LDOS with a small `delta` and no `nk` shows its mesh.
- The Fermi surface maps have their own width, 6t/`nk`, which was not studied. `dos_ewindow(use_green=False)`
  keeps nk=300.
- A Nambu loop with `integration="qtci"` in a metal does not converge, before and now.
- A d-wave state with a node exactly on the Fermi level was not reached in the checks of the Nambu energy.

Met by the readers and not repaired:
- A Nambu loop of the square lattice with Zeeman 0.3, Rashba 0.2, U=1, V1=0.3 and filling 0.4 does not
  converge at the default temperature, and raises. The normal loop converges.
- `add_kekule` and `add_chiral_kekule` on a cell without the period of the pattern change an incomplete set of
  bonds without a message.
- `swaveA` and `swaveB` on a lattice with three sublattices take the labels +1 and -1, so on the kagome
  lattice `swaveB` adds nothing.
- `topology.chern_density` with its default energies has a step larger than its default width, and its
  cumulative integral is wrong by a factor of two at nk=10.
- `HT.write_heff()` before an effective Hamiltonian is computed ends in an AttributeError.
- `chitk/rpa.py` raises a TypeError when `mode` is given. `DEGENERATE_TOL` of `chitk/chiAB.py` and the default
  `delta` of `bsetk/spectral.py`, `bsetk/realspace.py` and `kondotk/spinonchi.py` are absolute energies.
- The cache of the selfenergies in `keldyshtk/current.py` rounds the energy to 1e-10 in absolute units.
- `g.get_supercell(n)` with an even n moves the origin by half a cell, so a function of the position made for
  the primitive cell is displaced there.
- A sheared cell of the honeycomb lattice is refused by the twisted multilayers, although it is the same
  lattice.
- The flower island of a buckled honeycomb lattice has 84 and 91 sites in its two sublattices for r=8.
- `documentation/guide/pseudofermions.md` with its figure and two examples call (1/3,1/3) K. The energies are
  the same at both corners there.

Not run: the GPU routes, and timings on an idle machine.

## Tests

The suite has 2325 tests, 62 more than before this sweep, and all of them pass on the final code. It ran in 88
parts with two threads per process. The comparison of thread counts and the example `1d/rpa` need more than
two threads, and they ran alone with six. All 326 quick examples of `examples/` run (`PYQULA_FULL_SUITE=1`),
and so do the snippets of the documentation. No timing was taken, and nothing ran on a GPU.

The new tests were run on the code of before, and the ones that are written for a wrong number of that code
fail there. Some guard other things and pass on both, as the one of the metal pocket.
`test_map_is_the_kubo_curvature` holds the units and the sign of the map.
`test_the_energy_integral_does_not_depend_on_the_first_sidebands` is for an error of the first version of our
own repair, and it fails on that version. Two cases of the flat lattices are in the same test as a case that
fails.

One trap in this check: a test that is started by its path from another copy of the repository takes the
source of that copy, since `pythonpath = src` is read there. Then it passes on "the old code" without having
seen it. The test and `tests/conftest.py` have to be copied out first.

`test_berry_curvature_distinct_corners.py` is removed with the function that it tested.

## Topology

### gap-berry-1. The default Chern number is wrong when a small gap sits in the middle of a plaquette

`h.get_chern()` at its default `nk=10` gave 1 for a trivial Rashba superconductor on the square lattice
(onsite 3, Rashba 0.3, exchange 1.0, s-wave pairing 0.3), where the smallest gap is at the M point. A
plaquette was divided only when the states at its corners looked unresolved. With M in the middle the four
corners are related by the rotation of the lattice, the overlaps are 0.8 to 0.9, and the curvature inside is
not seen.

The search of the smallest direct gap already ran before every invariant. It now returns all the minima that
it finds, each with a radius, the gap over the largest slope. A plaquette that holds a minimum is divided
until it is smaller than this radius. To divide every plaquette once was not chosen, since it only moves the
failure to a smaller gap, for four times the cost.

The first version was right on 480 random models, and the reader broke it with one more family: a small
topological gap behind two flat levels that are closer to zero. There the search sees only the flat levels. So
it takes also the minima of the gaps E(nocc+j)-E(nocc-1-j) between levels farther from the Fermi energy.

| route | wrong before | wrong now | diagonalizations before | now |
|---|---|---|---|---|
| `h.get_chern()`, nk=10 | 38 of 360 | 0 of 480 | 1139 | 2132 |
| nk=20 | 18 of 360 | 0 of 480 | 2057 | 2273 |
| `wannier_winding` | 5 of 360 | 0 of 480 | 5945 | 6537 |
| behind flat levels, nk=10 | 23 of 600 | 0 of 600 | 193 | 1353 |

The reference is the sign of the gap at each momentum where it can close, and a link sum written by hand on a
mesh that is dense at the minima. The same search serves the Z2 invariant in 2D and 3D, the Chern vector, the
sectors of an operator, the spin and the mirror Chern number, and `integration="qtci"`. The split by the sign
of an operator needs in addition the maxima of the quantum metric of its states.

The last reading broke it once more, with two different numbers of points per direction. A superconductor with
the Fermi line next to M gave 1 for 0 at nk=[20,45], in 4 of 336 models, because the descent from M falls to
the Fermi line. So the momenta with components 0 and 1/2 are always in the list, with their own gap.

It is a search and not a proof. Behind several flat levels a touching point is rarely missed, in 11 of 1600
semimetals, and then there is an integer in place of the error. A minimum that is narrower than the 14 points
per direction where the search starts, and hidden inside a lower valley, can still be missed. The number of
points has to be even, so that (1/2,1/2) is one of them.

Price: about two times the diagonalizations at the default. A pairing of 0.001 on the triangular lattice goes
from 3312 to 15136, or 0.5 s. The worst case that was found is a Chern insulator next to 12 pairs of weakly
dispersing levels, 854 to 33427, from 0.1 to 6.7 s. To start the wider gaps only at the valleys of the mesh
would give 7077, but it misses 62 of the 1600 touching points in place of 11.

Tests: three in `tests/topology/test_direct_gap.py`.

### gap-flat. An insulator whose smallest direct gap is flat is refused

This one was met by the reader. A Haldane layer next to two decoupled levels at +-0.1 raised "they touch at
k=[nan, nan]". A constant gap has no curvature, and the step of the search was infinity times zero. It gives
the Chern number now.

### map-tiling. The mean of the map of the Berry curvature is not the Chern number on a hexagonal lattice

This one was met by the author and explained by the reader. For a Haldane gap of 0.01 the mean over 2 pi was
1.909 at nk=20 and 1.475 at nk=100, for a Chern number of 1. The window of the map is a rectangle with two
zones, and the plaquettes went along the reciprocal vectors. For an even `nk` they covered half of the zone
twice and the other half never. The square lattice had the same defect with `nsuper=2` and with two different
numbers in `nk`.

The map is now computed on the lattice whose reciprocal vectors are the sides of the window, with the routine
of `h.get_chern()`. The mean is the Chern number to rounding, for even and odd `nk`. On the honeycomb lattice
a plaquette is two times larger than before at the same `nk`, so the value at a sharp peak is more averaged:
the difference from the Kubo sum is 1.6 of 137 at nk=100, for 0.7 before. For a gap of 0.1 the peak is 3292
for 3534, and before it was 3498. The cost for an insulator with a large gap is about half. In a metal the
mean converges slowly, 0.4835 at nk=100 for a Hall conductivity of 0.5410, and
`h.get_anomalous_hall_conductivity()` is the method for it.

The first version raised for a window with many zones, as the 1x3 cell of the honeycomb lattice, since it
compared the zones as rounded numbers. Both last readers found it. The zones are integers now.

With `window=` or `max_waves=` no plaquette is divided, so a very small gap still gives a wrong mean.

Test: `test_mean_of_the_map_is_the_chern_number`.

### qtci-1. The interpolated zone sum can lose a narrow peak

No wrong physical number was found, only a synthetic function shows it: a peak of width 0.004 on 512x512
points gave 0.0003 for 1. The minima of the gap are now the first points of the interpolation of `chern_qtci`,
and an insulator whose sum is not an integer to ten tolerances is refused. `qtci_mesh_sum` alone stays silent
on such a function, and its docstring says so. The first version refused also a metal with a small pocket, and
`test_metal_with_a_small_pocket_equals_the_sum_over_the_mesh` guards this.

## Optics and response functions

### units-1. The default broadening of the responses is an absolute energy

The default `delta` was 0.1 (0.01 for IETS, 1e-3 for the static kernel) and the default energies ended at an
absolute limit, whatever the hopping. So the same model in other units gave another default response. Now
`delta=None` is the old number times the largest hopping, and so are the default energies. This holds for the
linear, second-harmonic, n-th order, shift, injection, excitonic and KPM conductivity, the DC conductivity,
the dielectric function, the response chi in all its routes, the spin and pair responses, IETS and the RKKY of
an atom. For a hopping of one the default broadenings and energies are the ones of before.

Test: `tests/conductivity/test_response_energy_units.py`, 26 routines at hoppings scaled by 1e-3 and 1e3.

Limit: when the hopping is much smaller than another term, as 0.01 next to a Zeeman field of 1, the default
window of a spin response misses the spin flip. There `energies` and `delta` have to be given, and the
docstrings say so.

### nonlinear-optics-1. The default mesh of the nonlinear optical responses is too coarse

The default was `nk=20` in every dimension. At T=delta=0.1 the largest error, in units of the maximum of the
response, before and after:

| model | shift | second harmonic | injection |
|---|---|---|---|
| polar insulator, 1D | 0.33, 1.3e-3 | 0.29, 1.1e-3 | |
| metal without time reversal, 1D | 0.27, 1.8e-3 | 0.36, 1.2e-3 | 3.3, 0.022 |
| Haldane model with a mass, 2D | 0.34, 0.020 | 0.37, 0.010 | 0.58, 0.027 |
| Rashba magnet, metal, 2D | 0.89, 0.16 | 0.37, 0.007 | 0.29, 0.069 |
| zincblende insulator, 3D | 0.11, 0.039 | 0.086, 0.029 | |

The default is now the mesh of the linear conductivity, 100, 58 and 28 points per direction in 1D, 2D and 3D.
A finer reference of the reader gives larger errors for other models, up to 10 percent for the shift current
of a 2D insulator and 8 percent in 3D, and these are the ones that the docstrings state.

Price: 5, 8.4 and 2.7 times the k-points. This is above the factor of three of the rules in 1D and 2D. `nk=40`
in 2D still leaves 7 to 38 percent, so a cheaper mesh does not do.

Test: `tests/conductivity/test_default_mesh.py`.

### nonlinear-dc-1. The Laurent coefficients of two close bands are rounding noise

On the honeycomb lattice a Zeeman field of 1e-3, 1e-4 and 1e-5 gave the third-order coefficient A_0 = -1.3e-4,
-3.2 and -1.9e4, where it is zero. The radius of the contour came from the smallest gap, also of two bands
that no derivative of H couples. These give no pole. Now only coupled pairs count, and A_0 is below 3e-14 at
the three fields.

For coupled close bands the error is measured on the contour itself. A coefficient that is not resolved to
1e-4 is refused, as for a Rashba coupling of 1e-3 at third order.

Test: `test_contour_of_two_close_bands`.

### nonlinear-dc-2. A high order of the nonlinear Drude response has no limit in the mesh at a band touching

Close to a Dirac point the integrand of order l goes as q^(1-l). So above order D there is no limit once the
thermal window reaches the point. The fifth order of a honeycomb ferromagnet at T=0.05 was 1.73, 1.89, 1.19
and 3.30 at nk=48, 120, 100 and 200.

The share of the sum next to a touching is only a suspicion, looked at for l>min(D,2), since a nodal line in
3D counts as a point in 2D. A suspicious order is computed again on nk+1 and nk+2. Above 10 percent of change
it is refused, and between 1 and 10 percent the number comes with a warning. A first version refused on the
share alone. The reader found that it refused a converged AB bilayer and accepted the diamond lattice, where
the third order grows from 0.29 to 3.84.

| case, T=0.05 | order | nk | change | outcome |
|---|---|---|---|---|
| AB bilayer, mu=-0.6 and -0.5 | 3 | 100 | 0.03, 0.07% | accepted |
| honeycomb, mu=-1 | 5 | 48, 60, 100 | 23, 30, 60% | refused |
| honeycomb with a gap 0.2, mu=-1 | 5 | 60 | 3.6% | warning |
| kagome, mu=0.1 | 3 | 48 | 1.5% | warning |
| diamond, mu=-0.3 | 3 | 12, 14 | 99, 98% | refused |

Test: `test_mesh_decides_on_a_touching`.

### kpm-1. The longitudinal DC conductivity of a clean metal is 1.5 to 2.9 times too large with the KPM

For a chain at the Fermi levels 0, -1, -1.5 and -1.8 the default gave 9.86, 9.71, 9.30 and 8.01. The sum over
k with Lorentzians of the same width gives 6.36, 5.50, 4.18 and 2.66. The line of the Jackson kernel is 1.5
times higher than a Lorentzian of the same width, and it gets narrower towards the band edges.

The symmetric part now takes a number of moments that depends on the energy, from the moments that are already
there. It gives 6.36, 5.50, 4.19 and 2.71. The Hall part is the integral of before.

At the band edge itself it is 30 percent too high, and for a disordered cell the line shape leaves 10 to 20
percent. A `lorentz_lambda` below 1.705 has too few moments, 3.99 for 6.36 at 1, and it is refused. The
integral runs over blocks of energies, so its memory is the one of the moments.

Test: `test_drude_peak_of_a_clean_metal_at_every_fermi_level`.

### chi-grid-1. h.get_chi(mode="matrix") raises a TypeError

The keyword was passed twice. It works now, and the mean of the diagonal of the matrix is the default response.

## Mean-field states and what is read from them

### bse-core-1. The excitons of a mean field ignore the mesh of its loop

The kernel of the excitons is the derivative of the mean field only on the mesh of its loop, and every exciton
routine took `nk=10`. For the antiferromagnet of the honeycomb lattice (U=3, V1=0.3, loop at nk=4) the
Goldstone mode, which costs no energy, was at 0.48i. Now `nk=None` is the mesh of the loop and the mode is at
2.6e-4 i, the tolerance of the loop.

An `nk` that is given is accepted, since a Wannier exciton needs a finer mesh than a gapped mean field. The
excitonic optical conductivity and second harmonic keep `nk=20`. There the mesh has to resolve `delta` in the
whole spectrum, and after a loop at the default nk=8 the mesh of the loop would give an error of 111 percent
of the maximum, against 18 percent at 20. A state cut from a converged bulk has no mesh of a loop, so there
`nk` has to be given.

A loop with `integration="qtci"` runs on a power of two of points, and it recorded the `nk` of the call. It
records its own mesh now, so the mode after a loop at nk=6 goes from 0.027i to 1.2e-4 i, for the excitons and
for the magnons.

Price: a loop at nk=20 gives a matrix 16 times larger than nk=10 in 2D, 117 s for 2.5 s. When the memory is
not enough the message says where `nk` comes from.

Tests: two in `tests/bse/test_bse_goldstone.py`.

### spin-gauge-1. The energy of a Nambu mean field at T>0 is not the one of the normal loop

Without pairing, a loop with the Nambu spinor and one without it converge to the same state, and their
energies differed by up to 8.5e-4. The normal loop holds the charge of the filling exactly. The Nambu loop
started from a Fermi level counted on whole states, and the energy missed the correction. It counts the charge
exactly at T>0 now, and the two energies agree to 2e-13.

With a live pairing the energy is the one of before to 1e-8 or better at T up to 1e-3. The reader compared
about 25 cases at five or six temperatures: every one that converged before still does. A converged d-wave
state with a node exactly on the Fermi level is not covered.

Test: `test_a_nambu_loop_without_pairing_is_the_normal_loop`.

### loopterms-1. remove_nambu keeps the record of an integration that the loop did not use

A Nambu loop with `integration="triangle"` sums the points of the mesh. After `h.remove_nambu()` the record
still said triangle, so the energy was integrated in another way, -1.5772 for -1.5453. The record is now the
sum over the points.

### dos-default. The default density of states shows its mesh

The default width was 5t/`nk` for every lattice, and the levels of a mesh are 2 pi v/`nk` apart, with v the
velocity. So the curve of a chain had an error of 17.5 percent, and larger meshes did not help, since the
width followed them.

One rule now sets the mesh and the width, `kpointstk/broadening.py`: `nk` times `delta` is 7v in 1D and 5v in
2D and 3D, with v estimated from the hoppings. With `delta` alone the mesh follows. With `nk` alone the width
follows. With none of them the width is 0.05t. The largest error of the default curve, relative to the curve:

| lattice | before | now | nk |
|---|---|---|---|
| chain | 17.5% | 1.4% | 198 |
| chain with second neighbors 0.5 | 61% | 3.6% | 280 |
| square | 3.7% | 0.9% | 142 |
| triangular | 13% | 1.7% | 200 |
| honeycomb | 0.3% | 0.8% | 82 |
| cubic | 1.3% | 0.4% | 142 |

The sum runs over pieces of the mesh, so the memory does not grow with it, 0.7 GB for the cubic lattice. A
`delta` that asks for more than 1e8 points is refused, and the message names `integration="triangle"`, which
gives the cubic curve at a width of 0.016 to 0.6 percent in 3 s.

The same rule holds for the LDOS, the ultracell and the surface DOS. The atomic maps keep the old width, 0.25t
in 1D and 2D, and take 0.5t in 3D for the time.

Test: `tests/dos/test_dos_default_mesh.py`.

### ultracell-vev. The moment of an ultracell of a metal takes a coarser mesh than the one of the supercell

For the square lattice with an onsite energy of 1.2 and a field of 0.1 the moment of a 2x2 cell was -0.200 by
default, and -0.107 in the supercell. The ultracell took 10 points per direction and the supercell 30. Both
take 30 now. `u.get_dos()` and `u.get_ldos()` follow the rule of the DOS, so a small cell costs more: 6.5 s
for 0.14 s in a 2x2 cell.

### algebra-1. selected_bands2d stops on a metal

At some k-points of a metal no band is above zero. There the energy and the operators are now nan, and the
mesh stays regular.

### chi-local-1. rkky_map(mode="pm") stops on a finite system

It looked for a periodic image of the site. It takes the sites of the system now, and agrees with the linear
response to 2e-6.

## Transport, tails and the KPM of surfaces

### keldysh-1. The thermal dI/dV of two superconductors is zero close to zero bias

For two gaps of 0.1, a coupling of 0.2 and T=0.05 the conductance at zero bias was 1.5e-7 by default, and it
is 0.324. The energy window is built from sidebands of the voltage. At a small voltage the 40 sidebands ended
below the gap, so the thermal quasiparticles were left out.

The search starts now at the number of sidebands that covers the gap and the temperature. In the tunnel limit
the result agrees with the convolution of the two densities of states to 0.3 percent, and a normal chain
agrees with the Landauer integral to 5e-5. At T=0 nothing changes.

Price: about 5 times the old cost at zero bias. For |V|<T three Gauss-Legendre rules that agree replace the
adaptive integral. Two rules are not enough, since for a narrow level they agree by accident on a wrong number
in up to 0.3 percent of random positions. With a central region a current at a small bias takes minutes. Above
5000 sidebands, or 40 with a central region, the call is refused and the message names the smallest voltage.

Test: `tests/keldysh/test_thermal_window.py`.

### green-1. h.get_tails() counts the maximum of the density twice

For a state at the end of a chain the inverse length was 1 to 4 percent too large. The zero mode of the SSH
chain gives now -ln r to 1e-14.

### junctions-1. HT.block2full(sparse=True) raises for dense blocks

It works now, and the junction that it returns gives the conductance of the one with blocks to 1e-14.

### input-kinds-1. HT.eigenvalues() without a central region ends in an internal error

One `ValueError` asks for `central=`. The default number of levels is at most the size of the center.

### kpm-2. The surface DOS of the KPM is divided by the width of the ribbon

In 2D the integral was 1/w per orbital, and in 1D it was one for any size. Both are now the local DOS summed
over a region of whole sites, which integrates to its number of orbitals.

### algebra-2. h.reduce() drops an exchange when the energies are in a small unit

The comparison was with 1e-6 in absolute terms. It is now 1e-6 of the largest hopping plus 1e-12 of the
largest matrix element. A first version took the largest element alone, and it lost an exchange of 0.3 next to
an onsite energy of 1e6.

## Geometries and model builders

### moire-fields-1. The default path calls K the corner that the letter K does not mean

The default path of a hexagonal lattice goes through (1/3,1/3) first. `BANDLINES.OUT` wrote K there, and
`label2k`, a path with letters and the valley operator call it K'. With an imbalance of 0.3 and a Haldane
coupling of 0.05 the gaps 1.05 and 0.15 of the two valleys appeared exchanged. The letters are now the inverse
of `label2k`. The k-points and the energies are the same as before.

Figures, notebooks and examples have the new letters. In four figures and one notebook the points were also
one step too far along the path.

Test: `tests/bandstructure/test_default_kpath_labels.py`.

### film-1. The reciprocal vectors of a film are not in its plane

This one was met in the second reading. A film cut from a 3D crystal can have a tilted a3, as the buckled
honeycomb lattice. Its b1 and b2 had a component out of the plane and an angle of 109.5 degrees, so the letter
K was refused. The commensurate potential depended on the height of the site, and the wavevectors of the
quasiparticle interference had a component up to 1.57 out of the plane. `geometry.reciprocal_vectors` gives
the ones in the plane.

### special-hamiltonians-2. add_rashba with one strength per site is not Hermitian

`h.add_rashba([0.1,0.3])` on the honeycomb lattice gave |H-H^dagger|=0.20. The Rashba, Haldane and Kane-Mele
couplings read a number, a function at the middle of the bond, or one value per site averaged over its two
ends, all in the same way. `add_haldane` with an array that is not uniform gives other numbers, since it read
the closest site inside of the cell only, and a supercell gave other bands.

Test: `tests/hopping/test_strength_per_site.py`.

### moire-fields-3. The stacking potential does not have the period of the crystal

At a point that is not a site of the cell it was zero, so it changed by 0.5 under a lattice vector. It takes
the closest site of the crystal now.

### geometries-1. A flower island cuts each layer at another radius

The height of the site was in the radius. An AB bilayer had 61 and 13 sites, and it has 61 and 61.

### geometries-2. g.set_finite(periodic=True) gives the open cluster

No Hamiltonian read the keyword. It is refused, and the message names `h.set_finite_system(n=n,periodic=True)`.

### geometries-3. Twisted multilayers accept layers of different lattices

The cell was not a crystal. The layers need the same lattice now, up to a choice of the vectors.

### geometries-4. bulk2ribbon of a 3D geometry raises IndexError

It gives the ribbon that its Hamiltonian gives, for eight lattices.

### small-modules-1. The alloy loses the neighbor shells beyond the first ring of cells

A triangular lattice with one site per cell counted 6, 2, 0 and 0 neighbors in its first four shells, for 6,
6, 6 and 12. The cells come from the distance now. The reader found that the table of a dictionary could be
smaller than the number of species, and then the compiled loop read outside of it. The table is made with the
species that are there when the energy is computed.

Test: `tests/energetics/test_alloy_shells.py`.

### moire-fields-2 and input-kinds-2. Two routines that stop for some geometries

`klist.kx` works in 1D, 2D and 3D. `g.fractional2real()` computes the fractional coordinates when the builder
did not store them.
