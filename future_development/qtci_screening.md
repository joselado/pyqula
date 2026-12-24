# Where a tensor cross interpolation can still help: the screening of 24 December 2026

The vendored qutecipy was updated to upstream eb91c58 on this day, and with the new library we
asked again which calculations of the package a tensor cross interpolation (TCI) would improve.
This note records the answer, what was built, and what was looked at and left out, with the
reason. It follows the older notes, which hold the measurements that decide most cases:
[`qtt_matrix_integration.md`](qtt_matrix_integration.md),
[`qtci_response_functions.md`](qtci_response_functions.md),
[`qtci_dos_green.md`](qtci_dos_green.md),
[`qtci_optical_response.md`](qtci_optical_response.md) and [`qtci_shg.md`](qtci_shg.md).

The short answer is that no default route of the package becomes faster with a TCI. The
package was read in four parts by four readers, and a fifth one checked their claims. What was
found are two existing qtci options that did not do their work, the Chern number and the Fermi
surface.

## The update of the library

What is new for us is the interpolation of an array-valued function with shared pivots
(`crossinterpolate2_array`), the quantics layer in ordinary coordinates
(`quantics_crossinterpolate`), and a global pivot search that starts also from the pivots already
found and from their reflections. The last one repairs a silent error: a peak on the boundary of
the largest bit was interpolated as zero on one side, with a small reported error.

The routes of the package were run with the old and the new library, each with three seeds of the
random pivot search. The error is the largest one against the route without an interpolation on
the same mesh, relative to the largest value.

| route | error, old and new | points, old | points, new |
|---|---|---|---|
| DOS, honeycomb, 128^2 | 5e-7 to 8e-7 | 13605 to 14394 | the same |
| LDOS, honeycomb, 128^2 | 2e-7 to 4e-7 | 12814 to 13482 | 12818 to 13486 |
| optical conductivity, 128^2 | 2e-6 to 3e-6 | 25384 to 26094 | 25387 to 26098 |
| SHG, 64^2 | 6e-7 | 4096, the whole mesh | the same |
| density matrix, 64^2, four stacked interpolations | 1e-8 to 3e-8 | 16341 to 16354 | the same |
| DOS, cubic, 32^3 | 5e-15 to 6e-15 | 2977 to 3216 | 2994 to 3255 |
| self-energy of a chain, delta=1e-3 | 5e-7 to 7e-7 | 5826 to 6166 | 5904 to 6244 |

So the numbers do not move. The density matrix takes about 10% more time, since the pivot search
makes 34% more scans.

`crossinterpolate2_array` does not replace `meshfields.qtci_stacked_fields`. It is the same
construction, the index of the field as one more site, and its automatic weight per component
brings a field that is zero up to rounding to order one, which is what the families of
`qtci_stacked_fields` avoid.

## The Chern number: a sum on the train

What was wrong with `integration="qtci"` of `h.get_chern()`? It interpolated the Berry curvature at the
nodes of a Gauss-Kronrod rule, 17, 21 or 25 per direction for `nk` equal to 10, 20 and 40. The full sum over
these nodes, without interpolation, has the same errors (6.5e-3, 1.5e-2 and 6.6e-2 on the Haldane model with
t2=0.05, where C=2), so the rule was too coarse and a better interpolation could not help.

Now the curvature is written as a train on a uniform mesh of 2^R x 2^R k-points and summed on the train
(`qtcitk/trainsum.py`). `tolerance` is absolute and bounds the error of C against the sum over the same mesh.
Up to `nk=32` every point is computed. The same model gives C=2 to 6e-6 at `nk=64`. `qtcitk/gkintegrate.py`
is removed.

When is it faster? The table is for the valley Chern number of the honeycomb lattice with a sublattice
imbalance m, against the smallest uniform mesh that has the same error of 1e-3. The CPU times are single
measurements on a busy machine, good to about 30%.

| m | smallest mesh | train, share of those points | CPU mesh | CPU train |
|---|---|---|---|---|
| 0.05 | 137^2 | 81% | 0.6 s | 1.0 s |
| 0.02 | 350^2 | 18% | 5.4 s | 1.4 s |
| 0.01 | 695^2 | 6% | 28 s | 2.0 s |

So there is a gain for a number weighted with an operator and a small gap. For the plain Chern number the
grid is better, since its plaquettes give the integer on a coarse mesh already.

The curvature itself changed too. With an operator, or with `mode="Green"`, it was a numerical integral over
the energy at every k-point. For a Hermitian H this contour is a sum of residues, so one diagonalization gives
it (`berry_green_mesh` in `topologytk/green.py`), and `mesh_chern` uses it as well, with about 30 times
less CPU. The valley number at m=0.1 and `nk=30` moves from 1.0893 to 1.0902, since the broadening `delta` is
gone. The contour stays for a non-Hermitian H, for an operator that depends on the energy, and at the
k-points with a gap below 10 `delta`. For an operator that is not Hermitian both take its Hermitian part.

Open: `precise_chern`, the curvature map and the curvature along a path with an operator still integrate the
contour and can use the closed form. A mesh refined around the valleys should do as well as the train and was
not measured.

## The Fermi surface: one cache, and no holes

The option `backend="qtci"` of `h.get_fermi_surface()` had three defects. It could lose a pocket without a
warning (an error of 0.7 to 1.0 of the largest weight in 5 of 5 runs at the Dirac energy and `nk=512`), each
energy of a list diagonalized the same k-points again, and for an `nk` that is not a power of two the linear
interpolation at the end had an error of 0.28 at the default `delta`.

What it does now:

- All the energies share the diagonalized k-points, and these are diagonalized in batches.
- Every pocket seen in a coarse scan gets its own starting pivot. The map is compared with all the computed
  points, 1024 random ones among them, and the interpolation is repeated with more pivots where it fails.
- Where the map is as sharp as the mesh, the points on the contour and two points around it are computed.
  A second reader found that the check alone was not enough: on the square lattice at e=0.083 and `nk=512`
  about ten points of the contour were missing in the map, with an error of 93%.
- The mesh of the interpolation has the spacing of the map, so there is no interpolation at the end.
- When more than 60% of the points of the map are needed, all of them are diagonalized.

Over 67 random energies on the square, triangular, honeycomb and kagome lattices at `nk=512`, the largest error
was below 1% in every run, and the whole mesh was needed in 3 of them. The share of the mesh for one energy:

| model | nk | share | CPU grid | CPU qtci |
|---|---|---|---|---|
| honeycomb, e=0.1 | 512 | 7% | 4.7 s | 1.2 s |
| honeycomb, e=0.3 | 512 | 14 to 18% | 4.1 s | 1.5 to 3.8 s |
| triangular, e=1.9 | 512 | 34% | 3.3 s | 2.2 s |
| square, e=0.083 | 512 | 57 to 100% | 3.5 s | 6.1 to 9.6 s |
| disordered 5x5 honeycomb supercell, e=0 | 256 | 22% | 20.3 s | 5.2 s |
| the same, four energies, `delta=0.1` | 256 | 44% | 20.3 s | 11.5 s |
| the same, e=-1 | 256 | 100% | 22.0 s | 21.8 s |

So it is made for small pockets on a fine mesh, and the grid stays the default. The times are single runs on a
busy machine.

- When `delta` is below 1/20 of the change of the levels between two neighbouring k-points, the contour is a set
  of isolated points and some were lost, so the whole mesh is diagonalized (`new-fermi-2` of
  [`bug_audit_17.md`](bug_audit_17.md)). The default `delta` does not follow the unit of energy, so this is
  also the case for hoppings in meV. The factor 1/20 is empirical, from the square lattice.

Open: a pocket smaller than eight points of the mesh, that no random point meets, can still be missed.
`meshfields.qtci_fields` starts from one pivot and has no check either. Its fields are smooth, so a loss is less
likely, but it was not looked for.

## What was looked at and left out

Each case names the reason, and the older notes have the measurement behind it. The counts of
points given here are estimates and were not run.

- The optical conductivity and the SHG in 3D, `integration="qtci"`. The new library does not
  change the refusal. The interpolation of the bands alone takes 83% to 90% of a 64^3 mesh, the
  velocity products add fields and rank, and the tetrahedron sum on the rebuilt mesh stays the
  largest part of the time.
- Any resonant integrand interpolated directly: the spin and charge response, the shift and
  injection currents, the QPI maps, the momentum-resolved DOS and dI/dV. The rank follows the
  width of the resonance.
- Functions of the energy with poles: lead self-energies, Green's functions, the Keldysh
  current. The rational fit of `aaatk/` needs dozens of points where a train needs thousands.
- Integrals over the Fermi surface, 2D and 3D: the Drude weight, the Berry curvature dipole, the
  superfluid weight of a small gap. The integrand is sharp on a whole line or surface.
- Integers from plaquettes: the Chern, spin Chern and Z2 invariants, the Weyl chirality. They
  are exact on a coarse mesh already.
- Double sums over k: the exchange and the RKKY interaction have no double sum left, one
  is a product in real space and the other a Matsubara sum.
- The thermodynamics of small Ising models, a train of the Boltzmann weight. For pair couplings
  the train is built exactly from one factor of rank two per bond, with no sampling, so this is
  a tensor network and not a cross interpolation. The package has no partition function today,
  so it would be a new feature.
- The zone integral of the 3D quantum metric at a gap near 0.01 t. A TCI could gain there, since
  the peak sits at points. No rank was measured, and the package has no integrator of it.

## Found on the way, with no TCI

These were read in the code, and only the sum of the second one was computed. They are entry 35 of
[`open_items.md`](open_items.md).

- The Fermi-surface sums of `conductivitytk/nonlineardc.py` (the Berry curvature dipole, the
  nonlinear Drude terms) diagonalize the whole mesh, while the weight is zero away from the
  Fermi energy. Skipping the cells that a bound on the velocity puts outside of the thermal
  window would need 10 to 100 times fewer points in 3D at T=0.01 (an estimate). This is the
  largest gain that the readers found.
- `interactions` with a tail: `specialhopping.distance_cut_interaction` cuts at 5 lattice
  constants by default. For 1/r^3 on the square lattice this leaves out 14% of the sum at
  q=0 (7.79 against 9.03), and for 1/r it changes V(q) at small q. A smooth window with two sizes would repair it.
- `qpitk/tmatrix.py` diagonalizes the mesh again for every energy, where once would do.
- `didv_kmap` of `transporttk/didv.py` solves one energy at a time, although a batched solver exists.
