# Wannier functions with exact symmetries, and the quartic spread

`h.get_wannier_hamiltonian(..., symmetric_functions=True)` and `functional="quartic"`, built on
25 December 2026 from arXiv:2612.38492 (read in its TeX source). The code is
`wanniertk/symmetricgauge.py`, with the mathematics in its docstring, and time reversal in
`symmetrytk/pointgroup.py`. The tests are in `tests/wannier/test_symmetric_functions.py`.

## What it does

- The action of the group on the functions (the target) comes from trial vectors or from
  `target_centres=`. A set that the group does not close is refused.
- A rank test at every high-symmetry point refuses a target that the representations of the bands
  do not allow. It also tests the points with coordinates in multiples of 1/12, since a mesh without K
  accepted the wrong centres of the Kane-Mele model.
- L-BFGS minimizes the spread or the quartic spread over the steps that keep the constraint.
  With energy windows the gauge and the subspace are minimized together.
- The hoppings of the symmetric mode are placed by the distance between the two target centres of each
  pair, so the Hamiltonian has the symmetry between the mesh points too.

Calls without the new keywords use the Wannier90 engine as before.

## What was measured against the paper

Kane-Mele model with `add_kane_mele(-0.06*2/sqrt(3))` and onsite energies (m,-m), the two occupied
bands. The lattice constant of the paper is 1 and that of pyqula sqrt(3), so the spread is divided by
3 and Q4 by 9. The numbers are the ones of the default `num_starts=5`, and they agree with the published
ones to their digits, except where the paper value is given in parentheses.

| quantity | N=6 | 12 | 18 | 24 |
|---|---|---|---|---|
| spread, trivial (m=0.5), pair on B, C3v and time reversal | 0.2816 | 0.3447 | 0.3660 | |
| spread, Z2 (m=0.1), time reversal, pair on A | 0.7547 (paper 0.8301) | 1.0495 | 1.1710 | 1.2546 |
| spread, Z2, time reversal, pair on B | 0.5858 (0.7664) | 0.7562 (0.9347) | 1.0310 | 1.1020 |
| spread, Z2, mirror times time reversal | | 1.0495 (1.0547) | | 1.2546 (1.2555) |
| Q4, Z2, time reversal, pair on A | 1.0527 | 3.9282 | 8.4584 | |
| Q4, Z2, no symmetry | 0.5255 | 0.9334 | 1.1385 | |

- The whole feasibility table of this model is reproduced, with N=4 as with N=6. The sign of
  the spin-orbit coupling, which the paper does not define, is fixed by the rows of the hexagon center.
- Dirac model on the cubic lattice, time reversal alone: Q4 = 0.530, 1.302 and 3.110 for N=4, 8
  and 16 (paper 0.530, 1.302, 3.111).
- The constrained spread of the Z2 phase has several local minima, and the kept one depends on the
  starts. At N=6 an independent minimization from random starts finds stationary points at 0.5858, 0.7547,
  0.7717, 0.7863 and 0.8368, and an independent sum over the overlaps gives the numbers of the code
  to 1e-14. The pair on A gives 0.7717 (overlap 0.27) with `num_starts=1` and 0.7547 (overlap
  0.36) with 5, and the pair on B 0.5628 with 10. The 0.8301 of the paper was not found. The paper says
  itself that its values depend on the start at the ten-percent level.
- The mirror row of the paper is a minimum a bit higher than the default one: `num_starts=1` gives 1.0547
  at N=12, and 1 to 3 starts give 1.2555 at N=24.
- For the pair on B at N=6 and 12 the smallest overlap between neighboring k-points is 0.03 to 0.04. The
  finite-difference spread is not reliable there, and the call warns.
- Graphene, one function on one site, frozen below -1.2: spread 0.3997, 0.5976 and 0.5764 for
  N=6, 9 and 12, against 0.4130, 0.6277 and 0.5955 of the two consecutive minimizations of the engine.
- The engine with its gradient averaged over the group ends at the same constrained spread.

## The start of the quartic minimization

A growing Q4 from one start is no proof of the topology. Time reversal only, N=9 and 15 (not divided by 9):

| mass | pair on A | default start |
|---|---|---|
| 0.1 (Z2) | 20.4, 54.0 | 16.7, 42.7 |
| 0.35 (trivial) | 30.4, 80.8 | 3.53, 7.37 |
| 0.5 (trivial) | 30.4, 82.0 | 2.19, 3.57 |

In the trivial phase the electrons are on B, and the start on A stops in a singular minimum on these
meshes. At N=6 and mass 0.5 one of its five random completions reaches the pair on B, with Q4=1.32. The figure
of the guide, the example and the notebook use the default start for every mass. The transition at
0.312 is then visible without choosing the start by hand, and close to it Q4 still grows on these
meshes in the trivial phase too.

## Overlaps that are real by symmetry

An operation that reverses a bond (k,b) makes the overlap real around the center of the function. When it
is negative its phase is pi or -pi by rounding. The code takes the average of the two signs in the
centre and pi^2 in the spread. An overlap that is zero by symmetry has no phase. It does not enter the centre, and
enters the spread with pi^2/3, the average over all phases. For the kagome lattice with `add_kane_mele(0.1)`, bands 4 and 5 and a pair at the center of
the hexagon, the spread is 12.5829, 16.7213, 14.5637 and 17.5872 at N=5 to 8 (some overlaps are zero at the even N), also after a change of the start of 1e-13, and
the centres are on the hexagon. These functions are singular and the call warns that the spread is not
reliable. The smooth cases have phases below 0.2 pi and the singular ones of the Kane-Mele model up to 0.7 pi,
so the warning, above 2.8, does not separate a topological band from a trivial one.

## The random starts

Where the projections are singular (a Kramers pair in the Z2 phase at K) the start is completed with
random functions averaged over the group. Two minima of the pair on A, 1.0495 and 1.0547 at N=12,
are reached with roughly the same probability, so `num_starts` is 5. Half of the seeds use
random functions around the centres, smooth in k, and the other half random numbers at each k. For the
pair at the hexagon center in the Z2 phase the smooth ones alone stopped at 4.7 for N=12 with a
vanishing overlap, and the others reach 2.386 with an overlap of 0.44.

## The accuracy of the constraint

The constraint holds as exactly as the symmetry of the Hamiltonian itself. An operation is
accepted when the Hamiltonian has it to about 1e-6 of the largest hopping, so a Hamiltonian from a mean-field loop needs a loop
converged to that accuracy (the default one leaves 1e-6 to 3e-6 on the honeycomb
lattice with U=1), and `wannier_symmetry_error` then shows what is left of its error.

## Left open

- Orbitals with angular momentum. `target_centres=` puts s-like orbitals, since `pointgroup.py` has one
  scalar orbital per site. Odd functions inside the cell can be given with `trial_vectors=`. The rows
  of the Dirac table of the paper with parity (Oh and Ci) cannot be reproduced.
- Glides and screws, and operations about different centers: P(k) would change under k -> k+G.
- Nambu Hamiltonians, where the electron-hole conjugation joins the group, and
  `auto_split_clusters=True`. Both raise `NotImplementedError`.
- The hoppings by pair distance for the calls without `symmetric_functions=True`. It would change their
  numbers, so it is a decision of the maintainer. For the kagome lattice with `nk=2` the error between the
  mesh points goes from 1.0 to 1e-15, and from `nk=3` on there is no difference.
- The reduction to the irreducible part of the mesh. It only buys speed: today all the points and all the
  operations are used in every step.
- A decomposition into elementary band representations, which would propose the allowed centres
  instead of testing the given ones. It needs the tables of the space groups.
- A bare finite cell (0D) stays refused, as in the rest of the Wannierization.
