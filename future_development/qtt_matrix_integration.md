# Quantics tensor trains for matrix integrals: what was measured, and a plan

This note answers one question of 30 November 2026: can the quantics library
(`qutecipytk/`, `qtcitk/`, `bsetk/qtt.py`) be extended to integrate matrices that
are sharp in the Brillouin zone or in energy? The cases in mind were the density
matrix of a state with a small gap (the mean field of a superconductor), the
Green's function in transport, and a general matrix integral, in particular for
unit cells with many sites. It records what the older notes already settle, three
probes that were run for the one corner they left open, and a plan in stages for
whoever picks this up. The probes are in
[`qtt_matrix_integration_probe.py`](qtt_matrix_integration_probe.py). Nothing in
`src/` was changed.

The short answer has three parts. What decides is the linear size $L$ of the
cell in units of the primitive one, and not the number of sites. On a cell that
is not folded, $L\approx 1$, an adaptive integrator needs fewer k-points than the
uniform mesh once the gap is below about $0.03$ to $0.1\,t$. The cross
interpolation is one such integrator, but a nested adaptive quadrature is ahead
of it at every gap we measured, with no rank to cap and no mesh to choose. On a
supercell the uniform mesh wins, because the zone shrinks and the mesh converges
exponentially, and the stacked interpolation loses most, since its rank grows
with the number of entries. The one place where quantics trains have a
structural advantage for very large cells is in real space, as a matrix product
operator, and that is the last stage below, behind a measurement.

A cell with several sublattices and $L\approx 1$ (honeycomb, kagome, a bilayer)
was not probed. Its zone is not folded, so we expect the numbers of the one-band
probe for the mesh and for the nested rule, and a higher rank for the stacked
interpolation. Stage 1 measures it.

## What the older notes already settle

Each of these was measured before, so a new idea has to avoid all of them.

- Band-ordered fields have kinks at band crossings, and each kink costs rank. The
  qtci mean field interpolates $E_n(k)$ and the projector fields per band, and on
  layered four-band metals it needs 58 to 100% of the mesh
  ([`tetrahedron_density_matrix.md`](tetrahedron_density_matrix.md), qtci in 3D).
- The simplex weights on the rebuilt full mesh dominate the wall time. On the
  cubic band qtci diagonalizes 0.3% of the $128^3$ mesh and is only 10% faster
  (same section).
- A function of energy with poles loses to a rational fit. The quantics
  interpolant of a lead self-energy needed more solves than the direct sweep, and
  AAA needs dozens (`qtcitk/selfenergy_qtci.py`, `aaatk/selfenergy_aaa.py`). This
  is settled.
- A band or supercell label is not a smooth coordinate. The quantics BSE reaches
  the largest possible bond dimension on a 3x3 supercell
  ([`bse_excitons.md`](bse_excitons.md)), and one interpolation of many stacked
  fields grows in rank with their number
  ([`qtci_optical_response.md`](qtci_optical_response.md)).
- A sharp integrand interpolated directly was tried once, for the optical
  conductivity, and lost to the uniform mesh at $\delta=10^{-2}$ (same note,
  "QTCI of sigma itself: a loss").
- A Gauss-Kronrod rule folded into the cross interpolation cannot integrate a
  step, since its number of nodes grows like $\log^2 n_k$
  ([`tetrahedron_density_matrix.md`](tetrahedron_density_matrix.md), "Why the
  Gauss-Kronrod rule failed").

## The corner that was not tried

One route avoids the first two items. We interpolate the density matrix itself,
$\rho_{ij}(k)$, the projector on the occupied states. It has no band index, so a
band crossing below the gap leaves no kink. All the entries go into one stacked
interpolation, and the integral is the sum of the tensor train, so no full mesh is
rebuilt. For a state with a gap there are no simplex weights at all. This is what
the probes test, on a $2^R\times 2^R$ mesh.

## Three probes

The integrand is the occupied projector in three models. The first is one band on
the square lattice ($t=1$, second-neighbor hopping 0.3, $\mu=-0.8$) with a frozen
s-wave gap $\Delta$, where the sharp feature follows the whole Fermi surface. The
second is the same model on a 3x3 supercell, with an onsite energy that is a
cosine of amplitude 0.4 plus a random term of width 0.1, and the 18 entries $n_i$
and $F_i$ of the nine sites. Its hoppings are real, so the paired state follows
from the normal eigenstates of a 9x9 matrix. The third is the honeycomb lattice
with a sublattice mass $m$, where the gap closes at two points.

Three integrators are compared: the plain sum on a uniform mesh, the stacked
quantics interpolation summed on the train (`pivotsearch="full"`, rank cap 800),
and a nested adaptive Gauss-Kronrod rule (`scipy.integrate.quad_vec` in $k_y$
inside `quad_vec` in $k_x$, rule `gk15`, its default 2-norm). The error is the
largest absolute error of an entry against the uniform mesh at $n_k=16384$ (1024
for the supercell). Points are distinct k-points. The tables were made with an
earlier form of the probe script, one file per model. The script next to this
note is their merge, and it reproduced one row of each table.

The gap along a Fermi surface, one band, tolerance $10^{-4}$ unless said. Each
cell of the interpolation gives points, rank and error:

| $\Delta$ | mesh: $n_k$ (error) | qtci, $R=10$ | qtci, $R=13$ | qtci, $R=13$, tol $10^{-6}$ | nested, eps $10^{-4}$: points, error |
|---|---|---|---|---|---|
| 0.3 | 64 (7.2e-6), 128 (4.8e-9) | 8.5e4, 131, 1.0e-7 | 1.1e5, 133, 2.8e-7 | 1.9e5, 186, 2.2e-9 | 3.5e4, 8e-13 |
| 0.1 | 128 (1.6e-5), 256 (1.1e-7) | 2.9e5, 224, 5.0e-7 | 3.0e5, 229, 2.3e-7 | 6.7e5, 335, 1.1e-9 | 7.2e4, 3e-11 |
| 0.03 | 512 (8.9e-7), 1024 (2.7e-9) | 3.1e5, 392, 8.8e-7 | 1.05e6, 441, 5.4e-7 | 2.4e6, 632, 1.7e-9 | 1.3e5, 1e-10 |
| 0.01 | 1024 (1.4e-6), 2048 (2.1e-8) | 3.1e5, 425, 1.4e-6 | 3.3e6, 799 (the cap), 8.5e-7 | not run | 2.1e5, 7e-11 |

The mesh of $R=10$ has $1024^2$ = 1.05e6 points. At $\Delta=0.01$ its own error
is 1.4e-6, so the interpolation at $R=10$ is at the limit of its mesh there, and
it equals the sum on that mesh to 2e-7. At $\Delta=0.03$ and $R=12$ the
interpolation took 1.8e6 points, more than at $R=13$, so at high rank the count
moves by a factor 2 between runs and meshes. The fields are closed forms, so the
wall time of the interpolation is its own overhead, 12 to 47 microseconds per
point (10 s at $R=10$ and 156 s at $R=13$ for $\Delta=0.01$).

The same on the 3x3 supercell, $R=9$ (a mesh of $512^2$ = 2.6e5 points):

| $\Delta$ | mesh: $n_k$ (error) | qtci, tol $10^{-5}$: points, rank, error | nested, eps $10^{-3}$: points, error |
|---|---|---|---|
| 0.1 | 32 (5.7e-5), 64 (3.6e-7), 128 (7.2e-11) | 1.25e5, 263, 2.1e-8 | 8.3e4, 1e-11 |
| 0.03 | 128 (3.1e-6), 256 (8.6e-9) | 2.4e5, 476, 1.7e-8 | 1.9e5, 6e-10 |

At tolerance $10^{-3}$ the interpolation takes 3.9e4 and 2.1e5 points, with errors
of 1.5e-4 and 2.2e-5. With the diagonalization inside, it took 54 and 107
microseconds per point, and the batched diagonalization alone 21.

The gap at two points, the massive honeycomb lattice, $R=13$:

| $m$ | mesh: $n_k$ (error) | qtci, tol $10^{-4}$: points, rank, error | qtci, tol $10^{-6}$: points, rank, error | nested, eps $10^{-4}$: points |
|---|---|---|---|---|
| 0.3 | 32 (5.1e-8) | 1.7e4, 60, 2.5e-6 | 4.6e4, 92, 4.1e-8 | 1.5e4 |
| 0.1 | 64 (1.2e-6), 128 (1.3e-10) | 3.4e4, 67, 5.7e-6 | 7.6e4, 98, 8.8e-10 | 2.5e4 |
| 0.03 | 128 (2.4e-6), 256 (1.7e-8) | 4.7e4, 66, 3.8e-7 | 1.1e5, 98, 2.8e-9 | 4.8e4 |
| 0.01 | 256 (1.8e-6), 512 (4.8e-8) | 6.6e4, 66, 6.7e-7 | 1.2e5, 97, 5.7e-9 | 6.2e4 |
| 0.003 | 512 (7.5e-7), 2048 (1.1e-9) | 6.9e4, 64, 6.7e-7 | 1.3e5, 94, 3.7e-9 | 7.8e4 |

The nested rule is below 2e-10 in every row of this table.

## What we read from the probes

How does the interpolation compare with the uniform mesh on one band? The pairing
makes the projector sharp within $\Delta/v_F$ of the whole Fermi surface, which is
a line, and the rank grows like $\Delta^{-0.5}$: 133, 229, 441 and the cap of 800.
On the smallest mesh that resolves the gap, $R=10$, the interpolation takes 8.5e4,
2.9e5, 3.1e5 and 3.1e5 points, which is 8%, 28%, 29% and 29% of that mesh. The
uniform mesh at the same error takes about 1e4, 6.6e4, 2.6e5 and 1.05e6. So the
interpolation needs 8 and 4 times more points than the mesh at $\Delta=0.3$ and
0.1, the same at 0.03, and 3.4 times fewer at 0.01. A finer quantics mesh than the
gap needs is expensive at this rank: $R=13$ takes 3.3e6 points at $\Delta=0.01$,
three times the uniform mesh. So the quantics mesh has to be matched to the gap,
which is one more number to choose, and a smaller gap needs a larger $R$ at a
rank that is already at the cap.

The nested quadrature takes 3.5e4, 7.2e4, 1.3e5 and 2.1e5 points, a factor 1.6 to
2 for each factor 3.3 in the gap, and its errors are four orders below those of
the interpolation. It is ahead of the interpolation at every gap, by 1.5 to 4 in
points, and it equals the mesh at $\Delta=0.1$ and beats it by 2 at 0.03 and by 5
at 0.01. Why is it ahead? It integrates and does not interpolate. The inner
integral over $k_y$ is sharp at the crossings of the Fermi surface, which a
bisection finds in about $\log(1/\Delta)$ steps. The result is a much smoother
function of $k_x$, with a rounded edge only where a line of constant $k_x$ is
tangent to the Fermi surface, so the outer integral refines in few places. An
interpolation cannot use this, since the function of both variables is sharp on
the whole line. A cost that grows like a power of $\log(1/\Delta)$ is what an
iterated rule is expected to give. The 1.5 decades measured here cannot tell that
from a weak power law, and the counts of `quad_vec` are an upper bound, since it
converged far below what it was asked.

A gap that closes at points is the good case for quantics, as the Berry curvature
is for `chern_qtci`. The rank saturates near 66 and 97, and the points saturate
too. But the nested rule needs the same number of points there, and the uniform
mesh is hard to beat at the accuracy of a mean field: the sharp region has an area
of order $m^2$, so its weight in the integral is small. At $m=0.003$ and an error
of $10^{-6}$ the mesh takes 2.6e5 points and the interpolation 6.9e4, a factor
3.8. The factor is 32 at an error of $10^{-9}$, which no mean field asks for.

A larger cell shrinks the zone, so the same gap is wider in units of the zone.
Reading $n_k$ at an error of $10^{-6}$ off the mesh columns gives
$n_k L \Delta \approx 24$, 20, 15 and 11 on the primitive cell for
$\Delta=0.3$ to 0.01, and 17 and 14 on the 3x3 cell, with $L$ the linear size of
the cell. So the mesh needs about 9 times fewer points on the 3x3 cell, and its
points grow like $\Delta^{-1.5}$ in this range. The adaptive integrators gain
nothing from the folding. The nested rule takes 8.3e4 points on the cell at
$\Delta=0.1$, against 7.2e4 on the primitive cell, and the mesh takes $64^2$ =
4.1e3 for an error of 3.6e-7, so the mesh wins by 20. At $\Delta=0.03$ the nested
rule takes 1.9e5 and the mesh between $128^2$ = 1.6e4 (3.1e-6) and $256^2$ =
6.6e4 (8.6e-9), so the mesh wins by 3 to 12. The stacked interpolation loses more:
it takes 48% and 91% of the $512^2$ mesh at ranks 263 and 476, with 18 entries
where one band had four at ranks 224 and 392. The break-even of the nested rule on
the cell was not reached. Extrapolated, it is below $\Delta=0.01$.

The overhead of the cross interpolation is tens of microseconds per point, 12 to
47 with four entries and about 30 to 90 with 18. This is the cost of
diagonalizing a matrix of a few tens of orbitals, so on larger cells the number
of points alone decides.

What the probes do not cover: a pairing with nodes, a smallest gap below $\Delta$
(a Zeeman field, a modulated pairing), 3D, where the mesh grows like the cube and
an adaptive rule should gain more, temperatures near the critical one, where the
width is the larger of $\Delta$ and $T$, and the `"rook"` pivot search of the
cross interpolation. The errors are absolute, while the anomalous entries scale
with $\Delta$, so at $\Delta=0.01$ an error of $10^{-6}$ is about $10^{-4}$ of
the pairing.

## The cases of the question

The density matrix of a superconductor with a small gap. On a cell with
$L\approx 1$ an adaptive integration needs fewer diagonalizations than
`integration="ed"` below about $\Delta=0.1\,t$, by 5 at $\Delta=0.01$, and the
nested quadrature does this better than the cross interpolation. This should hold
for a cell with several sublattices too, where each diagonalization costs more
and the saving is worth more, but it was measured on one band only. On a
supercell the uniform mesh is the right tool down to the gaps we measured, and
what helps a user is to choose $n_k$ from $n_k L\Delta\approx 11$ to $24\,t$. Note that `integration="triangle"`
does not help here: for a Bogoliubov-de Gennes Hamiltonian it is the step of
exact diagonalization on the same mesh
([`tetrahedron_density_matrix.md`](tetrahedron_density_matrix.md), "The triangle
of a BdG Hamiltonian is the step").

The Green's function in transport. The integral over energy is settled by AAA and
by the Keldysh quadrature. The integral over the transverse momentum of a 2D lead
is one-dimensional, and `bloch_selfenergy(mode="adaptive")` already does it with
an adaptive Simpson rule after the decimation. At a small broadening the bulk
Green's function has the triangle and tetrahedron kernel, which is exact in
$\delta$ ([`qtci_dos_green.md`](qtci_dos_green.md)). We see no place where a
tensor train adds to these.

A general matrix integral. A nested adaptive rule is the general tool, and the
code has two: the adaptive Simpson of `integration.py`
(`integrate_matrix_2D`, used by the `"full_adaptive"` self-energy) and the nested
`quad_vec` of `dostk/adaptivedos.py`. Both take the whole matrix per point, so
one diagonalization or one inversion serves every entry. The Simpson rule
started from the whole interval can stop too early on a periodic integrand, as
the docstring of `integrate_matrix_panels` records, and the probes measured the
Gauss-Kronrod rule only.

Cells with many sites. Two cases have to be kept apart. Several sublattices in
a cell of the size of the primitive one leave the zone as it is, so the first
case above applies. A supercell folds the zone, so it needs fewer k-points, and
the cost moves to the diagonalization itself, which no integrator of the zone
reduces. This is the regime of the sparse engines
([`sparse_kpm_mean_field.md`](sparse_kpm_mean_field.md),
[`ultra_long_range.md`](ultra_long_range.md),
[`krylov_eigensolver.md`](krylov_eigensolver.md)). A quantics train can enter
there in a different way, with the site index as the quantics coordinate, which
is stage 3.

## Stages

Each stage names its files, its baseline, what counts as a pass and when to stop.
Stages 1 and 3 are measurements and change nothing in `src/`. Method development
uses the usual models: Opus writes, and a second model reads the physics and the
bounds of the tests.

### Stage 1: the line where an adaptive integrator pays, on pyqula Hamiltonians

The probes use closed forms and a toy supercell. Stage 1 repeats them on the
objects a user has, and maps where each integrator beats the mesh as a function
of the gap and of the size of the cell. The script goes next to this note, as
`qtt_matrix_integration_cells.py`.

- Models, folded. A spinful Nambu Hamiltonian on $L\times L$ supercells of the
  square lattice (`geometry.square_lattice()`, `get_supercell`), $L$ = 1, 2 and
  4, with second-neighbor hopping 0.3, Rashba coupling 0.2, an onsite energy
  $0.4\cos(2\pi x/L)\cos(2\pi y/L)$ shifted by a chemical potential of $-0.8$,
  and a frozen s-wave pairing $\Delta$ = 0.1, 0.03, 0.01 and 0.003
  (`h.setup_nambu_spinor()`, `h.add_swave`). One converged mean field as a check
  that a frozen state is representative: an attractive $U$ at filling 0.3 on
  $L=2$, with $U$ chosen from a short scan so that the gap is near 0.03.
- Models, not folded. The same pairings on two cells with several sublattices
  and $L=1$: the kagome lattice (`geometry.kagome_lattice()`, three sites) and
  a honeycomb bilayer (`multilayers.build_honeycomb_bilayer`, four sites), both with Rashba coupling 0.2 and a
  chemical potential away from the van Hove energies. These separate the growth
  of the stacked rank with the number of entries from the folding of the zone.
- Integrand. The onsite blocks of the density matrix that a Hubbard $U$ reads,
  normal and anomalous, from the eigenvectors with $E<0$ of `h.get_hk_gen()` at
  each k. Compare the uniform mesh with `h.get_density_matrix` once, on a small
  mesh, to fix the index convention.
- Reference. The uniform mesh at an $n_k$ where doubling it changes nothing above
  $10^{-10}$.
- Integrators. The uniform mesh. The nested `quad_vec` with `norm="max"` at eps
  $10^{-2}$, $10^{-3}$ and $10^{-4}$. The stacked interpolation with the sum on
  the train, as in the probe script, at the smallest $R$ whose mesh reaches the
  target and at $R+1$, with the rank cap of 800, for both `pivotsearch="full"`
  and `"rook"`.
- Report. For each $L$ and $\Delta$: the diagonalizations to reach a relative
  error of $10^{-4}$ and of $10^{-6}$ on the largest anomalous entry, the wall
  time with the k-points evaluated in batches for every method, and the constant
  of $n_k L\Delta$.
- Baseline. The uniform mesh, which is what `integration="ed"` sums.
- Pays, per integrator and per point of the map $(L,\Delta)$. At least 5 times
  fewer diagonalizations than the mesh at a relative error of $10^{-4}$, and a
  lower wall time.
- What we expect, to be checked and not assumed. The law $n_k L\Delta\approx 11$
  gives the mesh $(11/L\Delta)^2$ points, and the nested rule took 2e5 to 5e5 in
  the probes. So the nested rule should pay at $L=1$ for $\Delta\leq 0.01$ (a
  factor 5 was measured on one band), and at $L=2$ for $\Delta=0.003$ (about
  3.4e6 against 4e5), but not at $L=2$ for $\Delta=0.01$ (3e5 against 2.5e5)
  and not at $L=4$ for $\Delta=0.003$ (8e5 against 4e5 to 5e5). The cells with
  several sublattices should follow the $L=1$ line. The interpolation should pay
  at most at $L=1$ and $\Delta\leq 0.01$, and less as the entries grow.
- Outcome. Write the map into this note, with the fitted law. Stage 2 is open
  for the region where the nested rule pays. If the map is empty for both
  integrators, mark the reciprocal-space part closed. Go to stage 3 in either
  case, since it does not depend on this one.

### Stage 2: a nested adaptive density matrix, only if stage 1 passes for it

This stage builds `integration="adaptive"` for the mean field of a state with a
gap. It is not a quantics method. It is here because it is what the probes point
to for the first case of the question. It also needs the maintainer's word that
gaps of this size are the use, see the decisions below.

- Where. A new `dmtk/adaptivedm.py` that returns the same dictionary
  `{d: matrix}` as `simplexdm.get_dm`, and one more entry in `dm_integrations` of
  `scftk/densitydensity.py`. The qtci branches of that file show every place a
  backend is wired: the Fermi level, the density matrix and the band energy.
  Load `new-feature` and `error-conventions` first.
- The rule. The nested Gauss-Kronrod rule that stage 1 measured, `quad_vec` with
  `norm="max"`, as `dostk/adaptivedos.py` calls it, with the points of one panel
  diagonalized in one batch. Not the Simpson rule of `integration.py`, whose
  counts were not measured.
- Scope. Dense Hamiltonians in 1D and 2D with a gap at the Fermi level, at any
  temperature the loop accepts. A state without a gap has a step that the rule
  would bisect without end. It is refused when the rule reaches its panel limit,
  with an exception that names `integration="triangle"` for a normal state and
  `"ed"` for a Nambu one.
- The Fermi level. The chemical potential enters the Nambu Hamiltonian, so each
  trial value is a new integral. The loops already move it by one step per
  iteration on the charge of the paired state
  ([`tetrahedron_density_matrix.md`](tetrahedron_density_matrix.md), "The Fermi
  level of a superconductor"), and the charge is the trace of the same integral,
  so no second integral is needed. For an insulator the level is found once on a
  coarse mesh and kept inside the gap.
- The error floor. The points change from one iteration to the next, so the
  tolerance of the rule is a floor for the self-consistency, as `npol` is for
  the KPM mean field. Tie the default `maxerror` to it and say so in the
  docstring.
- Tests, each an invariant. The entries agree with `"ed"` on a converged mesh
  for a frozen Nambu state of low symmetry with complex entries and a nonzero
  `d`. The mean field reaches the state of `"ed"` from two random guesses. The
  result does not depend on the number of starting panels. The filling is held
  to the tolerance. A metal is refused.
- Pass. On a stage 1 model where the nested rule pays, with the pairing found by
  the loop:
  the state of `"ed"` to $10^{-4}$ of the pairing, with at least 5 times fewer
  diagonalizations and a lower wall time per iteration.
- Documentation. The five surfaces of `new-feature`, with `user-guide-voice`
  loaded, and the mesh law of this note in the mean-field page.

### Stage 3: the measurement for a quantics operator in real space

This is the extension of the quantics library that fits cells with many sites.
The site index of a regular lattice is a smooth coordinate, so a Hamiltonian
with a slow modulation (a moiré potential, a charge density wave, a vortex
lattice) is a matrix product operator of small bond dimension, and the Chebyshev
recursion of the density matrix can run on operators instead of vectors.
[`unfolding.md`](unfolding.md) left this open ("the next decision is whether
`qtcitk/` should get an MPO Chebyshev expansion; no measurement yet"). This stage
is that measurement, in a script next to this note,
`qtt_realspace_operator_probe.py`.

- Sources first. The method is not in the codebase, so it starts from the TeX of
  arXiv:2512.18397, of the self-consistent method of the same line
  ([`method_combinations.md`](method_combinations.md) calls it "the billion-site
  self-consistent method" and gives no identifier, so find it in the references
  of the first) and of arXiv:2607.00991, whose open code is the benchmark. The
  earlier notes read these as search excerpts only. If they do not fix the
  recursion and its truncation, or the second paper cannot be identified, stop
  and ask the maintainer.
- The operator. A chain of $2^R$ sites and a square lattice of
  $2^R\times 2^R$ sites, first-neighbor hopping, chemical potential $-0.8$ and an
  onsite modulation $0.5\cos(2\pi x/\lambda)$ with $\lambda=34\varphi$ sites,
  $\varphi$ the golden ratio (the product of two such cosines in 2D). Then the
  same with a Nambu block and a uniform s-wave $\Delta$ = 0.1 and 0.03. The
  hopping is a shift operator, built analytically with its carries, since a cross
  interpolation seeded on the diagonal can miss them. The onsite term is a
  diagonal operator from a cross interpolation of the function. The bits of $x$
  and $y$ are interleaved scale by scale, as in `qtcitk/meshfields.py`, and the
  Nambu index is one more site of dimension 2 at the start of the train.
- The recursion. $T_{n+1}=2\tilde H T_n-T_{n-1}$ with
  `qutecipytk.contract(..., algorithm="zipup")` for the product, `add` and
  `compress` of `qutecipytk/tensortrain/core.py` for the sum and its truncation
  after every step, up to the order that the gap needs with the Jackson kernel.
- What to record. The largest bond dimension of $T_n$ against $n$ and against
  the tolerance of the truncation. The largest error of the onsite density and
  of the onsite pairing against exact diagonalization at $R\leq 12$ in 1D and
  $R\leq 6$ in 2D. The wall time of one density matrix (the onsite density and
  pairing of every site) against the sparse KPM mean field with `kpm_radius`
  (`scftk/densitydensity_kpm.py`) at $10^4$ and $10^5$ sites and the same number
  of moments, and the size at which the two would cross.
- Pass. The bond dimension saturates with $n$ below 200 at a truncation of
  $10^{-6}$, the errors stay below $10^{-4}$, and the crossing is below $10^6$
  sites. Then write a build plan and hand it to the maintainer, since a new
  engine is an architectural change.
- Stop. Anything else: a bond dimension that grows with $n$ without a plateau,
  an error above $10^{-4}$, or a crossing above $10^6$ sites. Then record the
  curves and close the item in `unfolding.md` too.
- A limit that is known already. A disordered cell, or a cell whose sites are
  not on a regular lattice, has no smooth site coordinate, as the BSE supercell
  showed. The stage is about smooth modulations only.

## Not to be reopened without a new idea

- The quantics interpolation of a lead self-energy or of any function of energy
  with poles.
- More places for the band-ordered fields of `qtcitk/meshfields.py`.

The stacked interpolation of the density matrix is not on this list. On one band
it is within a factor 4 of the nested rule, and stage 1 gives it a fair run with
a matched $R$ and both pivot searches. If it does not pass there, it joins the
list.

## Decisions for the maintainer

- Whether a nested adaptive density matrix (stage 2) is wanted at all. It can
  pay at gaps of $0.01\,t$ and below on a cell that is not folded, and only at
  smaller gaps on a supercell, which is a weak-coupling regime.
- Whether the real-space operator (stage 3) belongs in pyqula or stays in the
  tensor-network codes of the group. The measurement is cheap either way.
- An analytic route for the small gap was not measured and is not planned here.
  The triangle method removed $\delta$ from the density of states by integrating
  the sharp resolvent exactly over fields that are smooth. The same idea for a
  superconductor interpolates the normal-state bands and the pairing projected
  on each band, and integrates $\Delta/2E$ and $(1-\xi/E)/2$ exactly over each
  triangle, so the mesh would not depend on $\Delta$. It is exact only when the
  pairing does not mix bands, and on a large cell the minibands are as close as
  the gap, so it needs a derivation and a paper before a line of code. The
  tetrahedron treatment of the gap equation in density functional theory for
  superconductors is where to look first.
- A check that costs little: a Nambu Hamiltonian maps the occupied states at
  $-k$ onto the empty states at $k$, so half of the mesh gives the whole density
  matrix. We did not find this in `dmtk/fulldm.py` by a search, and did not
  verify that it is absent.

## Sources

None of these was read for this note. Each has to be read from its TeX source
before it is used or cited. The first two are given without an identifier, since
we could not verify one today.

- Iterated adaptive integration of Green's functions over the Brillouin zone,
  with a cost that grows like a power of $\log(1/\eta)$ in the broadening.
  Identified on 6 December 2026 as arXiv:2211.12959.
- The tetrahedron integration of the gap equation in density functional theory
  for superconductors. The best candidate found on 6 December 2026 is
  arXiv:1610.07329, which is not certain.
- Tensor networks for spectroscopy of super-moiré systems: arXiv:2512.18397.
- Quantics cross interpolation of tight-binding Hamiltonians into matrix
  product operators: arXiv:2607.00991.
