# Quantics and the response functions: what was measured, and a plan

This note answers one question of 6 December 2026. Can a quantics cross
interpolation hold the whole function of $\omega$, $k$ and $q$ behind a
response $\chi(q,\omega)$, so that the response is one contraction over an
index? And does a cross interpolation whose pivots give many frequencies at no
cost change the answer? The note records what the older notes already settle,
one probe of the exact ranks, and a plan in stages for what does accelerate
the response. The probe is in
[`qtci_response_probe.py`](qtci_response_probe.py). Nothing in `src/` was
changed.

The short answer has three parts. The train of the Lindhard integrand does not
pay, in any ordering of its bits, and pivots with free frequencies do not
change this. The idea of one contracted index is right in another form: with
the denominator written as an integral over time, the sum over $k$ is a
convolution, so the response is a product in real space and time. In quantics
this product compresses in 1D and does not compress in 2D. On a dense mesh,
with fast Fourier transforms, the same product gives every $q$ of the mesh for
the cost of one, and the local response without the loop over pairs of
k-points. This dense route is what the stages below plan.

## What the older notes already settle

- The train of the integrand of $\sigma(\omega)$ with $\omega$ as a third
  quantics variable was tried in November. At $R_k=8$, $R_\omega=6$ and
  $\delta=10^{-2}$ it diagonalized 73% of the k-points at rank 404, with an
  error of $9\times 10^{-3}$
  ([`qtci_optical_response.md`](qtci_optical_response.md), "QTCI of sigma
  itself: a loss"). This is the present idea at $q=0$.
- The pivots with free frequencies exist already. The cross interpolations of
  `qtcitk/meshfields.py` read a cache with one entry per k-point, so a k-point
  is diagonalized once and every other value at that k-point costs a lookup.
  `qtci_stacked_fields` adds the index of the field as one more site of the
  train, which is the form "one pivot, many values". The 73% above is counted
  in diagonalizations, so it has this gain inside.
- The bands at $k+q$ of a $q$ on the mesh are the bands of the mesh,
  reindexed, so the dense sum diagonalizes the mesh once for every $q$ and
  every $\omega$ ([`chi_grid_kernel.md`](chi_grid_kernel.md)). No
  interpolation can need fewer diagonalizations than its rank, so the count
  to beat is the mesh itself.
- The local response, `q=None`, costs $n_k^{2d}$, about 6 hours at the default
  `nk=60` in 2D by extrapolation. Its repair, a route through the local
  spectral matrices, was described and not built, by a decision of 30 November
  2026 ([`spinon_response.md`](spinon_response.md), "The binned local response
  of `q=None` is not built", and entry 4 of [`open_items.md`](open_items.md)).

## The two forms of the idea

In the convention of `chitk/gridchi.py`, with $a$ a state at $k$ and $b$ a
state at $k+q$,

$$
\chi_{ij}(q,\omega)=\frac{1}{N_k}\sum_k\sum_{ab}
\frac{(f_a-f_b)\,\langle a|A_i|b\rangle\langle b|B_j|a\rangle}
{e_a-e_b-\omega+i\delta}.
$$

The literal form of the idea interpolates the summand $F(\omega,k,q)$ and sums
its train over the bits of $k$. The summand is sharp on the surface
$\omega=e_a(k)-e_b(k+q)$, with a width $\delta$, and this surface is curved.

The second form uses $1/(x+i\delta)=-i\int_0^\infty dt\,e^{i(x+i\delta)t}$,
which separates the state at $k$ from the state at $k+q$:

$$
\chi_{ij}(q,\omega)=-i\int_0^\infty dt\,e^{-i\omega t-\delta t}\,C_{ij}(q,t),
$$

$$
C_{ij}(q,t)=\frac{1}{N_k}\sum_k\Big\{
\mathrm{Tr}\big[L(k,t)A_iG(k+q,t)B_j\big]
-\mathrm{Tr}\big[G(k,t)^\dagger A_iL(k+q,t)^\dagger B_j\big]\Big\},
$$

with $L(k,t)=f(H_k)e^{iH_kt}$ for the occupied states and
$G(k,t)=(1-f(H_k))e^{-iH_kt}$ for the empty ones. The sum over $k$ is a
convolution, meaning that with $L(k,t)=\sum_R L(R,t)e^{ikR}$ and the same for
$G$, the first term is $\sum_R e^{iqR}\,\mathrm{Tr}[L(-R,t)A_iG(R,t)B_j]$. So
the objects to hold are one-particle propagators, functions of $R$ and $t$
only, and $q$ never enters an interpolation. The mean over the $q$ of the
mesh, the local response, is the term $R=0$. In imaginary time this is the
space-time method of the GW community. In real time and in quantics it is the
bubble of arXiv:2602.22372, see the section on what the papers say.

## The probe

The probe builds dense arrays on closed-form models and computes the exact
rank of every cut of their quantics trains, so no pivot search enters. The
rank of a cut is the number of singular values to keep for a discarded tail of
$10^{-4}$ of the Frobenius norm. The response is the density response of one
site. The models are a gapped two-band chain (hoppings 1 and 0.6, staggered
onsite energy 0.3) at $T=0$, a one-band chain at $\mu=-0.6$, and the honeycomb
lattice with a sublattice mass 0.3 at $T=0$. In 1D the mesh has $2^{10}$
k-points, $2^5$ values of $q$, $2^8$ frequencies on $[0,4]$ and $2^{11}$
times. In 2D it has $2^7$ k-points per direction and $2^{10}$ times. The time
runs up to $t_{max}=\ln(10^4)/\delta$. The bits are interleaved, the coarsest
first, which was the best or close to the best of the orderings tried (three
for the integrand, two for the propagators).

The gapped chain, the largest rank of each object:

| $\delta$ | $F(\omega,k,q)$ | $g(k,t)$ | $g(r,t)$ | $\chi(r,t)$ | $\chi(q,t)$ | $\chi(q,\omega)$ |
|---|---|---|---|---|---|---|
| 0.2 | 156 | 39 | 30 | 62 | 70 | 28 |
| 0.1 | 234 | 63 | 38 | 89 | 113 | 41 |
| 0.05 | 348 | 104 | 47 | 124 | 204 | 52 |
| 0.025 | 469 | 178 | 69 | 199 | 363 | 77 |

The one-band metal, with the propagator of the empty states:

| $T$ | $\delta$ | $F(\omega,k,q)$ | $g(k,t)$ | $g(r,t)$ | $\chi(r,t)$ | $\chi(q,t)$ | $\chi(q,\omega)$ |
|---|---|---|---|---|---|---|---|
| 0.05 | 0.1 | 271 | 120 | 53 | 127 | 215 | 52 |
| 0.05 | 0.025 | 438 | 305 | 79 | 281 | 615 | 107 |
| 0 | 0.1 | 299 | 111 | 52 | 160 | 235 | 54 |
| 0 | 0.025 | 433 | 289 | 82 | 381 | 618 | 130 |

The gapped honeycomb lattice. The last two columns are the numbers that the
train holds, $\sum 2r^2$ over its cuts, against the $1.68\times 10^7$ entries
of the dense array:

| $\delta$ | $g(k,t)$ | $g(r,t)$ | $\chi(r,t)$ | $\chi(q,t)$ | $\chi(q,\omega)$ | train of $g(r,t)$ | train of $\chi(r,t)$ |
|---|---|---|---|---|---|---|---|
| 0.4 | 256 | 145 | 256 | 374 | 100 | 1.6e5 | 3.3e5 |
| 0.2 | 495 | 260 | 521 | 806 | 185 | 4.1e5 | 1.3e6 |
| 0.1 | 861 | 439 | 1118 | 1490 | 326 | 1.1e6 | 5.8e6 |
| 0.05 | 1022 | 633 | 1663 | 2038 | 718 | 2.0e6 | 1.4e7 |

The mesh of 128 points does not resolve $\delta=0.05$, so the last row is at
the limit of its grid and its ranks are a lower bound. In the same run the
response from the product in real space and time agrees with the direct sum
over $k$ to $8\times 10^{-5}$ at $\delta=0.2$ and to $10^{-3}$ at
$\delta=0.025$ on the gapped chain, with a plain trapezoid in time. This
difference is the time step and the cut at $t_{max}$, see the quadrature
below.

## What we read from the probe

Why does the literal form lose? Its rank grows like $\delta^{-0.5}$ already
in 1D, from 156 to 469, and it is 5 to 7 times the rank of the propagator in
real space. A train of rank $r$ needs at least $r$ pivots on each side of a
cut. In 1D the rank at $\delta=0.025$ is half of the 1024 k-points, and the
dense sum diagonalizes each of them once. So the interpolation cannot save
diagonalizations, and what is left to save is the sum itself, which the
convolution does better. Free frequencies lower the cost of one pivot. They
do not lower the number of k-points that the rank asks for, and the rank is
set by the curved resonance surface.

Why does the product compress in 1D and not in 2D? The propagator
$e^{-iE(k)t}$ at a time $t$ has structure at the scale $1/vt$ in the whole
zone, and not only near a surface. In real space this is the light cone,
filled with oscillations whose wave vector depends on $r/t$. In 1D the rank
of $g(r,t)$ grows like $\delta^{-0.4}$ and stays below 90. In 2D it grows
like $\delta^{-0.8}$ where the mesh resolves $\delta$, and the rank of the product
$\chi(r,t)$ grows like $1/\delta$. At $\delta=0.1$ the train of $\chi(r,t)$
holds a third of the dense array at rank 1118, and a product of two trains of
rank 439 followed by a compression costs far more than a fast Fourier
transform of $1.7\times 10^7$ numbers. The result $\chi(q,\omega)$ does not
compress either, rank 326 at $\delta=0.1$.

So the quantics route is closed for the response at real frequencies in 2D,
and by extension in 3D, which was not probed. Two corners stay. In 1D the
propagators compress, but a dense chain is cheap already. In imaginary time
the propagators are smooth, which is the case the quantics papers treat, and
it gives the static response only.

## Patches

A patched train fixes the coarsest bits and holds one train per patch, and the
papers below use it for the same product. The probe measures it on the 2D
arrays: the $l$ coarsest bits of $x$ and $y$ are fixed, with $r$ centred so
that a patch is a region of space, and each patch gets the tail
$10^{-4}|\chi|/\sqrt{\text{patches}}$, so the total error is that of one
train. A patch with a norm below its tail is empty. For $\chi(r,t)$, with
the numbers held and the largest rank of a patch:

| $\delta$ | one train | 16 patches | 256 patches | patches not empty, of 256 |
|---|---|---|---|---|
| 0.4 | 3.3e5, 256 | 2.1e5, 123 | 1.8e5, 61 | 50 |
| 0.2 | 1.3e6, 521 | 9.1e5, 222 | 8.7e5, 63 | 143 |
| 0.1 | 5.8e6, 1118 | 4.4e6, 316 | 4.6e6, 88 | 256 |

The rank of a patch falls, as it has to for a smaller array, but the numbers
held fall by 1.3 to 1.8 only, and for $g(r,t)$ at $\delta=0.1$ they grow, from
1.1e6 to 1.6e6. Patches in time as well hold more numbers in every case. The
empty patches are the region outside the light cone, and at $\delta=0.1$ the
light cone fills the mesh of 128 cells. So the patches hold what the light
cone holds, a quarter of the dense array at $\delta=0.1$, and a dense product
on that region costs less than the same numbers in trains.

## What the papers say

A second model read these from their TeX sources on 6 December 2026. No paper
found contradicts the reading above, and two qualify it.

- arXiv:2602.22372 computes the same product, $\chi^R_0(r,t)$ from
  $G^<(-r,-t)G^R(r,t)$, on the 2D square lattice at real frequency with
  patched trains, $R_k=8$ and 12 bits of frequency, at a tolerance of
  $10^{-3}$ (its section "Real frequency axis"). It stops at $\delta=0.2$ and
  0.3, where a larger bond cap "exhausted available memory" on a machine of
  128 GB. It does not compare with a dense transform. Its section on the
  Matsubara axis gives a rank that grows like $\delta^{-1/2}$ for a curved
  Fermi surface.
- arXiv:2210.12984 finds, for the Matsubara $G(k)$ of a 2D model in patches,
  a bond dimension per patch that stays constant at low temperature and a
  number of active patches that grows linearly with $\beta$ (its section
  "Momentum dependence: 2D case"). This is the argument for patches, and the
  section above is its test on our arrays in real time.
- The nonequilibrium papers arXiv:2312.03809 and arXiv:2412.14032 keep $k$ as
  a dense label and compress the times only. The second gives a rank of order
  one for a free $G_k(t,t')$ at fixed $k$. So time at a fixed $k$ compresses,
  and what does not compress is $k$ and $t$ together.
- arXiv:2211.12959 and arXiv:2406.15466 integrate over the zone with an
  iterated adaptive rule, at a cost that grows like a power of
  $\log(1/\eta)$, for one frequency and $q=0$ at a time. This is a reference
  for a single point at a small broadening, and it gives neither every $q$
  nor the local response.

## The dense route in real space and time

The identity above is exact on the mesh, so the dense route returns the
number of the grid kernel on the same mesh, at the tolerance of its time
integral. Three properties make it cheap.

- The local response needs no pair of k-points. It is the term $R=0$, a
  product of the means over the mesh $L_0(t)$ and $G_0(t)$. The cost is
  $N_kN_t$ instead of $N_k^2$.
- Every $q$ of the mesh comes from the same transforms. Per time, two
  transforms take $L$ and $G$ from $k$ to $R$, the traces are taken per $R$,
  and one transform per frequency takes the result from $R$ to $q$. The cost
  is $N_kN_t\log N_k$ instead of $N_qN_k$ pair sums. The dressed local
  response needs every $q$ on its own, so this is the route that covers it.
- A site operator reads only the rows of its site, as in
  `simplexchi._sandwich`, so only those blocks of $L$ and $G$ are built.

The time integral has two parameters, and both follow from numbers the code
has. The cut $t_{max}=\ln(1/\epsilon)/\delta$ leaves a relative error
$\epsilon$. The step is set by $\Omega$, the largest $|e_a-e_b|$ plus the
largest $|\omega|$. A trapezoid with half weight at $t=0$ replaces $1/z$,
$z=e_a-e_b-\omega+i\delta$, by $(dt/2)\cot(z\,dt/2)$, exactly, meaning a
relative error $(z\,dt)^2/12$ per pair, which is smallest on resonance. The error
comes from the end $t=0$ only, since the other end is damped, so Gregory
weights on the first few points raise the order. The number of times is then
about $\Omega\ln(1/\epsilon)/\delta$ times a constant of order one, which
stage 1 measures. This is the difference from the binned route of the older
note: there is no bin, and the tolerance is one number with a known law.

What the time form does not reproduce is the rule for degenerate pairs of
`chiAB.lindhard_pair`. A pair with $|e_a-e_b|$ below `DEGENERATE_TOL` gets
the factor $i\delta f'(e_a)$, and in the time form it gets zero, since
$f_a=f_b$. At $T=0$ the rule gives zero too. At finite $T$ the term has to be
added. For a $q$ of the mesh these are the pairs of the kernel that are
degenerate. For the local response they are the groups of equal energy over
the whole mesh, which symmetry makes common, and each group contributes
through its projector on the sites.

## Stages

Each stage names its files, its baseline, what counts as a pass and when to
stop. Method development uses the usual models: Opus writes, with the model
given explicitly in every agent call, and a second model reads the physics
and the bounds of the tests. Load `new-feature` and `error-conventions`
before stage 1. Every calculation runs on the workstation, as the local notes
say.

### Stage 1: the local response from the local propagators

- Where. A new `chitk/timechi.py` with the kernel, called from the `q=None`
  branch of `chiAB.chiAB` and from `localspinchi._bubbles_on_mesh` for the
  bare local response. It reads the bands from `gridchi.mesh_bands`, so the
  memory budget `simplexchi.max_memory_gb` and the batches stay as they are.
- The kernel. For each batch of k-points and each chunk of times, add
  $U\,\mathrm{diag}(f e^{iet})\,U^\dagger$ and
  $U\,\mathrm{diag}((1-f)e^{-iet})\,U^\dagger$, on the rows and columns of the
  operator sites only, to $L_0(t)$ and $G_0(t)$. Then form $C_{ij}(t)$ from
  the two traces and add its transform to $\chi_{ij}(\omega)$, one matrix
  product per chunk. The occupations come from `gridchi.occupations`, and the
  `occupations` object and `fdeg` of `chi_grid` pass through.
- The quadrature. Gregory weights at $t=0$, the step from $\Omega$ and the
  cut from $\delta$ and a tolerance with a default of $10^{-8}$. Start from
  the trapezoid and check the cotangent law above on one pair first, since it
  is a closed form.
- The degenerate pairs. Group the energies of the mesh within
  `DEGENERATE_TOL`, and add the term of each group. Compare with the grid on
  a metal at finite $T$ before anything else is built on it.
- Baseline. `chi_grid` with `q=None` on the same mesh, the same $T$ and
  $\delta$.
- Tests, each an invariant. The time route and the grid agree on the same
  mesh for a spinful cell of low symmetry with complex hoppings, at $T=0$ and
  at a finite $T$ on a metal, for `mode="matrix"`. The result does not change
  when the tolerance of the quadrature is tightened. One case each, on the
  smallest mesh that shows it.
- Pass. Agreement with the grid to $10^{-7}$ relative at the default
  tolerance on the test models, and the bare local response of the square
  Kondo lattice of [`spinon_response.md`](spinon_response.md) at `nk=20` in
  under 10 s, where the pair loop takes about 5 minutes by the extrapolation of
  that note.
- Stop. If the degenerate pairs cannot be matched to the grid at finite $T$
  below $10^{-6}$, record what was found and ask the maintainer, since the
  rule at the tolerance is known to jump
  ([`tetrahedron_susceptibility.md`](tetrahedron_susceptibility.md), "What is
  left open").
- Not in this stage. The triangle integration, the GPU path, the pair basis
  and `ij_mode="accelerated"` keep their kernels.

### Stage 2: every $q$ of the mesh at once

- Where. The same module, a function that returns $\chi_{ij}(q,\omega)$ on
  the whole mesh, and its use in the dressed local responses
  (`chi_AB_RPA`, `chi_ops_RPA`, `localspinchi.spin_chi` with `q=None`), which
  today loop over $q$.
- The kernel. Per chunk of times, `numpy.fft` of the blocks of $L$ and $G$
  over the mesh, the traces per $R$, and the transform in time added to
  $\chi_{ij}(R,\omega)$. At the end one transform from $R$ to $q$. The
  degenerate pairs of each $q$ come from the existing kernel, restricted to
  them.
- Memory. $\chi_{ij}(R,\omega)$ holds $N_k N_\omega n_{op}^2$ numbers. When it
  does not fit `max_memory_gb`, the call falls back to the loop over $q$, as
  the shared diagonalization does today.
- Baseline. The loop over $q$ of `chi_grid`.
- Tests. The map agrees with `chi_grid` at three $q$ of the mesh, one of them
  $q=0$ and one on the zone boundary, where the sign of the phase matters. The
  dressed local response agrees with the loop on a small mesh.
- Pass. $10^{-7}$ relative, and the dressed local response at `nk=20` in 2D
  at least 20 times faster than the loop.
- Open after this stage, for the maintainer. Whether `magnon_bands` and
  `plasmon_bands` read their path from the map when the path lies on the
  mesh.

### Stage 3: the static response in imaginary time, a measurement first

For a state with a gap at $T=0$, $1/(e_b-e_a)=\int_0^\infty d\tau\,
e^{-(e_b-e_a)\tau}$, in principle with a quadrature of a few tens of nodes, so the static
$\chi(q,0)$ on the whole mesh costs a few tens of transforms. The nodes are
the minimax grids of the cubic-scaling RPA, which depend only on their number
and on the ratio of the largest to the smallest transition energy, here the
bandwidth over the gap. Their tables are in the GreenX library
(arXiv:2403.06709). This is the
map that a search for the ordering vector of an RPA instability needs. For a
metal the triangle integration is the tool
([`tetrahedron_susceptibility.md`](tetrahedron_susceptibility.md)), and this
stage does not replace it. Measure first, in a script next to this note: the
number of nodes for $10^{-8}$ against the ratio of the bandwidth to the gap,
and the wall time against the loop over $q$ of the grid at `nk` = 64 and 256.
Build only if the map is at least 20 times faster. This is also the one place
where a quantics train could return, for a mesh beyond what a dense transform
holds, and it would start from the papers below.

## Not to be reopened without a new idea

- The cross interpolation of the Lindhard integrand in $(\omega,k,q)$, in any
  ordering, with or without batched pivots.
- Quantics trains of real-time propagators or of $\chi(q,\omega)$ in 2D and
  3D, in one train or in patches. What the probe leaves untested is a mesh
  much larger than the light cone, where the patches outside it are empty and
  a dense product restricted to the cone is the baseline to beat.

## Decisions for the maintainer

- Whether stage 1 reopens the decision of 30 November 2026 on the local
  response. What changed is that the time form has no bin, and that stage 2
  covers the dressed response.
- How the route is chosen: by the code, from an estimate of the two costs, or
  by a keyword of the public calls. On a large cell with a small mesh the
  pair loop stays the cheaper one.
- Whether the default `nk=60` of the spin-response family is revisited once
  `q=None` no longer costs $n_k^{2d}$.

## Sources

The identifiers were checked against arXiv and Crossref on 6 December 2026 by
a second model, which read the TeX sources for what the section on the papers
quotes. Each paper still has to be read from its source by whoever builds on
it.

- The space-time method, in imaginary time: Rojas, Godby and Needs,
  Phys. Rev. Lett. 74, 1827 (1995), and the full account in
  arXiv:cond-mat/9805246.
- Quantics trains of correlation functions: arXiv:2210.12984. It covers
  imaginary time and momentum, and also local real-time and real-frequency
  data without a momentum.
- Quantics cross interpolation: arXiv:2303.11819, and the library paper
  arXiv:2407.02454.
- The patched bubble in 2D: arXiv:2602.22372, with the codes
  TCIAlgorithms.jl and PartitionedMPSs.jl of tensor4all.
- Quantics in the time variables of nonequilibrium Green's functions:
  arXiv:2312.03809 and arXiv:2412.14032.
- Iterated adaptive integration over the zone: arXiv:2211.12959, and the
  optical conductivity in arXiv:2406.15466, with the code AutoBZ.jl.
- Minimax grids in imaginary time: Kaltak, Klimes and Kresse, J. Chem. Theory
  Comput. 10, 2498 (2014), and the GreenX tables, arXiv:2403.06709.
- An independent open code for $\chi(q,\omega)$ of a tight-binding model, by
  propagation in real time of random states: TBPLaS, arXiv:2209.00806, with
  the method in arXiv:1103.5350. It is the outside benchmark for stages 1
  and 2, next to the grid kernel.
