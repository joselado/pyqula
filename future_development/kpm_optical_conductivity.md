# The Chebyshev (KPM) Kubo conductivity: what is built and what is left open

The linear conductivity of a system with 10^4 to 10^6 orbitals cannot go through the bands: a
supercell of that size has no affordable diagonalization, and a finite flake has no k-mesh.
Since 6 November 2026 `conductivitytk/kpmkubo.py` computes it from a Chebyshev expansion of
the Hamiltonian with random vectors. Two entry points use it:

- `h.get_optical_conductivity(integration="kpm", ...)` gives the absorptive part of
  sigma_ab(w), so Re sigma_xx(w) and the circular dichroism Im sigma^A_xy(w), and since
  14 November 2026 also the reactive part, see the section on it at the end.
- `h.get_dc_conductivity(fermi=..., ...)` gives the DC tensor from the Kubo-Bastin formula,
  with the Fermi sea, so sigma_xy is the Hall conductivity of a Chern insulator, and since
  14 November 2026 `mode="singleshot"` gives the longitudinal part from the Kubo-Greenwood
  formula, see the section on it at the end.

This note records the formulas, what was measured, where the band path is still the better
choice, and what is not built.

## The formulas

We rescale the Hamiltonian into (-1,1), H~ = (H - b)/a, with the edges from Lanczos padded by
5%. Everything comes from one object, the double moment

    mu^ab_nm = g_n g_m Tr[v_a T_n(H~) v_b T_m(H~)] / V,

with g_n the kernel and V the number of k-points times the cell volume. The velocity is the one
of `conductivity.py`, v_a = i sum_R t_ij(R) d^a_ij exp(2 pi i k.R) with the full bond vector
d_ij = R + r_j - r_i, built entry by entry on the sparse hoppings. For a finite system this is
v = i[H,X]. Because the operator is the same, the two paths share every sign convention.

With the broadened delta function delta(E - H) = sum_n phi_n(E) T_n(H~), where
phi_n(E) = (2 - delta_n0) T_n(x)/(pi a sqrt(1 - x^2)) and x = (E - b)/a, the spectral density
of two currents is Tr[v_b delta(E - H) v_a delta(E' - H)]/V = sum_nm mu^ab_nm phi_n(E') phi_m(E).
In the eigenbasis this is sum_nm v^a_nm v^b_mn delta(E - E_n) delta(E' - E_m)/V, meaning that
it is the numerator of the Lehmann sum of `conductivity.py` with the two energies kept apart.

The absorptive part follows from the delta-function part of the Lehmann sum:

    sigma^H_ab(w) = pi int dE [f(E) - f(E + w)]/w  Tr[v_b delta(E-H) v_a delta(E+w-H)]/V.

The diagonal is Re sigma_aa, and the off-diagonal imaginary part is Im sigma^A_xy. At w = 0 the
ratio becomes -df/dE, so the Drude peak is the same formula. The energy integral runs on
Chebyshev-Gauss nodes, which absorb the 1/sqrt(1 - x^2) of the first delta, and a numba kernel
builds T_n(x + w/a) of the second by its recursion.

The DC tensor is the Kubo-Bastin formula. We re-derived the Chebyshev form of Garcia, Covaci and
Rappoport (PRL 114, 116602 (2015), arXiv:1410.8140, from the TeX source) with
G+(e) = -i sum_n (2 - delta_n0) exp(-i n arccos e) T_n(H~)/(a sqrt(1 - e^2)). The derivative of
G gives their Gamma_nm, and the prefactor is

    sigma_ab = 1/(pi a^2) int de f(a e + b) sum_nm (2-delta_n0)(2-delta_m0) mu_nm Gamma_nm(e)/(1-e^2)^2,
    Gamma_nm(e) = (e - i n s) exp(i n t) T_m(e) + (e + i m s) exp(-i m t) T_n(e),

with s = sqrt(1 - e^2) and t = arccos e, which is their Eq. (3) with 4/Delta E^2 = 1/a^2. There
is one trap in the sign. Garcia writes v_a delta v_b dG+ - v_a dG- v_b delta, and in the
Lehmann representation this gives the antisymmetric part with the opposite sign of the retarded
Kubo formula of `conductivity.py`. The order of Crepieux and Bruno, v_a dG+ v_b delta -
v_a delta v_b dG-, gives the retarded one. So the code uses Garcia's expression with a and b
exchanged. We checked it against the band path, which gives sigma_xy 2 pi = -C with the C of
`h.get_chern()`, for both signs of the Haldane flux. The moments do not depend on the Fermi
level or on T, so a scan over Fermi levels costs one more energy integral each.

## Resolution: what delta means here

`delta` keeps the meaning it has in the band modes: the half width of the absorption line of
one transition. A transition has two broadened deltas, at E_n and at E_m. Two Lorentzians of
half width eta convolve into one of half width 2 eta, so with the Lorentz kernel each delta gets
eta = delta/2 and the line is the Lorentzian of `integration="grid"`. With the Jackson kernel
two Gaussians give a Gaussian of half width sqrt(2) eta, so eta = delta/sqrt(2), and the line is
a Gaussian with no tails, narrower by sqrt(1 - x^2) towards the band edges. In both cases
the number of moments is 2 npol, the package convention of `kpmtk/kernels.py`, and npol
is about a/delta, so a delta of 0.05 t on a spectrum of half width 3.2 t needs npol of 100 to 200.

There is one more difference with the band path, and it is a property of the formula, not an
error. The KPM weight of a transition is [f(E) - f(E + w)]/w evaluated inside the broadened
deltas, while the band path uses (f_n - f_m)/(E_m - E_n) at the exact energies. Far from a
resonance, in the tail of a Lorentzian, the two differ: at w = 0 in a gapped system the band
path gives a small Lorentzian tail of the interband peak, and the KPM gives nothing. We measured
that the KPM agrees with a Lehmann sum that uses the same two broadened deltas to 2 to 3%, and
with the band path to 3 to 5%, on an 18-orbital cell at the same k-mesh.

## Cost and memory

Per random vector and k-point the code builds the left set L_n = T_n(H~) v_a |r> and the right
set R_m = v_b T_m(H~) |r>, and mu_nm = L_n^dagger R_m is one dense complex matrix product per
pair of directions. That is 2M sparse products and N M^2 operations at BLAS speed for M = 2 npol
moments. The memory is 2 nd N B complex numbers, with nd the number of Cartesian
directions and B the number of polynomials stored at once. B comes from `memory=` (in GB, 2 by
default). When B < M the left set is recomputed M/B times, so a small budget costs sparse
products but never memory. We use mu^ba = (mu^ab)^T, so in 2D three products are needed and not
four. The sparse product is a numba kernel parallel over the rows, which falls back to a serial
version below 5e4 nonzeros, because the thread launch costs more than the product there (this
took the Hall test from 43 s to 6.6 s). The random vectors run one after the other, because
running them in parallel multiplies the stored set.

The post-processing does not depend on N. Both integrals are linear in mu, so we evaluate them
per random vector, and the spread gives the error bar.

## What was measured

All the runs are on four cores of a workstation that other jobs shared, so a wall time can be
off by a factor of two in either direction. T = 0.02 t unless said otherwise. The error of a
spectrum is the largest deviation over 81 frequencies in [0, 4t], divided by the peak of the
reference.

### The mid-size cell against the bands

The model is the gapped honeycomb lattice (sublattice imbalance 0.5, gap 1t) in a 12x12
supercell, 288 orbitals, with uniform onsite disorder of width 0.6t, below the gap. For
`integration="grid"` this is affordable. The first question is how far the Gamma point of this
cell is from the converged k-mesh of the band path:

| delta | grid nk=4 against nk=6 | grid nk=1 against nk=6 |
| --- | --- | --- |
| 0.1 | 0.5% | 39% |
| 0.05 | 1.9% | 68% |
| 0.025 | 5.0% | 93% |

So 288 orbitals at the Gamma point are still far from the thermodynamic limit, and the cell is
a check of the method, not of the physics. The KPM with the Lorentz kernel and the exact trace,
against the band path on the same k-points:

| delta | npol | KPM nk=1 against grid nk=1 | time |
| --- | --- | --- | --- |
| 0.1 | 96 | 4.5% | 10 s |
| 0.05 | 192 | 2.4% | 14 s |
| 0.025 | 384 | 1.5% | 43 s |

At nk=2 and delta=0.05 it is 2.4% against the grid at nk=2. The residual goes down with npol,
since it is the difference between the Lorentz kernel and a true Lorentzian and the occupation
weight in the tails (see the resolution section). With the Jackson kernel the difference with the
Lorentzian grid is 30% at delta=0.05: this is the line shape (a Gaussian is about 1.5 times
taller at the same half width), not an error, so a KPM curve is laid over a grid curve only
with `kernel="lorentz"`.

The random vectors against the exact trace, at the Gamma point. The error bar is the standard
error over the vectors, and the last column is the largest deviation in units of the local
error bar:

| delta | vectors | error against exact | mean error bar | largest deviation | time |
| --- | --- | --- | --- | --- | --- |
| 0.1 | 4 | 12% | 4.6% | 2.8 | 5 s |
| 0.1 | 16 | 10% | 2.4% | 1.6 | 20 s |
| 0.1 | 64 | 2.2% | 1.2% | 1.5 | 87 s |
| 0.05 | 4 | 18% | 4.8% | 3.5 | 11 s |
| 0.05 | 16 | 13% | 2.5% | 2.6 | 65 s |
| 0.05 | 64 | 3.3% | 1.3% | 2.1 | 201 s |
| 0.025 | 4 | 29% | 5.4% | 3.5 | 26 s |
| 0.025 | 16 | 16% | 2.9% | 3.1 | 117 s |
| 0.025 | 64 | 4.7% | 1.5% | 2.6 | 452 s |

The error bar falls as 1/sqrt(vectors), as it should. With 4 vectors it underestimates the error
(3.5 error bars at the worst frequency), which is the small-sample estimate of the spread, so
we quote error bars from 8 vectors or more. A sharper delta needs more vectors for the same
relative error, because each frequency then averages over fewer transitions. At 288 orbitals the
random vectors are expensive: the exact trace (288 basis vectors) is cheaper than 64 random ones.

The f-sum rule. The diamagnetic weight from one Chebyshev expansion of the Fermi function with 16
vectors is W = 0.2861, against 0.2870 from `kubo.sum_rule_weight`. The integral of the KPM
absorption gives 0.2938, 2.4% above. At a single k-point the sum rule holds only when the
k-integral is converged, since it comes from an integration by parts over the Brillouin zone, so
this 2.4% is mostly the Gamma point. For a finite flake, where v = i[H,X], the rule is exact, and
`test_f_sum_rule_of_a_finite_flake` finds the integral within 1% of pi W.

### The Hall conductivity against the Chern number

The Haldane model (t2 = 0.2, Fermi level shifted by 0.3 into the gap) has C = 1 from
`h.get_chern()`, so the target is 2 pi sigma_xy = -1. We use n x n supercells, 8 random vectors
and T = 0.01, with and without onsite disorder of width 1t:

| orbitals | disorder | nk | npol=100 | npol=200 |
| --- | --- | --- | --- | --- |
| 72 | 0 | 1 | -0.976 +- 0.040 | -0.974 +- 0.040 |
| 72 | 0 | 2 | -0.993 +- 0.028 | -0.991 +- 0.028 |
| 72 | 1 | 1 | -0.985 +- 0.048 | -0.983 +- 0.048 |
| 72 | 1 | 2 | -1.000 +- 0.029 | -0.998 +- 0.029 |
| 288 | 0 | 1 | -1.013 +- 0.025 | -1.011 +- 0.025 |
| 288 | 0 | 2 | -1.014 +- 0.007 | -1.011 +- 0.007 |
| 288 | 1 | 1 | -1.024 +- 0.025 | -1.022 +- 0.025 |
| 288 | 1 | 2 | -1.017 +- 0.007 | -1.015 +- 0.007 |
| 100352 | 1 | 1 | | -1.0005 +- 0.0003 (2 vectors) |

The primitive cell with the exact trace and nk=12 gives -1.0008 (this is the test). Every entry
is within about two error bars of -1, the plateau is the same at Fermi levels -0.3, 0 and 0.3 in
the gap, and the error bar at 10^5 orbitals is small with only 2 vectors, because the trace
self-averages in a big cell. The 10^5 run took 77 s with 3.1 GB, after 111 s to build the Haldane Hamiltonian.
The DC sigma_xx is below 1e-6 in the clean cells and of order -1e-4 to -3e-3 with disorder: a
negative DC conductivity is not physical, so this is the noise floor of the Bastin integral and
not a result.

### Large cells

The same disordered gapped honeycomb, now in a 224x224 supercell (100352 orbitals) and a 708x708
supercell (1002528 orbitals), at the Gamma point, with the Jackson kernel. No band calculation
can do these. The time per vector includes the post-processing of 81 frequencies (2 to 11 s,
independent of N), and the memory is the peak resident size:

| orbitals | delta | npol | vectors | time per vector | memory | mean error bar | one-vector spread |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100352 | 0.1 | 86 | 4 | 16 s | 2.1 GB | 0.40% | 0.80% |
| 100352 | 0.05 | 171 | 4 | 30 s | 3.8 GB | 0.48% | 0.96% |
| 100352 | 0.025 | 341 | 2 | 83 s | 7.0 GB | 0.68% | 0.96% |
| 1002528 | 0.1 | 86 | 2 | 56 s | 5.4 GB | 0.08% | 0.11% |
| 1002528 | 0.05 | 171 | 2 | 193 s | 5.4 GB | 0.13% | 0.18% |

Two steps come before the vectors: the Lanczos edges (15 s at 10^5 orbitals, 50 s at 10^6) and
building the Hamiltonian (6 s and 21 s). The runs used a budget of `memory=5`. At 10^5 orbitals
the stored set then fits whole up to npol of about 310, and at 10^6 the budget holds 62
polynomials, so the left set is recomputed 3 times (npol = 86) and 6 times (npol = 171). The
7.0 GB at npol = 341 is above the budget by a conjugated copy of the left block (1 GB), which
was removed afterwards, by the sparse matrices and by the interpreter. These runs were made with
a budget formula that also counted a third block that is never stored, so after the fix a given
`memory=` stores 5/4 as many polynomials.

The time per vector is the second vector; the first one at 10^6 took 145 s and 231 s, since it
also compiles the kernels and builds the sparse operators. The peak of the spectrum is 0.3098 at
10^6 against 0.3101 at 10^5 (delta = 0.1), and 0.3244 against 0.3246 (delta = 0.05), so the
10^5 cell is already converged in size at this resolution.

The one-vector spread, the scatter of a single random vector relative to the peak, is 1% at
10^5 orbitals and 0.1 to 0.2% at 10^6. At 288 orbitals it is about 9%. This is roughly the 1/sqrt(N) of a self-averaging
trace, within the crude spread that 2 to 4 vectors give, and it means a big cell needs one or two
vectors. As a physical check, we compare the 10^5 Gamma-point spectrum with the band path
on three other realizations of the 288-orbital cell at nk=4, with a Gaussian line of the same
half width (the Jackson line shape). The peak sits at w = 2.2t in both, with heights 0.310 and
0.304 at delta = 0.1. The largest deviation is 2.4% at delta = 0.1 and 6.8% at delta = 0.05, the
same size as the spread of the reference over its three realizations (4.0% and 6.6%), so the
small cells limit this comparison, not the KPM.

## What wins and what loses

The KPM wins when the cell is large: at 10^5 orbitals one vector gives the spectrum to 1% in 30 s
at delta = 0.05, and the Hall plateau to 3e-4, where the band path cannot diagonalize at all. It
also wins for a disordered system, where a large cell at the Gamma point is the honest model and a
small cell with a dense k-mesh is not: the 288-orbital cell differs from its own nk=6 limit by
40 to 90% at the Gamma point.

The bands win in three places, and we record them plainly.

- Small cells. At 288 orbitals the band path at nk=4 is converged to 2% in about 15 s, while the
  KPM needs the exact trace or 64 vectors for 2 to 5%. Below a few thousand orbitals,
  `integration="grid"` or `"triangle"` with a k-mesh is the better choice.
- Sharp features. The cost of the KPM grows as npol^2, and npol grows as 1/delta, so halving
  delta costs four times the products (30 s to 83 s per vector at 10^5 orbitals). A clean crystal
  with a sharp edge below the KPM resolution is the case for `integration="triangle"`, which
  integrates the resolvent exactly and resolves delta = 1e-3t.
- The line shape. A KPM curve is a Lorentzian only with the Lorentz kernel, and then only to 2
  to 5%, and a tail far from a resonance carries the occupation weight of the broadened deltas,
  not of the exact energies. The Jackson kernel gives a Gaussian line, narrower towards the band
  edges.

### Time against the diagonalization at matched accuracy (28 November 2026)

One core, an idle machine, the jitted kernels warmed up first. The model is the disordered gapped
honeycomb of the mid-size section (sublattice imbalance 0.5, disorder 0.6) at the Gamma point,
81 frequencies, delta = 0.05, T = 0.05. ED is `integration="grid"` at nk = 1 (diagonalization,
velocities and the Lehmann sum). The KPM uses the Lorentz kernel (npol = 194), with the number of
random vectors needed for a 2% error of the spectrum, n = (s1/0.02)^2 with s1 the measured
one-vector spread relative to the peak, plus the reactive part once:

| N | ED | KPM moments per vector | contraction per vector | reactive part | s1 | vectors for 2% | KPM total | ED/KPM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 72 | 0.007 s | 0.04 s | 0.67 s | 6.7 s | 10% | 27 | 26 s | 1/3600 |
| 288 | 0.13 s | 0.06 s | 0.65 s | 6.6 s | 7.4% | 14 | 17 s | 1/130 |
| 512 | 0.73 s | 0.08 s | 0.95 s | 9.5 s | 8.9% | 20 | 30 s | 1/41 |
| 1152 | 6.2 s | 0.13 s | 0.65 s | 6.7 s | 6.5% | 11 | 15 s | 1/2.5 |
| 2592 | 58 s | 0.27 s | 0.93 s | 9.6 s | 4.8% | 6 | 17 s | 3.5 |
| 4608 | 315 s | 0.46 s | 0.66 s | 6.7 s | 3.6% | 4 | 11 s | 28 |

So below about 1500 orbitals the diagonalization is faster, and the crossover is between 1152
and 2592. The ED time grows as N^3 (a factor 48 to 51 for each factor 4 in N), the moments
linearly, and below 5000 orbitals the KPM time is dominated by what does not depend on N: the
energy contraction of the moments at 81 frequencies (0.7 to 0.9 s per vector) and the
Kramers-Kronig grid of the reactive part (7 to 10 s once). With `reactive=False` and the exact
trace the small cells are cheaper, but the N^3 of ED still wins there. Sizes above 4608 were not
timed in this run; the 10^5 and 10^6 orbital runs above need 16 to 193 s per vector where ED
cannot run at all. The deviation of the 4-vector KPM mean from ED was 7 to 22% of the peak, the
statistical error of 4 vectors plus the Lorentz line shape (2 to 5% with the exact trace).

## What is open

- The GPU. Built on 17 December 2026, double precision by default and single precision on
  request, see the section on the device kernel at the end.
- The reactive part at finite frequency was built on 14 November 2026, see the section on it
  below.
- The second harmonic (SHG). It needs a triple expansion, Tr[v_a T_n v_b T_m v_c T_l], as in
  the second-order formula of Joao and Lopes (J. Phys.: Condens. Matter 32, 125901,
  arXiv:1810.03732, read from the TeX). The cost goes as N npol^3, so it needs a different
  contraction.
- No other code was run as a reference. The checks are against the band path of
  `conductivity.py`, against the Chern number, and against the f-sum rule.
- `intraband=False` and `interband=False` are not available with `integration="kpm"`, since
  the expansion never builds eigenstates. An unknown `integration=` name raises an error that
  lists every accepted name, "kpm" included.

## Repairs of the seventh bug audit

The circular dichroism, the off-diagonal part i Im sigma^A_xy of the
absorptive tensor that the module advertises, was never tested. The only
comparison of `absorptive()` with the band path looked at the diagonal,
on a real Hamiltonian, where sigma^A_xy vanishes anyway, and the Haldane
test goes through `bastin()`. So an exchange of the two Cartesian indices
in the assignment of `absorptive()` would flip the sign of the dichroism
and pass every test. The code itself is right: on the Haldane model
(t2 = 0.2, Fermi level shifted by 0.3, nk = 12, T = 0.05, delta = 0.1, the
Lorentz kernel and the exact trace) the KPM value of sigma^A_xy follows the
Hermitian part (sigma_xy + conj(sigma_yx))/2 of the band path to 2.1e-2,
against a peak of 0.68, while its transpose is 1.37 away.
`test_kpm_circular_dichroism_matches_the_band_calculation` in
`tests/conductivity/test_kpm_conductivity.py` now pins it. On a copy of the
code with the two indices exchanged it fails, while the diagonal test
passes.

## The reactive part, built on 14 November 2026

`integration="kpm"` now returns the full complex tensor, as the band modes do, and
`reactive=False` gives back the absorptive part alone. The reactive part is the
Kramers-Kronig transform of the absorptive one,

    sigma^R_ab(w) = (i/pi) P int dw' sigma^H_ab(w')/(w - w'),

so sigma = sigma^H + sigma^R is the retarded function whose Hermitian part is exactly
`absorptive()`. This was chosen over the first-order formula of Joao and Lopes
(arXiv:1810.03732, read from the TeX), which contracts the moments with a delta on one index
and the resolvent at E +- w on the other and adds the diamagnetic term, all over w: that one
has a different line shape on the
Hermitian part than our two-delta absorptive part, and its two terms cancel as w -> 0, where
the weight is exact only for a converged k-integral. The transform has neither problem.

`reactive_part()` samples `absorptive()` on a uniform grid of spacing delta/8 up to the
bandwidth plus 20 delta, where it vanishes, and continues it to negative frequencies with
sigma^H_ab(-w) = sigma^H_ba(w), which the moments obey exactly since mu^ba = (mu^ab)^T. The
principal value uses hat functions, whose weights [g(d+h) - 2g(d) + g(d-h)]/h with
g(u) = u ln|u| are finite everywhere. On a Lorentzian of half width d the error is 7.6e-2,
2.1e-2, 5.4e-3 and 3.6e-3 of the peak for a spacing d/2, d/4, d/6 and d/8. Without error bars
the transform is done once, on the mean of the moments; with `return_error=True` it is done
per random vector. Its cost is that of `absorptive()` on the grid, about 1300 frequencies at
delta = 0.05: 20 s on the 18-orbital cell of the tests at nk=2, almost all of the call, and
the same order as one vector of the moments at 10^5 orbitals.

What was measured, with the Lorentz kernel and the exact trace:

- The 18-orbital disordered cell at nk=2, delta=0.05, T=0.05: the full sigma_xx(w) follows
  the band path to 3.0% of the peak, against 2.6% for the absorptive part alone, and the
  imaginary part to 2.5%. At delta=0.1 it is 5.2%, the line shape of the kernel (4.5% for the
  absorptive part in the table above).
- The Haldane model (t2=0.2, Fermi level shifted by 0.3), nk=12, delta=0.1: 2 pi Re
  sigma_xy(w=0) = -1.007 against -0.998 from the bands and -C = -1. This is the Hall
  plateau from the Kramers-Kronig integral of the circular dichroism, a route that never uses
  the Kubo-Bastin formula, and the test holds both signs of t2 to 0.02 with the Jackson
  kernel.

## The single-shot longitudinal conductivity, built on 14 November 2026

`h.get_dc_conductivity(mode="singleshot")` is the Kubo-Greenwood formula at zero
temperature (since 24 December 2026 `T` averages it over the thermal window), sigma_aa(E) = (1/pi) Tr[v_a Im G v_a Im G]/V with G = (E + i delta/2 - H)^-1,
the route of Ferreira and Mucciolo (PRL 115, 106601, arXiv:1507.00488). Im G is the series with the
real coefficients Im[(2 - delta_n0) q^n/(a r)] of the resolvent of `bsetk/chebyshev.py`, so
one recursion of the block (v_1 X, ..., v_nd X, X) serves every Fermi level of a batch, and
the cost is linear in the number of moments, about 20 a/eta. Each delta is a Lorentzian of half
width delta/2, so delta keeps its meaning, and the off-diagonal entries are NaN.

What was measured:

- With the exact trace it equals pi sum_nm |v_nm|^2 L(E-E_n) L(E-E_m)/V from the
  eigenstates to 1e-9 on the disordered cell at nk=2, both directions, four Fermi levels.
- A clean ring of 400 sites at half filling gives D/delta with D = 2/pi to 1% (delta=0.2).
- Disordered graphene, 3200 sites, uniform onsite disorder of width 3, 16 vectors:
  sigma_xx = 0.102 +- 0.007, 0.099 +- 0.012 and 0.073 +- 0.011 at E_F = 0 for delta = 0.1,
  0.05 and 0.02, and 0.141, 0.133 and 0.124 at E_F = 1 (+- 0.01 to 0.04); the Kubo-Bastin
  mode with the Jackson kernel gives 0.100 +- 0.029 and 0.121 +- 0.023 at delta = 0.05. With 4
  vectors the error bar was too small (0.083 +- 0.009 at E_F = 0), as for the optical
  conductivity above. Whether the drop at the Dirac point at delta = 0.02 is real needs a
  larger cell.
- At disorder of width 1.5 the result still changes with delta (0.55 and 0.32 at E_F = 0.5
  for delta = 0.05 and 0.02): the broadening is above the scattering rate there.

## The Kubo-Bastin sigma_xx with the Lorentz kernel was wrong (found 14 November 2026, repaired 28 November 2026)

With `kernel="lorentz"`, `h.get_dc_conductivity()` gives a large negative sigma_xx, while the
Hall part stays right:

- The Haldane model in its gap (t2=0.2, Fermi level shifted by 0.3, nk=12, npol=200, exact
  trace, T=0.01): 2 pi sigma_xy = -1.003 with the Lorentz kernel and -1.001 with Jackson, but
  sigma_xx = -3.08 with Lorentz, against 0 in a gap and below 1e-4 with Jackson.
- The 18-orbital cell with sublattice imbalance 0.2 and disorder of width 0.6, at four Fermi
  levels in the bands (nk=2, delta=0.1, exact trace, T=0.05): `bastin()` gives -2.34, -4.66,
  -3.76 and -3.69, while `absorptive()` at w=0 from the same Lorentz moments gives 2.97, 0.65,
  1.55 and 1.62, close to the band path (2.73, 0.53, 1.57, 1.57). With Jackson the two agree
  to all digits shown (4.64, 0.68, 2.13, 2.49 at T=0.05).

The likely cause, not verified: the Bastin integrand carries 1/(1-e^2)^2, and its energy
window starts at the bottom of the spectrum padded by 10 delta, which here is clamped at
e = -1 + 1e-6. The Lorentz kernel leaves Lorentzian tails all the way to e = -1, where the
factor is 1e12, while the Gaussian tails of Jackson vanish there. The existing Hall test uses
Jackson, so nothing caught it.

Repaired on 28 November 2026. The cause was checked first: with `scale=8` instead of the
default 3.15 (the lower end no longer clamped at e = -1) the Lorentz sigma_xx in the Haldane
gap fell from -3.10 to 0.001, the same order as the Lorentz tail that `absorptive(w=0)` shows
(1.5e-4 to 4e-3), and sigma_xy stayed at -1.00. A wider scale costs polynomials, so the repair
is in the formula instead. The Fermi sea part of the Bastin formula is antisymmetric (Streda;
Crepieux and Bruno, PRB 64, 014416 (2001)), so the symmetric DC tensor is the Kubo-Greenwood
term alone. `bastin()` now keeps the antisymmetric part of the Bastin integral
(`_bastin_integral`) and takes the symmetric part from `absorptive(w=0)` on the same moments.
With Jackson nothing moves: on the disordered 18-orbital metal at four Fermi levels the
symmetric part of the old integral equals the Kubo-Greenwood term to every digit shown, the
symmetric sigma_xy (about -0.1, allowed since the disorder breaks C3) included, and that
identity is now a test. With Lorentz, sigma_xx in the metal went from -5.06, -4.95, -4.79, -5.06
to 0.25, 0.36, 0.52, 0.25 (Jackson 0.35, 0.30, 0.60, 0.33, a different line shape), and in the
Haldane gap from -3.08 to 2.5e-4 with 2 pi sigma_xy = -1.003. The regression test fails on the
old source (sigma_xx = -3.08).

Changed on 27 December 2026. `absorptive(w=0)` carries the line shape of the kernel, and for a
clean metal that is not D/delta: the Jackson line is 1.48 times higher than a Lorentzian of the
same half width, and it narrows as sqrt(1-x^2), so the clean chain at delta=0.1, T=0.05 gave
9.864, 9.713, 9.301, 8.005 at the Fermi levels 0, -1, -1.5, -1.8, against D(T)/delta = 6.360,
5.503, 4.187, 2.679. The symmetric part is now `_greenwood()`, the same formula on the same
moments with a number of moments M(x) + 1 = a sqrt(1-x^2)/(c delta), c = 1/6 + 5/(4 pi^2), at
each energy, so that the height of the line is D/delta everywhere: 6.360, 5.503, 4.191, 2.711.
`kernel=` acts on the antisymmetric part only. `optical_conductivity(integration="kpm")` keeps
the Jackson line at w=0.

## The finite temperature below the node spacing (built 15 November 2026)

At T > 0 `absorptive()` sampled r = [f(E)-f(E+w)]/w on the ne nodes, with weights r_j pi/ne.
That is the midpoint rule, and its error falls as exp(-1.5 pi^2 T/spacing). On the 18-orbital
metallic cell (nk=2, npol=60, exact moments, spacing 0.0195) it was 7% at T = spacing/3, 0.2%
at spacing/2 and 3e-7 at one spacing. At spacing/5, ne = 4M and 6M differed by 30%.

The thermal factor is the T=0 box averaged over the Fermi level with p = -df/dx. So the weights
of `_box_weights` carry over with the same window at fermi and fermi-w, using the exact cosine
moments R_k of r (682b228). For k >= 1 an integration by parts leaves a bump of width T at each
edge. It is summed on a grid of step pi/N, N = (ne + 45/d)/2, only within 44 T of an edge, and
a chirp z-transform gives all k. R_0 is the box plus the excess of f over the step, by
Gauss-Legendre panels. The cost does not grow with T or 1/T. The two forms first proposed,
averaging the weights over the Fermi level and a fine DCT of r, need about 140 + 36 T/spacing
DCTs and ne(0.5 + 1.8 spacing/T) points; these are node counts, not timings. Each would need a
switch in T.

Measured: moments to 6e-12 against brute force for T from 1e-3 to 20 spacings. The absorptive
part matches an energy integral to 2e-14 for T from 0.1 to 3 spacings. It does not depend on ne
to 4e-14 at spacing/5. T = 1e-9 spacings gives the T=0 box to 6e-13. At T = delta the old
values hold to 1e-13, for 0.5 to 1.1 ms more per frequency (8 to 21% at npol 32 to 125, below
5% at 500). The maintainer chose on 15 November 2026 to keep this one formula at every T rather
than skip the exact weights above about 4 spacings, which would have saved that time with a
switch in T.

A reviewer found no error at physical parameters, and two gaps that were then closed (7895ca9).
The bump grows as 1/(T max(|w|,T)) and overflowed near the smallest float, so T=1e-300 with
w=1e-6 gave NaN weights that reached the conductivity; it is now multiplied by the step of its
grid before the sums. No test reached the grid that starts at theta=0, where a flipped sign was
a 100% error that every test passed; a test with a tail at either end of the rescaled spectrum
now catches it, and an unshifted second edge too. Where the old and new values differ by more
than 1e-13 (a Fermi level near the top of the band at |w| of 1 to 2, |w| below 1e-5, npol=20),
the old code was the inaccurate one against a long-double midpoint rule.

Open:
- The moments lose digits when max(|w|,T) is small: about a/max(|w|,T) times 1e-17 to 3e-16
  relative, so 1e-12 holds only for |w| and T above about 1e-4, and sigma jumps by 3e-8
  relative at the switch |w| <= 1e-10 to the limit w = 0. The aliasing budget exp(-45) is set
  against the height of the bump, and 55 would gain two digits at T=1e-9; the rest is rounding
  in the sum over the bump and the difference (G0-G1)/w of R_0. Still better than the old code
  there.
- `bastin()` and `sum_rule_weight()` sample f on their own nodes, and were not checked below
  their node spacing.


## The dielectric function, built on 28 November 2026

`h.get_dielectric_function()` (`conductivity.dielectric_function`) is
eps_ab(w) = eps_inf delta_ab + i sigma_ab(w)/(epsilon_0 w), in SI from `length_unit` (Angstrom)
and `energy_unit` (eV), with `thickness=` required in 2D and NotImplementedError in 0D and 1D. It
takes every `integration=`. The units are pinned by a test against the plasma frequency of a
single-band cubic metal from the f-sum rule evaluated in SI inside the test (t = 2 eV, a = 3 A),
which agrees to 1e-4 relative.

How the broadening enters, which took three tries:
- Dividing the band sigma by the real w: the band modes are the analytic sigma(z) at
  z = w + i delta, and below a gap their interband part is -i z chi_0, whose real part
  delta chi_0 (the Lorentzian tails of the lines) gives Im eps ~ delta chi_0/w. Measured 1.7 at
  w = 0.05 in the gapped honeycomb layer (gap 2t, delta = 0.1).
- Dividing everything by z, the convention of `shg_susceptibility`: the insulator is right
  (eps(0) real, 1.84), but the Drude part i D/z becomes -w_p^2/z^2, whose Im eps is exactly twice
  Re sigma/(epsilon_0 w), not the Drude form 1 - w_p^2/(w (w + i delta)). And the KPM sigma,
  causal on the real axis with broadened occupations, has no delta chi_0 below the gap, so
  dividing it by z gave a negative absorption, Im eps = -1.1 at w = 0.1 on the 18-orbital cell
  (and eps(0) = 1.19 against 3.77 from the bands).
- What is built: in the band modes the interband part (intraband=False) is divided by z and the
  intraband part (interband=False) by w, two calls of the conductivity; the KPM sigma is divided
  by w, and w = 0 is refused there. At w = 0 in the band modes the Drude part is dropped when its
  size near w = delta, fac sigma_intra(0)/delta, is below 1% of the rest (a gap at T > 0 keeps a
  thermal Drude weight of order exp(-gap/2T)), and a metal raises. The tests pin each of the
  three failures above.

Measured: below the gap of the 18-orbital cell (Lorentz kernel, exact trace, delta = 0.05) the
KPM eps has Im eps > 0 and Re eps within 5 to 10% of the bands (4.00 against 3.80 at w = 0.1,
4.63 against 4.22 at w = 0.4); near the absorption peak the two differ by 9% of max|eps - 1|,
since the two broadenings differ at order (delta/w)|eps - 1| on top of the kernel line shape.

Open: the static constant from `integration="kpm"`. It would be the Kramers-Kronig transform of
chi''(w') = Re sigma^H(w')/w', smooth at w' = 0 for an insulator; a metal, where chi'' carries
the Drude peak over w', needs the intraband part separated, which the expansion does not do. Not
built.

## The KPM response chi_AB(q,w), built on 28 November 2026

`h.get_kpm_chi()` (`chitk/kpmchi.py`) is the response of `chitk/chiAB.py` with its sign, its
1/N_k normalization and its lattice Bloch gauge, for the total cell operators A and B (the sum of
every entry of chiAB's `mode="matrix"`). The moments are mu_nm = Tr[A T_n(H(k+q)) B T_m(H(k))],
with both Hamiltonians under one rescaling, and the spectral function
S(w) = sum (f_i - f_j) A_ij B_ji delta(E_i - E_j - w) is `kpmkubo.absorptive` at -w times -w/pi.
chi = P int S(w')/(w' - w) dw' - i pi S(w), with S on a grid over both signs of w', since for
general A, B and H != H' neither mu^ba = (mu^ab)^T nor the continuation to negative frequencies
of `reactive_part` holds.

Measured on a 2x2 honeycomb supercell with a Haldane term and disorder, q = (0.25, 0.1), nk = 3,
a random Hermitian cell operator: the moments equal those of the diagonalization to 3e-15; the
spectral weight in four frequency windows equals the exact pair sums to 1.5% of the total
(Jackson, npol = 800 and 400); the static Re chi(q,0) is -0.17987 against -0.17986 of chiAB at
delta = 0.005 (Jackson, npol = 300). chiAB itself agrees with a direct Lehmann sum to 4e-14. On
the clean chain of 2000 sites at q = 0.1 the KPM density response per site follows
`h.get_chi(q=[0.1,0,0])` within 3% in Re chi.

Open:
- The Lorentz kernel is not the Lorentzian of chiAB. On the cell above it differs by 6 to 11% of
  the peak at every delta (0.1 to 0.025), and its sum rule int S dw is 10% low, while Jackson
  holds it to 0.2%. The Lorentz kernel is Lorentzian in theta = arccos x, so its width in energy
  narrows as sqrt(1 - x^2), and a random onsite operator puts most of its weight on transitions
  of |w| = 2 to 7, from states near the band edges. Widening the energy window of `absorptive`
  to the whole rescaled interval changed nothing. For the conductivity, whose weight is in the
  middle of the spectrum, the same kernel gives 2 to 5%. A kernel that is Lorentzian in energy
  needs the resolvent coefficients of the single-shot route on one of the two indices.
- The post-processing does not depend on N but is heavy at small delta: the principal value
  grid at spacing delta/8 over both signs of w costs 2 (emax - emin)/(delta/8) calls of the
  energy contraction, 45 s for one frequency at npol = 300 on the 8-orbital cell. The same holds
  for `reactive_part` of the conductivity (8.8 s at npol = 193).
- The local response chi_ii, the one chiAB's mode="trace" averages, would take the site vectors
  as probes instead of random vectors; not built.
- Nambu Hamiltonians raise NotImplementedError.

## The device kernel, built on 17 December 2026

The double moments mu^ab_nm of `moments()` run on the GPU under `gpu.set_gpu(True)`, in
`kpmtk/doublemomentsjax.py`, for `integration="kpm"` and for `mode="bastin"` of
`dc_conductivity`. The maintainer signed off on 16 December 2026. The kernel was started that
day and finished on 17 December, when the maintainer also decided the precision: double by
default on both backends, and `kpm_prec="single"` on the device only, with the chunked product
below. The single-shot route and `sum_rule_weight` stay on the CPU (the maintainer's pick, the
same day), and `mode="singleshot"` refuses `kpm_prec="single"`.

### The design

The seam is `moments()` alone. The random vectors are made on the host with the same generator,
so both backends see the same X, and the device returns the (nd,nd,M,M) moments of each vector
to the host, so `absorptive`, `reactive_part` and `bastin` do not change. H and the velocities
share one ELL pattern built from the entries of `_Operators` (v_a has the entries of H times the
bond vector), so one gather per slot serves all of them. The right set is kept in blocks of Br
polynomials, and the left set runs in strips of Bl polynomials that are contracted with the right
block as soon as they are built, so the left recursion is repeated M/Br times. The k-points are a
loop on the host. The rescaling is folded into the data on the host in double precision, and the
shift goes to the device in the real type of the precision, since a float64 scalar would promote
complex64 vectors to double without any sign of it. Every product asks for
`Precision.HIGHEST`, since a float32 product on an Ampere card otherwise runs in TF32.

### Correctness

In double precision the device route gives the moments of the CPU route to 2e-16 to 5e-16 of
their maximum, on jax's CPU backend and on the card, for the stochastic trace with several
k-points, the exact trace with a padded last block of basis vectors (72 orbitals, blocks of 64
and 8), a budget that splits both sets into several blocks, and a chain with one direction.
`tests/conductivity/test_kpm_conductivity_gpu.py` keeps the exact-trace case with a spy on the
kernel, in double precision and in single precision, where the 72 rows are padded to 256.

### Single precision, and where its error comes from

Measured on a disordered Haldane supercell (t2 = 0.2, onsite disorder of width 0.3, the Fermi
level in the gap) with one random vector, npol = 171 (M = 342), T = delta = 0.048, the device in
single precision against the device in double:

| orbitals | product | raw moments | absorptive part, of its peak | Bastin sigma_xy in the gap, e^2/hbar |
| --- | --- | --- | --- | --- |
| 1e5 | complex64 | 2.1e-7 | 1.8e-7 | +2.6e-4 at every Fermi level |
| 1e6 | complex64 | 3.0e-7 | 3.0e-7 | +2.3e-4 and -1.8e-4 in two runs, at every Fermi level |
| 1e6 | chunks, the final kernel | 2.6e-8 | 2.3e-7 | +1.0e-5 at every Fermi level |

The plateau is 1/(2 pi) = 0.159, and with one vector at 1e6 orbitals double precision itself is
8.8e-5 away from it. The first two rows are the plain complex64 product, the last one the kernel as built. So plain
single precision is good for the spectrum and not for the Hall
conductivity: the Bastin integral weights the high moments with n and with 1/(1 - e^2)^2 near
the bottom of the Fermi sea, which turns a white error of 1e-7 in the moments into a constant
shift of the sea. The sign of the shift changed between two runs of the same vector, since the
order of the sums inside the complex64 product is not fixed. Swapping the precision of the two halves at 1e5 orbitals located the error:

| recursion | product | sigma_xy against double |
| --- | --- | --- |
| single | single | +2.6e-4 |
| double | single | -2.2e-4 |
| single | double | 9e-10 |
| single | complex64 over chunks of 256 entries, added in complex128 | -1.6e-5 (1e5), +1.0e-5 (1e6) |

Chunks of 1024, 4096 and 16384 entries gave shifts between 2e-6 and 1.2e-4, with no steady trend
between the two sizes. 256 is the chunk (`_CHUNK`) because it gave the smallest error of the raw
moments at both sizes, 2.4e-8 and 2.6e-8 of their maximum, against 2e-7 to 3e-7 without chunks. The vectors are padded with zero rows to a whole number of chunks, at most 255
rows. With the chunks single precision costs the same as without them. The mixed route, the
recursion in single and the product in double, gives the Hall conductivity to 2e-9 at 2.4 times
the speed of double on the A2000 (29 s against 70 s per vector at 1e6 orbitals). It was offered
as the default and not chosen, and it is not built.

### Memory on the card

`block_sizes()` counts, in units of one polynomial of one set, the right block Br, a copy of one
direction of it that the product makes (Br/nd), the left strip Bl, 14 vectors of the two
recursions and their work arrays, and the ELL arrays. The first guess (6 vectors, the strip twice,
no copy) was 20 to 30% below the measured peak (`jax.devices()[0].memory_stats()`). With 10
vectors the peak at the default budget, 1e6 orbitals in double precision, went 6% over it when the
right block is small (Br = 21). With 14 the measured peaks in double precision, at 1e5 and 1e6
orbitals and right blocks from 18 to 172, lie between 7% below and 3% above the count, and at the
default budget the peak is 2.02 GB for 2 GB. This costs about 10% of the time in double precision
at 1e6 orbitals (77.9 s against 70.9 s per vector at npol 171), the price of keeping the budget.
In single precision the count adds the chunks of every pair in complex64. Their sum in complex128
left no trace in the peak, and counting it as well cost one more right block (8.2 s against 7.3 s)
for nothing. The peak then stays 11 to 15% below the budget at 1e6 orbitals. A budget that does not hold the operators and one
polynomial of each set raises `ValueError` with the smallest budget that works, rather than
running with blocks of one polynomial.

### Time

One random vector, the second one, so the kernels are compiled, at the default `memory=2`,
the CPU kernel at 6 threads on six performance cores, the card an RTX A2000 (a float32 card,
double precision at a small fraction of it), the machine otherwise idle. Every number is for the
code as built; at 1e4 and 1e5 orbitals the whole right set fits the budget, so the later changes
of the memory count do not touch those rows.

| orbitals | npol | CPU | card, double | card, single |
| --- | --- | --- | --- | --- |
| 1e4 | 86 | 0.20 s | 0.10 s | 0.02 s |
| 1e4 | 171 | 0.38 s | 0.33 s | 0.05 s |
| 1e5 | 86 | 1.80 s | 0.78 s | 0.13 s |
| 1e5 | 171 | 4.93 s | 1.85 s | 0.28 s |
| 1e6 | 86 | 35.0 s | 20.3 s | 2.35 s |
| 1e6 | 171 | 127.9 s | 77.9 s | 7.3 s |

So the card in double precision gains 1.2 to 2.7 times, and in single precision 8 to 10 times at
1e4 orbitals and 14 to 18 times at 1e5 and 1e6. The first vector pays the compilation, about 1 s
more on the card, so at 1e4 orbitals the first vector is slower on the card than on the CPU (0.8
to 1.3 s against 0.4 to 0.6 s), and the small cells of the tests (5 to 72 orbitals) are faster on
the CPU. Where the crossover lies below 1e4 orbitals was not measured, and the code has no size
floor. The strip size
matters through the number of times the right block is read: at `memory=6` and 1e6 orbitals in
single precision, Bl = 8, 16 and 32 take 6.3, 4.1 and 3.1 s. At the default budget the share of
the strip barely matters in single precision (an eighth or a quarter of the budget, 7.0 s both,
half of it 8.4 s), and in double precision an eighth is the fastest (70.9 s, against 75.8 s for a
quarter and 83.2 s for a half), so it stays an eighth (`_LEFT_SHARE`), capped at 32
polynomials.

### Open

- A data-centre card, where double precision is fast, was not measured for this kernel.
- The memory count was fitted on 2D cells only (two directions of current) with one random vector
  as the probe block. Three directions, one direction, and the exact trace with 64 columns were
  not measured on the card.
- With the moments on the card, the energy integrals on the host (0.7 to 11 s per vector for 81
  frequencies, more for the reactive part) can now be the larger cost. They do not depend on N
  and were left alone.
- The single-shot route and the sum rule on the device. They are linear in the number of
  moments and have no dense product, the shape that pays on a card.
- The mixed precision route above, if single precision is too coarse and double too slow on a
  consumer card.
