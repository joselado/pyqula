# Bug audit 6: the leftovers of the fifth sweep, 2026-11-13

The sixth sweep took the list that the fifth one left for the next sweep and
split it into three areas: the KPM mean field and the density-matrix routes,
the operators and the real-space observables, and the embedding with the
screening of the BSE package. One agent per area ran each item against an
oracle that shares no code with what it checks, and a second agent per area
tried to refute every finding, by re-running it and by reading the code,
before fixing the ones that are clear repairs. Every regression test was run
on a `git archive` export of `a108800`, where it fails, and on the fixed tree,
where it passes. Every run was on the CPU, on two local processes at most. The
reproduction scripts lived in a session scratchpad and are not kept here; each
entry says what was run and what it printed.

## Status

**Thirteen findings, all closed.** Eight were repairs, each with a
regression test that asserts an invariant (two routes agreeing, a
Hermiticity, a sum rule) and fails on the unfixed source. Five changed a
convention, a keyword or a default, so they went to the maintainer with the
options and what each buys, and were decided and fixed the same day (#9 to
#13), with tests of the same kind. The touched test folders pass on the
combined tree; the whole suite was not run.

## User-visible changes

- At a finite temperature, `get_fermi4filling_kpm` and the KPM mean fields
  (`Vinteraction_kpm`, `hubbard_kpm`, `VJinteraction` with
  `integration="kpm"`) now put the Fermi level at the requested filling, and
  it improves as `npol` grows. Before, the error grew with `npol`, about
  1e-3 electrons at `npol=1600` and $T=0.3$ on a small ring, and the loop
  converged to that wrong filling. At the default $T=10^{-7}$ nothing moves.
- The direct density-matrix routes (`full_dm_accumulate`,
  `full_dm_accumulate_sparse`, `full_dm_accumulate_sparse_with_fermi`,
  `full_dm_simultaneous`) with `delta=0` give the $T=0$ limit, as `full_dm`
  does, instead of NaN for a level exactly at the Fermi energy.
- `h.get_vev`, `h.get_single_vev` and `h.get_several_vev` of an operator
  without a matrix (valley, valley_x and valley_y on a periodic Hamiltonian,
  velocity, current, the unfolding projector, any `Operator` built from a
  function) are read at `h.temperature`, as the matrix route is. A
  Hamiltonian that is not a mean-field output gives the same numbers as
  before.
- `spectrum.ev2d` on a BdG Hamiltonian gives the electrons only, the same as
  the normal state at zero pairing, instead of $S(k)+S(-k)$; `ev2d` and
  `selected_bands2d` accept an operator by name and apply a k-dependent
  operator at the k-point of the state.
- `get_vev("current")` and `get_vev("velocity")` run on a dense 1D
  Hamiltonian (after `add_rashba`, for instance), with the numbers of its
  sparse copy; the 1D operator returns an array of the shape of the vector.
- `Embedding(h, selfenergy=...).get_density_matrix()` is Hermitian and equal
  to the real-axis integral (end occupations of a 6-site chain from 0.603,
  with an imaginary part of 0.27, to 0.508). A direct `get_gf` with a
  negative `delta` now returns the advanced Green's function.
- `embed_hamiltonian(h, selfenergy=matrix)` uses the Hermitian conjugate of
  the self-energy on the lower contour. A matrix $-i\Gamma$ with real
  $\Gamma$ is unchanged; a self-energy with a complex Hermitian part (a lead
  with spin-orbit coupling or a flux) now gives a Hermitian density matrix.
- `ScreenedInteraction.get_dict()` on an even mesh gains the vectors at
  $+n_k/2$, and the weight of the zone boundary is split in half between
  $-n_k/2$ and $+n_k/2$ (a quarter at a 2D corner), with `tol` acting on the
  halved value. On the mesh nothing moves; off the mesh $W(q)$ is now
  Hermitian. Odd meshes do not change.

- A `scale` given to the KPM density matrix, the KPM Fermi search, the KPM
  energy or the KPM Chern marker must exceed the spectral radius of $H(k)$
  by more than 1%, or a `ValueError` is raised; before, a scale in that
  margin lost the band edge without an error. The default `scale=None` is
  unchanged.
- `cores=` of the KPM density matrix, Fermi search and mean fields is the
  number of numba threads of the recursion during the call; it no longer
  forks a process pool every iteration or changes `parallel.cores`.
- The 1D velocity and current operators (and with them the spin current,
  the current-resolved bands and the ground-state current) are the Cartesian
  band speed along $a_1$, in units of $ta/\hbar$ as in 2D and 3D: every 1D
  number moves by $|a_1|$, which is 1 for a chain of lattice constant 1 and
  $\sqrt3$ for a zigzag ribbon of first-neighbor distance 1.
- `Embedding(h, m=..., selfenergy=...)` raises a `ValueError`; it used to
  drop the defect.
- A callable selfenergy of `embed_hamiltonian` is the retarded one, and the
  routine continues it below the real axis as $\Sigma(z^*)^\dagger$, as the
  boundary embedding does; a callable that used to read the sign of
  `delta` itself is now only called with a positive one. Both embeddings
  take `delta=0` as retarded (a matrix selfenergy used to take it as
  advanced). The semimetal selfenergy gives the right LDOS, and the density
  matrix of either embedding refuses it with a `NotImplementedError`, since
  it is not analytic off the real axis.
- A callable selfenergy that does not name `delta` in its signature, in
  `embed_hamiltonian` and in `Embedding(h, selfenergy=...)`, is now handed
  the complex energy $z+i\delta$ and no `delta`, so its density matrix is
  exact (it was off by order `delta`, $6.8\times10^{-4}$ at 1e-2 on a
  chain); its Green's function and LDOS at real energies move by order
  `delta` too. A callable that names `delta` is handed `energy=z` and
  `delta=` as before; in `Embedding` it used to get no `delta` at all.
  `Embedding.selfenergy` is now the wrapped callable. In
  `embed_hamiltonian`, `get_gf` and `get_kdos` hand the self-energy the
  `delta` of their G0 (by default $10^{-5}$ and $10^{-3}$), not the
  $10^{-4}$ the wrapper had, and the `delta=` of the constructor is the
  default of the wrapper.

## Fixed

### 1. The finite-temperature Fermi count of the KPM engines aliases a large npol

**Cause.** `_filling_count` (`kpmtk/densitymatrix_kpm.py`) convolved the
cumulative KPM density of states with $-\partial f/\partial E$ on a fixed
grid of 801 points over $\pm 40T$, a spacing of $0.1T$. A large `npol`
resolves a discrete level into a step narrower than that, and the trapezoid
aliases it. `LaggedFermi` holds the loop to the same count, so the loop
converged to the wrong filling without a warning.

**Oracle.** The Fermi-Dirac count on the exact levels, and
`spectrum.get_fermi_energy_T`. On a 12-orbital ring at $T=0.3$ the Fermi
level was off by 9.6e-6, 2.4e-4, 6.3e-4 and -5.3e-4 at `npol` 200, 800, 1600
and 3200, growing instead of closing. `Vinteraction_kpm` on a six-site ring
at $T=0.3$, `npol=800`, converged to 5.9939 electrons instead of 6.

**Fix.** The count is now the closed-form convolution of the piecewise-linear
cumulative DOS with the Fermi function, through `logaddexp`, so there is no
grid. The ring then converges to 6.000001 electrons.
Test: `tests/scf/test_kpm_fermi_count_large_npol.py`.

### 2. The direct density-matrix routes return NaN at delta=0

**Cause.** The numba kernels evaluate $1/(1+e^{\epsilon/\delta})$, which is
0/0 for a level exactly at the Fermi energy when $\delta=0$, and the four
direct routes did not carry the $\delta=0\to 10^{-15}$ guard of `full_dm`.
Every caller inside the package applied the guard itself, so only a direct
call was exposed.

**Fix.** One helper, `densitymatrix.nonzero_smearing`, used by `full_dm` and
by the four routes. Test: `tests/densitymatrix/test_zero_smearing.py`.

### 3. get_vev of an operator with no matrix ignores the temperature of a mean-field Hamiltonian

**Cause.** `kresolved_orbital_vev` (`vev.py`) fell back to `delta_dm` when no
`T` or `delta` was given, while `full_dm` falls back to
`default_smearing(h)`, which reads `h.temperature`. The commit that moved
`full_dm` and `get_filling` to `h.temperature` left this route behind.

**Oracle.** A Fermi-Dirac sum over the eigenvectors by hand. On a honeycomb
metal with `h.temperature=0.3`, `get_single_vev("sy")` gave -0.25745 through
the matrix and -0.19059 through the same operator given by its action, the
second being the $T=10^{-6}$ value.

**Fix.** The default smearing is `default_smearing(h)`.
Test: `tests/vev/test_matrixless_vev_temperature.py`.

### 4. spectrum.ev2d counts twice on a Nambu Hamiltonian and refuses operator names

**Cause.** `ev2d` summed `op.braket` over every negative BdG state without
`operators.vev_operator`, the shape of finding #2 of the fifth sweep, which
repaired `get_single_vev` and its siblings but not `ev2d`. Separately,
`operator2list` wraps a string in a list without `h.get_operator`, so both
`ev2d` and `selected_bands2d` called `.braket` on a string, and a
k-dependent operator was applied at `k=None`.

**Oracle.** The occupied states of the normal $H(k)$ by hand: $s_z=-0.014295$
against -0.02859 on the BdG copy at zero pairing.

**Fix.** Both routines resolve the operator with `h.get_operator`, `ev2d`
passes it through `vev_operator`, and both apply it at the k-point of the
state. Test: `tests/spectrum/test_ev2d_nambu_and_names.py`.

### 5. get_vev("current") crashes on a dense 1D Hamiltonian

**Cause.** The 1D current operator inherits the type of `h.intra`, an
`np.matrix` after `add_rashba`, so it returned a (1,n) matrix, and the
elementwise product in `vev.py` became a matrix product.

**Fix.** The 1D operator returns `np.asarray(...)` of the shape of the
vector. `Operator.braket` goes through `braket_ww` with the same shapes, so
`get_bands` gives the same numbers as before.
Test: `tests/operators/test_current_dense_1d.py`.

### 6. The boundary embedding used the retarded self-energy on the lower contour

**Cause.** `boundary_embedding_gf` (`embeddingtk/boundaryembedding.py`) built
$\Sigma=-i\Gamma$ for every `delta`, and the density matrix evaluates the
lower contour with a negative `delta`, where the advanced function needs
$\Sigma^\dagger=+i\Gamma$. The poles of the lower function then sat inside
the contour.

**Oracle.** The real-axis integral of $i(G^r-G^{r\dagger})/2\pi$ on a fine
Gauss-Legendre grid, validated to 2e-7 on a real symmetric self-energy. On a
6-site chain the largest entry error was 0.28.

**Fix.** For a negative `delta` the routine calls itself at the conjugate
energy with $-\delta$ and returns the Hermitian conjugate.
Test: `tests/embedding/test_embedding_selfenergy_density_matrix.py`.

### 7. Embedded_Hamiltonian took the elementwise conjugate of a matrix self-energy

**Cause.** `object2selfenergy` (`embeddingtk/embedded.py`) returned
`np.conjugate(self)` for $\delta\le 0$; the advanced self-energy is
$\Sigma^\dagger$, and the two differ whenever the Hermitian part of $\Sigma$
is complex. With a complex Hermitian part of 0.4 on a 4-site island the
density matrix was off by 0.093 and non-Hermitian by 0.105.

**Fix.** `self.conj().T`. Same test file as #6.

### 8. ScreenedInteraction.get_dict on an even mesh is not Hermitian off the mesh

**Cause.** `_mesh_vectors` (`bsetk/screening.py`) runs over
`range(-(n//2), n-(n//2))`, which for even $n$ holds $-n/2$ and not $+n/2$,
so the weight of the zone boundary sat on one side only. At $n_k=4$ on a
two-site chain $W(q=0.137)$ was non-Hermitian by 0.137; at $n_k=5$ by 1e-16.

**Fix.** Each mesh vector is accumulated over its boundary images with equal
weights. Test: `tests/bse/test_bse_screening_dict_hermitian.py`.

### 9. A tight KPM scale clipped the band edge

**Cause.** `_kpm_pair_values` integrates the occupied window from
$-0.99\,s$, where the Chebyshev weight becomes singular, so the weight
between $-s$ and $-0.99\,s$ never entered a density-matrix entry, while the
scale guard accepted any $s$ at or above the spectral radius (#11 of the
fifth sweep). On a chain with spectrum $[-2,2]$ at `scale=2.0` the onsite
occupation was 0.4547 instead of 0.5 and the bond 0.273 instead of $1/\pi$,
with no error; the Fermi search renormalizes its own count, so the two
disagreed. The default `scale=None` keeps the spectrum inside $0.91\,s$ and
was never affected.

**Decision and fix.** Of the four options (integrate in $\theta$ over the
whole interval, pad a given scale, refuse it, document it) the maintainer
chose on 13 November 2026 to refuse it. `_check_scale_margin`
(`kpmtk/densitymatrix_kpm.py`) runs in the density matrix and in the trace
behind the Fermi search and the energy, only for a scale given by the
caller: the Gershgorin bound of $H(k)/s$ settles almost every case at no
cost, and only when it reaches $0.99$ is the spectral radius found exactly,
so a valid scale between the radius and the bound is still accepted. It
runs after the check on the moments, so a scale below the spectrum keeps its
own message. The window edge is one constant, `_WINDOW`. Tests:
`tests/scf/test_kpm_scale_guard.py` (2.0 and 2.01 refused in the density
matrix, 2.0 in the Fermi search, 2.05 equal to exact diagonalization); the
three refusals fail on the unfixed source.

### 10. cores= of the KPM engines re-forked a pool every iteration and never used it

**Cause.** `_kpm_pair_values` and `_kpm_trace` called
`parallel.set_cores(cores)` on every call, so a mean field with `cores=4`
created 121 pools in 118 iterations and mapped no task to them, since the
recursion runs on numba threads, with a bit-identical result, and left
`parallel.cores=4` after it returned, while the guide and the
`VJinteraction` docstring promised parallel workers.

**Decision and fix.** Of the three options (fork only when the count
changes, refuse the keyword in the KPM route, make it a thread count) the
maintainer chose on 13 November 2026 to make it the thread count.
`_numba_threads` (`kpmtk/densitymatrix_kpm.py`) sets the numba threads of
the recursion for the duration of the call and restores the previous count
on exit; it starts no pool, leaves `parallel.cores` alone, is clamped to 1
by `parallel.set_enabled(False)` and capped at the threads numba started
with. Test: `tests/scf/test_kpm_cores_threads.py`, which reads the thread
count inside the recursion (14 instead of 1 on the unfixed source), checks
that both counts are restored and that the result does not change.

### 11. The 1D velocity was per unit cell, not Cartesian

**Cause.** The 1D branch of `get_velocity` (and `get_current`, its alias)
was `current.current_operator`, the derivative per cell $dE/d\theta$, so the
same state of a chain gave a speed of 1.1756 with $|a_1|=1$ and 0.5878 with
$|a_1|=2$, while the 2D and 3D branches are the Cartesian band speed in
units of $ta/\hbar$. The sign and the $2\pi$ were right; only $|a_1|$ was
missing.

**Decision and fix.** Of the three options (both names Cartesian, only
`velocity` Cartesian, document the per-cell convention) the maintainer chose
on 13 November 2026 to make both Cartesian. `current.current_operator`
multiplies the derivative per cell by $|a_1|$ in 1D, so the velocity, the
current, the spin current, the current-resolved bands and the ground-state
current move together; `current.derivative`, which the effective mass uses,
is unchanged. Test: `tests/operators/test_velocity_1d_cartesian.py`,
$|dE/dk|=\sqrt{4-E^2}$ for every state of a chain in cells of 1, 2 and 3
sites, for both names; the supercells fail on the unfixed source.

### 12. Embedding(h, m=defect, selfenergy=...) ignored the defect

**Cause.** With `selfenergy=` the boundary embedding is built from `h`
alone, and a defect passed as `m` was dropped without a word.

**Decision and fix.** Of the three options (honour `m`, refuse the
combination, document it) the maintainer chose on 13 November 2026 to
refuse it: the `Embedding` constructor raises a `ValueError` when both are
given, saying to put the defect into `h`. Test: the last refusal test of
`tests/embedding/test_embedding_selfenergy_density_matrix.py`, which fails
on the unfixed source.

### 13. The semimetal self-energy ignored delta, and is not analytic

**Cause.** `get_selfenergy_from_potential(mode="semimetal")` returned the
retarded $-i\Gamma|E|$ for both signs of `delta`, so the spectral function
$i(G^R-G^A)/2\pi$ of `Embedded_Hamiltonian.get_ldos` came out zero. Behind
it, the callables of `Embedded_Hamiltonian` and of the boundary embedding
followed two contracts: the first was handed the sign of `delta` and had to
deal with it, the second was continued below the real axis by the routine.
And $|E|$ has no analytic continuation off the real axis, while the density
matrix of both embeddings is a contour integral over complex energies: on a
honeycomb flake with a Haldane coupling, an exchange field and Rashba
coupling the contour gave a trace of 17.29 against 18.34 from the real-axis
integral, with entries off by 0.30.

**Decisions and fix.** The maintainer chose on 13 November 2026 to fix the
helper, asking that it stay right without time-reversal symmetry, and then,
for consistency, one contract for both embeddings. A matrix or a callable
selfenergy is the retarded one, and for a negative `delta` the advanced one
is its continuation $\Sigma(z)=\Sigma(z^*)^\dagger$, the Hermitian
conjugate, which holds whatever the symmetries of the Hamiltonian
(`object2selfenergy` in `embeddingtk/embedded.py` and
`boundary_embedding_gf`, now with the same convention at `delta=0`,
retarded). A callable has to be analytic in the upper half plane, as a
causal selfenergy is; the semimetal helper is marked `analytic=False`, and
the density matrix of both embeddings refuses such a selfenergy with a
`NotImplementedError`, while its LDOS and Green's function at real energies
are right. Tests in the same file: on the flake without time reversal
$\mathrm{Tr}\,A=-\mathrm{Im}\,\mathrm{Tr}\,G^R/\pi$ exactly and $A$
Hermitian; an analytic callable $\Gamma\,0.8/(z-0.5+0.6i)$ in
`embed_hamiltonian` gives the real-axis density matrix; the semimetal and a
non-analytic callable of the boundary embedding are refused. All of them
fail on the unfixed source.

Closed with the record: the error messages of `bsetk/factorize.py`,
`bsetk/qtt.py` and `bsetk/solve.py` told the user to call
`get_dict(cutoff=...)`, which raises a `TypeError`, since the keyword is
`tol`; they now say `tol`.

## Chased and cleared

- The anti-Hermitian growth of #5 of the fifth sweep with a Hubbard $U$ alone
  on a 2D lattice.
- `hubbard_kpm` called directly, dense and sparse, and
  `constrains=["no_charge"]` through `hubbard_kpm` and `Vinteraction_kpm`.
- A bond pairing through the KPM density matrix, one map step.
- k-meshes with `nsuper` other than 1.
- The sparse density-matrix routes with a finite smearing and a level at the
  Fermi energy.
- The finite-temperature total energy of the KPM engines adds a $T=0$ band
  energy to a finite-temperature density matrix; no docstring or guide page
  claims a free energy, so it is a convention, not a finding.
- `real_space_chern` on spinful and Nambu flakes and with `operator=`.
- valley, valley_x and valley_y through `get_vev`.
- `kresolved_orbital_vev` against `full_dm` at an explicit temperature.
- The ring entanglement entropies of periodic 1D and 2D Hamiltonians and the
  Li-Haldane spectrum.
- `selected_bands2d` on a Nambu Hamiltonian, and the sign of the 1D current
  with its equilibrium sum.
- `ScreenedInteraction.get_dict` on the mesh and on an odd mesh, and the
  embedded density matrix with a real symmetric self-energy.

## Left for the next sweep

- `real_space_chern` on a Chern superconductor (Rashba 0.3, exchange 0.6,
  onsite 0.3, pairing 0.3): the bulk marker of a small island was 0.247
  against $-2$ in k-space. The bulk gap was not computed and no larger island
  was run, so it is unexplained; a second parameter set (gap 0.25) gave $-2$.
  Settled on 1 December 2026: it is the size of the island and the small
  gap, not a bug, and no code changed. The gap quoted below is the
  smallest $|E|$ of the BdG spectrum on the k-mesh, half the full gap. Both numbers come
  from the same honeycomb island, `islands.get_geometry(name="honeycomb",
  n=6, nedges=4)`, 252 sites, with the core mask of
  `test_real_space_chern_island.py`: it gives 0.2469 for this model and
  3.7367 for the Haldane superconductor below. In k-space the model has $C=-2$ on the square and the honeycomb lattice and $C=0$ on the
  triangular one, at $n_k=30$ and 60. The gap is 0.141 on the square
  lattice and 0.034 on the honeycomb one, both upper bounds from an
  $80\times80$ mesh.
  The bulk marker, the mean over the sites within a third of the radius of
  an open $L\times L$ flake, and the value at its centre in brackets:

  | lattice, model | $L=8$ | 12 | 16 | 20 | 24 | 30 | 36 |
  |---|---|---|---|---|---|---|---|
  | square, gap 0.141 | $-0.27$ (0.23) | $-0.69$ ($-0.59$) | $-1.50$ ($-1.79$) | $-1.61$ ($-1.52$) | $-1.48$ ($-1.67$) | $-1.76$ ($-1.90$) | $-1.87$ ($-1.94$) |
  | square, Rashba 1, exchange 1, pairing 0.5, gap 0.417 (a $50\times50$ mesh) | $-0.81$ ($-0.67$) | $-1.14$ ($-1.34$) | $-1.55$ ($-1.59$) | $-1.70$ ($-1.80$) | $-1.77$ ($-1.88$) | $-1.91$ ($-1.97$) | |
  | honeycomb, gap 0.034 | 0.58 (0.38) | 0.11 ($-0.04$) | $-0.22$ ($-0.30$) | $-0.34$ ($-0.40$) | | | |

  The honeycomb flake of $L=26$ gives $-0.67$ ($-1.08$). The marker goes to
  $-2$ with the sign of the k-space number, and it gets there at a smaller
  $L$ when the gap is larger, which is what a finite size does. The first
  row is not monotonic between $L=16$ and 24, an oscillation with the size
  that the larger gap of the second row does not show; the flake has edge
  levels down to $|E|=0.011$ at $L=16$ and 0.007 at $L=20$. On the
  honeycomb lattice no dense flake under the memory cap converges, and a
  small polygon island (`islands.get_geometry`, $n=3$ to 7, the core mask of
  `test_real_space_chern_island.py`) gives anything from 1.25 to $-0.01$, so
  0.247 is what a small island of this model gives. On the square lattice
  the same islands give $-0.73$ to $-1.69$. Three checks rule out a bug in
  the Nambu space. A plain numpy marker (`eigh`, the projector on the
  states below zero, positions repeated on the four Nambu orbitals of each
  site) agrees with `real_space_chern` to $10^{-12}$ on the square flakes
  of $L=16$ and 20, with exactly half of the states occupied. The projector
  of `occupied_projector` is idempotent to $10^{-14}$, since the edge levels
  stay far above its smearing of $10^{-7}$. And with zero pairing in the
  Nambu basis the spinful Haldane flake gives 3.913, 3.984 and 3.998 at its
  centre for $L=8$, 12 and 16, exactly twice the 1.957, 1.992 and 1.999 of
  the same flake without Nambu, so the hole block counts as the electron
  one and there is no factor of 2 or sign to fix. Both routes count the
  Chern number of all the negative BdG levels, with the same normalization.
- `real_space_chern(operator=)` on a Nambu flake, against
  `topology.chern(operator=)`: checked on 28 November 2026 on the helical
  p-wave superconductor of the square lattice, whose spin sectors, labelled
  by $\sigma_z\tau_z$, have Chern numbers $\mp1$. Weighted by
  $\sigma_z\tau_z$ the bulk marker of an open flake goes $-1.47$, $-1.82$,
  $-1.95$ for $L=12$, 16, 20 at $\mu=-2$, against $-2.006$ in k-space at
  $n_k=20$; it changes sign at $\mu=2$ and is zero below the band. Weighted
  by the physical spin `"sz"` both routes give zero on every BdG Hamiltonian
  tried (Kane-Mele with and without a singlet pairing, Haldane with s-wave),
  as the docstring of `topology.chern` says
  (`tests/topology/test_real_space_chern_nambu_operator.py`). An operator
  that does not commute with $H$ is still not compared: the two routes
  weight different objects there (the Berry curvature of the bands against
  a symmetrized product of projected positions), so their agreement is not
  a theorem, and what to compare them against needs deciding first.
  Settled on 1 December 2026, by the rule that a routine refuses a case
  it cannot do right: the dense and the KPM marker refuse an operator
  whose commutator with $H$ is above $10^{-8}$ of
  $\|H\|_F\|O\|_\infty$ (`realspace.require_commuting`). That ratio does
  not grow with the flake and is at most 2. On a Kane-Mele flake
  (`islands.get_geometry(name="honeycomb", n=4, nedges=4)`, $t_2=0.1$) it is exactly zero for $s_z$, $8\times10^{-16}$ for
  $\tanh(H)$ built from the eigenvectors, and $2\times10^{-6}$,
  $2\times10^{-4}$ and 0.20 for $s_z$ with a Rashba coupling of
  $10^{-6}$, $10^{-4}$ and 0.1, so about twice the Rashba coupling. It is
  0.40 for $s_z$ on the helical p-wave flake, whose real-space marker
  weighted by $s_z$ is now refused, and zero for $\sigma_z\tau_z$ there
  and for $s_z$ with a singlet pairing. Where it passes nothing changes:
  the $s_z$ marker of the Kane-Mele flake is the marker of the up block
  minus that of the down block, built with numpy from the two blocks, to
  $8\times10^{-14}$ (`tests/topology/test_real_space_chern_commuting_operator.py`).
  The k-space `topology.chern(operator=)` does not check, and on 1
  December 2026 the maintainer kept it so ("Accept, docstring says it"):
  with an operator that does not commute it gives the integral of the
  operator-weighted Berry curvature, the trace of the operator against the
  Green-function Berry curvature, which is well defined but not quantized,
  as the valley Chern number of `examples/2d/valley_chern`, whose valley
  operator commutes with the first-neighbor $H$ only at K and K'. The
  docstrings of `chern`, `mesh_chern`, `precise_chern`, `chern_qtci`,
  `get_berry_curvature_master`, `h.get_chern`, `h.get_berry_curvature` and
  `topologytk.green.berry_green_kfunction` say it. On
  the way, without an operator, a different superconductor from the one of
  the first item, the spinful Haldane model with s-wave pairing ($t_2=0.1$,
  $\Delta=0.2$, full gap 0.5, smallest $|E|$ 0.254), gave a bulk marker of 3.74 against 4.0 in k-space
  on a 252-site island. This is the size of the island too (1 December
  2026, see the first item): on open honeycomb flakes the marker at the
  centre is 3.58, 3.91 and 3.977 for $L=8$, 12 and 16, and the mean within
  a third of the radius 3.33, 3.75 and 3.91, so the deficit drops by
  about four times at each step of 4 in $L$. The island of the first item
  gives 3.7367, and the polygon islands of 216 and 294 sites give 3.47
  and 3.86, so 3.74 sits on the same curve.
- The current and velocity through `get_vev` in 2D and 3D, and the Nambu ring
  entropies.
- The consumers of `get_dict` on an even mesh after #8,
  `get_mean_field_hamiltonian(V=W.get_dict())` and the exciton bands at $Q$
  off the mesh.
- The fine grid of #1 on a k-mesh and through `VJinteraction`,
  `constrains=["no_magnetism"]` and its in-plane variants (the test case
  did not converge in any engine), a converged paired KPM loop, and the jax
  density matrix in single precision.
- `examples/1d/current_haldane`, `current_antihaldane` and `ribbon_velocity`
  print 1D currents and velocities, now larger by $|a_1|$ after #11; their
  comments were not checked against the new numbers. The folders
  `tests/parallel`, `tests/island`, `tests/superconductivity`,
  `tests/spinon`, `tests/kondolattice` and `tests/magnon`, the most exposed
  to #3, #10 and the new `mode=` of `real_space_chern`, were not run on the
  final tree.
- Everything of the embedding and BSE area beyond #6 to #8: the embedding
  with `nsuper>1`, in 2D or with Nambu, cRPA against an oracle, `nkW>nk`,
  the exciton amplitudes, `exciton_bands` with `cores>1` and in 3D,
  `metal=True` magnons, the transverse rung of `Vchannels` against the ring
  oracle, the quantics solver on a spinful 2D model, the iterative solver near
  a degenerate cluster, `gauge="projection"` with screening, and the GPU
  screening path. The workstation for the heavy runs was not reachable, so
  these were not run.

## The checks of 1 December 2026

Item 18 of `open_items.md` lists the checks above that no sweep had run. On
1 December 2026 we ran them on the workstation, against `e2bb317d`. The
oracles are of four kinds, and each entry names its own: a construction
in plain numpy (a Bloch Hamiltonian from the positions, a Fock-space ground
state, a Gaussian state on a torus built by hand), a second route through
pyqula (finite differences of the bands of `get_hk_gen`, a ring built with
`get_supercell`, the exact engine for the KPM one), an exact symmetry
(spin rotation, time reversal), or a mesh or a system large enough to
converge. Only the first kind shares no code with what it checks. The BSE
ones are recorded in `bug_audit_5.md`, under "The checks of 1 December
2026". The scripts
lived in a session scratchpad; each entry says what was run and what it
printed.

### The velocity and the current through get_vev agree with the band speed

What does `get_vev("velocity")` return in 2D and 3D? Not a signed current.
The operator multiplies each eigenstate by its band speed
$|\nabla_k E_n(k)|$, so the expectation value is the occupied sum of
$|\nabla_k E_n|$ weighted by the orbital weight, and `"current"` is the
same operator. So the test the item proposed, a sum that vanishes in
equilibrium and not with a vector potential, does not apply in 2D and 3D,
where the sum is positive by construction. A signed current in 2D and 3D
would be a new feature. We compared instead with the band speed from a
numpy Bloch Hamiltonian that we build from the positions (first
neighbors, atomic gauge), or from finite differences of the eigenvalues
of `h.get_hk_gen()` in Cartesian $k$, on the same `get_kmesh`, site by
site:

| model | $n_k$ | largest difference |
|---|---|---|
| square, spinless, onsite 0.37 | 24 | $6\times10^{-11}$ |
| honeycomb, spinless, mass 0.4 (non-orthogonal cell, two sites) | 20, 31 | $3\times10^{-11}$ |
| honeycomb, spinful, Rashba 0.3, exchange (0.2,0.1,0.3), mass 0.4, Haldane 0.05 | 20 | $6\times10^{-11}$ |
| cubic, spinless, onsite 0.37 | 12 | $8\times10^{-11}$ |
| diamond (fcc, two sites), spinless, mass 0.5 | 9 | $3\times10^{-11}$ |

The difference is the error of the finite differences, and the two names
give the same numbers. In 1D the current is signed, and we checked it
with a uniform vector potential, a phase $\phi$ on every hopping of a
spinless chain with onsite 0.21. On a mesh of $N=17$ points this is a ring
of 17 sites threaded by a flux $17\phi$, which carries a persistent
current: the occupied sum of $dE/dk$ is 0.0636465 at $\phi=0.1$, and
`get_vev("current")` gives the same to $6\times10^{-11}$; at $\phi=0$
both vanish. On a Nambu Hamiltonian the 2D and 3D velocity is refused,
but the error named the optical conductivity, whose Kubo setup builds the
operator, a routine the caller did not call. It now names the velocity
(`tests/operators/test_velocity_nambu_refused.py`).

### The Nambu ring entropies agree with the exact ground state

We compared `entanglement_entropy` of a Bogoliubov-de Gennes Hamiltonian
with two oracles. The first is the exact many-body ground state of the same
ring or torus in Fock space, built with a Jordan-Wigner string, with the
reduced density matrix of region A taken by hand. The second is the
Gaussian formula on a real-space BdG torus that we build from the normal
hoppings of `h.get_dict()` and our own onsite singlet
Delta c^\dagger_\uparrow c^\dagger_\downarrow+{\rm h.c.}1 Our Deltanreproduces the BdG spectrum of `add_swave` at a generic  ^{-15}1

- A Rashba chain (Rashba 0.3, exchange (0.1,0.2,0.15), onsite 00.5
  s-wave 0.3), rings of 4 and 5 cells, region of two cells: pyqula gives
  1.5055958 and 1.6210633, the many-body state the same to ^{-15}1
- A square lattice with Rashba 0.4 and an in-plane exchange
  (0.12,0.05,0.06), so that (k)\neq E(-k) the parallel momentum
  \parallel with 0k_\parallel a nontrivial way, onsite
  00.4 s-wave 0.4. On tori of \times2 \times2 (12 and 16
  modes, so ^{16}) the mean over \parallel 1.0449411
  and 1.0264891 per parallel cell, and the many-body state the same to
  \times10^{-15}1
- The spinful Haldane model on the honeycomb lattice (=0.1 Rashba
  0.2, exchange (0.1,0.05,0.08), onsite 0.3, s-wave 0.3), on tori of
  \times6 \times8 against the Gaussian formula: 1.5285487
  and 1.5421547, the same to \times10^{-14} with a smallest BdG level
  of 0.037.

So the halving of the Nambu entropy and the sum over the parallel momenta
are right, also when (k)\neq E(-k)1 The entropy at a single
\parallel not physical alone, since its hole block belongs to
0k_\parallel on the square model it gives 1.3225672 at
\parallel=0.25 at 0.75, the same number, as it should. No
finding.

### The exciton bands from W.get_dict() at a Q off an even mesh are right

The question is whether the repair of #8 reaches the users of the
dictionary. We took the honeycomb lattice with a sublattice mass of 1,
spinless with $V_1=0.5$, $V_2=0.2$ and spinful with $U=0.6$, $V_1=0.4$
(`density_interaction`), screened it on the even meshes $n_k=4$ and 6, and
passed `W.get_dict()` back as `V=` to the BSE at $Q$ off the mesh,
$Q=(0.13,0.07)$ and $Q=(1/2n_k,0)$ in reduced units.

- The direct (ladder) kernel needs $W$ only at differences of mesh
  points, even when $Q$ is off the mesh, so `V=W.get_dict()` with
  `kernel="direct"` must give what `screening="rpa"` gives. It does, to
  $9\times10^{-15}$, on both models and both meshes.
- The full kernel reads $W(Q)$ from the dictionary off the mesh. With time
  reversal $E(Q)=E(-Q)$, and the energies must be real. They are: $E(Q)$
  and $E(-Q)$ agree to $1.6\times10^{-14}$ with and without the
  Tamm-Dancoff approximation, the imaginary parts are exactly zero, and
  $W(Q)$ is Hermitian to $3\times10^{-16}$.
- `get_exciton_bands(V=W.get_dict())` along a path off the mesh gives the
  energies of one BSE per point to $10^{-14}$.

The dictionary keeps the lattice vectors of the mesh parallelogram, which
on the honeycomb lattice is not $C_3$ symmetric, so $W(Q)$ off the mesh
breaks $C_3$ by its truncation. The excitons at $Q$ and at its $C_3$
partner differ by $8.7\times10^{-4}$ at $n_k=4$ and $1.1\times10^{-4}$ at
$n_k=6$ (spinless), and $6.7\times10^{-3}$ and $3.7\times10^{-4}$
(spinful), so the error falls fast with the mesh. This is the truncation
the docstring of `get_dict` warns about, not a finding.

### get_mean_field_hamiltonian(V=W.get_dict()) is refused, while three texts promise it

The other user of the dictionary that the code advertises is the mean
field. The docstring of `ScreenedInteraction.get_dict`
(`bsetk/screening.py`), the module docstring of `pyqula/screening.py` and
the exciton page of the guide (`documentation/guide/excitons.md`, after
the snippet of `get_screened_interaction`) all say that `W.get_dict()` can
be given to `h.get_mean_field_hamiltonian(V=...)` for a screened-exchange
mean field. No mean-field route takes `V=`. On the models above the
spinless route stops with

```
TypeError: unexpected keyword argument(s) ['V'] in the mean-field calculation; nothing in the call chain consumes them, so they would be ignored
```

and the spinful route, `VJinteraction`, with

```
TypeError: VJinteraction() got an unexpected keyword argument 'V'
```

So the refusal is clear and no number is wrong, but the promised use does
not exist. This is a decision, so nothing changed. The two ways out are to
drop the sentence from the three texts, or to give the mean field a `V=`
that takes a real-space dictionary. The second needs a convention: the
dictionary of `get_dict` is $W$ in the convention of
`bsetk.interaction.bare_interaction`, while the mean field stores
$v=W/2$, so a `V=` would have to halve it, as the BSE does in the other
direction. A function `Vr` of two positions cannot carry a spin- or
orbital-resolved $W$, so it is not a way around it.

**Decided and closed on 1 December 2026: the promise is dropped, and no
`V=` is added.** A screened-exchange mean field needs the bare interaction
in its Hartree term and $W$ in its Fock term, two interactions in one
loop, a new formalism that no case asks for. The two docstrings now name
the use that was checked, `V=W.get_dict()` in the BSE at a $Q$ off the
mesh, and say that the mean field takes no `V=`; the guide and the
notebook `21_screened_interaction.ipynb` drop the clause; and
`bse_excitons.md` records the screened-exchange mean field as
deliberately not built, with what it would need.

### The jax density matrix in single precision ran in TF32 on the card (repaired)

`dmtk/fulldmjax.full_dm_gpu` with `prec="single"`, which no caller inside
the package requests, against the same routine in double precision and
against the numba route `full_dm`, on the k-mesh $n_k=24$, for the
directions (0,0), (1,0), (0,1) and (1,-1), at $\delta=10^{-7}$ and
$10^{-2}$. The models are a gapped spinful honeycomb (Rashba 0.3, exchange
(0.2,0.1,0.3), mass 0.4), its $4\times4$ supercell (64 orbitals), the
same without the mass and with the Fermi level at 0.37 (a metal), and a
Nambu copy with s-wave 0.2.

- Double precision agrees with `full_dm` to $6\times10^{-16}$, on the CPU
  and on the card.
- On jax's CPU backend single precision is off by $7\times10^{-8}$ to
  $2\times10^{-7}$ in the largest entry, the size of the float32 rounding,
  and the trace moves by at most $2.4\times10^{-7}$ on 64 orbitals.
- On the card, with `gpu.set_gpu(True)`, it was off by $1.9\times10^{-5}$
  to $4.0\times10^{-5}$ on every model, and the trace of the supercell by
  $10^{-4}$. A first run with the card visible but without the switch gave
  the CPU numbers to the last digit, so it never ran on the device: the
  switch is what moves jax there. With
  `jax_default_matmul_precision="highest"` the error falls to
  $1\times10^{-7}$ to $4\times10^{-7}$, so the cause is the TF32 that jax
  uses for a float32 product on an Ampere card, the same as finding 2 of
  the BSE checks in `bug_audit_5.md`.
- On the metal at $\delta=10^{-7}$ no level of the mesh sits within the
  float32 error of the Fermi level, so no occupation flips; a mesh that
  puts a level there would flip it, which is what single precision means
  at this smearing.

Repair: every product of `_dm_chunk`, the phases included, asks for
`Precision.HIGHEST`, as `bsetk/chebyshevjax.py` does.
`tests/densitymatrix/test_density_matrix_gpu_single.py` bounds the
single-precision error by $2\times10^{-6}$; on the card it fails on
`e2bb317d` and passes after the change.

### A converged paired KPM loop agrees with the exact engine at a fixed chemical potential

We converged the same Nambu mean field with `get_mean_field_hamiltonian`
(exact diagonalization, `tol=5e-6`) and with
`get_mean_field_hamiltonian_kpm` (`tol=1e-5`) at `npol` 400, 800 and 1600,
both on the mesh $n_k=8$ from the same s-wave guess, and compared the
charge per cell, counted by hand from the eigenvectors of the converged
Hamiltonian on that mesh, the pairing amplitude (the largest entry of the
anomalous block) and the energy. The two models are the spinful
triangular lattice with $U=-1.5$, and the square lattice with Rashba 0.3,
an exchange (0.05,0.03,0.04) and $U=-2$, which mixes singlet and triplet
pairing.

At a fixed chemical potential (`fermi=-1.5` and $-1.3$) the KPM loop
converges onto the exact one, and the difference closes with `npol`:

| model | `npol` | $\Delta_{\rm KPM}-\Delta_{\rm exact}$ | charge | energy |
|---|---|---|---|---|
| triangular, $\Delta=0.1152$ | 400 | $-1.9\times10^{-4}$ | $5\times10^{-5}$ | $2.5\times10^{-7}$ |
| | 800 | $-2.6\times10^{-5}$ | $7\times10^{-6}$ | $2.4\times10^{-7}$ |
| | 1600 | $-1.6\times10^{-6}$ | $-2\times10^{-7}$ | $2.4\times10^{-7}$ |
| square with Rashba, $\Delta=0.3147$ | 400 | $-1.1\times10^{-5}$ | $9\times10^{-7}$ | $3\times10^{-8}$ |
| | 800 | $-2.6\times10^{-6}$ | $3\times10^{-7}$ | $3\times10^{-8}$ |
| | 1600 | $-1.5\times10^{-6}$ | $3\times10^{-7}$ | $3\times10^{-8}$ |

The last digits are at the tolerance of the two loops. So the paired KPM
loop is right.

At a filling the two engines hold different things, by design: the exact
engine holds the charge of the paired state (`superscf.BdGFermiLevel`),
while the KPM loop keeps the Fermi level of the normal state
(`LaggedFermi.shift`), as `tetrahedron_density_matrix.md` records under
"Not touched". On the square model with Rashba at `filling=0.3`, the
exact state holds 0.6000 electrons per cell with $\Delta=0.2505$, and the
KPM state 0.6402, 0.6418 and 0.6424 at the three `npol`, with
$\Delta=0.2912$, 0.2925 and 0.2930. So the difference, 0.042 in the
charge and 17% in the pairing, does not close with `npol`, and the KPM
energy is lower by $10^{-3}$ because it is at another charge. Whether the
KPM loop should hold the charge of the paired state too is the open
question of that record; we only measured its size.

### Finding: the exact paired mean field at a filling misses the charge on a coarse triangular mesh

Not repaired; a decision. On the way to the KPM comparison the exact engine
did not converge at `tol=1e-6` on the spinful triangular lattice with
$U=-1.5$ at `filling=0.2` and $n_k=8$: the error sat at $1.77\times10^{-6}$
for 4000 iterations. At `tol=5e-6`, and at the default tolerance, it does
converge, and then prints

```
The paired state holds the requested charge to 1.2e-01 electrons per cell, not to the tolerance: its quasiparticle spectrum has no gap on this mesh, see scftk.superscf.BdGFermiLevel
```

while the smallest BdG level on that mesh is 0.328, a full gap. The state
holds 0.5156 electrons per cell for a requested 0.4, 29% too many.

The cause is the compressibility of `BdGFermiLevel`, $\kappa=dN/d\mu$ of
the normal state, which sets the step of the offset of the chemical
potential, $-\frac{1}{2}(N-N_0)/\kappa$. It is a finite difference of two
Fermi searches at `filling` $\pm0.05$. On the triangular lattice at
$n_k=8$ the level $E=-2$ (the Van Hove energy, hit by many points of an
even mesh) holds every filling from below 0.1 to above 0.3, so both
searches return $-2$, the difference is clipped to $10^{-6}$ and
$\kappa=2\times10^5$ instead of about 1. The step is then $3\times10^{-7}$
per iteration, so the offset crawls and the loop, which holds the size of
the step and the change of the mean field to `tol`, reads the crawl as
converged. The logged offset after 46 iterations, $-1.33\times10^{-5}$, is
exactly 46 such steps. The give-up of the class never fires (no change of
sign, gain 1, the window of $2\Delta=0.66$ never reached), and the warning
blames a missing gap. So one cause has three faces: a wrong charge at the
default `tol`, no convergence at a tight one, and a warning that says the
opposite of what happened.

| case | $n_k$ | charge, shipped | $\Delta$, shipped | charge, widened | $\Delta$, widened |
|---|---|---|---|---|---|
| triangular, $U=-1.5$, `filling=0.2` | 8 | 0.5156 | 0.3281 | 0.4000 | 0.3089 |
| | 12 | 0.5061 | 0.2824 | 0.4000 | 0.2597 |
| | 16 | 0.4000 | 0.2389 | the same | |
| triangular, $U=-1$, `filling=0.05` | 8 | 0.0949 | 0.065014 | 0.1000 | 0.065003 |
| | 12 | 0.1130 | 0.065521 | 0.1000 | 0.064325 |
| square, $U=-2$, `filling=0.3` and 0.1 | 8, 12, 16 | $N_0$ | | bit for bit the same | |

The "widened" column replaces the compressibility by the same finite
difference with a window that doubles while the two searches land on the
same level, up to the filling itself; there $\kappa=0.96$ at $n_k=8$. A
mesh that resolves the level ($n_k=16$) and every square case give the
same numbers bit for bit on both routes. The second row is the case of
`examples/2d/kpm_scf_benchmark_SC`, whose exact half holds 0.0949
electrons for 0.1. Its pairing moves by only $10^{-5}$, and the smallest
BdG level on the $n_k=8$ mesh moves from 0.065014 to 0.065100. The
example itself, rerun after the repair below with its own `tol=1e-4`,
gives an exact gap from `get_gap()` of 0.130019 against 0.130042 before,
so the 0.13005 that `bug_audit_5.md` quotes moves by $2\times10^{-5}$,
less than the $2\times10^{-4}$ guessed here from the mesh. The
random guess does not matter: seeds 1 and 2 give the same numbers, and so
does a window of $20\Delta$ for the offset.

The widened window is a partial repair. It is keyed on the same
$10^{-6}$, so a shell split by $10^{-5}$ would still give
$\kappa\approx2\times10^4$ and a step of $3\times10^{-6}$, below the
default `tol`, and the same crawl. The complete repair is for the loop to
hold the charge error $N-N_0$ itself, not only the size of the step, when
the state is gapped; that changes when the gapless loops stop, which the
safeguards of `tetrahedron_density_matrix.md` were tuned on, so it is a
decision. The two options: (a) the widened window, which closes the
exactly degenerate shell and touches nothing else measured; (b) a
convergence test on $|N-N_0|$ for a gapped state, with the warning
keyed on the measured gap rather than assumed. Whichever is taken, the
warning should not say "no gap" without looking at the spectrum.

**Decided and repaired on 1 December 2026: option (a), with a warning
that says what held the offset.** The widened finite difference is one
function, `superscf.finite_difference_compressibility(mu_of, filling,
nstates)`, exactly the one measured above: a window of
`min(0.05, filling/2, (1-filling)/2)`, doubled while the difference is at
most $10^{-6}$ and the window is below `0.99*min(filling, 1-filling)`,
then the difference clipped at $10^{-6}$. `BdGFermiLevel.compressibility`
calls it with its Fermi search, and
`ultracelltk.meanfield.SparseBackend.normal_compressibility`, which had
the same clip, with its `get_fermi_energy_T` on the folded mesh. Where the
first difference is above $10^{-6}$ the number is the old one bit for
bit. `BdGFermiLevel.step` now records in `held` what held the offset, in
the plain loop and for the solvers: `"window"` (the plain loop clipped or
gave up on its patience; for a solver the step was clipped or longer
than the whole window), `"flips"` (the plain loop gave up on the changes
of sign at the smallest gain) or `None`. `warn` keeps its condition and
says which: held by the window of the pairing, with the bound; the
charge error kept changing sign at the smallest step; or the offset was
still moving by steps below the tolerance, with $\kappa$. None of the
three states a missing gap as a fact.

On the repaired tree, the triangular lattice at $n_k=8$ holds 0.4000005
electrons per cell for 0.4 with $U=-1.5$ at the default tolerance, and
0.40000004 at `tol=1e-6`, which converges now, where it sat at
$1.77\times10^{-6}$ before; $U=-1$ at `filling=0.05` holds 0.1000001.
`tests/scf/test_bdg_charge_coarse_mesh.py` asserts the charge counted by
hand to $10^{-3}$, a gap above 0.2 and 0.05 and no warning, $\kappa<10$
for the triangular lattice at $n_k=8$, and the square lattice at
`filling=0.3` equal to the plain difference at `df=0.05` exactly. On
`overnight-2026-11-30` three of its four tests fail:

```
assert np.float64(0.11562160773232089) < 0.001
assert np.float64(0.005125283962444729) < 0.001
assert 200000.00000000003 < 10.0
```

and the fourth, the bit-for-bit pin, passes on both. Two old assertions
on the text of the warning moved: the gapless "no level" state of
`tests/ultracell/test_ultracell_shell.py` takes the window branch (its
pairing is zero, so the window is $7\times10^{-16}$), and
`tests/scf/test_bdg_fermi_level_solvers.py` checks that the text does
not say "no gap". The triangular examples at `filling=0.3` (the README,
`superconductivity.md`, `mean-field.md`,
`examples/readme_examples/scf_SC_triplet` at $n_k=40$ and
`examples/2d/nonunitarity_triangular` at $n_k=30$) do not move: their two
Fermi searches at 0.25 and 0.35 differ by 0.57, 1.79, 0.31 and 0.35, far
above $10^{-6}$. In `examples/2d/kpm_scf_benchmark_SC` the s-wave exact
gap moves from 0.130042 to 0.130019. Its triplet case, the ferromagnetic
triangular lattice at `filling=0.3` and $n_k=8$, gives the same numbers
on both trees (gap 0.147839) and on both prints a charge error of 0.07
per cell; the warning now says the window of the pairing, $|x|\le0.103$,
held the offset, where it used to say "no gap". The example ran while
the whole suite ran on the same machine, so its timings, 11.9 s against
0.28 s for the s-wave exact loop, are not a measurement.

Still open. A shell split by about $10^{-5}$ gives $\kappa\approx2\times10^4$
and the same crawl, since the widening is keyed on the same $10^{-6}$. A
level that holds even the widest window still gives the clipped
difference. And option (b), a convergence test on $|N-N_0|$ itself, waits:
it would have to be written in three loops (`densitydensity`,
`spinspin` and the ultracell), and it moves the point where the gapless
loops stop, which the safeguards of `tetrahedron_density_matrix.md` were
tuned on.

**Built on 1 December 2026: the threshold follows T, and a loop that
cannot see the charge is refused.** These are the two decisions of that
day on this item (`open_items.md`). The first one is in
`finite_difference_compressibility`: the window now doubles while the two
Fermi levels differ by at most max($10^{-6}$, $10T$), with $T$ the
temperature of the Fermi search, and a level that holds the widest
window gives the difference clipped at that same scale. The reason for
$10T$ is that the search at $T$ does not return one energy for one level,
it returns two chemical potentials a few $T$ apart. `densitydensity` and
`spinspin` pass their `T` to `BdGFermiLevel(T=)`, and the ultracell passes
its `delta`. Where the first difference is above the threshold the
number is the old one, bit for bit. On the triangular case ($U=-1.5$,
`filling=0.2`, so 0.4 electrons per cell, $n_k=8$, seed 1) the charge is
counted by hand from the eigenvectors of the converged Hamiltonian:

| $T$ | $\kappa$ before | charge before | $\kappa$ now | charge now |
|---|---|---|---|---|
| $10^{-7}$ | 0.956 | 0.4000005 | 0.956 | 0.4000005 |
| $10^{-6}$ | $1.3\times10^5$ | 0.5156 | 0.956 | 0.4000005 |
| $10^{-4}$ | | no convergence in 1000 | 0.951 | 0.4000005 |
| $10^{-3}$ | 132 | no convergence in 1000 | 0.909 | 0.4000005 |
| $10^{-2}$ | 13 | 0.400014 | 0.632 | 0.4000005 |

The smallest BdG level is 0.329 in every row, so the count at $T=0$ is
the count of the loop.

The second decision asks what a shell split by about $10^{-5}$ does, so we
built one. Scaling the hopping along $a_1$ by $1+10^{-5}$ splits the 42
states of the level $E=-2$ into five levels between $-2.00002$ and
$-1.99998$; a Zeeman field of $5\times10^{-6}$ splits them into two
levels $10^{-5}$ apart. The two Fermi levels at fillings 0.15 and 0.25
then differ by $5.9\times10^{-6}$ (anisotropy), and at 0.1 and 0.3 by
$1.0\times10^{-5}$ (Zeeman), above the threshold of $10^{-6}$, so the window
stops and $\kappa$ is $3.4\times10^4$ and $3.9\times10^4$. What happens
next is not the crawl to a false convergence that the paragraph above
guessed. The offset moves by $1.7\times10^{-6}$ per iteration, below the
tolerance of $10^{-5}$, but the error of the loop stays at
$1.7\times10^{-5}$ while the offset drifts, so the loop runs into
`maxiter` with 0.514 electrons per cell for 0.4 and the generic message
of a loop that does not converge (more iterations, another mix, another
guess), none of which helps. The level that holds the widest window we
reproduced on the flat band of the kagome lattice: at $n_k=8$ its level
$E=-2$ holds every filling from 0 to 0.3385, and at `filling=0.15` with
$U=-1.5$ and $T=10^{-7}$ the two Fermi levels across the widest window
differ by $7\times10^{-7}$, $\kappa=1.8\times10^6$, and the loop converges
on the crawl with 1.10 electrons per cell for 0.9.

So the refusal is keyed on the loop, not on $\kappa$ alone.
`BdGFermiLevel.warn` raises `MeanFieldConvergenceError` when nothing held
the offset (`held` is `None`), the gain is whole, the charge is off by
more than 100 times the tolerance and the last step of the offset is
below the tolerance, whether the loop converged or not. Then the step
was small only because $\kappa$ is far too large, and the tolerance cannot
see the charge. A raise at the compressibility itself would refuse too
much: it would refuse a Nambu Hamiltonian whose pairing dies, where the
shell fill holds the charge with any $\kappa$, and at a finite $T$ the clip
at $10T$ gives a $\kappa$ the loop can use (the kagome case at $T=10^{-2}$
below). The window and the changes of sign keep their warning, since the
decision names only these two cases. The message gives the charge, the
step and $\kappa$, then what held the charge, read from the window of
the finite difference: "One level of the mesh holds every filling from
0.0015 to 0.298", or "The Fermi levels of the normal state at the fillings
0.15 and 0.25 differ by only 5.9e-06, a shell of levels of the mesh split
by about that much". It ends with what the user can do: a finer k-mesh,
for a split shell a temperature a few times the splitting, and a fixed
chemical potential with `mu=`. For the ultracell, whose $\kappa$ comes
from its own levels, the message names a larger smearing.

| case | $T$ | $\kappa$ | result |
|---|---|---|---|
| anisotropy $10^{-5}$ | $10^{-7}$ | $3.4\times10^4$ | raises, shell split by $5.9\times10^{-6}$ |
| Zeeman $10^{-5}$ | $10^{-7}$ | $3.9\times10^4$ | raises, shell split by $1.0\times10^{-5}$ |
| anisotropy $10^{-5}$ | $2\times10^{-6}$ | $1.7\times10^4$ | raises, the levels at 0.1 and 0.3 differ by $2.3\times10^{-5}$, above $20T$ |
| anisotropy $10^{-5}$ | $10^{-5}$ | 0.956 | holds 0.4000005 |
| anisotropy $10^{-4}$ | $10^{-7}$ | 3413 | no convergence in 1000, the generic message |
| Zeeman $10^{-4}$ | $10^{-7}$ | 3993 | no convergence in 1000, the generic message |
| kagome flat band, `filling=0.15` | $10^{-7}$ | $1.8\times10^6$ | raises, one level from 0.0015 to 0.298 |
| kagome flat band, `filling=0.15` | $10^{-2}$ | 17.8 | holds 0.9000134 for 0.9 |

The row at $T=2\times10^{-6}$ is why the message says "a few times" and
not "above the splitting": the five levels span $4\times10^{-5}$ in all,
so the wider window of fillings 0.1 and 0.3 reaches levels further apart
than the first one did, and stops again on the shell.

The "before" columns of the first table are the numbers of the overnight
record, not rerun; the rest was run on the new code. The loops hold the
step of the offset to the same raw `tol` that `warn` receives, so the
condition of the raise is the one of the loop. The test file
`tests/scf/test_bdg_charge_coarse_mesh.py` adds the charge at $T=10^{-6}$
to $10^{-2}$, $\kappa$ at $T=10^{-6}$ to $10^{-4}$ against the one at
$10^{-7}$, the clip at the widest window, the refusal on the split shell
and on the flat band with the charge held at the higher $T$, and the
warning that stays for the window, the changes of sign, a reduced gain
and a step above the tolerance. All of `tests/scf` and `tests/ultracell`
pass, 833 tests, with no existing test changed.
`test_no_charge_warning_after_the_maxite_cut` keeps passing because its
hand-built object has no $\kappa$, so it still takes the printed branch.
`examples/2d/kpm_scf_benchmark_SC` runs to the end with the same numbers
as after the first repair: the s-wave exact gap 0.130019, and the
triplet case gap 0.147839 with its warning that the window of the
pairing, $|x|\le0.103$, held the offset, a warning and not a raise.

Still open. A shell split by $10^{-4}$ gives a step of $1.7\times10^{-5}$,
above the tolerance, so the loop is not blind and it ends at `maxiter`
with the generic message; with more iterations it would stop with an
error of about $2\kappa\,\mathrm{tol}$, 0.07 electrons, and then raise.
Option (b), a test on $|N-N_0|$ itself, would close both. The raise
happens inside the engine, so `check_convergence=False` does not turn it
off, and it carries no SCF object (`scf=None`); nothing in the package,
the examples or the notebooks reads `.scf` of this error. No ultracell
case where $T=\delta$ now widens the window, and no quasi-Newton solver on
a crawl, was run.

**Closed by the convergence contract, 1 December 2026.** The maintainer
decided that a loop is converged only when its density matrix holds the
requested charge to the tolerance in total (`mean_field_survey.md`, "The
convergence contract"). So option (b) is built: the plain paired loops
hold $|N-N_0|$ next to the step of the offset (`BdGFermiLevel.charge_miss`),
except once the step gave up or crawls, and a loop that ends with the
charge off is not converged, with `held_by="paired"` and the message of
`BdGFermiLevel.held_message`. `warn` and its raise are gone: the one raise
site is `convergence.require_converged`, the error keeps the SCF object,
and `check_convergence=False` returns it. The window and the changes of
sign, which only warned, now make the loop not converged too, and a loop
cut at `maxiter` with nothing holding its offset and a $\kappa$ from the
bands keeps the message of a slow loop. The message named `mu=`, which the
loops refuse; it now names `fermi=`. The shell split by $10^{-4}$ at
$T=10^{-7}$, `maxiter=300`, now raises with the shell: 0.5104 electrons per
cell for 0.4, $\kappa=3.41\times10^3$, and the two Fermi levels of the
finite difference $5.9\times10^{-5}$ apart. The split by $10^{-5}$ raises
with 0.5153 for 0.4, $\kappa=3.4\times10^4$, levels $5.9\times10^{-6}$ apart.
Still open: the quasi-Newton solvers take no charge term, so they can end
with $|N-N_0|$ of about $\kappa$ times `tol` and the message of a slow
loop; this was not measured.

### The three 1D examples run, and quote no number

`examples/1d/current_haldane`, `current_antihaldane` and `ribbon_velocity`
run to the end on the current tree. None prints a number, and their
comments quote none, so there is nothing that #11 could have made stale;
only the scale of their colour bars grew by $|a_1|=\sqrt3$. The velocity
of the Kane-Mele zigzag ribbon reaches 1.4796, just below the Dirac
velocity of graphene, $\frac32 t a_{cc}=1.5$ in units where the
first-neighbor distance is 1, which is what the Cartesian velocity of #11
should give; per unit cell it would have been 0.854.

### constraints=["no_magnetism"] and its in-plane variants are right, where the mesh lets a paramagnet converge

Without spin-orbit coupling the antiferromagnet of the Hubbard model has
the same energy and moment along any axis, so the in-plane variants have
an exact oracle in the free loop. On the spinful honeycomb lattice ($U=3$,
half filling, $n_k=6$) and the $2\times2$ square lattice ($U=2.5$,
$n_k=8$), from two random guesses:

- `no_inplane_magnetism` gives $m_x=m_y=0$ to $10^{-17}$, the whole moment
  along $z$, $|m|=0.449322$ (honeycomb) and 0.481822 (square), and
  `no_offplane_magnetism` gives $m_z=0$ to $10^{-16}$ with the same $|m|$.
  Both agree with the free loop in $|m|$ to $10^{-6}$ and in the energy to
  $1.5\times10^{-6}$, which is the tolerance of the loop.
- `no_magnetism` and the pair `["no_inplane_magnetism",
  "no_offplane_magnetism"]` give the same energy to $10^{-15}$ and
  $|m|<2\times10^{-16}$, on the honeycomb lattice at $n_k=7$ and 8. Below
  the instability ($U=1.5$, $n_k=7$) the free loop finds the paramagnet
  by itself, and `no_magnetism` gives its energy to $10^{-11}$.

Where `no_magnetism` does not converge, the mesh is the cause. On the
honeycomb lattice at $n_k=6$ the mesh holds the Dirac points, a
degenerate level exactly at the Fermi energy, and the loop does not
converge at any $U$ we tried, down to 0.5. The free loop on the same mesh
converges, but only by breaking the spin symmetry on that level, to a
moment of 0.065 at $U=0.5$ and 0.076 at $U=1$, far below the instability,
which on $n_k=7$ gives a paramagnet to $10^{-6}$. The half-filled square
lattice has its Fermi surface on the mesh at every $n_k$ we tried (5, 7,
8), and `no_magnetism` does not converge there either. This is the
partly filled shell of a metal at $T=10^{-7}$, the case
`tetrahedron_density_matrix.md` and the record of the fractional charge
describe, and not the constraint: the constraint only removes the one way
the free loop has out of the shell. No finding; a mesh that avoids the
level, or a temperature, is the way to run it: on the honeycomb lattice at
$n_k=6$ and $U=3$, `no_magnetism` converges at `T=0.01` and 0.05, with
$|m|<3\times10^{-16}$ and energies 1.3e-9 apart.

### The embedding with Nambu agrees with a large ring, to an error set by delta

`Embedding(h, m=defect).get_density_matrix()` of a Bogoliubov-de Gennes
chain (Rashba 0.3, onsite $-1$, s-wave 0.3) with a magnetic impurity
(exchange 0.8 along $z$ on one site, a Yu-Shiba-Rusinov level at 0.206),
against the same cell in a periodic ring of 20, 40 and 80 cells
diagonalized densely, whose density matrix has converged with the ring to
$4\times10^{-5}$. The embedding is off by $2.1\times10^{-3}$ on entries of
order 0.77, and the pristine chain by $1.7\times10^{-3}$ against `full_dm`
at $n_k=400$, which agrees with the ring to $2\times10^{-8}$. The error is
the broadening of the contour, `delta=1e-2` by default in
`embeddingtk/embedded.get_dm`, and it goes linearly with it:

| `delta` | 1e-2 (default) | 1e-4 | 1e-5 (`eps=1e-8`, `emin=-20`) |
|---|---|---|---|
| largest error | $2.1\times10^{-3}$ | $2.1\times10^{-5}$ | $2.1\times10^{-6}$ |

`eps` does not move it. A normal gapped chain (stagger 0.9, Rashba 0.3,
the same impurity) gives $2.5\times10^{-3}$ at the default and
$2.5\times10^{-5}$ at `delta=1e-4`, so nothing here is specific to Nambu:
the hole block and the anomalous block are right. In 2D, on the square
lattice with the same terms, the embedding against tori of $10\times10$
and $14\times14$ cells gives $1.4\times10^{-2}$ and $5.7\times10^{-3}$
with the impurity, still falling with the torus, so the 2D number is
bounded by the torus and not by the embedding.

Whether the default `delta` of the embedded density matrix should be
smaller is a decision, since it changes the numbers of every embedded
mean field by up to 0.2 `delta`; the measurement is here. Finding 7 of
`bug_audit_5.md` checked the same route at `delta=1e-3`, where the error
is ten times smaller.

**Decided on 1 December 2026 (Fable): keep `delta=1e-2`, and close the
contour (43f4b217).** The error is not the broadening of the levels but
the two vertical segments that close the contour, at the Fermi energy and
at `emin`, which `get_dm` left out. Its two semicircles run at a height
`delta` above and below the real axis, so the occupations were a
Lorentzian step with tails $\delta/E$. To first order in `delta` the
segments add

$$\rho \mathrel{+}= \frac{\delta}{2\pi}\left[G(i\delta)+G(-i\delta)-G(e_{min}+i\delta)-G(e_{min}-i\delta)\right],$$

and the tails go as $(\delta/E)^3$. The four Green's functions are taken at
the points where the semicircles end, from the same closures as the
contour, so in 3D the kept mesh serves them. `delta` is now a regulator,
the height of the contour, and the docstring of `get_dm` says so. Measured
by Fable, largest error of the density matrix:

| System, reference | plain 1e-2 | plain 1e-3 | plain 1e-4 | ends 1e-2 | ends 1e-3 |
|---|---|---|---|---|---|
| 1D Nambu chain with the YSR impurity, ring of 160 cells | $2.1\times10^{-3}$ | $2.1\times10^{-4}$ | $2.1\times10^{-5}$ | $2.5\times10^{-6}$ | $1.0\times10^{-7}$ |
| 1D metal (spinless, two sites, onsite 0.3), exact | $1.6\times10^{-3}$ | $1.6\times10^{-4}$ | $1.6\times10^{-5}$ | $3.7\times10^{-6}$ | $3.4\times10^{-7}$ |
| the same with an onsite defect 0.7, extrapolated to $\delta=0$ | $1.4\times10^{-3}$ | $1.4\times10^{-4}$ | $1.3\times10^{-5}$ | $3.5\times10^{-6}$ | $2.1\times10^{-7}$ |
| 2D honeycomb, mass 0.5, `get_density_matrix(nk=80)` | $1.3\times10^{-3}$ | $1.3\times10^{-4}$ | | $3.1\times10^{-6}$ | $3.1\times10^{-6}$ |
| 2D square metal, onsite 0.37, a $3000^2$ mesh | $4.2\times10^{-4}$ | $9.2\times10^{-5}$ | | $5.4\times10^{-6}$ | $6.5\times10^{-5}$ |

The square metal at `delta=1e-3` is a bound, not an error: the reference
is good to about $10^{-5}$, and the capped mesh of the contour points close
to the axis (`embedding.nk_contour_cap`) enters the end at the Fermi
energy with the weight $\delta/2\pi$. The default of
`Embedded_Hamiltonian`, `delta=1e-4`, stays. Tests:
`tests/embedding/test_embedding_contour_ends.py`, four systems at the
default `delta` with a bound of $10^{-4}$, which all fail on the code
before with $1.6\times10^{-3}$, $2.1\times10^{-3}$, $1.3\times10^{-3}$ and
$4.2\times10^{-4}$, and pass after with $3.7\times10^{-6}$,
$2.5\times10^{-6}$, $3.1\times10^{-6}$ and $5.4\times10^{-6}$ (the 1D
metal, the Nambu chain against a ring of 80 cells, the honeycomb against
`nk=60`, the square metal); the oracle of
`tests/embedding/test_embedding_selfenergy_density_matrix.py`, the
real-axis integral at `delta=5e-2`, takes the same end term from the
retarded function alone.

**The ends to second order (1 December 2026).** The maintainer's rule:
the ends get their second-order term if it costs at most about 3 times
more, otherwise the docstring states the error. They are now added by the
midpoint rule, at the height $\delta/2$:

$$\rho \mathrel{+}= \frac{\delta}{2\pi}\left[G(i\delta/2)+G(-i\delta/2)-G(e_{min}+i\delta/2)-G(e_{min}-i\delta/2)\right].$$

Why the first order was enough without a self-energy and not with one.
Each end is $\frac{1}{2\pi}\int_0^\delta f(y)\,dy$ with
$f(y)=G(E+iy)+G(E-iy)$, and the first order takes $\delta f(\delta)$, which
is off by $-\frac{\delta^2}{2}f'(0)$ plus terms of order $\delta^3$. For a
Hermitian $H$ the two halves are one function, $G(z)=(z-H)^{-1}$, so
$f(y)$ is even in $y$ and $f'(0)=0$: the error is of order $\delta^3$.
With a self-energy the upper half is the retarded function and the lower
one the advanced one, two different functions. For $\Sigma=-i\Gamma$,
$f(y)=F(y+\Gamma)$ with $F(s)=(is-H)^{-1}+(-is-H)^{-1}$, so $f'(0)=F'(\Gamma)$
is not zero and the error is of order $\delta^2$. A Fermi surface of a
crystal does the same in a weaker way: $f(y)$ gets a term linear in $|y|$,
proportional to the slope of the density of states at the Fermi energy.
On the 1D metal below, at `eps=1e-7`, the first order falls from
$1.03\times10^{-4}$ at `delta=5e-2` to $4.1\times10^{-6}$ at 1e-2, a factor
25, so it goes as $\delta^2$ there too, and the midpoint gives
$7.8\times10^{-9}$ and $2.8\times10^{-9}$. The midpoint rule is exact for a linear $f$, so its error is of order
$\delta^3$ in all these cases, and it costs the same four Green's
functions as the first order.

The oracle shares nothing with the contour. For a constant self-energy
$G(E)=(E-A)^{-1}$ with $A=H+\Sigma$ a constant non-Hermitian matrix whose
spectrum lies in the lower half plane, and
$\int_{e_{min}}^0(E-A)^{-1}dE=\log(-A)-\log(e_{min}-A)$ exactly, with the
matrix logarithm; no branch cut is crossed, since $E-A$ keeps its
spectrum in the upper half plane. A self-energy $c/(E-p)$ with $p$ in the
lower half plane is that of a level at $p$ coupled by $\sqrt{c}$, so the
same formula holds for the matrix with that level added, projected on
the system. The formula agrees with a composite Gauss-Legendre integral
on the real axis at $y=0$, 1000 and 4000 panels of 20 points, to
$3\times10^{-15}$ to $4\times10^{-15}$ on every case below.

Largest error against that oracle, chain of 6 sites (4 for the complex
Hermitian one), `emin=-10`, `eps=1e-4`:

| Self-energy | first, 5e-2 | midpoint, 5e-2 | first, 1e-2 | midpoint, 1e-2 |
|---|---|---|---|---|
| $-0.5i$ on the two ends, `embed_hamiltonian` | $7.5\times10^{-4}$ | $4.1\times10^{-6}$ | $3.0\times10^{-5}$ | $1.9\times10^{-7}$ |
| $\Lambda-i\Gamma$, $\Lambda$ complex Hermitian | $7.5\times10^{-4}$ | $9.3\times10^{-6}$ | $3.2\times10^{-5}$ | $1.6\times10^{-7}$ |
| `Embedding(h, selfenergy=1.0)` | $5.5\times10^{-4}$ | $7.2\times10^{-6}$ | $2.4\times10^{-5}$ | $1.8\times10^{-7}$ |
| $0.8/(E+i\delta-0.5+0.6i)$ on the two ends | $5.0\times10^{-4}$ | $2.0\times10^{-5}$ | $2.3\times10^{-5}$ | $2.6\times10^{-7}$ |

At `eps=1e-7` the midpoint gives $4.0\times10^{-6}$ to $2.0\times10^{-5}$
at 5e-2, $3.2\times10^{-8}$ to $2.3\times10^{-7}$ at 1e-2 and
$1.0\times10^{-10}$ to $2.4\times10^{-10}$ at 1e-3: from 5e-2 to 1e-2 it
falls by $125=5^3$ on the first case, so it goes as $\delta^3$, and at the
default `eps` the contour itself adds about $10^{-7}$. A two-point Gauss rule on each segment gives $10^{-10}$, but
its lower point sits at $0.21\delta$. An extrapolation from the heights
$\delta$ and $2\delta$, $\delta[\frac32 f(\delta)-\frac12 f(2\delta)]$, also of
second order, gave $4.6\times10^{-7}$ to $2.1\times10^{-6}$ at 1e-2 and
$3.2\times10^{-6}$ on the Nambu chain, with four more Green's functions.

Without a self-energy, at the default `delta=1e-2` and `eps`:

| System, reference | first | midpoint | time, midpoint over first |
|---|---|---|---|
| 1D metal, exact | $3.75\times10^{-6}$ | $3.7\times10^{-7}$ | 1.00 |
| 1D Nambu chain with the YSR impurity, ring of 160 cells | $2.5\times10^{-6}$ | $4.1\times10^{-7}$ | 1.00 |
| 2D gapped honeycomb, `nk=80` | $3.1\times10^{-6}$ | $3.1\times10^{-6}$ | 1.00 |
| 2D square metal, exact | $5.9\times10^{-6}$ | $5.8\times10^{-5}$ | 1.00 |
| 3D cubic lattice with an onsite defect, `gf_mode="triangle"` | | $\lvert\Delta\rvert=6.5\times10^{-7}$ | 1.02 (10.8 s to 11.1 s) |

The times compare the midpoint with the committed `get_density_matrix`
of the first order, the better of two runs, at four threads; the 3D row
has no reference, and $\lvert\Delta\rvert$ is the largest change between the
two rules.

The cost is the same: the same number of Green's functions, and in 3D
two more simplex sums out of about 46, since the points at $\delta/2$
are not on the semicircle. In 2D the end rule is not what sets the error.
The exact density of the square metal is the integral over $k_x$ of the
occupied fraction of $k_y$, $1-\arccos(c)/\pi$ with
$c=(-0.37-2\cos k_x)/2$, good to $10^{-10}$. Taking the four end points on a
mesh of $8/\eta$ points instead of the capped one
(`embedding.nk_contour_cap=50`), every rule gives $4.4\times10^{-5}$ to
$5.0\times10^{-5}$ at 1e-2, and the same at `eps=1e-6`, so the capped mesh
of the contour points near the real axis sets about $5\times10^{-5}$. The
$5.9\times10^{-6}$ of the first order was a cancellation of that error
against the capped end point: at `delta=3e-3` the first order gives
$5.5\times10^{-5}$. Other fillings of the same square lattice, at the
default `delta`, against the exact density:

| onsite | -1.3 | -0.6 | 0.37 | 0.9 | 2.1 |
|---|---|---|---|---|---|
| first order | $5.5\times10^{-4}$ | $1.8\times10^{-5}$ | $5.9\times10^{-6}$ | $2.7\times10^{-4}$ | $1.4\times10^{-4}$ |
| midpoint | $5.6\times10^{-4}$ | $1.6\times10^{-5}$ | $5.8\times10^{-5}$ | $3.0\times10^{-4}$ | $1.7\times10^{-4}$ |

The two rules scatter together, so the end rule does not set the 2D
error, and at the default the 2D embedded density matrix of a metal is
off by up to $6\times10^{-4}$, above the $10^{-4}$ of the test, which
only covers the onsite 0.37. The cause is in the 2D contour and not
isolated here; at onsite 0.37 the end points on a fine mesh point to the
capped mesh near the real axis. Raising the cap is a separate cost
question; `bug_audit_9.md` #78 measured no cap at about 3 times the time
of cap 50 on the honeycomb lattice. Left open.

**The 2D contour against the rule on defaults (1 December 2026).** The
rule is that a default is converged to about $10^{-6}$, and an accurate
route that costs at most about 3 times more becomes the default. We
measured the committed default again on D22, one run each at four
threads with the machine otherwise idle (load 0.1 to 1.2, the other runs
of the day queued behind the same lock). The meshes of the contour are
chosen by `embedding.contour_mesh`, $\max(20,\lceil 8/\eta\rceil)$ capped at
`embedding.nk_contour_cap=50`, with $\eta=|\mathrm{Im}\,z+\delta|$, read by
`embedding.ContourGreen`, which sums the 1D decimation along $k_y$ over
$n_k$ points of $k_x$ ("renormalization" mode of `bloch_selfenergy`).

| onsite | -1.3 | -0.6 | 0.37 | 0.9 | 2.1 |
|---|---|---|---|---|---|
| error against the exact density | $5.6\times10^{-4}$ | $1.6\times10^{-5}$ | $5.8\times10^{-5}$ | $3.0\times10^{-4}$ | $1.7\times10^{-4}$ |
| time (s) | 266 | 10.4 | 2.4 | 6.5 | 264 |
| contour points | 10398 | 478 | 110 | 302 | 10430 |
| $\sum n_k$ over the points | 362118 | 15788 | 3598 | 9790 | 363238 |

The errors are those of the midpoint row above, so the harness and the
oracle agree with that table. Two things come out. The error roughly
follows the velocity of the band edge of the $k_x$ chains at the Fermi
energy, $2|\sin k_x^*|$ with $\cos k_x^*=(-\epsilon_0+2)/2$ for the onsite
energy $\epsilon_0$, in units of the hopping: it is large at -1.3, 0.9 and
2.1, where $|\sin k_x^*|$ is 0.94, 0.84 and 1.0, and small at 0.37 and
-0.6, where it is 0.58 and 0.71, though not in strict order. This is what we expect from a
trapezoid sum over $k_x$, whose error goes as $e^{-n_k d}$ with $d\approx
\eta/v$ the distance of the branch point to the real $k_x$ axis, so the
capped points close to the real axis set it. And the cost scatters by a
factor 100 with the filling: at -1.3 and 2.1 the adaptive Simpson rule of
the contour takes $10^4$ points instead of about 100. The likely reason,
not checked, is that $\lceil 8/\eta\rceil$ changes by one point at a time
between $\eta=0.16$ and 0.4, so the integrand has about 30 small jumps,
and the tolerance of the rule, halved at each split, never accepts a
jump. A profile at onsite 0.37 shows a second cost that does not depend
on the mesh: three quarters of the 5.7 s go to `htk.kchain.kchain`,
which builds the multicell copy of the Hamiltonian once per $k$-point and
calls `get_no_multicell()` for a result it does not use.

What was not measured. The candidates (the cap raised to 100, 200 or
lifted, a mesh $16/\eta$ or $24/\eta$ without a cap, a mesh that doubles
from 25 points, constant meshes, `eps=1e-6`) were queued and cancelled
before they ran, so we have no candidate that reaches $10^{-6}$ at the
five fillings and no timing of one. The timings go to Triton. The rule
therefore keeps the default for now, and the `get_dm` docstring states
the error of a 2D metal at the default, the cost scatter, and the module
setting `embedding.nk_contour_cap` that lowers the error; the comment
above `nk_contour_cap` says the same. The hoisting of the multicell copy
out of the $k$ loop is exact and would lower the cost of every candidate,
but it was not timed and is not in this change.

Added on 5 December 2026. The copy is now gone instead of hoisted.
`htk.kchain` reads the hoppings of the Hamiltonian in place
(`cell_hoppings`), finds the range of the hoppings once, and checks that
each backward hopping is the dagger of the forward one directly on the
hoppings (`check_dagger_pairs`), which is what the call to
`get_no_multicell()`, whose result was discarded, did as a side effect. The Bloch phases read $k$ once
per call. The numbers are the same bit for bit, on 1D, 2D and 3D cases,
spinful ones with Rashba coupling, sparse and multicell inputs, and
second-neighbor and long-range hoppings. On one cluster node, the onsite
0.37 case went from 3.2 s to 1.5 s, the Nambu square from 2.1 s to 1.35 s,
and 300 $k$-points of `kchain` on a 200-site honeycomb supercell from
17 s to 3.5 s. What is left of the 1.5 s is mostly the Sancho-Rubio
decimation, which runs in pure Python by default.

Tests. `tests/embedding/test_embedding_contour_ends.py` checks the square
metal at the onsite energies -0.6, 0.37 and 0.9 against the exact
density, at $3\times10^{-5}$, $10^{-4}$ and $5\times10^{-4}$, about twice the
error of the default. The onsite energies -1.3 and 2.1 take about 270 s
each and are left out of the suite.

Tests. `tests/embedding/test_embedding_selfenergy_density_matrix.py` now
checks the constant boundary self-energy, the complex Hermitian matrix and
an analytic callable at `delta=1e-2` against the exact oracle, with a
bound of $10^{-6}$, which the first order misses by $2\times10^{-5}$ to
$3\times10^{-5}$. The delta is passed explicitly, since
`Embedded_Hamiltonian` has its own default, `delta=1e-4`, where the first
order, going as $\delta^2$, is good to about $3\times10^{-9}$: on the code
before, these two tests passed at that default.
`tests/embedding/test_embedding_contour_ends.py` tightens the two 1D
systems to $10^{-6}$ and compares the square metal with the exact density.
`tests/embedding/test_embedding_contour_mesh.py` counts two more kernel
calls in the kept block.

**A callable self-energy that reads the real energy alone.** The
contour integrates $G(z+i\delta)$ on a semicircle through real points, which is
exact only if the whole Green's function, the self-energy included, is
one analytic function of $z+i\delta$. `object2selfenergy` handed a callable
`energy=z` and `delta=`, so a callable that reads `energy` alone returned
$\Sigma(z)$ next to $G_0(z+i\delta)$, a Lorentzian broadening on top of
$\Sigma$ whose error goes as $\delta$; the boundary embedding called
`selfenergy(energy)` and never passed `delta`, so a user could not avoid
it there. The maintainer chose on 1 December 2026 "z+i delta if it lacks
delta". A callable that names `delta` in its signature, as a
positional-or-keyword or a keyword-only parameter, keeps the contract of
#13: it is handed `energy=z` and `delta=` and returns
$\Sigma(z+i\delta)$ itself. Any other callable, a bare `**kwargs`
included, is handed `energy=z+i delta` and no `delta`, so that it cannot
add the shift twice. The boundary embedding follows the same rule, with
its positional call kept: `selfenergy(z, delta=delta)` or
`selfenergy(z+i delta)`. The lower contour is still the continuation
$\Sigma(z)=\Sigma(z^*)^\dagger$ for both kinds, and the `analytic`
attribute and the refusal of a non-analytic callable stay.

The signature is read once with `inspect.signature`, by
`embeddingtk.selfenergies.names_delta`, when the callable is wrapped:
`object2selfenergy` at the construction of `Embedded_Hamiltonian`, and
`boundaryembedding.boundary_selfenergy` at the construction of
`Embedding`, which now stores the wrapped callable, with its `analytic`
attribute, as `selfenergy`. A signature that cannot be read counts as not
naming `delta`. The semimetal helper of #13 now names `delta`, so it still
reads the real energy and not $|E+i\delta|$; its Green's functions and
spectral function are the same bit for bit.

On the chain of 6 sites with $0.8/(E-0.5+0.6i)$ on its ends, against the
matrix-logarithm oracle, a callable of the energy alone gave:

| `delta` | 5e-2 | 1e-2 | 1e-3 |
|---|---|---|---|
| before, both embeddings | $3.2\times10^{-3}$ | $6.8\times10^{-4}$ | $6.9\times10^{-5}$ |
| now, both embeddings | $2.0\times10^{-5}$ | $2.6\times10^{-7}$ | $1.8\times10^{-7}$ |

The new numbers are the ones of a callable that names `delta`, which were
already at the level of the oracle; at 5e-2 the $2\times10^{-5}$ is the
$\delta^3$ of the midpoint ends, not the self-energy. A callable of the
energy alone and its twin that names `delta` now give the same density
matrix exactly, at the three `delta`, in both embeddings, and the density
matrix of `embed_hamiltonian` with a callable that names `delta` is the
same bit for bit as before. A boundary callable that names `delta` used
to get its own default, since the routine passed the energy alone, and
now gets the `delta` of each point, so its numbers moved, to the exact
ones. Nothing else takes a user self-energy with a `delta`: the transport
and Keldysh self-energies, `qtcitk/selfenergy_qtci.py` included, are
built from the leads at real energies with the `delta` of the lead solve,
and `greenwinding.hamiltonian_ginv(selfenergy=)` takes a callable of
$(z,q)$ that it calls at complex $z$, with no `delta`.

The heights at real energies. The wrapper had its own default, $10^{-4}$,
while `Embedded_Hamiltonian.get_gf` without `delta=` took G0 at the
$10^{-5}$ of `Hamiltonian.get_gf`, `get_kdos` took G0 at the $10^{-3}$ of
`get_gk_gen`, and a `delta=` given to the constructor did not reach the
wrapper. The maintainer chose the same day that the self-energy sits at
the same height as the G0 it is added to. So `get_gf` and `get_kdos` now
pass to the wrapper exactly the `delta` of their G0, the one given or the
default of the routine that builds G0, read from its signature;
`get_A` and `get_ldos` go through `get_gf` with their own `delta`. No
height of G0 moves. The `delta=` of the constructor is now the default of
the wrapper, which only a direct call of `eh.selfenergy` without `delta`
still reads. The density matrix always passed `delta` and is not
affected.

Tests, in `tests/embedding/test_embedding_selfenergy_density_matrix.py`:
a callable of the energy alone gives the exact density matrix at
`delta=1e-2` through `embed_hamiltonian` and through
`Embedding(h, selfenergy=callable)`, with the bound of $10^{-6}$; the
boundary test now uses this exact oracle, and the real-axis oracle that
shared the shift is gone; the two kinds of callable give the same density
matrix at 5e-2, 1e-2 and 1e-3 to $10^{-12}$; which signatures name
`delta`; the signature is read once per embedding, not at every energy;
the semimetal selfenergy reads the real energy; `get_gf`, `get_ldos` and
`get_kdos` take the self-energy at the height of their G0, at the
default heights and at a given `delta`, where a callable of the energy
alone and its twin agree to $10^{-12}$ and both equal
$(z-H-\Sigma(z))^{-1}$ built by hand to $10^{-10}$. All of them but the
semimetal one fail on the source before, which already passed the real
energy to the semimetal helper; the last one also fails on the first
version of this change, where the wrapper kept its own default.
