# future_development

Maintainer-facing roadmaps for work that is planned, partially done, or
scoped-but-not-started. These are notes to a future implementer (human or
Claude), not user documentation -- user-facing behaviour belongs in the
user guide (the website pages under `documentation/guide/`) and `README.md`.

A document here should say what exists today, what is missing, what was
already measured or ruled out, and what the next decision point is, so that
picking the work up again does not mean re-deriving conclusions that were
already reached once.

- [`open_items.md`](open_items.md) -- one list of everything the records below
  leave open after the session of 29 November 2026 (release 0.0.98), most
  important first: wrong numbers, performance, smaller items, checks never run
  and pending decisions, each pointing to the record with the measurements.
  Start here when choosing what to work on next.

- [`bug_audit.md`](bug_audit.md) -- the standing list from the four-lens
  audit sweep: every finding with its reproduction, what has been fixed and
  in which commit, why the two items that were decisions rather than repairs
  were decided the way they were (nothing in it is open now), the areas the
  sweep did not cover, and one candidate it chased and cleared.

- [`bug_audit_2.md`](bug_audit_2.md) -- the eight-lens second sweep, aimed at
  the areas the first one listed as not covered: 80 distinct findings (bugs,
  optimization candidates, and coverage/documentation holes), each with its
  reproduction, its oracle, and the structural cause. **76 are fixed**, each
  with a regression test asserting an invariant; the four that remain are
  decisions rather than repairs and the file says why each one is. Read its
  "Status" section before re-opening anything, and its list of user-visible
  behaviour changes before upgrading -- a great many of these fixes turn a
  silent wrong number into a right one or into a raised exception.

- [`bug_audit_2_reproductions.md`](bug_audit_2_reproductions.md) -- the 211
  scripts written while producing that audit and then fixing it, preserved
  verbatim (with absolute paths replaced by placeholders) and annotated with the
  finding each one backs. Evidence, not a test suite: they print numbers a human
  reads and none of them asserts.

- [`bug_audit_3.md`](bug_audit_3.md) -- the third sweep, aimed at the five
  areas the second one left unexercised (the jax SCF solvers, the 3D superfluid
  weight, the qtci SCF backend, Broyden mixing and the per-site filling): 18
  findings, **16 fixed**, each with a regression test that fails on the unfixed
  source, and two more fixed after it (the unbounded `maxite` default of the
  numpy mean-field loops, now 1000, and `fsolve` stalling at a soft mode), with
  the qtci resolution limit in high-symmetry metals closed too. Read its list
  of user-visible changes before upgrading -- two of them are breaking. It also records why the qtci backend was kept although its cross
  interpolation compresses nothing in 2D, and where a fourth sweep should start.

- [`bug_audit_4.md`](bug_audit_4.md) -- the fourth sweep, on the
  superconductivity routines: seven findings, all closed, among them four
  pairing modes that broke Fermi antisymmetry (removed) and the spinless Nambu
  Hilbert space (removed, so a Nambu Hamiltonian is always spinful). Read its
  user-visible changes before upgrading, since three are breaking. It also
  records the closed-form spectra, the Beenakker check and the exact
  diagonalization the Nambu construction passed, and why a spectrum-level
  particle-hole check cannot see a broken Fermi antisymmetry. The small items
  it left open (an unchecked pairing callable, `get_dagger` at $-R$, the BKT
  bracket, two dead functions) were closed afterwards.

- [`bug_audit_5.md`](bug_audit_5.md) -- the fifth sweep, on four places no
  sweep had run against an independent oracle: the KPM mean field, the
  routines that consume a density matrix, the backends that compute one, and
  the BSE package. Sixteen findings, **all closed**, ten as repairs and six
  as the maintainer's decisions: among them a projection gauge that moved
  the exciton energies of the quantics solver, expectation values that
  counted twice or returned zero on a Nambu Hamiltonian, and a KPM
  mean-field loop that amplified its own roundoff and found its Fermi level
  at the wrong temperature. Read its user-visible changes before upgrading,
  since five are breaking, one of them from after the sweep, when the things
  its fix pass left were closed (a numpy-array `nk`, the KPM benchmark
  examples, a spinless $U$ in the Hubbard wrappers, the `scale` of the KPM
  density of states). It also records what was checked and found right, and
  where a sixth sweep should start. "The checks of 1 December 2026" runs
  every BSE check that list left, against oracles: two repairs (the
  iterative solver stalled on a dense cluster, and the single-precision
  products on the card ran in TF32, in the screening, the jax density
  matrix and the spin response); the quantics solver at $n_k=32$ on a
  spinful 2D model did not fit in memory.

- [`bug_audit_6.md`](bug_audit_6.md) -- the sixth sweep, on the list the
  fifth one left for the next sweep: thirteen findings, **all closed**, each with
  a regression test that fails on the unfixed source (a KPM Fermi count that
  aliased a large `npol` at finite temperature, NaN at `delta=0` in the
  direct density-matrix routes, `get_vev` of an operator without a matrix at
  the wrong temperature, `spectrum.ev2d` counting twice on Nambu, the 1D
  current on a dense Hamiltonian, two embedding self-energies conjugated the
  wrong way, a screened interaction that was not Hermitian off an even
  mesh, and a given KPM scale within 1% of the spectral radius, now
  refused, `cores=` of the KPM engines, now a thread count, the 1D
  velocity, now Cartesian, a defect ignored with `selfenergy=`, now
  refused, and one contract for the callable self-energies of both
  embeddings, under which the non-analytic semimetal one gives the right
  LDOS and is refused by the density matrix); five of them were the
  maintainer's decisions. Read its user-visible changes before upgrading.
  "The checks of 1 December 2026" runs the rest of its list against
  oracles (item 18 of `open_items.md`): all agree, the 2D and 3D velocity
  of a Nambu Hamiltonian now refuses in its own name. Two decisions were
  taken the same day: the promise of
  `get_mean_field_hamiltonian(V=W.get_dict())` is dropped from the texts,
  and the charge of the exact paired mean field on a coarse triangular
  mesh, which missed its filling by 29% on a gapped state, is repaired by
  a widened compressibility, with a split shell and a convergence test on
  the charge itself left open. The default `delta` of the embedded density
  matrix, which sets an error of about 0.2 `delta`, is measured and left.
  A third decision of that day hands a callable self-energy that does not
  name `delta` the energy $z+i\delta$, so its embedded density matrix is
  exact in both embeddings, and a fourth puts the self-energy at the
  height of the G0 it is added to, in `get_gf`, `get_ldos` and `get_kdos`.

- [`bug_audit_7.md`](bug_audit_7.md) -- a second reading of the 178 commits
  of 4 to 13 November 2026, done by reading the code only: nine potential
  bugs and seventeen optimization opportunities that a refuting reader
  confirmed at medium or high severity, and thirty-one low ones in one line
  each. Among the bugs: an LDOS with an operator that depends on the basis
  inside a degenerate multiplet, a spinon exchange that is not reciprocal in
  the 36-site example, a cotunneling operator off by a factor 2 with `J=`,
  and a nonlinear Drude term that covers only $x$ and $y$ in 3D. Among the
  optimizations: memory that grows with the k-mesh in the spin
  susceptibility and in the grid Kubo conductivity, and a local moment
  susceptibility that diagonalizes $2n_k^{2d}$ times. All of them were
  repaired on 13 and 14 November 2026 except the default SHG source kernel
  on nearly flat bands, and two optimizations in part; the record lists what
  the repairs found, the decisions of 14 November 2026 on what they left
  open (the generic `Vr` and `Jr` raise when they are not reciprocal, the
  Kondo-lattice loop reads its density matrix the right way, a 3D
  embedding has a density matrix, the qtci DOS and LDOS do not depend on
  the zero or the unit of energy), and what is still open.

- [`bug_audit_8.md`](bug_audit_8.md) -- the eighth sweep, 15 November 2026:
  ten areas read without running (the ultracell, the two mean-field engines,
  the classical couplings, the Kondo lattice, KPM and response, the loops
  over a fixed box of cells), 17 repairs committed with a refuting reader on
  each, and 41 more real findings, each with its concrete case: among them a
  supercell matrix with large entries that loses atoms, an energy cut that
  empties one momentum of the mesh, KPM keywords ignored in silence by the
  ultracell engines, and a Kondo total energy that mixes T=0 and T. The
  maintainer decided the open calls the same day, and every one of the 41
  was repaired then, with the optimizations timed; nothing in it is open
  now, except the Kondo density-matrix entries left out by decision.

- [`bug_audit_9.md`](bug_audit_9.md) -- the ninth sweep, 29 November 2026:
  ten areas reviewed by running, 77 findings, each shown by a reproduction
  or a timing: 42 bugs (among them every dI/dV of a 2D junction crashing,
  the embedding dI/dV reusing the Green's function of its first energy,
  pairing builders that ignore their keywords, a shell hopping that misses
  bonds on a sheared cell, `get_sublattice` looping forever on a cell in
  two parts) and 35 optimizations, with the status of each. All of them were
  closed on the same day: every bug fixed, 33 optimizations landed and 2
  dropped below 1.3x. Read its section on the second repair pass for the
  user-visible changes (four are breaking: the frustrated antiferromagnet
  amplitude, the order of `bulkandsurface`, a STOP file raising, the
  `nsuper>1` embedding). A third pass the same day closed what the second
  left open and the defects the sweep saw but did not file (among them
  `Embedding.ldos` running at E=0 when given the old `e=`); its section lists
  the small things still open after it (the corner wrap, the batched BSE
  block at many threads). The default of a 2D embedding at small delta was
  closed after it: adaptive by default, a mesh tied to delta where one is
  used, and a capped mesh on the contour of its density matrix.
  The legacy Hubbard and Coulomb loops, which could not run, were deleted.
  In the evening `Geometry.__radd__`, the absolute cutoff of a MultiHopping
  product and the precision of the thermal step were fixed, and the BSE
  string options were put on one registry each.

- [`bug_audit_10.md`](bug_audit_10.md) -- the tenth sweep, 29 November 2026,
  on the Andreev ratio kappa (`transporttk/kappa.py`, `kappa_jax.py` and their
  callers), every finding run: 10 findings, all fixed the same evening, one
  commit each. The two high ones: `generate_HT` rebuilt a junction from its
  leads only, so the kappa of a junction with a central region, a barrier or
  `extra_delta` was that of the bare contact; and the jax path of
  `get_kappa_ratio` dropped `delta=`, `temp=`, `method=` and `component=`.
  The jax path stays the default where it applies (1.4x on a chain, 1.02x on
  a 2D sample), and `Heterostructure.get_kappa()` takes its default `T` from
  `set_coupling`, both by the maintainer's decision. It lists the
  user-visible changes and what was checked and agreed. The one defect seen
  and left at first, the copy of a 2D junction ignoring `set_coupling`, was
  repaired on 30 November, and the kappa of the superconducting tip in the
  guide was recomputed then and holds.

- [`bug_audit_11.md`](bug_audit_11.md) -- the eleventh sweep, 30 November
  2026, on the areas of item 19 of `open_items.md` that no sweep had read:
  `chitk/simplexchi.py`, `chitk/responsewinding.py`, `keldyshtk/` and the
  first 230 lines of `symmetrytk/pointgroup.py`, every finding run: six
  findings. Fixed, one commit each: the broadening of every Floquet site was
  an empty bath, so a normal Keldysh current changed with nmax and an
  insulator carried a current against the bias (it now has its lesser part;
  the superconducting tip of the guide moves, kappa 1.92 to 1.89 at
  eV=0.1375, figure not recomputed); `chiAB_q` with a q of two components
  crashed on the grid; `integration=` and the spin `channel=` read in one
  case only. The Keldysh current was read one cell inside the left lead,
  so with a superconducting left lead it missed the charge the pairing takes
  there, 4.8% on an S-N chain at Delta=0.05 and 4.2% on an SC-SC chain at
  Delta=0.1; after a Fable review it is read at the biased bond since 1
  December (db135626), and the central blocks of the dense inversion carry
  no broadening (0d065f37). The superconducting tip of the guide was
  recomputed after both: its peak at 2 Delta is 2.14, no longer 1.98, kappa
  1.88 and 0.31, and a loose tolerance now gives the converged values.

- [`overnight_2026_12_01.md`](overnight_2026_12_01.md) -- the night of 30
  November to 1 December 2026 on `open_items.md`, with the decisions taken by
  a Fable agent and a second reading of every physics change: the standalone
  KPM Fermi level, the qtci density matrix under an onsite shift, the magnetic
  constraints on a cell with more than one site and the copy of a 2D junction
  repaired; the 3D embedding contour 2.5 to 13 times faster; the real-space
  Chern marker of a superconductor and three 1D examples checked and found
  right; why the magnetic constraints stay spin-blind.

- [`audit_open_decisions.md`](audit_open_decisions.md) -- everything the second
  sweep did NOT fix, and the calls that were made one way and could reasonably
  be made the other: three findings that are decisions rather than repairs (the
  QGT batching, since decided by returning the non-Abelian tensor in the
  gauge-independent orbital basis, together with the QGT's orbital-position
  gauge, atomic by default since 25 September 2026, what the AAA's `converged` flag
  should mean, since decided as a local relative error with the broadening
  as its floor, and GPU Tier 2, since signed off and landed), three judgement calls (the one
  normalization deliberately left, since divided out, the aliasing sibling
  since resolved by making the public `get_multicell` copy, and the one
  assertion deliberately weakened, since restored by pinning the gauge),
  and where a third sweep should start (the bond pairing prefactor since
  pinned by a stationarity test). Its last section holds two calls raised by
  guiqula on 27 September 2026 and decided the same day: jax's double
  precision is now set once, in `gpu.py`, rather than as an import side
  effect of eleven modules, and the topology and QPI routines take `write=`,
  with a package-wide `filewrite.set_write()` over every routine that has
  the keyword, which since the same day is every routine that computes
  something and writes it (the mean-field `MF.pkl` included); it lists the
  explicit writers the switch leaves alone, and the routines that now
  return what they used to only write.

- [`bse_excitons.md`](bse_excitons.md) -- Bethe-Salpeter/exciton roadmap:
  observables, iterative solvers, and a measured feasibility study of a
  quantics tensor-train route to large k-meshes. Its last section is the
  GPU port of the static polarizability behind the screened interaction,
  and why that kernel masks where the other device kernels gather: it is
  the one path in the package that loses in double precision on a
  consumer card (7-8x in single from 36 orbitals up, 0.1-0.6x in double).
  After it, the review of 30 October 2026: what profiling found (a
  56-wide LOBPCG block, denormal Chebyshev coefficients, the convolution
  apply for long-range tails) and two magnon bugs, a Casida
  metric split in the wrong place and a ferrimagnet polarized down that
  lost its acoustic branch.
- [`gpu_rpa_spin_response.md`](gpu_rpa_spin_response.md) -- the jax port
  of the Lindhard kernel behind the site-basis spin response
  (now reached with `gpu.set_gpu(True)`): what the switch moves to the device and what stays
  host numpy (the RPA dressing), the measured 833x at N=64 on a V100 and
  the crossover near N=7 (21.7x and N~17 on a consumer GTX 1060, whose 21x
  FP64 penalty is why single precision, `chi_prec`, is the GPU default, at
  ~220x), and what is still open: a run at N=100 itself, a
  newer card, re-profiling the deferred host-side items now that the kernel
  is fast. Its section 12 settles the question of whether the pair-basis
  response wanted a port of its own: it did, since the public entry points
  now take that route for any interaction between different sites and the
  device was refused there outright, and the kernel turned out to be the
  same contraction with the site index replaced by the pair index (29x
  double, 206x single at 128 pairs on a GTX 1060, and slower than the CPU at
  32, so the crossover is in the size of the pair basis).
- [`gpu_kpm_mean_field.md`](gpu_kpm_mean_field.md) -- the KPM mean field
  on the device: why it did not use it (a per-pair numba density matrix
  the switch never reached, and a batched jax kernel no faster than numba
  on a consumer card), the prototype that settled the shape (one block
  recursion over every starting column and k-point, the sparse product as
  ELL row gathers), and the port built from it: 5 to 7x per iteration on
  the CPU and 20 to 75x on the card over the old engine, the card faster
  than exact diagonalization from 768 orbitals up, with single precision
  agreeing with double to 1e-8 along a whole SCF. What it leaves open is
  listed at its end.
- [`sparse_kpm_mean_field.md`](sparse_kpm_mean_field.md) -- the plan for a
  KPM mean field whose memory is linear in the number of orbitals, for
  $10^5$ sites with non-collinear magnetism or Nambu: why the recursion
  already scales and the dense or $n^2$ pieces around it do not (with a
  quadratic `bmat` on the Hamiltonian construction path, measured at 10,000
  sites), why the exact route is $N^2$ in time and practical to about $10^4$
  sites, the light-cone truncation that makes it linear in gapped or
  finite-temperature states, and the four decisions taken on 6 October 2026
  (exact first then truncation, the Fermi level from the lagged exact trace,
  numba on the CPU and jax on the card, and the dense engine kept with the
  sparse one as the default for a sparse Hamiltonian), and the five taken
  while the kernel and the truncation were built. All four steps are built:
  the Hamiltonian construction, guesses and constraints are linear in the
  number of sites, measured to $10^5$, and so is the memory of the KPM mean
  field of a sparse Hamiltonian through both entry points, Nambu included,
  with the dense engine's mean field to roundoff; the CPU recursion is a
  numba kernel with moment doubling (doubled on the card too, in double
  precision only, where it pays), the Fermi level comes from the previous
  iteration's trace (with the measured change of path and of converged
  state), the convergence check of a sparse mean field no longer shrinks
  with the size, and `kpm_radius` truncates the recursion of every orbital
  to a ball of that many hops, with the error measured to fall exponentially
  in a gapped state, so that an iteration at $10^5$ sites takes half a
  minute on six desktop cores in 1.2 GB (two minutes in 2.3 GB with Nambu).
  Left open: an a-posteriori estimate of the truncation error and the
  doubling on the card in single precision (the per-site filling with
  `integration="kpm"` was closed on 16 October 2026). Its last section is what else the recursion makes linear in
  the number of sites: the LDOS map of every site (`mode="KPM"` of
  `h.get_ldos()` and `h.get_multildos()`), built and exact on the light
  cone of the expansion, with the error measured below it; the local KPM
  Chern marker (`h.get_kpm_chern_marker()`, 13 November 2026), held to the
  dense marker in the bulk and close to linear in the number of sites up to
  $4\times10^4$; and the two surveyed and not built, the Kubo-Bastin
  conductivity and the Chebyshev time evolution, with what each needs.
- [`magnons_screening.md`](magnons_screening.md) -- why the screened
  interaction must NOT be used in the magnon RPA kernel on its own, with
  the Goldstone/Ward-identity measurements that settle it.
- [`magnons_tdhf.md`](magnons_tdhf.md) -- the three magnon routes (site
  basis, the interaction's pair basis, and time-dependent Hartree-Fock in
  the electron-hole pair basis), what each covers and why, the Goldstone
  and exact-reference measurements validating all three, how the
  transverse rung of an exchange interaction was carried into the two
  pair-basis kernels (checked against a brute-force TDHF reference), why
  any interaction that couples different sites is now summed in the pair
  basis even through the site-basis entry points, how SzSz/SxSx/SySy
  record their channel and why a global spin rotation refuses an
  anisotropic exchange, what was closed on 5 October 2026 (the `Jr`
  onsite term, kept as the same convention as `Vr`, and the local
  `q=None` response of the site basis, now the average of the dressed
  response as in the pair basis), and what is still open (Nambu and the
  local rotations). Two sections of 1 December 2026 record the acoustic
  and the exchange channel of the TDHF magnons and the same `channel=`
  names in the pair basis, measured on the Lieb ferrimagnet, with the
  negative-frequency poles of the pair scan left for the maintainer to
  confirm. A section of 28 November 2026 records that the exact and the
  KPM loops counted a fractional electron number of a finite system
  differently (16 against 16.35 electrons at filling 0.25 of a 66-state
  flake). It was closed on 29 November: both engines now hold the
  fractional charge, and the KPM density matrix takes its occupation
  coefficients in closed form. What is left is the second KPM fixed point.

- [`kpm_excitonic_optics.md`](kpm_excitonic_optics.md) -- the Chebyshev resolvent behind
  `method="kpm"` of the excitonic absorption and second harmonic: why no kernel is needed, the
  equality with the dense route, the BSE block applied as a convolution on the mesh (exact,
  independent of the range of the interaction, taking a screened W), the device path and why it
  needs `Precision.HIGHEST`, the timings of every step on the MoS2 monolayer and a TMD
  tetralayer, the all-band comparison with the velocity gauge, and what is open
  (non-Tamm-Dancoff absorption without a Lanczos metric, the convolution for the eigensolvers,
  the position operator on the device). Also the exciton spectral functions at finite Q built
  on the same engine, the projected density of states and the structure factor, with the
  supercell check that pins the phase of the density vertex.
- [`second_harmonic_generation.md`](second_harmonic_generation.md) -- the second-harmonic
  conductivity and susceptibility: why the velocity gauge with the third-derivative vertex is the
  default and the length gauge only a check, the two-gauge and finite-field measurements that pin
  it, the order-of-magnitude check of monolayer MoS2 against Trolle et al. with the three-band TMD
  model, the excitonic SHG from the Tamm-Dancoff BSE and how it was checked, and what is open
  (fitted interlayer couplings for TMD multilayers, full non-Tamm-Dancoff excitons, the triangle
  and qtci integrations in 3D). The grid SHG is 3D since 7 November 2026, and the sum and
  difference frequencies and the photocurrents moved to `nonlinear_response.md`.

- [`nonlinear_response.md`](nonlinear_response.md) -- the nonlinear electrical response, built on
  7 and 8 November 2026: the general velocity-gauge recursion at any order and any tuple of
  frequencies (CPU and GPU), the second- and third-order dc conductivity of a metal in powers of
  tau with the three quantum-metric conventions and why `shibata` is the default, the Berry
  curvature dipole, the shift and injection currents and why the shift current is the total minus
  eta/delta, the Laurent structure of the dc limit with the measured A_0 that matches no
  convention, the external benchmarks (WannierBerri, the quantized CPGE of a Weyl model), the GPU
  crossover, the debug pass (the finite-frequency prefactor of the nonlinear Drude conductivity
  was wrong and is fixed, the tests that could not fail now can) and the optimization pass (the
  dc loop on one BLAS thread, 2x; the device memory budget; the timings before and after on the
  CPU and the card), and what is open (the BLAS threads of the CPU kernel, the row pool and the
  matmul Drude prototypes, the third-order tau^2 and tau^0 terms, spin photocurrents, pinned
  timings on an idle machine, the user notebook and figure). In the seventh bug audit the sign
  of the unshifted dispersion current became -1/2 qmd_disp, the dc batch follows its memory
  budget down to one k-point, and each dc term and the injection current build only what they
  read (2.3x to 3.4x for the dipole, 2x to 2.7x for the injection current).

- [`qtci_optical_response.md`](qtci_optical_response.md) -- where QTCI helps
  the k-integral of the optical conductivity and where it does not: QTCI of
  sigma itself loses or ties against the uniform mesh, the joint (k, omega)
  interpolation loses, the triangle integration gives about a factor 1000 in
  diagonalizations at delta = 1e-3 t, and QTCI of the smooth transition
  energies and weights adds 2 to 15 on top. The triangle sum is now built
  once for all frequencies, 24 to 50 times faster, and the gain holds in
  supercells up to 32 bands. A band window (`ewindow=`, or `nv`/`nc`) keeps
  only the bands near E_F, with exact Re sigma below the window and a
  Kramers-Kronig bias of Im sigma, measured; it brings a 1084-orbital
  twisted bilayer from 16 GB at nk = 6 to 2.9 GB at nk = 36. The qtci path
  now runs one interpolation of all the fields at once, with 3.4 times fewer
  diagonalizations than one per field on the gapped honeycomb lattice at
  nk = 1024 and the same error; on a disordered supercell both forms
  diagonalize the whole mesh and the plain triangle is faster. In 3D the
  Kubo velocities and the tetrahedra are built: at delta = 1e-2 t on a
  stack of Chern insulators the tetrahedra need about 100 times fewer
  k-points than the grid at the absorption edge (8e-2 at nk = 24 against
  nk = 160), and reach 1e-2 at nk = 64 to 96, out of reach of the grid.
  The source kernel now takes tetrahedra too, at 1e-11 of the peak of each
  one: the vertex form cancels like (|x|/s)^3 in 3D, so the tetrahedra
  where that matters are kept whole and summed per frequency, and those
  far from the frequency window go to energy bins. It is 4 to 14 times
  faster than the direct sum (7 at nk = 64 and 400 frequencies), and 130
  times faster than the grid at the same largest error. The 2D cost of the
  tetrahedron change is measured and given back: the moments of the bins
  stop at the order each simplex needs, and a simplex kept whole goes to
  the moments of its bin at the frequencies far from it (the spinful
  Haldane model at 512^2 back to 2.8 s from 3.7 s, at the same error
  against a longdouble reference). A kept tetrahedron is now split along
  its Newton table, so that only its close edges and faces are evaluated
  per frequency, and every point source is summed with the others of its
  energy bin far from it: the 3D kernel at nk = 24 is 2 times faster at 400
  frequencies and 15% at 40, and the 2D one 1.6 times, at the same
  precision against mpmath and longdouble references. Open: many bands,
  metals, SHG, the build at few frequencies, and qtci in 3D.

- [`tetrahedron_density_matrix.md`](tetrahedron_density_matrix.md) -- the
  triangle and tetrahedron density matrix of the mean field,
  `integration="triangle"`: exact filling, the right magnetic state on coarse
  meshes at low T, about 4 times fewer k-points for the magnetization and
  about 64 for the total energy and the bond densities with the Bloechl
  term. Exact diagonalization wins at T = 1e-2 t on dense meshes, and an
  insulator gains nothing. The qtci mean field is rebuilt on the same
  weights: it now reaches the right state on metals, with 4% of the mesh
  on the square ferromagnet at nk = 256 but nearly the whole mesh on the
  honeycomb one up to nk = 128. qtci runs in 3D too, and reaches the
  tetrahedron state of a cubic Hubbard ferromagnet to 1e-14; at 128^3 it
  diagonalizes 0.3% of the mesh on the cubic band and about 60% on layered
  four-band metals, but it is only 10% faster on the first and 2.2 times
  slower on the second, since the tetrahedron weights on the full mesh
  dominate; the X fields reached the rank cap of 400 there, so the cap is
  800 now. The total energy of a BdG mean field is
  settled: every integration adds mu times the requested charge, as "ed"
  did, which is the grand potential plus a constant, stationary at fixed mu
  (qtci added mu times the paired charge, 1.03e-2 lower on the converged
  mesh); the triangle accepts BdG now. The Fermi level of a BdG mean
  field is now found on the charge of the paired state (one step per
  iteration, converged with the mean field, in Vinteraction and
  VJinteraction), so the paired state holds the filling and the energy is
  <H> (U = -2 at filling 0.3 held 0.606 before; U = -6 at filling 0.1 held
  0.334 instead of 0.2). The BdG triangle is the step of exact
  diagonalization on the same mesh, so its Fermi search counts that step
  now (the old triangle count lost the pairing of U = -1 and made a Nambu
  ferromagnet). A qtci BdG mean field from a random guess stopped at the
  Hermiticity check, from an imaginary onsite diagonal of the size of the
  interpolation error; that diagonal is kept real now, and the loop
  reaches the state of "ed". A gapless BdG state whose pairing has died
  out (a Zeeman field above the gap) now holds the filling exactly: "ed"
  and the triangle fill the shell at zero energy in part inside the
  density matrix, and then give the same state (they differed by 8.1e-7
  in the energy), with the step band energy plus the change the fill
  makes, continuous across the fill; a gapless state with the pairing
  alive is not touched. Open: the target of the finite-T Fermi search,
  rounded to a whole number of states, which an exact one would make the
  fill unneeded at T > 0 for "ed", VJinteraction with the triangle, a slower loop when the pairing
  dies, the shell of a gapless state with the pairing alive, and a gapless
  state whose Fermi level falls between two levels instead of on one. RPA chi(q) is built, see
  `tetrahedron_susceptibility.md`. The anomalous Hall of metals with the
  same occupations is built, see the next entry. The seventh bug audit wrote
  the finite-temperature weights in closed form (16 to 19 times faster at
  32^3), contracts every hopping direction with one product, sizes the
  batches by the matrix and repaired the charge of the BdG shell fill; the
  decisions of 14 November 2026: a simplex with no vertex within 40 T of mu
  takes three nodes of the Gauss rule of -f' instead of 208, exact to
  rounding, 6 to 34 times faster in the Fermi search and 3 to 10 in the
  weights at T = 1e-7; the shell vectors keep no cap, and `get_dm` keeps its
  single product for one direction.

- [`simplex_fermi_search.md`](simplex_fermi_search.md) -- the Fermi search
  of the triangle and tetrahedron integration, `fermi_from_energies`, now a
  safeguarded Newton iteration with the simplex DOS from a kernel that
  returns charge and DOS together. It takes 3 or 4 evaluations in a metal
  instead of about 11, and 1 in an insulator, and agrees with the old
  brentq level to 1e-14 in metals. It is 17 to 29 times faster in 2D at
  nk = 256 and 102 times faster at 32^3 and T = 1e-2 (20.8 s to 0.2 s). The
  triangle mean field of the square lattice goes from 0.22 to 0.07 s per
  iteration at nk = 128. In a gap the level is the middle between the
  vertex energies at every T, because the cut Fermi function makes the
  charge exactly flat there too; at T>0 the old search put it up to 2.4e-3
  off the middle, with no effect on the density matrix. Since the seventh
  bug audit the search and the density matrix of one mean-field iteration
  share their eigenpairs and simplices, so an iteration diagonalizes the mesh
  once.

- [`triangle_anomalous_hall.md`](triangle_anomalous_hall.md) -- the
  Fermi-sea anomalous Hall conductivity of a 2D metal,
  `h.get_anomalous_hall_conductivity()`, the Kubo Berry curvature in the
  atomic gauge integrated with the triangle weights of the density matrix
  (`integration="triangle"`, default) or the uniform mesh (`"grid"`). In a
  gap it is the Chern number and both are the same number. At T = 1e-3 t a
  1e-3 accuracy takes nk = 64 with the triangle against 192 to 256 uniform,
  8 to 12 times less wall time, with 1/nk^2 convergence; the atomic gauge
  matters once C3 is broken. In 3D it is a conductivity per unit length,
  C/c for Chern layers of spacing c, with `direction=` choosing the plane;
  there, in a metal at T = 0, the grid error averages out over kz and the
  grid beats the tetrahedra (1e-4 at nk = 64 against 7e-4), while the
  tetrahedra converge smoothly at second order and extrapolate to 2e-5.
  Open: band crossings and qtci; the README bullet and its notebook are
  written since 15 November 2026.

- [`tetrahedron_susceptibility.md`](tetrahedron_susceptibility.md) -- the
  triangle and tetrahedron bare susceptibility, `integration="triangle"` of
  `chiAB_q` and of everything built on it (`h.get_chi()`, the RPA spin and
  density response, the site-basis magnons). It gives U_c and the static
  chi_0 of metals to 1e-5 with 4 to 256 times fewer k-points than the grid
  at T <= 1e-3, and the dynamic response with an error that does not depend
  on delta (64 times fewer k-points at delta = 1e-3). The dynamic response
  goes through a source kernel (bins of transition energy, summed by their
  moments far from each frequency), 11 to 94 times faster at T = 0 and 15 to
  37 at T = 1e-3 than the first kernel, the same numbers to 1e-13; the T = 0
  cost had grown like nk^4 through a bincount. At delta = 1e-3 it now also
  wins in wall time, 7 times at equal accuracy. At high T, and at delta =
  1e-2 for the dynamic response, the grid converges exponentially and wins.
  An odd nk is needed at a commensurate nesting vector. The delta/100
  pair cutoff of the library grid, which biased it by up to 2e-3 at q = 0,
  is replaced by a bound on what the pair contributes. The pair basis of
  `chitk/pairchi.py` had no degenerate pair term, so at q = 0 a metal lost
  its whole Fermi-surface term there (0.205 on a square metal, which is all
  of its static chi_0 at q = 0); it now uses the site-basis rule, the two routes agree
  to 2e-15, and the Goldstone residual of ferromagnetic and spiral metals
  does not move. At finite T a piece of x where the tiling does not move
  is evaluated once, a one-band region is the simplex minus a corner, and
  delta < T goes through the source kernel too, with a correction for
  each frequency whose resonance crosses a simplex: at T = 1e-3 finite T
  now costs 3.5 to 6 times T = 0 (10 to 16 before), at T = 1e-2 11 to 18
  times (65 to 75 before), delta < T is 97 times faster at nk = 256, the
  same numbers to 3e-13. The larger cost at delta = 1e-2 was the load of
  the machine. The seventh bug audit put the trace before the kernel and took
  the matrix elements from the nonzero rows of the operators, 11 times less
  per q on a 200-band cell. Open: the 12 nodes per moving piece of x, a high-T hybrid and the
  triangle on the pair-basis route.

- [`qtci_shg.md`](qtci_shg.md) -- the triangle and qtci k-integrations of
  the second-harmonic conductivity. Single resonances and same-pair products
  are exact; three-band products go through a prism triangulation averaged
  over the vertex orderings, and all of it is second order in 1/nk. At
  delta = 1e-3 t the triangle needs 64 times fewer diagonalizations than the
  grid. The sum is now built once for all frequencies (15 times faster on
  MoS2), so the triangle beats the grid in wall time on both models, by 5 to
  20 times on MoS2. QTCI saves diagonalizations only for two bands and never
  wall time; it calls the shared per-field helper of `qtcitk/meshfields.py`
  now, and the stacked form of the linear response and the LDOS was not tried
  for it. Open: QTCI for many bands, metals, an exact three-band product,
  and 3D. The seventh bug audit made the Taylor rule of the direct sum per
  frequency again (9e-15 against mpmath, it was 5.5e-4 far from resonance),
  kept the first-order term of the series in both kernels, also for an
  exactly flat band, and built only the derivative vertices the weights read
  (2.3x on the fields for xxx). The source kernel keeps its rule on delta and
  loses up to 5e-9 of the peak at delta = 1e-6 on nearly flat bands; the open
  item is the port of the energy bins and the Newton-table split of
  `kubosimplex.py`.

- [`qtt_matrix_integration.md`](qtt_matrix_integration.md) -- whether the
  quantics library should integrate matrices that are sharp in the zone or in
  energy (the density matrix of a small gap, the Green's function of
  transport), in particular on cells with many sites. Measured with
  `qtt_matrix_integration_probe.py`: a stacked interpolation of the density
  matrix itself, summed on the train, has a rank that grows like Delta^-0.5
  when the gap follows a Fermi surface (the cap of 800 at Delta = 0.01 t). On
  one band and a quantics mesh matched to the gap it needs 8 times more points
  than the uniform mesh at Delta = 0.3 t and 3.4 times fewer at 0.01 t, and a
  nested adaptive quadrature is ahead of it at every gap, by 1.5 to 4. On a
  3x3 cell the uniform mesh, which converges exponentially with nk L Delta of
  11 to 24 t, beats the nested rule by 20 at Delta = 0.1 t and by 3 to 12 at
  0.03 t, and the interpolation by more. A gap at points keeps the rank near
  100 but gains a factor 4 at most at the accuracy of a mean field. Nothing
  was built. Its plan has three stages, each behind a measurement: the probes
  on Nambu supercells and on cells with several sublattices, a nested adaptive
  density matrix only where that map says it pays,
  and the measurement for a quantics operator in real space (the Chebyshev
  recursion on matrix product operators left open in `unfolding.md`). The
  decisions for the maintainer are at its end.

- [`kpm_optical_conductivity.md`](kpm_optical_conductivity.md) -- the
  Chebyshev (KPM) Kubo conductivity of `integration="kpm"` and
  `h.get_dc_conductivity()`: the double-moment formulas, the sign of the
  Kubo-Bastin expression, delta as the line width, and the checks against
  the bands, the f-sum rule and the Chern number up to 10^6 orbitals, with
  where a k-mesh still wins. Since 14 November 2026 also the reactive part
  (a Kramers-Kronig transform, with the Hall plateau at w -> 0 as a second
  route) and the single-shot Kubo-Greenwood sigma_xx. Since 15 November
  2026 also any temperature, below the spacing of the energy nodes
  included. On 28 November 2026 the Kubo-Bastin sigma_xx with the Lorentz
  kernel was repaired (the symmetric part now from the Kubo-Greenwood term),
  and two routes were built on the same engine: the dielectric function
  `h.get_dielectric_function()` (any integration; the interband part of the band modes at w + i delta) and the
  KPM response `h.get_kpm_chi()` of chitk/kpmchi.py, with H(k) and H(k+q).
  Open: the GPU, the SHG, the static dielectric constant from the KPM
  route, the Lorentz kernel of the response near the band edges, and the
  cost of the Kramers-Kronig grid at small delta.

- [`chebyshev_methods.md`](chebyshev_methods.md) -- the Chebyshev methods
  of seven papers, each read from its TeX source (the Kubo-Bastin moments,
  the single-shot Kubo-Greenwood conductivity, the first- and second-order
  optical response, the moments between Bloch states and the disorder
  self-energy, the conductance with absorbing potentials, the
  Fourier-Chebyshev contraction and the orbital magnetization), against what
  pyqula has, 14 November 2026: what is covered, what was built that day (the
  reactive part and the single-shot conductivity, measured in
  `kpm_optical_conductivity.md`, and `h.get_orbital_magnetization()`, with
  its Streda slope against the Chern number and the finding that its
  stochastic trace does not self-average), and what is open (the
  Fourier-Chebyshev contraction, random twists for the
  KPM conductivity, an exact Lorentzian for the KPM DOS, the disorder
  self-energy). It also records a defect found on the way: `h.add_peierls()`
  on a periodic 2D supercell gives a non-Hermitian Bloch Hamiltonian, or the
  wrong flux at the boundary, unless $B(\mathbf a_2)_y\Delta x$ is an
  integer on every crossing bond, a stronger condition than the guide
  states, and it made a sparse Hamiltonian dense. On 28 November 2026 the
  storage was repaired (a sparse Hamiltonian stays sparse, the same matrices
  to the last bit), the guide states the right condition, and the Nambu test
  that ran on a non-periodic flux moved to a ribbon. On 29 November 2026 the
  periodic gauge was built as the opt-in `h.add_periodic_peierls(nphi)` (the
  Landau gauge in cell coordinates plus the magnetic translation on the
  bonds crossing $\mathbf a_2$), held to Hermiticity, the plaquette flux, the
  Landau level counts, the Hofstadter spectrum and the TKNN Chern numbers.
  The same day the maintainer decided that `h.add_peierls()` refuses a
  field whose gauge is not periodic on the lattice, with a `ValueError`;
  `specialhamiltonian.flux2d`, whose $H(k)$ was not Hermitian, now uses
  the periodic gauge.

- [`qtci_dos_green.md`](qtci_dos_green.md) -- the triangle and tetrahedron
  integration of the DOS (`h.get_dos(integration="triangle")`, `"qtci"`)
  needs fewer diagonalizations than the uniform mesh, by a factor of 250 to
  400 on graphene at delta = 1e-3 t, about 40 on a gapped four-band model
  and 16 on its sz-projected DOS, and about 1000 on a 3D cubic band at
  delta = 1e-2 t and an error of 1e-3; it is exact at delta = 0. qtci adds
  6 to 65 on graphene and 1.7 to 9 on the four-band model, the larger
  factors at the smaller errors.
  One interpolation of all the fields at once needs 1.3 to 3.7 times fewer
  diagonalizations than one per field at the same error, and is twice as
  slow on a 32-band supercell, so the qtci LDOS uses it and the qtci DOS
  keeps one per field. On disordered supercells qtci saves nothing in
  either form. In 3D (2^R x 2^R x 2^R, interleaved bits, which need 1.6 to
  3.8 times fewer points than fused ones at the same rank) qtci diagonalizes
  0.19% of the 128^3 mesh on the cubic band and 35 to 42% on layered
  two-band models, but it does not win in wall time: the tetrahedron sum on
  the full mesh dominates both, and qtci is 15% faster on the cubic band
  and 1.5 to 2.2 times slower on the layered ones at 128^3.
  The triangle bulk Green's function loses to
  `bloch_selfenergy(mode="adaptive")` at equal accuracy in 1D and 2D, so it
  is wired in only for 3D crystals, as `bloch_selfenergy(mode="triangle")`.
  Open: the cost per energy at finite delta, band crossings, a tetrahedron
  sum on the tensor train for 3D qtci, the qtci LDOS in 3D. Its section on
  the seventh bug audit (13 and 14 November 2026) records the repairs: the
  LDOS with an operator as the local matrix element in every mode, the
  simplex sum at finite delta in vertex form, the 3D Green's function from
  the eigenvectors instead of the band projectors, the 3D self-energy of a
  whole energy sweep from one diagonalization of the mesh, a batch of
  diagonalizations that shrinks as one over the square of the cell size,
  and the tetrahedra built in place. Since the decisions of 14 November
  2026 the tetrahedra take a complex energy as a real energy with a
  broadening, so a 3D embedding has a density matrix (one diagonalization
  per contour point, 60 to 76 points), `get_dos(mode="Green",
  gmode="triangle")` sweeps from one diagonalization, and the qtci DOS and
  LDOS measure each band from the middle of its own range, so they do not
  depend on the zero or the unit of energy.

- [`nonlinear_spin_transport.md`](nonlinear_spin_transport.md) -- what the
  X-wave nonlinear Drude spin conductivity covers, the measured performance
  and its nb^3 scaling, why the thermal (spin-Nernst) channel is
  deliberately unbuilt (the paper's linear i-wave result does not
  reproduce, with the Brillouin-zone-domain trap that produced a false
  positive), and why a gapped system returns an exact zero at every order.
  Ezawa's second-order charge response is built in `nonlineardc` (see
  `nonlinear_response.md`); this module is 3D since `5b55594`, and its
  component sweep covers $z$ since the seventh bug audit.

- [`notebook_physics_review.md`](notebook_physics_review.md) -- a physics
  review of all 93 executed notebooks against their own figures and printed
  numbers, which added a literature cell citing the matching figure or
  equation to 56 of them, and the fix pass it led to: the library errors it
  found (Kane-Mele couplings missing half the bonds on diamond, a
  non-Hermitian mean field that dropped the non-Hermitian part, the SCF's Vr
  twice the RPA's, half-strength shells in the charge RPA, a non-Hermitian
  Wannier Hamiltonian, a local-probe S-matrix floor, a p-wave spin current
  that was mesh noise, among others) and the notebooks re-run on converged,
  reference-comparable cases. What it leaves open: a few conventions and
  notebook refinements; the p-wave guess, the default mixing (now 0.3), the
  decimation that looped on NaN, the Lorentz kernel's fixed $\lambda$ and
  the Nambu random starts were closed on 16 October 2026, and the RKKY
  temperature (a Matsubara sum at `T=`), the onsite `Vr(r,r)` (a Hubbard U
  in every route) and the degenerate pairs of the Lindhard function (a
  lattice Mermin option, `broadening="mermin"`) on 28 November 2026.

- [`orbital_field_in_a_superconductor.md`](orbital_field_in_a_superconductor.md)
  -- why `add_peierls` refuses a Hamiltonian that already carries pairing
  (the anomalous term has no single Peierls phase; a real orbital field
  means self-consistent vortices), what the supported field-then-Nambu
  workflow is and the test that pins it, and what a vortex implementation
  would actually need.

- [`topological_invariants.md`](topological_invariants.md) -- which
  topological invariants the package computes, the ones it does not, found
  in a survey of arXiv in four families (one dimension and superconductors,
  crystalline and higher-order topology in two dimensions, real space and
  disorder, three dimensions with the non-Hermitian, driven, interacting and
  bosonic cases), each with its reference, its algorithm, the existing piece
  it builds on and a test with its expected value, most of them measured in
  a prototype. It records the three repairs made while the survey ran (the
  time reversal of a BdG Hamiltonian, so class DIII superconductors get
  their $Z_2$; the Chern number from the Wannier-center winding; a $Z_2$
  count that changed with the resolution on supercells), what was ruled
  out and why (the quadrupole operator among them), nine loose ends found
  while prototyping, and the recommended order. The first package, the general
  Wilson loop with the 3D strong and weak $Z_2$ and the Chern vector, is built,
  with the Fu-Kane parities as its oracle, and so are the second, the winding
  number of chiral chains and the $Z_2$ of helical superconducting wires,
  and the third, the spin Chern number that survives Rashba coupling and the
  mirror Chern number, and then the nested Wilson loop with the quadrupole
  moment, benchmarked against an independent GPL implementation. The nine
  loose ends are closed, four repaired, two left by decision, two documented
  and the scattering-matrix one not reproduced. The Bott and spin Bott
  indices of a disordered periodic supercell, the last of the first tier,
  are built too (4 November 2026), with their sign following the order of
  the lattice vectors as `h.get_chern()` does; left open there are the run
  against PyBott, a sparse route for large samples and a gap check on a
  k-mesh of the supercell. The guard on a non-integer result was measured
  and dropped (29 November 2026): the Bott index is always an integer, and
  the smallest singular value of $U$ and $V$ does not tell a right integer
  from a wrong one. The symmetry eigenvalues of the occupied states, with
  the Chern number modulo $n$ and the parity $Z_2$, are built too
  (5 November 2026), and so is the corner charge for $C_2$, $C_4$ and $C_6$,
  checked against flakes, and the $Z_4$ indicator in three dimensions, the
  symmetry branch of the section on higher-order topology. The multipole
  chiral number of a chiral higher-order insulator is built too
  (13 November 2026), on the torus and on the open flake, held to the
  sublattice-resolved zero modes at the corners of a flake; what is left of
  that section is the octupole moment, the $C_3$ corner charge and a
  real-space check of the hinge modes. The section on collective modes
  (13 November 2026) records the Chern number of an exciton, a magnon and
  the spin exciton of a Kondo lattice, built the same day in three routes:
  the eigenvectors of the BSE and of the magnon problem lifted to the orbital
  pair basis (`h.get_magnon_chern()`, `h.get_exciton_chern()`), the null
  vectors of the RPA kernel (`get_moment_magnon_chern()` on the Kondo
  lattice), and the response function wound as a Green's function, a
  module-level check. It records the measurements, the seven design
  decisions taken that evening and what they leave unbuilt: route 2 as a
  `method=` of `get_magnon_chern`, a spinon Chern method, route 3 as a
  method, a comparison of two meshes with no solve, a gap diagnostic between
  the points of the mesh and an external check of the sign. The thermal
  Hall convention it left open is settled and built (28 November 2026): the
  magnon $\kappa_{xy}$ in the $\sigma_3$ metric, for linear spin waves with
  exchange tensors (`SpinModel.get_magnon_thermal_hall`, benchmarked on the
  Kitaev model of arXiv:1802.04283) and for TDHF magnons with the pair at its
  center (`h.get_magnon_thermal_hall`), which approach each other as $1/U^2$;
  the measured point is that the orbitals must sit at their positions (the
  cell convention misses by 6 % on a lattice whose sites have no rotation
  axis), while electron, hole and center differ only at order $(t/U)^3$.
  Left open there: touching bands, single-ion anisotropy, SpinW or Sunny.jl.
  The last section (28 November 2026) records the repair of the
  Green's-function curvature route behind every `mode="Green"` and
  `operator=` Chern number: one function for the five callers, a contour
  that starts from the spectrum instead of a fixed -10 (the model times 6
  gave 0.978), sparse Hamiltonians on a dense copy instead of an error, and
  one inversion per energy instead of four. It also holds the test of
  `chern_density(exact_at=)` against the winding, which agreed to the mesh
  error only once the default `dk` went from `delta/25` to
  `min(delta/250, 1e-4)`, and the repair of the non-Hermitian curvature,
  which assumed a spectrum symmetric under conjugation (1.168 and 0.832
  against 1 with a loss on one sublattice). A second section records what
  was built on the winding the same day, all module-level: the count of
  poles minus zeros in a window as a field of a record, `chunk=` for its
  memory (541 to 425 MB at D=50, no cost in time), the Wang-Zhang
  topological Hamiltonian, and the Green's function of a part of a system,
  checked on a bilayer and on the conduction electrons of a Kondo lattice.
  Left open: the $Z_2$ from the topological Hamiltonian, the count as a
  guard, and a method on `Hamiltonian`.

- [`unfolding.md`](unfolding.md) -- a check of `operator="unfold"` through
  every mode of the routines that take it (bands, kdos, DOS, the Fermi
  surfaces, QPI) against a brute-force oracle, and what came out of it. The
  repairs: the Fermi surface changed scale by $1/\pi$ or $2\pi$ with the
  mode, the KPM kdos was N times smaller than the other modes, and the QPI
  dropped or misread its unfolding arguments. Three pieces built on it: ARPACK
  eigenvectors made orthonormal inside degenerate levels (scipy routes a
  complex Hermitian matrix to the non-Hermitian driver, so every sum over a
  level double counted), an exact KPM route to unfolding from the primitive
  Bloch states as start vectors (the moments between Bloch states of
  arXiv:2110.00574), and a Fermi-surface
  and QPI mesh drawn in the primitive zone and mapped with $M$, for any
  supercell, plus the unfolding of a finite flake onto the lattice it was
  cut from, with an optional envelope (left open: an MPO route for many
  kpoints on $10^7$ sites, as in arXiv:2512.18397). It also records the two spectral functions of a non-Hermitian
  Hamiltonian (right-eigenvector weights, the default, and the biorthogonal
  Green's-function one of Kozii and Fu, now both available and consistent
  across modes), and lists the user-visible changes.

- [`unreferenced_modules.md`](unreferenced_modules.md) -- the dead-module
  cleanup: how "unreferenced" was actually established (an AST walk of every
  import in the repo, since grep both over- and under-reports on module names
  that are ordinary English words), the 15 modules that were removed and why
  each was safe, and the seven that were unused but imported cleanly and
  were kept at first as a public-API decision. Six of them were removed on 28
  November 2026 by the maintainer's decision; `spinwaves`, which has a test
  since 15 November, is not in that removal.

- Computed figures in the user guide -- built on 2026-10-15, in
  `documentation/figures/` (its `README.md` has the conventions). Unlike
  dmrgpy's `compute.py` plus `plot.py` plus `data.npz`, each figure is one
  short script that computes and plots, because the maintainer asked for
  code that is short and easy to read, and every pyqula figure runs in
  seconds to minutes. The images are committed; nothing in CI recomputes
  them, and no test runs the scripts (the static snippet test parses them),
  so a change in the physics shows up only when `run_all.sh` is re-run.

- [`guide_figures_followups.md`](guide_figures_followups.md) -- what running
  every guide snippet for the figures turned up: the library bugs fixed with
  it (the square-lattice M point, the atomic LDOS normalization, the pair
  magnons at Gamma and their infinity crossings, the mean-field convergence
  error, the scipy solvers, the whole-zone Berry curvature window and the
  path method, the kappa sign guard, the temperature at which a mean-field
  Hamiltonian is read, the dk of the Berry density, the q-paths filled
  with nq points, the Keldysh panel confirmation and the quasienergy
  tolerance that follows tol, the slow TDHF mean
  field), the S^zS^z chain that needs a small T, and the broadened Chern
  density, now closed on the real axis with exact_at. The README impurity
  figures were regenerated after the nsuper>1 repair, and the stale YSR
  parity-switching section removed; nothing is open.

- [`spinon_response.md`](spinon_response.md) -- the dynamical spin response
  of the spinon mean field: the bond decoupling, the held ansatz (phases
  or the whole pattern), the Weiss field for a Zeeman field and the
  spin-channel RPA that were built for cells of about 200 sites, checked
  against arXiv:2503.13831 (hopping, static bubble at K and M, both critical
  couplings); what the Hartree-Fock spinon saddle and its pair ladder do
  instead (unstable, measured); the cost at 196 sites; and everything left
  unbuilt with what is known about it: the longitudinal response in a
  field, the constraint projection, Popov-Fedotov (not a free addition),
  the structure factor at a lattice momentum, the Z2 ansatz,
  exact projection on small clusters, variational Monte Carlo, Schwinger
  bosons. Decisions of 14 November 2026: `Vr` and `Jr` raise in every
  builder when they are not reciprocal, a field in any direction takes the
  collinear route of the bubble (27.6 s to 4.3 s at 196 sites), the binned
  local response of `q=None` is left unbuilt with its reason, and the
  36-site example keeps its origin. Open: the default `nk=60` with `q=None`
  in 2D.

- [`kondo_tunneling.md`](kondo_tunneling.md) -- tunneling spectra with a
  Kondo peak for the two pseudofermion mean fields: the second and third
  order of arXiv:1505.04430 on the spinon state, reduced with Wick's
  theorem to the local spectral matrices of the site (our derivation,
  checked against sums over the Fock space, against dmrgpy and against the
  spin 1/2 of the paper), and the cotunneling spectrum of the Kondo lattice
  (arXiv:0910.1138, arXiv:1001.4530); what they give (no zero-bias peak on a
  spinon continuum, a peak on a site with a level at the Fermi energy), the
  cost at 196 sites, and what is left: the spinon Kondo-Heisenberg loop,
  the leading logarithms, the potential term (the README bullet and its
  notebook were added on 28 November 2026).
  Decisions of 14 November 2026: the Kondo-lattice loop reads the density
  matrix the right way, which matters with a complex hopping between the
  moments, and the two k-loops diagonalize one spin block (3.1 s to 0.6 s at
  196 pairs).

- [`kondo_composite_fermion.md`](kondo_composite_fermion.md) -- the two
  comparisons of arXiv:2302.09701 between matrix product states and the
  mean field of the Kondo chain: the matrix spectral function of the
  conduction electron and the composite fermion, and the spin
  susceptibility of the moments with a residual interaction in the RPA.
  The conventions that had to be settled ($J=2J'$, the amplitude of $F$ in
  $f$, the 3/2 rescale of $V$, two places where the printed mean field of
  the paper was not followed), the exact 4-site ring they were checked
  against, the instability of the paper's $U'$ at weak coupling without
  the rescale, the cost at 200 Kondo pairs, and what is left: the matrix
  product side, the three-fermion continuum of $F$ and unfolding (the
  README bullet and its notebook were added on 28 November 2026).

- [`kondo_bonds.md`](kondo_bonds.md) -- interactions between different
  cells, 14 November 2026. First the Kondo lattice: `J` as a function
  `J(rc, rm)` with `rcut`, one hybridization field per bond in
  `h2.kondo_bonds`, the convention of the bond of the cell R (the element
  of `dm[-R]`, as in the Fock term), the convergence check relative to the
  largest field, and how the spectral functions, the cotunneling and the
  moment RPA take it; checked against the onsite model relabeled, a Bloch
  matrix by hand, a doubled cell and a finite cluster, and the half-filled
  chain coupled to its neighbors gives an odd hybridization
  $V(k)\propto\sin k$ and no full gap. Then the electronic side: the
  neighbor shells V1/V2/V3 and J1/J2/J3 were built only two cells away,
  which dropped the third shell of a small cell (the one-site chain, thin
  or skewed cells) in every mean field, RPA, BSE and spinon route, while
  Vr/Jr were right; one shared builder with a range per lattice direction
  repairs all six. The classical spin, Ising and lattice-gas couplings
  given as a function or a `HoppingGenerator` take every pair within
  `rcut=` since 15 November 2026. Open: the composite fermion of a bond,
  the notebook; the electronic hoppings of a function or a generator, which
  drop farther cells too, are in `hopping_range.md`.

- [`inplane_valley.md`](inplane_valley.md) -- the check of `valley_x`,
  `valley_y` and `add_valley_exchange`, and their replacement by a closed
  form, a first-neighbor hopping modulated by a plane wave of wavevector
  $K-K'$. It records the two conventions of the closed form (which $K$,
  and the lattice site the phase is measured from, with the rule for
  equally close sites and the failure that made it tolerant), the three
  defects measured in the construction it replaced (a calibration fixed by
  eigenvector phases, wrong bonds at the edges of a finite system, a
  handedness that followed the atom order), the textures that were
  verified (vacancy vortex, zigzag and armchair edges), and what is open:
  a sublattice-diagonal operator and a texture averaged over the Kekule
  cell.

- [`internal_consistency.md`](internal_consistency.md) -- the survey of 13
  November 2026 of what is still not uniform across the public keywords and
  defaults: the same keyword that gives a different
  number (`T=None` with five meanings, `delta=None`, the four meanings of
  `ewindow`, a `channel` default, `fermi=` against `mu=`), the same choice
  spelled differently (`mode=` against `integration=` and their case, the
  return containers, the anisotropic exchange `J1x` against `Jx1`), the
  spellings for one sweep, and the default temperature, decided on 28
  November 2026 as one default per family (T=delta for the responses with a
  broadening, 0.05 for the Fermi-surface routines, 0 for the Fermi-sea ones,
  `h.temperature` for the density matrix), held in
  `temperaturetk/defaults.py`, with the list of every default that moved,
  the routines left outside the families, and the decision of the same day
  that the spin responses dressed on a mean field read `h.temperature`: the
  pair-basis ladder first, then the site-basis RPA of an onsite U, measured
  T-limited on a square-lattice Hubbard metal (the Goldstone residual stays
  at 5.9e-2 for delta = 1e-3 and 1e-4 at T=delta, and is 3.3 delta at the T
  of the loop), with its price, a 1/T term in the longitudinal response of a
  metal at q=0 and at the q joining two degenerate k-points at the Fermi
  level, at every frequency, and the open finding that TDHF with `metal=True` has the
  same 1.8e-2 gap on that state. Two lines of `CLAUDE.md` that said the
  mutators return what they modify, which they do not, were corrected on 28
  November 2026. It also records two bugs of
  the KPM density of states found on the way: a value that depended on how
  many energies were asked, repaired, and an `npol=` that crashed, which
  is not an input any more (the number of polynomials follows from `scale`
  and `delta`). The handedness of the built-in lattices was measured on 29
  November 2026: every default 2D factory is right-handed, `diamond_lattice`
  and `pyrochlore_lattice` are left-handed in 3D, and
  `supercell.target_angle_volume` returns left-handed cells
  (`honeycomb_lattice(n)` for n=4, 7, 9, 13, `get_supercell(np.sqrt(7))`,
  every twisted bilayer), where `get_chern` and the Bott index have the
  opposite sign of the Cartesian Hall conductivity (Haldane: -1 against +1).
  Open: whether that routine should return a right-handed pair; the 3D sign
  was not compared. The factories that raised were repaired the same day:
  `sierpinski()`, `triangular_lattice_pentapartite()` (now a rhombic cell of
  five sites), `twisted_trilayer()`, `generalized_twisted_multilayer()`, the
  hexagonal supercells `honeycomb_lattice(n)` and its two siblings (a clear
  error when n is not $i^2+ij+j^2$, a wider search beyond n=25), and
  `h.get_supercell(np.sqrt(7))` on a Hamiltonian, in the frame of h. Left
  open: `g.get_supercell(np.sqrt(n))` keeps the default search window, and a
  whole-number float factor such as `np.sqrt(49)` raises a `TypeError`.

- [`internal_consistency.md`](internal_consistency.md), its last section --
  the decision of 28 November 2026 on the spellings: one helper,
  `keywords.py`, reads the formalism names (`mode=`, `integration=`,
  `backend=`, `kernel=`) in any case and keeps every renamed keyword as a
  deprecated alias. The canonical names are `constraints=`, `J1x=`, `fermi=`
  (not `mu=`), `maxiter=`, `tol=` (the mean-field `maxerror=`), `verbose=`
  (for `info=`, `silent=`, `verbosity=`), `mode="KPM"` (for `use_kpm=True`)
  and `ntries=` (for `nrand=`). It lists what was skipped (`tolerance=`,
  `nsuper=`/`nrep=`/`n=`, `e=`/`energy=`, the return containers) and why, and
  leaves open whether and when the aliases are removed.

- [`ultra_long_range.md`](ultra_long_range.md) -- the plan of 14 November
  2026 for the ultra long-range method of arXiv:2008.12573, the ultracell,
  in a tight-binding basis, and what its stage 1 built the same day
  (`h.get_ultracell()`, non-interacting, 17 tests) and its stage 2, the
  mean field through `scftk` (6 tests). It records that with every
  band kept the method is the modulated supercell in the eigenbasis of the
  clean one (1e-14 in a prototype, odd and even ultracells), that it buys
  speed only for unit cells with many orbitals (a factor 8 in dimension on
  a 16-orbital moiré cell, none on honeycomb), that a cut by band count
  fails when bands overlap in energy, the four stages, the tests, and five
  decisions: the first taken by the maintainer (a supercell to project in
  stage 1, harmonics of functions in stage 3), three more taken as the
  recommended defaults in stage 1 (`emax=`, per unit cell,
  `get_ultracell`), and the basis of the mean field, rebuilt from its
  lattice-periodic part, decided on the measurement of stage 2. Since 15
  November 2026 a spinful ultracell runs on the sparse engine of
  `VJinteraction`, with the exchange `J1` to `Jr` and no dense supercell in
  the loop, one diagonalization per kpoint and iteration (a 2304-orbital
  call from 30 s to 15 s), and a spinless one on the sparse loop of
  `densitydensity_kpm`. The same day the maintainer's picks were built:
  `window=(emin,emax)` with frozen states, a Nambu mean field with the cut
  |E| <= emax, and the named constraint `no_net_moment`; then a
  Hellmann-Feynman test, the shell fill of a gapless paired state, and two
  examples with a table in `emax`. Stage 3 was built on 28 November 2026:
  `h.get_ultracell(size,onsite=,exchange=)` keeps only the harmonics of an
  onsite potential and an exchange field and never builds the supercell
  (equal to the projection to 4e-15), `u.get_kdos_bands(mode="KPM")` from
  the factored moments of the KPM unfolding, and `u.get_ldos(num_bands=)`
  from ARPACK (23 tests). Measured on the 16-orbital moire cell: 170 times
  faster than the projection for the spectral function at 45x45 cells, and
  524176 orbitals in 3 s per momentum; an ARPACK LDOS misses the Lorentzian
  tails of the states left out, about 2 delta/(pi D). The same day the
  maintainer confirmed decision 3, the spectral function per unit cell.
  Open: the four cuts at which the shell does not hold the charge and two
  cycles of the shell, a cut that exaggerates the modulation of a pairing,
  the mean field and the hopping or pairing modulations of the harmonic
  route, a KPM LDOS, and stage 4.

- [`hopping_range.md`](hopping_range.md) -- a hopping given to
  `g.get_hamiltonian(tij=...)` as a function or a `HoppingGenerator`, in 1D
  or 2D at the default `is_multicell=False`, visits only the 9 nearest cells
  and drops a farther hopping silently: measured on 15 November 2026 on the
  triangular lattice, where 4 of the 6 second-neighbor bonds are lost (the
  lowest band at a generic k is -0.667 instead of -1.146), and on the
  one-site chain, with the ranked list of builders a read-only audit found
  and the three ways to repair it. Repaired the same morning with the
  option the maintainer picked: a function or a generator in 1D and 2D is
  built as multicell, on every cell within 5.0.

- [`method_combinations.md`](method_combinations.md) -- the plan of 28
  November 2026 for three pairings of existing pieces that could reach a new
  regime, nothing built and nothing measured: an AAA rational fit on a
  Chebyshev resolvent at a wide broadening (in-gap states on $10^5$ to
  $10^6$ sites, the cheapest to decide), time-dependent Hartree-Fock applied
  as an operator on the truncated density matrix of the sparse KPM mean
  field (collective modes of large non-periodic itinerant states, a new
  engine), and the Kondo and spinon mean fields on the sparse KPM engine (a
  port). Each has what exists, the likely killer, the deciding measurement
  and a novelty label from eight web searches; the last section lists the
  pairings left out and why. The second one is built as the internal engine
  `bsetk/realspace.py` and measured. Below the particle-hole gap the spin
  response converges with the radius at about the error of the truncated
  density matrix: on chains from 2 to 4 hops, on the honeycomb lattice from
  7. Inside the continuum the error is set by the broadening. The
  particle-hole projection is needed and still leaves small complex
  frequencies in 2D. Formed with explicit sparse products it cost 20 to 30
  times the bare operator; a numba kernel that sums only the pattern
  entries of P X P gives the same operator at 2 to 7 times less (3 to 12
  times the bare one), while the cheaper approximations tried (one
  projection per application, P X cut to the pattern) raise the imaginary
  parts and were not kept. The Goldstone
  residual turned out not to decide anything: without the projection it
  vanishes whenever a translation and an inversion of the state cancel the
  edge of the ball, which is derived there. On the non-collinear
  120-degree state of the triangular lattice the engine matches the pair
  basis, and truncated it behaves like the honeycomb Neel state. The
  charge response matches an independent Casida matrix and converges with
  the radius, but near the gap edge at small q only to 30 to 50 times the
  error of the density matrix. It has no Hamiltonian method and no user
  documentation. A finite temperature was added on 29 November
  (`T=`, with `project=False` only, since the projection needs an
  idempotent density matrix). It agrees with the thermal pair-basis ladder
  to 1e-8 once the weight that ladder gives degenerate pairs is switched off
  (with it, 5e-2 at T=0.1 on a spiral), and to 1e-9 as it is on a collinear
  ferromagnet. In a metal the truncated response converges with a rate
  close to $\pi T/v_F$ plus a part set by the broadening. The projection
  fails in a metal, and a ferromagnet keeps complex frequencies of the order
  of the broadening without it.

- [`user_guide_pedagogy.md`](user_guide_pedagogy.md) -- the plan of 29
  November 2026 to give the website more pedagogical value, nothing built:
  17 sketches (a lattice with its unit cell, the Brillouin zone and the
  k-path, a junction with its leads, the self-consistent loop) drawn through
  the existing `style.save()` PNG pipeline, with the cost of SVG in the PDF
  build; four titled boxes (In short, Convention, Pitfall, Try it) and what
  `build_guide_pdf.py` must change for them; a regrouping of the nav into
  ten tabs with a path for a newcomer, by nav moves, two section moves and
  three splits; nine missing topics ranked, first a page on geometries and
  one on spin-orbit terms; and the order of work in twelve steps. Four
  decisions are left to the maintainer.

- [`krylov_eigensolver.md`](krylov_eigensolver.md) -- the reflection and
  plan of 29 November 2026 on writing our own Krylov eigensolver instead of
  calling ARPACK. Stages 0 to 2 are built. Stage 2 is `solver="block"`, a
  thick-restart block Lanczos in numpy, opt-in: 0 wrong sets in 400 runs,
  at 0.96 to 1.02 times the time of ARPACK with the check (N=45000 in 2D,
  N=10648 in 3D). Stage 1 is `algebra.partial_eigh`, at `tol=0` with
  `ncv=4k`, with a completeness check on by default (0 wrong sets in 400
  runs; the check flagged 360 of 360 wrong sets and none of 239 right ones, at
  32 to 49 solves); a partial diagonalization now takes about twice as long. It found a live wrong number: a partial
  diagonalization misses copies of a degenerate level (40 of 40 start
  vectors at `tol=1e-5`; `get_bands(num_bands=)` up to 1.0 t off on
  symmetric supercells). ARPACK at `tol=0` with `ncv=4k` was right in every
  case, up to N=3600, so stage 1 is one entry point, those settings and a
  deflated check, with no new solver; the check flagged 76 of 76 wrong
  results and no right one, and doubles the solves. Stage 2 is a Hermitian block thick-restart Lanczos
  with locking and a probe, opt-in: a 70-line prototype was right wherever
  ARPACK failed, at 0.8 to 2.3 times the solves and 1.5 to 3.5 times the
  wall time. In 3D the LU is 75% of the time, so speed does not come from the
  Krylov loop; a Chebyshev filter with no factorization is a later,
  conditional stage. A warm start along a k-path gave nothing. It has the
  classification of the ARPACK call sites and the arXiv references. The six
  decisions are settled (30 November 2026): ARPACK with the check stays the
  default, the block solver opt-in, stage 4 unbuilt. A later test found that
  a shift on a level up to rounding (1e-15 off) broke ARPACK in 152 of 324
  runs. The shift is now always moved by 1e-12 of |m|, and all 324 pass.
  The block solver still raises in 33 of them, a known limit. The occupied states of the topology code
  and the non-Hermitian `eigs` sites have the same wrong number. Stage 4 was
  then asked for and is built, opt-in: `solver="chebyshev"`, a Chebyshev
  filter diagonalization with no factorization, with a jax kernel that
  routes on `pyqula.gpu`. It gives exact levels on every case tested. On the
  3D lattice ARPACK with the check is 2 to 10 times faster for 20 states,
  and the filter is 1.2 to 1.9 times faster for 200. On a consumer card it
  runs at the speed of 12 CPU threads in double precision. Seven defects
  found by failure, the measurements, and what is not measured (the 1e5
  case of memory, a data-centre card) are in its "Built: stage 4".

- [`mean_field_survey.md`](mean_field_survey.md) -- a survey of the mean
  field on 30 November 2026, and its repairs. It gathers what the audits
  leave open for the mean field and adds what no record had: the convergence
  check of a dense mean field averaged over all $N^2$ entries, so at the
  default `tol` a 324-site spinful Hubbard island stopped with local moments
  off by 1e-2 and reported convergence (`mean_field_tolerance_probe.py`).
  The check is now per site, 4.8e-5 on the same island at 2 to 5 times the
  iterations. No loop reads `MF.pkl` unless asked, and the SCF code
  with no caller (`scfclass`, `updatescf.py`, `mixing.py` and four helpers
  of `meanfield.py`) is deleted. The stricter check showed four tests that
  passed only by an early stop of the loop. Left open: the KPM loop checks its
  field and the filling error of its Fermi level against one `tol`.

Related, living elsewhere for historical reasons:
`documentation/gpu_porting_plan.md` (jax/GPU roadmap).
