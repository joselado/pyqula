# The night of 30 November to 1 December 2026

Work on `future_development/open_items.md` while the maintainer was away, on the branch
`overnight-2026-11-30`. Every run went to the GPU workstation, at four threads, under the
load of other jobs, so only ratios of times are meaningful. The design decisions were taken
by a Fable agent, as the maintainer asked, and the physics changes had a second reading by
a Fable agent that was given the diff and not the conclusion (the last three builds, the
Keldysh read, the contour ends and the paired charge, were read at the end of the night:
the first two are right, the third is right as written and incomplete, see below). Each item below says what was
measured, what changed and where the details are.

## Wrong numbers that were repaired

- **The standalone KPM Fermi level** (`get_fermi4filling_kpm`, item 4 of `open_items.md`).
  It read the filling on the expansion of H, while a density matrix at that level is the one
  of H - mu, whose expansion has its own scale. On the 66-site flake the charge of that
  density matrix was 0.2 to 0.5 electrons off, also away from a degenerate shell. The level
  is now refined on the expansion of the shifted H, to 1e-9 per state, in three to five more
  traces. The second reading found that the refinement walked the level away at a filling of
  0 or 1 (to -+1586 on a chain), ran out of steps in single precision, and refined a Nambu
  level on a matrix the density matrix does not use. The level now stays in the window of
  the first expansion, the loop stops when a step reduces the error by less than 10, and a
  Nambu level is not refined. `sparse_kpm_mean_field.md` has the numbers.
- **The qtci mean-field density matrix under a constant onsite shift** (item 3). It
  interpolated the raw band energies, and a shift of 100 took its error against the
  triangle from 1e-8 to 2.3e-7 on a square metal and from 5.5e-9 to 1.0e-6 on a honeycomb
  one. The energies are now centred per band and scaled as one family, as in the qtci DOS,
  and the error stays at or below 1.5e-8 for every shift. When every band is flat the
  centred energies were then rounding noise, interpolated at rank 20 to 47; a flat band is
  now set to its middle, as `qtci_fields` already did. `qtci_dos_green.md`.
- **The magnetic mean-field constraints on a cell with more than one site.** `no_magnetism`,
  `no_inplane_magnetism` and `no_offplane_magnetism` rewrote only the spin block of an
  orbital with itself, so the spin-dependent Fock term of an intersite interaction on the
  A-B bond of honeycomb stayed (1.2e-2 against 0.14 onsite, for V1=1 on a ferromagnet), and
  with V1 alone the constraint did nothing. Every spin block is now projected, through
  conjugation by the Pauli matrices.
- **The Keldysh current with a superconducting left lead** (`bug_audit_11.md`, findings 6
  and 7). The current was read at the left lead self-energy, one cell before the weak link
  plus one per central cell, and with a fixed pairing the charge is not conserved on a
  superconducting cell: an S-N chain was 9.5% below the Andreev conductance at Delta=0.1,
  and an S-S chain 4.2% low, with a current that changed with the number of identical
  central cells. It is now read at the biased bond, through an identity measured to 3e-15,
  and N-S and S-N agree to 1e-10. The broadening bath of the Floquet sites got its lesser
  part (it was an empty bath, so a normal current changed with nmax), on the two lead cells
  only: on the central blocks it was a third terminal, with an error growing as delta over
  the coupling. The superconducting tip of the transport page was recomputed: the
  conductance peak goes from 1.98 to 2.14 and kappa at 2Delta from 0.34 to 0.31.
- **The embedded density matrix** (item 18). The contour ran at a height delta above the
  real axis and missed its two vertical ends, so the occupations had a Lorentzian tail and
  the error was about 0.2 delta, 2e-3 at the default delta=1e-2. The two ends are added, and
  the error is 2.5e-6 to 5.4e-6 on four systems. delta is now the height of the contour, a
  regulator, and no longer a broadening of the levels.
- **Single precision on the card** (item 18). The products of the screening, the density
  matrix, the spin response and the Bloch sum ran in TF32, the default of jax on an Ampere
  card, and broke the documented accuracy of single precision (1e-4 instead of 1e-7). They
  now ask for the highest precision, which costs 12% to 29% on the single-precision
  polarizability. 12 of the 15 failing GPU tests of the spin response pass on the card now.
- **Smaller repairs of the sweep and the checks**: `chiAB_q` with a q of two components,
  `channel=` and `integration=` read in one case only, the velocity of a Nambu Hamiltonian
  in 2D and 3D refused in its own name, and the LOBPCG chunk of the iterative BSE solver,
  which stalled near a degenerate cluster at nk=1024.
- **The copy of a 2D junction** (`bug_audit_10.md`, finding 1). The k-slices were built by
  a closure over the junction it was built for, so a copy read the coupling of the original.
  `Heterostructure.generate(k)` is now a method that builds the slice from the junction
  itself, and the workaround in the kappa routine is gone. A second reading found that the
  normal branch of kappa kept pairing given in a coupling matrix, and that the extra
  broadenings and the model self-energy of a 2D junction never reached its slices (also
  before); both are repaired.

## What a user sees change

Each of these moves numbers or behaviour, with the commit to drop it by.

- The Keldysh current is read at the biased bond (db135626), and the central blocks of the
  dense Floquet inversion carry no broadening (0d065f37): every current with a
  superconducting left lead or tip grows by about Delta/t per superconducting cell (S-S
  chain +4.2%, S-N +10.5% at Delta=0.1), central-region currents move by up to 2 delta over
  the coupling. A central state coupled to nothing is now singular when a quasienergy lands
  on its level.
- The Floquet sites have the lesser part of their broadening (647a7d28): shifts of 1e-4 to
  4e-4 at the default delta, and a normal current no longer depends on nmax.
- The embedded density matrix closes its contour (43f4b217): delta is now its height, a
  regulator, and every embedded density matrix and embedded mean field moves by up to
  0.2 delta, 2e-3 at the default, toward the right value.
- The paired mean field at a filling holds its charge on a coarse mesh (facc6589): 0.4 where
  it held 0.516 on a triangular case, and the s-wave gap of
  `examples/2d/kpm_scf_benchmark_SC` goes from 0.130042 to 0.130019. The warning text
  changed.
- `no_magnetism`, `no_inplane_magnetism` and `no_offplane_magnetism` remove the spin part of
  every block of the mean field, bonds between different sites included (8f2ba936).
- `get_fermi4filling_kpm` returns the level at which the expansion of the shifted H holds
  the filling (f2825722, fd1e8a2b): up to 0.5 electrons of difference in the density
  matrix, two to four more traces per search.
- The qtci mean-field density matrix centres its band energies (1948f978, fd1e8a2b).
- The k-slices of a 2D junction are built from the junction object (c6311cb2, 142dc125):
  `set_coupling`, the extra broadenings and the model self-energy reach them, and so does
  an edit of `ht.Hl`, `ht.Hr` or `ht.central_hamiltonians` after `build`. A 1D junction
  refuses `generate` with a `ValueError`.
- Single precision on the card asks for `Precision.HIGHEST` in the screening, the density
  matrix, the spin response and the Bloch sum (500ada97, 2a12d25b, 718a901d): the documented
  accuracy of single precision is back, at 12% to 29% more time for the single-precision
  polarizability.
- The 2D and 3D velocity of a Nambu Hamiltonian is refused in its own name (553d9bf7), the
  LOBPCG chunk of the iterative BSE solver doubles at each restart (a6d79908), `chiAB_q`
  reads q as a vector of three components (71a0dcc6), and `channel=` and `integration=` of
  the spin response are read in any case (b175a580, ee9fd8d6).
- The contour of a 3D embedding agrees with the old one to 1e-14 instead of bit for bit
  (a9ef8020).

## Performance

- **The density-matrix contour of a 3D embedding** (item 6). Each contour point diagonalized
  the whole mesh again, and the lower half of the contour repeated the upper one. The mesh
  of the tetrahedra is now kept for the contour, and the Green's function of each point is
  one matrix product per energy. On a 32-orbital cell at nk=12 the contour went from 131 s
  to 10 s, with the same density matrix to 4e-16; on a 4-orbital cell at nk=40 from 60 s to
  about 19 s. A shortcut that leaves the tetrahedra for the plain mesh mean far from the
  real axis was measured and declined: it changes the density matrix by the size of the
  tetrahedron error, 1e-4 to 1e-3, and a contour that mixes two integrands loses the
  cancellation around it. `qtci_dos_green.md`, `bug_audit_7.md`.
- **The Green's function cache of `LocalProbe`** (item 11) is bounded at 2 GB of arrays.

## Checked and found right

- **The real-space Chern marker of a Chern superconductor** (item 1): 0.247 against -2 and
  3.74 against 4 are the finite size of small islands with small gaps (0.034 for the first
  model on honeycomb). An independent marker in plain numpy agrees to 1e-12, and the Nambu
  marker of a normal state is exactly twice the normal one. `bug_audit_6.md`.
- **The examples `examples/1d/current_haldane`, `current_antihaldane` and
  `ribbon_velocity`** (item 18). They print no numbers, so they were checked against
  invariants. The Haldane edge currents are opposite at the two edges and the antichiral
  ones equal, exactly even across the ribbon (1e-16); the Haldane ones are odd only to 5%,
  which is the noise of the random k-points of `integration="grid"`. The velocity operator
  of the Kane-Mele ribbon equals dE/dk on every Kramers pair, with the ratio
  sqrt(3)/(2 pi) = 0.2757 constant to 1e-6, so the velocity is Cartesian.

## Decided

- **The default nk=60 of `get_moment_spinchi`** stays: it is the default of the whole
  spin-response family, a smaller one would still cost minutes in 2D and a day in 3D, and
  the repair is the binned local response. `spinon_response.md`.
- **What the magnetic constraints remove on a bond.** The constraints remove every spin part
  of the mean field, the Fock renormalization of a spin-orbit hopping included. Keeping the
  part that is even under time reversal, Im(b_i) of each spin component b_i (x) sigma_i, was
  built and tried. On honeycomb with real hoppings, V1=3, filling 0.3, nk=12 and a
  ferromagnetic guess, the run under that `no_magnetism` grew an imaginary spin-dependent
  bond term of 1e-2 from nothing and ended with a moment of 2.78e-3 on both sites, which is
  0.8/288, the fraction 0.8 of one level at the Fermi energy over the 288 sites. The split
  is not a symmetry projection: it keeps the imaginary part of the charge component, which
  is odd under time reversal, and a common phase of a bond turns a magnetic term into a part
  the split keeps. The spin-blind constraint ends at a moment below 1e-6. Open, not built: a
  full time-reversal projection, which also removes Im(b_0), under a name of its own.
- **The Floquet broadening and the read of the Keldysh current** (`bug_audit_11.md`): the
  bath on the lead cells kept, the bath on the central blocks removed, the current read at
  the biased bond (option a of three). Reading at the normal lead when there is one would
  be a conditional gate and leaves S-S and the tip 4% to 7% low.
- **`get_mean_field_hamiltonian(V=W.get_dict())`**, promised in three docstrings and the
  exciton page and taken by no mean-field route: the promise is dropped, since a
  screened-exchange mean field needs a bare Hartree and a screened Fock term in one loop.
- **The default delta=1e-2 of the embedded density matrix** stays, with the two ends of the
  contour added.

## The whole suite

At 66e059f4 (before the Keldysh read, the checks of item 18 and the contour ends), on the
workstation at four threads: 5364 passed, 7 failed, 14 skipped, in 48 minutes. The seven
fail in the same way on f13cebd4, where the night started: a quantics BSE test that needs
dmrgpy, which is not installed there, the magnon poles test, three metallic cases of
`test_pairchi_gpu` (also on the CPU backend of jax, 3e-9 to 3e-8 against a bound of
1e-10), `spinchi_rotation[True]`, and the GPU switch of the classical spin minimizers.
At d1f1bcd4, with every repair of the night: 5390 passed, the same 7 failed, 14 skipped, in
52 minutes. The suite now collects 5414 tests. Six of the seven were then traced and
repaired in the tests, with nothing in `src/` changed: the magnon poles test,
`spinchi_rotation[True]` and the three `test_pairchi_gpu` cases, all three put on a level
partly filled at T=1e-7 by the fractional charge of the mean field (see the open items),
and the GPU switch test, whose fresh interpreter dropped the PYTHONPATH that holds the
dependencies on the workstation. After that, `tests/chi`, `tests/magnon` and
`tests/classicalspin` pass in full, on the CPU and on the card. The one failure left there
is the quantics BSE test, which needs dmrgpy. The whole suite at eb970792: 5396 passed,
that one failed, 14 skipped, in 46 minutes. The suite runs on the CPU backend of jax;
on the card, the tests named after the GPU or jax give 284 passed and 1 failed, the
single-precision case of `test_excitonic_optics_gpu`, which fails in the same way where
the night started and was not investigated. Traced after the night: three products of
`bsetk/chebyshevjax.resolvent_braket` ran in TF32, and with `Precision.HIGHEST` the case
passes; `kpm_excitonic_optics.md` has the numbers.

## Open after the night

- **The paired charge on a coarse mesh is repaired only at a low temperature of the Fermi
  search** (facc6589, found by the last second reading). The widened window stops when the
  difference of the two Fermi levels passes 1e-6, an absolute threshold, while on a level
  that holds the window the search at temperature T returns about 1.5 T. On the triangular
  case at nk=8 the compressibility is 0.956 at T=0 and 1e-7, and 2.4e5, 1.3e5, 1.3e4, 132
  and 13 at T=4e-7, 1e-6, 1e-5, 1e-3, 1e-2. With T=1e-6 passed to the loop the charge is
  again 0.5156 for 0.4 (with the new warning, "still moving"), at 1e-4 and 1e-3 the loop
  does not converge in 1000 iterations, and at 1e-2 it holds 0.400014. Not a regression:
  above T of about 3e-7 the old and the new code take the same path. The default T=1e-7
  passes with a margin below 4, and the ultracell searches at T=delta, so there the window
  only acts below about 5e-7. A threshold that scales with T, or a compressibility from
  the levels at T=0, would close it; not decided.
- The ends of the contour of the embedded density matrix leave an error of order delta^2
  with a self-energy (3e-5 at delta=1e-2), and the oracle of the self-energy test now adds
  the same end term, so no test checks the end term on that path.
- `keldyshtk/boundary.py`, quarantined, still reads the current at the lead.

- A full time-reversal projection of the mean field under a name of its own.
- The spin sign of `pointgroup.spin_matrix` for an angle above pi, D(C3 C3) = -D(C3)^2,
  gives no wrong output. On spinful C3 lattices with SOC, `symmetry_eigenvalues` of the
  rotation by 2 pi/3 matches the explicit SU(2) rotation at Gamma, K and K'. The matrix of
  the rotation by 4 pi/3 gets the eigenvalues of the rotation by -2 pi/3, the other lift
  of the same matrix, and at exactly pi the sign follows the roundoff of the matrix (C4^-2
  swaps the C2 labels +i and -i). Every routine of the library builds rotations of angle
  2 pi/n, the mirror gets the -i sz its test asserts, and `close_group` closes, so only
  the docstrings changed; the numbers are in
  `bug_audit_11.md`. Open: whether to make the sign at exactly pi deterministic.
- A central state coupled to nothing is singular in the dense Floquet inversion when a
  quasienergy lands on its level, now that the central blocks carry no broadening.
- **The magnon poles test and `spinchi_rotation[True]` were not the environment.** On the
  workstation both pass at the parent of 17743041 and fail at 17743041, and they fail for
  every one of 8 seeds. That commit holds a fractional charge in the normal-state mean
  field. The 6-site island of both tests, at filling 0.3, so holds 3.6 electrons and not 4:
  a doublet at the Fermi level filled to 0.8, where the loop gave before an insulator with a
  gap of 1.0 and a field of 3.06. Since 7dc3035d the dressed site-basis RPA takes the loop
  temperature T=1e-7, so both tests now look at a partly filled level at T=1e-7.
  - The magnon test compared `get_magnon_bands`, at T=1e-7, with `rpa_kernel_poles_ops`
    called without T, which means T=delta=0.02. These are different responses, with 10 and
    4 poles, as `bug_audit_11.md` guessed without checking ("Seen and left"). With
    `T=h.temperature` in the direct call the poles and the gammas agree
    exactly, a difference of 0 for 8 seeds. The test now passes it and keeps filling 0.3,
    so it also checks that `get_magnon_bands` dresses at the loop temperature.
  - The rotation test sums the change of Tr Im chi_RPA over 21 frequencies, against 1e-6.
    At 3.6 electrons the rotation gives 4.5e-6 to 2.2e-5. Rotating and rotating back, a
    state that differs from h by 2e-16, gives 1.2e-6 to 1.3e-5, and a shift of h by 1e-15
    times the identity gives 5.4e-6, so this is the rounding of H over T in the occupation
    of the level, and not a broken symmetry. It
    scales as 1/T: 1.4e-7, 1.4e-8 and 1.1e-10 at T=1e-5, 1e-4 and 1e-2. It comes from the
    occupations of the kernels of `chitk/chiAB.py` at beta=1e7, where `lindhard_pair` gives
    the doublet the weight fp=-beta*oa*(1-oa), a Curie term, and the bare trace at T=1e-7
    reaches 6.3e4. The uniform shift moves the whole doublet against the Fermi level and
    leaves its splitting alone, so the multiplet average of the mean-field loop
    (`group_degenerate_levels`) would not remove it. The test now
    uses filling 1/3, 4 electrons, the state it was written on, where the rotation changes
    the trace by 2.5e-12 to 1.1e-11 and the field is the 3.06 of before. With both
    changes, `tests/chi` and `tests/magnon` give 572 passed and the three
    `test_pairchi_gpu` cases of the next item failed.
  - Decided by a Fable agent: the dressed spin response of a partly filled level keeps the
    loop temperature, and nothing in `src/` changes. T=delta is wrong on this island: the
    bubble then holds 3.00 electrons and not 3.6, and the smallest |eigenvalue| of
    1 - U chi0 at q=0 and w=0 goes from 0.0273 to 0.125. At the loop temperature it is
    0.0273 for every loop from T=1e-7 to 1e-2. Only the bare response grows as 1/T, to a
    summed |Tr Im chi| of 3.8e5 at T=1e-7. The dressed one stays finite, 107.3206,
    107.3247, 107.366 and 107.779 for loops at T=1e-7, 1e-6, 1e-5 and 1e-4. The 1/T is
    in the occupation 0.8, which H stores as an energy offset of T ln 4 from the Fermi
    level. A rounding of 1e-16 in H moves it by about 1e-9 at T=1e-7 (0.8e-9 to 1.7e-9
    measured between h and its rotated copies), and the dressed trace follows it. The
    rotation moves the dressed sum by 4.5e-6 to 2.2e-5 of 107.32, which is 19 to 93 times
    eps/T relative for 8 seeds. The ratio of the dressed to the bare change is 4.54e-3 to
    4.56e-3 for every seed and proportional to T, so one scalar, the occupation, drives
    both. The result has about seven digits at the default temperature.
    `test_spinchi_rotation.py` now has
    `test_dressed_spinchi_full_on_a_partly_filled_level` at filling 0.3 and the default
    temperature, for seeds 0 to 3. It checks the two levels at 0.8 and the field (2.46),
    and bounds the rotation by 1e3*eps/T times the summed trace, 2.4e-4. With the seeds of
    its helper the measured change is 8.4e-6 to 1.9e-5 for seeds 0 to 7, coefficients 35
    to 81. The temperature paragraph of `documentation/guide/optical-conductivity.md` says
    the same for the users. The other environment, where these tests may have passed by
    the luck of the rounding, was not run.
  - Deliberately unbuilt: a response that reads the occupations of the loop, and does not
    recompute them from the energies, would remove the 1/T. This is the Fable agent's
    inference from the constant ratio, not a measurement.
- The three metallic `test_pairchi_gpu` cases were roundoff of the eigensolvers, made
  large by the temperature, and not a difference of the two kernels. The doped V1 chain
  of the test was converged at T=1e-7 on nk=4, so the Fermi level is pinned on a partly
  filled level 4.05e-8 above it, with f=0.4 at k=1/4 and 3/4. LAPACK (scipy, through
  `algebra.eigh`, which also splits the spin blocks) and the batched `jnp.linalg.eigh`
  give levels that differ by 2.8e-15 at most, and the occupation moves by
  delta_e/(4T), so the factors f1-f2 differ by 3e-9 to 5e-9 (and i*delta*f' of the
  degenerate pairs at q=0 by 3e-4 on 1.2e5). The kernels themselves agree: the CPU loop
  fed the jax eigenvalues matches the device to 1.5e-15 at q=0 and 1.1e-15 at q=(0.2,0.1),
  while the jax eigenvectors alone change nothing (1.6e-15). The difference goes as 1/T at
  q=(0.2,0.1) (6.7e-9, 7e-10, 7e-11 for T=1e-7, 1e-6, 1e-5) and as 1/T^2 at q=0, through
  f' of the degenerate pairs (3.3e-9, 3.4e-11, 3.4e-13), down to 5e-14 at T=1e-4, and
  it falls to 1e-14 once the levels are 20 to 50 T away from the Fermi level. A shift of
  every level by eps changes chi0 by a relative 2.0e6*eps at q=0 and 3.4e6*eps at
  q=(0.2,0.1), which with the 2.8e-15 predicts 6e-9 and 9e-9 against the measured
  3.3e-9 and 6.7e-9; the dressing at q=(0.15,0) amplifies the 7.9e-9 of the bare
  response into 3.4e-8. The test now bounds every comparison by its tolerance plus the
  change of the CPU response under a shift of every level by 1e-14, measured by a finite
  difference: 2.0e-8 and 3.4e-8 for the bare cases and 1.7e-7 dressed, five to six times
  the measured error, while the gapped and the T=delta cases stay at 1e-10, the bound that
  catches a wrong gather index.
- The Chebyshev filter timings at L=30 to 46 on the card were not run: the workstation was
  shared with other jobs all night, so a timing there would mean little.
