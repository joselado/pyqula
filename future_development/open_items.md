# What is still open, 29 November 2026, updated 1 December 2026

One list of what the audit records and roadmaps leave open after the session of
29 November 2026 (release 0.0.98), most important first. Every line points to the
record that has the measurements; read that record before starting, since this list
only says where to look. It was built by reading `bug_audit.md` to `bug_audit_10.md`,
`audit_open_decisions.md` and the roadmaps they point to, and checking each item
against the code.

Closed in that session, so not repeated here: the fractional charge of a finite system
(`sparse_kpm_mean_field.md`), the 2D embedding default and its k-mesh (finding 78 of
`bug_audit_9.md`), and the ten kappa findings (`bug_audit_10.md`). Closed on 30
November: the convergence check of a dense mean field, which grew weaker with the
size, the `MF.pkl` read by default, and the SCF code with no caller
(`mean_field_survey.md`). The night of 30 November to 1 December worked through this
list; what it repaired, decided and left is summed up in `overnight_2026_12_01.md`, and
each item below says its own status.

## Wrong numbers a user can get

1. `real_space_chern` on a Chern superconductor gives a bulk marker of 0.247
   where the k-space Chern number is -2 (Rashba 0.3, exchange 0.6, onsite 0.3,
   pairing 0.3), and 3.74 against 4 for the spinful Haldane model with s-wave
   pairing on a 252-site island. Settled on 1 December: the size of the
   island and a small gap, not a bug, no code change. Both numbers come from
   the same honeycomb island (reproduced as 0.2469 and 3.7367), where the
   gap of the first model is 0.034; on the square lattice it is 0.141.
   Larger flakes go to -1.94 on the square lattice (L=36), to -1.08 at the
   centre of a honeycomb one (L=26, still far), and to 3.977 for Haldane, and an independent numpy marker and the Nambu flake at zero
   pairing (exactly twice the normal one) rule out the Nambu doubling.
   `bug_audit_6.md`, "Left for the next sweep". Still open there: what to
   compare `real_space_chern(operator=)` against when the operator does not
   commute with H.
2. The default SHG source kernel loses accuracy on nearly flat bands (5e-9 of the
   peak at delta=1e-6, 2e-7 at 1e-7). The fix, porting the energy bins of
   `kubosimplex.py`, waits for the maintainer's sign-off. `bug_audit_7.md`,
   `qtci_shg.md`.
3. The qtci mean-field density matrix interpolates the raw band energies
   (`qtcitk/densitymatrix_qtci.py`, no `centred=` where `dostk/simplexdos.py` passes
   one), so a constant onsite shift may loosen it, as it did the DOS. Measured and
   repaired on 30 November (1948f978): a shift of 100 took the error against the
   triangle from 1e-8 to 2.3e-7 and from 5.5e-9 to 1.0e-6 on two metals; the band
   energies are now centred and scaled as one family, and flat bands are set to their
   middle (fd1e8a2b). `bug_audit_7.md`, `qtci_dos_green.md`.
4. Found on 29 November and not fixed:
   - A partial diagonalization returns the wrong set of levels when a wanted level
     is degenerate: ARPACK misses copies of it and returns levels further from the
     shift in their place, with no error. `h.get_bands(num_bands=12)` on a spinful
     honeycomb 9x9 supercell is 0.68 off at Gamma, and a spinful square 8x8
     supercell is 0.16 off at a generic k. Every caller of `algebra.arpack_eigh`
     and `algebra.smalleig` shares it, the occupied states of the sparse topology
     routines and the non-Hermitian `eigs` calls included. Repaired by stage 1 of
     `krylov_eigensolver.md` (29 November): every Hermitian site goes through
     `algebra.partial_eigh`, at `tol=0` with `ncv=4k` and with a completeness check, and
     the `eigs` sites through `krylov.eigs` with the same settings. Stage 2, an opt-in
     block solver, is built; the check stays on and ARPACK stays the default
     (decisions settled 30 November).
   - `Heterostructure.copy()` of a 2D junction keeps a generator
     (`builder.create_generator`) that reads the coupling of the original, so
     `set_coupling` on the copy has no effect. `generate_HT` works around it.
     `bug_audit_10.md`, finding 1. Repaired in c6311cb2 (30 November):
     `Heterostructure.generate` is a method that builds the 1D junction at each k
     from the object it is called on, and the workaround in `generate_HT` is gone.
   - The kappa of the superconducting tip quoted in `documentation/guide/transport.md`
     (from `documentation/figures/transport_stmtip.py`) was not recomputed after the
     secant window was centred and can move in its second digit.
     `bug_audit_10.md`, finding 8. Recomputed in 64cd8ccf (30 November): every
     quoted value holds at its precision, only the images changed. The read of the
     Keldysh current at the biased bond (`bug_audit_11.md`, 6 and 7) moved it again,
     and it was recomputed on 1 December: the peak at 2 Delta is 2.14 (was 1.98),
     kappa 1.88 (was 1.92) and 0.31 at 2 Delta (was 0.34), the paragraph and the
     figure are updated (`bug_audit_11.md`, "The values of the guide on the
     superconducting tip").
   - The KPM mean field has a second fixed point, held by the Chebyshev broadening,
     on the 66-state honeycomb flake (E=-25.340 against -25.451 for the exact engine
     at 16 electrons). `sparse_kpm_mean_field.md`, item 4.
   - `get_fermi4filling_kpm` called alone expands the unshifted H, whose scale
     differs from the shifted one; with the Fermi level in a degenerate shell, the
     density matrix of the shifted H at that level is up to 0.5 electrons off. The
     mean-field loop does not see it. Repaired on 30 November (f2825722, bounded in
     fd1e8a2b): the level is refined on the expansion of the shifted H to 1e-9 per
     state, stays in the window of the first expansion, and a Nambu level is not
     refined. `sparse_kpm_mean_field.md`.
   - Found on 30 November: `constraints=["no_magnetism"]` and its in-plane and
     off-plane variants rewrote only the spin block of an orbital with itself, so on
     a cell with more than one site the spin-dependent Fock term of an intersite
     interaction stayed (honeycomb with V1 stayed magnetic). Repaired in 8f2ba936:
     every spin block is projected. Keeping the part even under time reversal was
     tried and let a moment survive, so the constraints remove every spin part.
     `overnight_2026_12_01.md`.
   - Found on 1 December: the exact paired mean field at a filling holds 0.516
     electrons per cell for a requested 0.4 on the triangular lattice ($U=-1.5$,
     $n_k=8$), a gapped state, and the warning it prints blames a missing gap. The
     compressibility of `superscf.BdGFermiLevel` is a finite difference of two Fermi
     searches that land on the same degenerate level of the coarse mesh, so the
     offset crawls and the loop reads the crawl as converged. Repaired on 1 December
     by option (a), a window that widens while both searches land on one level,
     and a warning that says what held the offset. Still open: a shell split by
     about 1e-5, a level that holds the widest window, and option (b), holding
     the charge error itself. `bug_audit_6.md`, "The checks of 1 December 2026".
     The repair acts only when the Fermi search runs below T of about 3e-7: its
     threshold of 1e-6 is absolute, and at T=1e-6 the charge is again 0.5156
     (`overnight_2026_12_01.md`, "Open after the night").
5. The qtci LDOS with an operator takes 20% to 44% more points, the error this buys
   is not measured, and the DOS weights that vanish up to rounding (sz without
   magnetism) are interpolated as noise. `bug_audit_7.md`, `qtci_dos_green.md`.

## Performance

6. The density-matrix contour of a 3D embedding diagonalized the whole mesh once per
   contour point (60 to 76 points). Since 30 November (0922319b) the mesh is kept for the
   contour and the lower half reuses the upper one, same numbers bit for bit, 3.1 times
   faster (60 s to 19 s at nk=40 on four threads of an i5-12600K). Since a9ef8020 the
   mesh sum of a point is one product per energy, 6.7 times faster on a 32-orbital cell
   (142 s to 21 s at nk=16). What is left on a small cell is the simplex sum per point,
   about 5 minutes at nk=100. The plain mesh mean far from the axis
   is fast and declined for the numbers: a contour that mixes it with the tetrahedra is not
   the integral of one analytic function, so the cancellation around the contour is lost and
   the 5e-4 to 1.1e-3 it moves becomes an error that depends on eta_c (Fable, 30 November).
   `bug_audit_7.md`, `qtci_dos_green.md`.
7. `get_moment_spinchi` defaults to nk=60, about 6 hours in 2D with `q=None` by
   extrapolation. Decided on 30 November 2026 to keep nk=60: it is the default of the
   whole spin-response family (`chiAB`, `spin_chi`, `bare_spin_chi`), which has the
   same cost with `q=None`, and nk=20 would still take 5 minutes in 2D and about a
   day in 3D. The repair is the binned local response, which waits for a case.
   `bug_audit_7.md`, `spinon_response.md`.
8. The jax Newton solvers: `kick_steps=60` was tuned on one system, and
   `newton_krylov` crawls on damped steps (24 to 365 outer iterations).
   `bug_audit_3.md`.
9. Timed on one core only, so a run at many threads decides them: the triangle
   `get_dm` with several directions (`bug_audit_7.md`,
   `tetrahedron_density_matrix.md`), and the batched BSE direct block, which threads
   through BLAS alone and may lose to the prange kernel (`bug_audit_9.md`, #42).
   The per-family scale of the qtci conductivity is not timed on an idle machine
   (`bug_audit_7.md`).

## Smaller items

10. The wrap mod G of the Berry-curvature corners would halve the corners again on
    the hexagonal windows; it needs every corner's occupied states at once.
    `bug_audit_9.md`, #35.
11. The Green's function cache of `LocalProbe`, keyed on energy and delta, grew with
    every energy visited. Bounded by `gf_cache_bytes` (2 GB) on 30 November (23caa13d).
    `bug_audit_9.md`, #1.
12. The patches to the vendored qutecipy must reach upstream before the next
    re-vendor, or it undoes them. `bug_audit_9.md`, #12 and #39.
13. The degeneracy tolerance of the projection gauge, 1e-8 in `bsetk/gauge.py`, is
    not a keyword, while `bsetk/pairbasis.py` warns at 1e-6. `bug_audit_5.md`.
14. The real-axis k-mesh rule of the embedding (`"renormalization"` and `"full"`,
    nk = max(100, 8/eta)) has no cap and does not scale with the bandwidth;
    `embedding.bulk_and_surface` keeps a fixed path of 100 points.
    `bug_audit_9.md`, #78.
15. The exact mean field on the 66-state flake (V1=1, mix=0.2) stalls at a residual
    of 5e-6 per matrix entry (6.6e-4 per site) with or without a fractional charge,
    as it did before. Since the convergence contract (1 December) it holds 16.5 electrons
    exactly and ends in the raise of a loop held by its field, 3.8e-4 per site after
    1000 iterations; why the field stalls is still open.
    `sparse_kpm_mean_field.md`.
16. A fractional state converged by the normal-state mean field and read at T close
    to zero (a readout, TDHF at T=0) loses the fraction, since those round. Whether
    the readouts, `set_filling`, TDHF and the BdG start should also hold a fraction,
    and what T=0 should do, is not decided. `sparse_kpm_mean_field.md`.
17. The KPM mean-field loop checks the change of its field and the filling error of
    its lagged Fermi level against one `tol`. On the 33-site flake at 400
    polynomials the field wanders at 1e-4 to 1e-2 per site, so a `tol` above it lets
    the charge drift by up to `tol` times the number of states. `mean_field_survey.md`.
    Closed: the KPM loop holds the charge to `tol` in total, and since the convergence
    contract of 1 December so do the exact and paired engines.

## Checks never run

18. From `bug_audit_6.md` (the BSE ones repeat `bug_audit_5.md`):
    - the current and the velocity through `get_vev` in 2D and 3D, and the Nambu
      ring entropies;
    - the users of `get_dict` on an even mesh, and exciton bands at a Q off the mesh;
    - `constrains=["no_magnetism"]` and its in-plane variants, a converged paired
      KPM loop, and the jax density matrix in single precision;
    - the printed numbers of `examples/1d/current_haldane`, `current_antihaldane`
      and `ribbon_velocity`, against their comments;
    - the embedding with Nambu, cRPA against an oracle, nkW>nk, the exciton
      amplitudes, `exciton_bands` with cores>1 and in 3D, the quantics solver on a
      spinful 2D model, the iterative solver near a degenerate cluster,
      `gauge="projection"` with screening, and the GPU screening path.

    Run on 1 December 2026 against independent oracles, recorded in
    `bug_audit_6.md` and `bug_audit_5.md` under "The checks of 1 December
    2026": the velocity and current in 1D, 2D and 3D, the Nambu ring
    entropies, the users of `get_dict` on an even mesh and the exciton bands
    off the mesh, a converged paired KPM loop against the exact engine, the
    jax density matrix in single precision, `constraints=["no_magnetism"]`
    and its in-plane variants, the three 1D examples, the embedding with
    Nambu, and every BSE check of the list, cRPA and `nkW>nk` included.
    Three repairs: the iterative BSE solver stalled on a dense cluster (its
    LOBPCG restarts now double in length), the single-precision
    products on the card ran in TF32 (screening, density matrix and spin
    response now ask for `Precision.HIGHEST`), and the velocity of a Nambu
    Hamiltonian now refuses in its own name. Two decisions came out, both
    taken on 1 December: the promise of
    `get_mean_field_hamiltonian(V=W.get_dict())` is dropped from the texts,
    and the charge of the exact paired mean field on a coarse mesh is
    repaired (item 4). The default `delta=1e-2` of the embedded density
    matrix set an error of about 0.2 `delta` (2e-3). Decided by Fable on 1
    December: the default stays, and `get_dm` adds the two vertical ends
    of the contour to first order (43f4b217), which brings the error at
    the default to 2e-6 to 5e-6 on chains, a gapped honeycomb and a square
    metal; the table is in `bug_audit_6.md`. Still not run: the quantics solver at $n_k=32$ on a spinful 2D
    model, which did not fit in 6 GB.
19. Areas no sweep has read: most of `keldyshtk/` (`boundary.py`, `current_jax.py`,
    `floquet.py`, `quadrature.py`, the jitted RGF kernels), lines 1-800 of
    `wanniertk/wannierize.py` and the vendored `wannierpy`, lines 1-230 of
    `symmetrytk/pointgroup.py`, `chitk/simplexchi.py`, `chitk/responsewinding.py`,
    and the GPU paths. `bug_audit_9.md`, "What the agents did not cover".
    The eleventh sweep took all of them but the Wannier code and the GPU paths,
    `bug_audit_11.md`.

## Decided on 1 December 2026, built the same day

The maintainer took these five, picked from a list:

- The paired charge on a coarse mesh (item 4): the window of the compressibility in
  `superscf.BdGFermiLevel` widens until the two Fermi levels differ by max(1e-6, 10 T),
  so the repair also acts above T of about 3e-7.
- The SHG source kernel on nearly flat bands (item 2): port the energy bins and the split
  along the Newton table of `kubosimplex.py`.
- The fractional charge (item 16): the readouts and TDHF of a converged state keep the
  occupations of the loop, so a fractional state keeps its fraction at T close to zero.
  `set_filling` and the BdG start stay as they are.
- A full time-reversal projection of the mean field, as a constraint of its own,
  `"time_reversal"`, next to `no_magnetism` (`overnight_2026_12_01.md`, "Decided").
- The projection gauge of the BSE (item 13) groups degenerate bands at 1e-6, the tolerance
  at which `bsetk/pairbasis.py` warns, with no new keyword.

Five more, taken the same day:

- The KPM mean-field loop (item 17) checks the filling error of its lagged Fermi level
  against `tol` over the number of states, so the charge stays within `tol` whatever the
  floor of the field. No new keyword.
- TF32 on an Ampere card: `gpu.py` sets `jax_default_matmul_precision="highest"` next to
  `jax_enable_x64`, so every float32 product of the package is covered, and the explicit
  `Precision.HIGHEST` of each module stays. It must be checked on the card that the option
  reaches the products.
- The real-axis k-mesh of a 2D embedding (item 14) stays as it is: `"adaptive"` is the
  default, and the two mesh modes are opt-in.
- The dense Floquet inversion adds a regulator i 1e-12 on the central blocks, so a central
  state coupled to nothing is no longer singular.
- The TDHF magnons take `channel=`, `"acoustic"` by default, `"exchange"` for the gapped
  mode of a ferrimagnet and `"both"` (`magnons_tdhf.md`, "Still open").

## The rules for what is still open, 1 December 2026

The maintainer gave four rules, so that the remaining decisions follow from them and are
not asked one by one. What matters is that results are physically correct and accurate,
and that the interface behaves in a consistent and predictable way.

- **Defaults are accurate.** A default should be converged to about 1e-6 of the result.
  When the accurate route costs at most about 3 times more, it becomes the default; when
  it costs more, the docstring states the error.
- **A routine refuses a case it cannot do right.** It raises with a message that names
  what it requires, and it does not return a number that may be wrong.
- **A consumer of a converged state inherits from it.** Readouts, responses,
  `set_filling` and the BdG start take the temperature and the occupations of the loop,
  and a convention, such as the sign of a rotation by exactly pi, is deterministic.
- **A new formalism is built when a calculation needs it.** Until then it is recorded
  here and in its roadmap, measured and designed, and not built.

What these rules settle:

- `real_space_chern(operator=)` refuses an operator that does not commute with H, beyond a
  tolerance (item 1).
- `align` and `generate_spin_spiral` refuse a Hamiltonian with recorded exchange
  channels, since a local rotation is not a symmetry of an exchange between sites.
- The fractional charge reaches `set_filling` and the BdG start (item 16).
- The sign of `pointgroup.spin_matrix` at exactly pi is fixed by a convention on the
  axis, the first nonzero component positive.
- The dressed spin response reads the occupations of the loop instead of recomputing them
  from the energies, which removes the 1/T roundoff on a partly filled level.
- The paired charge on a coarse mesh: a level that holds the widest window, and a shell
  split by about 1e-5, raise with a message, and do not only warn (item 4).
- The contour ends of the embedded density matrix with a self-energy (3e-5 at
  delta=1e-2) get their second-order term if it costs at most 3 times more, otherwise the
  docstring states the error.
- Not built until a calculation needs them: the nested adaptive density matrix and the
  quantics operator in real space (`qtt_matrix_integration.md`), the binned local spin
  response (item 7) and the incremental sideband sum of `keldyshtk/boundary.py`.

## Built on 1 December 2026

Every decision of the two lists above and every point the rules settle was built on the
branch `decisions-2026-12-01`, by one agent per group of files, and merged. The tests of
each group ran on the workstation; the whole suite was not run after the merge, by the
maintainer's choice. Each record named below has the measurements.

- The paired charge (`bug_audit_6.md`): the window widens to max(1e-6, 10 T), and the
  triangular case holds 0.4 at every T from 1e-7 to 1e-2. A level that holds the widest
  window and a shell split by about 1e-5 raise in the final check of the loop.
- The SHG source kernel (`qtci_shg.md`): the bins and the split of `kubosimplex.py`, at
  the level of the direct sum on flat bands, 1.75 to 2.1 times the old time, so the
  default.
- The occupations of the loop (`sparse_kpm_mean_field.md`): h keeps the filling of its
  loop and the mesh of it, `temperaturetk/occupations.py` rebuilds the occupations, and
  the readouts, `set_filling`, the dressed spin response, TDHF and the BdG start read
  them. The TDHF pair basis refuses a partly filled level. The design measured that the
  rotation change of the dressed response falls from 19 to 93 eps/T to about 0.3 eps/T,
  so a floor of that size stays.
- `"time_reversal"` (`mean_field_survey.md`), also on a Nambu mean field, where it keeps
  the real part of the pairing.
- The KPM loop holds the charge to `tol` in total (`mean_field_survey.md`).
- The gauge of the BSE groups at 1e-6, `gpu.py` asks for the highest matmul precision
  (checked on the card), the Floquet inversion has the regulator i 1e-12,
  `real_space_chern(operator=)` refuses an operator that does not commute with H,
  `align_magnetism` and `generate_spin_spiral` refuse intersite or anisotropic exchange
  channels, and `spin_matrix` at pi takes the axis with its first nonzero component
  positive.
- The TDHF magnons take `channel=` "acoustic", "exchange", "both" and "all"; "auto" and
  "spinflip" are refused with their replacement (`magnons_tdhf.md`).
- The ends of the embedded density matrix are taken to second order at no extra cost:
  1.6e-7 to 2.6e-7 with a self-energy, against a matrix-logarithm oracle
  (`bug_audit_6.md`).

## Open after the build

Each line says how it was closed in the afternoon of 1 December 2026.

- The acceptance numbers of the occupations work. Measured on the merged code: on the
  island at filling 0.3, seeds 0 to 3, a shift of h by 1e-13 moves Tr Im chi by 5.5e-9 to
  4.2e-8 at most over the energies, 0.02 to 0.17 eps/T relative to the summed trace
  107.320561 (it was 1e-3 before the occupations work), and the two rotations and the
  shift by 1e-15 by 0.02 to 0.12 eps/T (`sparse_kpm_mean_field.md`). The whole suite is
  in "Built in the afternoon of 1 December 2026" below.
- The KPM loop in single precision on the card. Closed by the convergence contract:
  single precision stays the default, and a loop whose charge stays off while the field is
  at rest for 10 iterations raises and names `kpm_prec="double"` (`mean_field_survey.md`).
- The pair-basis route of the magnons and its own `channel=`. Built: the same four names
  and the same default as the TDHF magnons (`magnons_tdhf.md`).
- A callable self-energy that reads only `energy=`. Built: it gets z + i delta, at the
  height of the G0 it is added to. The 2D embedded density matrix of a square metal: the
  default stays and the docstring states the error, until the timing of the candidate
  meshes decides the rule (`bug_audit_6.md`).
- The k-space `chern(operator=)`. Decided: no check, the docstrings say what a
  non-commuting operator gives (`bug_audit_6.md`).
- A paired shell split by about 1e-4. Closed by the contract: it raises with the shell
  named, 0.5104 for 0.4 (`bug_audit_6.md`).
- A loop at T=0 with a fractional count. Closed by the contract: it raises and asks for
  T>0.

## Decided on 1 December 2026, after the build

One question closed four items of the list above. A mean-field loop is converged when
its field changes by less than `tol` and the charge of the density matrix it returns
is within `tol` of the requested one, $|N-N_0|<$ `tol` in total, in every engine: exact,
KPM and paired. A loop that cannot reach both raises `MeanFieldConvergenceError` with a
message naming what held it. This closes:

- the paired shell split by about 1e-4, which ends at `maxiter` with the generic message
  (option (b) of `bug_audit_6.md`, the test on $|N-N_0|$ itself);
- the KPM loop in single precision on the card: single precision stays the default, and
  a charge noise floor above `tol` raises and names `kpm_prec="double"`
  (`mean_field_survey.md`);
- a loop at T=0 with a fractional count: it raises and asks for T>0, instead of
  rounding the fraction away;
- the exact and paired engines, which tested only the change of the field (item 17 was
  repaired in the KPM loop alone).

Built in the afternoon of 1 December 2026, see below.

## Decided on 1 December 2026, in the afternoon

Three items of "Open after the build" did not follow from the rules alone, since each
changes a default output or a contract. The maintainer picked:

- The k-space `chern(operator=)` accepts any operator, and the docstring says what it
  gives. An operator that does not commute with H gives the operator-weighted Berry
  curvature, well defined but not quantized; the valley Chern number of
  `examples/2d/valley_chern` is the case, since the valley operator commutes with the
  first-neighbor H only at K and K'.
- The pair basis takes the `channel=` names of the TDHF magnons, with "acoustic" as the
  default, so the default output of `method="pair"` moves from both spin-flip sectors to
  the acoustic one.
- A callable self-energy that does not name `delta` gets energy=z+i delta; one that names
  it keeps energy=z, delta=delta. The boundary embedding follows the same rule. It follows
  from this that the self-energy sits at the height of the G0 it is added to, in every
  routine that adds it at real energies.

## Built in the afternoon of 1 December 2026

The four pieces were built by one agent each, on the branch `closures-2026-12-01`, and
merged. The measurements are in the records named.

- The convergence contract (`mean_field_survey.md`, "The convergence contract, 1
  December 2026"). A dry run that only recorded |N-N_0| found that the typical call holds
  its charge to 1e-9, and that 7 of 309 tests of `tests/scf` and 3 of 65 elsewhere
  missed it; each is repaired or now asserts the raise. Every engine records `.charge`,
  `.charge_residual` and `.held_by` on its SCF object, and `require_converged` is the one
  place that raises, with the cause and its remedy. A loop at T=0 that misses the charge
  raises even with a whole count: on the square-lattice Hubbard model at filling 0.25 a
  degenerate level split by rounding gives 0.5035 for 0.5. A KPM loop of a Nambu
  Hamiltonian at a filling (2.8e-2 off on a test) raises and asks for `fermi=`. On the
  card, single precision at tol=1e-5 converged at 1728 and 6164 states with |N-N_0| of
  5.2e-6 and 6.5e-6.
- The pair-basis `channel=` (`magnons_tdhf.md`). On the Lieb ferrimagnet polarized up and
  down, the poles of "acoustic", "exchange" and "both" equal the TDHF energies below 2.
- The self-energy at z + i delta (`bug_audit_6.md`). On the chain of 6 sites with
  0.8/(E-0.5+0.6i) on its ends, the error of the density matrix goes from 3.2e-3, 6.8e-4
  and 6.9e-5 at delta 5e-2, 1e-2 and 1e-3 to 2.0e-5, 2.6e-7 and 1.8e-7, the first set by
  the ends of the contour. A callable that names `delta` gives the same density matrix
  bit for bit.
- The 2D embedded density matrix (`bug_audit_6.md`). The default stays and the `get_dm`
  docstring gives the error of a square metal at five fillings, 1.6e-5 to 5.6e-4, and its
  cost, 2.4 s to 266 s. The candidate meshes (the cap raised or lifted, 16/eta and 24/eta
  with no cap, a doubling mesh) are being timed against the default on the same node; if
  one reaches about 1e-6 at all five fillings at no more than 3 times the time, it
  becomes the default.
- The whole suite on the merged branch: started on the afternoon of 1 December, in three
  chunks; the result goes here when it is read.

## Open after the afternoon

- The timing of the candidate contour meshes of the 2D embedded density matrix, above.
  The profile found three quarters of the time in `htk.kchain.kchain`, which builds the
  multicell form of H at every k-point; building it once before the loop gives the same
  numbers and is not timed.
- The default frequency grids of the pair route go below zero (-1 to 1 for
  `pair_rpa_poles`, -3 to 3 for `method="rpa"`), so "acoustic" also shows the exchange
  magnons of a ferrimagnet with a minus sign. The docstrings and the guide say it.
- The new test of the two magnon routes on a saturated ferromagnet uses the U=10 chain at
  half filling, which is not stable (a magnon at -0.39 at q=1/4); a stable ferromagnet
  was not found in the time.
- The quasi-Newton solvers of a paired loop have no charge term, so they can end with
  |N-N_0| of about kappa times `tol` and the message of a slow loop. Not measured.
- Not measured on the card: the single-precision KPM loop at 25,000 states, where the
  noise floor should make it raise.
- The reference of the nonunitarity test was re-recorded at nk=8, -0.00674967, far from
  converged in the mesh (-0.00059 at nk=12); the test compares two seeds, not the
  physics.

## Pending decisions

None from this list. The last one, the magnons, is settled above: `align` and
`generate_spin_spiral` refuse recorded channels, the exchange mode comes through
`channel=`, and the TDHF magnons keep refusing a Nambu Hamiltonian, by the second rule.
Pushing the qutecipy patches upstream (item 12) is the maintainer's to do.
