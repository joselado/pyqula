# What is still open, 2 December 2026

One list of what the audit records and roadmaps leave open, most important first. It was
built after the session of 29 November 2026 (release 0.0.98), by reading `bug_audit.md`
to `bug_audit_10.md`, `audit_open_decisions.md` and the roadmaps they point to, and by
checking each item against the code. It was reordered on 2 December 2026: the open
entries come first, and every closed entry is one line in "Closed", at the end, with its
commit, its date and its record. Every entry points to the record that has the
measurements; read that record before starting, since this list only says where to look.
Other records cite the entries by number. So every entry carries its old number, as
"(was item 18)", and an old item N is found by searching "was item N". An entry marked
"(no old number)" was a bullet of a dated section, with no number. The night of
30 November to 1 December worked through the old list, and `overnight_2026_12_01.md`
sums up what it repaired, decided and left.

## Wrong numbers a user can get

1. (was part of item 4) The KPM mean field on the 66-state honeycomb flake at 16
   electrons gave -25.340, against -25.451 for the exact engine. `sparse_kpm_mean_field.md`,
   item 4. Diagnosed on 14 December 2026, it is not a fixed point held by the broadening: the two numbers are two stationary points of the
   mean-field energy that both engines hold, the symmetric state and the state that
   breaks the symmetry of the flake. Which one a loop returns follows its guess, by
   decision 2 of 14 December 2026, and the comparison of the engines starts from a
   broken guess since then (`decisions_2026_12_14.md`). The dense KPM energy also had a readout error at a
   partly filled degenerate level, 1.1e-2 at 16.5 electrons, repaired in 8230b109 and
   6fd41cf2 with the energy rule of the exact engine at the temperature of the loop. Three
   things were left, all with a degenerate level at the Fermi energy. (a) The Fermi level
   of the KPM loop is one iteration old, and with a narrow kernel it cycled with the
   charge: at `npol=800` and `mix=0.2` on the flake the density matrix held 14.04
   electrons for 16.5. Repaired on 17 December 2026: the same recursion gives the
   derivative of the density matrix with respect to the Fermi level, the loop moves every
   density matrix to the Fermi level of its own Hamiltonian to first order, and takes one
   more recursion when the Hamiltonian moved by more than the kernel width. Seeded with
   the symmetric state the flake now converges in 8 and 5 iterations at `npol=800`, at no
   extra cost. (b) The Hamiltonian the KPM loop returned was at the Fermi level of the
   KPM count, so the readouts filled the level: 18 electrons for 16.5. Repaired on 14
   December 2026 for the dense loops and on 17 December 2026 for the sparse ones, which
   diagonalize once while the k-mesh costs at most one diagonalization of dimension
   `limits.densedimension`, and otherwise take the levels of a window around the Fermi
   level and count the rest from the expansion. A metal of more than a few thousand
   states at `npol=200`, whose window would need more than 256 levels, is refused with a
   `NotImplementedError`, by a choice of the maintainer of 17 December 2026: its
   Hamiltonian at the Fermi level of the KPM count was up to a few electrons off on the
   levels. Not built: a readout for such a metal. (c) At
   `npol=200` the loop loses the moment of the broken state at 16.5 electrons, whose
   level splitting is the kernel width, and ends 7.7e-3 above it; this is the resolution
   rule of the guide. From a guess with the symmetries of the flake the loop at 400 and
   800 polynomials holds the charge but does not come to rest within 1000 iterations, on
   a soft mode, as the exact loop. `sparse_kpm_mean_field.md`, "The second fixed point of
   the flake, diagnosed on 14 December 2026".
2. (was item 5) The qtci LDOS with an operator takes 20% to 44% more points, and the
   error this buys is not measured. The DOS weights that vanish up to rounding (sz
   without magnetism) are interpolated as noise. `bug_audit_7.md`, `qtci_dos_green.md`.

29. (no old number, 14 December 2026) What the second repair pass of `bug_audit_12.md`
    left: findings 26 (the 3D Hubbard width of the rotor spectrum), 51 and 57. Finding 29 (a
    sparse `h.V` in the BSE) is closed by the fifteenth sweep, which keeps the interaction
    sparse. Its three questions for the maintainer (the Goldstone mode of a
    magnet read on another mesh, a superconductor read with another `nk`, the record of a
    Nambu loop without a condensate) were settled by decision 1 of 14 December 2026 and
    built, and finding 45 by decision 3, `decisions_2026_12_14.md`. `bug_audit_12.md`,
    "Second repair pass, 14 December 2026". Finding 47 and the dead `getk` were done the
    same day, in "The mechanical items, 14 December 2026" of the same record.

31. (no old number, 18 December 2026) What the thirteenth sweep left, `bug_audit_13.md`,
    "Left open". The device route of the k-mesh diagonalization takes a complex k and
    returns the bands at its real part, where the CPU route refuses (A4, for the GPU
    work of entry 11). The shift on a level of several copies was closed for both solvers on
    24 December 2026, `bug_audit_15.md`. The smaller points have no caller inside the package.
32. (no old number, 23 December 2026) What the fourteenth sweep left, `bug_audit_14.md`,
    "What stays open". Closed on 24 December 2026, `bug_audit_15.md`, apart from: the
    temperature of a sum of two states that were converged at different temperatures, which is
    the maintainer's to decide, `shgsimplex.sigma_qtci`, the Powell branch of
    `minimize_energy` and the time of the 2D adaptive DOS.
33. (no old number, 24 December 2026) What the fifteenth sweep left, `bug_audit_15.md`,
    "What stays open". Closed the same day by the sixteenth sweep, `bug_audit_16.md`, apart
    from: its decisions for the maintainer, the quantics loop of a Nambu state on the
    triangular lattice, the default step of the Keldysh dI/dV near V=2 Delta and the energy
    of a coarse cubic supercell after a triangle loop. `auto_split_clusters` with
    `trial_vectors` works for a Nambu Hamiltonian now.
34. (no old number, 24 December 2026) What the sixteenth sweep left, `bug_audit_16.md`,
    "What stays open".
36. (no old number, 25 December 2026) What the seventeenth sweep left after its repair pass, `bug_audit_17.md`,
    "What stays open".
37. (no old number, 25 December 2026) What the eighteenth sweep left after its repair pass, `bug_audit_18.md`,
    "What stays open". Mostly closed by the nineteenth, whose record lists the points that remain.
38. (no old number, 27 December 2026) What the nineteenth sweep left, `bug_audit_19.md`, "What stays open".
39. (no old number, 27 December 2026) What the twentieth sweep left, `bug_audit_20.md`, "What stays open".
40. (no old number, 29 December 2026) What the check of the state of a loop leaves, `loop_state.md`,
    "What stays open".
41. (no old number, 31 December 2026) What the twenty-first sweep left, `bug_audit_21.md`, "What stays open".
35. (no old number, 24 December 2026) What the readers of the qtci screening found on the way,
    `qtci_screening.md`. Read in the code, not measured, except the sum of the second point.
    - The Fermi-surface sums of `conductivitytk/nonlineardc.py` diagonalize the whole mesh, while
      the weight is zero away from the Fermi energy. Skipping the cells outside of the thermal
      window would need 10 to 100 times fewer points in 3D at T=0.01 (an estimate).
    - `specialhopping.distance_cut_interaction` cuts a tail at 5 lattice constants. For 1/r^3 on
      the square lattice this leaves out 14% of the sum at q=0 (7.79 against 9.03).
    - `qpitk/tmatrix.py` diagonalizes the mesh again for every energy, and `didv_kmap` of
      `transporttk/didv.py` solves one energy at a time, although a batched solver exists.
    - `precise_chern` and the curvature maps with an operator can use `berry_green_mesh`.

## Performance

3. (was item 6) The density-matrix contour of a 3D embedding still pays the simplex sum
   at every contour point, about 5 minutes at nk=100 on a small cell. The rest is done:
   the mesh is kept for the whole contour (0922319b) and the mesh sum of a point is one
   product per energy (a9ef8020), and the plain mesh mean far from the axis was measured
   and declined (Fable, 30 November), since a contour that mixes it with the tetrahedra
   loses the cancellation around the contour. `bug_audit_7.md`, `qtci_dos_green.md`.
4. (was item 7) `get_moment_spinchi` at its default nk=60 with `q=None` took about 6
   hours in 2D, by extrapolation. Since the batched pair sum of 11 December 2026 it takes
   2.3 minutes there (measured, square Kondo lattice, 200 energies), and 1 s at nk=20.
   What is left is 3D: 10 s at nk=10, so about 11 minutes at nk=20 and days at nk=60. The
   default stays, decided on 30 November 2026: it is the default of the whole
   spin-response family (`chiAB`, `spin_chi`, `bare_spin_chi`). The repair in 3D is the
   binned local response, not built until a calculation needs it. `bug_audit_7.md`,
   `spinon_response.md`. A form in time without bins, which also covers the dressed
   response, is planned in `qtci_response_functions.md`, stages 1 and 2.
5. (was item 8) The jax Newton solvers: `kick_steps=60` was tuned on one system, and
   `newton_krylov` crawls on damped steps (24 to 365 outer iterations).
   `bug_audit_3.md`.
6. (was item 9) Timed on one core only, so a run at many threads decides them: the
   triangle `get_dm` with several directions (`bug_audit_7.md`,
   `tetrahedron_density_matrix.md`), and the batched BSE direct block, which threads
   through BLAS alone and may lose to the prange kernel (`bug_audit_9.md`, #42). The
   per-family scale of the qtci conductivity is not timed on an idle machine
   (`bug_audit_7.md`).

## Smaller items

7. (was item 10) The wrap mod G of the Berry-curvature corners would halve the corners
   again on the hexagonal windows. It needs every corner's occupied states at once.
   `bug_audit_9.md`, #35.
8. (was item 12) The vendored qutecipy was updated on 24 December 2026 to upstream eb91c58.
   Upstream has the environments of the global pivot scan now. The fused rrLU kernel and the
   batch call of the scan are still only here, so the next update has to merge
   `matrix/_numba_kernels.py` and `globalpivot.py` by hand until they are pushed upstream.
   The push is the maintainer's to do. `bug_audit_9.md`, #12 and #39.
## Checks never run

10. (was item 18) The quantics solver at $n_k=32$ on a spinful 2D model, which did not
    fit in 6 GB. Every other check of the old list was run on 1 December 2026 against
    independent oracles (see "Closed"), and is recorded in `bug_audit_6.md` and
    `bug_audit_5.md` under "The checks of 1 December 2026".
11. (was item 19) The GPU paths on a real card. The sixteenth sweep read them and compared
    them with the CPU on the CPU backend of jax, `bug_audit_16.md`. The Wannierization with the
    vendored `wannierpy` was read by the fifteenth sweep, `bug_audit_15.md`. The
    other areas of the old list (`keldyshtk/`, lines 1 to 230 of
    `symmetrytk/pointgroup.py`, `chitk/simplexchi.py`, `chitk/responsewinding.py`) were
    read by the eleventh sweep, `bug_audit_11.md`. The list comes from `bug_audit_9.md`,
    "What the agents did not cover".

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

What these rules settled on 1 December is built, and is in "Closed". What they leave
unbuilt stays here:

12. (no old number) Not built until a calculation needs them: the nested adaptive
    density matrix and the quantics operator in real space
    (`qtt_matrix_integration.md`), the binned local spin response (entry 4) and the
    incremental sideband sum of `keldyshtk/boundary.py`.

## The whole suite on the merged branch

Everything decided and built on 1 December 2026 is in "Closed": the ten decisions of the
morning and their build on the branch `decisions-2026-12-01`, the convergence contract,
the three decisions of the afternoon and the four pieces built on the branch
`closures-2026-12-01`. The whole suite was not run after the merge of the first branch,
by the maintainer's choice. On the second branch it is still to be read.

- The whole suite on the merged branch: started on the afternoon of 1 December, in three
  chunks, and read on 2 December. The first chunk exited with 0. The second gave 1 failed
  and 1069 passed; the failure is
  `tests/chi/test_pair_basis_reroute.py::test_a_zero_dimensional_island_with_v1_is_not_site_local`,
  which is not one of the known failures and was not investigated, so it is not known
  whether it is the code or the load of the machine. The third gave 1 failed and 3338
  passed; the failure is the quantics BSE test, which needs dmrgpy and is known. The first
  thing to do is to run the test of the second chunk alone.
  Done on 5 December 2026: alone on the workstation, at ffedcc19, it still fails, so it is the code and
  not the load. The mean field raises `MeanFieldConvergenceError`, with |N-N0| = 5.6e-10
  above `tol=1e-10` after 75 iterations. Not investigated further.
  On the same day, also at ffedcc19 and alone on the workstation,
  `tests/scf/test_densitydensity_bdg_energy.py::test_triangle_and_qtci_bdg_keep_the_pairing_of_ed`
  fails at `assert scf.converged`. Not investigated. In the run of the whole suite on the code of 5 December it
  passed, so this failure is not deterministic. The chi island test failed again there.

## Open after 1 December 2026

13. (no old number) The timing of the candidate contour meshes of the 2D embedded
    density matrix (the cap raised or lifted, 16/eta and 24/eta with no cap, a doubling
    mesh) against the default. If one reaches about 1e-6 at all five fillings of the
    square metal at no more than 3 times the time, it becomes the default. Until then the
    default stays, and the `get_dm` docstring gives its error, 1.6e-5 to 5.6e-4, and its
    cost, 2.4 s to 266 s. The profile found three quarters of the time in
    `htk.kchain.kchain`, which built the multicell form of H at every k-point. Since
    5 December 2026 `kchain` reads the hoppings of H without copying it, with the same
    numbers bit for bit, and the onsite 0.37 case takes 1.5 s instead of 3.2 s on one
    node. Most of what is left is the decimation itself, numba by default since the same
    day, which brings that case to 1.3 s on a slower node. The check after each
    decimation is compiled since then too, which gives 0.67 s on that node, and the
    chain is prepared once per k-loop, 0.38 s on a faster node where it took 3.2 s before. `bug_audit_6.md`,
    `sancho_rubio_decimation.md`.
16. (no old number) The quasi-Newton solvers of a paired loop have no charge term, so
    they can end with |N-N_0| of about kappa times `tol` and the message of a slow loop.
    Not measured. `bug_audit_6.md`.
17. (no old number) Not measured on the card: the single-precision KPM loop at 25,000
    states, where the noise floor should make it raise. `mean_field_survey.md`.
18. (no old number) The reference of the nonunitarity test was re-recorded at nk=8,
    -0.00674967, far from converged in the mesh (-0.00059 at nk=12). The test compares
    two seeds, not the physics. `mean_field_survey.md`.

19. (no old number, found on 2 December 2026) Seventeen scripts of `examples/` raised
    on 2 December 2026, thirteen on 13 December and five on 14 December. The five were
    repaired the same day, so no row of `tests/examples/examples_status.tsv` is `fails`.
    Three stopped at the causality check of a lead at E=0 (`transport/N_TSC`,
    `bias_anomaly_T_dependence`, `bias_anomaly_2dTC`), where the Majorana state of the
    lead makes the surface Green's function grow like 1/delta. They take delta=1e-5, the
    smallest value that passes there: the zero-bias conductance of N_TSC is 3.991 at 1e-5
    and 3.990 at 1e-4 and 1e-3, and its fall with temperature agrees to four digits
    between 1e-5 and 1e-4. Two stopped at the check of the occupied manifold, since their
    BdG spectrum was gapless. `1d/phase_diagram_lutchin_wire` started its pairing axis at
    zero, a normal metal, and starts at 0.02 now: none of the 900 points raises, and Z2
    takes only 0 and 1. `2d/doped_ti_majorana` had `add_swave(0.0)` and takes a pairing
    of 0.1: the invariant is 1 up to mu of about 0.40, where the gap closes, and 0 above.
    The smoke test `tests/examples/test_examples_run.py` runs the 15 rows `smoke`, and
    with `PYQULA_FULL_SUITE=1` also the rows `run`, which took under 5 s. No test runs the
    rows `slow`, and 5 need dmrgpy, an environment variable or an input file.

22. (no old number, 5 December 2026) KPM is always sparse, a choice of the maintainer. The
    KPM DOS, the KPM density matrix and band energy (`kpmtk/densitymatrix_kpm.py`), the KPM
    LDOS map and the 0D and 1D site DOS build H(k) from a sparse copy of the Hamiltonian.
    Before, they built it dense at every k-point and converted it, and three routines of
    `dos.py` turned the Hamiltonian of the caller sparse in place. The results are the same
    bit for bit, except roundoff of 5e-15 where overlapping hoppings add in another order.
    On one cluster node the KPM DOS of an 1800-site honeycomb supercell at `nk=10` went from
    82 to 45 s. A 2-site cell at the default `nk=100` is about 20% slower (10.5 to 12.7 s on
    the workstation). The default `nk` of the KPM DOS then followed, also a choice of the
    maintainer: 100 for a cell of up to 4 sites, and ceil(100 (4/N)^(1/d)) for N sites,
    the same density of k-points per site (`dos.default_kpm_nk`). An 1800-site honeycomb
    cell gets 25 k-points instead of 10000. On the workstation the DOS per site of
    supercells of 18 to 1800 sites at this default agrees with the primitive cell to 2 to
    3% of its maximum, the noise of the comparison (1.7 to 3.6% at `nk=40`), and the
    1800-site cell takes 1 s instead of 44 s at `nk=40`. The default call took 44 minutes.
    The same rule sets the default mesh of the KPM LDOS, base 10 for `h.get_ldos()` and
    100 for `h.get_multildos()`. The maintainer left the KPM mean field out of the rule:
    it keeps `nk=8` for every cell, and a coarser default there would change the converged
    state of every supercell above 4 sites.
23. (no old number, 5 December 2026) The operators that are not linear. "ipr", the Berry
    operators and the velocity in 2D and 3D depend on the state they act on, and they were
    built with `linear=True`. The Fermi surface in `mode="full"` and the kdos in
    `mode="green"` applied them to the Green's function: on the honeycomb lattice "ipr"
    gave 100487 against 51.5 with the eigenstates, and 1545 against 5.79 for the kdos. They
    are now `linear=False`, the Fermi surface uses the eigenstates for them, and an
    operator that is not linear raises when it is applied to a matrix of several columns.
    The product with `*` in `transporttk/dos.py`, which for an operator with no matrix
    ("unfold", "ipr", the Berry operator) composed the two into an Operator, was repaired
    in 015559c0 the same day: `device_operator` takes the matrix of the operator and
    refuses one that has none. The LDOS routes, `green.py` and the BSE spectral weights were
    not run with an operator that is not linear; the guard covers them only where they
    call the operator on a matrix.
    Later the same day the Berry operator became linear at a fixed energy and works in the
    Green's-function modes again (`degenerate_operators.md`).
24. (no old number, 11 December 2026) Fixed the same day. `kondo_lattice_mean_field`
    with `conduction_electrons=` refused a valid system on the bond route when an f site
    appears in more than one Kondo pair. The number of conduction spin orbitals was
    `h1.intra.shape[0] - forb.size`, with one row of `forb` per pair, so an f orbital in
    two pairs was subtracted twice. Found on a ring of N moments with the two pairs (c_{m+1}, f_m) and (c_{m-1}, f_m) per
    moment: 4N spin orbitals and 2N pairs, so the count was 4N - 4N = 0 and the loop raised
    "between 0 and the 0 conduction spin orbitals". The bonds and their fields were already right, since every bond reads
    the f site of its own pair.

    The one-line fix of the report, `np.unique(forb).size`, would have let the loop run
    and given a wrong number without notice. The constraint was held per pair, so the
    loop added two multipliers lam on the same f orbital, the Newton search on the
    multipliers got two identical rows (a singular Hessian), and the f fermions were
    counted as Q times the number of pairs. On that ring the loop would have held
    nc0 + 2N fermions instead of nc0 + N, so N extra electrons in the conduction band,
    and the conduction count subtracted the f occupation of each moment twice. The fix
    puts the constraint on the moments, the distinct f sites in the order they first
    appear in `pairs`: lam, the occupation of the f fermions, the residual, the held total
    `ntot = nc0 + Q (number of moments)`, `forb`, the seed of lam and the result
    (`.local_occupation` and `.constraint_lambda`, one per moment) count each f site once,
    while `.conduction_occupation` and the fields stay one per pair and per bond. The
    form-factor route has one channel per moment by construction, so a repeated f site
    there is refused with a `ValueError`. With one pair per moment the result is the same
    bit for bit as before, checked on the periodic chain with an onsite J, the open chain
    with J on the two neighbors and the open p-wave chain, at `filling=`, `fermi=` and
    `conduction_electrons=`. The test `tests/kondolattice/test_kondolattice_shared_f_site.py`
    writes a ring of 6 moments in the two ways, one pair per moment with J on the two
    neighbors and two pairs per moment with J at the site of each pair, and asserts the
    same chemical potential, energy, fields and f occupations at 4.5 electrons, which
    covers the test the report proposed. Reported by a user project.

25. (no old number, 11 December 2026) The Hubbard bands of the Anderson lattice
    (`AndersonLatticeHamiltonian`, built the same day): the single-site slave rotor makes
    them as narrow as the heavy band, so since the night of the same day every Hubbard
    pole takes the width of the golden rule at its energy, the decay into the conduction
    electrons, a Lorentzian whose tails cross the Fermi level. What is left: the width
    is that of one orbital in the bare band, with no shift of the peaks, and the
    conduction electron does not see the Hubbard bands. The dynamical slave rotor of
    arXiv:cond-mat/0206571, tried as a DMFT solver the same night, gives both but loses
    the heavy band, so it was not built. `anderson_lattice.md`, "The width of the Hubbard
    bands from the golden rule", "The dynamical slave rotor, tried and not built" and
    "What is left".

27. (no old number, 12 December 2026, requested by a user project) A dispersive Hubbard
    band in `AndersonLatticeHamiltonian`. The symptom, measured by the user project on an
    open Anderson chain with an odd hybridization, U of a few times the hybridization and
    one hole: in matrix-product states the removal weight of an interior f orbital is
    one broad band that starts just below the Fermi level and runs down past -U/2, with
    a third to a half of it within a fraction of the hybridization of E_F. The
    single-site rotor puts the same weight in one hump at about -U/3, plus the
    quasiparticle peak at E_F, and the centroids of the two agree within about 20%. So
    the centroid is roughly right and the width is missing: `ff_incoherent` does not
    depend on k, meaning that an empty or doubly occupied f orbital does not propagate,
    and the golden-rule width of entry 25 broadens it in place without moving its top
    edge. What is asked: the spatial rotor correlations of Sec. IV of
    arXiv:cond-mat/0404334 (to be checked against the TeX), a rotor propagator
    G_X(k, i nu) with a dispersion, and the f Green function as the convolution
    G_f(k, w) = sum_q G_s(k - q) G_X(q) instead of the local product. In an Anderson
    lattice the rotor dispersion comes from two terms: the f hopping (`tff`), which gives
    a rotor hopping of order tff <s^dag s>, and the hybridization, which gives none at
    first order but a nonlocal rotor self-energy at second order through the conduction
    electrons, of order t^2 G_c G_s between two f orbitals. When tff is small the second
    is the one that matters, so the item is not done with the first alone. Gates: U = 0,
    the atomic limit, the sum rule of A_ff, the present result when the rotor dispersion
    is switched off, and the Hubbard model limit of the paper. The benchmark is an open
    Anderson chain against matrix-product states (dmrgpy, `submode="TASK"` or the sector
    spectral function) at two values of U: the top edge, the centroid and the width of
    the lower Hubbard band of an interior orbital, in real space and, on a ring, in k.
    The user project gives no parameters on purpose; the benchmark is generic.
    Tried on 12 December 2026 as a prototype and not built. The rotor propagator
    G = [D^-1 - lam' - K(z)]^-1, with D the local propagator of the exact rotor, K the
    coupling of the f hopping and the Lindhard function of second order, and lam' the
    multiplier of the sum rule, passes the gates (it is Eq. GX of the paper for free
    rotors). It was run against exact diagonalization of rings of 6 and open chains of 6
    and 7, with the onsite and the odd hybridization. In k on a ring of 6 at half filling
    the static couplings give a dispersion of the right sign. They recover 6 to 21% of what
    the centroid misses between k=0 and k=pi, tff chi alone 58% and 38%, and the full K(z)
    19 to 48%. The centroid at each k gets closer only at U=5. In the spectrum of one
    orbital, which is the symptom, the static couplings change the width by under 0.01,
    since they are at most 0.04 to 0.21 against a line width of 1.3 to 1.8. The nonlocal
    K(z) alone is not causal. The full K(z) changes one orbital only through its local
    blocks, the dynamical rotor of entry 25 with a constraint. It is closer in the top
    edge and farther in the width. The symptom is there on the generic chain. At U=3 the
    exact weight is one band from -0.45 down. At U=5 it has a peak of 25% at -0.43, 21%
    between -0.5 and -2.7, and 52% below -3. The mean field has little between its
    quasiparticle and its Hubbard band, at most 7% at U=5. What could be built is the
    static form as a keyword of the spectral function, for the dispersion in k; its
    periodic form was not prototyped. The reference with
    matrix-product states (dmrgpy, `submode="TASK"`, its pure Python backend) was run
    on open chains of 10 and 12 sites: at half filling the exact top edge, centroid and
    width of the chain of 7 are those of the longer chains to 0.01. Open: that reference
    with one hole at U=5, which is not converged at bond dimension 96. `anderson_lattice.md`, "The
    dispersive Hubbard band, tried and not built".

28. (no old number, 12 December 2026, requested by a user project) The dynamical spin
    correlator of the slave-rotor Anderson lattice. `AndersonLatticeHamiltonian` has only
    the spectral function; `KondoLatticeHamiltonian.get_moment_spinchi()` is the
    pseudofermion version and has no counterpart here. In the slave rotor the spin is
    carried by the spinons alone, S_f = s^dag sigma s / 2, since the rotor carries the
    charge, so the spin response of the f orbitals is the bubble of the spinon
    propagators of the converged mean field, with the hopping and hybridization already
    renormalized by X. It is not suppressed by Z, unlike A_ff: a decoupled orbital (Z = 0)
    keeps a free moment. What is asked:
    - `get_spinchi()` (or a name that follows `get_moment_spinchi`) for the f orbitals,
      the conduction orbitals and the cross terms, chi^{zz} and chi^{-+}, in the sign
      convention of the spin responses of the library.
    - The site-resolved local response chi_ii(w) of a finite cluster (0D, an open chain),
      which is the use case, as well as chi(q, w) in 1D to 3D.
    - The widths `gamma_c` and `gamma_f` of `rotor_spectral_function`, the spinon taking
      Z gamma_f, so that a response with a bath is consistent with the spectral function.
    - The zero-frequency weight of a degenerate spinon level (an odd number of electrons,
      a decoupled orbital), returned apart as a Curie weight rather than hidden in delta,
      since that weight is the free moment a substrate would screen.
    - The RPA dressing with a residual interaction U'(q), as in `momentchi.py`, optional.
    Gates: U = 0, where X = 1 and the result must equal `chitk.localspinchi` of the bare
    Hamiltonian; large U, where the spinon bands go to those of the Kondo lattice mean
    field with J = 8t^2/U and the response must go to `get_moment_spinchi()`; the atomic
    limit, a free spin 1/2; the local sum rule. Benchmark: the site-resolved
    S_zz(i, w) of an open Anderson chain with one hole against matrix-product states
    (dmrgpy `submode="TASK"`), in particular the zero-energy weight of each site and the
    first spin excitation. As in entry 27, no parameters of the user project are given.
    Built on 12 December 2026 as `h2.get_moment_spinchi()` of `AndersonLatticeHamiltonian`
    (`kondotk/spinonchi.py`): chi^zz and chi^{+-} of the f orbitals, the conduction
    orbitals and the cross terms, chi_ii(w) of a cluster and chi(q, w) in 1D to 3D, the
    widths with Z gamma_f on the spinon (exact for a flat bath, with digamma functions),
    the Curie weight apart, and the RPA dressing of chi^{+-} of the f orbitals through
    `momentchi`. The J of the large-U limit is 8t^2/U in the convention of the Kondo loop,
    as the entry says. The gates of U=0, of the trend 1/U at large U and of the sum rule
    pass. The atomic limit does not give a free spin 1/2: it gives the Curie weight 1/8
    and not 1/4, a property of the mean field, whose constraint holds on average, so the
    spinon level has the four states of two independent spins. Against exact
    diagonalization of open chains of 4 to 7 sites with one hole the mean field is off in
    three ways: the local moment of an f orbital is 0.125 against 0.19 to 0.22; the exact free moment of the hole sits in the middle of the chain, the mean
    field puts it nearer the ends with 4 times less weight; and the first spin excitation
    is about half of the exact one. What is left: longer chains, since dmrgpy agrees with
    the exact result at 6 sites but took 8.5 minutes per orbital on this machine.
    `anderson_lattice.md`, "The spin susceptibility".

30. (no old number, 14 December 2026) Left by the build of decisions 1, 3 and 4,
    `decisions_2026_12_14.md`.
    - With four BLAS threads and four numba threads the whole triangle `get_dm` is 2 to 4
      times slower than with one BLAS thread (0.91 s against 0.25 s at n=36, 1.26 s against
      0.46 s at n=72), likely the batched diagonalization oversubscribing the cores.
    - `add_pairing` on 800 dense sites takes 8.9 s (s-wave), against 1.8 s in entry 20;
      the time is not in the pairing weights.
    - A qtci loop rounds `nk` up to 2^R, so a normal state of such a loop has that mesh as
      its only allowed one, and the dressed grid sum can become expensive.
    - The figures `spin_rpa` and `spin_magnons` of the guide and the stored outputs of
      notebook 09 come from the old meshes; the numbers in the text are the same. The
      readings 1.25t along Gamma-K, the continuum edge 1.33t, 2.06t and the honeycomb
      moment 0.44 of the guide were not measured again on the new meshes.

## Pending decisions

None of the old list: the frequency grids of the pair route were settled by decision 3
below. Pushing the qutecipy patches upstream (entry 8, was item 12) is the maintainer's to do.

### Five decisions that settle most of the rest, 14 December 2026

The records were read on 14 December 2026 for every choice left to the maintainer. The
choices that the four rules of 1 December do not settle fall into five groups, where a
rule does not say how far it reaches or two rules point two ways. The maintainer decided
the five the same day, each with the recommended option. Decisions 1 to 4 were built the
same day and merged (63e1399d, 0bad1d55, d8b74d42, 85d97c8c), `decisions_2026_12_14.md`.
Decision 5 leaves its methods until a user project asks.

1. **The third rule reaches the k-mesh and the record of the loop.** A dressed response
   takes `nk` and the integration from the loop by default and refuses another `nk`, and
   the record says what the state is (a condensate or not, an energy cut or not) rather
   than the name of its loop. This settles the three questions of entry 29 (a magnet read
   on another mesh loses its Goldstone mode, a superconductor read with another `nk` is
   served, a Nambu loop without a condensate keeps its record), the ultracell without a
   cut refused by its name (`nambu_generalized_rpa.md`), and `moment_spinchi` of the
   Kondo lattice, which reads the temperature of the loop instead of T=delta
   (`bug_audit_12.md`).
2. **A mean-field loop returns the stationary point its guess leads to.** The 66-state
   flake has a symmetric state and a broken state below it, and both engines hold both.
   The loop is not pushed off a saddle and does not check the curvature; the docstrings
   and the guide say that the state follows the guess, and every comparison between
   engines starts from a broken guess on a stable state. This settles entries 1 and 9,
   and the magnon test of entry 15 moves to a stable ferromagnet.
3. **A repair that changes a sign or a number users get today goes in.** The guide and
   the docstrings then describe the code as it is, with no line about the old behaviour
   (the maintainer, the same day: "the guide should reflect the code as it is, no legacy
   things"). This settles the handedness of
   `target_angle_volume`, which becomes right-handed and so flips `get_chern` on
   `honeycomb_lattice(n)` for n=4, 7, 9, 13 and on twisted bilayers
   (`internal_consistency.md`), `Geometry.shift` repaired together with mode "th" of the
   decorated Hamiltonian (finding 45 of `bug_audit_12.md`), and the frequency grids of
   the pair route, which start at zero (entry 14).
4. **A choice that changes only the speed is the code's, with no question.** The code
   picks the route from a cost measured at four threads, with no new keyword, and an
   internal reshape or an optional keyword that keeps today's output goes in without
   asking. This settles the branch on the number of directions of the triangle `get_dm`
   (`bug_audit_7.md`), the route of the response in time against the pair loop
   (`qtci_response_functions.md`), the default `shift=0.1` of the BSE preconditioner
   (`bse_excitons.md`), the pairing registry evaluated on arrays (entry 20) and
   `cutoff=` in `add_tensor` (entry 21).
5. **The lattice side lives in pyqula, the many-body solver outside.** pyqula holds the
   self-consistency, A(k, w) and the responses, and calls a solver of dmrgpy or qutecipy
   as an optional dependency; each method is built when a user project asks for it. This
   settles entries 25 and 27, `dmft_anderson_lattice.md` (the NRG of dmrgpy as the
   solver), stages 2 and 3 of `qtt_matrix_integration.md` and stage 1 of
   `qtci_response_functions.md`, which wait for a request.

Left outside the five: the single-precision KPM loop on the card (double precision as
the default, or a refusal of a `tol` below the floor, `mean_field_survey.md`), the four
choices of `user_guide_pedagogy.md` and the qutecipy push. Entries 2, 5, 6, 10, 11, 13,
16 and 17, the two failing tests of the merged branch and the reference with
matrix-product states at U=5 need a run or a diagnosis, not a decision. The examples of
entry 19 each need parameters, which an agent can choose.

## Closed

One line per closed entry: what it was, how it ended, the commit, the date and the
record that holds the details. The old item number is given where there was one.

- The fractional charge of a finite system: closed in the session of 29 November 2026.
  `sparse_kpm_mean_field.md`.
- The 2D embedding default and its k-mesh: closed in the session of 29 November 2026.
  Finding 78 of `bug_audit_9.md`.
- The ten kappa findings: closed in the session of 29 November 2026. `bug_audit_10.md`.
- The convergence check of a dense mean field, which grew weaker with the size: closed
  on 30 November 2026. `mean_field_survey.md`.
- The `MF.pkl` read by default: closed on 30 November 2026. `mean_field_survey.md`.
- The SCF code with no caller: closed on 30 November 2026. `mean_field_survey.md`.
- (was item 1) `real_space_chern` on a Chern superconductor, 0.247 against -2 and 3.74
  against 4: settled on 1 December 2026 as the finite size of small islands with a small
  gap, no code change. `bug_audit_6.md`, "Left for the next sweep".
- (was item 1) `real_space_chern(operator=)` with an operator that does not commute with
  H: refuses beyond a tolerance, by the rules, built on 1 December 2026.
  `bug_audit_6.md`.
- (was item 2) The default SHG source kernel on nearly flat bands, 5e-9 of the peak at
  delta=1e-6: repaired on 1 December 2026 (697a8e48), with the energy bins and the
  Newton-table split of `kubosimplex.py`, 1.75 to 2.1 times the old time, so the
  default. `qtci_shg.md`, `bug_audit_7.md`.
- (was item 3) The qtci mean-field density matrix under a constant onsite shift:
  repaired on 30 November 2026, band energies centred and scaled as one family
  (1948f978), flat bands set to their middle (fd1e8a2b). `qtci_dos_green.md`,
  `bug_audit_7.md`.
- (was item 4) A partial diagonalization that misses copies of a degenerate level:
  repaired on 29 November 2026 by stage 1 of `krylov_eigensolver.md`, every Hermitian
  site through `algebra.partial_eigh` with a completeness check. Stage 2, an opt-in block
  solver, is built, and ARPACK stays the default (decided 30 November).
- (was item 4) `Heterostructure.copy()` of a 2D junction read the coupling of the
  original: repaired in c6311cb2 on 30 November 2026. `bug_audit_10.md`, finding 1.
- (was item 4) The kappa of the superconducting tip in
  `documentation/guide/transport.md`: recomputed in 64cd8ccf on 30 November 2026, and
  again on 1 December after the Keldysh read at the biased bond. `bug_audit_11.md`, "The
  values of the guide on the superconducting tip".
- (was item 4) `get_fermi4filling_kpm` called alone, up to 0.5 electrons off: repaired in
  f2825722 and bounded in fd1e8a2b on 30 November 2026. `sparse_kpm_mean_field.md`.
- (was item 4) `constraints=["no_magnetism"]` and its variants kept the spin part of the
  bonds between sites: repaired in 8f2ba936 in the night of 30 November 2026, every spin
  block projected. `overnight_2026_12_01.md`.
- (was item 4) The exact paired mean field at a filling held 0.516 electrons for 0.4 on
  a coarse mesh: repaired on 1 December 2026 by a window of the compressibility that
  widens while both Fermi searches land on one level (facc6589). Later that day the
  threshold became max(1e-6, 10 T), and a level that holds the widest window or a shell
  split by about 1e-5 now raises. `bug_audit_6.md`, "The checks of 1 December 2026".
- (was item 11) The Green's function cache of `LocalProbe`: bounded by `gf_cache_bytes`
  (2 GB) in 23caa13d on 30 November 2026. `bug_audit_9.md`, #1.
- (was item 13) The degeneracy tolerance of the projection gauge of the BSE: decided and
  built on 1 December 2026, it groups at 1e-6 like `bsetk/pairbasis.py`, with no new
  keyword. `bug_audit_5.md`.
- (was item 14) The real-axis k-mesh rule of a 2D embedding: decided on 1 December 2026
  to stay, `"adaptive"` is the default and the two mesh modes are opt-in.
  `bug_audit_9.md`, #78.
- (was item 16) A fractional state read at T close to zero lost its fraction: decided and
  built on 1 December 2026. The readouts, TDHF, `set_filling` and the BdG start read the
  occupations of the loop, and the TDHF pair basis refuses a partly filled level.
  `sparse_kpm_mean_field.md`.
- (was item 17) The KPM loop checked the field and the filling with one `tol`: repaired
  on 1 December 2026 (15bf120a), the charge is held to `tol` in total. The convergence
  contract extends this to the exact and paired engines. `mean_field_survey.md`.
- (was item 18) The checks of `bug_audit_6.md` and `bug_audit_5.md` never run: run on
  1 December 2026 against independent oracles, all of them but the quantics solver at
  $n_k=32$ (entry 10). Everything agrees except the three cases repaired below. Both
  records, "The checks of 1 December 2026".
- (was item 18) The iterative BSE solver stalled on a dense cluster: repaired on
  1 December 2026, its LOBPCG restarts double in length (a6d79908). `bug_audit_5.md`.
- (was item 18) The single-precision products on the card ran in TF32: repaired on
  1 December 2026 with `Precision.HIGHEST` in the screening, the density matrix, the spin
  response and the Bloch sum (500ada97, 2a12d25b, 718a901d). `gpu.py` also sets
  `jax_default_matmul_precision="highest"`, decided and built the same day and checked
  on the card. `bug_audit_6.md`, `kpm_excitonic_optics.md`.
- (was item 18) The velocity of a Nambu Hamiltonian in 2D and 3D: refused in its own
  name since 1 December 2026 (553d9bf7). `bug_audit_6.md`.
- (was item 18) The promise of `get_mean_field_hamiltonian(V=W.get_dict())`: dropped from
  the texts, decided on 1 December 2026. `overnight_2026_12_01.md`, "Decided".
- (was item 18) The default `delta=1e-2` of the embedded density matrix, an error of
  about 0.2 `delta`: decided by Fable on 1 December 2026, the default stays and `get_dm`
  adds the two vertical ends of the contour (43f4b217), 2e-6 to 5e-6. With a self-energy
  the ends are taken to second order at no extra cost, 1.6e-7 to 2.6e-7.
  `bug_audit_6.md`.
- A full time-reversal projection of the mean field: decided and built on 1 December
  2026 as the constraint `"time_reversal"`, also on a Nambu mean field, where it keeps
  the real part of the pairing. `mean_field_survey.md`.
- A central state coupled to nothing in the dense Floquet inversion: a regulator
  i 1e-12 on the central blocks, decided and built on 1 December 2026. `bug_audit_11.md`.
- The TDHF magnons and the gapped mode of a ferrimagnet: `channel=` decided and built on
  1 December 2026, "acoustic" by default, "exchange", "both" and "all"; "auto" and
  "spinflip" are refused with their replacement. `magnons_tdhf.md`.
- The pair-basis route of the magnons: decided in the afternoon of 1 December 2026 and
  built (ed79d1d3), the same four names and default as the TDHF magnons, so the default
  of `method="pair"` moves to the acoustic sector. `magnons_tdhf.md`.
- `align_magnetism` and `generate_spin_spiral` on a Hamiltonian with recorded exchange
  channels: they refuse intersite or anisotropic channels, by the rules, built on
  1 December 2026. `magnons_tdhf.md`.
- The sign of `pointgroup.spin_matrix` at exactly pi: fixed on 1 December 2026 by the
  axis with its first nonzero component positive. `bug_audit_11.md`.
- The 1/T roundoff of the dressed spin response on a partly filled level: it reads the
  occupations of the loop since 1 December 2026. Measured on the merged code, a shift of
  h by 1e-13 moves the summed trace 107.320561 by 0.02 to 0.17 eps/T relative (1e-3
  before). `sparse_kpm_mean_field.md`.
- The k-space `chern(operator=)` with an operator that does not commute with H: decided
  in the afternoon of 1 December 2026, no check, and the docstrings say it gives the
  operator-weighted Berry curvature, not quantized (b0a061ad). The valley Chern number of
  `examples/2d/valley_chern` is the case. `bug_audit_6.md`.
- A callable self-energy that reads only `energy=`: decided in the afternoon of
  1 December 2026 and built (ecf31ddd, eb8e97cd), it gets z + i `delta`, the height of
  the G0 it is added to. One that names `delta` keeps energy=z, delta=delta.
  `bug_audit_6.md`.
- The convergence contract of the mean-field loops: decided and built on 1 December 2026
  (2ca2ddf2). A loop is converged when its field changes by less than `tol` and
  $|N-N_0|<$ `tol` in total, in the exact, KPM and paired engines, and otherwise it
  raises `MeanFieldConvergenceError` naming what held it. A KPM loop of a Nambu
  Hamiltonian at a filling raises and asks for `fermi=`. `mean_field_survey.md`, "The
  convergence contract, 1 December 2026".
- A paired shell split by about 1e-4: closed by the convergence contract on 1 December
  2026, it raises with the shell named (0.5104 for 0.4). `bug_audit_6.md`.
- The KPM loop in single precision on the card: closed by the convergence contract on
  1 December 2026. Single precision stays the default, and a charge that stays off while
  the field is at rest for 10 iterations raises and names `kpm_prec="double"`.
  `mean_field_survey.md`.
- A loop at T=0 with a fractional count: closed by the convergence contract on
  1 December 2026, it raises and asks for T>0. `sparse_kpm_mean_field.md`,
  `mean_field_survey.md`.
- (was item 24) `specialhamiltonian.NbSe2(cdw=...)` passing `angle=` to `cnpot()`: fixed on
  6 December 2026, `k=1` and no rotation give the CDW of July 2021 to 6e-15. Item 1 of
  `bugs_from_quantum_lattice.md`.
- (was item 25) The KPM DOS projector check on a `dia_matrix`: fixed on 6 December 2026,
  a sparse operator goes through csr. Item 2 of `bugs_from_quantum_lattice.md`.
- (was item 26) The KPM DOS of the zero operator reported a scale failure: fixed on
  6 December 2026, it is zero, as with ED. Item 3 of `bugs_from_quantum_lattice.md`.
- (was item 27) The empty bulk projector of two layers or two rows: refused since
  6 December 2026, by the choice of the maintainer; the surface operator stays every site.
  Item 3b of `bugs_from_quantum_lattice.md`.
- (was item 28) Bands colored by the Berry operator on a degenerate level: fixed on
  6 December 2026 in the sparse Berry operator, which returned an `Operator` for a block of
  columns. Item 4 of `bugs_from_quantum_lattice.md`.
- (was item 29) The site operator of a Nambu Hamiltonian: the projector on the whole site
  since 6 December 2026, by the choice of the maintainer, with `sector="electron"`. Item 6
  of `bugs_from_quantum_lattice.md`.
- (was item 30) The refusal of the Green-function DOS of a 0d island names ED and KPM, and
  the sparse multildos takes `num_bands=None`: fixed on 6 December 2026. Items 5 and 7 of
  `bugs_from_quantum_lattice.md`.
- (no old number) A Kondo or Anderson lattice with Hubbard bands, requested by a user project: built on 11 December 2026 as the single-site slave-rotor mean
  field, with J = 8t^2/U at large U (the request said 4). What it leaves is entry 25.
  `anderson_lattice.md`.
- (was item 26) A hopping between f orbitals in `AndersonLatticeHamiltonian`, requested by a user project: built on the night of 11 December 2026 as `tff=`, the
  spinons hop with tff conj(X_i) X_j, so the gap of a chain with an odd hybridization at k = 0 and pi is of order Z tff. A failure at half filling was the field
  decaying below the Kondo threshold, which the loop now names. `anderson_lattice.md`,
  "The f hopping" and "A field that decays".
- (no old number) The default frequency grids of the pair route below zero (entry 14):
  they start at zero since d633ef1d, decided on 14 December 2026 (decision 3).
  `decisions_2026_12_14.md`.
- (no old number) The pairing registry evaluated pair by pair (entry 20): on arrays of
  pairs since 4a892ee5, 14 December 2026, the same Hamiltonians bit for bit and 2.6 to 4
  times faster on 3200 sites. `decisions_2026_12_14.md`.
- (no old number) No cutoff in the classical `add_tensor` and `add_tensor_2d` (entry 21):
  `cutoff=` since e5e1a14e, 14 December 2026. `decisions_2026_12_14.md`.
- (was item 15) The exact mean field on the 66-state flake that seemed to stall: slow and
  not stalled, along a soft mode toward the broken state (diagnosed 14 December 2026,
  `sparse_kpm_mean_field.md`). Which state a loop returns follows its guess, by decision 2
  of the same day, and the docstrings and the guide say so (85d97c8c).
  `decisions_2026_12_14.md`.
- (no old number) `test_local_occupation_is_one_nonuniform_supercell`, failing on D22 since
  at least 1cd646e1 with 1.08e-6 above tol=1e-6: repaired on 17 December 2026 in the Kondo
  loop. After the residual met tol (9.7e-7) the loop took one linear step, which along a
  slow mode of the linear map raised it to 1.08e-6, and it stopped unconverged; the
  accelerated steps from the same point reach 6.4e-8 and 7.6e-10. The loop now goes on
  from the accepted point when that step leaves the tol, and a loop that converged
  before gives the same result bit for bit (`scftk/kondolattice.py`).
- (no old number) Four items of entry 30, closed on 17 December 2026: the cell of
  `twisted_multimultilayer` with the first layer rotated (repaired), mode "tri" of
  `decorated_triangular` (removed), the mesh and the temperature of
  `get_cotunneling_didv` and the mesh of the spinon saddle (from the loop by default,
  another one kept), and the trace of `tbg_frustrated` (no bug) and of `berry_map_tbg`,
  which found the valley Berry density in the wrong gauge (repaired).
  `decisions_2026_12_14.md`, "The leftovers of entry 30, 17 December 2026".
- (no old number) The magnon test on an unstable ferromagnet (entry 15): the fixture is the
  chain with U=10 and J1=-1 at half filling since b4dce8ab, 14 December 2026, stable on the
  whole path. `decisions_2026_12_14.md`.
