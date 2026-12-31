# future_development

Maintainer-facing roadmaps for work that is planned, partially done, or
scoped-but-not-started. These are notes to a future implementer (human or
Claude), not user documentation: user-facing behaviour belongs in the
user guide (the website pages under `documentation/guide/`) and `README.md`.

A document here should say what exists today, what is missing, what was
already measured or ruled out, and what the next decision point is, so that
picking the work up again does not mean re-deriving conclusions that were
already reached once.

- [`open_items.md`](open_items.md): one list of everything the records below
  leave open, most important first: wrong numbers, performance, smaller items
  and checks never run, each pointing to the record with the measurements. It
  also holds the four rules that settle a decision without asking, and its
  closed entries are one line each at the end. Start here when choosing what
  to work on next.

## Audit sweeps

- [`bug_audit.md`](bug_audit.md): the first sweep, four lenses over the package.
  All closed; it lists the areas it did not cover.
- [`bug_audit_2.md`](bug_audit_2.md): the second sweep, on the areas the first left out.
  76 of 80 fixed, four are decisions. Read its user-visible changes before upgrading.
- [`bug_audit_2_reproductions.md`](bug_audit_2_reproductions.md): the scripts behind the
  second sweep, kept as evidence. They print numbers and assert nothing.
- [`bug_audit_3.md`](bug_audit_3.md): the jax SCF solvers, the 3D superfluid weight, the qtci
  SCF backend, Broyden mixing, the per-site filling. All closed; two changes are breaking.
- [`bug_audit_4.md`](bug_audit_4.md): the superconductivity routines and the Nambu space.
  All closed. Read its user-visible changes before upgrading, three are breaking.
- [`bug_audit_5.md`](bug_audit_5.md): the KPM mean field, the density-matrix backends and
  their users, the BSE package. All closed. Read its user-visible changes before upgrading.
- [`bug_audit_6.md`](bug_audit_6.md): the leftovers of the fifth sweep (KPM Fermi count,
  embedding self-energies, velocities). All closed. Holds the decisions of 1 December 2026.
  Read its user-visible changes before upgrading.
- [`bug_audit_7.md`](bug_audit_7.md): a reading, without running, of the commits of 4 to 13
  November 2026. Repaired; a few small items open, listed at its end.
- [`bug_audit_8.md`](bug_audit_8.md): the ultracell, the two mean-field engines, the classical
  couplings, the Kondo lattice, KPM. All closed; Kondo density-matrix entries left out
  by decision.
- [`bug_audit_9.md`](bug_audit_9.md): 2D junctions and dI/dV, the embedding, pairing builders,
  supercells. Bugs closed, small items open. Its second repair pass lists breaking changes.
- [`bug_audit_10.md`](bug_audit_10.md): the Andreev ratio kappa (`transporttk/kappa.py`,
  `kappa_jax.py`). All closed; read its user-visible changes.
- [`bug_audit_11.md`](bug_audit_11.md): `chitk/simplexchi.py`, `chitk/responsewinding.py`,
  `keldyshtk/` and the Keldysh current. All fixed; failing chi tests traced in "Seen and left".
- [`bug_audit_12.md`](bug_audit_12.md): fifteen areas read on 13 December 2026 for bugs and
  optimizations, each case stated with its inputs. 95 of 96 findings confirmed by a second
  agent, one already recorded. The 25 wrong numbers are repaired; its "Repairs" lists the
  changes users will see and what is left open. The optimizations are timed in its tables.
- [`bug_audit_13.md`](bug_audit_13.md): the eigensolver layer, read on 18 December 2026
  (`algebra.py`, `algebratk/krylov.py`, `dacp.py`, `chebfilter.py`, `htk/eigenvectors.py`
  and the call sites of `partial_eigh`). 17 findings, 16 repaired the same day, among them
  seven wrong numbers; read its user-visible changes. Open: entry 31 of `open_items.md`.
- [`bug_audit_14.md`](bug_audit_14.md): most of the package read again on 23 December 2026, by
  area and by property (two routes to one number, invariances, the state a Hamiltonian
  carries, kinds of input), for bugs and for speed. It starts with the dense eigensolver,
  which could return one state of a degenerate level twice. "What users will see" lists the
  numbers that change and the calls that raise. Open: its "What stays open", entry 32 of
  `open_items.md`.
- [`bug_audit_15.md`](bug_audit_15.md): 24 December 2026, wrong numbers, speed, and the
  combinations of features that could work and did not (Nambu and spinful, 3D, one number of
  k-points per direction, hoppings of any range in junctions, Wannier functions of a
  superconductor). "What users will see" lists the numbers that change and the calls that
  raise. Open: its "What stays open", entry 33 of `open_items.md`.
- [`bug_audit_16.md`](bug_audit_16.md): 24 December 2026, what the fifteenth sweep left open, the
  random numbers of a seed, the tunneling routines, the device paths on the CPU backend of jax,
  more missing combinations (supercells of Kondo lattices, 3D, Nambu), the special
  Hamiltonians, labeled k-paths and the superfluid weight. "What users will see" lists the
  numbers that change and the calls that raise. Open: its "What stays open", entry 34 of `open_items.md`.
- [`bug_audit_17.md`](bug_audit_17.md): 24 December 2026, twenty areas read for wrong numbers and
  every candidate checked by a second reader. 99 findings, all closed on 25 December. "What users will see"
  lists the numbers that change and the calls that raise. Open: its "What stays open", entry 36 of `open_items.md`.
- [`bug_audit_18.md`](bug_audit_18.md): 25 December 2026, three rounds of search and repair, the third one by kinds of
  input (Nambu, sparse, supercells, units of energy, orbitals per site, non-Hermitian) and by the snippets of the
  guide and the examples. 158 findings, none refuted, all closed the same day. "What users will see" lists the numbers that
  change and the calls that raise. Open: its "What stays open", entry 37 of `open_items.md`.
- [`bug_audit_19.md`](bug_audit_19.md): 27 December 2026, what the eighteenth sweep left open, and three searches (topology
  and model builders, the responses, the order of operations). 64 findings, all repaired but one, which is repaired in
  part. "What users will see" lists the numbers that change, the calls that raise and the calls that are slower, and
  "Choices, with their reasons" the decisions taken. Open: its "What stays open", entry 38 of `open_items.md`.
- [`bug_audit_20.md`](bug_audit_20.md): 27 December 2026, a hunt with fifty readers over the whole package, after the
  nineteenth sweep. 29 findings and two defaults, all repaired. "What users will see" lists the default numbers that
  change, the calls that raise and the calls that are slower. Open: its "What stays open", entry 39 of `open_items.md`.
- [`bug_audit_21.md`](bug_audit_21.md): 31 December 2026, the default k-meshes, the units of energy, the results that the
  rounding decided, and the functions that nothing had called. "What users will see" lists the numbers that change and the
  calls that raise. Open: its "What stays open", entry 41 of `open_items.md`.
- [`overnight_2026_12_01.md`](overnight_2026_12_01.md): the night of 30 November on
  `open_items.md`. Open: the paired charge at finite T of the Fermi search, the contour ends.
- [`decisions_2026_12_14.md`](decisions_2026_12_14.md): what was built for decisions 1 to 4
  of 14 December 2026: the k-mesh and the record of the loop in the dressed responses,
  the right-handed supercells, the shift of a periodic geometry, the pair-route grids from
  zero, four speed choices with their timings, and the loop that follows its guess. Open:
  entry 30 of `open_items.md`.
- [`audit_open_decisions.md`](audit_open_decisions.md): what the second sweep did not fix, all
  decided. Holds the decisions on jax double precision in `gpu.py` and on `write=`.
- [`test_suite_reduction.md`](test_suite_reduction.md): the cut of the suite from 6106 to 1272
  tests on 5 December 2026, how tests were sorted, what is left untested on purpose. Open:
  2D and 3D Kondo tunneling tests, the degenerate-basis regression of 015559c0.
- [`bugs_from_quantum_lattice.md`](bugs_from_quantum_lattice.md): seven bugs a click sweep of
  the Quantum Lattice interface found on 6 December 2026 (NbSe2 with a CDW, the KPM DOS on a
  sparse or zero operator, the empty bulk of two layers, Berry-colored bands on a degenerate
  spectrum, the Nambu site operator, the sparse multildos). All fixed on 6 December 2026,
  none stays open; `quantum_lattice_repros.py` reproduces the old failures and now passes.
  Two more of 28 December 2026, the mesh of `full_bz=True` and the class of the error of a
  closed gap, are fixed too.

## Mean field, KPM and eigensolvers

- [`gpu_kpm_mean_field.md`](gpu_kpm_mean_field.md): the KPM mean field on the device, one block
  recursion over columns and k-points. Built; what is open is listed at its end.
- [`gpu_candidates_survey.md`](gpu_candidates_survey.md): which parts not yet on the device
  would gain from it on the workstation card, a reading survey of 16 December 2026. Nothing
  built. Proposed for a measurement: the BSE solve in single precision, the fused density matrix
  for the normal-state mean field, one large eigh on the switch, the local spin response of the
  Kondo lattice; and the CPU loops to batch first.
- [`sparse_kpm_mean_field.md`](sparse_kpm_mean_field.md): the KPM mean field linear in the
  number of sites, to 10^5 sites, with the KPM LDOS and Chern marker. All four steps built.
  Open: a truncation error estimate, single-precision doubling, and the readout of the
  Hamiltonian of a sparse loop on a large metal, whose window of levels is not built (the
  second KPM fixed point, diagnosed on 14 December 2026; the cycle of the lagged Fermi level
  and the sparse readout otherwise repaired on 17 December 2026).
- [`mean_field_survey.md`](mean_field_survey.md): the convergence check of the mean field, now
  per site (`mean_field_tolerance_probe.py`), and the speed of the loops: the default `mix`
  against the iteration count, why Anderson mixing finds the nonmagnetic saddle, and the
  soft modes behind the examples that do not converge, and the cost of one iteration (4 to
  14 times cheaper on small cells), and `collinear=True`, which diagonalizes each spin
  alone and cannot leave the collinear states, and the sparse storage of the exact loop
  from 256 states on (1.5 to 2.4 times cheaper on islands). Recorded as options, not built:
  the collinear route and the sparse storage for a Nambu state, a stability test at the end
  of a collinear loop, a collinear state along another axis.
- [`loop_state.md`](loop_state.md): a dressed response refuses a Hamiltonian that got a new term after
  its mean-field loop, by the levels on the mesh of the loop. Built on 29 December 2026. Open: the
  excitons, the record of the loop as one object.
- [`tetrahedron_density_matrix.md`](tetrahedron_density_matrix.md): the triangle and tetrahedron
  density matrix, and the qtci mean field on its weights. Built, BdG included.
  Open: the finite-T Fermi target, VJinteraction with the triangle, gapless paired shells.
- [`simplex_fermi_search.md`](simplex_fermi_search.md): the Fermi search of the triangle and
  tetrahedron integration, `fermi_from_energies`, a safeguarded Newton step. Built.
- [`ultra_long_range.md`](ultra_long_range.md): the ultracell, `h.get_ultracell()`, the method of
  arXiv:2008.12573. Roadmap, stages 1 to 3 built. Open: stage 4, a KPM LDOS, some cuts.
- [`fermi_surface.md`](fermi_surface.md): the Fermi surface as one method, `fermi_weights`, with
  a batched operator path and a list of energies. Built. Open: swarmfs, a 3D cut, sharp contours.
- [`krylov_eigensolver.md`](krylov_eigensolver.md): the Krylov eigensolver and the check of
  `algebra.partial_eigh`. Stages 0 to 2, 4 and 5 (`solver="dacp"`, two Chebyshev expansions, for
  hundreds of states) built; ARPACK with the check stays the default. Open: few states next to
  flat levels, k above 1000, ARPACK at 1e5, a GPU version of stage 5.
- [`method_combinations.md`](method_combinations.md): three pairings of existing pieces. The
  real-space TDHF (`bsetk/realspace.py`) is built (`realspace_tdhf_measure.py`), two are plans.
- [`qtt_matrix_integration.md`](qtt_matrix_integration.md): quantics integration of matrices
  sharp in the zone. Measured (`qtt_matrix_integration_probe.py`), nothing built.
  Holds a three-stage plan and the decisions left to the maintainer.

## Responses, optics, topology and Kondo

- [`bse_excitons.md`](bse_excitons.md): Bethe-Salpeter excitons, the solvers, the quantics route
  and the GPU polarizability. Roadmap; open items in "Left undone" and, for the GPU part,
  in "What is still open".
- [`gpu_rpa_spin_response.md`](gpu_rpa_spin_response.md): the jax Lindhard kernel of the spin
  response, site and pair basis. Built. Open: a run at N=100, a newer card.
- [`magnons_screening.md`](magnons_screening.md): why the screened interaction must not enter the
  magnon RPA kernel alone. Settled by Goldstone measurements.
- [`magnons_tdhf.md`](magnons_tdhf.md): the three magnon routes and their spin channels.
  Open: the negative-frequency grid of the pair basis, for the maintainer to confirm.
- [`nambu_generalized_rpa.md`](nambu_generalized_rpa.md): the dressed response of an onsite
  $U$ in the channels of its mean field, the charge and the spin together, and the onsite
  pairing of a superconductor. Built, the normal state included, and the response of a loop
  that held its filling (the number of electrons is held at q=0). A superconductor from a loop
  of `"triangle"` or `"kpm"` is refused, since its charge is not conserved on the grid sum of
  the response; a gap set by hand is served. Open: the pole finders on a superconductor
  (refused), the bare response on the weights of such a loop, the ultracell without a cut and
  a gap set by hand after a Nambu loop without a condensate (both refused), the mesh of the
  loop for the Goldstone mode of a normal magnet,
  bonds, half filling, the spin kernels of the magnon Chern numbers,
  a filling per site.
- [`kpm_excitonic_optics.md`](kpm_excitonic_optics.md): the Chebyshev resolvent of the excitonic
  optics, `method="kpm"`. Built. Open: non-Tamm-Dancoff absorption, position on the device.
- [`second_harmonic_generation.md`](second_harmonic_generation.md): the SHG conductivity in the
  velocity gauge, and excitonic SHG. Open: TMD interlayer couplings, the triangle in 3D.
- [`nonlinear_response.md`](nonlinear_response.md): the nonlinear dc response, Berry curvature
  dipole, shift and injection currents. Built; open items listed, among them tau^2 terms.
- [`long_scattering_regions.md`](long_scattering_regions.md): conductance linear in the length of
  the scattering region, supercells cut into lead cells, the lead cache and its eviction, what
  the unitarity fix of the S-matrix buys, the E=0 failure on leads with an end state. Built.
  Open: supercell leads are not reduced, the cache is per process.
- [`sancho_rubio_decimation.md`](sancho_rubio_decimation.md): the decimation of a 1D lead, numba
  by default, one default broadening, divergence judged by the Dyson check. Built. Open: the
  compile cost on a read-only install, leads of dimension 64 and above.
- [`nonlinear_spin_transport.md`](nonlinear_spin_transport.md): the X-wave nonlinear Drude spin
  conductivity. Built; the thermal channel is unbuilt on purpose, the paper does not reproduce.
- [`qtci_optical_response.md`](qtci_optical_response.md): triangle, tetrahedron and qtci
  k-integration of the optical conductivity. Open: many bands, metals, qtci in 3D.
- [`triangle_anomalous_hall.md`](triangle_anomalous_hall.md): the anomalous Hall conductivity of
  metals, `h.get_anomalous_hall_conductivity()`. Built. Open: band crossings and qtci.
- [`chi_grid_kernel.md`](chi_grid_kernel.md): review of chi and the RPA, and the batched grid
  kernel with the shared mesh under a 2 GB budget. Built. Open: the pair-basis k loop, the GPU path.
- [`qtci_response_functions.md`](qtci_response_functions.md): quantics trains of the
  response in $(\omega,k,q)$, in one train and in patches, measured and closed
  (`qtci_response_probe.py`). Holds the plan
  of the dense route in real space and time: the local response without pairs of k-points,
  every $q$ of the mesh at once. Nothing built.
- [`tetrahedron_susceptibility.md`](tetrahedron_susceptibility.md): the triangle susceptibility
  of `chiAB_q` and the RPA. Built. Open: a high-T hybrid, the pair-basis route.
  `chi_simplex_basis.py` is the prototype of a basis per simplex for crossing bands.
- [`qtci_shg.md`](qtci_shg.md): triangle and qtci k-integration of the SHG. Built.
  Open: qtci for many bands, metals, 3D, the timing of the source kernel up to `nk=1024`.
- [`kpm_optical_conductivity.md`](kpm_optical_conductivity.md): the KPM Kubo conductivity,
  dielectric function and `h.get_kpm_chi()`, and its device kernel. Built. Open: the SHG, the
  single-shot route on the GPU.
- [`chebyshev_methods.md`](chebyshev_methods.md): Chebyshev methods of seven papers against the
  package, and the periodic Peierls gauge. Open: the disorder self-energy, random twists.
- [`qtci_dos_green.md`](qtci_dos_green.md): triangle, tetrahedron and qtci DOS, LDOS and bulk
  Green's function in 2D and 3D. Built. Open: cost per energy, band crossings, qtci in 3D.
- [`qtci_screening.md`](qtci_screening.md): where a tensor cross interpolation can still help, after
  the update of qutecipy of 24 December 2026. No default route becomes faster. Built: the qtci Chern
  number on a train and the qtci Fermi surface. Open: lost pockets below eight mesh points.
- [`symmetric_wannier.md`](symmetric_wannier.md): Wannier functions that obey a symmetry group exactly,
  time reversal included, and the quartic spread (arXiv:2612.38492). Built, with the numbers against the
  paper. Open: orbitals with angular momentum, Nambu, glides, the hopping cells of the other calls.
- [`topological_invariants.md`](topological_invariants.md): the invariants the package has and
  lacks, and what was built from the survey. Roadmap; each section ends with what is left.
- [`unfolding.md`](unfolding.md): `operator="unfold"` in every mode, and the KPM unfolding.
  Repaired. Open: an MPO route on 10^7 sites. Read its user-visible changes.
- [`spinon_response.md`](spinon_response.md): the dynamical spin response of the spinon mean
  field, for about 200 sites, and the batched pair sum of 11 December 2026 (the local
  response of a small cell 100 to 250 times faster). Open: `q=None` in 3D, and the
  extensions in "Not built" (constraint projection, Z2 ansatz, Schwinger bosons).
- [`kondo_tunneling.md`](kondo_tunneling.md): tunneling spectra with a Kondo peak, spinon and
  Kondo lattice. Built. Open: the spinon Kondo-Heisenberg loop, the potential term.
- [`kondo_composite_fermion.md`](kondo_composite_fermion.md): the composite fermion of the Kondo
  chain, arXiv:2302.09701. Built; holds the conventions. Open: the matrix product side.
- [`kondo_bonds.md`](kondo_bonds.md): Kondo bonds between cells and the neighbor shells V1 to V3,
  J1 to J3, and the form factor (one channel per moment), the fixed chemical potential, the
  orbital width, the composite fermion of a site and the held number of electrons of
  11 December 2026. Built. Open: the width in the loop, the Newton search for `fermi=`, the held
  chemical potential with a small field that does not decay in a gap.
- [`anderson_lattice.md`](anderson_lattice.md): the Anderson lattice with Hubbard bands, the
  single-site slave rotor of arXiv:cond-mat/0404334, 11 December 2026. Built; holds J =
  8t^2/U, the f hopping, the golden-rule width of the Hubbard bands, the speed of the loop and
  the acceleration of the Kondo loop, shared with it, and the dynamical spin correlator of the
  spinons (12 December 2026). Tried and not built: the dynamical slave rotor, and the
  dispersive Hubbard band from a rotor propagator with couplings between the orbitals (12
  December 2026, against exact diagonalization: 6 to 21% of the missing dispersion in k on a
  ring of 6, nothing in the spectrum of one orbital). Open: the shift of the Hubbard bands by the lattice, the Hubbard
  bands in the conduction electron, the weight between the quasiparticle and the Hubbard band,
  which the exact spectrum of a chain has, and the factor 2 of the local moment and of the
  Curie weight, lost by the constraint on average.
- [`dmft_anderson_lattice.md`](dmft_anderson_lattice.md): the plan for single-site DMFT of the
  Anderson lattice, 12 December 2026, not built and not scheduled, kept as a record. The solver is the NRG of dmrgpy with the
  self-energy from a ratio of correlators; the infinite system with A(k, w) comes first, the
  finite system needs a substrate width, and the spin response is left out. Each stage has
  its gates, among them the causality of Sigma with a pole in the bath, and the table of
  stage 2 against the exact chain is the decision point.
- [`paired_parton_vmc.md`](paired_parton_vmc.md): paired parton trial states of the bosonic
  FCI, arXiv:2504.20139. Assessed, not built: the method is a VMC sampler.
- [`composite_fermion_fci.md`](composite_fermion_fci.md): composite fermions of an FCI, four
  papers compared. Built: the lattice flux attachment. Open: the full-q CF Hamiltonian.

## Hamiltonian terms, conventions and documentation

- [`orbital_field_in_a_superconductor.md`](orbital_field_in_a_superconductor.md): why
  `add_peierls` refuses a paired Hamiltonian. Settled; vortices are not built.
- [`degenerate_operators.md`](degenerate_operators.md): the value of an operator on the states
  of a degenerate level, the same for any basis of the level; the Berry operator linear at a
  fixed energy, the IPR in the maximally localized basis. Built, in the bands, the Fermi
  surface, the LDOS and the non-Hermitian bands. Also the two tests it broke: values of
  separate calls do not pair inside a level, so the operators go in one list.
- [`inplane_valley.md`](inplane_valley.md): `valley_x`, `valley_y`, `add_valley_exchange` as a
  closed form. Built. Open: a sublattice-diagonal operator.
- [`hopping_range.md`](hopping_range.md): a hopping given as a function or a `HoppingGenerator`
  that dropped far cells. Closed: built as multicell within 5.0.
- [`internal_consistency.md`](internal_consistency.md): keywords and defaults across the package.
  Holds the decisions on default temperatures and keyword spellings (`keywords.py`).
  Open: removing the aliases, the handedness of `supercell.target_angle_volume`, and the
  gap of TDHF with `metal=True` on a metal.
- [`unreferenced_modules.md`](unreferenced_modules.md): the dead-module cleanup and how
  "unreferenced" was established. Done; `spinwaves` kept.
- [`notebook_physics_review.md`](notebook_physics_review.md): a physics review of every notebook
  and the library fixes it led to. Open: a few conventions and notebook refinements.
- Computed figures in the user guide, in `documentation/figures/` (its `README.md` has the
  conventions). Each figure is one short script, not dmrgpy's compute, plot and data split,
  as the maintainer asked. The images are committed and no test runs the scripts, so a change
  in the physics shows up only when `run_all.sh` is re-run.
- [`guide_figures_followups.md`](guide_figures_followups.md): what running the guide snippets
  for the figures turned up. All closed.
- [`user_guide_pedagogy.md`](user_guide_pedagogy.md): a plan for sketches, boxes and navigation
  of the website. Its topic distribution is superseded by the layout of 14 December 2026; the
  sketches, the boxes and the missing topics are not built, four decisions left to the maintainer.
- [`user_guide_structure.md`](user_guide_structure.md): what the layout of the guide of
  14 December 2026 leaves open against the rules of section 5 of `documentation/VOICE.md`
  (two public functions for one quantity, pages above the length check, optional moves).

Related, living elsewhere for historical reasons:
`documentation/gpu_porting_plan.md` (jax/GPU roadmap).
