# The eighteenth sweep: three rounds of search and repair, 25 December 2026

This sweep had three rounds. In each round about ten agents searched for wrong numbers, and other agents tried to
refute what was reported, each with a check of its own by another route. Then the confirmed findings were repaired in
groups. In each group one agent wrote the repair, another one read it with scripts of its own, and the errors of the
second reading were corrected. The second reading found an error that had to be corrected in several groups of each round.

Round 1 read areas that the earlier records name least, on the code e52884dd: 50 findings. Round 2 read more areas
of the same code: 62 findings. Round 3 did not follow the files. It passed one kind of input through many methods (Nambu,
sparse, supercells, small units of energy, several orbitals per site, non-Hermitian terms) and ran the snippets of the
guide and the examples: 46 findings. No finding of the three rounds was refuted. The runs were small, on one
workstation, so nothing is said here about speed.

All 158 findings are closed. 122 were closed in the three rounds, and the other 36 in a finishing pass on the same day. That
pass started from the drafts that had no second reading. Each group was read again by an agent that had not written it, and
every group but one had an error to correct. The mean-field loops, which four groups had changed, were read once more after
the merge, and one wrong number was found there too.

## What users will see

Numbers that change, always toward the value of an independent route.

Topology and geometry:

- The Chern number, the Z2 invariant and the winding of a model with a small gap. The links are unitary and the strips are
  summed, so a coarse mesh does not give a fraction.
- `h.get_topological_invariant()` of a spinless crystal is the Chern number. The Z2 invariant is refused for a broken time
  reversal and for `has_spin=False`.
- Stacks that start with B, C or -1. The sublattice labels follow the first layer, so the sign of the imbalance and of the
  valley changes there.
- `ribbon.bulk2ribbon` and the films turn the spins together with the crystal. A mean field with an in-plane anisotropic
  exchange is refused there.
- The Berry curvature operator takes its broadening from the hopping (1e-3 of the largest one) and leaves out the states of the
  same level. Near a small gap it was too small by up to a factor 2, and the operator `szberry` grew as the inverse of
  the broadening.
- The pairing `dxy` is real, sin(2 phi). A script that puts the factor i by hand on the sum of dx2y2 and dxy now has the
  chiral state, and the sum without a factor is nodal.
- The Cartesian maps in momentum of a cell with two different lattice vectors. Both axes have one unit.
- `edge` and `bulk` count from the middle of the width.

Mean field:

- A Hamiltonian given as `mf=` is the full Hamiltonian, and the loop takes its difference to `h` as the guess. Before, the
  field of `h` entered twice. A matrix or a dictionary is still a mean field.
- `NN_exchange` keeps the filling, and `add_antiferromagnetism` takes one value per site.
- The classical spins are minimized with the given spins, also when these are tilted.

Response functions:

- `h.get_magnon_thermal_hall()` adds the two spin-flip channels by default. `bands=` keeps the acoustic one.
- The dielectric function with a Hall conductivity. The symmetric part goes with 1/(w+i delta), the antisymmetric one with 1/w.
- The ladder response, the pair basis and the TDHF magnons for moments along any axis.
- The default temperature of the Fermi-surface quantities is 0.05 of the largest hopping. For hoppings of order one it is
  the number of before.
- The KPM conductivity of a spectrum that is narrower than the broadening, and at zero temperature.
- `u.get_vev` takes the mesh of the loop.
- The current operator of a 1D Hamiltonian, bond by bond, so it is the same in each copy of a site. The sign of `write_current`.

Spectral functions and transport:

- `HT.get_dos`, `get_ldos` and the surface DOS of a 2D junction average over the momentum with an adaptive mesh. `nk=` and
  `klist=` keep the uniform mesh.
- The adaptive DOS places its panels with the levels, and refuses the result when it does not converge.
- The quasiparticle interference is centered on the impurity, the default vacancy is 1e5 t, and the maps have the Cartesian
  unit. The file `DOS.OUT` has the normalization of the returned array.
- The decimation of the leads works in units of the hopping, with 32 digits near an onsite level (`greentk/doubledouble.py`).
- `ic` counts from the last central cell when it is negative.

From round 3:

- The operator `berry` takes the Bloch phases at the positions of the sites, as `szberry` and `valleyberry` do. The curvature of a state does
  not depend on the cell in which a site is written, and it has the symmetry of the crystal. The map of `h.get_berry_curvature()` keeps
  its convention, so the two differ at each momentum and agree in the integral over the zone, up to the factor 2 pi.
- Texts and figures: the Fermi surface is pi times the spectral function, the operator `berry` is the curvature over 2 pi, the
  currents of the superconducting junction are 5 percent above the printed ones and its transparency is 0.64, and the Kondo chain
  with a coupling to two neighbors needs a seed that is odd, `mf=([1j,-1j],[0.0])`, to reach the state of the text.
- Examples with a wrong axis, label or unit (`scripts-1` to `scripts-6`). `examples/2d/custom_embedding` had the wrong sign of the selfenergy.

From the finishing pass:

- `h.get_ldos()` and `h.get_multildos()` at their defaults are the local density of states. In 1D they use the decimation, in 2D and 3D a
  k-mesh with a broadening that it resolves, 0.05 in 2D and 1/6 in 3D. A smaller `delta` without `nk` takes the decimation in 2D
  and the tetrahedra in 3D.
- `h.get_drude_weight()` at its defaults, 0.636 for the half-filled chain where it was 2.0. In a metal it is the sum-rule weight minus the
  interband weight, and in an insulator the sum over the Fermi surface. The default meshes of the optical conductivity are finer.
- The maps drawn over several cells, and the maps of an Embedding, give each value at a site of the crystal. The defect is where
  its geometry has it.
- `h.set_filling()` and `h.get_filling()` of a superconductor hold the filling of the paired state.
- `h.get_vev("spair")` is complex and has the phase of the pairing. `h.add_pairing()` with `swave` pairs each orbital with itself.
- `get_magnon_bands` with `rpa` and `pair`, `get_plasmon_bands` and `get_qdos_iets` put the mode at the momentum where the TDHF has it. The
  momentum changes sign when E(q) and E(-q) are different.
- The default tolerance and the guess of a mean-field loop are in units of the largest hopping. For a hopping of one they are
  the numbers of before.
- The density matrix of an Embedding with a level close to the Fermi energy, and the energy of an in-gap state close to zero.
- `h.get_wannier_sector_polarization(gauge="atomic")` is the position of the bond.
- The Fermi surface of a non-Hermitian Hamiltonian is -Im Tr G.
- The RKKY coupling, the edge potential and the dangling atoms of a flake with several orbitals per atom, and the neighbor
  shells of a skewed cell.

Calls that raise now, with what the message asks for:

- From the finishing pass: the dressed response of a metal whose loop used `triangle` or `qtci`, the conductance of a system with
  gain or loss, the winding of a non-Hermitian chain, the spin and mirror Chern numbers of two bands that touch, an
  interaction per site with more orbitals than sites, the total energy of an Embedding, and a filling given to the mean
  field of an embedded superconductor.

- An exciton or a magnon calculation on a loop at a temperature that is not small against the gap, and at a momentum where
  the two bands overlap.
- Only one of `nv` and `nc`.
- The dielectric function at w=0 for an off-diagonal component of a system with a Hall conductivity.
- `get_moment_spinchi` on a state that is not stable, and a second call of the loop on a Kondo, Anderson or spinon object that is
  already converged.
- The response mode of the quasiparticle interference with Nambu, the charge response with `U` of a spinless Hamiltonian, and `pmchi`
  with Nambu.
- The labels K and K' in a supercell that is not hexagonal.
- `set_multihopping` with a non-Hermitian term in a Hamiltonian that is declared Hermitian.
- A hopping term that is added after a magnetic field.
- An altermagnet of an order that is not built, and a spin or mirror sector that does not exist.
- A `wannier.win` whose positions cannot be read, such as `atoms_cart`.
- The response kernels when the loop has another temperature that changes the occupations.

## Decisions, with the reason

- The adaptive average is the default of the DOS of a 2D junction, although it takes between 270 and 1500 momenta per
  energy. The conductance of the same junction has it, and with the uniform mesh the default was not the DOS.
- `mf=` with a Hamiltonian could be the mean field or the full Hamiltonian. The loop returns a full Hamiltonian, so a restart
  from its output has to give the same state. This decides it.
- The magnon channels are added in the thermal Hall conductivity because both carry heat. One channel is a choice of the caller.
- The Z2 invariant of a system without time reversal is refused and not computed. The parity of
  `topology.wannier_winding(h,full=False)` is there for who wants the number.
- A magnetic field is a phase on the hoppings that exist. A hopping that is added later has no phase, so the order is
  forced.
- The mesh of the nonlinear responses is not refined by the code. The estimate of the error gives a warning above 1 percent.

## What stays open

Every finding below is closed. The finishing pass left these points. Most of them were closed on 27 December 2026, and
"What stays open" of `bug_audit_19.md` says which ones and with which numbers:

- `integration="triangle"` loses weight at the energy where folded bands touch on a surface, since the linear interpolation of +|e| and
  -|e| never reaches zero. At E=0 the square lattice with 4 sites gives 0.31 at nk=100 for 0.49, and the cubic lattice in
  a 2x2x2 cell gives 0.003 for 0.143. The defaults do not use it any more, except in 3D for a small `delta`. A repair
  has to follow the bands through the crossing.
- The default Green's function in 3D uses the same tetrahedra, so we expect the same error there. It was not measured.
- A filling per site in a very narrow band (hopping 0.03 with `U=0.5`) ends with the convergence error. The numpy loops of a
  Kondo or spinon system have an absolute unit of energy.
- An Embedding with `mf="ferro"` ends with an AttributeError on `clean`.
- `heterostructures.build` with only one of the two couplings and a center of another size ends with the message of numpy.
- A level of an Embedding closer to zero than about 2e-5 of the hopping is returned as zero.
- The Drude peak of the optical conductivity in 2D is off by up to 20 percent at the default mesh. `nk=60` leaves about 2 percent.
- A call of `h.get_ldos()` with `nk` and no `delta` has `delta=5/nk` now, as `h.get_dos()`. For the sharp map of before, give `delta` too.

Smaller points that the repairs left:

- `get_moment_spinchi` without the interaction has a static part with a broadening (`kondo-1`).
- The rotated kagome cells of the spin-wave comparison (`spinwave-3`, part b), and the selfenergy sites of a finite Lieb flake.
- The dielectric function of a semimetal at w=0 when the temperature is below the spacing of the mesh.
- The nonlinear component xy at `order=1`, and the second harmonic with `integration="triangle"`, which has the mesh error of the other
  route and gives no warning.
- A magnon exactly at the edge of the continuum is kept or lost by roundoff.
- `LocalProbe`, `kappa_jax` and the lead solver of `heterostructures.get_surface_green` have broadenings in absolute energy, and so do
  `topology.dOmega_dE_kmap`, the energies of `chern_density` and the thermal average of the Keldysh current.
- The starting panels of the adaptive DOS in 2D.
- `operator_berry_bands` inside a degenerate level.
- `embedding.bulk_and_surface` with 100 momenta and `dos.bulkandsurface` with 30 random ones.
- `moment_rpa_kernel` takes the occupations at zero temperature.
- The Fermi level of the triangle mesh in `simplexdm.fermi_from_energies` when the search starts on a flat triangle. The charge
  is off by 1e-3 to 2e-2.
- The valley operator has no Peierls phase in a magnetic field.
- An embedding of a normal system with V and J, or with the KPM route, stops with an error on `is_sparse`.
- `LatticeIsing.add_field` with a field per site.
- A Wannier file of a spinful system is read as spinless, so its invariant is the Chern number.
- At a high temperature the sparse loops still have an absolute `T` and `delta_dm`.

## Tests

The whole suite ran on the merged code of rounds 1 and 2: 2083 tests passed, one was skipped, and one failed and was repaired. It
was the amplitude of a magnon at zero energy in the Bethe-Salpeter solver. The Cholesky factorization of a matrix with a zero mode
passes or fails by the rounding, and when it passes the amplitude can be wrong (7 of 300 random matrices, up to 9 times). A pivot
close to zero now goes to the route for a zero mode. The energies were right in both cases.

After the part of round 3 that is in the code, the folders that it touches ran again (operators, topology, conductivity, vev, kdos,
guards, examples and documentation), and they pass.

After the finishing pass the whole suite ran again in four parts and passes. The parts with the mean field, topology,
transport and the responses ran before the last group, the defaults of the LDOS, was merged, and the tests in them that use
the LDOS ran once more after it. The suite has 2149 tests, 191 more than before the sweep, each on one wrong number or on one
refusal that prevents one.

## Wrong numbers with the default options

### bsereal-3. The relative Goldstone residual depends on the unit of energy: it is divided by max(1, scale), so below a scale of 1 it is not relative

`bsetk/spinflip.py:1006`, round 1.

Before and after: a=0.1, 0.01, 0.001: 6.24e-5, 6.24e-6, 6.24e-7 -> 1.41e-4 for all; cluster 6.78e-5, 6.78e-6
-> 1.61e-4. Unchanged above a scale of 1

Repair (done): divide by the scale itself, no floor

Test: tests/algebra/test_scaled_mean_field.py::test_the_relative_goldstone_residual_has_no_unit (fails on the
old code)

### bsespec-1. h.get_magnon_thermal_hall() of a collinear antiferromagnet sums the magnons of one spin-flip channel only, so kappa_xy is finite where symmetry makes it zero, and at U=40 it is 12 to 2500 times the one of the spin waves

`bsetk/thermalhall.py:169`, round 1.

Before and after: honeycomb Neel U=8 nq=8 default kappa_xy at T=0.3,1,3: -2.37e-5,-1.02e-4,-1.18e-4 -> below
1.3e-16; U=40 with three bonds T=0.3,1,3: -8.43e-5,-8.53e-5,-8.53e-5 -> -3.23e-6,-3.02e-7,-3.36e-8 (spin waves
-3.30e-6,-3.08e-7,-3.43e-8); Lieb ferrimagnet -0.02079,-0.04335,-0.04655 -> -0.02092,-0.04358,-0.04680;
saturated ferromagnet, tilted ferromagnet, Rashba magnet and every call with bands= unchanged

Repair (done): channel=None is both channels with bands=None and acoustic with bands=; channel='both' with
bands= raises; a channel with no bound magnon at some Q adds nothing; non-collinear states keep the whole pair
basis; one record with channels, gap check inside each channel

Test: tests/magnon/test_magnon_thermal_hall.py::test_an_antiferromagnet_has_a_magnon_in_each_spin_flip_channel
(fails on the old code)

### optics-1. The dielectric function of a Chern insulator, or of any system with an anomalous Hall conductivity, has a wrong Hall part below the gap, and gives a large negative absorption (gain) for one circular polarization

`conductivity.py:1280`, round 1.

Before and after: Haldane t2=0.2 nk=60 delta=0.1 eps_xy: w=0.2 -7.43-15.18j to 0.16-18.89j (exact -18.77j),
w=0.4 -2.12-9.17j to 0.17-9.70j (-9.39j); absorption eigenvalues -7.41,+7.44 to -0.15,+0.18; eps_xx unchanged

Repair (done): symmetric interband over w+i delta, antisymmetric over w; w=0 raises for xy and the full tensor
when sigma_H>0.05 quantum; metal rule: when the Drude term is above 1 percent, w=0 is still accepted if the
filled-band count is the same at every k and the thermal occupation at the band edge is below 1e-3

After the review: insulator_edge follows the last filled and first empty band from every valley of the mesh to
its extremum; the Hall refusal looks at the component asked for, above 1 percent of the largest Hall element
when that one is above 0.05 of the quantum; message names the component and says to raise nk when the Chern
number is zero. Open: with T far below the mesh spacing a semimetal has no Drude term on the mesh and w=0
gives an nk-dependent number, as in the reference tree (graphene T=delta=0.005: 11.86 at nk=20, 26.09 at
nk=50); stated in docstring and guide

Test: test_chern_insulator_does_not_absorb_below_the_gap, fails on the old code

### topo-1. h.get_chern() of a spinful Chern insulator gives 0 instead of 2 when the gap is small: the fluxes of the two spins add up past pi in one plaquette

`topologytk/berry.py:127`, round 1.

Before and after: spinful Haldane default get_chern: t2=0.01 0 -> 2, -0.01 0 -> -2, 0.005 and 0.002 0 -> 2;
Nambu 2 -> 4; two decoupled Kane-Mele layers get_spin_chern(nk=20) 0 -> 2; Kondo spin triplet in the full
channel 3,1,1,3 -> 3,3,3,3 at nq=6,8,10,12. Single states and small fluxes agree with the old ones to 1e-12

Repair (done): unitary links and the sum of the eigenvalue phases in every plaquette route, also with a metric
and positions; a group with norms of both signs has a stated limit

After the review: clause dropped

Test: test_two_spins_have_twice_the_chern_number_at_a_small_gap, test_two_copies_have_twice_the_flux, both
fail on the old code

### topo-2. topology.z2_invariant gives -1 for trivial insulators with a small gap at K, also for a plain staggered potential without spin-orbit coupling

`topology.py:928`, round 1.

Before and after: z2_invariant at
(soc,mass)=(0,0.02),(0,0.01),(0,0.005),(0.002,0.015),(0.005,0.03),(0.002,0.01): -1 -> +1; (0.005,0.01) stays
-1; integration=wannier at t2=0.005 and 0.002: 0 -> 2; Kane-Mele diagram at nk=nt=10: 12 of 100 points wrong
-> 0

Repair (done): the step in t is minus the sum of the plaquette fluxes of the strip, no more diagonalizations

Test: test_small_gaps_at_the_default_mesh, fails on the old code

### topo-3. The Z2 invariant is returned for spinless crystals and for broken time reversal, where it does not exist, and it changes with the unit cell

`topology.py:943`, round 1.

Before and after: spinless 2x1 honeycomb cell: get_topological_invariant -1 -> Chern number 0, z2_invariant -1
-> ValueError; Kane-Mele plus exchange and spinless Haldane z2_invariant -1 -> ValueError; LOST CASE:
z2_invariant on the Wannier Hamiltonian of Kane-Mele returned the right -1 and now raises, since it keeps no
spin operator (has_spin=False)

Repair (done): ValueError that names the Chern number, in 3D too; planes with kfix other than 0 and 1/2
refused; keywords of each branch in the docstring, so nt= raises TypeError for a spinless 2D crystal as it
does for a magnetic one

After the review: refusal kept, message and guide name the call that works when the bands are known to be
Kramers pairs

Test: test_z2_needs_kramers_pairs, fails on the old code

### topo-4. h.get_winding_number() of two equal channels is wrong for a small gap: a trivial spinful chain gives -2

`topology.py:258`, round 1.

Before and after: spinful chain at nk=200: r=1.005 and 1.01 -2 -> 0; r=0.985, 0.99, 0.995 -2 -> -4; spinful
SSH 1,1.01 at nk=199 and 201 -1 -> -2

Repair (done): sum of the phases of the eigenvalues of U(k+dk) U(k)^dagger, U the unitary part of q(k)

Test: test_winding_of_two_equal_channels, fails on the old code

### topo2-1. The LDOS of a non-Hermitian Hamiltonian is wrong inside degenerate levels: get_ldos uses the non-orthogonal vectors of scipy eig

`waves.py:27`, round 1.

Before and after: honeycomb 3x3 spinful, loss 0.1, e=1, delta=0.05, nk=6: 0.957 to 1.204 -> 1.10101 on every
site (own Green function 1.10101); 6-site chain with 6 different sites unchanged

Repair (done): orthonormal_levels inside get_waves_non_hermitian; ldos0d_wf and robust= of ldos_arpack had the
same defect and no caller, so they are removed

Test:
tests/nonhermitian/test_nonhermitian_degenerate_levels.py::test_the_ldos_of_a_uniform_loss_is_the_hermitian_one

### states-1. multilayer_graphene with the stacking letters ABCA, AC or CA flips the sublattice labels of a layer, so the valley operator and the sublattice terms have the opposite sign in that layer

`specialgeometry.py:340`, round 1.

Before and after: ABCA valley -0.768..-0.097 -> -0.999 in every band; AC 0 -> -0.999; gap at K with imbalance
0.1: 0.0 -> 0.2 (AC, CA, ACB, ABCA, ABCAB). AB, ABC, AA, ABBA labels unchanged

Repair (done): first layer +1, one flip when the layer sits right above the same sublattice, read from the
positions modulo the lattice (no period keyword); no layer moved

Test: tests/geometry/test_stacked_layers.py::test_stacked_graphene_is_bipartite_and_keeps_its_valley, fails on
the old code

### kondo-1. get_moment_spinchi of a doped (metallic) Kondo lattice loses most of the static response at small q, with a jump between q=0 and q>0, so 1-U'chi(q,0) calls an unstable state stable

`kondotk/momentchi.py:126`, round 1.

Before and after: doped chain, q=0.1, U=-0.3: chi=-2.331 returned before, now refused with 1-U chi=-0.549;
U=-0.1 gives -1.58990 in both. Local response with U=-0.3: -4.223 before, now refused (-0.58)

Repair (done): stability check only, with the isothermal static chi (delta=0). Moved to momentchi and shared
with the Anderson class; when S_z is not conserved it uses the three-component response, the one that is
dressed. The broadening of the bare chi stays, with a sentence in guide and docstring. The two relabeling
tests take U=-0.1. The guide number -0.01 for J'=0.9t was -0.05, and 0.54 was 0.53

After the review: the check uses the response of (Sx,Sy,Sz) in every case

Test: tests/kondolattice/test_moment_spinchi.py::test_residual_interaction_beyond_the_instability_is_refused
(fails on the old code)

### ultrascf-1. u.get_vev() of a converged ultracell mean field reads a k-mesh that is not the one of the loop, so the charge and the moments are not those of the state

`ultracelltk/observables.py:215`, round 1.

Before and after: electrons 3.7600, 3.8400, 4.0840 to 3.6000 in the three cases; largest moment 0.0927,
0.0213, 0.1612 to 0.3484, 0.0392, 0.4395; without a loop unchanged bit for bit

Repair (done): nk=None is readout_nk, as hs.get_vev()

Test:
tests/ultracell/test_ultracell_meanfield.py::test_expectation_values_of_a_metal_hold_the_charge_of_the_loop
(fails on the old code)

### spinwave-1. get_spinchi_ladder with a Hubbard U gives a wrong magnon energy when the moment is not along z, also with the default random guess of the mean field

`chitk/spinchi.py:298`, round 1.

Before and after: bichain U=3 nk=40 q=0.1: moment x peak 1.43 -> 0.39, static -0.98111 -> -4.17347; [111] 1.04
-> 0.39, static -1.50888 -> -5.45765; default guess seeds 0,1,2 0.53/0.54/1.38 -> 0.39 (TDHF 0.3869); moment z
unchanged 0.39, -8.02602

Repair (done): contraction of spinchi_full when Sz is not conserved; a state along z keeps its code

Test:
tests/chi/test_spinchi_ladder_axis.py::test_the_magnon_of_the_ladder_does_not_depend_on_the_axis_of_the_moment,
fails on the old code

### qpikpm-1. get_qpi_impurity puts an impurity given by position on the wrong sublattice for an even nsuper, the default 10 included

`qpitk/impurity.py:85`, round 1.

Before and after: honeycomb with mass, nsuper=4,6,8,10, position=g.r[0]: site of sublattice B before, A now;
equal to the index route to 1e-9 for nsuper 4 and 5, also for g.r[a]+7a1-3a2

Repair (done): the supercell is moved back into the frame of h.geometry, the closest site is taken with
periodic images, ties go to the first site of the list. Position 0 is such a tie in kagome and Lieb: kagome
nsuper=5 goes from site 2 to 0, nsuper=6 from 1 to 0, Lieb nsuper=5 and 7 from site 1 to 0. Unchanged: index,
square, triangular and honeycomb maps with position 0

Test: tests/fermisurface/test_qpi_impurity.py::test_impurity_at_a_position_is_on_that_site_of_the_crystal

### qpikpm-4. get_qpi with mode='pm' and mode='response' counts the holes of a Nambu Hamiltonian, and the other QPI routes take the electron part

`chitk/qpi.py:92`, round 1.

Before and after: pm maximum 2102.5 against 710.6 of the normal state (E=-1.5, audit), sum 437701 against
57717; now pm of a Nambu h without pairing equals the normal state to 1e-9, also with operator=unfold;
response raises ValueError naming mode=pm

Repair (done): an operator given by the caller other than unfold is used as it is; numw= has no effect with an
operator, so for a Nambu h every state is now computed

Test:
tests/fermisurface/test_qpi_convolution.py::test_autocorrelation_of_a_nambu_hamiltonian_is_the_electron_one

### qpikpm-6. DOS.OUT of get_qpi is not the density of states in mode='pm' and 'response': it grows with nk, and with nsuper in 'response'

`chitk/qpi.py:104`, round 1.

Before and after: DOS.OUT was pi nk^2 (pm) and pi nk^2 nsuper^2 (response) times the DOS, now the mean of A/pi
over the mesh

Repair (done): per unit cell of h and unit of energy

Test: last line of test_autocorrelation_is_the_sum_over_the_k_mesh

### transport-1. didv and landauer (no central region) give 0 instead of one channel close to E=0 for metallic armchair ribbons of width n=10 and larger, with the default options, and for every such ribbon when the hopping is written in meV

`transporttk/smatrix.py:23`, round 1.

Before and after: didv and landauer of a clean armchair ribbon: n=13 E=0 0 -> 1, n=10 E=3e-7 0 -> 1, t=2700
n=4..16 0..0.93 or an error -> 1 within 2e-7; Majorana peak at coupling 0.02 1.8091 (t=1), 0.904 (t=1000) ->
1.9979 in every unit; tilted exchange chain t=2700 at E=-J 1 -> 2; ordinary energies bit for bit the same

Repair (done): lead solved in units of its hopping; above |g|t=1e5 the decimation runs with pairs of doubles
(32 digits, numba), right on every platform, instead of np.clongdouble; delta_smatrix, delta_lead_state and
the unitarity tolerance are in units of the hopping of each lead; an unresolved lead raises

Test: 4 new cases in test_smatrix_delta_escalation.py, all fail on the old code

### probe-1. HT.get_dos() and HT.get_ldos() of a 2D junction with the default options miss or overcount the momenta where the states are: get_dos is off by 15% to a factor of 11 in a metal and by 60 to 550 for interface modes in a gap, get_ldos by 6% to 1.9 and by 2 to 44

`transporttk/dos.py:46`, round 2.

Before and after: square junction get_dos E=0.5,1.5,2: 0.1512,0.0984,1.2050 -> 0.17607,0.12254,0.10895
(reference 0.17607,0.12254,0.10925); get_ldos 0.1862,0.1439,0.2125 -> 0.17607,0.12254,0.10895; Haldane
interface E=0,0.05,0.1 get_dos 0.00168,0.00081,0.00019 -> 0.10489,0.10494,0.10509, LDOS sum
0.0179,0.1132,0.0048 -> 0.2098,0.2099,0.2102

Repair (done): one adaptive vector average, kaverage.k_average_array (scipy quad_vec, error 1e-2 of the
largest entry), for DOS, LDOS and surface DOS, with the DOS without the operator as an entry of the array so
that it sets the tolerance; not k_average, which on the same peaks was 3e-3 off once in 38 cases and needed up
to twice the momenta. nk= (now None by default) and kpath= keep the uniform mesh. About 1100 to 1500 momenta
per energy at delta=1e-4

Test: tests/transport/test_junction_ldos_2d.py::test_the_default_average_over_k_at_a_small_broadening

### probe-2. dos.surface_dos() and HT.surface_dos() of a 2D crystal with the default options give a comb of spikes at the energies of an edge state, wrong by a factor of 2 both ways

`dos.py:635`, round 2.

Before and after: Haldane t2=0.1 E=0..0.15: 2.161,0.471,2.093,0.476,1.985,0.479 ->
1.0097,1.0087,1.0058,1.0008,0.9935,0.9837 (finite stack 1.0097,1.0087,1.0058,1.0008,0.9935,0.9837);
HT.surface_dos the same

Repair (done): klist=None adaptive, klist keeps its mesh; 270 to 440 momenta per energy at delta=0.01

Test: tests/dos/test_surface_dos_operator.py::test_the_surface_dos_of_helical_edge_modes

### embed-1. The density matrix of an embedding is wrong by up to one half of the weight of a bound state that lies closer to the Fermi level than delta=1e-2, and in small energy units for any crystal

`embeddingtk/embedded.py:315`, round 2.

Repair (done): the vertical segment of the contour at the Fermi energy is a Gauss rule in log(y) down to 1e-6
of the largest hopping, and the decimations below it stop at a threshold tied to the distance to the axis
(`embedded.contour_green`)

Before and after: gapped honeycomb with a level at 1e-3 from the Fermi energy: error of the density matrix
7.4e-2 -> 1.9e-6, with t=1e-3 1.1e-1 -> 5.8e-8

Test: tests/embedding/test_embedding_contour_ends.py

Now: Gapped chain (onsite +-1, t=1), Embedding(h,m) with an impurity V=-3 whose bound state is moved to E0,
eb.get_density_matrix() at defaults, occupation of the impurity site: 0.86393 at E0=-0.001, 0.93464 at -0.003,
0.69389 at +0.003, 0.76460 at +0.001. A Shiba impurity (chain, Delta=0.3, J=2.02) gives Mz=-0.6935. A plain
metallic chain with onsite 0.5t gives 0.43374 at t=1e-3, 0.41874 at t=1e-2 and 0.41957 at t=1.

Right: Dense diagonalization of a ring with the same impurity: 0.97535 for E0<0 and 0.65317 for E0>0. The same
call with delta=1e-4 gives these numbers to 1e-7 at |E0|>=0.003 and to 1e-5 at 0.001. Shiba: -0.6276 (ring of
120 cells). Metallic chain: 1-arccos(-0.25)/pi=0.419569 for every t. The cause: the segment of height delta at
the Fermi energy is closed by one midpoint point, and a pole at E0 gives (1/pi) delta E0/(delta^2/4+E0^2) in
place of (1/pi) arctan(delta/E0). The docstring states an error of 1e-7 at the default, going as delta^3,
which only holds with no level within delta. Record: bug_audit_6.md and open_items.md (was item 18) decided on
1 December 2026 to keep delta=1e-2 and close the contour. The cases measured there have t=1 and no level
within delta (their Shiba level is at 0.206), so this failure is not in the record.

### embed-3. get_energy_ingap_state returns exactly zero for a Shiba state or any pair of levels at +-E closer than its broadening, so a false zero mode over a finite range of J

`embeddingtk/ingap.py:21`, round 2.

Repair (done): the pair of levels at +-E is resolved below the broadening, down to about 2e-5

Before and after: Shiba chain, 0.02 and 0.001 above the crossing: -0.00296 and -0.00015. A level at 1.5e-5 is
still returned as zero

Test: tests/embedding/test_embedding_ingap_state.py::test_the_shiba_state_crosses_zero_at_one_exchange_only

Now: Chain with add_swave(0.3) and an exchange J on one site, eb.get_energy_ingap_state(): 1e-16 (zero) for
J=1.97, 1.99, 2.0, 2.02, 2.04 and 2.05, and -0.00968 at J=2.1, -0.00936 at J=1.95.

Right: Zeros of det(1-G0(E)V) with G0 from a k-sum: |E|=0.00787, 0.00484, 0.00334, 0.00035, 0.00260, 0.00407,
then 0.01130 at J=2.1 and 0.01092 at J=1.95. The level crosses zero at one value of J only. A ring of 120
sites gives the same levels. The broadening of the search is the window over ne=51, 0.011 here, and two
Lorentzians at +-E merge in one peak at zero below it.

### embed-5. The k-mesh of the density matrix of a 2d embedding is 8/eta with eta in absolute units, so the occupations of a metal are 20 to 90 times less accurate when t is 100 or 1000

`embedding.py:541`, round 2.

Repair (done): the mesh is counted in units of the largest hopping, and the distance to the axis counts as
1e-2 at least

Before and after: square metal at t=1000: 0.4106, as at t=1, in 1 to 4 s; before it did not end in 14 s

Test: tests/embedding/test_embedding_contour_ends.py::test_a_square_metal_against_the_exact_density

Now: Pristine square lattice, eb.get_density_matrix() at defaults, onsite 0.37t and -0.6t: errors 5.9e-5 and
1.7e-5 at t=1, 1.1e-3 and 1.4e-3 at t=100, 1.1e-3 and 1.5e-3 at t=1000, and the call takes 20 to 40 s and not
1 s. The comment at nk_per_delta says that the rule assumes hoppings of order one and to pass nk= otherwise,
but ContourGreen drops the nk of the caller, so that remedy does not exist here, only the module variable
nk_contour_cap.

Right: The exact densities, 0.410606 and 0.630350, the integral over kx of 1-arccos(c)/pi, do not depend on t.

### ops-2. h.get_average_spin_splitting() of an altermagnet changes with the cell (2x2, 3x3 and 4x4 supercells give less than half), although the docstring and the guide say that it does not

`fermisurfacetk/spinsplitting.py:9`, round 2.

Before and after: no number changes: 1.61654, 0.70116, 0.46421 in the 1x1, 2x2, 3x3 cells of the altermagnet

Repair (done): docstrings and reference entries of the average and the density say that the bands are paired
in the cell given and that a supercell gives a lower bound

Test: none, text only

### ops-4. The bulk and edge operators measure from the mean of the sites and not from the middle of the width, so a ribbon with a denser side has the wrong edge

`operators.py:445`, round 2.

Before and after: edge sites of kagome_ribbon: width 3 10 -> 12, 5 14 -> 12, 8 22 -> 24, 10 26 -> 24, 20 50 ->
48; square_ribbon 21 and 31 become symmetric (one row each)

Repair (done): middle of the width, 0.5, in 1D and 2D; margin 1e-6 in every branch (0D too), so a row exactly
at 0.1 is bulk; error text moved

Test: test_the_edge_is_the_outer_tenth_of_the_width, fails on the old code

### mfload-3. scf.identify_symmetry_breaking() says 'Unidentified symmetry breaking' for a normal state that breaks no symmetry

`meanfield.py:489`, round 2.

Before and after: paramagnetic chain and honeycomb with V1=0.3, honeycomb with U=1 at filling 0.4:
'Unidentified symmetry breaking' -> 'No symmetry breaking'; antiferromagnet, ferromagnet and s-wave labels
unchanged

Repair (done): the projection on a Fermi shift and on h0 is used only when no order was named, so every label
found before stays, also when h0 has a field itself; the last label is 'Mean field of no known order'

Test: none, a label

### spinon-1. get_mean_field_hamiltonian called on a converged SpinonHamiltonian keeps the old spinon hoppings as a bare hopping and adds the new mean field on top, with no message

`spinon.py:304`, round 2.

Repair (done): closed in round 1 together with kondo-2 and kondo-3: a second call of the loop on a converged
spinon object is refused, and mf= restarts it

### chiloc-1. The RKKY coupling with the default temperature depends on the unit of energy: the guide says T = 0.05 t and the code takes 0.05 in absolute units

`temperaturetk/defaults.py:91`, round 2.

Before and after: chain mu=-1, J*t at R=1,2,3: t=0.001 -1.7e-7,0,0 and t=10 -0.02669,-0.02531,0.02818 ->
-0.025157,-0.025399,0.027984 at t=0.001,1,10; strained doped Haldane D/t 0.0034 (t=0.001), 0.0812 (1), 0.1298
(10) -> 0.083424 at every t; W/t 0.0066,0.3234,0.3243 -> 0.323214; explicit T bit for bit the same

Repair (done): 0.05 of the largest hopping (multicell.hopping_scale) for the whole Fermi-surface family; the
Matsubara cutoff of the RKKY sum uses the hopping instead of 1; dj=0.1 of mode='pm' stays a documented number

Test: tests/conductivity/test_default_temperature.py::test_the_default_temperature_follows_the_unit_of_energy,
fails on the old code

### chiloc-2. The magnons of a collinear magnet with an interaction between sites depend on the direction of the moment, so on the random seed of the default mean field: off the z axis the 'acoustic' channel also returns the exchange magnon and the charge excitons

`chitk/pairchi.py:760`, round 2.

Before and after: honeycomb U=3 V1=0.5 q=(0.1,0.05), random guess seeds 0,1,2: TDHF
0.7496,0.7496,1.2966,1.3922 -> 0.7496,1.5005,1.6882,1.8686 (the z state), pair poles below 1.9: 16 -> 4; U=3
J1=0.3 the same (0.7154,2.1285); Lieb turned at q=0: exchange ValueError -> 0.9065,1.6666; z state unchanged

Repair (done): the state is turned to its common spin axis when the interaction is SU(2) invariant, noise from
htk.symmetry.energy_error; anisotropic exchange, SOC, canted states and channel='all' unchanged; sign of the
axis fixed by its z component

Test: test_the_channels_do_not_depend_on_the_direction_of_the_moments and
test_the_magnons_of_the_default_guess_are_those_of_the_state_along_z, both fail on the old code

### shg-1. The second harmonic of an insulator with broken time reversal is wrong at w=0 and well below the gap with the default nk=20: 2 to 17 times the right value with every default, and thousands of times with a small delta, because the mesh error is divided by w^2

`conductivitytk/shg.py:214`, round 2.

Before and after: no change needed, covered by the mesh warning of optics-2: sigma_yyy(0) of gap 0.55 at nk=20
0.273 (right 0.0772) warns, estimate 0.27; T=0 delta=0.02 6.74 warns, estimate 6.8; w=0.2 -0.087 (right
-0.014) warns, 0.054; gap 0.70 0.0995 (0.0373) and 1.97 (0) warn; strained chi_xxx(0) 2.41 (0.145) and
sigma_xxx 9.77 (0.00375) warn; nk=40 at the defaults silent and right to 0.2 percent without strain;
zero-by-symmetry components and the time-reversal model silent

Repair (done): nothing added, the docstring and the guide section of the second harmonic have the sentence on
nk already

Test: the ones of optics-2 in test_nonlinear_kernel.py

### fields-1. The site-resolved current of a 1d system (h.get_vev('current'), the LDOS with operator='current', gs_current) depends on how the sites are written in the cell: the bonds inside the cell are missing from the operator

`current.py:8`, round 2.

Before and after: Haldane armchair ribbon get_vev('current') 0.0628,-0.0050,0.0049,0.0550 to
0.03228,0.03228,0.02589,0.02589 (own i[H,x] sum the same); field B=0.05: 0.0613,0,0,0.0555 to
0.03067,0.03067,0.02774,0.02774; zigzag supercell edge site -0.0748/-0.0253 to -0.05004 on both copies; dense,
sparse, Nambu and sparse supercell agree; zigzag primitive ribbon and band velocities unchanged

Repair (done): i(n|a1|+x_j-x_i)H_ij bond by bond in the storage of H; raises outside 1d, so weighted_current
of a 2d Hamiltonian raises instead of summing one line of k

Test: test_the_current_of_a_sparse_supercell now compares each copy of a site, fails on the old code

### fields-2. A hopping term added after h.add_peierls() gets no Peierls phase, with no message, so the flux is wrong and the bands depend on the origin

`peierls.py:66`, round 2.

Before and after: zigzag ribbon width 8, B=0.03, lowest energy at origins 0,2,10. Haldane 0.1 after the field:
-2.8650,-2.8749,-2.8931, now ValueError; term first -2.86192 at the three, unchanged. Rashba 0.3 after:
-3.3717,-3.3928,-3.3973, now ValueError; term first -3.02351

Repair (done): refuse with a flag has_orbital_field, set by a nonzero phase, reset by clean, kept by copies
and supercells, taken over by sums. add_valley_exchange has the same defect and is refused too.
add_hopping_matrix, add_hamiltonian and h1+h2 stay allowed, since the caller can carry the phase. B=0 does not
set the flag

Test: tests/hopping/test_peierls_refuses_nonperiodic_gauge.py::test_a_hopping_term_goes_before_the_field,
fails on the old code

### classical-1. The RKKY coupling of mode='pm' uses a test field dj=0.1 in absolute units, so J of a Hamiltonian written in eV with small hoppings is wrong in size and sign

`chitk/pmrkky.py:8`, round 2.

Before and after: J*t at R=1, t=1,0.1,0.01,0.001: -0.05738,-0.05801,-0.00025,-2.5e-7 -> -0.05738 for all;
hopping 1 bit for bit

Repair (done): dj=None is 0.1*hopping_scale(h); the delta of rkky_atom stays, it is part of its documented
normalization

Test: tests/chi/test_pmrkky_rkky_atom.py::test_the_default_coupling_scales_with_the_energy_unit, fails on the
old code

### classical-3. LatticeGas.set_filling() writes zeros into the array lg.den that the caller has kept, so the configuration saved from a first anneal becomes empty

`latticegas.py:27`, round 2.

Before and after: kept configuration 0 -> 12 particles

Repair (done): line removed

Test: test_a_new_filling_does_not_empty_the_configuration_kept_before, fails on the old code

### qtci-3. restricted_dm with its default mode depends on the unit of energy, and a Hamiltonian in small units loses its correlators

`densitymatrix.py:950`, round 2.

Before and after: open chain of 12 sites, H times 0.001: 0.5031 -0.0103 -0.0103 -0.0000 -> 0.5944 -0.4217
-0.2708 -0.1035, the same for every unit from 1 to 0.001 and equal to numpy; at unit 1 the default moves by
1e-4, to the exact value

Repair (done): scale=None, estimated as in the KPM density matrix; an explicit scale= as before

Test: tests/densitymatrix/test_unit_of_energy.py::test_the_kpm_elements_of_an_open_chain

### bands-2. The Fermi surface, the Berry curvature map and the other Cartesian momentum maps of a cell with |a1| != |a2| are distorted, since each axis has its own unit

`kpointstk/mapping.py:33`, round 2.

Before and after: Fermi map e=1 against the folded analytic band, deviation over maximum: [[1,0],[1,2]] 2.03,
(1,3) 0.92, (3,1) 0.95, [[1,0],[2,1]] 1.08, now 1e-7 in all; primitive unchanged

Repair (done): one unit 2pi/a with a the shorter of |a1| and |a2|, also in 3d; get_qpi uses the same function;
K2k and toreal had no caller and were not the inverse, removed

After the review: _K normalizes the rows of get_k2K, one unit per axis

Test: tests/fermisurface/test_fermi_surface_energies.py::test_the_cartesian_map_of_an_elongated_cell (fails on
the old code)

### invariants-1. The Berry curvature operator has a fixed broadening delta=0.1 in absolute energy, so h.get_bands(operator='berry') depends on the unit of energy and is far too small for a small gap

`topologytk/green.py:377`, round 2.

Before and after: Haldane at K: 13.27, 6.01, 0.108 for t2=0.1 in units 1, 0.1, 0.01 -> 13.4355 in all; 256.7
-> 335.87 (t2=0.02), 601.3 -> 1343.22 (t2=0.01). Zone mean 0.9948 and 0.6836 -> 1.0000. kdos green at 0,
0.003, 0.03 from the peak: 142.2, 221.1, 96.4 -> 143.26, 131.43, 14.32, equal to ED and to the Kubo sum.
Degenerate levels, Kane-Mele with Rashba at M: +-58.1 and +-5.9 at delta=0.1 (1/delta^2 growth, +-5.7e5 with
delta=1e-3 alone) -> +-0.986, the sum over the states outside the level; at Gamma and for graphene at K: 0.

Repair (done): The Green function of the intermediate states is G(1-i delta G)/2, which is zero on the states
at the energy of the level, so a degenerate level has a limit too. delta=None is 1e-3 of the largest hopping.
An energy-dependent operator in get_kdos_bands(mode='green') takes its value at the energy of each eigenstate,
so green gives ED. The absolute delta=0.02 of chern_density and dOmega_dE became 0.02 of the largest hopping
(default at unit 0.01, fine energies: cumulative integral 0.034 -> 0.971, as at unit 1). With coarse energies
exact_at now depends on their spacing in every unit as it did at unit 1.

After the review: Operator(m,energy=f) in place of the flag energy_dependent=True: f(w,k) is the energy of a
state, taken once from the state the whole product or sum acts on and handed to every factor. energy_dependent
stays as a read-only property. The docstring of berry_operator said that O B has no small-delta limit, which
is false with the present B, and it was corrected.

After the review: note for the merge: the constructor keyword energy_dependent= of Operator is replaced by
energy=, and energy_dependent is a property without a setter, so an operators.py that assigns
out.energy_dependent must take out.energy. The function of topology.berry_operator(h) now needs k and e, and
has no caller outside operators.py. Docstring and comment on the size of B away from the energy of the state
corrected: of order 1/delta at a distance of about delta, zero with delta at a fixed distance.

Test: test_operator_berry_sparse.py::test_the_curvature_of_a_level_leaves_out_its_own_states and
test_berry_operator_chern.py::test_the_curvature_of_a_band_in_any_unit_of_energy, fails on the old code; the
kdos in the test of invariants-4

### invariants-2. A wannier.win without the unit line, or with atoms_cart, silently gives the dummy square geometry in read_hamiltonian

`wannier.py:171`, round 2.

Before and after: no unit line: a1=(2,0,0) -> (1.5,0.866,0); bohr converted to Angstrom; Drude trace 0.12380
as the model; atoms_cart raises

Repair (done): only a missing file gives the dummy geometry; atoms_cart, an unknown unit, a missing cell and
projections that name no atom raise. Comments, empty lines and the case of the block names are handled in
read_between.

Test: test_read_hamiltonian.py::test_the_unit_of_the_cell, fails on the old code

### nambu-1. h.get_vev('spair') and h.get_single_vev('spair') return only the real part of the pairing amplitude, so the condensate changes with the global phase of the pairing and is zero at phase pi/2

`spectrum.py:236`, round 3.

Repair (done): the expectation value of an operator that is not Hermitian is complex

Test: tests/ultracell/test_ultracell_nambu.py, the amplitude turns with the phase of the pairing

Now: One site, onsite 0.3, |Delta|=0.4: -0.8, -0.566, 0.0, 0.566, 0.8 for the phases 0, pi/4, pi/2, 3pi/4 and
pi. Square lattice, U=-3, filling 0.4, nk=8, default guess, whose phase is random: -0.291 for seed 0 and
-0.457 for seed 1, the same state up to a gauge (with mf='random', -0.423 and +0.340). Open chain of 8 sites,
|Delta|=0.5, phase 0 on the left half and pi/2 on the right half: -0.552 to -0.402 on the left and -0.104 to
-0.015 on the right, so the right superconductor looks almost normal.

Right: The amplitude 2<c_up^dag c_dn^dag> is complex and its modulus does not depend on the global phase. One
site: modulus 0.8 at every phase, from the 4-state Fock space, and h.get_dm_vev of the package gives the same
complex number. Mean field: 2|Delta|/|U| = 0.529 for all four seeds, from the gap equation. Chain of 8 sites,
density matrix from numpy: -0.104+0.402i to -0.039+0.552i on the right half. Three sites with s-wave, p-wave,
Rashba and exchange, exact 64-state ground state: -0.4325-0.0732i, -0.2404-0.0367i, -0.3909+0.1769i, and the
package gives exactly the real parts (ed2.py).

### nambu-2. h.set_filling() of a superconductor does not give the filling asked for, and says nothing

`filling.py:144`, round 3.

Repair (done): the level is searched on the charge of the paired state, with the occupations of its density
matrix, and `h.get_filling()` counts on the same mesh. The first repair spoiled the states without a gap and
was replaced

Before and after: four models without a gap: worst error of the charge 5.3e-2 -> 7e-11

Test: tests/spectrum/test_set_filling_fraction.py::test_a_paired_state_holds_the_filling and
::test_a_nodal_state_holds_the_filling

Now: s-wave pairing added, then h.set_filling(nu,nk=20), then h.get_filling(nk=20). Lieb lattice, asked 0.4:
0.500 for Delta=0.2, 0.5 and 1. Square lattice, asked 0.2: 0.1966, 0.2043, 0.2214 for the same three gaps.
Chain, asked 0.2: 0.1944, 0.1926, 0.2118. Triangular lattice, asked 0.2: 0.2507, 0.2522, 0.2622. The sum of
h.get_vev() gives the same charge.

Right: The filling asked for: 0.4 and 0.2. A root search of the onsite shift on h.get_filling() of the paired
state holds it to six digits on the Lieb, square and chain lattices. Lieb lattice: mu=-0.146, -0.324, -0.500
for the three gaps, and the package takes the level 0 of the normal flat band for all of them. The mean field
of the package at the same fillings and U=-3 also holds it (0.4000000, 0.2000000). The guide says that after
h.set_filling() every observable is computed at the filling you asked for (hamiltonian.md) and that
h.get_filling() checks it (reference-hamiltonian.md).

### rotated-1. h.get_ldos() of a periodic lattice returns positions that are not those of the sites when the mean of the site positions is not at the origin: a vacancy, the Lieb lattice, a geometry centered in an atom, or any even nrep

`ldos.py:553`, round 3.

Repair (done): the maps are drawn on `geometry.map_supercell`, whose middle cell is the cell of the geometry.
The same for the bonds, the d-vector and, in a later commit, the maps of an Embedding

Before and after: largest distance of a point to a site, 13 lattices: 0.5 -> 0

Test: tests/ldos/test_ldos_positions.py and
tests/ldos/test_embedding_gf_operator.py::test_the_map_around_a_defect_does_not_depend_on_the_window

Now: Default h.get_ldos(e=0.,delta=0.1,nk=4) (nrep=5): the returned (x,y) are off every site of the crystal
h.geometry by 0.106 for a 3x3 honeycomb with one vacancy, 0.236 for geometry.lieb_lattice(), 0.500 (half a
bond) for a honeycomb after g.center_in_atom(). With nrep=2 they are off by 0.50 for the plain honeycomb and
by 0.76 for the vacancy cell. With projection='TBRS' on the honeycomb centered in an atom, with a sublattice
imbalance, at e=-0.6 the brightest point is 0.50 away from both sublattices, while projection='atomic' of the
same call puts it on site B (0.009 away).

Right: 0 distance: every returned point must be a site of the crystal, h.geometry.r + n1 a1 + n2 a2, with the
LDOS of that site. nrep=1 returns h.geometry.x and y exactly, and the LDOS summed in numpy from eigh of H(k)
agrees with nrep=1 to 1e-15. The values of the LDOS are right, the shift is a rigid translation of the map.

### units-1. The default tolerance of the mean field (tol=1e-5) is an absolute energy, so with hoppings of 1e-3 (a model with meV hoppings written in eV) the loop stops far from the solution and returns a magnet or a charge density wave where there is none

`scftk/spinspin.py`, round 3.

Repair (done): `tol=None` is 1e-5 of the largest hopping, and the charge is held to `tol` over the hopping.
The step of the per-site potentials, the warm-up of the Broyden solver and the default temperature of the jax
loops have the same unit. The step of the per-site potentials adapts to the sign of the error

Before and after: honeycomb, U=2.0t, t=1e-3: moment 0.0215 -> below 1e-3. The loops give the same state at
t=1e-3, 1 and 1e3

Test: tests/scf/test_energy_unit.py and
tests/scf/test_vjinteraction_local_filling.py::test_equal_fillings_undo_a_staggered_onsite_energy

Now: Honeycomb lattice multiplied by s=1e-3, U in the same unit, filling 0.5, nk=8, mf='antiferro', every
other option the default: U=2.0t gives a moment 0.0215 and a gap 0.051t, U=2.3t a moment 0.0968 and a gap
0.232t, U=2.5t 0.2281 and 0.578t. From the default random guess 0.0190, 0.0884, 0.2184. Spinless with V1 and
mf='CDW': V1=0.8t gives densities 0.483/0.517 and a gap 0.099t, V1=1.0t gives 0.415/0.585 and a gap 0.525t. No
warning and no MeanFieldConvergenceError, so the state counts as converged. Measured in the exact loops,
spinful and spinless; the KPM and jax loops have the same default by reading.

Right: The same calls at s=1 give 0.00002, 0.00015 and 0.2021 for the moment, and for the CDW 0.500/0.500 and
0.470/0.530 with a gap 0.183t. Independent route: the gap equation 1 = (U/Nk) sum_k 1/(2 sqrt(|f_k|^2+D^2)),
solved in numpy on the same 8x8 mesh, has no solution at U=2.0t and 2.3t (moment 0) and gives 0.202175 with a
gap 0.50544t at U=2.5t. With tol=1e-7*s the package gives these numbers at s=1e-3 too, and for the CDW
0.500/0.500 and 0.4698/0.5302 with a gap 0.181t. The U=2.3t case is a comparison on the same 8x8 mesh: on a
300x300 mesh the gap equation gives a small moment 0.0635 there, and at U=2.0t it gives 0.0002, so at U=2.0t
there is no magnet on any mesh worth using.

### dims-1. h.get_ldos() of a periodic system with the default options is not the local density of states: nk=10 with delta=0.001 gives almost zero between the levels of the mesh and a value hundreds of times too large on them

`ldos.py:452`, round 3.

Repair (done): in 1D the default is the decimation. In 2D and 3D it is the sum over a k-mesh with a broadening
of 0.05 and 1/6 of the largest hopping. The number of k-points per direction follows from the velocity of the
electrons, estimated from the hoppings and their lengths, so supercells, long or skewed cells, ribbons and
slabs are all resolved. A smaller `delta` takes the decimation in 2D and the tetrahedra in 3D. The first
version took the tetrahedra in 3D, which gave 0.003 for 0.143 in a folded cubic cell, and the second one
counted k-points per site and was off by 18 percent in a cell of 50x1

Before and after: against the exact sum at the same broadening: at most 0.4 percent in 2D (square, triangular,
honeycomb, cells up to 50x1, a sheared cell, hoppings of 2.7) and 2 percent in 3D

Test: tests/ldos/test_ldos_default.py

Now: Spinless chain, h.get_ldos(e=E), nothing else given: 0.00040, 0.00078, 63.6, 0.00067, 0.0048 at E=0, 0.3,
0.618, 1, 1.5. The same chain written as a cell of two sites gives 31.8 at E=0. Square lattice 0.0027, 0.0006,
0.0054 at E=0.3, 0.7, 1.3; honeycomb 0.0017, 0.0021, 0.0131; cubic 0.0034, 0.0052, 0.0015, and 16.2 at E=2.
The zigzag ribbon of the guide page: sum over the sites 0.072 at E=0.1 and 0.350 at E=0.5; at E=0 (the call of
the page) 382. h.get_multildos() of the chain (default nk=100, delta=0.01) gives 0.650, 0.044, 0.651, 0.067,
0.087.

Right: Chain, 1/(pi sqrt(4-E^2)): 0.1592, 0.1610, 0.1673, 0.1838, 0.2406 at the same energies, for any cell.
mode='green' and integration='triangle' of the same function give these numbers to 1% or better. Triangle:
square 0.2018, 0.1594, 0.1293; honeycomb 0.0569, 0.1585, 0.2302; cubic 0.1430, 0.1433, 0.1438, 0.1408. Ribbon:
1.061 at E=0.1, 19.22 at E=0.5, 306.3 at E=0, equal in 'green' and in 'triangle' with nk=2000. The share of
the two edge sites at E=0 is 0.813, and the guide quotes the 0.745 of the default mesh.

### dims-2. h.get_drude_weight() with the default options is wrong by up to a factor of 11 in a chain, 3 in 2D and 1.5 in 3D, because nk=20 does not resolve the default T=0.05

`conductivity.py:264`, round 3.

Repair (done): a metal takes the sum-rule weight minus the interband weight, both from one diagonalization,
and an insulator the sum over the Fermi surface, which has the thermal carriers only. The band edges are
followed between the points of the mesh, so two folded bands that touch count as a metal. The default is
`nk=200` in 1D and 40 in 2D and 3D. The first version gave a negative weight for a gap below the spacing of
the mesh, and the second one no weight for a half-filled chain with two sites

Before and after: chain at the defaults: 2.000 -> 0.6360 at onsite 0 and 0.055 -> 0.6249 at 0.37, square 1.011
-> 0.4046, cubic 0.513 -> 0.3339, all converged to 1e-4

Test: tests/conductivity/test_optical_conductivity.py, `test_drude_weight_does_not_depend_on_the_cell`,
`test_drude_weight_of_a_half_filled_chain_with_two_sites` and `test_drude_peak_of_a_chain_at_the_defaults`

Now: Spinless chain, h.get_drude_weight()[0,0] for the onsite energies 0, 0.2, 0.37, 0.5, 0.8, 1.1: 2.000,
0.143, 0.055, 0.571, 0.183, 0.776. Square lattice: 1.011, 0.132, 0.244, 0.516, 0.220, 0.365. Cubic lattice:
0.513, 0.260, 0.266, 0.322, 0.240, 0.332. In the chain and the square lattice at onsite 0 the Drude weight
comes out 3 and 2.5 times larger than the total weight of h.get_sum_rule_weight() (0.631, 0.404), which cannot
be. The Drude peak of h.get_optical_conductivity(energies=[0.]) with the defaults (nk=20, delta=T=0.1) is off
too in a chain, by up to a factor of 1.8: 10.15, 4.75, 3.53, 6.80, 4.94 for 0, 0.2, 0.37, 0.5, 0.8.

Right: Direct numpy sum of (-df/dE) v^2 at T=0.05 on 20000, 1000^2 and 160^3 points: chain 0.636, 0.633,
0.625, 0.616, 0.583, 0.531 (2/pi at T=0 and onsite 0); square 0.405, 0.402, 0.398, 0.393, 0.377, 0.356; cubic
0.334, 0.333, 0.331, 0.328, 0.319, 0.305. The sum-rule weights of the same bands are close to these numbers,
as they have to be for one band. The peak of the chain D/delta at T=0.1: 6.34, 6.31, 6.23, 6.14, 5.80.

### multiorbital-1. h.add_pairing() with the default mode 'swave' pairs every orbital of an atom with every other orbital of the same atom, so the gap of a doped TMDC is half of Delta

`sctk/pairing.py:476`, round 3.

Repair (done): each orbital is paired with itself

Before and after: TMDC: `add_pairing` equals `add_swave` at five random momenta

Test:
tests/superconductivity/test_analytic_bdg_spectra.py::test_onsite_swave_pairs_each_orbital_of_an_atom_with_itself

Now: three_band_tmdc('MoS2',soc=False), onsite 0.95, delta=0.05, 49x49 k-points:
h.add_pairing(mode='swave',delta=0.05) gives min|E| = 0.0235, with the anomalous block 0.05*ones(3,3) between
the three orbitals. mode='swaveA' (0.3) on a honeycomb with two decoupled equal copies per site changes the
levels at one k from +-2.0042, +-2.3042 to +-1.8698, +-2.1490, +-2.4698.

Right: 0.0500 = Delta. An s-wave singlet Delta on each orbital gives E = sqrt(eps^2+Delta^2), computed by hand
from the bands of the normal state: 0.050003. h.add_swave(0.05) gives 0.050003 too, and the guide
(superconductivity.md) says that both calls give the same gap. Two decoupled copies must give the levels of
one copy.

### guide1-1. The Berry curvature operator, h.get_bands(operator='berry'), depends on the cell in which a site is written, breaks the threefold symmetry of the crystal and gives some states of the guide's own figure the wrong sign

`topologytk/green.py:400`, round 3.

Before and after: operator berry takes the positions of the sites. Doublet at M (Kane-Mele 0.1, Rashba 0.1):
operator +-1.33486; the reference of the test was +-0.98605 (velocities of h.get_hk_gen(), cell gauge) and is
now +-1.33486. Guide: map mean 6.2920 = 2 pi x 1.0014, operator mean 1.0000 on 24x24, figure maximum 13.43.

Repair (done): The reference of the doublet test moves to fixed positions, since it encodes the defect. The
guide writes Omega/2pi wherever the value of the operator is meant, and says that the map gives Omega without
1/2pi. GAUGE paragraph of topology.berry_curvature wrapped.

Test: tests/operators/test_operator_berry_sparse.py (reference velocities at fixed positions, one helper for
both Kubo tests), tests/topology/test_berry_operator_chern.py (C3 and cell of site B)

### guide1-3. Documentation: h.get_fermi_surface() returns pi times the spectral function A(k,w=E) that the guide says it computes

`documentation/guide/spectral-functions.md:88`, round 3.

Before and after: text said A, now pi A (16.381 against 5.2141 of A)

Repair (done): code keeps its normalization; colorbar label of the figure moved and figure rendered

Test: none, text only

### guide1-4. Documentation: the operator 'berry' is the Berry curvature divided by 2 pi, while the guide says that it is the curvature Omega

`documentation/guide/quantum-geometry.md:310`, round 3.

Before and after: text said Omega (83.13), now Omega/2pi (13.27)

Repair (done): same factor said for szberry, KDOS and Kramers doublets; figure rendered

Test: none, text only

### guide2-1. The magnon momentum has the opposite sign in method='rpa' (the default) and 'pair' than in method='tdhf': where E(q)!=E(-q), h.get_magnon_bands() gives the dispersion of -q

`chitk/chiAB.py:59`, round 3.

Repair (done): the scans of magnons and plasmons take the response at -q, so the mode at q moves an electron
from k to k+q. The responses at a given q keep their convention

Before and after: twisted ferromagnet: the Larmor mode at q=1/6 -> -1/6, where the TDHF has it

Test: tests/chi/test_mode_momentum.py, two tests

Now: Chain with hopping exp(+-0.35i) for the two spins, U=8, field 1.0, saturated along -z, nk=12. q=+1/12:
rpa and pair 1.9922, peak of get_spinchi_ladder 1.990. q=-1/12: 1.6767. q=+1/4: 1.8240, q=-1/4: 1.2163.
Honeycomb ferromagnet of magnons.md plus add_sublattice_imbalance(0.5), nk=6: at K rpa and pair give 4.7592,
5.1099 and tdhf gives 4.8728, 5.0569; at K' the two are exchanged. Plasmons, the same: honeycomb with
tij=[1,0.25], Haldane 0.08, imbalance 0.7, V1=1.5, q=(1/6,1/3), nk=6: the highest poles of get_plasmon_bands
are 5.552, 5.596, 6.166, and at -q 5.573, 5.619, 6.440. Bare get_chi, same model, nk=12: the first line is at
1.780 at K and at 1.170 at K'.

Right: q=+1/12: 1.6767, q=-1/12: 1.9922, q=+1/4: 1.2163, q=-1/4: 1.8240, the energy of the state created by
sum_n exp(iqn) S+_n on a ring of 12 sites, diagonalized in real space with numpy. method='tdhf' gives the same
four numbers. For the plasmons, get_exciton_energies(kernel='exchange'), which is the RPA with the electron at
k+Q, gives 5.618, 5.642, 6.440 at +q and 5.552, 5.596, 6.166 at -q, and the largest free transition
e_c(k+q)-e_v(k) is 6.453 at +q and 6.181 at -q. For get_chi, get_exciton_structure_factor with zero
interaction has its first line at 1.170 at K and 1.780 at K'.

### guide2-3. Text only: the 'optical branch' of the antiferromagnetic chain in magnons.md is a longitudinal mode (Sz) below the electron-hole continuum, and the page calls it an optical magnon branch inside the continuum

`documentation/guide/magnons.md:52`, round 3.

Before and after: optical branch inside the continuum, now longitudinal bound state below it (2.73t against
3.14t at q=pi)

Repair (done): as proposed

After the review: text says magnon and spin-flip continuum, no longitudinal branch

Test: none, text only

### guide3-1. The Kondo chain with a coupling to the two neighbors: the guide snippet, its figure script and the example return another state than the text says, an even V(k) that is a saddle 0.19t above the state described

`documentation/guide/kondo-lattice.md:808`, round 3.

Before and after: V 0.3891,0.3891 with E=-1.31231 -> +-0.4977i with E=-1.50347, levels +-0.995 at pi/2

Repair (done): seed ([1j,-1j],[0.0]) and a paragraph on the even state

Test: none, seed of a text and an example; run whole

### guide3-3. Text and figure only: the MAR currents printed in the guide are 4 to 5 percent below what the snippet gives, and the junction is called transparency 0.5 while it is 0.64

`documentation/guide/transport.md:524`, round 3.

Before and after: 0.050 0.063 0.065 0.127 0.142 0.210 to 0.053 0.066 0.068 0.133 0.149 0.219; transparency 0.5
to 0.64

Repair (done): the example has the same wrong label of the hopping, and its current axis said e Delta/h
instead of e t/h, both corrected; transport_finitev.png not rendered, only a comment of its script moved

Test: none, text only; snippet run gives 0.05251 0.06621 0.06793 0.13313 0.14851 0.21903

### scripts-1. examples/2d/custom_embedding plots a DOS that is not the one of the embedded cell: the selfenergy enters with the wrong sign and is not the selfenergy of the lattice

`examples/2d/custom_embedding/main.py:52`, round 3.

Before and after: DOS with the vacancy at eta=0.01, E=0.3,0.9,1.5: 0.1110,0.0123,0.0044 ->
0.3882,0.8567,0.6188

Repair (done): selfenergy from bloch_selfenergy, one eta

Test: none, example only; run whole

### scripts-2. examples/transport/floquet_keldysh_mar: the current is labeled in units of e Delta/h but it is in e t/h, ten times smaller, and the T of the legend is not the transparency

`examples/transport/floquet_keldysh_mar/main.py:26`, round 3.

Before and after: at 1.5 Delta 0.788 -> 7.88 e Delta/h (T=1), 0.219 -> 2.19; legend 0.1,0.5,1.0 ->
0.04,0.64,1.00

Repair (done): current divided by delta, legend with the normal transparency

Test: none, example only; run at three voltages, the 40 exceed the cap

### scripts-3. examples/1d/dos_GF divides the Green's function DOS by pi a second time, so the two curves that it compares differ by a factor pi

`examples/1d/dos_GF/main.py:18`, round 3.

Before and after: median ratio Green/ED 0.3183 -> 1.0000

Repair (done): get_dos already has the 1/pi

Test: none, example only; run whole

### scripts-4. examples/latticegas/grand_canonical calls lg.mu the chemical potential, but it enters the energy as +mu n, so its filling curve goes down with the chemical potential

`examples/latticegas/grand_canonical/main.py:27`, round 3.

Before and after: filling 0.40->0.04 falling with mu; now 0 to 0.333 growing, peak 7.58 at 0.677*2pi (K at
0.667)

Repair (done): lg.mu[:]=-mu, periodic cell, scan to 3

Test: none, example only; run whole

### scripts-5. examples/1d/phase_lutchin: the axis called Zeeman field is displaced by 0.5 from the field of the Hamiltonian, so the topological phase appears at zero field

`examples/1d/phase_lutchin/main.py:19`, round 3.

Before and after: axis shifted by 0.5 -> 99.97 percent of the 160x160 points agree with |field|>|pairing|

Repair (done): add_zeeman(x1) and x from -0.5 to 1.5, which avoids |field|=|pairing| on the grid

Test: none, example only; run whole

### scripts-6. Wrong axis or curve labels in seven example figures: T=Delta/2 is T=0.12 Delta, the names of two Berry curvatures are exchanged, a 1/lambda color is the potential, and a point index is given as q in units of pi

`examples/transport/N_TSC_finite_T/main.py:29;`, round 3.

Before and after: labels: T=0.12 Delta, Green/Wilson, color 1/lambda up to 1.70, q 0 to 1 and 0 to 2 in pi,
ticks G,K,M at 0,46,69

Repair (done): label corrected, temperature kept; ticks read from BANDLINES.OUT, order of the path kept

Test: none, labels only; all run, the 2d ones with two numba threads

## Wrong numbers with a documented option

### bsereal-1. Excitons and TDHF magnons of a mean field converged at a finite temperature silently take the occupations of T=0, so a stable magnet shows an imaginary mode and wrong magnon energies

`bsetk/pairbasis.py:68`, round 1.

Before and after: bichain U=3 nk=8: T=0.3 gave 0.3459j at Q=0 and 0.33676 at Q=1/8, T=0.1 gave 0.0116j; now
ValueError for both (Fermi weights off the step by 5.3e-2 and 9e-5). T=1e-7 and T=0.03 unchanged (0.47944442).

Repair (refused): bound 1e-6 on |f_T-step| at k and k+Q, metal=True included, and in PairOracle on the coarse
mesh and at every visited point; one message for excitons and magnons, which asks for a lower T and names
get_magnon_bands(method='pair') for magnons

Test: tests/magnon/test_goldstone.py::test_a_loop_at_a_temperature_near_the_gap_is_refused (fails on the old
code)

### bsereal-2. At finite Q the pair basis checks the gap on the points k but not on k+Q, so it creates electrons in occupied states of a metal and returns excitons from them

`bsetk/pairbasis.py:105`, round 1.

Before and after: two-orbital chain nk=9: Q=1/18 gave 1.01643, Q=0.03 1.02812; now ValueError. Gapped version
(onsite 2.6) unchanged: 1.69261, 1.70482

Repair (refused): check_window in PairBasis when metal=False; PairOracle already had the check at k+Q; message
names metal=True for the TDHF magnons

Test: tests/bse/test_bse_guards.py::test_a_pocket_at_the_shifted_points_is_refused (fails on the old code);
model of test_exciton_chern.py::test_lift_reproduces_a_projected_one_body_operator got a gap

### optics-2. The static response of an insulator from the nonlinear recursion is wrong by a factor of 6 to 8 at third order with the default nk and delta, and by orders of magnitude for a smaller delta, because a mesh error is divided by w^n

`conductivitytk/nonlinearkernel.py:525`, round 1.

Before and after: no number changes; honeycomb gap 1, order 3, w=0, defaults, nk=20: -0.0496 silent (converged
-0.398) to the same number with a warning (estimate 0.72 in 0.082 of sigma); nk=40 silent; sibling
shg_conductivity of a Haldane magnet with gap 0.3 at nk=20 is 84 percent off, now warned too

Repair (done): warning above 1 percent from F(0)/(w1..wn) at T=0, only for an insulator with half gap above T
and total frequency below the gap; also in shg_conductivity (grid, velocity gauge) and the rectified/shift
current

After the review: warning above 1 percent from F(0)/(w1..wn) at T=0; only when all bands are further than T
from the Fermi level and the summed field frequency is below the gap; the message says can be as large as,
since at finite T with a small gap the estimate is 2 to 30 times (once 170) above the error; also in
shg_conductivity (grid, velocity gauge) and the rectified and shift currents; guide says to keep delta above
1e-3 t at third order because of rounding

Test: test_mesh_error_of_the_static_response_is_reported

### optics-3. The optical conductivity with only nv= or only nc= is zero, without a message

`conductivitytk/kubowindow.py:67`, round 1.

Before and after: nv=4 alone sigma_xx(1.5)=1.9e-15 (right 0.2193-0.0167j) to ValueError; nv=4,nc=4 and an
explicit 0 unchanged

Repair (done): raise when only one of nv, nc is given

Test: test_window_needs_the_bands_of_both_sides, fails on the old code

### topo2-2. h.get_bands(operator=...,num_bands=...) of a non-Hermitian Hamiltonian gives wrong operator weights in every degenerate level

`nonhermitiantk/bandstructure.py:95`, round 1.

Before and after: honeycomb 4x4, Gamma, num_bands=20, 9-fold levels: 0.5402 and 0.5982 -> 0.5625 (SVD trace
0.5625); spinful 1.1678 -> 1.125; sz -0.88..0.44 -> +-1

Repair (done): orthonormal_levels on both routes; a level cut by num_bands stays arbitrary

Test:
tests/nonhermitian/test_nonhermitian_degenerate_levels.py::test_the_weight_of_a_level_with_num_bands_is_its_trace

### topo2-4. h.get_bands(ewindow=...) of a non-Hermitian Hamiltonian ignores ewindow when there is no operator

`nonhermitiantk/bandstructure.py:85`, round 1.

Before and after: nk=40, |e|<1: 80 energies -> 42, as with an operator; num_bands=6 with |e|<0.3: 60 -> 4;
empty window shape (0,) -> (2,0) and (3,0)

Repair (done): callback still sees every energy; ewindow takes the complex energy

Test: none, a dropped keyword

### states-2. The boundary selfenergy of Embedding(h,selfenergy=) is put on bulk sites of a lattice whose sites have different numbers of neighbors (Lieb)

`potentials.py:302`, round 1.

Before and after: periodic Lieb 7x7 cell: 111 -> 27 edge sites, central LDOS at E=0 0.160 -> 7.8016, equal to
the numpy inversion on all sites; chain of 10, triangular 800-site cell, honeycomb 5x5 and cubic 4x4 keep
their edge sites; finite Lieb flake unchanged and still wrong (0.160)

Repair (done): periodic h: a site with a bond to another cell. Finite h: limit stated in the docstring, no
raise, since the neighbor counts cannot tell a Lieb flake from a square one with corners and a rule by
sublattice breaks a correct A-B-A piece. Consequence for periodic h: sites around a vacancy (21 to 18) and on
the open sides of a ribbon cell (26 to 16) lose the selfenergy, a one-site cell gets it

Test: tests/embedding/test_embedding_boundary_sites.py

### kondo-2. get_mean_field_hamiltonian called on a converged Kondo lattice mean field adds a second hybridization and a second multiplier on top of the first, with no message

`kondolattice.py:276`, round 1.

Before and after: rerun on h2: energy -0.236949 and V in H 0.863 before, now ValueError; restart on h gives
0.782835 and 0.373742, unchanged. Sibling SpinonHamiltonian, chain J1=1: hopping 0.2394 became 0.4788 on a
rerun, now ValueError; restart on h with mf=h2 gives 0.2394

Repair (refused): refuse on the mark constraint_lambda, also for SpinonHamiltonian, which has the same defect

Test: test_restart_goes_on_the_lattice_and_not_on_the_converged_state in
tests/kondolattice/test_kondolattice.py and tests/spinon/test_spinon_constraint.py (both fail on the old code)

### ultrascf-2. u.get_kdos_bands(mode='KPM') with scale=None gives peaks much narrower and taller than delta away from the middle of the spectrum, where the guide says that every peak has the half width delta

`ultracelltk/observables.py:113`, round 1.

Before and after: text only, no number changes

Repair (done): text only, as decided: half width delta at the center, delta*sqrt(1-((E-c)/s)^2) toward the
edges

After the review: 0.3 delta at the lowest level, 0.5 delta near -2.2t

Test: none, text

### chi-1. A frequency grid that starts above zero gives magnons, plasmons and RPA poles at a wrong frequency, with a small imaginary part that says they are sharp

`chitk/rpa.py:262-271`, round 1.

Before and after: Neel honeycomb q=1/8: grids from 0.6, 1, 1.8, 2.9 gave 0.3739, 0.2214, 0.1063, 0.0376 ->
0.4737 (own RPA 0.4736); q=1/4 0.8642; dimer 0.4235, 1.1674 -> 1.4143; grid from 0 unchanged

Repair (done): grid continued to zero with step max(largest step, delta), delta=0.1 when not given as in
chiAB_q

Test: test_rpa_kernel_poles.py dimer, test_pair_magnon_sectors.py grid above the magnon, fail on the old code

### chi-3. The charge RPA accepts a Hubbard U on a spinless Hamiltonian and dresses it with U/2, a number that belongs to no model

`chitk/densitychi.py:74`, round 1.

Before and after: spinless U=2: -0.15516 -> ValueError; U=0 and spinful unchanged

Repair (refused): reject_spinless_U of the mean field, spinless only

Test: test_a_hubbard_U_on_a_spinless_hamiltonian_is_refused; _h() of the file has_spin=True

### spinwave-2. NN_exchange ignores filling= in the default mode='supercell', and mode='spiral' takes the LDOS profile at the old Fermi level

`magneticexchange.py:16`, round 1.

Before and after: triangular filling=.5 from h at .05: +0.0927 -> -0.04217 (nk=20); ionic honeycomb shifts
supercell -0.01191..-0.0058 -> -0.0062, spiral -0.00068..-0.00945 -> -0.00933

Repair (done): set_filling on a copy first, the later one of the spiral mode kept

Test: tests/magnon/test_spin_spiral.py::test_the_exchange_at_a_filling_does_not_depend_on_the_zero_of_energy,
both modes fail on the old code

### qpikpm-2. get_qpi in its default mode='response' breaks the symmetry of the lattice when an energy is on a level of the mesh, E=0 included

`chitk/epsilon.py:52`, round 1.

Before and after: square nk=20 E=0 maximum 33.9 with asymmetry 20.2, now 28.221 and 1e-13; nk=12 52.2 to
5.351; Lieb E=0 407 to 8.442; kagome E=-2 200 to 29.74

Repair (done): mean of the maps at omega-tol and omega+tol, tol=1e-9 of the largest level

Test: tests/fermisurface/test_qpi_convolution.py::test_nesting_function_at_a_level_of_the_mesh

### qpikpm-3. The vacancy of get_qpi_impurity is a fixed onsite energy of 100, so it is no vacancy when the Hamiltonian is in meV

`qpitk/impurity.py:10`, round 1.

Before and after: LDOS*t on the vacancy at t=2700 0.084 (clean value) to below 1e-6; neighbours equal to the
lattice without the site within 1e-3 at t=1 and 2700

Repair (done): 1e5 times htk.symmetry.largest_hopping(h), or 1e5 without any matrix element; an explicit
strength stays absolute

Test: tests/fermisurface/test_qpi_impurity.py::test_vacancy_is_a_removed_site_in_any_unit_of_energy

### transport-3. The finite-temperature didv misses a narrow level at some voltages, with no warning: 0.3 to 0.7 percent where epsrel is 1e-4

`transporttk/thermaldidv.py:133`, round 1.

Before and after: side level: temp=0.02 tp=0.05 V=0.046 0.994085 -> 0.988103 (exact 0.988103); temp=0.05
V=-0.045 0.999541 -> 0.996060; tp=0.03 0.999175 -> 0.995784; batch and scalar branch equal

Repair (done): confirm=True, epsrel=1e-5, one rule for the batch and the energy by energy branch, limit of 200
panels; the Keldysh convolution keeps scipy quad at 1e-4 (one node takes seconds, not measured); 2D slices
keep 1e-3, now confirmed

Test: test_a_level_between_the_nodes_of_the_thermal_average (fails on the old code)

### builders-1. ribbon.bulk2ribbon(h) turns the geometry of the ribbon to x but not the spins, so a spin-orbit ribbon of the honeycomb lattice has its spin axes 30 degrees off its own positions

`ribbon.py:62`, round 1.

Before and after: honeycomb Rashba 0.4 n=6: <sx> 0.181,-0.215,-0.218,-0.297 -> 0; E(k)-E(-k) with field along
the ribbon 0.199 -> 0; Nambu route difference 0.117 -> 0

Repair (done): spins turn with the crystal (rotate_spin.turn_spins_with_crystal, shared with films); an
in-plane anisotropic exchange (J1x mean field) is refused, message names multicell.bulk2ribbon;
global_spin_rotation keeps a sparse matrix sparse; dead ribbonizate.hamiltonian_bulk2ribbon (raised at its own
import) removed

Test: tests/ribbon/test_spins_turn_with_the_crystal.py, fails on the old code

### builders-2. multilayer_graphene labels the sublattices wrongly when the stacking goes between A and C, so ABCA, ACB and AC have layers with A and B exchanged

`specialgeometry.py:340`, round 1.

Before and after: same defect as states-1: gap 0.0 -> 0.2

Repair (done): one repair with states-1

Test: same as states-1

### kernel-1. The labels K and K' of a cell with |a1| != |a2| at 60 or 120 degrees are a point that is no corner of the zone, with no error

`kpointstk/labels.py:11`, round 1.

Before and after: K of the honeycomb cells [1,2],[2,1],[3,1],[1,4],[5,6], also strained: (-1/3,-1/3) (min|E|
1.0 on [1,2]) -> ValueError naming g.get_unfolded_kpath, whose path gives min|E|=2e-16; K and K' no longer in
BANDLINES.OUT of the default path there. Unchanged: [1,1],[2,2],[3,3],sqrt3,[1,2] then [2,1],strain 0.05 with
and without 2x2,kagome,triangular,twisted bilayer

Repair (done): criterion from the recorded supercell matrix applied to an ideal hexagonal cell when the first
cell is at 60/120 degrees, to the actual cell otherwise (a hexagonal supercell of a rectangular cell keeps K).
klist.get_klist, default_v2, custom_klist (alias custom) and write_klist removed: no caller

Test: tests/geometry/test_kpoint_labels.py::test_K_is_the_dirac_point_or_is_refused, fails on the old code

### probe-4. HT.get_dos(ic=-1) and an ic past the last central cell return the DOS of a lead cell, with no message

`transporttk/fullgreen.py:36`, round 2.

Before and after: 0.5|3,-3|-0.5, E=0.3, delta=0.05: ic=-1 0.29274 -> 0.029244, ic=-2 0.32647 -> 0.036614, ic=2
and -3 refused; ic=0 and 1 keep their bits

Repair (done): negative ic counts from the last central cell, IndexError outside; with no central region only
ic=0 (first cell of the right lead) and ic=-1 (last of the left one) are accepted, with their present values

Test:
tests/transport/test_junction_dos_normalization.py::test_the_dos_of_each_central_cell_and_the_last_one_by_minus_one

### embed-2. embed_hamiltonian of a periodic Hamiltonian puts the selfenergy in one cell for get_ldos, get_gf and get_density_matrix, and in every cell for get_kdos

`embeddingtk/embedded.py:27`, round 2.

Repair (done): the selfenergy of a periodic Hamiltonian enters in every cell in all the routines

Test:
tests/embedding/test_embedding_selfenergy_density_matrix.py::test_the_selfenergy_of_a_periodic_crystal_is_in_every_cell

Now: Chain with t=1 and the metallic selfenergy -1j, delta=1e-2: eb.get_ldos gives 0.10610, 0.11651, 0.09855
at E=0, 1, 2.5, and the mean over k of eb.get_kdos of the same object gives 0.14207, 0.14602, 0.08626. Zigzag
ribbon of width 4 with the metallic edge of examples/embedding/embedded_ribbon, E=0: LDOS 0.301 on the edge
site and 0.593 on the third site.

Right: With the lead on every cell, which is what the selfenergy of the unit cell means and what get_kdos
draws: the k-sum of [E+i delta-H(k)-Sigma]^-1 gives 0.14207, 0.14602, 0.08626 for the chain, and a ring of 400
sites with -1j on every site gives the same to 1e-15. For the ribbon 0.107 and 0.041. A momentum k is only
defined if every cell has the selfenergy, so the sum over k of get_kdos has to be the DOS. get_gf does
1/(G0_loc^-1-Sigma), which is a lead on a single cell of the infinite chain: that formula gives 0.10610 and
0.11651 at E=0 and 1, the numbers of get_ldos. So the finding is that two routes of one object answer two
different problems. The right value is stated for the reading of get_kdos, the selfenergy in every cell. It is
not the refuted embedding-ldos-11 of sweep 17: that one is Embedding(h,selfenergy=), where h is declared a
finite system. Here the crystal stays periodic.

### embed-4. scf.total_energy of the mean field of an Embedding is only the double counting, so it orders the solutions the wrong way

`embedding.py:197`, round 2.

Repair (done): the loop returns `scf.total_energy=None`, and `get_total_energy` of an Embedding raises. The
energy of an embedded cell is not implemented

Test: tests/embedding/test_embedding_mean_field.py::test_an_embedded_cell_has_no_total_energy

Now: Chain with t=1 and one interacting site, U=5, onsite -U/2, hubbardscf(Embedding(h,m=m),U=5,fermi=0):
total_energy is -1.2500 for the nonmagnetic solution and -0.8000 for the one with a moment (n_up=0.800,
n_down=0.200), so the nonmagnetic one looks lower by 0.45. The two numbers are -U n_up n_down.

Right: The same two self-consistent solutions on a ring of 202 sites with U on one site have the energies
-258.4548 and -258.5022, so the state with the moment is lower by 0.047. Embedding.get_total_energy returns
0.0 and the loop adds the double counting to it.

### models-1. The sign of the Ising spin-orbit coupling of NbSe2, TaS2, SOC_TMDC and valence_TMDC depends on the unit cell of the same triangular lattice

`specialhopping.py:126`, round 2.

Before and after: spin up hopping to +(1,0), SOC_TMDC: -i in the cells [[1,0],[1,1]], [[1,0],[1,2]],
[[2,1],[1,2]], [[3,1],[2,3]], now +i as in the default cell; valence_TMDC(soc=0.2) phase -0.2 pi, now +0.2 pi.
The default, 2x2 and 3x3 cells are unchanged

Repair (done): the set of directions closest to -x, fixed in space; for a crystal turned with g.rotate() the
sign changes at 30 degrees, said in the docstrings

Test: tests/hopping/test_phase_c3_amplitude.py::test_the_ising_coupling_does_not_depend_on_the_cell, fails on
the old code

### ops-1. h.get_operator('site',index=i) of a multi-orbital model projects on every orbital at that position, so the DOS of each of the three orbitals of MoS2 is the total DOS

`operators.py:790`, round 2.

Before and after: three_band_tmdc: sum of the three site projectors 3 -> 1 times the identity; vev of index 0
[1.0855,0.4572,0.4572] -> [1.0855,0,0]

Repair (done): built from the index through _site_diagonal, one path for normal and Nambu

After the review: algebra.trace takes the sparse trace for a sparse matrix; dense path unchanged; get_site
stays sparse

Test: test_site_operators_of_a_three_orbital_model_hold_two_electrons, fails on the old code

### ops-3. A multiple of the IPR operator loses the localized basis of a degenerate level, so 2*ipr gives the value of ipr and ipr/2 a quarter of it on the zigzag edge states

`operators.py:122`, round 2.

Before and after: zigzag edge states at k=0.45, ipr 0.82168: 2*ipr 0.82168 -> 1.64336, ipr/2 0.20542 ->
0.41084, -ipr -0.41084 -> -0.82168

Repair (done): a multiple keeps the localized basis; a sum or a product takes the basis of the first operator
that has one, as in a list of operators

Test: test_multiples_and_sums_of_the_ipr_on_the_zigzag_edge_states, against a mass of 1e-4 that lifts the
level, fails on the old code

### mfload-1. On a non-Hermitian Hamiltonian, h.get_vev() of an operator without a matrix (unfold, valley, a function of the state) takes the eigenstates of a Hermitian matrix, so the value is wrong with no message

`vev.py:102`, round 2.

Before and after: 4-site chain with gain and loss, nk=20: unfold 0.35910 -> 0.39895, occupation of the
identity [0.22086 0.79180 0.27593 0.71142] -> [0.16807 0.84285 0.25369 0.73539], honeycomb valley [-0.01213
-0.03275] -> [-0.00501 -0.03988], all equal to the matrix-sign projector; a Hermitian h keeps its code path
bit for bit

Repair (done): biorthogonal states with the real part of the energy as in biorthogonal_dm; a non-Hermitian
Nambu h is refused as in the matrix route; spectrum.ev2d and selected_bands2d, which take eigh for any h,
refuse a non-Hermitian h with check.require_hermitian

Test:
tests/nonhermitian/test_unfolding_non_hermitian.py::test_the_expectation_value_of_the_unfolding_is_the_biorthogonal_one

### mfload-2. A converged Hamiltonian given as mf= is not the starting point that the guide says: its hopping and its fields are added a second time, and the loop can go to another state

`scftk/mfconstrains.py:392`, round 2.

Before and after: chain U=6 B=0.5 filling 0.3 nk=101, restart with mf=hmf: m -0.6 E -0.905314 -> m 0.5881 E
-0.305767 (the converged state), nk=20: -0.6 -0.900473 -> 0.5 -0.316375, B=0.1 nk=20: 0.3 -0.486586 -> 0.6
-0.540473; at fixed fermi=hmf.fermi nk=101: m -0.7921 -> 0.5881

Repair (done): option B in every loop; for the output of a loop the shift to its Fermi level is undone too,
since the difference alone holds -mu and a restart at fermi=mu still left the state (0.5881 to -0.7921); an
Embedding result is accepted as mf=

After the review: h.loop_shift, the sum of the chemical potentials that the loops subtracted, written at the
end of each loop and linear in the Hamiltonian algebra; obj2mf undoes the difference of the records of mf and
h0, so it needs no fermi=. The jax test: tol=1e-9 alone still fails, since the staggered moment has a free
angle around the field that rounding chooses (mean fields differ by 0.11 to 0.49), so the guess is now across
the field, tol unchanged, and it passes on both trees

Test: tests/scf/test_restart_from_a_converged_state.py

### chiloc-3. The response at q=0 is another number when the zero of q carries the rounding of a scan, since the uniform point is tested by exact equality

`chitk/channelchi.py:611`, round 2.

Before and after: q=-1.1e-16 (middle of np.arange(-0.5,0.51,0.1)) and 1e-12: ferromagnetic chain at filling
0.2 zz -0.159122 -> -0.149371, charge -0.187758 -> 0; attractive chain at held filling charge -0.012205 -> 0;
q=0, 1e-7 and 1/40 unchanged

Repair (done): is_uniform compares q to a reciprocal lattice vector within 1e-9

Test: test_the_middle_of_a_scan_in_q_is_the_uniform_point, fails on the old code

### shg-2. A scan of Fermi levels at T=0 gives a Hall conductivity that depends on the other levels of the scan, up to 28% off at one level

`conductivitytk/kpmkubo.py:1161`, round 2.

Before and after: Rashba-Zeeman honeycomb nk=6 delta=0.1 T=0, 31 levels: largest scan-single difference 0.082
to 2e-13 (Lorentz kernel 0.062 to 6e-12), at T=1e-3 0.037 to 2e-13; mu=-0.5 in a scan 0.2102 to 0.29193.
T=delta and single levels with the Jackson kernel change by 1e-9 or less; the Lorentz kernel changes by up to
1e-3 to the value of a converged ne (single -0.5: 0.27292 to 0.27283, ne=2000 now the same). Siblings:
sum_rule_weight at T=0 0.22339 to 0.22359, 0.25421 to 0.25338; orbital_magnetization at its default T=0,
delta=0.05, small Haldane flake: M(-0.1) -0.105 to -0.147, a staircase in the Fermi level before; both
unchanged for T above two node spacings

Repair (done): panels cut at every Fermi level (and at 8T, 40T around it) when T is below two node spacings,
Gauss-Legendre in theta instead of in energy, since the integrand has a 1/sqrt end there; nodes run in blocks
of ne, so the memory of a long scan is the one of a single level; closed-form Chebyshev coefficients of the
step for the two siblings

Test: test_hall_conductivity_of_a_level_does_not_depend_on_the_scan,
test_the_slope_at_zero_temperature_does_not_depend_on_the_step, both fail on the old code

### classical-2. SpinModel.minimize_energy(theta0=,phi0=) returns a collinear guess as the minimum, also when it is the maximum of the energy: the torque of a collinear state is zero, and the minimizer stops at the first step with no message

`classicalspin.py:219`, round 2.

Before and after: triangular ferro guess E/N +6 -> -3; square Neel guess b=2,8,14 -4 -> -4.125,-6,-10.125;
random starts and a guess at a minimum bit for bit

Repair (done): second minimization from the tilted result, only for given angles, kept only if lower by
1e-9*scale*N

Test: tests/classicalspin/test_classicalspin.py::test_a_collinear_guess_does_not_end_at_a_maximum, fails on
the old code

### classical-6. Text only: dN/dmu=Var(N)/T of latticegas.get_susceptibility has the wrong sign for the lg.mu of the model, whose energy is +mu*n

`documentation/guide/reference-other.md:434;`, round 2.

Before and after: text only: -dN/dmu=Var(N)/T

Repair (done): docstring says also dM/db for the Ising model

Test: none, text

### qtci-5. The qtci selfenergy of a lead is a staircase in energy: it returns the value of the nearest grid point, so its error is 1 percent and not the tolerance of 1e-6

`qtcitk/selfenergy_qtci.py:229`, round 2.

Before and after: didv(0.25,use_qtci) 0.69362 -> 0.674837, direct 0.674850

Repair (done): linear between the two grid points

Test: tests/qtci/test_selfenergy_between_grid_points.py, fails on the old code

### bands-1. The 'dxy' pairing is i sin(2 phi) and not sin(2 phi), so dx2y2 + i dxy built by hand is a gapless nodal state instead of the chiral d-wave, and a real dx2y2 + dxy breaks time reversal

`sctk/pairing.py:79`, round 2.

Before and after: triangular lattice, onsite -1: Delta(k=(0.13,0.29)) of dxy -1.0871j to -1.0871; dx2y2 0.3 +
dxy 0.3i gap 0 to 1.1966, Chern 0 to -4, equal to chiral_dwave; real dx2y2+dxy gap 1.1966 Chern -4 to nodal,
Chern 0; dx2y2 unchanged

Repair (done): dxy is sin(2 phi), real

Test: tests/superconductivity/test_pairing_modes.py::test_chiral_dwave_is_dx2y2_plus_i_dxy (fails on the old
code)

### invariants-3. wannier.read_multicell_hamiltonian(dim=3) returns a 3D Hamiltonian on a 2D geometry, so the default band path misses the bottom of the band and the supercell has half of the sites

`wannier.py:27`, round 2.

Before and after: cubic, dim=3: bands -1.7..6.3 -> -5.7..6.3, supercell(2) 4 -> 8 sites, Drude (T=0.5, nk=8)
0.317 on the three axes as cubic_lattice; dim=1 superfluid weight 2x2 -> 1x1

Repair (done): as the second reader; dim=2 unchanged

After the review: read_geometry takes dim=2 and has the dimension before the fractional coordinates; dim=2
unchanged

Test: test_read_hamiltonian.py::test_a_three_dimensional_file, fails on the old code

### invariants-5. The Chern number and the curvature of an operator sector are 0, with no message, when no occupied state has the eigenvalue asked for

`topologytk/occstates.py:230`, round 2.

Before and after: Kane-Mele sector 0.5: 0.0 -> ValueError with the eigenvalues -1, 1; valley the same; sectors
1 and -1 give 1 and -1; polarized magnet 0 and 0

Repair (done): refused only when the eigenvalue is absent on the whole space at that k. A k-point without
occupied states no longer ends in an IndexError.

Test: test_spin_mirror_chern.py::test_a_sector_that_does_not_exist_has_no_chern_number, fails on the old code

### spinless-1. heterostructures.build(h,h,central=[hc]) with a central region that has more degrees of freedom than the leads (a superconducting site between normal leads, a magnetic site between spinless leads) returns a wrong conductance and DOS with no message

`transporttk/builder.py:27`, round 3.

Repair (done): the central region gives its spin or electron-hole component to the leads, and a coupling
without it is refused

Before and after: 104 junctions agree with an independent numpy calculation

Test: tests/transport/test_central_region_components.py

Now: Default spinful chain leads h, hc=h.copy() with add_swave(0.3), one central cell: didv = 0.6060, 0.5964,
0.5350 at E=0, 0.3, 0.8, and landauer returns the same numbers instead of refusing the pairing (ht.has_eh is
False). Spinless chain leads and hc.add_exchange([0,0,0.5]), which turns hc spinful by itself, at E=0.3:
landauer = didv = 0.000, and 0.635 for the same field along x. Two-site ladder leads: 1.901. 2D square leads:
didv(nk=20) = 0.000. With several central Hamiltonians the call raises a ValueError on the slicing.

Right: Superconducting site: 2.0421, 2.0430, 2.0495, from the 2x2 BdG Green's function in numpy (1-R+A for two
spins, unitarity 1.000), from the same leads written in the Nambu basis, and from get_central_heterostructure,
the three equal to 1e-6. Magnetic site: 2/(1+J^2/(4-E^2)) = 1.8798 for any direction of the field, equal to
the result with spinful leads. Ladder 3.672 and square 1.467, from the spinful leads.

### spinless-2. h.get_spin_chern() and h.get_mirror_chern() of gapless graphene return a number that changes with nk, with no error, where the guide says that a metal raises ValueError

`topologytk/topologicalsector.py:226`, round 3.

Repair (done): two bands that touch at the Fermi energy are refused

Test: tests/topology/test_spin_mirror_chern.py::test_split_invariants_refuse_a_dirac_point

Now: Default honeycomb Hamiltonian (spinful, first-neighbor hopping, no other term, h.get_gap() = 0):
get_spin_chern = -1, -1, 0, +0.5, -0.5, +0.5, -1, 0 at nk = 6, 9, 12, 15, 18, 21, 33 and 40 (the default), and
get_mirror_chern is the opposite. The Kane-Mele model exactly at its transition (soc 0.1, mass 0.45, gap 0)
gives 0.

Right: The two bands touch at E=0 at K and K', E=+-|f(k)| with f(K)=0, so there is no occupied manifold and no
Chern number. The spin rotation symmetry also forbids any nonzero value. The reference page of
h.get_spin_chern() says that it raises ValueError when the system is a metal, and bug_audit_16.md
(topology-starts) records that a metal of touching bands has to raise.

### units-2. The initial guess of the mean field has a fixed amplitude in absolute energy (0.1 for the magnetic, pairing and spinful random guesses, 1 for the CDW and the spinless random guess), so the state that is returned depends on the unit of energy, and with large hoppings the loop returns the guess as a converged state

`meanfield.py`, round 3.

Repair (done): the amplitude of a named or random guess is in units of the largest hopping

Test: tests/scf/test_energy_unit.py

Now: Honeycomb lattice, U=3.5t, filling 0.5, nk=8, tol=1e-3 t. With t=1000 (meV) the moment is 0.0012 from
mf='antiferro' and 0.0003 from the default random guess, with a gap 0.003t and an energy -1.4000t, and no
error. The KPM loop (nk=4, npol=200) gives 0.0008. At U=2.8t and tol=1e-4 t the random guess gives 0.00008.
Second effect, with the default tol: a chain at filling 0.2, U=5t, T=0.01t, nk=40, mf='ferro' gives a moment
0.0503 at t=1 and t=1000 and 0.4 at t=1e-3; at filling 0.3 it gives 0.05 and 0.6.

Right: The same calls with t=1 give 0.5811, 0.5812 and (KPM) 0.5691, energy -1.4984t, and at U=2.8t 0.3678.
The numpy gap equation gives 0.58135 with a gap 2.0347t at U=3.5t on this mesh. The step of the loop at t=1000
is below tol only because the guess is 1e-4 t, not above tol itself. For the chain both states are
self-consistent and the fully polarized one has the lower energy, -0.6042t against -0.5500t, so there the
error is that the unit selects the state, not that one of them is wrong.

### dims-3. integration='triangle' at its default delta=0 gives zero or half of the DOS and LDOS of a 1D metal at the energy where two folded bands touch, for example at half filling, and the number depends on the unit cell

`dostk/simplexdos.py:287`, round 3.

Repair (done): a vertex within rounding of the energy is put on it, and a simplex narrower than that window is
flat. The first repair divided by zero for a nearly flat band and lost part of the DOS at every energy

Before and after: cells of 1, 2, 3, 4 and 6 sites: 1/(2 pi) per site in all of them

Test: tests/dos/test_dos_simplex.py, two tests

Now: Spinless chain, h.get_ldos(integration='triangle') at the default energy e=0, per site: 0.1593 with one
site per cell, 0.0 with two sites, 0.1592 with three, 0.0796 with four, 0.0 with six, the same for nk=100, 200
and 300 in the cells of 2, 4 and 6 sites. h.get_dos(energies=np.linspace(-1,1,11),integration='triangle') of
the cell with two sites: 0.333, 0.325, 0.320, 0.0, 0.320, 0.325, 0.333 around E=0. h.get_multildos() shows the
same hole. At E=1 the cell with three sites gives 0.0 and the one with six gives 0.0916.

Right: 1/(pi sqrt(4-E^2)) per site in every cell: 0.1592 at E=0 and 0.1838 at E=1. mode='green' gives 0.1592
per site for cells of 1, 2, 3, 4 and 6 sites, and the same triangle call at E=1e-6 with nk=100, or with
delta=1e-3, gives 0.1592 as well.

### nonhermitian-1. The conductance h.didv() and HT.didv() of a sample or a central region with gain or loss is wrong with no message: the scattering matrix, which is not unitary, is made unitary

`transporttk/smatrix.py:175`, round 3.

Repair (done): the conductance of a system with gain or loss is refused, since its current is not conserved.
`landauer()` gives the transmission through a central region with loss

Test: tests/transport/test_channel_transmission.py::test_a_site_with_gain_or_loss

Now: One site with loss V=-0.5i between two chains t=1 (h.get_central_heterostructure(), E=0.3): didv=1.00000.
V=-1i: 1.00000. Three sites with loss -0.5i: 0.99317, with loss -1i: 0.47932. One site with gain +0.5i:
1.00000. The same with energies=[0.3], with T=0.01, with opl=1, with HT.landauer(left_channel=1), and with
heterostructures.build(hl,hl,central=[hc]). The spinful site in the Nambu basis with zero pairing gives
2.00000. Tip on an infinite chain with uniform loss -0.5i, h.didv(energy=0.3,T=0.3): 0.20804.

Right: Numpy inversion of E-H-Sigma with the exact surface Green's function of the chain: T=0.63708 and
R=0.04073 (T+R=0.678, the rest is absorbed), 0.44107 for -1i, 0.23107 and 0.06102 for three sites, 1.79142
with R=0.11454 for the gain. HT.landauer(energy=0.3) without selected channels gives these numbers, 0.63702,
0.44103, 0.23100, 0.06100, 1.79124, and 1.27403 for the spinful site, so two methods of one object disagree.
Under the tip 1-|r|^2 = 0.16161 (with the Green's function of the sample from the package), and
get_smatrix(check=False) gives it too.

### nonhermitian-2. h.get_fermi_surface(mode='full') of a Hamiltonian with loss is not a spectral weight: it is negative when the loss is larger than delta, diverges when it is equal, and integrates to zero

`fermisurfacetk/singlefs.py:267`, round 3.

Repair (done): the weight is -Im Tr G of the retarded Green's function

Before and after: uniform loss: a Lorentzian of width delta+gamma, to 1e-8

Test:
tests/nonhermitian/test_biorthogonal_spectral_function.py::test_the_fermi_surface_of_a_lossy_lattice_has_the_width_of_the_loss

Now: Square lattice with uniform loss -i*G, delta=0.05, one k-point at the energy of its band, weight/pi:
6.366 (G=0), 7.579 (0.02), -3.8e15 (0.05), -2.122 (0.1), -0.182 (0.3). The integral over the energy is 0.99984
for G=0.02 and -0.00016 for G=0.3. Honeycomb with loss 0.5 on one sublattice, e=1.0 and every other default
(delta=0.12): the map goes from -2.47 to 0.30, with mean -0.22.

Right: The two spectral functions of the guide, from h.get_kdos_bands at the same k: 6.366 at every G (right
eigenvectors), and 1/(pi(delta+G)) = 4.547, 3.183, 2.122, 0.909 with biorthogonal=True. Both are positive for
a loss and integrate to one. Same numbers from a numpy inversion, for the honeycomb with an operator too.

### nonhermitian-3. The Berry curvature weight of the bands of a non-Hermitian Hamiltonian, h.get_bands(operator='berry'), depends on a uniform gain or loss, and changes sign for a gain larger than the broadening

`topologytk/green.py:409`, round 3.

Repair (done): the operator is refused, and the message names `h.get_berry_curvature_path(mode='Green')` and
`h.get_chern(mode='Green')`

Test: none, the refusal was there and only the message and the texts changed

Now: Spinless Haldane model, t2=0.1, sublattice mass 0.2, uniform term i*gamma, k=(0.28,0.30), weight of the
lower band in h.get_bands(operator='berry'): 2.504 (gamma=0), 1.652 (-0.05), 1.222 (-0.1), 0.557 (-0.3), 5.039
(+0.05), -1.222 (+0.3).

Right: A uniform i*gamma does not change any eigenvector, so the curvature is the one of gamma=0 at every
gamma: Omega/2pi = 2.525 from the projectors |R><L| of numpy, and 2.519 to 2.521 from
h.get_berry_curvature_path(mode='Green') of the package for all of them. The 1% between 2.504 and 2.525 is the
fixed broadening delta=0.1 of the operator, a known and separate point.

### scfroutes-1. The dressed spin response and the magnons of a ferromagnetic metal converged with integration='triangle' are not those of its mean field: the static transverse response is wrong by up to a factor 4 and the q=0 magnon is not at zero, with no error

`chitk/channelchi.py:407`, round 3.

Repair (done): the dressed response is refused when the occupations of the loop are not the ones of the sum
over the points. An insulator is served. The refusal holds for a supercell of the state too

Before and after: the magnon at q=0 of the antiferromagnetic insulators is the same after 'triangle' and 'ed'

Test: tests/magnon/test_metal.py::test_a_metal_filled_with_simplex_weights_has_no_dressed_response

Now: Triangular lattice, U=6, filling=0.4, Zeeman [0,0,0.05], integration='triangle', get_spinchi_full(q=0,
w=0), chi_xx: nk=12 -0.910, nk=24 -4.075, nk=48 -4.858 at T=1e-7; nk=12 -1.255, nk=24 -2.365, nk=48 -3.199 at
T=0.05. Square lattice, U=8, filling 0.3, nk=12, T=1e-7: -4.531. Without the field the q=0 magnon at nk=12,
T=1e-7 is at 0.0409 (triangular, get_magnon_energies and get_magnon_bands) and at -0.0333 (square,
get_magnon_energies).

Right: By spin rotation chi_xx = m_z/(4B) exactly: -3.442, -3.345, -3.314 at T=1e-7; -3.446, -3.339, -3.308 at
T=0.05; -3.000 for the square lattice. The finite difference of the triangle loop itself under a transverse
field of +-1e-3 gives -3.344 (nk=24, T=1e-7) and -3.339 (nk=24, T=0.05). After integration='ed' the same calls
agree with m_z/(4B) to 1e-6 relative at every nk and T of the triangular lattice. The q=0 magnon is at 0 by
the Goldstone theorem. At T=1e-7 the error does not go down with nk (22 percent at nk=24, 47 percent at
nk=48); at T=0.05 it does, 3 percent at nk=48.

### guide1-2. h.get_wannier_sector_polarization(gauge='atomic') on the model of the guide gives 0.5 in the topological and in the trivial phase, since both Wannier bands fall in the same sector

`topologytk/nestedwilson.py:122`, round 3.

Repair (done): the sectors are the two sides of the mean position of the orbitals, and the result is a
position from the origin. The sites have to be written in one compact cell, which the guide says

Before and after: 0.5 in both phases -> 0.75 and 0.25

Test: tests/topology/test_nested_wilson_loop.py::test_atomic_gauge_gives_the_position_of_the_strong_bond

Now: square_2OTI(delta), the snippet of the guide, with gauge='atomic'. For delta=0.3 sector='-' gives 0.5 and
sector='+' raises 'holds between 0 and 0 Wannier bands'. For delta=-0.3 sector='+' gives 0.5 and sector='-'
raises. The number is the sum of the two bands, 2 times the position modulo 1.
h.get_quadrupole_moment(gauge='atomic') raises TypeError, while the guide lists the keyword under the two
calls.

Right: The position of each sector along a2 is 0.75 of the cell for delta=0.3 (the bond between the cells) and
0.25 for delta=-0.3 (the bond inside the cell). It comes from the two occupied states of the four-site square
of the strong bonds, and from the package with the origin moved to the middle of the cell: there both sectors
exist, with 0.5 and 0.0, and adding the 0.25 of the origin gives 0.75 and 0.25. In this gauge the sector is
chosen by the sign of the center measured from the origin of the coordinates, and in square_2OTI the origin is
on a site, so both bands are on one side.

### guide2-4. Text only: the nonlinear Drude conductivity of altermagnets.md is called the current at the harmonic l w for E(t)=Re E exp(-iwt), and that current is smaller by 2^(1-l)

`documentation/guide/altermagnets.md:140`, round 3.

Before and after: harmonic l w now 2^(1-l) Re[sigma E^l exp(-i l w t)]

Repair (done): code unchanged

Test: none, text and docstrings only

### guide3-4. Text only: the keyword list of the Anderson lattice says that the default T of get_moment_spinchi in the Kondo lattice is delta, and it is the temperature of the loop

`documentation/guide/kondo-lattice.md:1292`, round 3.

Before and after: false parenthesis on delta removed

Repair (done): as proposed

Test: none, text only

## Rare inputs, texts and crashes

### bsereal-4. nv=0 gives every valence band instead of the empty-window error

`bsetk/pairbasis.py:271`, round 1.

Before and after: nv=0 gave 100 pairs (as nv=None), nv=-1 and nc=-1 50 pairs; now ValueError empty band
window. nv, nc = None, 1, 2, 5 unchanged

Repair (done): nv and nc below 1 are refused before the slices

Test: tests/bse/test_bse_guards.py::test_an_empty_band_window_is_refused (fails on the old code)

### topo2-3. The LDOS with operator='ipr' of a non-Hermitian Hamiltonian mixes states with the same real part of the energy, as the pairs E and E* of gain and loss

`ldostk/ldoswaves.py:86`, round 1.

Before and after: two sites, gain and loss 2.5, k=0.1: 17.42 -> 9.0471 (by hand 9.0471)

Repair (done): the levels of the complex energies go to degenerate.resolve through levels=

Test:
tests/nonhermitian/test_nonhermitian_degenerate_levels.py::test_the_ipr_ldos_keeps_the_pairs_e_and_its_conjugate_apart

### topo2-5. Text only: the plain average of the Chern marker over a cell, as the guide says for a crystal, is not the Chern number when the sites have different Voronoi areas

`documentation/guide/real-space-topology.md:87`, round 1.

Before and after: text only

Repair (done): plain average only when the areas are equal, otherwise weighted with topology.site_areas

Test: none

### states-3. Documentation only: the guide defines the superfluid weight with the twist Delta -> Delta exp(iQ.r), and the number the code returns is 4 times that derivative

`documentation/guide/superconductivity.md:317;`, round 1.

Before and after: text only

Repair (done): Delta exp(2i Q.r), Q the momentum of each electron

Test: none

### kondo-3. The q of get_moment_spinchi is minus the q of the formula in the guide and in the module docstring, which matters when E(k) is not E(-k)

`kondotk/momentchi.py:20`, round 1.

Before and after: text only, no number changes; the corrected formula, w+ and E+ at k-q in the resonant term
and at k+q in the antiresonant one, agrees with the package to 1e-15 for a chain with E(k) not equal to E(-k)
(J=4, second-neighbor hopping 0.3i, q=0.2); k-q in both terms, as the item proposed, does not

Repair (done): text only, with the antiresonant term at k+q instead of the k-q of the proposal

Test: none, text

### chi-2. With the frequencies in descending order the pole scans drop the true modes and return the poles of the eigenvalue instead

`chitk/rpa.py:248-255`, round 1.

Before and after: descending grids: 2.8045/2.816 or 0.0153 -> 0.4737, 0.8642; dimer 1.99965 -> 1.4143

Repair (done): energies sorted with np.unique in the shared _grid_from_zero

Test: dimer test on a descending grid

### spinwave-3. add_antiferromagnetism on pyrochlore and on rotated kagome cells puts the moments along directions that are not those of the lattice, so with spin-orbit coupling the threefold symmetry breaks and the energy depends on the cell

`magnetism.py:138`, round 1.

Before and after: pyrochlore field along local axis +1/3 -> -1; energy per site with Kane-Mele 0.1 -2.31511 ->
-2.33480 (nk=6); kagome unchanged

Repair (done): part (a) only, part (b) open

Test: tests/hopping/test_frustrated_exchange_amplitude.py pyrochlore, fails on the old code

### spinwave-4. add_antiferromagnetism with one value per site on the kagome lattice multiplies the components of the direction, not the sites

`magnetism.py:142`, round 1.

Before and after: kagome [0.3,0.1,0.2]: 0.2646,0.2646,0.1 -> 0.3,0.1,0.2; wrong length ValueError

Repair (done): one number per site, a vector per site or a function returning one is refused

Test: test_one_exchange_value_per_site_is_the_modulus_on_that_site, fails on the old code

### qpikpm-5. The Cartesian QPI map of a cell with |a1| != |a2| is sheared

`chitk/qpi.py:83`, round 1.

Before and after: triangular (1,2) cell, largest error 0.76 (pm) and 0.59 (response) of the maximum in the
audit, now equal to the folded primitive map to 1e-8

Repair (done): in get_qpi only, k_i=a_i.q/|a1|; cells with |a1|=|a2| keep their numbers to 2e-15

Test: tests/fermisurface/test_qpi_convolution.py::test_map_at_cartesian_momenta_of_a_cell_with_unequal_vectors

### transport-2. didv with the model selfenergy (use_minimal_selfenergy) and a coupling c counts c twice, so a tunnel junction goes as c^4 and not c^2

`transporttk/selfenergy.py:228`, round 1.

Before and after: chain, site at 0.3, E=0, model lead gamma=1: scales (0.3,0.3) 0.978 -> 0.264706 (exact
0.264706), (0.1,0.1) 0.978 -> 0.0044248, (0.3,1) 0.978 -> 0.281668; coupling 1 and landauer unchanged

Repair (done): pristine is passed down, and the lead cell of the S-matrix gets -i gamma without the coupling
scale

Test: test_the_model_lead_is_a_chain_at_the_band_center (2 cases, fail on the old code)

### builders-3. The film of a 3d Hamiltonian turns the geometry into the xy plane but not the spins, so a field added to the film of a pyrochlore lattice points along another crystal axis

`films.py:11`, round 1.

Before and after: pyrochlore Kane-Mele 0.2 nz=2 field along the normal: lowest level -2.4388 -> -2.3932; along
a1 difference 0.134 -> 0; diamond unchanged

Repair (done): shared helper with builders-1

Test: tests/ribbon/test_spins_turn_with_the_crystal.py (both film routines), fails on the old code

### builders-4. Islands are cut from a block of a fixed number of cells along a1 and a2, so a skewed cell given as geo= or a shift gives a truncated island with no message

`islands.py:77`, round 1.

Before and after: triangular a2-2a1, n=5, clean=False: 179/225 -> 211/316, flower 79 -> 89; shifts 0..6:
50,50,50,48,44,32 -> 50 in all; 20 default islands keep their number of sites

Repair (done): block grown by an even number of cells from sculpt.cells_to_cover; nedges below 3 keeps the old
block

Test: tests/island/test_island_rotation.py::test_an_island_does_not_depend_on_the_cell_nor_on_a_lattice_shift,
fails on the old code

### builders-5. geometry.read() of a geometry saved with g.write() keeps the default reciprocal vectors and takes the sublattice of an older file, so M is another point and the lattice gets a false sublattice

`geometry.py:325`, round 1.

Before and after: read triangular 2x2: b1 off by 0.5 -> 0, G-M path 71 -> 51 points as written; false
sublattice gone; one-site lattice read

Repair (done): write_sublattice removes the stale file of a geometry without sublattice

Test:
tests/geometry/test_reciprocal_vectors.py::test_a_written_geometry_is_read_back_with_its_reciprocal_lattice,
fails on the old code

### kernel-2. h.set_multihopping() accepts a set of hoppings that is not Hermitian on a Hermitian Hamiltonian, and get_bands then ignores the written hopping

`hamiltonians.py:672`, round 1.

Before and after: honeycomb with 0.5 on (1,0,0)[0,1] only: get_bands +-1.976156 with no error -> ValueError
'the set of hoppings is not Hermitian'

Repair (done): check kept in the SCF loops too, since they stay Hermitian to 3e-16: measured with
kpm_prec=single (normal, BdG, J1) and with four jax solvers, against the 1e-8 of the check

After the review: replaces the earlier decision to keep the check in the SCF loops. set_hoppings stores
without the check for a Hamiltonian and calls the own method of an Embedding, which has no writable intra. The
jax engines return the Hermitian part of the mean field, the one eigh diagonalizes. The Kondo and Anderson
loops keep the public method, their hoppings are Hermitian by construction

Test: tests/hopping/test_add_hamiltonian_directions.py::test_a_hopping_written_on_one_cell_only_is_refused,
fails on the old code

### kernel-3. get_dos(mode='adaptive') of a chain at a small broadening misses a peak and returns 0.20 of the DOS, with no error

`dostk/adaptivedos.py:47`, round 1.

Before and after: chain, delta=1e-4: E=0.48 0.032932 -> 0.163947 (exact 0.163947), E=1.77 0.193930 -> 0.341834
(exact 0.341834). delta=1e-2 bit for bit, delta=1e-3 E=0.48 moves by 3e-7 relative (more than 32 panels).
delta below 5e-5 t raises, also where the number was right (E=0.14, delta=3e-5)

Repair (done): panels 2 pi W/(100 delta), at least 32, ValueError above max_intervals/4=2500. 2D left as it
is: its inner integral has no starting panels and missed a peak in 1 of 400 energies at delta=1e-2 (sum off by
0.2 percent, target error 0.1)

Test: tests/dos/test_dos_normalization_sum_rule.py::test_adaptive_dos_of_a_narrow_peak, fails on the old code

### kernel-4. A labeled k-path drops the vertices of a short segment in an elongated cell, and G-Y-G becomes the single point G

`kpointstk/locate.py:77`, round 1.

Before and after: square [1,12], G X M Y G at density 20: 21 points without X, Y -> 23 points with the five
marks; G-Y-G 1 -> 3 points. interpolate_path G X M G nq=5 has X now; 3000 random paths, 2051 failures -> 0.
[1,1] and [1,10] unchanged

Repair (done): at least one point per segment, interpolate_path gives consecutive points to vertices closer
than the spacing

Test: tests/geometry/test_kpoint_labels.py::test_every_vertex_is_on_the_path_of_a_long_cell, fails on the old
code

### probe-3. multiterminal.Device.write_current() writes the local density of states with a negative sign and without the 1/pi

`multiterminal.py:140`, round 2.

Before and after: clean chain E=0.3: -0.50572 -> 0.160976 (exact 0.160976)

Repair (done): -Im G_ii/pi; the keyword ij of central_density, which had no effect, is removed

Test: tests/transport/test_multiterminal_landauer.py::test_the_density_of_a_perfect_chain

### embed-6. An outer supercell given as a list, nsuper=[3,2], crashes with a TypeError when the hoppings reach beyond the next cell

`embedding.py:322`, round 2.

Repair (done): the list is accepted, by the shared `supercell_sizes`

Test: none, it was a crash

Now: Embedding(h).get_gf(nsuper=[3,2]) with h of the honeycomb lattice and tij=[1.,0.3,0.2,0.1]: TypeError
unsupported operand type(s) for ** or pow(): 'list' and 'int'.

Right: With first-neighbor cells the same call works and agrees with a k-sum to 2e-5, and with long hoppings
nsuper=2 and 3 work and agree to 4e-4.

### green-1. Recorded in sweep 17 as read and not run, now measured: the causality check of the lead decimation is not relative for a Hamiltonian in meV, so an advanced surface Green's function is accepted and the conductance loses a channel

`greentk/rg.py:102`, round 2.

Before and after: t from 2e3 to 3e4: didv 1.0 at some energies -> 2.0 in all 128 cases tested, t=1e-3 to 3e4,
and no advanced surface Green's function accepted

Repair (done): the scale is max|g| in causality_violation, causality_ok, _causal_shifted and in the step of
the two fixed points

Test: tests/transport/test_didv_tilted_exchange_leads.py::test_both_channels_conduct_in_any_unit_of_energy

### green-2. temperature_convolution returns 0 where a feature narrower than the thermal window is not at the center, and loses up to 80 percent of the weight

`temperaturetk/convolution.py:20`, round 2.

Before and after: boxes: areas 15.35,1.53,8.70 -> 20.998,6.999,11.000, zeros 48,158,18 -> 0

Repair (done): closed form over linear segments; repeated x and unequal lengths refused

Test: tests/transport/test_temperature_convolution.py, fails on the old code

### green-3. h.get_gf() ignores a misspelled or unknown keyword and returns the Green's function at energy 0

`htk/green.py:8`, round 2.

Before and after: get_gf(e=1.) -0.5i -> TypeError; also energies=, eta=, error=

Repair (done): **kwargs dropped; every keyword that a caller of the package passes is in the signature

Test: none, an ignored keyword

### green-4. mode='full_adaptive' of the Bloch Green's function stops on 5 to 9 k-points, with errors 6 to 22 times its tolerance

`greentk/selfenergy.py:241`, round 2.

Before and after: error of G for error=1e-3: chain E=2.5 2.2e-2 -> 7e-12, E=4 1.1e-2 -> 6e-17; square E=5
1.3e-2 -> 6e-17; at most 3.4e-5 inside the band; DOS at E=6.5, delta=0.1 0.000971 -> 0.0010874 (exact)

Repair (done): integrate_matrix_panels in 1D and in both directions of integrate_matrix_2D; at least 129
points per direction

Test: tests/green/test_bloch_selfenergy_full_adaptive.py::test_full_adaptive_outside_the_band

### models-2. add_kekule adds nothing, with no message, when the unit cell is strongly sheared: the Kekule gap is 0 instead of 2t

`hamiltonians.py:1274`, round 2.

Before and after: 3x3 honeycomb cell with a2+n a1, add_kekule(0.2), gap at Gamma: 0 at n=-6,-5 and 0.257 at
n=3,4, now 0.4 at every n; sqrt3 cell n=6 0, now 0.4; add_chiral_kekule n=3 0.2247, now 0.3464 as n=0.
Unsheared cells, ribbon, bilayer, 3d stack and diamond unchanged, and a 1800-site cell has the same added
matrices bit for bit with the same memory

Repair (done): centers from every cell within 6 bond lengths, starting at the same first center, so the
registry is kept

Test: tests/hopping/test_kekule_kdtree.py::test_the_kekule_gap_is_the_same_in_a_sheared_cell, fails on the old
code

### models-3. The charge density wave of TMDC_MX2, NbSe2 and TaS2 is built on a fixed unrotated 3x3 cell, so with g= a rotated crystal or a cell without the 3x3 period it is another potential, with no message

`specialhamiltonian.py:271`, round 2.

Before and after: NbSe2(cdw=0.3) onsite energies at 30 degrees -0.0844(3),-0.0324(2),-0.0262(1),0.1147(3), now
-0.0742(3),-0.0395(3),0.1137(3) at 0,17,30,60,90 degrees; 1x1, 2x2 and 4x4 cells ValueError; default bit for
bit

Repair (done): the wave turns with the first-neighbor bond of the crystal, taken modulo 60 degrees; cells
without the 3x3 period refused

Test: tests/bandstructure/test_cdw_rotated_crystal.py, fails on the old code

### models-4. nwave_altermagnet ignores the order n: n=4 on the square lattice is a d-wave, and n=6 on the triangular lattice has no sixfold symmetry and a net magnetization

`specialhamiltoniantk/altermagnets.py:24`, round 2.

Before and after: nwave_altermagnet(n=4 or 6) gave the n=2 model, now NotImplementedError naming xwave_magnet;
n=2 on the triangular, honeycomb and kagome lattices had net sz -0.05, -0.022, -0.008 per site at filling 0.3,
now ValueError; square and Lieb unchanged

Repair (done): n=2 also needs first-neighbor bonds with a fourfold axis; honeycomb_altermagnet and
triangular_altermagnet, which only raised and had no caller, removed. Ribbons and islands of the square
lattice stay

Test:
tests/fermisurface/test_spin_splitting_vs_energy.py::test_the_dwave_bond_pattern_is_refused_where_it_is_no_altermagnet,
fails on the old code

### models-5. Documentation only: on the kagome lattice add_haldane and add_kane_mele also put the imaginary hopping on the first neighbors, while the guide writes a sum over second neighbors

`documentation/guide/reference-hamiltonian.md:409`, round 2.

Before and after: text only

Repair (done): one sentence in add_haldane, referred to in add_kane_mele

Test: none

### ops-5. h.get_operator('layer',n=) of a film made from a 3D Hamiltonian counts one layer several times, because heights that differ by rounding are taken as different layers

`operators.py:706`, round 2.

Before and after: pyrochlore film nz=4: layers n=3..7 at -0.612,-0.612,-0.612,0.204,1.021 ->
-0.612,0.204,1.021,1.837,2.654; sum of the projectors 0 to 3 -> 1

Repair (done): layers labelled by the steps above 1e-3 of the sorted heights; unused bottom_layer and
top_layer removed

Test: test_layers_of_a_film_with_heights_that_differ_by_rounding, fails on the old code

### ops-6. The operator 'angularmomenta' is twice the derivative of the energy in an orbital field: the central difference is divided by dB and not by 2 dB

`operatortk/angularmomenta.py:17`, round 2.

Before and after: square island doublet +-11.7777 -> +-5.8889; ring of six sites +-9.4248 -> +-4.7124

Repair (done): -dH/dB with B in flux quanta per unit area, written in the docstring

Test: test_orbital_moment_of_a_ring_of_six_sites, analytic, fails on the old code

### spinon-2. get_mean_field_hamiltonian called on a converged Anderson lattice with decoupled f orbitals (X=0, or V=0) applies fermi, ef and lambda twice, with no message

`andersonlattice.py:115`, round 2.

Before and after: the loop called again on its atomic state gave 1.5760 electrons for 1.8178 (fermi=-0.6); now
a ValueError; first calls unchanged, and mf=(h2.rotor,h2.constraint_lambda) on the lattice keeps the state

Repair (refused): the guard of the Kondo and spinon classes, for every X

Test: tests/kondolattice/test_andersonlattice.py::test_the_loop_on_a_converged_atomic_state_is_refused

### chiloc-4. The kernels of the Chern number of the RPA magnons take the occupations of T=0 (0.001 for the winding) on a mean field converged at a finite temperature, so the magnon energies are wrong and a stable magnet loses its mode

`chitk/kernelchern.py:717`, round 2.

Before and after: honeycomb U=4 nk=8 q=1/8: loop at T=0.2 gave 0.4708, T=0.3 0.4320 (right 0.4738) ->
ValueError; T=0.1 unchanged 0.47361; method='pair' gives 0.47383 at T=0.3

Repair (refused): refused when h.temperature is above the T of the kernel and the occupations on the mesh
differ by more than 1e-6, the tolerance of the pair basis; the bond-only spinon saddle and an explicit V= are
exempt, as for nk; moment_rpa_kernel left as it is

After the review: one function kernelchern.fermi_occupations for the kernel and the check; the check compares
the occupations for any T, also a kernel warmer than the loop (T=1e-3 is the default of spin_kernel); the
message names T=h.temperature first, then a lower temperature or method='pair' when the thermal pairs close
the continuum

Test: test_a_loop_at_a_high_temperature_is_refused, does not raise on the old code

### chiloc-5. chi.pmchi counts the electrons and the holes of a Nambu Hamiltonian, so the same normal state gives four times the response

`chitk/pmchi.py:24`, round 2.

Before and after: chain onsite 0.5 in Nambu: -3.8852, -3.9145+0.9423i (4 times the right -0.9626,
-0.9687+0.2371i) -> NotImplementedError; without Nambu unchanged

Repair (refused): NotImplementedError at the top of pmchi with its own text

Test: test_a_nambu_hamiltonian_is_refused, does not raise on the old code

### shg-3. The KPM conductivity does not follow delta when delta is larger than the half width of the spectrum: it keeps a much sharper line, and the dc value stops depending on the Hamiltonian

`conductivitytk/kpmkubo.py:437`, round 2.

Before and after: sigma_xx dc, delta=0.1, honeycomb times s=0.03, 0.01, 0.003 (singleshot 0.0569, 0.0123,
0.0013): Jackson 0.1295,0.1295,0.1294 to 0.0942,0.0162,0.0016; Lorentz 0.0795,0.0795,0.0795 to
0.0593,0.0118,0.0012, the optical route the same; s=1 unchanged. h.get_kpm_chi had the same defect: chain
times 0.01, w=0.05, Lorentz, Im chi 0.0 to 7.52, own energy integral 7.31

Repair (done): half width of the rescaled spectrum at least 8 delta when neither scale nor npol is given (one
function for the conductivity, kpm_chi and the KPM orbital magnetization); a scale given by hand below 4 delta
warns, since there the line is 15 percent to several times off, and keeps its number

Test: test_line_width_of_a_spectrum_narrower_than_delta, test_response_of_a_spectrum_narrower_than_delta, both
fail on the old code

### fields-3. specialhopping.twisted_matrix and ILG drop every hopping below 1e-5 in absolute value, so a weak interlayer coupling, or a model in larger energy units, loses part of its bonds

`specialhopping.py:663`, round 2.

Before and after: ILG on the AB bilayer, H(k=0)/ti: 0.754628,1.109839 at ti=0.3 and 0,1.0 at 3e-5; now
0.754628,1.109984 at every ti (lattice sum 0.754632,1.109992)

Repair (done): mint cuts each decay factor relative to its own amplitude. The jitted loop no longer writes
beyond its arrays: they are enlarged to the number found, in place of a check after the write

Test: tests/hopping/test_hopping_range.py::test_the_interlayer_hopping_is_linear_in_its_amplitude, fails on
the old code

### fields-4. current.gs_current depends on the unit of energy and is zero for a Nambu Hamiltonian, and fermi_current is twice the current at the Fermi level

`current.py:36`, round 2.

Before and after: gs_current/t at t=1,0.1,0.01,0.001: -0.0504,-0.0486,-0.0138,-0.00004 to -0.05044 at every t;
fermi_current(delta=0.1) 0.2016 to 0.1008; Nambu sum per site 0 to -0.1009; numbers at t=1 without Nambu
unchanged

Repair (done): width 0.01 of the largest hopping, Lorentzian of area one, electron block of the operator in
Nambu with the hole entries zero and the same output length; equal to get_vev also with bond pairing (d, p,
chiral p)

Test: test_current_scales_with_the_hamiltonian_and_is_the_one_without_nambu,
test_fermi_current_is_the_derivative_of_the_filled_current, both fail on the old code

### classical-4. SpinModel.add_field with one field per site is accepted and counted N times

`classicalspin.py:69`, round 2.

Before and after: four free spins -17.0001 -> -4.25002 = -sum|b_i|

Repair (done): shape (3,) or (nspin,3), any other raises ValueError

Test: test_a_field_per_site_enters_the_energy_once, fails on the old code

### classical-5. SpinModel.load_magnetism() leaves sm.magnetization at the previous state

`classicalspin.py:143`, round 2.

Before and after: sm.magnetization off by 1.76 -> below 1e-10

Repair (done): update_magnetization at the end of load_magnetism

Test: tests/classicalspin/test_magnetism_roundtrip.py::test_the_magnetization_is_the_one_of_the_loaded_state,
fails on the old code

### qtci-1. temperature_convolution of a curve with a level narrower than T gives zero at many points of the grid, mostly with no warning

`temperaturetk/convolution.py:19`, round 2.

Before and after: peak at x=-0.04 5.2e-9 -> 0.0220564 (dense sum 0.0220564), 270 zeros -> 0

Repair (done): same repair as green-2, one energy at a time in memory

Test: same file as green-2

### qtci-2. temperature_convolution of a curve given from high to low energy takes the edge values of the wrong ends

`temperaturetk/convolution.py:12`, round 2.

Before and after: descending tanh at x=1,0.9,0.5: -0.0057,0.4470,0.8396 -> 0.9894,0.9827,0.8530

Repair (done): sorted inside, order of the input kept

Test: same file as green-2

### qtci-4. mode='full_adaptive' of the bulk Green's function stops on 5 k-points, and the DOS is off by about 10 percent outside the band

`greentk/selfenergy.py:241`, round 2.

Before and after: same defect as green-4

Repair (done): see green-4

Test: the one of green-4

### qtci-6. The density matrix and get_vev of a Hamiltonian in very small units take a smearing of 1e-6 in absolute energy

`densitymatrix.py:38`, round 2.

Before and after: H times 1e-6: chain 0.4891 0.5109 -> 0.4503 0.5497, square metal 0.3985 -> 0.3525 and dm
-0.1522 -> -0.19111, equal to numpy; nothing changes for a largest hopping of 1 or more

Repair (done): delta_dm*min(1,hopping_scale(h)); not covered: a gap much smaller than the hopping, and the
absolute T=1e-7 default of the mean-field loops and delta_dm in the sparse loops, bsetk/realspace.py and
ultracelltk/meanfield.py

Test: tests/densitymatrix/test_unit_of_energy.py::test_the_occupations_of_a_gapped_chain

### bands-3. The operator weights of h.get_bands(operator=...) depend on the unit of energy: with energies of order 1e-9 or smaller all the bands are taken as one degenerate level

`operatortk/degenerate.py:32`, round 2.

Before and after: sublattice weight at k=(0.13,0.22) for u=1.6e-19 -1,1 to -0.2559,0.2559 as for u=1; same for
selected_bands2d, ipr, Fermi surface, LDOS (arpack, atomic, triangle); triangle DOS with operator 0 to -0.462;
u=1 unchanged

Repair (done): scale=scaled_energy(h,1.) passed by every caller

After the review: scale=scaled_energy(h,1.) passed by the callers; siblings fermi_from_energies and
identity_shift of simplexdm repaired too

Test: tests/operators/test_degenerate_levels.py::test_weights_do_not_depend_on_the_unit_of_energy (fails on
the old code)

### invariants-4. h.get_operator('szberry') with an operator that does not commute with H (Rashba coupling) has no small-delta limit: the value on a band grows as 1/delta, so the colors of get_bands(operator='szberry') are set by the broadening

`topologytk/green.py:453`, round 2.

Before and after: Kane-Mele 0.1, exchange 0.3, Rashba 0.1, k=(0.3,0.2), szberry: delta=0.1
[1.80,0.45,-2.05,0.91], 0.01 [19.4,-13.9,-8.6,9.8], 1e-4 [1943,-1587,-718,984] before;
[0.3657,1.4863,-0.7458,-1.1062] by default after, equal to operator_berry_bands, dense and sparse. An operator
that commutes with H keeps its small-delta limit; at an explicit delta=0.1 the values move by about 0.2
percent at a gap of order 1 (factor D^4/(D^2+delta^2)^2 in place of D^2/(D^2+delta^2)).

Repair (done): operator in the first current, (O dHx + dHx O)/2, as operator_berry_bands;
h.get_chern(operator=) keeps the trace of O with the curvature. valleyberry is unchanged in the case tried
with Rashba. The Berry operator refuses a non-Hermitian H, where the pole is at complex energy and the value
depends on delta.

Test: tests/operators/test_operator_berry_sparse.py::test_berry_spectral_function_against_the_kubo_formula
(replaces the one whose reference wrote L B R and delta=0.1 by hand), fails on the old code

### sparse-1. h.get_vev("valley") crashes on a sparse Hamiltonian after h.generate_spin_spiral() or h.align_magnetism(), which leave dense matrices in a Hamiltonian that still says is_sparse=True

`rotate_spin.py`, round 3.

Repair (done): the two rotations of the spins return sparse matrices for a sparse Hamiltonian

Test: none, it was a crash

Now: Honeycomb lattice with add_haldane(0.1) and add_exchange([0.2,0.1,0.3]), after h.turn_sparse() and
h.generate_spin_spiral(vector=[1,0,0],qspiral=[0.3,0,0]): h.is_sparse is True and h.intra is a numpy ndarray.
h.get_vev('valley',nk=4) raises ValueError: shapes (4,) and (1,4) not aligned. The same after
h.align_magnetism(). It is a crash and not a silent number. The other observables that I compared on such a
Hamiltonian are right.

Right: [-0.08879841, 0.08879841] after the spiral and [-0.09449112, 0.09449112] after align_magnetism, from
the occupied sum with numpy.linalg.eigh over the mesh, equal to the same call on the dense Hamiltonian. A
second h.turn_sparse() after the spiral also gives the right number.

### dims-4. h.get_gf(), h.get_dos(mode='Green') and h.get_ldos(mode='green') of a 1D Hamiltonian whose cells are decoupled crash with a scipy message, while the 2D one works

`htk/kchain.py:220`, round 3.

Repair (done): the chain of decoupled cells has a zero hopping

Test: none, it was a crash

Now: h=geometry.chain().get_hamiltonian(has_spin=False,tij=[0.]); h.add_onsite(0.2);
h.get_gf(energy=0.3,delta=0.1) raises ValueError: blocks must be 2-D, and some must be sparse. The same for
the other two calls, for 0.*h, and for a dimerized chain in the limit where the bond between the cells is
zero.

Right: 1/(0.3+0.1i-0.2) = 5-5i, and a DOS of 1.5915. h.get_dos() in its default mode gives 1.5915, and the
square lattice with zero hopping gives 5-5i and 1.5915 in the same three calls.

### nonhermitian-4. h.get_winding_number() of a chain with non-reciprocal hopping reads one of the two off-diagonal blocks of H(k), so it is wrong when their windings differ

`topology.py:212`, round 3.

Repair (done): a non-Hermitian Hamiltonian is refused

Test:
tests/nonhermitian/test_hermitian_only_quantities.py::test_the_winding_of_a_nonreciprocal_chain_is_refused

Now: SSH chain with intracell hoppings tl (one way) and tr (the other way) and intercell hopping 1.2. tl=1.6,
tr=0.6: W=0. The mirror image, tl=0.6, tr=1.6: W=-1. tl=0.4, tr=2.0: W=-1, and its mirror image 0. With
chiral=-S, tl=1.6, tr=0.6 gives +1, where a change of sign of S can only change the sign of W, from 0 to 0.

Right: The two chains are the transpose of each other and have the same spectrum. The open chain of 60 sites
has two states at |E|=9e-4, with the next ones at 0.256, for both, as the reciprocal chain with
t=sqrt(tl*tr)=0.98<1.2, to which an imaginary gauge transformation maps the open chain, and whose W is not
zero; the docstring and the guide say that |W| is the number of zero modes at each end. So W=0 is wrong. The
winding of the lower block, H_BA(k), is +1 for the first chain and 0 for the second, where for a Hermitian H
it is always the opposite of the upper one.

### nonhermitian-5. Every supercell of a non-Hermitian Hamiltonian crashes in h.get_bands(), h.get_dos() and h.get_ldos()

`nonhermitiantk/bandstructure.py:69`, round 3.

Repair (done): a sparse matrix is made dense before the diagonalization, as for a Hermitian one

Before and after: DOS of a supercell of four cells: 4 times the one of the cell

Test: none, it was a crash

Now: g.get_hamiltonian(non_hermitian=True).get_supercell(2).get_bands(): ValueError 'Sparse arrays/matrices
are not supported by this function', from scipy. The same for get_dos and get_ldos, for the chain and the
honeycomb lattice, with and without spin, nsuper 2 and 3, and after h.turn_sparse(). The Hermitian supercells
work.

Right: The bands of the 2x2 honeycomb supercell with loss 0.3 on one sublattice at k=(0.1,0.2) from
np.linalg.eigvals of its H(k): +-2.77006, +-1.44430, +-1.23201, +-0.79556, all with -0.15i; and the DOS at 0.5
is 4 times the one of the cell on the matching mesh, 1.37697 = 4*0.344243.

### multiorbital-2. The mean field with V1, V2, V3 or Vr on a Hamiltonian with several orbitals per site (h.set_multihopping with larger matrices) lets only the first orbital of each site interact, with no error

`scftk/densitydensity.py:1460`, round 3.

Repair (done): an interaction per site is refused when the Hamiltonian has more orbitals than the geometry has
sites. Without any interaction the loop runs

Test: tests/scf/test_silently_ignored_inputs.py::test_interaction_with_more_orbitals_than_sites_is_refused

Now: Two-orbital Chern model on the square lattice (2x2 matrices on one site), V1=1, half filling, nk=10:
total energy -0.6082 per cell. The interaction is a 1x1 matrix, and the mean field between first neighbors is
[[0.167,0],[0,0]]. The same with Vr=, integration='triangle' and 'kpm'.

Right: +0.4932 per cell. It is the energy of a Hartree-Fock loop written by hand with n_i n_j between all the
orbitals of neighboring sites (0.493152054, lowest of 4 random starts), and of pyqula for the same H(k) with
the two orbitals given as two sites at one position (0.493152054).

### multiorbital-3. The linear-response RKKY coupling is divided by m^2 when the Hamiltonian has m orbitals per site

`chitk/magneticresponse.py:73`, round 3.

Repair (done): the number of momenta is counted from the dimension of the matrix

Before and after: two orbitals: 0.001097 -> 0.004389

Test: tests/chi/test_rkky_generator.py::test_the_coupling_with_several_orbitals_per_site

Now: Two-orbital Chern model with one site per cell and 2x2 matrices, rkky(mode='LR',R=[1,0,0],T=0.1,nk=16),
(ii,jj)=(0,0),(0,1),(1,0),(1,1): 0.001097, -0.003623, -0.003623, 0.003718

Right: 0.004389, -0.014493, -0.014493, 0.014873, four times larger. It is the Lindhard double sum over the
bands written by hand, and also the value of pyqula for the same H(k) with the two orbitals as two sites
(agreement to 1e-12).

### multiorbital-4. The RKKY coupling of mode='pm' puts the test field on all the orbitals at the position, so rkky_map gives a coupling between decoupled orbitals and twice the right value for the others

`chitk/pmrkky.py:49`, round 3.

Repair (done): the field acts on one orbital, given by `ii` and `jj`

Before and after: decoupled orbitals: -0.16348 -> -0.08174 for the same orbital, and 0 between the two

Test: tests/chi/test_rkky_generator.py::test_total_energy_map_of_decoupled_orbitals

Now: Chain with onsite 0.4 and two equal decoupled orbitals per site, rkky_map(n=1,mode='pm',fsuper=9,nk=8): J
= -0.16348 to the first neighbor for each of the two rows (same orbital and other orbital), and +0.46737
between the two orbitals of one site.

Right: -0.08174 for the same orbital, which is what the same call gives for the chain with one orbital, and 0
for the two orbitals that are not coupled. mode='LR' gives 0 for those two.

### multiorbital-5. islands.get_geometry with clean=True keeps the dangling atoms when each atom has several orbitals

`sculpt.py:196`, round 3.

Repair (done): the neighbors are counted by position

Before and after: honeycomb flake with 1, 2 and 3 orbitals: 27, 31, 31 atoms -> 27, 27, 27

Test: tests/geometry/test_neighbor_shells.py::test_the_atoms_of_a_flake_do_not_depend_on_its_orbitals

Now: islands.get_geometry(geo=honeycomb with two orbitals per atom,n=2.3,nedges=5): 62 sites, 31 atoms. On the
square lattice n=2.5, nedges=5 gives 48 atoms.

Right: 27 atoms, and 45 on the square lattice, as for one orbital per atom. The cut is the same, and an atom
with one neighbor atom has to be removed; its neighbor counts here as two bonds.

### multiorbital-6. potentials.edge_potential is multiplied by the number of orbitals at each edge atom

`potentials.py:298`, round 3.

Repair (done): one term per position

Before and after: two orbitals: 2.0 -> 1.0

Test: tests/geometry/test_neighbor_shells.py::test_the_atoms_of_a_flake_do_not_depend_on_its_orbitals

Now: 3x3 square flake with two orbitals per site: edge_potential(g)(r) = 2.0 on the edge atoms

Right: 1.0, the value for the same flake with one orbital per site

### scfroutes-2. U as one value per site, the form that the guide documents, raises TypeError in the mean field

`scftk/densitydensity.py:1512`, round 3.

Repair (done): `U` becomes an array before it is tested

Before and after: array, list, tuple and function give the same moments

Test: none, it was a crash

Now: get_mean_field_hamiltonian(U=[2.,5.]) and U=np.array([2.,5.]) on the bichain (and np.array([2.,2.]) on
the honeycomb lattice) raise TypeError('the interaction must be a number or a callable of the position'). The
same for get_combined_mean_field_hamiltonian.

Right: documentation/guide/mean-field.md, 'The main keywords are': 'U: the Hubbard interaction, a number or
one value per site'. The same interaction given as a callable of the position works and gives the moments
-0.6405 and 0.6405.

### scfroutes-3. In a strongly skewed unit cell the neighbor shells are wrong, so V2 acts on the third shell

`neighbor.py:291`, round 3.

Repair (done): the sites are folded into the cell and the supercell grows until it holds the shell

Test: tests/geometry/test_neighbor_shells.py, two tests

Now: Square lattice in the one-site cell a1=(1,0), a2=(n,1), from get_supercell([[1,0,0],[n,1,0],[0,0,1]]):
for n=8 and n=10 neighbor_distances(n=3) gives 1, 2, 3, and the spinless mean field with V2=1, filling 0.3,
nk=12, T=0.05 has total energy -0.533501.

Right: The same lattice with n=0, 2, 5, 6 has the shells 1, 1.414214, 2, and with n=0, 2, 5, 6, 7 the energy
is -0.552556. V1=1 gives -0.596878 in every cell, so only the further shells are wrong.

### scfroutes-4. The spinless mean field with use_jax=True and no guess ignores np.random.seed(), so a seeded run gives one or the other charge order

`scftk/densitydensity_jax.py:1209`, round 3.

Repair (done): the guess is drawn from `np.random`

Test: tests/scf/test_densitydensity_jax.py::test_the_seed_of_numpy_fixes_the_charge_order

Now: Spinless honeycomb, V1=3, filling 0.5, nk=6, use_jax=True, np.random.seed(3) before each of four calls:
site densities [0.92848 0.07152], [0.07152 0.92848], [0.92848 0.07152], [0.92848 0.07152].

Right: The same state four times, as use_jax=False gives: [0.92848 0.07152] each time.
documentation/guide/mean-field.md: 'calling np.random.seed() before the calculation makes a run reproducible'.

### guide1-5. Documentation: the gap of the composite fermion model is 1.80 and not 1.81

`documentation/guide/topological-invariants.md:438`, round 3.

Before and after: 1.81 to 1.80

Repair (done): as proposed

Test: none, text only

### guide2-2. Text only: the equal-spin anomalous mean field of V1 in mean-field.md has the wrong spins: <c+_up c+_up> multiplies c_up c_up and not c_dn c_dn

`documentation/guide/mean-field.md:424`, round 3.

Before and after: spins of the two equal-spin pairing terms corrected

Repair (done): as proposed

Test: none, text only

### guide3-2. The bias axis of the default HT.didv turns around when the second lead becomes superconducting: with the superconductor on the left and a normal lead on the right, a pairing of 0.001 in the right lead moves the conductance from +V to -V, and the text does not say that the axis turns

`documentation/guide/transport.md:570`, round 3.

Repair (done): text only: the guide and the docstring explain the sign of the voltage in the two methods

Test: none, text only

Now: Junction with set_coupling(0.1): left lead a chain with onsite 1.9 (band from -0.1 to 3.9) and
add_swave(0.02), right lead a chain with onsite 0. Default didv at energy +0.3 and -0.3: 0.0468 and 5e-5 with
a normal right lead (method smatrix), -7e-5 and 0.0472 with add_swave(1e-3) in the right lead (method keldysh,
with a quadrature warning). With the two leads exchanged there is no jump: 0.0468 and 5e-5, then 0.0472 and
-7e-5. The guide (lines 575-576) and the docstring of didv say that the two methods use a different bias
convention and do not give the same number, but not that the sign of the axis changes, and here the default
changes the method by itself. Forcing method='keldysh' on the first junction with the normal right lead also
gives -7e-5 and 0.0472.

Right: At 0.3 both leads are far above their gaps, so a pairing of 1e-3 cannot move the conductance to the
other sign of the voltage. The tunneling value by hand is 2*4*c^2*Im g_L*Im g_R=0.0475 at +0.3, where the left
band has states, and zero at -0.3. In the scattering route the energy is the one of the electrons that come
from the normal lead, whichever side it is, so didv is the same for the junction and its mirror image. In the
Keldysh route didv(V) of the mirror image is didv(-V).
