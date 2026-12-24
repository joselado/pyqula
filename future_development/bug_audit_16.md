# The sixteenth sweep: the random numbers of a seed, the tunneling routines, and missing combinations, 24 December 2026

This sweep repairs what the fifteenth one left open (`bug_audit_15.md`), fills combinations of features
that raised `NotImplementedError` and could work, and reads two areas that no sweep had reached: the
device paths, on the CPU backend of jax, and the Floquet-Keldysh current of junctions with its
neighbors. The committed code read here is c3ce55ac. In each group one agent wrote the repairs and
another one read them with scripts of its own. All runs were on one workstation, on two
threads, and the whole suite on four.

Two more rounds read files that the earlier records barely name: the topological invariants beyond the Chern
number, the special Hamiltonians, the entanglement, the superfluid weight, the quasiparticle interference and
the Kondo spectra. They are the last two groups.

## What users will see

Numbers that change, always toward the value of an independent route:

- A disorder seeded with `np.random.seed()` before the first call of a process. It is now the same one as
  in the second call of that process, or without jax. So every seeded number of a script can be another
  one than before.
- The full Bethe-Salpeter equation (`tda=False`) has one energy per electron-hole pair, the Goldstone modes
  included. For an unstable mean field the lowest exciton comes with its negative or imaginary energy, where
  it could come as a positive one. The magnon energies of an unstable reference keep one member of each
  complex pair.
- `h.get_vev()` of an operator that depends on the momentum, such as `"unfold"`, after a loop with
  `integration="triangle"` or `"qtci"`. It takes the simplices of the loop, on its mesh. A coarse mesh of the
  loop can give a larger error than the 30 points used before.
- The Kekule terms of a buckled or corrugated honeycomb layer, which were zero or incomplete.
- The positions of the central cells in the map of `ht.get_ldos()`, when they are not the cell of the lead.
- `specialhamiltonian.H2HFH` for a layer away from z=0 and for a 3D crystal, where the coupling was lost
  or joined neighboring cells.
- The dI/dV and the kappa of a normal-superconductor junction with an exchange field, above the gap. For two
  chains with Rashba coupling they were up to 38% too large.
- The dI/dV of a superconducting tip on a normal sample, which was the broadening (6e-6) and shows the gap of
  the tip now, and its kappa, which goes to 1 above the gap.
- The Keldysh current of a normal tip at finite bias. Its slope was up to 34% below the dI/dV.
- `delta=` given to the current or the dI/dV of a probe between two superconductors, which did not reach the
  tip nor the sample.
- The Fermi level of `specialhamiltonian.NbSe2`, `TaS2` and `TaS2_SOC`, by 0.10, 0.27 and 0.13 of the largest hopping,
  and the localized level of `H2HFH`. They were set to half filling on a 10x10 mesh.
- A k-path given by labels, such as `kpath=["G","X"]`, ends at X and not at -X. So the spin, the Berry curvature or any
  quantity that is odd in k has the sign of the label. The energies of a symmetric band structure do not move.
- `h.get_winding_number()` of a long supercell, or in a small unit of energy, which could have the wrong sign.
- `h.get_superfluid_weight()` and `h.get_bkt_temperature()` of a converged mean field. They take the k-mesh of the loop, and
  the weight its temperature too. At T=0.3 the default weight was 0.728 and is 0.438.
- The default `h.get_ldos()` of a non-Hermitian Hamiltonian at a real energy. It lost weight with the gain and the loss, and
  its sum over the cell is `h.get_dos()` now. A complex energy, or `eigmode=` by hand, gives the same map as before.

Combinations that work now:

- `h.get_supercell(n)` of a Kondo or an Anderson lattice before its mean field, with every coupling between
  sites, and with it the ribbon, the film and the finite cluster.
- `h.get_ldos(mode="green")` in 3D, and `dos.dos_ewindow` in 0D and 3D.
- `h.get_ipr(nk=)` of a periodic Hamiltonian.
- The KPM total energy of a Nambu Hamiltonian, in `kpmtk`.
- `wannier.symmetrize_atoms` of a spinful Hamiltonian, and `input_file=` in the functions around it.
- `h.get_wannier_hamiltonian(auto_split_clusters=True, trial_vectors=)` of a Nambu Hamiltonian.
- The k-mesh `nk=` of `h.get_gf()`, which was dropped without a message.

Calls that raise now:

- The spin and the mirror Chern number of a metal whose closing sits in a narrow valley next to a wider
  one. The Z2 invariant warns there.
- `h.get_wannier_hamiltonian()` on a mesh where the spread has no minimum, such as `nk=[1,30,2]`
  in diamond, which gave a negative spread.
- With `gpu.set_gpu(True)`, a KPM local DOS with a scale below the spectrum, which came back as NaN.
- A mean field with `use_jax=True` whose residual is not a number. It was reported as converged for a large
  system.
- The mean field of a Kondo or Anderson lattice on a closed cluster, `set_finite_system(n, periodic=True)`,
  with a coupling that joins different sites. The message sends to `h.get_supercell(n)` with `nk=1`.
- `add_kondo` and the operators of `H2HFH` in a supercell with several layers.
- The file `MULTIFERMISURFACE/DOS.OUT` is not written any more. It summed over the drawing window;
  `h.get_dos()` gives the density of states.
- `method="smatrix"` of a `LocalProbe` between two superconductors, as for a junction, and a superconducting
  tip on an embedded sample without the Nambu basis.
- `h.get_quadrupole_moment()` when the number of occupied bands is not two. The formula has cross terms there, and gave
  1/2 for a trivial insulator. The message names the two routes that work.
- `h.add_rashba()` and the pairings between neighbors on a geometry with no two sites at distance 1, such as
  `three_band_tmdc`, whose lengths are in Angstrom. They added nothing.
- The relaxation of a graphene ribbon, an island or a single layer.
- `h.get_bkt_temperature()` of a state whose superfluid weight is negative, such as a pairing in a Zeeman field above the gap.
  It returned a finite temperature. It also raises on a mesh too coarse for a small pairing.
- A site that appears twice in the region of `h.get_entanglement_entropy()`, which is what a mask of integers 0 and 1 becomes,
  and a mask with the wrong number of entries.
- A complex strength in `h.get_qpi_impurity()` and, for a Hermitian Hamiltonian, in `h.add_crystal_field()`. Its imaginary part
  was dropped.

## What stays open

Wrong or not settled:

- `h.get_vev("unfold")` as a sum over the points, without a loop or after a loop that sums the points, has an
  error of first order in 1/nk, since the projector differs between the two ends of the zone. For a 2x2
  square supercell it is 0.046 at the default `nk=30`. A mesh with both ends repairs it and changes the
  numbers of every such call.
- `h.get_ipr()` of a finite system depends on the basis of a degenerate level, and its docstring says so.
  The localized basis of 162 zero modes takes 29 s.
- `h.get_total_energy(use_kpm=True)` has a stochastic error of 0.6 to 2.3 percent at its fixed 20 vectors
  and 100 polynomials.
- A Kondo lattice built from a chain that was closed before, `KondoLatticeHamiltonian(hc.set_finite_system(n,
  periodic=True))`, with a function J or a form factor has the energy of a coupling with open ends. The
  Hamiltonian keeps no record that it was closed.
- A double root of the Bethe-Salpeter equation that is shifted exactly to a finite energy can be counted
  wrong. It was built with matrices only, and 192 antiferromagnets in a field did not show it.
- Kekule terms on 3D diamond were not checked. A 2x2x2 supercell, which does not hold the Kekule period, gets a
  term where it had none, as the flat 2x2 honeycomb cell does.
- `KondoLatticeHamiltonian(hc.get_supercell(M))` with a matrix M raises. `KondoLatticeHamiltonian(hc)
  .get_supercell(M)` gives that cell.
- The given trial vectors of a cluster of bands can be linearly dependent, with and without Nambu. The
  bands are right at the mesh, and the minimization has to run.
- Every `parallel.pcall` takes one number of the global random state to seed its tasks, on purpose. So a
  disorder drawn after `h.get_chern()` is another one than without that call.
- The quantics loop of the Nambu state on the triangular lattice, and the default step of the Keldysh dI/dV
  near V=2 Delta, as in `bug_audit_15.md`.
- For a junction with the normal lead on the right, `didv(V)` is the slope of its own `get_dc_current` at -V.
  The first counts the voltage of the normal lead and the second the one of the left lead. The two differ only
  when the electrons and the holes are not symmetric: 0.7309 and 0.6426 at V=0.14 and -0.14 for two chains with
  coupling 0.3. A test holds the first convention, so this is a decision for the maintainer.
- The scattering matrix keeps the bands of a lead fixed and the Keldysh current moves them with the voltage. For
  a superconducting tip with an exchange field the two dI/dV are 0.50 and 0.55 close to the edge of its gap.
- Kappa of a probe between two superconductors is 1 to 6% off above the gap at a large coupling, since its normal
  branch takes the tip frozen and the Keldysh current of the other branch does not.
- `LocalProbe.get_dos` takes a superconducting tip at the center of its gap. Read in the code, not measured.
- `h.get_bkt_temperature()` samples the weight on finite meshes. An unstable state could still pass at some coarse `nk`, and none
  was found in the cases tried. A true but very low temperature is refused until a fine mesh: 0.0103, for a field just below the
  gap, needs nk=160. No nodal mean field was converged for the default temperature, it was set by hand.
  At the default nk=20 some healthy states with a small pairing raise too, such as an s-wave of 0.1 on the triangular
  lattice, which gave 0.133 there and has 0.092 at nk=80.
- A strained lattice, where only some of the bonds have length 1, gets the Rashba coupling and the pairing on those bonds
  only, with no message. The Kekule terms, the valley operators and the current operator also take bonds of length 1.
- `geometry.bulk2ribbon` refuses a relaxed graphene geometry, and `excitonic_bilayer` takes the band edges from a 40x40
  mesh that does not hold K (read in the code, not measured).
- The tetrahedra of the anomalous Hall conductivity in 3D converge slowly when a line of narrow crossings is near the
  Fermi level: 2.57, 1.06 and 0.63 at nk=20, 30 and 40 for a diamond lattice where the shifted mesh gives 0.25.
- `mode="det"` of `fermisurfacetk/singlefs.py` depends on the size of the matrix and on the unit of energy, by reading.

Refused, with a message, with the reason measured: the longer range in the lead of a `LocalProbe`, since two
contacts with one site exist and give 0.170 and 0.145 for the same tip; the supercell of a converged Kondo or
Anderson lattice; a cell of `H2HFH` that is not flat; `screening=`, `solver="qtt"` and the device path of the
optics for an x or y exchange channel.

Not faster: `get_kappa` with `temp` of a 1D lead on a 2D superconductor. No calculation is repeated there, the
time goes to the Green's functions of the 2D lead at the small broadenings.

Maintainer decisions of `bug_audit_15.md` that stay: the temperature of a sum of two states, a commensurate
potential in 3D, a skyrmion texture on the square lattice.

Not verified: nothing ran on a real card, the device paths were read and run on the CPU backend of jax. No
timing was taken on an idle machine. The figure `transport_device.py` was not drawn again, an average over
400 disorders with its error in the figure, which takes more than 200 s.

## Tests

The suite collects 1818 tests, 65 more than before. The whole suite ran on the code of the first two rounds: 1812 passed, 1
skipped, no failure. The third round came after it. On the final code the superfluid, non-Hermitian, LDOS, entanglement, Fermi
surface, guard and documentation folders ran, 135 passed. The whole suite did not run on the final code, and its time was not
measured on an idle machine.

## The findings

### Group: Random numbers and jax

#### rng-1. A seed set before the first call of a process gave other random numbers than in the second call

The first `get_hamiltonian()` of a process imports jax, and this import draws 13 random numbers from numpy.
So a disorder seeded with `np.random.seed(1)` before that call was another one in the second call of the
same process, or without jax. `gpu.py` keeps the state of numpy around the import now, and every module of
the package imports `gpu` before jax (nine did it in the other order). A second reader imported the 470
modules one by one, each in a new process: none draws a random number.

The seeded outputs were drawn again in the same step. Six notebooks change (the disorder, the direction of a
Neel vector, the sublattice that is up), three figures of the guide change, and the singleshot conductivity
of the guide is 0.11 and 0.15, which was 0.10 and 0.13. The figures of the lattice gas and of the Ising
magnet have another seed, so that the run is one with the order that the text describes. The other seeded
figures keep their physics, and their committed images stay. The figure `transport_device.py` takes more than
200 s and was not drawn again: it is an average over 400 disorders, with its error in the figure.

What is left on purpose: every `parallel.pcall` takes one number from the global random state to seed its
tasks, so a disorder drawn after `h.get_chern()` is another one than without that call.

### Group: Excitons and topology

#### bse-zero-mode. The full Bethe-Salpeter equation lost zero modes and counted unstable ones twice

`bsetk/solve.py` kept the energies above zero only. For the saturated ferromagnet on the honeycomb lattice
(U=20, J1=-1, nk=3, Q=0, 36 pairs) at least one of 8 random axes gave 35 energies, the Goldstone mode lost and
the lowest at 2.350. Now there are 36 with the zero, equal to `tda=True` within 1e-6. With J1=0, where the
ferromagnet is not a minimum, the lowest was +0.594348, the mirror of the de-excitation, and is -0.594348. A
positive semidefinite problem goes through a Hermitian route that keeps the zeros, and an unstable one takes
the branch by the sign of the Casida norm.

After the review: the first repair could keep both members of one complex pair and drop another excitation.
For an insulator with imbalance 0.8, kernel U=7 and a Zeeman field of 0.2, the modes were 1.398i, 0.4+1.398i
and 0.4-1.398i, and are -0.4+1.398i, 1.398i and 0.4+1.398i. One function, `excitation_modes`, makes the
choice now, also for the magnon energies, which had the same defect.

#### topology-starts. The search for the smallest gap could start in one valley only

`topology._min_direct_gap` and `topologicalsector._band_extremum` started from three or four points of the
mesh. A Kane-Mele layer at its transition (gap closed at K) next to a layer with a gap of 0.1 at Gamma gave
0.1 and no warning, and gives 1.7e-14. The spin Chern number of a metal of this kind was 1.0 and raises now.
The starts are one per valley, `mesh_valleys` in `kpointstk/kmesh.py`, the same as in `gap.optimize_energy`.

#### optics-zero. The KPM excitonic optics stopped when no transition is allowed

A fully polarized chain has no optical matrix element. `method="kpm"` raised a numpy error, and gives zero
now as `method="dense"`. The exchange in the x or y channel already works with `solver="iterative"` and with
`method="kpm"`, checked against the dense spectrum to 1e-14.

#### wannier-split-trial. Trial vectors, clusters and Nambu together

A trial vector and its electron-hole partner have the same weight in every cluster, so the vectors are
shared in pairs. A three-site chain with s-wave pairing gives three clusters with the exact energies at the
mesh points and the electron-hole symmetry to 1e-10. A vector without a partner raises.

### Group: Readouts, Kekule terms and Wannier meshes

#### k-operator-simplex. A momentum-dependent operator after a simplex loop summed the points

For a 2x2 square supercell (U=1, filling 0.3, triangle loop) the largest error of `h.get_vev("unfold")` was
0.046 at nk=6, 8 and 12, from a fixed sum of 30 points, and is 0.024, 0.013 and 0.0053. An operator given by
its action agrees with its matrix to 6e-16. After an `"ed"` loop with a partly filled level these operators
take the occupations of the loop at another temperature too.

#### kekule-heights. Kekule bonds of a layer that is not flat

`kekule.py` found the hexagon of a bond by the position of its center in a flat layer. For a 3x3 honeycomb
supercell with a height step of 0.05 or more between the sublattices none of the 36 entries was there, and all
are now, equal to the flat ones. Flat layers are the same bit for bit.

After the review: in a stack of buckled layers the first repair changed every bond, since it took the tilted
hexagons between two layers too. Two opposite sites differ in height by less than 0.4 now, and every site of
`buckled_honeycomb_lattice(2)` has two Kekule bonds. A rigid tilt of a flat island is followed up to 0.2 rad.

#### wannier-spread. A mesh with negative weights of the shells has no lower bound of the spread

Diamond with nk=[1,30,2] gave a total spread of -0.045.
With negative weights the finite differences replace $R^2$ by $K(R)=2\sum_b w_b(1-\cos\mathbf b\cdot\mathbf R)$, and the
spread has a minimum only if K is positive for every R of the mesh except zero. A mesh that fails this is refused.

After the review: the first repair refused every negative weight, which a uniform mesh of a triclinic cell can
have with a good Wannier Hamiltonian (29 of 200 random cells). With the condition above none of the 200 is
refused. In diamond 15 of 224 meshes are, and all 15 end at a negative spread. The condition is necessary and
not a proof, and it was compared with the reached spread on diamond with one band only.

#### multi-fermi-dos. A file that was not a density of states

`h.get_multi_fermi_surface()` wrote a sum over its drawing window as DOS.OUT. The file is gone, and the maps are
unchanged.

### Group: Missing combinations of spectra

#### kpm-energy-nambu, ldos-green-3d, dos-window-3d, ipr-periodic

The KPM energy of a triangular lattice with Rashba coupling, exchange and s-wave pairing 0.5 is -1.7572628
(nk=6, 400 polynomials) against -1.7572674 by diagonalization. The Green's function LDOS of diamond agrees with
`integration="triangle"` to 3e-16. `dos_ewindow` calls the routines of `h.get_dos()` and obeys the sum rule in 0D
to 3D. For a non-Hermitian Hamiltonian its mesh sum went through a Hermitian solver (0.205 before, 0.161 now for a
two-site chain with onsite +-0.2i). The IPR of a chain at nk=5 is five times the one of its 5-cell supercell,
state by state to 2e-15, since a Bloch state is normalized in its unit cell.

#### gf-nk. h.get_gf(nk=) dropped its mesh

`mode="full"` ran at 100 points per direction whatever `nk` was. The existing test compared two calls that both
dropped it, and compares with the explicit sum over the mesh now.

### Group: Lattice models

#### kondo-supercell. The supercell of a Kondo or Anderson lattice before the loop

The pairs of conduction and localized sites are repeated with the sites. The energy per cell on the folded
mesh agrees with the primitive cell to 2e-15: a chain with J0 to J2, a square lattice with Rashba coupling and
J0 to J3, a p-wave form factor, an Anderson lattice with V0 to V3, and a cubic lattice in a cell of diag(1,1,2),
where a pair is split between two cells and is put together again.

After the review: the closed cluster became reachable, without the bonds of the coupling across its boundary.
A p-wave chain of 8 sites had -2.0507 per cell and the cell with nk=8 has -2.1356. It is refused, also for the
hopping of the localized sites. The record of the earlier cells moves with the split pairs, so the unfolding to
the first cell works.

#### heavyfermion. H2HFH lost its coupling away from z=0

The pairs were found by the sign of z over all cells. For a chain at z=2 with JK=0.3 the top band at k=0.13 was
1.36909 and is 1.43195, the exact value; for a cubic lattice at k=(0.13,0.21,0.37) it was 0.34644 and is 0.63836.

After the review: a 3D matrix supercell keeps every pair in one piece, and `add_kondo` acts on the converged
Hamiltonian, where it changed the one from before the loop.

#### symmetrize-spinful

The average over the atoms is the one of the 2x2 onsite matrix, so it does not depend on the spin axis. Four
functions of `wannier.py` read `wannier.win` when `input_file` named another file.

### Group: Junctions and the device paths

#### junction-ldos-positions

A honeycomb cell between two triangular leads was drawn with its two sites at the cells of the lead, 1.0 apart
along the junction, and is drawn as the honeycomb bond. The LDOS does not change, bit for bit for 34 junctions.
Two central cells of one crystal have to share the origin of their geometries.

#### jax-paths-1. The largest modulus of jax loses a NaN

On the CPU backend `jnp.max(jnp.abs(x))` of 5000 ones with one NaN is 1.0, and of 5000 NaN it is -inf. So the KPM
local DOS of a 60-site chain with `scale=1.0` was NaN with no error, and a mean field of 60 sites with a NaN onsite
energy was converged after 0 iterations. One helper, `algebratk/reductionsjax.py`, gives infinity there, as the
numba kernel does, and the Newton solvers return at once from a starting point that is not finite. The other
device kernels agree with the CPU ones. The numba kernel of the moments with an operator wrote past its row for
one moment, which no public call asks for.

### Group: Tunneling into and out of superconductors

The finder compared the scattering matrix, the Floquet-Keldysh current and a Green's function calculation
written by hand. Normal junctions, junctions of two superconductors, the rotation of the spin axis and the
shared selfenergies of a voltage sweep came out clean.

#### keldysh-rest-1. The BTK sum counted the electrons that leave

The conductance of a normal-superconductor junction is $G=2\,\mathrm{Tr}\,r_{he}^\dagger r_{he}+\mathrm{Tr}\,t_e^\dagger t_e$ for the
electrons that come from the normal lead. The code summed over the electrons that go into it. The two are equal with
time reversal only. N with onsite 1, Rashba 0.5 and exchange (0.8,0,0) on S with onsite 1.5, Rashba 0.5, exchange
(0,0.2,0.4) and pairing 0.3: 2.59877, 2.59093 and 2.60081 at E=0.15, 0.2 and 0.25 before, 2.13861, 1.94568 and 1.90419
now, as in the independent calculation. `kappa_jax.py` had the same formula and changed with it.

#### keldysh-rest-2. A superconducting tip on a normal sample gave the broadening

The scattering matrix read the reflection of the tip, frozen at the center of its gap, where it has no channel. For a
tip with pairing 0.2 and T=0.2 the dI/dV was 6e-6 at every energy. It is 0.0072, 0.460 and 0.176 at E=0.1, 0.21 and
0.4 now, as in the independent calculation. Kappa is 2 inside the gap of the tip and was 1.

After the review: the first repair read the sample at the opposite voltage. For a sample with onsite 1.0 at V=0.5 and
-0.5 it gave 0.0590 and 0.0405, and gives 0.0405 and 0.0590 now; the slope of the current is 0.0404 and 0.0580. The
normal branch of kappa takes the same tip as the superconducting one, so kappa above the gap goes to 1 also at a large
coupling, where it was 0.72 at T=0.8.

#### keldysh-rest-3. The Keldysh current of a normal tip grounded only one half of it

The selfenergy of the tip was frozen at zero energy and its last cell was not. For a superconducting sample at V=0.4 and
0.6 the slope of the current was 0.149258 and 0.114305, and is 0.175293 and 0.162791, the dI/dV of the scattering matrix.
The reviewer found the current equal to a static calculation of its own to 5e-10.

#### keldysh-rest-4. The broadening of a call

`get_dc_current(0.2,delta=0.01)` between two superconductors gave 0.01124, and gives 0.00911 now, the current of a probe
built with that `delta`.

#### keldysh-rest-5. A tip with a basis that the sample does not have

A superconducting tip on a sample without spin or without the Nambu basis raised a numpy error. The sample is written in
the basis of the tip now.

### Group: Second round, topology and special Hamiltonians

These files were barely named in the earlier records. The Bott index, the anomalous Hall conductivity in 2D, the orbital
magnetization, the KPM Chern marker, the multipole chiral number and the winding of the Green's function agree with an
independent route in every case tried.

#### topology-extra-1. The winding number from a determinant that underflows

The phase came from `det q`. For a chain of 130 cells with a hopping of 0.003 the determinant is below the smallest double,
and the winding number was -1 where it is +1 or 0. It takes the phase from `slogdet` now.

After the review: the test of the chiral symmetry and the one of the gap had an absolute floor, so a chain with a staggered
mass was accepted at a hopping of 1e-6. Both are relative now, and the one of the multipole chiral number too.

#### topology-extra-2. The quadrupole moment of more than two occupied bands

Two decoupled spins with moments 0 and 0 gave 0.5, and 1/2 and 0 gave 0. The formula multiplies the summed polarizations of
two sectors, which holds for one Wannier band per sector. It is refused for any other number of occupied bands. The notebook
of the multipole chiral number used a case that was right by luck, and adds the moments of the two copies now.

#### special-models-6. Half filling on a coarse mesh

The filling of `NbSe2`, `TaS2` and `TaS2_SOC` at zero energy was 0.5123, 0.5309 and 0.4813, and is 0.4994, 0.4993 and
0.5003 on an independent mesh. `TaS2(cdw=0)` and `TaS2(cdw=1e-8)` have the same bands now; the top at Gamma differed by
0.32. The mesh has a fixed density of k-points, `specialhamiltoniantk/fillingmesh.py`.

After the review: the density in 1D was too high, so it is at most 300 points per direction. The picture of NbSe2 in the
README and the Fermi surface of the guide were drawn again. `examples/2d/fit_bands` builds its Hamiltonian without the Fermi
level, which the fit absorbs, and always reaches the minimum.

#### special-models-1, 2 and 5. Graphene multilayers and H2HFH

`GrapheneHamiltonian` said that it is spinful on spinless matrices, and a mean field with V1 aborted the interpreter. It
takes every attribute of the Hamiltonian that it builds. The relaxation took a ribbon as a crystal and moved atoms by 0.95
bond lengths. `H2HFH` made the Hamiltonian of the caller spinful.

#### special-models-4. A labeled k-path went to the opposite point

At a tie between two replicas the search took the negative index. For `pwave_magnet(J=0.5)` on G to X the middle point had
-2.5 for spin up, and has -1.5, the value of the formula at kx=pi/2. The given point is kept when it is as close as the best
replica.

#### special-models-3. Terms between neighbors that found no neighbor

`add_rashba(0.05)` and eight pairing modes changed H(k) of `three_band_tmdc("MoS2")` by zero. One guard,
`check.require_bonds`, refuses a geometry without a bond of the length of the term and gives its first-neighbor distance. An
onsite term, a zero amplitude and an impurity site pass. A test of the spin spiral had a chain without such a bond, so its
Rashba coupling was zero, and has one now.

#### sweep-cross-1

One agent read the changes of the first round together. It found one regression, `operator_gap` of a finite system, which
raised in the new search for valleys, and it is repaired.

### Group: Third round, superfluid weight, entanglement and quasiparticle interference

The entanglement entropy agrees with the exact diagonalization in Fock space, and the superfluid weight with the second
derivative of the grand potential, in every case tried. The Li-Haldane spectrum was not checked again.

#### kondo-entangle-3. A Kosterlitz-Thouless temperature for an unstable state

The stiffness was the square root of det D, which is positive for a negative definite D. A square lattice with an s-wave
pairing of 0.4 in a field of 0.6 gave 0.103, where D is -0.262. For a field of 0.38 it gave 0.0585, and the solution is
0.0103.

After the review: a mesh can miss the negative weight at every temperature that the search visits. So the weight at the
solution is also computed on the points halfway between those of the mesh, and a negative one is refused.

#### kondo-entangle-1. The superfluid weight of a mean field at T=0

The defaults were T=0 and nk=20 for any Hamiltonian, so a gap converged at T=0.3 came with the occupations of T=0. The
default is the second derivative of the functional of the loop now. A temperature below 1e-4 of the largest hopping is the
numerical step of the loop, and is read as zero. After the review this limit follows the unit of energy.

#### kondo-entangle-2. The LDOS of a non-Hermitian Hamiltonian

The Lorentzian had the distance to the complex eigenvalue at a real energy too. One site with a loss of 0.2 gave 0.374, where
`h.get_dos()` gives 6.366.

#### kondo-entangle-4, kondo-entangle-5 and the crystal field. Inputs that were taken without a message

An integer mask of four sites out of eight gave an entropy of 0.690, and the boolean one gives 1.230. An impurity with
an onsite energy of -0.5i gave the map of the clean system.
