# The fifteenth sweep: wrong numbers, missing combinations and speed, 24 December 2026

This sweep had three aims: repair wrong numbers, speed up slow routines, and fill holes, the
combinations of features that could work and raised an error or gave a wrong number. The work
went in small groups. In each group one agent wrote the repairs, another one read them with
scripts of its own, and the first list was corrected where the second one found a problem.
Finders searched the code three times: the changes of the fourteenth sweep, the changes of this
one read together, sums over meshes, methods that no test calls, the numbers of the guide, and
the areas no sweep had reached. The committed code read here is 40ed7071. Most runs were on one
workstation, on two threads.

The findings follow by group, with the case, the numbers before and after, and what the second
reading changed.

## What users will see

Numbers that change, always toward the value of an independent route:

- The operator "mass" is the Laplacian of the band now. Every value changes.
- `h.add_rashba()` acts on every first-neighbor bond, also in 3D and between cells further away.
- `h.get_qpi()`: the map is even in q, its momenta are the multiples of 1/nk with q=0, and with
  `mode="pm"` its scale is smaller by about `nsuper` squared.
- The dI/dV of a superconducting junction at a small `delta`: the default voltage step is checked
  now. For two s-wave chains at V=Delta/2 and `delta=1e-4` it goes from 0.27 to -0.455. It can cost
  two to three times more. Close to V=2 Delta a peak can still be about 2% low.
- The dI/dV and the transmission of a 1D lead on a 2D lead, for every coupling other than 1.
- The readouts of a mean-field state use the mesh of its loop by default. After a loop with
  `integration="triangle"` or `"qtci"` they use its simplices, also at a fixed `fermi=`, and
  `h.get_total_energy()` is the simplex energy. To compare it with a supercell or a Nambu state,
  give the same points to both, `kp=h.geometry.get_kmesh(nk=nk)`.
- Spin spirals: `fractional=False` rotated by half of the angle, `NN_exchange(mode="spiral")` was
  zero for one site per cell, and `magnetic_response_map` was at 2q.
- `write_anomalous_hopping`, `disorder.phase` and the static correlators of a Nambu Hamiltonian.
- The gap of `hp_heisenberg(k=)`, and the entanglement of a region that lost one site by rounding.
- `chargechi` at a finite temperature, which missed the term of the partly filled levels.
- The spread and the centers of some Wannier functions, toward the smaller spread. The two
  superconducting cases kagome `bands=[5,6]` and three-site chain `bands=[2,9]` go up slightly, 3.28
  to 3.35 and 1.723 to 1.731.
- `h.set_filling()` with one filling per site in small units of energy.
- `h.get_gap()` and `h.get_bandwidth()`, which missed a band edge at a small negative momentum: 19 of
  80 band edges of random Rashba lattices were off.
- `h.get_ipr()` and the operator "ipr" use the density of a site. They are up to two times larger for
  a spinful state not along z, and larger for a Nambu state. `h.get_tails()` changes by a factor 2
  for some states, and is infinite for a state on a single site.
- `h.extract("spin_mixing")` and `"hopping_spin_mixing"` are not divided by the size of the cell.
- `h.get_total_energy()` after a triangle loop with one number of k-points per direction, or of a
  supercell of such a loop.
- Hexagonal flakes that were centered on a bond have the sixfold rotation, and another number of
  sites: the default `n=5` has 150 and had 130.
- `diagram2d` with `nite` above 1 returned the map with x and y exchanged. `ldosr_generator` was too
  large by the number of k-points. `meanfield.keldysh` was zero on bonds shorter than 1 by rounding.
  `chi.pmchi` and `evolve_local_state(mode="chi")` have another scale.
- The default 2D k-path starts at Gamma, so every point moves by one place.
- The cotunneling dI/dV of a Kondo lattice at finite temperature, up to 24% too large on the default
  energy grid, and `h.get_surface_kdos()` in 3D, which labels each momentum by its position on the path.
- The lattice gas and the Ising model with a coupling given once per bond, their correlators beyond
  four shells, and classical spins with couplings below 1e-5, which were dropped.
- `get_ldos` of a 2D junction places the cells along the junction and not along the interface.

Calls that raise now:

- A complex onsite energy or coupling that makes the Hamiltonian non-Hermitian, unless the
  Hamiltonian is built with `non_hermitian=True`, and many readouts of a non-Hermitian Hamiltonian.
- An unknown keyword of a junction, of `h.get_dos()` and of `h.get_ldos()`.
- An empty energy window, a reversed one or a band index out of range in
  `h.get_wannier_hamiltonian()`.
- The Green's function of a chain with a hopping that is not the dagger of the backward one.
- An orbital index past the last one, which read random memory.
- `h.get_spin_chern()` and `h.get_mirror_chern()` when the gap of the projected operator closes inside
  the zone, where they gave numbers that are not integers.
- `h.remove_sites()` on a converged Kondo or Anderson lattice, and a ribbon or a film of one before its
  mean field. The ribbon of a converged one is an ordinary Hamiltonian.
- A 2D central region that is repeated across the junction, and a non-reciprocal lead.
- `h.generate_spin_spiral()` on a Hamiltonian with a Rashba coupling that does not conserve the spin
  along the axis of the spiral. The bands were wrong by up to 1.27.

New combinations:

- Spinful and Nambu Hamiltonians in `h.remove_sites()`, `h.get_magnetization()`, `h.align_magnetism()`,
  `project_interactions` and the static correlators.
- One number of k-points per direction, `nk=[n1,n2]`, in every route that takes a mesh.
- Spin waves, entanglement and `h.get_1dh()` in 3D.
- Excitons with an exchange J by its three spin channels.
- Junctions, chains and 2D leads with hoppings of any range, `landauer` of a 2D junction and
  without a central region, normal leads in the Keldysh route, the channel-resolved transmission,
  and `get_kappa` of a 1D lead on a 2D superconductor.
- The DOS by KPM with any operator, and the projected DOS with an operator.
- More groups of superconducting bands in `h.get_wannier_hamiltonian()`, `auto_split_clusters=True`
  for them and together with `trial_vectors=`. The result carries `wannier_interpolation_error`,
  with a warning when the mesh is too coarse.
- `h.add_kekule()`, `h.add_chiral_kekule()` and `h.add_hopping_matrix()` on a periodic Nambu Hamiltonian,
  and `h.get_surface_kdos()` with the name of an operator.
- A Kondo hole: `h.remove_sites()` on a Kondo or Anderson lattice before the mean field.
- `get_ldos` of a junction with one central Hamiltonian, and `get_dos(energy=...)` with one energy.

Faster: the pairing readouts (61 to 74 times), `h.get_qpi(mode="pm")` (11 times), the rotor of the
Anderson lattice (2.6 times), the thermal dI/dV of a 2D metal (no result in 120 s before, 24 s
now), and the real-space time-dependent Hartree-Fock response, whose memory goes from 1155 to 94
MB. Slower: `partial_eigh` with `which="below"` and a shift just below a flat band, 2.5 s against
0.25 s.

## What stays open

Decisions for the maintainer:

- The temperature of a sum of two states that were converged at different temperatures (entry 32 of
  `open_items.md`).
- A definition of a commensurate potential in 3D, and of a skyrmion texture on the square lattice.

Wrong or not settled:

- The quantics loop of a Nambu state on the triangular lattice (tilted exchange, U=-2, `fermi=-1`,
  `nk=16`) does not converge for 9 of 10 seeds. This is older than the sweep.
- The full Bethe-Salpeter equation keeps the energies above zero only, so a Goldstone mode at zero can
  be lost by rounding (`bsetk/solve.py`).
- The peak of the Keldysh dI/dV at V=2 Delta can be 2% low at the default step, and a gapped junction
  spends 3000 momenta on a value of 1e-13 (diff-single-3).
- A cubic supercell that is coarse, after a triangle loop at `nk=[6,4,8]`: the error of its energy went
  from 1.2e-3 to 5.2e-3, since it integrates over its own simplices now.
- An operator that depends on k, such as "unfold", sums the points after a triangle loop and not the
  simplices.
- `h.get_multi_fermi_surface()` writes a DOS.OUT that sums over its drawing window, which is not a density of
  states in an oblique lattice.
- `get_ldos` of a junction draws a central cell with other positions than the lead at the positions of
  the lead. The LDOS is right.
- The mesh of a Wannierization with one k-point along a direction (diamond, `nk=[1,30,2]`) can give a
  negative spread.
- Kekule bonds of a layer whose heights differ by more than 1e-3.
- The first `get_hamiltonian()` of a process imports jax when it is installed, and this import draws from
  the global random numbers of numpy. So a disorder seeded with `np.random.seed(1)` before that call is
  another one in the second call of the same process, or without jax. The repair is to restore the state
  around the import in `gpu.py`. It changes the numbers of the seeded examples, figures and pages, so they
  have to be drawn again in the same step.
- `_min_direct_gap` and `_band_extremum` of the topology start from three or four points of the mesh, which
  can in principle lie in one valley. No failing case is known.

Refused, with a message: the longer range in the lead of a `LocalProbe`; the filling per site of a paired
state; the triangle rule of the second harmonic in 3D; the screening, `solver="qtt"` and the device path of
the optics for an x or y exchange channel; `auto_split_clusters` with `trial_vectors` for a Nambu
Hamiltonian; the adaptive DOS in 3D, by its cost.

Slow: `get_kappa` with `temp` of a 1D lead on a 2D superconductor (47 s), `partial_eigh` with
`which="below"` just below a flat band, and the text files of `write_qpi`, which cost 5 to 8 times the
calculation.

Not read: the GPU paths, the Floquet current of junctions, the quantics integration of the
conductivities, the dielectric function and the plasmons on rectangular meshes, and the timings of the
guide. The vendored `wannierpy` changed in five files (`_engine/__init__.py`, `_engine/disentangle.py`,
`_engine/kmesh.py`, `_engine/wannierise.py`, `api.py`), and the changes have to reach its own repository
before the next copy.

## Tests

The whole suite was run on the code of the sweep in two halves, four threads each: 1751 tests pass and
one is skipped. The 327 quick examples run too. The last two repairs, the error of the Wannier
bands and the spin spiral with Rashba coupling, came after this run, and the folders they touch
were run again. The sweep adds 197 tests, which take roughly 90 s together. The figures and the
notebooks that call a changed routine were drawn again and compared, and the ones that were out of
date were replaced.

## The findings

### Group: Spinful and Nambu Hamiltonians where only one was accepted

#### hilbert-extra-anomalous-hopping

extract.hopping_spinful (behind h.write_anomalous_hopping) overwrote the spin-diagonal part of the block of a bond with the off-diagonal one, so a singlet (d-wave, extended s) or a d-vector along z wrote nothing. Now half the sum of the moduli of the four entries. Three functions of extract.py with no caller removed. dx2y2, delta=0.3, square lattice, nrep=3: 0 lines before, 12 bonds of 0.3 now. d-vector along x: same file, difference 0.

After the review: src/pyqula/extract.py hopping_spinful: the strength of a bond is the norm of its 2x2 spin block, sqrt(sum |t|^2/2), in place of half the sum of the moduli, so it does not depend on the spin axis. tests/superconductivity/test_anomalous_hopping_file.py: a new test with a dx2y2 pairing plus a unitary and a non-unitary p-wave, under spin rotations, against sqrt(|psi|^2+|d|^2). p-wave delta=0.3, d along z, rotated about y by 0, 0.125, 0.25, 0.5: 0.3, 0.392, 0.4243, 0.3 after the first repair, 0 bonds, 0.1148, 0.2121, 0.3 in the unchanged code, 0.3 in all now. d=(1,1,1)/sqrt(3): 0.4182 to 0.3. d=(1,i,0)/sqrt(2): 0.2121 to 0.3. Singlet and in-plane real d: 0.3 as before.

#### hilbert-9

u.get_vev() of a Nambu ultracell, with operators.vev_operator as hs.get_vev(); with a BdG window the check of a cut above is not needed, the dropped states are the mirror of the frozen ones NotImplementedError before; now hs.get_vev() to 1e-10 for the occupation, sx, sy, sz and the s-wave pairing, every state kept with modulated pairing, and with a cut at zero modulation

After the review: `ultra_long_range.md` still said that `get_vev` raises for a Nambu Hamiltonian, and it says now that it is built. no change in the tree

#### hilbert-1

h.remove_sites on spinful and Nambu: the list of sites is repeated over the components of each matrix, also those of h.V and h.Vchannels; a list of the wrong length raises before anything changes. crop_matrix is one indexing for dense, without numba NotImplementedError before; spinless bit for bit

#### hilbert-4

magnetism.compute_magnetization of a Nambu Hamiltonian from the electron sector of the density matrix; groundstate.mz and groundstate.magnetization through h.extract; the first of the two definitions of groundstate.mz removed NotImplementedError before; spinful bit for bit

#### hilbert-5

h.align_magnetism on Nambu, the hole pair of a site rotated as its electron pair NotImplementedError before; spinful unchanged

#### hilbert-6

disorder.phase on spinful and Nambu: one phase per bond, conjugated on the holes, also on the bonds between cells, sparse kept sparse; refused with a nonzero pairing as h.add_peierls (orbital_field_in_a_superconductor.md) NotImplementedError before for spinful and Nambu; a spinless island bit for bit at the same seed; a periodic spinless Hamiltonian changes, only the bonds inside the cell had a phase (none on the chain)

#### hilbert-7

h.project_interactions of a spinful Hamiltonian, the pair density of a site summed over spin; Nambu still refused NotImplementedError before; spinless bit for bit

#### hilbert-8

chi.static_charge_correlator, static_sx/sy/sz_correlator on Nambu, one sum over pairs of states for every Hilbert space (one diagonalization instead of four, no numba) NotImplementedError before; spinless and spinful to 6e-17

#### hilbert-extra-pseudocontact

pseudocontact.write_correlator of a spinful island, sum of |G_ji|^2 over the spin at both ends, resummed on the sites; the unreachable full-inversion branch removed; Nambu still refused NotImplementedError before; the spinless reference number is unchanged

#### hilbert-3

nothing to repair: h.turn_spinful returns on a Nambu Hamiltonian and h.turn_nambu is harmless when asked twice. The refusal was in multicell.turn_spinful, which had no caller, removed no change of behaviour

#### hilbert-10

nothing to repair: every named constraint already takes a Nambu Hamiltonian through remove_spinful_sector, and a Nambu Hamiltonian is always spinful, so the Nambu branch of remove_spinless_sector could not be reached, removed no change of behaviour

### Group: Three dimensions and finite systems

#### threed-1a

h.add_rashba lost the coupling on every first-neighbor bond towards a cell the multicell Hamiltonian stored no hopping to (a second-neighbor-only model, an onsite-only one). rashba.add_rashba now builds the coupling on the cells that hold a first neighbor and stores it through kanemele.add_to_hamiltonian, one path for every dimension and storage form. square and cubic lattice, tij=[0,1], add_rashba(0.3), k=(0.1,0.23,0.37): largest error of the Rashba block against the hand Bloch sum 0.69 before, 0 after. 457 Hamiltonians that worked (chain, square, triangular, honeycomb, kagome, cubic, diamond; dense, sparse, Nambu, callable c) are bit for bit the same.

#### threed-1b

The refusals that told to call h.turn_multicell() first were unreachable, since a 3D Hamiltonian is always multicell: check_storage of kanemele.py, two branches of rotate_spin.py, the ones of clean.py and htk/modify.py are removed. no number changes; 3D Rashba, Kane-Mele, Haldane, spin rotation, spin spiral and clean already worked and are bit for bit the same

#### threed-3

The operator "mass" was not the curvature of the bands. mass.py had one (2 pi)^2 too many, one lattice constant where the reduced to Cartesian change needs two, only |a1| for every direction, and no coupling between the bands. It is now the trace of mass.inverse_mass_tensor(h,k), <n|d_a d_b H|n> + 2 sum_m Re(h^a_nm h^b_mn)/(E_n-E_m), built with nonlineardc._band_blocks, in 1D, 2D and 3D, for spinful, sparse and Nambu bands. mass.effective_mass (1D, finite differences, no caller in the package) had the same single lattice constant, repaired. h.get_bands(operator="mass") of the chain at k=0: -0.0507 before, -2 now (the band is 2 cos k); in the doubled cell +-0.0507 before, +-2 now. Generic honeycomb, bichain and diamond bands with Rashba and a tilted field agree with the finite-difference Laplacian to 1e-4. effective_mass on the doubled chain at k=0.1: 0.951 before, 1.902 now; unchanged for a lattice constant of 1.

After the review: mass_operator copies the Hamiltonian once, so the operator belongs to the Hamiltonian it was built from, as the energy and velocity operators do. Test test_mass_operator_belongs_to_its_hamiltonian. After h changes in place, the reused operator mixed the old matrix at the last k-point with the new one elsewhere; now it is the old operator at every k-point, to 1e-12.

#### threed-8a

h.set_finite_system(n,periodic=True) in 3D, and both the open and the periodic cluster of a Hamiltonian with hoppings beyond the neighboring cells (also when a hopping goes around the cluster). The sum runs over the hoppings of every cell, one path for every dimension, in place of the single-cell storage of 1D and 2D. 3D periodic: NotImplementedError before; chain with four shells and n=3, open or periodic: ValueError before. Now the spectrum is the one of H(k) on the n1 x n2 x n3 mesh to 1e-10. 44 clusters that worked (1D, 2D, 3D open, normal, Nambu, mean field with its interaction) are the same to 1e-15.

#### threed-1c/7

The matrix and the spinful hopping generators already work in 3D, since g.get_hamiltonian builds every periodic Hamiltonian from a function as multicell. The refusals in htk/g2h.py and neighbor.generate_parametric_hopping were on branches no 3D geometry reaches, and are removed. no number changes; diamond with a spin-dependent complex hopping, through tij= and through mgenerator=, equals the hand Bloch sum to 3e-17

#### threed-2

h.get_total_energy(mode="integrate") in 0D and 3D, with one nquad over the directions of the lattice in place of a branch per dimension. NotImplementedError before. Diamond insulator with Rashba and a tilted field: -4.31928507 against -4.31928508 on the nk=20 mesh, 1.7 s; a cubic metal gives -1.0030 against -1.0024 at nk=60, 10 s at the default tolerance.

#### threed-8b

h.get_1dh(k=[k1,k2]) of a 3D Hamiltonian: the chain along a3 at the transverse momentum (k1,k2). A single number other than zero, a non-Hermitian Hamiltonian and a hopping beyond the neighboring cells are refused. NotImplementedError before. Diamond with Rashba and a tilted field: the chain at kc has the bands of H(k1,k2,kc) to 1e-10. The 2D path is the same code.

After the review: geometrytk/fractional.py: transverse_vectors(a1) gives the two unit normals of a 1d lattice vector, z being one of them for a chain in the xy plane, and get_fractional_function uses them, so a chain along z has fractional coordinates. The z chain of the cubic lattice is a case of test_the_chain_of_a_3d_hamiltonian, with its doubled cell. cubic_lattice h.get_1dh([.1,.2]): LinAlgError before, now bands, DOS, LDOS, filling, current, velocity and mass equal the chain along x exactly, and the V1 mean field to 2e-12.

After the review: fractional2real in 1d rebuilds x, y and z on the same axes, so g.shift keeps the structure of a chain tilted out of the plane. Test test_a_shift_of_the_chain_keeps_its_structure. Two-site chain with a1=(1,1,-2): distance modulo a1 1.0488 to 0.9487 after a shift before, 1.0488 now. 1d geometries in the plane: 66 of 70 cases bit for bit (sites, vectors, fractional coordinates after shift, rebuild and supercell), 3 to 1e-15, and one still refused as before.

### Group: One number of k-points per direction

#### nkdir-1

Every route that takes a k-mesh reads nk through kpointstk.kmesh.nk_per_direction (number_of_kpoints and square_nk beside it): triangle and tetrahedron DOS, LDOS, optical, SHG, chi, density matrix, Fermi level, mean field and its readouts, Bloch selfenergy and dyson, embedding, Wannier, QPI (pm, tmatrix, born), excitonic optics and SHG, magnon thermal Hall, Fermi surface and Berry curvature maps, nested Wilson loop, spin Chern, quantum geometric tensor. scalar_nk is removed, so the shared diagonalization of the responses is used on a rectangular mesh too. integration='qtci' and solver='qtt' refuse different numbers with a ValueError that names the alternative. nk=[n1,n2] raised TypeError on these routes and runs now; nk=[n,n] equals nk=n exactly on every route swept (1e-15 in the qtci mean field). nk one number keeps its numbers.

After the review: kpointstk.kmesh.mesh_broadening(nk,dimensionality) gives the default width 5/nk, with nk the smallest number of points per direction and one direction for a finite system. dos.dos_kmesh, nonhermitiantk.dos.dos_biorthogonal and the third route with this default (topology.py, the map over an operator resolved k-window) use it. Test: tests/spectrum/test_nk_per_direction.py::test_the_levels_of_an_island_have_the_width_that_nk_sets, two cases. island h.get_dos() had width 5.0 whatever nk; now 0.05 at nk=100 and 0.25 at nk=20, bit for bit the unchanged code. nk=[20] works too

After the review: square_nk reads a finite system as one direction, so its callers do not have to; oracle.qtt_nk drops its own max(dimensionality,1). in 0D a scalar nk was refused as a mesh with different numbers per direction, in the qtci Fermi level of a finite BdG system for instance; now the refusal that 0D has no qtci density matrix is raised, as in the unchanged code

#### nkdir-2

The simplex meshes (segments, triangles, tetrahedra), their volumes, the row grouping of the SHG kernel and the index map of a q on the mesh take unequal numbers, and a mesh one point thick. TypeError before. Now the rectangular mesh equals the one of the crystal with a1 and a2 exchanged at the exchanged nk to 1e-9 (DOS, LDOS, optical, SHG, chi, 3D DOS and chi with three different numbers), and nk=[16,1] equals the 1D crystal to 1e-10.

#### nkdir-3

Checked only: the embedding (default and gf_mode='full') runs with both forms and equals nk=n, tests/transport passes. The transport, keldysh and entanglement routes keep nk as one number over their transverse direction. no change of behaviour; 47 routes at one-number nk give the arrays of the unchanged code bit for bit

#### guide, after the review

reference-hamiltonian.md, delta of h.get_dos(): with one number per direction the smallest one sets the default broadening. the page gave 5/nk only

### Group: Excitons and responses

#### responses-1

The BSE kernel sums the three spin channels of h.Vchannels (bsetk.interaction.exciton_interaction returns the channels, KernelFactorization adds the terms of each one with PairBasis.in_spin_frame). Served: dense (full and tda), iterative, exciton bands, spectral functions, excitonic optics and SHG with dense and kpm. Refused with a message: screening, qtt, and the GPU path of the kpm optics. honeycomb U=5 J1=0.4 nk=4: NotImplementedError before; now lowest excitons 0, 0, 4.476637 at Q=0 and 1.053023, 1.053023 at Q=(0.25,0,0) for the moment along z, x and a tilted axis, equal to get_magnon_energies(channel='all'). U, V1 with Rashba: every route bit for bit.

After the review: documentation/guide/excitons.md, the paragraphs on the exchange: the Goldstone mode at zero energy is stated for tda=False in an antiferromagnet, tda=True moves it to a finite energy there and leaves it at zero in a fully polarized ferromagnet. The page also says that tda=False returns only positive energies, so that a zero mode can be missing by rounding, and points to h.get_goldstone_residual(). No code changed. Honeycomb, U=5, J1=0.4, nk=4, lowest two excitons at Q=0: 0, 0 (8e-6 by rounding) with tda=False and 1.261718 twice with tda=True, the same for the moment along z and tilted. With onsite 0.3,-0.3 and U=4: 0, 0 and 1.272745 twice, as the reviewer found. Ferromagnet U=14, J1=-0.4: 0 and 0.316766 with both; for the tilted moment tda=False drops the zero and starts at 0.316766.

#### responses-2

The crash of finding 29 was already closed in the base (V2dict makes a sparse h.V dense, all five calls of the finding run there). What was left was the N x N allocation on the real-space route: V2dict, bare_interaction, transverse_channels and interaction_channels take sparse=True, and TruncatedTDHF uses it, so h.V and h.Vchannels stay sparse from the sparse engine to the operator. TruncatedTDHF(rho='kpm', radius=3, npol=100) on a chain of 3000 sites with sparse h.V: peak of the python allocations 1155 MB before, 94 MB after; the applied vector has the same norm in every printed digit.

### Group: The first repairs

#### combinations-6. The sum of a Hermitian and a non-Hermitian Hamiltonian loses the non_hermitian flag when the Hermitian one comes first, and so does a complex number times a Hamiltonian, so the spectrum and the responses are read from one triangle of H(k)

`algebratk/hamiltonianalgebra.py`, wrong number.

Case: g=geometry.honeycomb_lattice(); h=g.get_hamiltonian(has_spin=False,tij=[1.]); x=g.get_hamiltonian(has_spin=False,tij=[1.],non_hermitian=True); x.add_onsite(lambda r:-0.2j*(r[0]>0)); h+x against x+h, get_bands(kpath=[[0.1,0.2,0.]]), get_optical_conductivity(energies=[1.],nk=10,delta=0.2)

Measured: (h+x).non_hermitian is False and (x+h).non_hermitian is True, with the same matrices. The bands of h+x are the real numbers [-4.29792,4.29792], those of the Hermitian part alone, and those of x+h are [-4.29676-0.1j,4.29676-0.1j]. (h+x).get_optical_conductivity returns 0.04859-0.07759j with no message, while x+h raises NotImplementedError. 1j*h is flagged Hermitian too, with bands [-2.14896,2.14896].

Repair: algebratk/hamiltonianalgebra.py: add sets non_hermitian = h1 or h2; the products (one helper _product) set it for a complex number, and for a product with a set of hoppings whose result is not Hermitian. h.add_hamiltonian takes the flag of the added Hamiltonian too, and add_hopping_matrix builds its term with the flag of h honeycomb with loss 0.2i on one sublattice, k=(0.1,0.2): bands of h+x +-4.29792 real before, +-4.29676-0.1i now, as x+h and numpy eigvals; 1j*h real before, imaginary now. Hermitian sums and real factors bit for bit the same

After the review: flag of a sum or product from its matrices, relative tolerance, deliberate flags kept h*x+x*h and i(h*x-x*h) unflagged, optical conductivity 0.02722+0.13306i as the base; product at 1e-4 flagged, bands 3.56254, 3.77763 (were 3.25487, 4.00771)

#### combinations-7. h.add_onsite with a complex value on a Hamiltonian built without non_hermitian=True makes H(k) non-Hermitian and keeps the flag False, so the gain and loss are dropped from the bands, the ED density of states and the conductivity with no message

`hamiltonians.py`, silent misuse.

Case: h=geometry.honeycomb_lattice().get_hamiltonian(has_spin=False,tij=[1.]); h.add_onsite(lambda r:0.3-0.2j*(r[0]>0)); h.get_bands(kpath=[[0.1,0.2,0.]]); h.get_optical_conductivity(energies=[1.],nk=10,delta=0.2); h.get_dos(energies=[0.,0.5],delta=0.1,nk=60) and mode='Green'

Measured: h.non_hermitian stays False. The bands are the real numbers [-1.84896,2.44896], the conductivity returns 0.11164+0.01546j, and the two routes of the DOS disagree: ED [0.14555,0.11449], Green [0.17453,0.15132], since only the second one sees the imaginary part. h.check() raises, but none of these observables calls it. A complex number instead of a function does the same.

Repair: check.require_hermitian_term (new guard, relative 1e-8): a ValueError naming non_hermitian=True when a term that is not Hermitian is added to a Hamiltonian built as Hermitian. Called by add_onsite (number, list, function), add_sublattice_imbalance, add_zeeman, add_exchange, add_antiferromagnetism, add_rashba, add_strain, add_hopping_matrix and add_hamiltonian. Refusal and not a flag set behind the user, as the valley exchange already does honeycomb, onsite 0.3-0.2i on one sublattice: real bands -1.84896, 2.44896 and no message before, ValueError now; with non_hermitian=True unchanged. Real terms bit for bit the same. add_kekule with a complex t on a non-Hermitian Hamiltonian now puts the same t on the bonds between cells as on those inside

After the review: check.require_real_strength on the strength of Rashba, Kane-Mele, Haldane, modified Haldane, anti-Kane-Mele; kanemele.add_coupling stores the hopping to -d as the adjoint of the coupling of the conjugate strength; add_rashba uses it Hermitian H, strength 0.3+0.2i: silent, bands off by 0.41 to 0.54, now ValueError. Flagged H: honeycomb cell against the 3x3 supercell differed by 0.20 to 0.22, now 1e-14. Real strengths bit for bit equal to the base on 5 geometries

After the review: add_hopping_matrix reads the hopping to -R as fm in the opposite direction of the same bonds; 0d branches of add_kekule and add_chiral_kekule checked chain with 0.5+-0.2 second neighbor, k=0.1: 1.80344 silent, now ValueError, 1.92705-0.38042i with the flag. Real chiral Kekule on the primitive flagged cell: 2.38178-0.16044i, now 2.26536 as the base

#### combinations-5. The Berry operators in get_kdos_bands(mode="green") give another number for a sparse Hamiltonian than for the dense one, since the sparse branch of berry_operator applies the matrix B(k,e) and not its Hermitian part, so every supercell is affected

`topologytk/green.py`, wrong number.

Case: h=geometry.honeycomb_lattice().get_hamiltonian(has_spin=True,tij=[1.]); h.add_kane_mele(0.05); h.add_rashba(0.1); h.add_sublattice_imbalance(0.4); h.add_zeeman([0.1,0.,0.2]); s=h.copy(); s.turn_sparse(); get_kdos_bands(kpath=[[0.13,0.21,0.]],energies=(the four levels -2.21284,-1.76919,1.68255,2.29947),delta=0.05,operator='berry' or 'szberry',mode='green')

Measured: operator='berry': dense [2.21806,-0.50887,-0.65493,-1.04184], sparse [2.32110,-0.83998,-0.59771,-1.13586]. operator='szberry': dense [4.56998,-7.63947,-2.92983,3.05547], sparse [3.46215,-6.00495,-0.40862,0.70133]. The difference does not grow at a peak when delta falls (0.05 to 0.5 per level for berry), so it is worst away from the peaks and at a moderate delta. h.get_supercell(2), which is sparse, at the same k, delta=0.05, energies (-2,-1,0,1,2): [0.6224,-9.7719,-0.0127,0.6608,0.2535] against [1.2204,-10.336,-0.0006,-0.7264,-0.0689] after get_dense(), even a different sign at E=1.

Repair: topologytk/green.py: the sparse Berry operator applies the Hermitian part of L B R, as the dense one, with four more solves of the same factorization (trans='H'); operators.get_matrix_operator passes k to the operator Kane-Mele honeycomb with Rashba and Zeeman, mode='green', berry at the four levels: sparse 2.31084,-0.84091,-0.59959,-1.13891 before; 2.21293,-0.50934,-0.65587,-1.04337 now, equal to the dense route and to a numpy oracle; szberry and szvalleyberry too. mode='ED' keeps its numbers to roundoff

#### diff-interacting-1. chargechi and chargechi_row at finite temperature drop the static term f'(e) of a state with itself and of degenerate states, which chiAB_q keeps, and divide by zero at delta=0 (neighbor of responses-1)

`chi.py`, wrong number.

Case: Case A: g=geometry.chain().get_supercell(5); g.dimensionality=0; h=g.get_hamiltonian(has_spin=False); h.add_onsite(0.3); chi.chargechi(h,i=0,j=1,es=np.array([0.]),delta=1e-7,temp=T). Case B: four-site ring, hopping 1, onsite 0.05, 0d spinless, chi.chargechi(h,i=0,j=j,es=np.array([0.]),delta=1e-6,temp=0.1).

Measured: Case A, T=0.3: chargechi 0.1089283, chiAB_q 0.0888196, finite difference 0.0888196. T=0.05: 0.1273592 against 0.1273582 and 0.1273582. For i=j=0 at T=0.3, chargechi_row gives -0.2757186 and chiAB_q -0.3682089; chargechi with delta=0 raises ZeroDivisionError. Case B, j=0,1,2: chargechi -0.15625, 0.03125, 0.09375; chiAB_q and finite difference -0.74376, 0.03125, -0.49376, so j=2 has the wrong sign.

Repair: chi.py: one jitted pair_response for chargechi and chargechi_row. A pair of the same energy (chiAB.DEGENERATE_TOL) gives the derivative f'(e) at omega=0 and nothing at a finite frequency, since a finite system has no continuum around the pair (chiAB has a crossover of width delta, meant for a k-mesh). evolve_chi leaves the static term out (static=False) four-site ring, T=0.1, omega=0: now d n_i/d mu_j to 1e-6 for every j, also at delta=0, which divided by zero before. Every finite frequency, chargechi_reciprocal and evolve_chi are the same to 2e-15

After the review: chargechi_reciprocal without the static term; |omega|<1e-8 is static E=0 row maximum 500000, now 0.314145 as the base; omega=-2.2e-16 gave -0.19707, now -0.20008

#### diff-single-1. set_filling with one filling per site, or average=False, smears the occupations by a fixed 0.01, so a Hamiltonian in small energy units gets another filling with no notice

`filling.py`, wrong number.

Case: s=0.01 or 0.001; h = s*geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); h.set_filling([0.3,0.6],nk=20). Also h = geometry.triangular_lattice().get_hamiltonian(); h.add_zeeman([0,0,1.]); h = s*h; h.set_filling(0.25,average=False,nk=20); h.get_filling(nk=60)

Measured: Honeycomb, fillings of the two sites at T=0 on nk=60: s=1 gives 0.2998, 0.5980; s=0.03 gives 0.3188, 0.6673; s=0.01 gives 0.2555, 0.7445; s=0.001 gives 0.0174, 0.9826 (onsite energies 8.5 and -4.1 in units of the hopping, against 1.41 and 0.35 at s=1). Triangular: 0.2551, 0.2332, 0.2140 and 0.0 for s=1, 0.03, 0.01 and 0.001, while average=True gives 0.2563 to 0.2564 at every s. A zigzag ribbon with 0.4 on every site gives 0.0 on every site at s=0.001. The code before the commit gives the same numbers at small s, so the repair input-kinds-1 of bug_audit_14.md kept this case. The width of 0.01 is in the docstring, but its test of the error is made at that width, so nothing is raised.

Repair: filling.py: the width of the occupations of set_individual_filling is 0.01*min(1,t), t the largest hopping (multicell.hopping_scale, the helper of chitk/channelchi.py moved there and made general over spinless, spinful and Nambu) honeycomb with fillings 0.3 and 0.6 in units s=0.001: fillings 0.0174, 0.9826 before, 0.2998, 0.5980 now, with the onsite energies of s=1 times s; triangular in a field at 0.25: 0.0 before, 0.2551 now. For a largest hopping of 1 or more the numbers are bit for bit the same

#### diff-interacting-3. The superfluid weight, the BKT temperature and current.weighted_current ignore the gain and loss of a non-Hermitian Hamiltonian with no error (neighbors of input-kinds-6 and responses-3)

`sctk/superfluidweight.py`, silent misuse.

Case: h=geometry.square_lattice().get_supercell((2,1)).get_hamiltonian(); h.add_onsite(lambda r:0.3*np.sign(r[0])+0.5); h.non_hermitian=True; h.add_onsite(lambda r:0.5j*np.sign(r[0])); h.add_swave(0.4); h.get_superfluid_weight(nk=10,T=0.02); h.get_bkt_temperature(nk=10). Current: spinless bichain with intracell-diagonal onsite +-(0.3+0.5i) and an added hopping diag(p,p/2), p=0.3 exp(0.7i), to the next cell; weighted_current(nk=20, fun=(1+0.3e)/(1+exp((e+0.5)/0.2))).

Measured: Diagonal of the weight 0.6614216, 0.7480116 and T_BKT 0.1748789, identical with and without the gain and loss, while H(k) at k=(0.13,0.2,0) has eigenvalues with imaginary part up to +-0.0840466. weighted_current gives -0.012814, 0.0127886 in both cases, while the bands at k=0.13 are 1.8191+0.0858i, -1.7705-0.0858i against 1.8855, -1.8369. The Hermitian solver reads one triangle of the matrix and drops the imaginary diagonal.

Repair: check.require_hermitian in the superfluid weight (TwistOperators), current.weighted_current, and in every other public routine a sweep over the methods found to return the numbers without the gain and loss or to diagonalize H(k) with a Hermitian solver: get_multildos, the simplex integrations of the DOS and LDOS, the spin splittings, the spin, mirror and sector Chern numbers, the Bott indices, the nested Wilson loop, the symmetry eigenvalues, the orbital magnetization, the multipole chiral number, the local Chern markers, the T-matrix and impurity QPI, the band map, the composite fermion gap, the IPR, the localization length, the effective mass, evolve_green, nodes.degenerate_points, the spin texture numbers of the Hamiltonian without gain and loss before, NotImplementedError now. Hermitian Hamiltonians unchanged

#### combinations-2. Embedding.get_dos and get_ldos accept energies=, and get_gf a misspelled keyword, and ignore it, returning the value at energy 0

`embedding.py`, silent misuse.

Case: h=geometry.chain().get_hamiltonian(has_spin=False); m=h.copy(); m.add_onsite(1.); e=embedding.Embedding(h,m=m); e.get_dos(energies=[0.5,1.],delta=0.2); e.get_ldos(energies=[0.5,1.],delta=0.2). For get_gf: the same with tij=[1.,0.6], e.get_gf(energie=0.5,delta=0.1)

Measured: e.get_dos(energies=[0.5,1.],delta=0.2) returns the single number 0.12694, the DOS at energy 0, with no message. get_ldos gives the same 0.12694. e.get_gf(energie=0.5,delta=0.1) has the modulus 0.63012 of e.get_gf(energy=0.,delta=0.1). h.get_dos(energies=...) of a Hamiltonian is the normal spelling, and e.didv(energies=[0.5,1.]) and e.multidos(energies=...) of the same object do sweep.

Repair: Embedding.get_dos(energies=) goes to the existing sweep multidos and returns (energies,dos); get_ldos refuses energies= naming eb.multildos; get_gf_exact, its batch, boundary_embedding_gf, ldos_sweep and get_ldos no longer take **kwargs, so an unknown keyword is a TypeError. The Green's function of an embedding inside a LocalProbe (didv, kappa) goes through one helper, didv.probe_gf, which drops mode, gtype and numba, that the embedding never read chain with an onsite 1: get_dos(energies=[0.5,1.],delta=0.2) gave the single number at energy 0 (0.12694), now the values at 0.5 and 1. get_gf(energie=0.5) gave the value at zero energy, now a TypeError. Other calls unchanged

After the review: Embedding.multidos accepts write= TypeError, now 0.142648395 0.146440382 as the base

#### diff-single-4. A 1d geometry with a1 along z has no fractional coordinates and no supercell

`geometrytk/fractional.py`, crash.

Case: g = geometry.chain(); g.a1,g.a2,g.a3 = [0,0,1],[1,0,0],[0,1,0]; g.get_fractional(), or g.get_supercell(2).get_hamiltonian(has_spin=False)

Measured: LinAlgError, singular matrix, in both. get_hamiltonian and get_bands of the unit cell work (top of the band 2.0). transverse_vector returns y for this a1, and the basis (a1,y,z) is singular. The review of the code before the commit showed the same error.

Repair: geometrytk/fractional.py: chain_basis gives the axes of the fractional coordinates of a 1d geometry, x and y when a1 is along z; fractional2real uses the same basis for the three components bichain with the axes permuted so that a1 is along z: LinAlgError before; now the fractional coordinates, the bands of the 3-cell supercell and the shift of the chain along x. A chain in the xy plane is the same

#### diff-interacting-4. current.gs_current, fermi_current and weighted_current crash on a sparse Hamiltonian, so on every supercell of h.get_supercell (neighbor of input-kinds-8)

`current.py`, crash.

Case: h=geometry.chain().get_supercell(2).get_hamiltonian(has_spin=False); h.turn_sparse(); current.gs_current(h,nk=20). Also get_supercell(2) of the two-site chain with the complex second-neighbor hopping of diff-interacting-3 (no gain or loss), weighted_current(nk=10).

Measured: ValueError: object arrays are not supported. With h.get_dense() first, the supercell gives site currents that sum to -5.08e-5, twice the -2.54e-5 of the unit cell, as the lattice vector doubles.

Repair: current.weighted_current and correlator.gs_correlator turn the matrix dense before the diagonalization ValueError 'object arrays are not supported' on a sparse Hamiltonian before; now the current summed over the two copies of a site in a doubled cell is twice the one of the unit cell

#### tests, after the review

second pass: tests of nonhermitian, hopping, algebra, strain, documentation, embedding (169), topology (100), 40 spin-orbit and Kekule files of bandstructure, conductivity, operators, spectrum, dos (93), scf and chi backend (42) pass; the rest of chi, transport, superconductivity and the examples were not run 

### Group: Spin waves and entanglement in every dimension

#### spinwaves3d-2

spinwaves.py: hp_heisenberg and szsz work in any dimension through one helper magnon_terms. Wrong number repaired on the way: the anisotropic exchange k= of hp_heisenberg read only the couplings inside the unit cell. szsz no longer overwrites sm.hamiltonian. 3D: NotImplementedError -> E(k)=S sum_d J(d)(1-cos k.d). Chain with S=2, k=0.3: gap at k=0 was 0 on the one-site cell and 0.6 on the two-site cell, now 1.2 = 2 S k on both. Cases without k= in 0D, 1D and 2D keep their numbers to roundoff (1e-15).

#### spinwaves3d-1

spinwavestk/lsw.py: one code path for dimensionality 0 to 3 (specialhopping.cells_within replaces the local copy, reduced_positions, 3-vector q and R, one derivative per periodic direction). The Chern number and the thermal Hall conductivity refuse other dimensions than 2 (ValueError and NotImplementedError). bsetk/thermalhall.py follows the renamed helper. 0D, 1D, 3D: NotImplementedError -> magnon energies. 2D matrices, derivatives, energies, Chern numbers and kappa_xy agree with the unchanged tree to 1e-15, and kappa_xy of h.get_magnon_thermal_hall for its three pair conventions to 1e-19.

#### spinwaves3d-3

entanglement.py and entanglementtk/correlation.py: cuts of a 3D Hamiltonian, normal to any lattice vector, at a pair kpar or over the nk x nk mesh of the parallel zone. kvector fills the periodic directions parallel to the cut in any dimension and refuses a kpar of the wrong length. 3D: NotImplementedError -> entropy per parallel unit cell; the spectrum returns ks (nk*nk,2) and xis (nk*nk,nA). 1D and 2D are bit for bit the same (28 arrays, normal and BdG). A finite system with a nonzero kpar now raises ValueError, as the docstring said; it was ignored.

After the review: src/pyqula/entanglementtk/region.py: fractional_coordinate sends a folded coordinate within 1e-6 of 1 back to 0, and site_indices takes frac < f-1e-6, so a rounding error no longer decides whether a site on an edge of the region belongs to it. Test: test_a_site_on_the_edge_of_the_region_against_the_bands in tests/entanglement/test_entanglement_basic.py (2 cases, both fail on the unchanged tree). honeycomb_lattice_C6, first neighbors, onsite 0.37, nsuper=7, kpar=0.13, default region: 21 sites and S=1.91833 (direction=0), 1.91701 (direction=1) before, 22 sites and S=1.79026 for both now. Of 1488 cuts of the built-in lattices 50 lost one or two sites (honeycomb_lattice_C6, tetrahedral, triangular, tripartite, pentapartite). 81 other cuts in 1D and 2D (chain, honeycomb, kagome, square, lieb) are identical bit for bit.

After the review: src/pyqula/entanglementtk/region.py, site_indices: the default half of a finite system orders the sites by x, then y, then z, each rounded to 1e-6, so a column of sites at the same x in the middle of the flake is always split in the same way. The rule is in the docstring of entanglement_entropy. Test: test_the_half_of_a_flake_with_a_column_of_sites_in_the_middle in tests/entanglement/test_entanglement_basic.py (fails on the unchanged tree). 5x5 square flake, onsite 0.37, positions with a noise of 1e-12: S between 2.5369 and 2.6402 before, 2.5368554468597 always now. Rotated honeycomb island of 54 sites: 2.8158 to 3.0907 before, 2.8158014723576 now. Flakes with no column at the middle (honeycomb island of 42 sites, triangular of 142, chain of 12) are identical bit for bit.

### Group: Transport and the Keldysh dI/dV

#### transport-1

the options of didv are checked in one place for the normal and the Nambu route; opl/opr were dropped silently on the Nambu and Keldysh routes and raise now; the probe keywords (lead, i, T) are split from those of didv in h.didv, h.didv_curve and the Embedding ones; LocalProbe takes no unknown keyword chain N-S didv(energy=0.05,tempp=0.1) and didv(opl='up') gave the total conductance, now TypeError and NotImplementedError

#### transport-2,3

landauer of a 2D junction (k average shared with didv in transporttk/kaverage.py, nk and imode), landauer with no central region (from the S-matrix), and the transmission between channels: left_channel/right_channel of landauer, opl/opr of didv (smatrix.projected_transmission, projector as matrix, Operator or operator name, refused unless it commutes with the matrices of the lead) AttributeError / ValueError / NotImplementedError -> values that agree with a hand-written transmission to 1e-6 (2D nk=31 to 1e-5)

#### transport-4

keldysh_didv checks its default voltage step with one more pair of currents at half of it, and where the two differ by more than 1e-2 takes the derivative with delta/10 (at least dv/100) and a tolerance of the current smaller by the same factor; the same at finite temperature, whose clamp of the step moved into keldysh_didv s-wave chains Delta=0.1, coupling 0.5, V=Delta/2: delta=1e-3 0.79799 -> 0.57643 (converged 0.5733), delta=1e-4 0.27075 -> -0.45480 (converged -0.4550); V=Delta, delta=1e-4: 2.97741 -> 2.82323. Values whose step was converged are bit for bit the same. Cost 1.5 to 2.1 times, 2.7 to 3.1 where the step is refined

After the review: The quasienergy integral of keldysh dc_current had a fixed absolute tolerance 1.49e-8, larger than the current of a weak link. It is now 1e-12*|voltage| (keldyshtk.current._quadrature_epsabs), for adaptive and adaptive_scipy, and the noise term of the step check of keldysh_didv follows it. The refined step is never wider than half the step it refines. New test tests/keldysh/test_weak_link_tunnelling.py against second-order tunnelling. didv at V=2 Delta, coupling 1e-3: 1.618e-4 -> 2.045e-4 (converged 2.044e-4); Delta=1e-4, coupling 0.05, V=2 Delta: 0.3584 -> 0.4377 (converged 0.4375); dc_current coupling 1e-4, V=0.3: 2.1985e-8 -> 2.1455e-8 (coupling 1e-2 scaled: 2.1453e-8). Currents above about 1.5e-5 at the default tol bit for bit.

#### transport-5

get_dc_current, get_iv_curve and didv(method='keldysh') take normal leads: the junction (with or without a central region) or the LocalProbe is written in the Nambu basis inside (keldyshtk.current._nambu_junction), and a spinless junction, solved on two spins, is counted once. An embedded normal sample stays refused, since its Green's function is a closure NotImplementedError -> the Landauer current of the junction shifted by the voltage, to 2e-3, spinful with Rashba and a tilted exchange and spinless with a complex hopping

#### transport-6 and diff-single-2. didv(temp=...) of a metallic 2D junction does not end in minutes, since the thermal integral asks for a relative error of 1e-4 from an integrand that the transverse k average gives to 1e-2

`transporttk/thermaldidv.py`, opt.

Case: h = geometry.square_lattice().get_hamiltonian(has_spin=False); ht = heterostructures.build(h,h.copy()); ht.didv(energy=0.3,delta=1e-6,temp=0.02)

Measured: No result after 120 s, with 28662 one-dimensional slices over 59 energies. Relaxing only the outer tolerance to 1e-2 gives no result after 45 s (17296 slices). imode='grid' with nk=20 or 40 gives no result after 30 s. The code before the commit did not end in 60 s either, so the slowness is older than the commit. At T=0 the same junction takes 567 slices and 2.5 s. Times are from a shared machine, the slice counts are the reliable measure.

Repair: the thermal dI/dV takes the scattering matrices of a round of panels at once (smatrix.get_smatrix_batch, didv.didv_batch); only the energies that a lead does not resolve go through the scalar route (new strict=False of the batched decimation, greentk/rg.py). The thermal dI/dV of a 2D junction integrates over k outside and over the energy inside square ribbon W=4 N-S coupling 0.3 temp=0.01: 4.71 to 2.73 s (first call), with Rashba and exchange 16.4 to 8.9 s, S-3 cells-N 10.9 to 7.8 s; with a warm cache of the leads the two take the same time. Values within 6e-6 relative, inside epsrel=1e-4 (not bit for bit). 2D square lattice E=0.3 temp=0.02: no result in 120 s -> 0.82371 in 24 s, exact 0.823709

#### transport-docs

guide transport.md: new subsection on the transmission between chosen channels; the figure transport_finitev and its paragraph recomputed with the converged step (peaks at 0.232, 0.206, 0.183 and 0.168 Delta). The test of the old refusal of normal leads in test_floquet_hamiltonian_assembly.py is replaced by test_normal_junction_without_nambu.py 

#### transport-4-guide, after the review

guide transport.md, STM tip section: the three quoted numbers that move with the checked step. The PNG of transport_stmtip is not redrawn (over the 200 s cap) peak at 2 Delta 2.14 -> 2.23, at Delta 0.83 -> 0.93, kappa at 2 Delta 0.31 -> 0.26; seven other voltages identical

### Group: The readouts of a mean-field state

#### meanfield-1

A loop at a given fermi= with integration triangle or qtci stores the charge its simplices count in h.simplex_filling, and get_filling, get_density_matrix, get_vev and get_magnetization recognize the state by it and take the same simplices. The Nambu loop needed no repair: its triangle density matrix is the step sum by construction and the readouts agree to 6e-16. square U=4 fermi=-1 T=1e-3: triangle nk=10 loop 0.200258, readout 0.2100 -> 0.200258; qtci nk=16 loop 0.203058, readout 0.222656 -> 0.203058

#### diff-interacting-6. h.get_total_energy() after a mean field with integration='triangle' sums the points of the mesh and not the simplices of the loop, although get_filling and the density matrix of the same state take the simplex weights (neighbor of mean-field-3)

`spectrum.py`, silent misuse.

Case: h=geometry.square_lattice().get_hamiltonian().get_mean_field_hamiltonian(U=1.,filling=0.3,nk=nk,T=1e-7,integration='triangle',mf=np.zeros((2,2),dtype=complex)); h.get_total_energy(nk=nk)

Measured: nk=10: get_total_energy -0.810890, simplex -0.821442, nk=400 -0.823004. nk=24: -0.805158, -0.805585, -0.805528. So the point sum is off by 1.2e-2 where the simplex sum is off by 1.6e-3. The error goes away with nk, it is an inconsistency at the mesh of the loop.

Repair: get_total_energy on the mesh of a triangle or qtci loop integrates the band energy over the same simplices (simplex_energy). square U=1 filling 0.3 nk=10: -0.810890 -> -0.821442, reference at nk=300 -0.823004; nk=24: -0.805158 -> -0.805585, reference -0.805531

After the review: simplex_energy takes fermi (mu in band_energy, band_energy_qtci, band_energy_from_energies), and the docstring and the guide give kp=h.geometry.get_kmesh(nk=nk) for a comparison with a supercell or a Nambu state triangle loop nk=12: E(fermi=1e-6)-E from -4.86e-3 to -8.8e-9; E(cell)-E(Nambu) and E(cell)-E(supercell)/n with kp: 0 to 4e-16

#### diff-interacting-5. h.get_filling() and h.get_density_matrix() without nk take the mesh of the loop after integration='triangle' but nk=10 after the 'ed' loop, so the same call holds the filling in one case and not in the other (neighbor of mean-field-3)

`spectrum.py`, minor.

Case: h=geometry.cubic_lattice().get_hamiltonian().get_mean_field_hamiltonian(U=1.,filling=0.3,nk=6,integration=I,mf=np.zeros((2,2),dtype=complex)); h.get_filling(); h.get_density_matrix()

Measured: I='triangle': 0.3000 from both. I='ed': 0.3352 from both, while h.get_filling(nk=6) gives 0.3000. The docstring says the count holds on the mesh of the loop, so this is a default that does not inherit and not an error of the count.

Repair: Readouts called without nk take the mesh of the loop or of set_filling (readout_nk): get_filling, get_density_matrix, get_total_energy, get_vev, get_magnetization. Without one the defaults 10 and 30 stay. cubic ed loop nk=6 filling 0.3: get_filling() 0.3352 -> 0.3000, equal to get_filling(nk=6)

After the review: get_vev, get_single_vev, get_several_vev and get_magnetization inherit only the mesh of a mean-field loop and keep 30 after set_filling; get_filling and get_density_matrix keep the mesh of set_filling (readout_nk with charge=False, full_dm with default_nk) square lattice, exchange 0.3, set_filling at nk=10, moment over the one at nk=300 for f=0.13..0.42: 1.35,0.30,1.54,0.42,0.83 to 0.98,0.89,0.88,1.00,0.92, the numbers of base

After the review: a readout that has no simplex weights for a state made from a triangle or qtci loop (supercell, Nambu state, changed Hamiltonian, k-dependent operator) sums at least the default mesh; h.simplex_filling is written by every such normal-state loop, kept by turn_nambu and cleared by set_filling and the other loops triangle loop nk=12, filling 0.3: get_filling of the supercells (2,1),(1,3),(2,2) 0.3264 to 0.3000,0.3083,0.2975; get_vev(unfold) error for nk=6,8,12 0.0999,0.1117,0.0522 to the ones of nk=30

After the review: nk bullets of reference-hamiltonian.md name set_filling, and get_vev says 30 after it text

#### meanfield-4

The averaged pairing readouts (orderparameter singlet and triplet, get_dvector_non_unitarity, get_average_dvector, extract absolute_delta and absolute_spatial_delta) are sums over the hoppings instead of a k-mesh. nk stays accepted and has no effect, except in get_average_dvector(non_unitarity=True), which is of fourth order in d and keeps the mesh. 81-site triangular cell, nk=10, old and new alternately in one script: q 0.487 -> 0.0080 s (ratio 61), singlet 1.54 -> 0.021 s (ratio 74); numbers equal to 2e-15

#### meanfield-3 (load_mf)

load_mf=True is taken by the jax engines of Vinteraction and VJinteraction: MF.pkl is the initial guess when no mf is given and its shape fits, else the usual guess. TypeError and NotImplementedError -> a loop that starts from the file

#### meanfield-5

kondotk.rotor.rotor_states diagonalizes the rotors of all moments with the same basis size together; hold_constraint, free_placement, the fields and the energy of the Anderson lattice use it, and rotor_state is its one-element case. 20-site chain, electrons=39, old and new alternately in one script: 2.74 -> 1.05 s (ratio 2.6), same quasiparticle weights; free energy, L, X, chi equal to 5e-16 on 60 random rotors

#### meanfield-2

broyden_mixing stops on the L2 norm of F(x)-x, and scf.residual held the largest entry, so the message compared two norms. scf.residual is now in the norm the solver holds to tol, in the numpy and jax engines; the stopping criterion is unchanged. The example is a slow loop: seed 0 needs 1033 iterations against maxiter=1000 and goes to a state at E=-5.7548. Seed 4 gives the 120 degree spiral at E=-5.8123 in 441, so the example uses it. message: error 6.36e-06 above tol=1.0e-05 -> error 5.57e-05 above tol=1.0e-05; the example raised -> runs

#### note on a changed test

The non-vacuity bound of tests/scf/test_vr_per_pair.py on the moment goes from 0.05 to 0.04: get_vev('sz') without nk now reads the mesh of the loop, nk=40, where the moment is 0.05 to roundoff, instead of nk=30. bound 0.05 -> 0.04

### Group: Spin spirals and smaller cases

#### extras-1

groundstate.anomalous_hopping and groundstate.hopping pass their cutoff to the extractors of extract.py (hopping_spinful, hopping_spinful_difference, hopping_spinless), which keep a bond of at least cutoff; the strength is written with 2 significant digits below 1e-3, where 4 decimals rounded it a d-wave pairing of 2.5e-4 wrote an empty file, now its 12 bonds; the files of bonds stronger than 1e-3 are the same to the byte

#### extras-2

new guard check.require_index(i,n,what,name), used by chitk/static.site_correlator (sites) and by the siblings chi.chargechi and chi.chargechi_row (orbitals), whose numba kernel read the memory after its arrays chain of 6 sites, orbital 6: chargechi gave -0.13 one time, nan or 1e68 another, the static correlator 0 or a broadcast error with spin; now a ValueError. Numbers for an index in range unchanged

#### extras-10

new geometrytk/images.image_shifts(v,S), the images of a separation that can be the shortest on a torus, with the range taken from the dual vectors; used by conductivitytk/excitonicoptics._bond_vectors (was -2..2) and bsetk/thermalhall.PairCells (was -2..1) honeycomb nk=[2,24]: 38 of 192 bond vectors and 56 of 192 pair cells wrong, now none against a search over 40 cells. Excitonic SHG of the honeycomb written with (a1,a2+3a1), nk=[3,6]: differed by 0.51 from the (a1,a2) one (0.34), now by 5e-15. Square and [6,8] meshes: same pair cells exactly, bond vectors to roundoff

#### extras-6

h.get_1dh drops h.V and h.Vchannels (htk.supercell.drop_interaction): the interaction couples different transverse momenta, so no slice of it is exact. The mesh of the loop h.nk becomes its entry along the chain, and h.filling is dropped. Siblings bulk2ribbon, bulk2film, films.py, ribbon.py and set_finite_system already cut or fold the interaction excitons and magnons of the chain of a honeycomb mean field with V1 ran with the parent key (1,0,0) read as the chain direction (0.766 for the lowest exciton), now a ValueError. get_magnetization of the chain of a loop at nk=[3,8] summed 3 points instead of 8: the average over the chains missed the bulk by 0.02, now <1e-10. A loop with one number as nk keeps the numbers of the chain

#### extras-9

topology.berry_mode(mode) checks and spells mode= for the five routines that take it (get_berry_curvature_path, precise_chern, mesh_chern, chern_qtci, get_berry_curvature_master); four copies of the error removed. mesh_chern had none h.get_chern(mode='qtci') raised TypeError None+None after writing BERRY_CURVATURE.OUT, now a ValueError with 'Wilson' and 'Green'. Chern numbers and Berry curvature of both modes identical

#### extras-3

the angle of h.global_spin_rotation is in units of pi, clockwise seen from the tip of vector, written in its docstring and in the guide. generate_spin_spiral takes qspiral in reduced coordinates (2 pi q.R between cells), and checking it found four wrong numbers, all repaired: (a) rotate_spin.spiralhopping turned the spins of the sites inside a cell in the opposite sense to the cells; (b) fractional=False turned by pi q.R; (c) magneticexchange.NN_exchange(mode='spiral') took q=1, the ferromagnet itself; (d) response.energy_qvector_generator and magnetic_response_map gave the energy at 2q (a) bands of a q=1/3 spiral on a two-site chain missed those of the 3-cell supercell by 0.30, now <1e-10; (b) with fractional=False too; (c) the exchange of the ionic chain was exactly 0, now -0.0282 as in mode='supercell'; (d) energy at q=1/3 off by 0.02, now <1e-6. One site per cell with fractional=True keeps its numbers, and global_spin_rotation is unchanged

#### extras-7

examples/1d/effective_mass: colorbar 'Inverse mass d^2E/dk^2' and a comment on its sign; examples/1d/spin_stiffness said units of pi for an angle in units of 2 pi texts only

#### extras-5

supercell.complete_cell gives a 1d geometry the two normals of its lattice vector (geometrytk.fractional.transverse_vectors) and a 2d one the normal of the layer, in place of y and z always. A layer out of the xy plane now gets the error that names the reason, since the fractional coordinates of 2d refuse it by decision geometry.bichain().rotate(90).get_supercell([[2]]) raised that the matrix is singular, now the bands of the tripled cell fold to 1e-10 along x, y, z and a generic direction. Positions and lattice vectors identical bit for bit for the chain, a zigzag ribbon, honeycomb, kagome, bilayer graphene and diamond; a chain tilted in the xy plane keeps its lattice, and its off-axis sites can be written one lattice vector away

#### extras-4

removed htk/hamiltonianmodify.py (remove_hopping, its only function), chitk/pmrkky.rkky0d and write_rkky, the 1d, 2d and 3d branches of neighbor.generate_parametric_hopping (every periodic geometry with a function is multicell; it now refuses a periodic Hamiltonian with ValueError) and its commented-out twin. pmrkky.rkky_atom and rkky_atom_v1 stay, with their test of the static susceptibility no number changes

#### extras-8

entries h.set_finite_system(), h.get_1dh() and h.global_spin_rotation() in the reference page, and qspiral of h.generate_spin_spiral() with its unit documentation only

### Group: Quasiparticle interference

#### qpi-1

get_qpi(mode='pm'): the k-mesh of fermi_surface_generator(full_bz=True) is periodic, without the endpoint, and the autocorrelation is an FFT on that same mesh (poor_man_qpi_* and selfconvolve_jit are gone) against a hand-written sum_k A(k)A(k+q) (square lattice, Rashba, tilted exchange, nk=6 and [6,5], nsuper 1 and 2, operator sz): relative error 1.5 to 9 before, 5e-15 now; q -> -q broken by up to 98 percent before, 1e-16 now. The scale changes: the sum runs over the nk mesh and not over the (nk*nsuper) mesh, so the map is about nsuper**2 smaller (4 at the default). DOS.OUT of pm no longer counts the zone edge twice (up to 22 percent at nk=10 in the square lattice)

#### qpi-2

get_qpi(mode='response'): the map on the mesh i/n is read back on that mesh, and epsilonk_2d_jit wraps the second direction with ny (it used nx, wrong for nk=[n1,n2]) against the hand-written double sum: relative error 0.42 before (nk=6), 5e-15 now, 2e-15 for nk=[6,5]. Square lattice with nk*nsuper even: the array and DOS.OUT are bit for bit the old ones (3544.8171918487706), since the stretch and the half step of the momenta cancelled in the index, and only the momenta move by half a mesh step. Oblique lattices and odd nk*nsuper change

#### qpi-3

interpolation.periodic_grid2mesh is a periodic linear interpolation from the regular mesh, exact at a mesh point and its images; interpolator2d(mode='periodic'), without a caller, is gone triangular lattice at Cartesian momenta, pm, largest error over the peak against the exact A(k+q): nk=40 0.019 and nk=80 0.004 with the linear one, 0.072 and 0.073 with the nearest mesh point; the mirror of the lattice holds to 3e-15

#### qpi-4

pm and response take the momenta of tmatrix and born, tmatrix_qmesh, multiples of 1/nk centered at Gamma; same number of points and same shapes with nk*nsuper even the momenta were half way between mesh points and q=0 was not one of them; now q=0 is in the list and every q is on the mesh with reciprocal=False or orthogonal lattice vectors

After the review: get_qpi docstring and guide/qpi.md: the Cartesian momenta are the k-mesh when a1 is along x and a2 along y, not for any orthogonal vectors. Text only. Square lattice in the cell a1=(1,1,0), a2=(-1,1,0), nk=8, nsuper=2: 1 of 256 Cartesian momenta is on the k-mesh. The pm map there is off the exact sum by up to 12 percent of its maximum with reciprocal=True, and 5e-16 with reciprocal=False.

#### qpi-docs, after the review

guide/qpi.md: the unfolding example takes the arrays and passes write=False, so the quoted times hold; the write bullet says that writing the files takes longer than the calculation with many energies. Same maps bit for bit. With files 9.1 and 10.3 s at nk=60 and 51 s at nk=140; with write=False 1.1 and 1.4 s, and 8.5 and 8.2 s.

### Group: Densities of states and the eigensolver

#### spectral-4

krylov.py: when the shift of the factorization sits on a level (within 1e-10 of |m|), the states of the level are found first by a few block solves of the random vectors (_level_on_shift), and ARPACK and the block solver then look for the rest outside the level (_outside_level). The rounding of the solve, 1e-4 of the level in every other vector, no longer enters. honeycomb 12x12 spinful at Gamma, sigma=1.0 (66 copies), k=60: solver='block' did not end in 200 s, now 0.16 s, levels to 1e-14, residual 2.5e-15. Default solver k=90 there: residual 2.7e-5 to 3.6e-5 and levels off 3e-10, now 4e-15 and 1.5e-14; triangular 6x6 k=34: 1.6e-4 and 3.4e-9, now 7e-15 and 4e-15. 1620 calls on random matrices with levels of 30 to 2 copies, three shifts, k 4 to 70, both solvers: 0 raises, 0 wrong, worst residual 1.3e-9. Shifts on no level: same code path, same numbers. Shift on a level with k below its copies: levels the same to 1e-14, another basis of the cut level.

After the review: krylov.py: _level_on_shift returns energies and states of one Rayleigh-Ritz, made in all the states found so far, so the copies of a split level are separated. When the level alone holds the k states wanted, ARPACK runs without it, as before the change of spectral-4, and the block solver gets k copies tied to 1e-13 of |m| or the whole level. The early return of solve() that paired wrongly is gone. level of 8 to 40 copies split by 1e-12 to 1e-6, k inside it, ARPACK: energies off by up to 6.8e-7, now at most 7e-15 (6e-12 at split 1e-11). Lieb 16x16 with onsite noise 1e-7, sigma=3e-8: 1.3e-9, now 1.6e-16, the numbers of the base. Random scan (rv_kry.py): base 56 of 357 bad, reviewed tree 13 of 662, now 0 of 800, worst residual 1.3e-9. Cost against base on Lieb n=768, k=10, noise 1e-7: 7.6 times, now 1.4 to 1.6.

#### spectral-5

krylov.partial_eigh chooses by dimension when no solver is named: every state from the dense diagonalization up to n=160+10k (dense_dimension, at most 1300), ARPACK above. default_solver is None, set_default_solver() resets it. gap.dense_dimension reads the same rule (200 for its 4 states). measured crossover n=200, 260, 460, 800, 1200 for k=4, 10, 30, 60, 100. n=64 k=10: 27 ms to 2.7 ms; n=196 k=30: 130 to 24 ms; n=576 k=100: 1.6 to 0.25 s. Levels agree to roundoff; the vectors of a level that k cuts are another basis of it.

#### spectral-2

get_ldos and ldosmap refuse a keyword that the chosen mode does not know (TypeError naming the accepted ones): modes arpack, green, KPM, the simplex integrations, projection TB, TBRS and atomic. The interpolation keywords of TBRS are taken out by name. waves.get_waves_* and atomicmultildos.profile_generator take no **kwargs any more. ldosmap diagonalizes a non-Hermitian Hamiltonian as get_ldos does instead of as a Hermitian one. h.get_ldos(e=0.6,detla=0.1) returned the map at the default delta=0.001, now TypeError. Every accepted keyword gives the same numbers.

#### spectral-3

operator= with projection='atomic' in get_ldos, get_multildos and get_density: Re Psi*(r)(A Psi)(r) on the grid, each state normalized by its |Psi(r)|^2. get_multildos raised NotImplementedError, and get_ldos(projection='atomic',operator=...) silently returned the charge map; now the sy map agrees with a hand-written sum to 1e-3 of its maximum (the cut of the orbital tails). Without an operator the numbers are the same.

#### combinations-3. h.get_ldos(mode="green") refuses every 1D Hamiltonian although h.get_gf gives the Green's function there

`ldos.py`, hole.

Case: h=geometry.bichain().get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(0.4); h.get_ldos(e=0.6,delta=0.1,mode='green')

Measured: ValueError: the Green's function LDOS is only implemented for 2d Hamiltonians. The same for a sparse and a Nambu bichain and for the mean field of a Kondo chain. -Im diag h.get_gf(energy=0.6,delta=0.1)/pi of the same Hamiltonian gives 0.34087, 0.07540, and h.get_dos(mode='Green') works in 1D.

Repair: get_ldos(mode='green') in 1D (the decimation, or the k-mesh with nk) and in 0D (get_gf). 3D stays refused and points to integration='triangle'. ValueError before; Rashba bichain with a tilted exchange, charge and sz maps equal to a numpy resolvent sum to 1e-4 (adaptive) and 1e-10 (nk).

#### combinations-4. h.get_dos(mode="adaptive") refuses a sparse Hamiltonian, so it refuses every supercell, which get_supercell returns sparse

`dostk/adaptivedos.py`, hole.

Case: h=geometry.honeycomb_lattice().get_hamiltonian(has_spin=False).get_supercell(2); h.get_dos(energies=[0.5],delta=0.2,mode='adaptive')

Measured: ValueError: the adaptive DOS is only implemented for dense Hamiltonians; call h.get_dense() first. h.is_sparse is True for the output of get_supercell without any request of the user. mode='Green' accepts the same Hamiltonian and gives 0.23771 per primitive cell.

Repair: get_dos(mode='adaptive') takes a sparse Hamiltonian, turned dense (algebra.todense refuses above maxsize). ValueError before; sz DOS of a sparse 3-cell chain with Rashba and a tilted exchange is 3 times the numpy sum of the primitive cell to 1e-5.

#### spectral-1

dos.dos_kpm (h.get_dos(mode='KPM')) takes any operator with a matrix: a projector keeps its route (random vectors in its subspace), any other matrix goes through the operator-weighted moments <r|A T_n(H)|r>. The test of a projector is relative to the size of the matrix, so a small operator (1e-5 sz) is no longer taken as a projector. The KPM kdos already takes any matrix. operator='sy' raised NotImplementedError; now within 5% of the maximum of sum_n <n|A|n> times the Gaussian of the Jackson width, for sy and for a random complex Hermitian matrix. Projectors and no operator: same random stream, same numbers.

#### spectral-6

get_dc_conductivity(mode='singleshot',T=...) at finite temperature: the average of the T=0 formula over -df/dE, by the trapezoidal rule on energies shared by the Fermi levels, all from the one Chebyshev series (kpmkubo._thermal_nodes, step set by min(delta/2,pi T), relative error 1e-8). T=None stays T=0. NotImplementedError before; now equal to the eigenstate formula integrated over energy to 1e-6 of its maximum at T=0.03 and 0.3 (delta=0.2). mode='bastin' with the Lorentz kernel agrees to 5% inside the band (0.745 against 0.778 at T=0.2), the difference being the width of the kernel. T=0 and T=None: the same numbers bit for bit.

After the review: kpmkubo.py: _thermal_nodes takes the T=0 formula for T below thermal_floor=1e-5 of the half width of the deltas. honeycomb 3x3, delta=0.2: T=1e-17 gave [0.0706,0.0549] and T=1e-25 gave 1e-260, now both [0.01966,0.00764] as at T=0. T above the floor: same numbers as before.

#### spectral-4

the deflation covers a level within 1e-6 of |m| of the shift (level_width), and stops early only with k copies of the nearest level; the solver name is resolved before the eigh_prec check, so solver='Chebyshev' and set_default_solver('chebyshev') still take eigh_prec. block solver on the honeycomb 12x12 with the shift 2e-10 to 1e-4 of |m| off the 66-fold level, k=6 and 60: 0.0 to 0.6 s, residual at most 1.2e-11 (with the narrower 1e-10 width, 2e-10 off, k=6 raised after 17 s and k=60 did not end). Default solver on the 9x9: residual 9e-8 to 4e-15 at 2e-10. The scan of 1620 calls: 0 raises, 0 wrong, worst residual 1.4e-9.

#### spectral-6

the comparison with mode='bastin' (Lorentz kernel, delta=0.2, disordered honeycomb 3x3, nk=2): inside the band 0.810 against 0.855 at E=-1 and 0.332 against 0.341 at E=0.4 (T=0.2), and at T=0.001 2.06 against 2.15 and 0.0141 against 0.0139. At the band edge, E=-2.8, 0.206 against 0.283 at T=0.2 and 0.347 against 0.413 at T=0.001: the gap is there without temperature too, from the KPM width that narrows as sqrt(1-x^2) toward the edges. The eigenstate formula, to 1e-6 of its maximum, is the proof. see the first line

### Group: Wannier functions

#### wannier-1a

wanniertk/wannierize.py _build_overlaps: the trial projections A(k) used the position-regauged eigenvectors, so each one carried exp(i 2 pi k.tau), which jumps at the zone boundary. They now use the bare eigenvectors, the overlap with an orbital of the home cell. honeycomb valence band (onsite +-0.8, nk=8) with the origin moved by (a1+a2)/2: spread 2.5017 and centre (-0.25,0.144) -> 0.30885 and centre on the site (0.5,0.577), as without the shift. Diamond valence band, nk=[4,3,2]: spread 0.994, centre off the site -> 0.1068 on the site. Full Nambu honeycomb with the same shift: ValueError -> exact. Bands at the mesh points were always right.

#### wannier-1b

Partial band groups of a Nambu Hamiltonian: the start is electron-hole covariant with 1a and pairs of orbitals (_default_nambu_trial_vectors), and the gradient of the spread is projected on its covariant part (_particle_hole_gradient_projector, new hook project_gradient in the vendored wannierpy). Before, roundoff grew along the minimization until the check refused. ionic honeycomb superconductor (Rashba 0.3, exchange [0.1,0.05,0.3], onsite +-1, swave 0.3), bands=[2,5], nk=6: ValueError (operator varies by 0.359) -> mesh energies exact to 1.6e-14, C h_R* C^-1 = -h_R to 1e-14. Same for chain, chain(4), kagome, diamond.

After the review: _default_nambu_trial_vectors ranks the electron-hole pairs of orbitals by the spread of the starting gauge, one pair at a time, and no longer by the smallest projection area on the mesh square superconductor (Rashba 0.3, exchange [0.1,0.05,0.3], onsite 3, swave 0.3), bands=[1,2], nk=8, 10: orbitals 0,3 -> 1,2; spread 2.3545, 2.4046 -> 0.9782229, 1.0662214; largest error at 40 random k-points 3.26, 2.32 -> 0.233, 0.166 (base: ValueError). Cubic nk=4: spread 2.12 -> 0.6918, error 0.69 -> 0.253. The other 9 Nambu groups tried pick the same orbitals as before, which are also the best set in an exhaustive scan

After the review: _wannierize_one_group runs the plain minimization first and keeps it if its gauge is electron-hole covariant to 1e-3 (the check of the unchanged code). If not, it minimizes with the projected gradient from the closest covariant gauge and from the trial vectors, and keeps the smaller spread square, trial_vectors on orbitals 1,2, nk=8: spread 1.4243 -> 0.9782229 as in the unchanged code. Orbitals 0,3, nk=8, 10: 2.35, 2.40 -> 0.9782245, 1.0662362

After the review: the check that the selected bands are closed under the electron-hole conjugation runs before the minimization (_check_closed_under_particle_hole), since it does not depend on the gauge same ValueError for a group that cuts a degenerate multiplet, without running the minimizations first

#### wannier-1c

vendored disentangle.dis_windows: an outer window with no state at a k-point, between two bands, silently took the band below it. It raises now. get_wannier_hamiltonian also refuses a frozen window outside the outer one or reversed, and bands outside 0..N-1. gapped honeycomb (onsite +-1), num_wann=1, dis_win=[-0.5,0.5]: energy -3.162 at Gamma, outside the window -> ValueError. bands=[-1,0] returned a mixed selection, now ValueError.

After the review: get_wannier_hamiltonian refuses only a reversed window; the part of the frozen window inside the outer one is used spinless honeycomb, num_wann=1, nk=8, dis_win=[-4,0.5], dis_froz=[-10,-1]: ValueError -> spread 0.8093053, the same as with dis_froz_min=-4; dis_froz=[-10,-0.4], dis_win_max=-0.41: ValueError -> 1.0794996

#### wannier-1d

meshes much denser along one direction: the search of the b-vectors stopped at 36 shells. The search now goes on until the set is complete (search_shells=5000, and _find_shells of the vendored kmesh.py sorts the distances once). honeycomb nk=[24,2], [30,3], [100,2]: ValueError -> energies exact at the mesh points, and the same spread for [24,2] and [2,24]

#### wannier-1e

disentanglement of an atomic limit: Omega_I=0 gave 0/0, nan and a false warning of no convergence. Repaired in the vendored disentangle.py (_relative_change). decoupled ionic chain, num_wann=1: warning after 200 iterations -> no warning, same energies

#### wannier-2

auto_split_clusters works for a Nambu Hamiltonian (each cluster holds the bands at E and their partners at -E) and with trial_vectors= (each cluster takes the vectors with the largest weight in its bands). The three together still raise. chain(4) superconductor, onsite [1.2,-1.2,2.2,-1.3], bands=[4,11], nk=8: NotImplementedError -> clusters [7,8],[5,6,9,10],[4,11], error between mesh points 0.029 against 1.09 of the joint run, electron-hole symmetric

After the review: test_split_nambu_clusters_hold_both_partners uses bands=[2,13] and num_iter=0 for bands=[4,11] of chain(4) at nk=8 the joint run is now better (error between mesh points 1.09 -> 0.037), so the split into clusters is no longer kept there. The numbers 0.029 against 1.09 of the first report do not hold any more

#### wannier-1b-correction

correction of the line wannier-1b: the refusals that work now are chain(3), chain(4), kagome and the honeycomb with onsite +-1 or [4,0]. The pair [1,2] of the one-site chain and of the square lattice already worked. those two keep their spread to 8 digits. Two groups that worked moved because their starting orbitals changed, with mesh energies still exact: honeycomb onsite [0,-3] spread 0.665506 -> 0.665481, bichain onsite [-3,0] 0.559374 -> 0.559244, now with a warning of no convergence at num_iter=200.

#### guide, after the review

wannierization.md: the pairs with the same centre and spread are said of the example only; dis_froz: only the part inside the outer window counts the square superconductor has functions that are not such pairs

### Group: Junctions and chains with long-range hoppings

#### longrange-2

htk/kchain.py: one function chain_hoppings gives the matrices of the chain of h at a transverse momentum, for any range, dimension and both directions; kchain, kchain_NN, kchain_NNN, kchain_LR and h.get_1dh read it. get_1dh returns the multicell chain when it has longer hoppings or a non-reciprocal one. The check that a backward hopping is the dagger of the forward one holds now for every range and in 3D (it was only made for first-neighbor cells in 1D and 2D), also in greentk/selfenergy.bloch_selfenergy in 1D get_1dh of a 2D non-reciprocal Hamiltonian was refused already (ValueError, no wrong number), and so was a 3D non-Hermitian one -> the matrix of the 2D H(k) to 1e-12. WRONG NUMBER found: get_gf of a non-reciprocal chain with t2 (1D), square lattice (2D) and green_kchain in 3D kept the forward hopping only: 0.231-0.341i where the k-sum is 0.287-0.408i (E=0.3, delta=0.5) -> ValueError. kchain, green_kchain, get_gf of the Hermitian cases are bit for bit the same

#### longrange-1

transporttk/layers.py: heterostructures.build writes the leads in their principal layer, get_supercell(R) in 1D and (1,R) in 2D, R the longest range along the junction; any transverse range is a phase sum at k. A central Hamiltonian that is not a multiple of the layer, or longer ranged than the leads, is refused naming get_supercell. A 1D lead on a 2D one takes a 2D lead of any range. The long-range lead of a LocalProbe, of get_central_heterostructure and the 1D lead on a 2D one are refused clearly, since the contact with one site is not defined ValueError of turn_no_multicell -> 2 and 1 channels at E=-0.9 and 2.0 for hoppings 1, 0.6; transmission through four impurities with complex t2 equal to wave matching to 1e-6 in 1D and 2D (landauer and didv)

After the review: principal_layers refuses a central region only if its a1 is m>=2 cells of the lead along a1 (repeats_across, 5% strain) honeycomb cell between triangular leads: ValueError -> 0.5985746473827327; (1,2) cell strained by 2%: ValueError -> 0.9996344967217844

#### longrange-3

the 1D lead on a 2D one is a class, transporttk.builder.SiteJunction, instead of functions set on the object. landauer has one cell of the 1D lead as central region and didv has two, and these cells are the same clean lead, so both are the same junction; set_coupling(c) scales the one hopping between the two leads in both. As the pairing of the 2D lead can be removed now, get_kappa of this junction works, and the refusal of kappa for a selfenergy function is gone as dead code set_coupling(0.3), E=0.7, onsites 0.4 and -0.5: landauer 0.8308 (it ignored the coupling), didv 0.8058 (two links sqrt(c) with a site in between) -> 0.13917 and 0.13919, by hand 0.13919. At coupling 1 landauer and didv are bit for bit the same

After the review: _junction_methods and the refusal of the normal branch restored in transporttk/kappa.py get_selfenergy set on an N-S chain: kappa 1.0000006 -> NotImplementedError

After the review: kappa.zero_broadening reduces the broadening of the superconducting 2D lead of a SiteJunction (with_lead_delta) ten times at a time until the conductance changes by less than 1%, energy by energy; it raises if that never happens; an explicit delta is kept; the couplings share the Green's function of the 2D lead get_kappa(energy=0.05) at the defaults 1.2524 -> 1.99989; T=1e-3 1.9997; energy=0.6 0.99998; delta=1e-4 given explicitly 1.2524 as before

#### longrange-1b

a central Hamiltonian repeated across the junction (get_supercell(2) of a 2D lead) is refused, since its cells across the junction were taken as layers along it; check_dagger_pairs compares the largest element with 1e-5 of the largest hopping, so the last digit of a file does not trip it a number of another junction -> ValueError naming get_supercell((1,n))

#### longrange-end

all items finished; not checked: greentk/supercell.chain_blocks on a non-reciprocal Hamiltonian 

#### longrange-2b/review-1, after the review

check_dagger_pairs reads only the hoppings along the chain; junctions keep a full check (nonreciprocity) in principal_layers; supercell_green calls check_dagger_pairs cubic green_kchain and square get_gf with a non-reciprocal transverse hopping: ValueError -> -0.157273-0.503417j and 0.241804-0.441622j; supercell_green of a non-reciprocal chain: 0.0176-0.4893j (k-sum 0.0363-0.6218j) -> ValueError

### Group: Sums over k, energy and time

#### meshes-1. diagram2d returns the interpolated part of the map with x and y exchanged, with the default nite=4

`phasediagram.py`, wrong number.

Case: phasediagram.diagram2d(f, x=np.linspace(0,1,12), y=np.linspace(0,1,12), nite=n, write=False) with f(a,b)=float(a>0.31), and with f(a,b)=tanh((a-0.3)/0.02)+0.2*b. Also grids with len(x) different from len(y).

Measured: Step function: max error 1.0, mean error 0.361 (nite=2) and 0.376 (nite=4). tanh: max 1.96, mean 0.57 (nite=2) and 0.62 (nite=4). nite=1 is exact. For an 8x12 grid with nite=2 the mean error is 0.328, and the returned map is 16x16. With nite=1 and write=True an 8x12 grid writes 64 of its 96 rows, and a 12x8 grid raises IndexError.

Repair: phasediagram.selected_interpolation refines on a mesh with x along the first index, as the coarse one, with no transposes; the refinement and the writer of diagram2d loop over the two axes separately, so len(x)!=len(y) works f=float(a>0.31) on 12x12, nite=2: max error 1.0 -> interpolation only (exact for a step plus a bilinear part); 7x10 points with nite=2: shape (14,14) and error 2.2 -> (14,20) and 0.011. nite=1 bit for bit

#### meshes-2. ldosr_generator sums the states of all the k-points and never divides by their number

`ldostk/ldosr.py`, wrong number.

Case: Spinless chain, supercell of 24, and spinless honeycomb lattice, 4x4 supercell. ldos.ldosr_generator(h, nn=6, delta=0.05, nk=nk, es=es), integrated over the energy, and with nn=1, nk=8 at e=0.3.

Measured: Energy integral for nk=1, 4, 8: 0.997, 3.989, 7.978 (chain) and 0.997, 15.96, 63.8 (honeycomb). At e=0.3: 1.2712 (chain) and 4.5152 (honeycomb).

Repair: ldosr_generator divides by the number of k-points of the mesh, counted from the states it got, so that k= and numw= work too honeycomb 3x2 supercell with Rashba, exchange, nn=1, nk=6: 7.7568 -> 0.215468, get_ldos 0.215468 (1e-8 on every site). 0D bit for bit. No caller divides: only examples/1d/ldosr (periodic, its map is now 20 times smaller) and examples/0d/ldosr use it

#### meshes-3. The Keldysh potential is zero on first-neighbor bonds whose length is rounded to 0.9999999999999999

`scftk/potentials.py`, wrong number.

Case: V = meanfield.keldysh(v0=1, alpha=1, rcut=10) on the first-neighbor bonds of the honeycomb, triangular, kagome and square lattices. Mean field of the spinless honeycomb lattice with Vr=5*V, filling=0.5, nk=8, mf='CDW'.

Measured: Honeycomb: 4 of 6 first-neighbor bonds give 0 and 2 give 0.735802. Triangular: all give 0. Kagome: mixed. Square: right. The first-neighbor coupling per site is 0.7358 (honeycomb) and 0 (triangular). The mean field has a gap of 1.4029 and densities 0.5/0.5.

Repair: meanfield.keldysh evaluates the closed form at every distance, zero only at r=0 (onsite) and beyond rcut plus 1e-6, instead of a linear table from exactly 1 to exactly rcut V(0.9999999999999999), alpha=1.3: 0 -> 0.68203; V at rcut+2e-15: 0 -> 0.40436. Exactly r=1 and r=2 the same numbers; between the nodes of the table the interpolation error goes away (2.4e-6 at sqrt(3)); a bond shorter than 1 had V=0 and has now the potential (r=0.5: 0 -> 1.0460)

#### meshes-4. evolve_local_state in its default mode='chi' cuts transitions, and its value depends on the longest time asked

`timeevolution.py`, wrong number.

Case: timeevolution.evolve_local_state(h, i=0, ts=ts, write=False) for an open spinless chain of 6 sites (0D), and for a dimer with ts=np.linspace(0,20,21).

Measured: 6 sites, normalized profile at t=0 with max(ts)=400: 0.391 0.232 0.075 0.148 0.071 0.083. The value at site 0 and t=3 is 0.638, 11.07 and 115.6 for max(ts)=3, 30 and 300. Dimer: |chi_00(t)| goes 11.0, 10.5, 9.2, down to 0.87. For max(ts)<0.5, as in the default ts=[0] of evolve_chi, it divides by zero.

Repair: timeevolution.evolve_chi is the exact sum over the electron-hole pairs, with no mesh of frequencies and no broadening; evolve_local_state refuses an unknown mode with the list (it raised UnboundLocalError) and does not print one number per time 6-site ring with flux: difference to the product of the exact propagators 18 (its scale depended on max(ts)) or nan -> 1.6e-15. mode='green' bit for bit. The absolute value changes in every case: it is now <n_j(t) n_i>_c itself

#### meshes-5. chi.pmchi is proportional to the number of energies asked and changes with their window

`chitk/pmchi.py`, wrong number.

Case: Spinless chain, chi.pmchi(h, energies=np.linspace(-1,1,n), delta=0.05, nk=400) for n=41, 81, 161, and with the windows [-3,3] and [-6,6].

Measured: chi(0.5) = -2.91+1.78i, -6.01+3.75i, -12.35+7.72i for n=41, 81, 161. Im chi at w=0.5 and 1.0 is 0.698, 1.503 for linspace(-3,3,121), 1.358, 2.913 for linspace(-3,3,241), and 0.348, 0.746 for linspace(-6,6,241).

Repair: pmchi integrates over the whole spectrum with a step set by delta, normalizes the double integral with dE^2, and convolves the occupied and the empty density of states by FFT; the widths of the two DOS are discounted so that the total is delta chain, delta=0.1, chi(0.5): -2.90+1.81i (41 energies), -5.97+3.74i (81), -1.00+0.18i (window 6) -> -0.2425+0.0427i in all, double sum over k and k' -0.2421+0.0426i. As fast as before

After the review: pmchi takes the eigenvalues of the k-mesh (filling.eigenvalues), splits them into occupied and empty before any broadening, shares each one between two points of a grid of step delta/40 and pairs them by FFT. delta is the only broadening, a level at E=0 is half filled, a non-Hermitian Hamiltonian is refused by check.require_hermitian. The keywords are energies, delta and nk; the ones of get_dos are gone. Lieb lattice, delta=0.1, against the double sum over the pairs: relative error 0.50 with the flat band at 0.02, 0.076 at 0.12 and 0.78 at 0 before, below 5e-5 now; the other cases 0.003 to 0.0075 before, at most 1e-4 now

#### meshes-6. kdos1d_sites turns the Hamiltonian of the caller into a sparse one

`kdos.py`, silent misuse.

Case: h=geometry.chain().get_hamiltonian(); kdos.kdos1d_sites(h, sites=[0], nk=4, npol=20)

Measured: h.is_sparse is False before the call and True after it.

Repair: kdos1d_sites turns a copy sparse, as dos1d_sites does. Siblings, by a static walk over every function whose first argument is a Hamiltonian or a geometry, read by eye: no other readout that runs changes the object of the caller. The two that would, skeleton.build_island and skeleton.image2island (turn_sparse on a multicell h), always raise before they reach it, and wannier.rotate90 turns the geometry of the caller before it raises. A comparison of h before and after the get_ methods of the class (four Hamiltonians, calls that raised or ran out of 4 s included) found nothing h.is_sparse after the call: True -> False; the returned numbers are the same

#### meshes-7. The polygon islands lose the rotation symmetry of the polygon, depending on the parity of n and on rounding at the edge

`islands.py`, minor.

Case: islands.get_geometry(name='honeycomb', n=n, nedges=6), first-neighbor spinless Hamiltonian, for n=3 to 6 (the default is n=5). Also the triangular and kagome lattices with nedges=6 and 3.

Measured: Honeycomb: n=3 (42 sites) and n=5 (130 sites) have no C6 and no degenerate pair of levels, while n=4 (96 sites) and n=6 (216 sites) are symmetric. Triangular (78, 142, 219 and 322 sites) and kagome are not symmetric for any n from 3 to 6. The square lattice is right.

Repair: islands.py: get_polygon_island and get_flower_island share carve_island, which cuts the island as before and, only when the result misses the rotation that the shape and the 2d lattice share, cuts it again around the closest point where the lattice has it (rotation_centers, any lattice given with geo= too). A site on an edge within 1e-6 is outside, as the strict inequality says. A nonzero shift of the caller keeps the old center honeycomb nedges=6 with int(7n) odd: n=3 42 -> 54 sites, n=5 (default) 130 -> 150, n=7 266 -> 294, n=11 682 -> 726, all 6n^2 and C6; nedges=12 with the same n too. Triangular and kagome polygons (nedges 3, 6) of n>=2, triangular nedges=4 with n odd, nedges=20 n=5, and the flowers of the honeycomb, kagome and Lieb lattices and the triangular ones with integer r+-dr change and are symmetric. Bit for bit: honeycomb nedges=3, 4, 7, 20 at every n, honeycomb nedges=6 with int(7n) even (n=2,4,6,8,10,12,20,30,1.5,2.6,5.5), square, Lieb polygons, triangular n=1.4, the triangular flower r=14.2 of the README, all the calls of README and guide

After the review: islands.rotation_centers works with the primitive translations of the crystal, found from the sites of the given cell (primitive_translations), in the test of the rotation, in the list of the centers and in closest_image, which takes its images from geometrytk.images.image_shifts. A supercell given with geo= has the rotations of the crystal. honeycomb supercell (2,1), nedges=6, n=5: 130 sites without C6 before, 150 = 6n^2 with C6 now; triangular (2,3), nedges=6, n=5 and 4: 220 and 140 without C6, 211 and 133 with it; honeycomb_lattice_zigzag nedges=3, n=4: 150 without C3, 126 with it. 191 calls with the named lattices: 178 bit for bit as in the first repair, 13 equal to 1.4e-14 with the same sites

### Group: Gaps, localization and islands

#### meshes-8. get_gap and get_bandwidth search k in the closed box [0,1] and miss a band edge just outside it, at a small negative k

`gap.py`, wrong number.

Case: (a) Spinless honeycomb lattice, add_sublattice_imbalance(0.2), every hopping of the cell n multiplied by exp(2 pi i phi.n) with phi=(0.3485,0.6711). This only shifts k, so the spectrum is the same. h.get_gap(). (b) Same with phi=(0.3427,0.6672). (c) Haldane 0.02 plus sublattice imbalance 0.3, same shift as (a). (d) Triangular lattice, h*(-1), add_rashba(0.22), add_zeeman(0.4*(cos 5.89, sin 5.89, 0)), bottom of the bands.

Measured: (a) 0.4334, (b) 0.413, (c) 0.4333, (d) -6.463994. In 5 of 60 random cases of Rashba plus in-plane field the band bottom is off by more than 1e-6. A unimodular change of the cell also moves it, -3.462166 against -3.463884.

Repair: gap.optimize_energy (h.get_gap, h.get_bandwidth): the band edge is searched with Nelder-Mead without bounds from every local minimum of the periodic coarse grid (points with the same energies around them give one start), and robust=True adds the differential evolution over one zone centered at the best point. Two defects were there: the closed box [0,1]^d, and the differential evolution that stopped in the wrong valley. robust=False uses the same local search, no longer Powell from one point. honeycomb mass 0.2 with the momentum shifted: gap 0.43356 -> 0.4. Triangular t=-1, Rashba 0.22, field 0.4: bottom -6.463994 -> -6.471952. 80 band edges of random Rashba lattices against an independent mesh plus local search: 19 off by more than 1e-7 (up to 5e-3) -> 0, with robust=False 43 -> 0. Triangular s-wave with Rashba and field: gap 0.3891 -> 0.3564. Cases that were right keep their number to 1e-13 (Haldane-Rashba 0.67946554, Kekule 0.4, diamond 0.8, cubic and Dirac 0). Diagonalizations per edge 472 -> 586, worst case measured 4.0 times where the old number was wrong, 1.8 times (diamond) where it was right. That 4.0 is above the 3x rule of the defaults: a BdG gap with many valleys of nearly the same energy, each one followed; a two-stage search did not reduce it. Sparse search of 64 and 196 states: 1.7 and 1.5 times. The momentum-shift check also holds for a gapped chain and for diamond (0.8 to 1e-15 at six random shifts each; the old search gave up to 8e-7 more on diamond).

#### tonight-1. h.get_total_energy() after a triangle mean field with one nk per direction sums the k-points, not the simplices of the loop

`temperaturetk/occupations.py`, wrong number.

Case: h=geometry.square_lattice().get_hamiltonian(); h.add_exchange([.3,.1,.2]); h=h.get_mean_field_hamiltonian(U=1.,filling=.3,nk=nk,integration='triangle',T=1e-3,mf=np.zeros((2,2),dtype=complex)); h.get_total_energy(), for nk=12, [12,12] and [12,8]

Measured: nk=12: -0.8216078. nk=[12,12], the same mesh and the same state: -0.8264709. nk=[12,8]: -0.8284616 without nk (point sum on the mesh [12,10] of readout_nk) and -0.8338215 with nk=[12,8]. The filling and the density matrix of the same states do take the simplex weights. The base tree refuses a list nk in this loop with a TypeError, so the number appears only with the merge of the two repairs

Repair: temperaturetk/occupations.py compares meshes with one rule for one number and one per direction (_same_mesh), so simplex_energy takes over for nk=[12,8] and [12,12]. Sibling: a supercell of a qtci loop repeated differently in each direction has no quantics grid, so its readouts sum the points; get_filling crashed there. square lattice, exchange (0.3,0.1,0.2), U=1, filling 0.3, T=1e-3, all measured after the edit: nk=[12,12] -0.8264709 -> -0.8216078 (the number of nk=12); nk=[12,8] -0.8284616 without nk and -0.8338215 with it -> -0.8333405 for both, equal to simplexdm.band_energy (-0.8330684 on 300x300 points). Supercell (2,1) of the triangle loop nk=12, mesh [6,12], per cell: -0.8223602 -> -0.8217497 (-0.8220563 on 300x300 points). qtci loop nk=16, supercell (2,1), get_filling: ValueError -> 0.3000.

#### untested-5. h.get_tails() (inverse localization length) is off by a factor 2 for a spinful state not polarized along z (half) and for a state living on one sublattice (double), since the fit index counts the retained components and not the sites

`tails.py`, wrong number.

Case: (1) chain of 200 sites, 0D, onsite 4 cos(2 pi b x + 0.7) with b=(sqrt(5)-1)/2 and x the centered positions, spinless and with add_exchange [0,0,.2], [.2,0,0], [.1,.1,.1]; (2) SSH chain of 81 sites, 0D, spinless, hoppings 0.5 and 1 alternating from the left end, its zero mode

Measured: (1) mean over the states 1.5276 spinless, 1.5276 along z, 0.7619 along x, 0.7665 along [.1,.1,.1]; (2) 1.3999

Repair: tails.hamiltonian_tails (h.get_tails) fits the density summed over the components of each site, and keeps the distance of the points it retains. discard(w) gets the amplitude per site. SSH chain of 61 sites, zero mode: 1.432 -> 0.723 (ln 2 = 0.693). Aubry-Andre V=4, exchange along x: 0.665 -> 1.302, along z 1.289 -> 1.245, spinless 1.011 -> 0.975 (that chain has inversion pairs, whose second peak is now at its true distance). Disordered chain: spinless 0.354529 unchanged, tilted 0.177 -> 0.354529.

After the review: tails.py: a state that keeps one point above the cutoff (density below 1e-10 at every other distance) has an infinite inverse localization length, and a chain of fewer than 4 sites, where the fit has one point, raises a ValueError. The SSH chain without the weak hopping is added to tests/operators/test_site_localization.py SSH t1=0 on 21 sites: LinAlgError -> inf for the zero mode and 0.6931 for the dimers. Decoupled sites and strong onsite disorder: LinAlgError -> inf. 2 and 3 sites: LinAlgError (0 on the unchanged tree) -> ValueError. The SSH chains of 61 sites keep every digit

#### untested-6. h.get_ipr() and the operator "ipr" of a spinful Hamiltonian depend on the spin quantization axis, since |psi|^4 is summed over the spin components and not over the density of each site

`ipr.py`, wrong number.

Case: chain of 40 sites, 0D, onsite energies 2*numpy.random.RandomState(0).random(40), spinful, add_exchange [0,0,.2], [.2,0,0] or [.1,.1,.1]; mean over the states of h.get_ipr() and of h.get_bands(operator="ipr")

Measured: 0.12140 along z, 0.06070 along x, 0.08093 along [.1,.1,.1], the same from the method and from the operator

Repair: ipr.ipr (h.get_ipr) and the operator ipr sum the density over the spin and the electron and hole components of a site before the square; the localization of a degenerate level (operatortk.degenerate.localize) uses the same density. ipr.ipr2d, with the same sum and no caller, is deleted. disordered chain of 40 sites: along x 0.06070 -> 0.12140, along (1,1,1) 0.08093 -> 0.12140, no exchange 0.12097 -> 0.12140, with s-wave 0.3 0.07565 -> 0.12140. Unchanged: spinless and exchange along z; the bands of the zigzag ribbon of the guide to 2e-16.

#### untested-7. h.extract("spin_mixing") and h.extract("hopping_spin_mixing") divide the sum over the partners of a site by the number of sites of the cell, so the number per site depends on the cell

`extract.py`, wrong number.

Case: honeycomb lattice with add_rashba(0.2), on the primitive cell and on its 2x2 and 3x3 supercells

Measured: 0.06, 0.015 and 0.00667 per site, for both names

Repair: extract_spin_mixing and extract_hopping_spin_mixing sum over the partners of a site and no longer divide by the size of the matrix honeycomb with Rashba 0.2, hopping_spin_mixing: 0.06 (cell) and 0.015 (2x2) -> 0.12 = 3*0.2^2 for both

#### untested-8. h.get_surface_kdos(operator="sz") and kdos.interface(operator="sz") crash on an operator name, which h.get_kdos_bands accepts; kdos.interface crashes also on an Operator object

`kdos.py`, hole.

Case: spinful 2D Hamiltonian, h.get_surface_kdos(operator="sz"); kdos.interface(h1,h2,operator="sz") and operator=h1.get_operator("sz")

Measured: UFuncTypeError for the name, ValueError on an object array for the interface

Repair: kdos.surface_kdos and kdos.interface resolve operator with get_surface_operator: a name, a matrix or an Operator, on each side of the interface for itself; a function f(g,k=k) still works in surface_kdos UFuncTypeError / ValueError -> the map, equal to 0.6*(up-dn) of the two spin species of a Haldane magnet to 2e-11 (surface) and 2e-7 (interface, the digits of the text it parses)

#### meshes-9. add_kekule drops bonds when a hexagon center falls half way of the 1e-3 grid the centers are rounded to

`kekule.py`, wrong number.

Case: honeycomb 3x3 supercell, g.shift([0.0005,0,0]), add_kekule(0.2); hexagonal flake n=4 nedges=6 g.shift([0.0625,0,0])

Measured: levels at k=(0.13,0.21) move by 5e-2; flake levels by 4e-2; they do not move for the shifts (0.37,-0.61)

Repair: kekule: the hexagon centers are compared by distance (KD-tree) and not by the cell of a 1e-3 grid, in the deduplication, the split in layers and the registry test, which is one vectorized function for add_kekule, add_chiral_kekule and kekule_center honeycomb 3x3 shifted by 0.0005: lowest level -3.22127 -> -3.25636, the one of any other shift, and chiral -3.04338 -> -3.06655; flake shifted by 0.0625 -3.26882 -> -3.28441. The other shifts keep every digit. A 5400-site island takes 0.20 s instead of 0.43 s

After the review: kekule.kekule_positions: a layer is a run of sorted heights with no gap above 1e-3, the tolerance that the deduplication and the registry test have. Test added to tests/geometry/test_position_origin.py flake of 864 sites, 1584 bonds when flat: noise 7e-5 1416 -> 1584, tilt 1e-4 840 -> 1584, noise 5e-4 and tilt 1e-2 -> 1584. Still wrong without an error, as on the unchanged tree, when the heights go beyond the 1e-3 position tolerance: noise 1e-3 on 864 sites (32 entries of the matrix), tilt 3e-3 on 42 sites (60), tilt 1e-2 on 216 sites (368). Flat layers and a flat bilayer are identical bit for bit

#### meshes-10. get_furthest folds the angle to one side only, abs(angle-a)%360<tol, so it misses the sites just across +-180

`sculpt.py`, minor.

Case: honeycomb hexagonal island n=6, angle=0,60,...,300

Measured: distance 8,8,8,7,8,4 where C6 gives 8 for all

Repair: sculpt.get_furthest folds the angle to both sides of the direction hexagonal island n=6: 8,8,8,7,8,4 -> 8 in the six directions

#### meshes-11. commensurate_vortex_harmonic raises on the square lattice it says it supports (hard-coded n=6)

`potentials.py`, crash.

Case: square 6x6 supercell, commensurate_skyrmion_harmonic

Measured: ValueError: a C6 commensurate potential is not periodic on this lattice; triangular fine

Repair: commensurate_skyrmion_harmonic takes the highest rotation of the lattice for its z component, 4 on the square lattice; the triangular one keeps 6 square 6x6: ValueError -> a texture with the period of the cell and skyrmion number -1 (triangular +1)

After the review: potentials.commensurate_skyrmion_harmonic is back to the C6 potential and refuses every lattice without that rotation, with its own message. With the C4 potential of the square lattice the texture vanishes at a1/2 and a2/2 of the 6x6 cell, so the number is not defined, and it covers the sphere three times over the 5x5 cell square 6x6: skyrmion number -1, 0, +1 or -2 by the offset of the mesh -> NotImplementedError. Triangular 6x6: +1 for two offsets, |p| above 0.05, the numbers of the unchanged tree

#### meshes-12. default 2D path starts one step after Gamma while BANDLINES.OUT labels index 0 as Gamma

`klist.py`, minor.

Case: honeycomb nk=30, square nk=30

Measured: first k 0.0333; label K sits at 0.3667 instead of 1/3, M(square) at 0.5333

Repair: klist.default_kpath in 2D (and default_v2, kx) starts at Gamma, so the point i is at i/nk, where BANDLINES.OUT puts the labels. The k-points are the same modulo a reciprocal lattice vector, moved by one place: the last one is now one step before Gamma, where the first one was one step after it. honeycomb nk=30: the Dirac crossings at index 9 and 19 -> 10 and 20, the ones of the labels K and K'

### Group: Invariants, classical spins and the last cases

#### tonight-3. h.get_spin_chern (and split_chern) returns a non-integer without notice when the number of occupied states with positive spin changes over the zone

`topologytk/topologicalsector.py`, silent misuse.

Case: h=geometry.honeycomb_lattice().get_hamiltonian(); h.add_rashba(.5); h.add_exchange([0,0,.6]); h.get_spin_chern(). Second case: Rashba .3, exchange .4 along z, sublattice imbalance .1. Third case, square lattice BdG: onsite 3, Rashba 1, exchange .6 along z, add_swave(.3)

Measured: First case (gap 0.571, get_chern 2.0000 at nk=10, 20, 30): 0.1063 at the default nk=40, and 0.1804, 0.1472, 0.1700 at nk=9, 15, 20. Second case: 0.1370 at the default. Third case: 0.299, 0.138, 0.034 at nk=8, 13, 20. Measured on the merged tree. For the BdG case the base tree gives the same number at the defaults. It is not a regression of the merge

Repair: topologytk/topologicalsector.py: operator_gap follows the eigenvalues of P O P next to zero over the continuous k (the same optimizer that _check_insulator uses for the bands) and is 0 when one of them changes sign, so split_chern, h.get_spin_chern and h.get_mirror_chern refuse; _sector_chern (direct calls of get_chern_operator_sign_sector on the default mesh) also refuses a sector whose number of states changes; the metal checks are in one place, _check_insulator honeycomb Rashba 0.5, exchange 0.6: 0.147 at nk=20 and 0.106 at nk=40 -> ValueError; the same for Rashba 0.3 exchange 0.4 imbalance 0.1, for the square BdG case at nk=8,13,20, and for Rashba 0.3 exchange 0.1 at nk=10, where the count is constant on both meshes. Unchanged: Kane-Mele with Rashba 1.0, Kane-Mele with exchange 1.0 and mirror -1.0, trivial insulator 0, fully polarized Haldane (one sign only) 0, spinless Haldane mirror 0.5

#### tonight-2. h.add_hopping_matrix, h.add_kekule and h.add_chiral_kekule raise an internal shape message on a periodic Nambu Hamiltonian, although add_kekule and add_chiral_kekule run on a Nambu island

`hamiltonians.py`, hole.

Case: g=geometry.honeycomb_lattice().get_supercell(3); h=g.get_hamiltonian(); h.add_exchange([.1,.2,.3]); h.add_swave(.2); then h.add_kekule(.2), or h.add_chiral_kekule(t1=.2,t2=.1), or h.add_hopping_matrix(fm) with fm 0.3 between first neighbors. add_kekule fails the same way on the kagome and cubic lattices in the Nambu basis

Measured: ValueError: the sum of two sets of hoppings needs matrices of the same shape, got (72, 72) and (36, 36) in the cell (0, 0, 0). A finite honeycomb island in the Nambu basis takes add_kekule(.2) and add_chiral_kekule without error; its numbers were not checked against another route. add_kekule and add_chiral_kekule fail the same way on both trees; add_hopping_matrix was run only on the merged one

Repair: hamiltonians.py: add_hopping_matrix writes the matrices of its term in the Nambu basis (h.spinful2full) when the Hamiltonian has the electron-hole degree of freedom, so add_kekule and add_chiral_kekule follow. h.add_hamiltonian still refuses two Hilbert spaces, as h1+h2 does; heavyfermion.add_kondo is left alone since H2HFH refuses superconductivity ValueError (matrices of 72 and 36 states) -> the same matrix as with the term before the pairing, difference 0.0, for a complex Hermitian hopping, add_kekule and add_chiral_kekule with Rashba, tilted exchange and swave, 2D supercell, ribbon and 0D flake, dense and sparse. Normal-state numbers unchanged

#### meshes-14. The cotunneling dI/dV does the thermal convolution on the energy grid of the output, which with the defaults does not resolve T nor delta

`kondotk/cotunneling.py`, wrong number.

Case: hc=geometry.square_lattice().get_hamiltonian(has_spin=True); h2=KondoLatticeHamiltonian(hc).get_mean_field_hamiltonian(J=1.5, filling=0.2, nk=20, mf=([0.6+0j],[0.0]), mix=0.3, tol=1e-6, maxiter=3000); h2.get_cotunneling_didv() with every default (delta=0.01, T=0.02 of the loop, ne=400).

Measured: 4.5437 at e=0.672, 24% too large. The default grid has a spacing of 0.0274, above both T and delta. With J=3 it gives 2.3477 against 2.0788 at e=1.331. For the chain with J=1.5 the default grid (spacing 0.0166) gives 6.0473 against 6.1402.

Repair: kondotk/cotunneling.py: each level enters as its thermally averaged Lorentzian in closed form, Re psi1(1/2+(delta+i x)/(2 pi T))/(2 pi^2 T), new thermal.thermal_lorentzian; the convolution on the output grid, its padding, the uniform-grid refusal and the two-point minimum are gone. The trigamma function that spinonchi.py had is now thermal.trigamma, one for both square lattice J=1.5, all defaults, at e=0.672: 4.5437 -> 3.660645383874, oracle (hand sum over eigenstates and window) 3.660645383874; far point 0.1946 -> 0.20820. T=0 spectra bit for bit the same. At T>0 a grid that resolved T moves by 1e-5 relative (3.658909 -> 3.658878, oracle 3.658878), since the old window was cut and sampled. Cost about 1.8 to 2 times the old routine on a one-pair cell with a dense mesh

#### untested-9. h.get_surface_kdos() of a 3D Hamiltonian returns only the first component of each k-point, so different momenta of the path get the same label and the map ds(k,e) mixes them

`kdos.py`, silent misuse.

Case: h=geometry.cubic_lattice().get_hamiltonian(has_spin=False), energies [-5,-1,3], delta=0.1; the default path with nk=40, and kpath=[[.2,0,0],[.2,.3,0],[.2,.5,0]]

Measured: default path: the labels go from 0 to 0.5, stay at 0.5 for 9 points, go back to 0 and up again to 0.5; 10 points of different spectra share the label 0.5, the first with ds=[0.00455,0.81795,0.01703] and the last with [0.81795,0.01703,0.00217]. Explicit path: the three momenta are all labelled 0.2, with ds [0.00182,0.00999,0.93291], [0.00455,0.81795,0.01703], [0.00999,0.93291,0.00619]

Repair: kdos.py surface_kdos: on a 3D Hamiltonian the returned k is the position along the k-path, i/len(kpath), as get_kdos_bands returns; 1D and 2D keep the first component of the k-point. KDOS.OUT is unchanged (it has the index of the k-point) cubic lattice, path (0.2,0),(0.2,0.3),(0.2,0.5): labels 0.2,0.2,0.2 -> 0,1/3,2/3; the spectral weights are unchanged and equal to the closed surface Green's function of a chain

#### untested-10. LatticeGas.get_correlator(n=) and LatticeIsing.get_correlator(n=) never return more than four shells, although the default is n=20

`statphystk/correlator.py`, silent misuse.

Case: LatticeGas on a 12x12 square lattice, filling 0.3; get_correlator(n=2), n=4, n=10

Measured: 2, 4 and 4 shells, at the distances 1, 1.414, 2, 2.236

Repair: statphystk/correlator.py get_nnc: asks for n shells, and takes as many periodic images as the last shell needs (one cell away was not always enough); a cell with fewer distances returns all of them 12x12 square lattice: n=10 gave 4 shells -> 10; the default n=20 gives 20. The first four shells are bit for bit the same when one image covers them, which holds unless the cell is about as narrow as the fourth shell

#### untested-11. classicalspin.generating_functions ignores fc= for the types DM, Linear and RKKYTI, so a coupling cut to the second shell acts on the first one

`classicalspin.py`, silent misuse.

Case: square plaquette of 2x2 sites, 0D, SpinModel, fc=lambda d: 1. if 1.3<d<1.5 else 0., add_tensor(generating_functions(name=...,fc=fc)) for each type

Measured: DM couples only the pairs at distance 1; Linear and RKKYTI couple the pairs at 1 and at 1.414

Repair: classicalspin.generating_functions: fc(distance) multiplies DM, Linear and RKKYTI too. By default it is 1 at every distance for the two 1/r^3 couplings and the first-neighbor window for the others, so nothing changes without fc 2x2 plaquette with fc on the second shell only: DM coupled the pairs at distance 1, Linear and RKKYTI all pairs -> the three couple the two diagonals only, with the factor of fc

#### untested-12. align.most_perp_basis rotates or reflects the spin texture at random: the two in-plane axes are random vectors with no fixed handedness, so half of the calls change the sign of the chirality

`classicalspintk/align.py`, wrong number.

Case: six unit spins with in-plane angles 2 pi n/3 and out-of-plane part 0.4 before normalizing; most_perp_basis(vs) with np.random.seed(0) to seed(11); scalar chirality S1.(S2xS3)

Measured: 0.8318 before; after, -0.8318 for 6 of the 12 seeds and +0.8318 for the other 6

Repair: classicalspintk/align.py: the change of basis is right-handed (y axis = v x x axis), its x axis and the sign of v are fixed, so the map is a rotation and does not depend on the random numbers; random_perp_basis is now perp_basis scalar chirality 0.8318 -> -0.8318 for 6 of 12 seeds; now +0.8318 for every seed, and the rotated vectors of different seeds agree to 3e-6, the tolerance of the minimization

#### meshes-13. sculpt.build_island raises TypeError on every call

`sculpt.py`, crash.

Case: sculpt.build_island(geometry.honeycomb_lattice(), n=3)

Measured: TypeError: build_island.<locals>.f() missing 1 required positional argument: 'y'

Repair: sculpt.build_island and skeleton.build_island removed: the first raised on every call and its only caller was the second; no example, test, page or notebook reaches them, and islands.get_polygon_island (get_geometry of islands) does the same cut TypeError on every call -> gone

#### small

spectrum.singlet_map(mode='trace') takes np.trace, an unknown mode raises ValueError with the accepted names, from the dictionary that holds them; ldostk/ldosr.py takes at most the sites that the cell has singlet_map(mode='trace'): IndexError -> the trace; unknown mode: a TypeError or AttributeError later on -> ValueError at the start; ldosr_generator with nn=20 on 6 sites: IndexError -> equal to the hand sum. abs, det and larger cells unchanged

#### note

tests/kondotunneling/test_spinon_kondo_spectrum.py: np.random.seed(0) in test_zero_bias_peak_needs_a_spinon_level_at_the_fermi_energy its loop starts from a random guess and with seed 5 stops at 1.28e-5 above tol=1e-5, on this tree and on the base tree alike, so the test failed for some orders of the suite

#### meshes-14-timing

cost of the new cotunneling routine, old and new alternated in one script new/old: median 1.2 (one pair, defaults), 1.9 (one pair, nk=60, ne=2001), 1.3 (16 pairs); replaces the figure 1.8 to 2 of the line meshes-14

### Group: Classical models, junction maps and Kondo lattices

#### kernels-1. LatticeGas.add_tensor and LatticeIsing.add_tensor accept a coupling given once per bond, and then the Monte Carlo runs with wrong energy differences: wrong averages, wrong energy trajectory, and an anneal that ends above the ground state

`latticegas.py`, wrong number.

Case: g = geometry.chain().get_supercell(8); g.dimensionality = 0; f = lambda a,b: 1.0 if 0 < b[0]-a[0] < 1.1 else 0. (each bond counted once); lg = LatticeGas(g, filling=0.5); lg.add_tensor(f); lg.mu[:] = -1.0; es,ns = lg.optimize_grand_canonical(temp=0.5, ntries=2e5, resync_every=0); then lg.mu[:]=0; lg.anneal(). LatticeIsing(g) with the same f, add_field(0.2), optimize_energy(temp=2., ntries=2e5).

Measured: get_energy() counts the bonds right (difference 0.0 to the sum by hand). Grand canonical: N = 4.192 against 4.3157 of the exact sum over the 256 states, and with resync_every=0 the last energy of the trajectory is -26079 while get_energy() of the same state is -3.0 (es[-1] = -525 against 3.0 after 997 swaps with the default resync). anneal() of the half filled chain ends at E = 1.0, the ground state has E = 0. Ising: M = 0.990 against 1.810 exact, mean energy -330 against -3.74. The same model written symmetric, 0.5 on (i,j) and on (j,i), gives 4.320, 0.0, 1.915 and -3.77.

Repair: latticegas.add_tensor (LatticeGas and LatticeIsing) stores each pair in both orders with half of J_ij+J_ji, which the moves and the local quantities assume; a model that got a coupling once per bond ran the Monte Carlo with wrong energy differences. classicalspin checked: energy, gradient, minimizer, local energy and regroup give the same for a tensor once per pair and for both orders; nothing converts a classicalspin model to magnons open chain of 8, grand canonical T=0.5: N 4.220 -> 4.324 (exact 4.328), tracked energy -24884 -> -2.18 (get_energy -2.18). Ising T=2: energy -344 -> -3.91 (exact -3.906), M 0.94 -> 1.83 (exact 1.80). A symmetric fun gives the same pairs, couplings and seeded trajectories bit for bit

#### kernels-2. classicalspin add_tensor and add_tensor_2d drop every pair whose tensor is below 1e-5 in absolute units, so a long-range coupling in small energy units loses its tail with no notice

`classicalspin.py`, wrong number.

Case: g = geometry.triangular_lattice().get_supercell(6); sm = classicalspin.SpinModel(g); sm.add_tensor(classicalspin.generating_functions('RKKYTI', J=J)); sm.theta[:] = 0; sm.energy()/J, for J = 1, 1e-3, 1e-4, 1e-5; the same with add_tensor_2d(..., ncells=2)

Measured: energy/J = -232.107, -231.187, -211.019, -126.000 for the four J, with 1261, 1095, 429 and 127 pairs kept; add_tensor_2d gives -379.447, -343.388, -284.569, -133.000. The energy is linear in J, so all of them should be the first number: 9 percent (25 percent with the images) is missing at J=1e-4, the size of a dipolar or RKKY coupling in eV. When every pair is below the cutoff (J=5e-6 with 'Heisenberg') the call raises 'all the input arrays must have same number of dimensions'.

Repair: classicalspin.add_tensor and add_tensor_2d, and latticegas.add_tensor, keep every pair with a nonzero coupling (cuts of 1e-5 and 1e-7 in absolute units before); no coupled pair gives a model with no coupling. Exact zeros and no relative cut: on a 30x30 cell exp(-r) keeps 810000 pairs instead of 283000, the energy call costs 5x, and the construction (15 s, one Python call per pair) dominates; cutoff= bounds it for the spins 16 site triangular cell, dipolar 1e-4/r^3: energy -1.02e-5 -> -1.917e-5, equal to the hand sum to 1e-9 relative; coupling below 1e-5 everywhere: ValueError of concatenate -> right energy. generating_functions at J=0.7: same pairs and tensors bit for bit. Values change where pairs were under the cut

#### kernels-3. get_ldos of a 2D junction returns the sites of another geometry: the cells of the junction are placed along a1, the interface direction, instead of a2, the direction of the junction, so sites of different cells are at wrong positions

`transporttk/ldos.py`, wrong number.

Case: g = geometry.square_lattice().get_supercell([2,1]) (a1=(2,0), a2=(0,1)); h = g.get_hamiltonian(has_spin=False); hb = h.copy(); hb.add_onsite(8.); HT = heterostructures.build(h, h, central=[h,hb,h]); x,y,d = HT.get_ldos(energy=.5, delta=.1, kpath=np.linspace(0,1,20,endpoint=False), nsuper=1). Also geometry.honeycomb_lattice() and its [3,1] supercell.

Measured: The six sites come back in one column of length 5, y = 2.5, 1.5, 0.5, -0.5, -1.5, -2.5 at x = 0, with LDOS 0.19, 0.19, 0.006, 0.006, 0.19, 0.19. They should be three rows of two sites, a 1 x 2 rectangle with the two barrier sites side by side in the middle row. The distances between the returned sites are those of three cells stacked along a1 (difference 0.0) and differ by up to 2.76 from three cells stacked along a2. The same difference is 1.71 for the honeycomb lattice and 11.1 for its [3,1] supercell, whose junction of 3 cells is drawn 12.5 long. Only the positions are wrong, not the LDOS values. On the square lattice with one site per cell the pair distances agree and only the axis is exchanged.

Repair: transporttk/ldos.py: the cells of a 2D junction are placed along a2 (turned to x) and the copies of nsuper along a1, the interface three cells of the [2,1] honeycomb cell: sites off by 0.5 and more from the crystal -> positions equal to 1e-8 and the LDOS of each equal to that of a periodic crystal of 16 cells with the same barrier; [2,1] square cell: one column of length 5 -> three rows of two. The LDOS values do not change, nor any 1D junction. Also checked: one central supercell, leads of double cells, hoppings of range 2 (layers (1,R))

#### kernels-5. remove_sites on a KondoLatticeHamiltonian or AndersonLatticeHamiltonian keeps the old list of Kondo pairs, so the readouts of the moments pair the wrong sites

`hamiltonians.py`, wrong number.

Case: g = geometry.chain().get_supercell(4); h = KondoLatticeHamiltonian(g.get_hamiltonian(has_spin=True)); h2 = h.get_mean_field_hamiltonian(J=3., conduction_electrons=3., nk=20, T=.02, mf=(1.,0.), tol=1e-6); store = np.ones(8); store[4] = 0 (one moment removed), or store[[0,4]] = 0 (one conduction site and its moment); h2.remove_sites(store); h2.get_cotunneling_didv(site=0, energies=np.linspace(-1,1,5), delta=.1, T=0., nk=20)

Measured: One moment removed: dI/dV = 0.6514, 1.4183, 0.9340, 0.1103, 0.1246, without any notice; the right one is 0.0428, 0.0818, 0.2592, 0.4254, 0.5664. One pair removed: 2.6432, 0.6940, 1.1054, 0.0920, 0.0953 against 0.0592, 0.1180, 0.3782, 0.0929, 0.3610. With one pair removed the call without site= ends with IndexError, get_moment_spinchi with ValueError 'sites must be indices of the 6 sites; got [4, 5, 6, 7]', and the mean field of a lattice whose moments were removed before the loop with IndexError. The attribute _kondo_pairs stays [(0,4),(1,5),(2,6),(3,7)] on a Hamiltonian of 6 sites. The Anderson lattice keeps its old pairs in the same way (pairs [(0,2),(1,3)] on 3 sites) and its get_moment_spinchi ends with IndexError.

Repair: KondoLatticeHamiltonian.remove_sites and AndersonLatticeHamiltonian.remove_sites renumber the pairs of the moments that stay (a Kondo hole, or a site with its moment), and refuse a converged mean field and a moment left without its conduction site; ribbon.hamiltonian_ribbon, films.build and films.hamiltonian_film take h.get_supercell, so a ribbon or a film of these lattices is refused as its supercell is moment of site 1 of 4 removed before the loop: IndexError -> V = 1.247, 1.219, 1.321, dI/dV and Anderson Z equal to those of the full lattice with the coupling of that moment set to zero (1e-6). Removed after the loop: dI/dV of the wrong pairs with no notice -> NotImplementedError. Ribbon of width 3 of the Kondo square lattice: a lattice of 6 sites with only the pair (0,1) -> NotImplementedError. The commit 40ed7071 refused remove_sites on any spinful Hamiltonian, so the wrong pairs came with the spinful remove_sites of tonight. Films of the diamond lattice and a honeycomb ribbon are bit for bit the same

After the review: The finding of the reviewer holds. The ribbon and the film of a CONVERGED Kondo or Anderson lattice are returned as a plain Hamiltonian with the hoppings, Fermi level, temperature and k-mesh of the bulk mean field, without the pairs and fields of the moments (kondolattice.bands_of_mean_field, htk.supercell.uncut_supercell). It serves ribbon.bulk2ribbon, films.build, films.hamiltonian_film, and the siblings multicell.bulk2ribbon and multicell.bulk2film. Still refused: get_supercell and set_finite_system (recorded decision, bug_audit_14.md input-kinds-2), and the ribbon or film of a lattice before its loop. Honeycomb Kondo J=4 with Rashba and a tilted exchange, and cubic Anderson U=4 V=1.5 with a tilted field, 3 layers. ribbon.bulk2ribbon, films.build, films.hamiltonian_film: NotImplementedError before this pass -> hoppings bit for bit those of the base tree. multicell.bulk2ribbon and bulk2film: NotImplementedError in both trees -> bands of a matrix assembled by hand to 1e-10. cotunneling_didv on the ribbon: 2 curves of one unit cell with no notice on base -> TypeError. Ribbons and films of ordinary Hamiltonians, a Hubbard mean field included, are bit for bit the same.

#### kernels-4. get_ldos of a junction built without central= crashes, and get_coupled_central_dos of any 2D junction crashes, although get_dos of the same junctions works

`transporttk/ldos.py`, hole.

Case: h = geometry.chain().get_hamiltonian(has_spin=False), or the same with geometry.square_lattice(); HT = heterostructures.build(h,h); HT.get_ldos(energy=.5, delta=.1); HT.get_coupled_central_dos(energy=.5, delta=.1)

Measured: get_ldos: ValueError 'need at least one array to concatenate' for the chain, TypeError 'unsupported operand type(s) for +: float and list' for the square lattice. With exactly one central cell it raises NotImplementedError 'the junction LDOS needs a block-diagonal central part'. get_coupled_central_dos in 2D, with or without central=: AttributeError 'Heterostructure' object has no attribute 'left_intra'. get_dos gives 0.1641 for the chain and 0.1681 for the square lattice.

Repair: transporttk/ldos.py: get_ldos of a junction whose central region is one block (one central Hamiltonian, a region with explicit couplings, a finite system of get_central_heterostructure, a 1D lead on a 2D one), with the positions of its own geometry. transporttk/dos.py: get_coupled_central_dos, left and right of a 2D junction are the average over nk momenta, and get_dos is that at each energy. get_ldos without central= stays a refusal, with a message that says what to give: that junction has no central cell, and get_dos reads there the first cell of the right lead central=[h] in 1D: NotImplementedError -> 0.1641, the value of get_dos; square lattice without central: ValueError/TypeError of numpy -> ValueError naming central=; get_coupled_central_dos in 2D: AttributeError -> 0.1681, the value of get_dos. Several central Hamiltonians larger than the lead cell with explicit couplings stay refused (NotImplementedError). The numbers of the junctions with several cells and of get_dos do not change; get_dos of a 2D junction follows write= now and writes DOS.OUT by default, as in 1D, and returns an array

### Group: The guide, and cases repaired after the groups

#### guide-1. The thermal Hall snippet of the Kitaev model raises, because the new cubic snippet before it overwrites sm

`documentation/guide/magnons.md`, crash.

Case: Python blocks of magnons.md run in the order of the page: the Kitaev honeycomb SpinModel sm (line 503), then the cubic ferromagnet added tonight, sm = spinwaves.SpinModel(g) on geometry.cubic_lattice() (line 554), then T=[0.3,1.0,3.0]; kxy = sm.get_magnon_thermal_hall(T=T,nq=24)

Measured: NotImplementedError: the thermal Hall conductivity of the magnons is built for two-dimensional systems, got dimensionality 3

Repair: The cubic snippet uses another name for its spin model. The next block of the page runs, and gives the numbers of the text.

#### guide-2. HT.get_dos(energy=e) of a junction raises a TypeError about an internal function

`transporttk/dos.py`, crash.

Case: h=geometry.chain().get_hamiltonian(); HT=heterostructures.build(h,h); HT.get_dos(energy=0.02). The same on hc.get_central_heterostructure(0,4,left=h,right=h) of a 5-site cluster, of which guide/transport.md says that didv, get_dos and get_kappa all work

Measured: TypeError: get_coupled_central_dos() got multiple values for keyword argument 'energy'. HT.get_dos(energies=[0.02,0.1]) of the cluster junction gives 1.591629, 1.593543. The unchanged HEAD raises too

Repair: The DOS of a junction takes energy=, one number, and refuses energy and energies together. TypeError before; 0.3183 for the clean chain at E=0.02 now, the value of the list.

#### guide-3. Old text: the kernel-pole snippet of the V1 chain gives one pole and not three; the moment at U=2 is 0.004

`documentation/guide/spin-response.md`, minor.

Case: Python block of line 369 as it is: spinless chain, V1=0.6 as a matrix, q=[0.5,0,0], energies=np.linspace(0,2,60), delta=2e-2, nk=200. And honeycomb, U=2, filling=0.5, mf='antiferro', nk=60, get_vev('sz')

Measured: One pole, (0.0807, 0.1628), in the frozen tree and in the unchanged HEAD. At delta=3e-2 and nk=100 there is also one pole, at 0.1995 (0.1990 with 60 energies), for 60, 200 and 400 energies. The moment at U=2 is 0.0044 (0.0060 from get_vev in HEAD), and at U=3 it is 0.444

Repair: The text of the guide follows the numbers of the code. 

#### guide-4. Old text: moment and energy of the restricted collinear state, and the smallest gap of the triplet superconductor

`documentation/guide/mean-field.md`, minor.

Case: (a) honeycomb, add_zeeman([0,0,0.6]), U=3, filling=0.5, random guess, collinear=True, return_total_energy=True, at nk=8 (default), 20 and 40. (b) triangular, add_exchange([0,0,1]), Nambu, V1=-1.5, filling=0.3, mf='random', nk=20, seeds 0 to 3, h.get_gap()

Measured: (a) moment -0.094, -0.135, -0.131 and energy -1.698, -1.6904, -1.6904 at nk=8, 20, 40. The default loop gives -1.8277 at nk=20 and an in-plane moment 0.546. (b) h.get_gap() is 0.337 for every seed, and twice the smallest |E| on the default k-path is 0.392. In HEAD (b) and the nk=8 moment of (a) are the same; I did not run the energies of (a) there

Repair: The text of the guide follows the numbers of the code. 

#### guide-5. The singleshot conductivity of the seeded snippet depends on what ran before it: 0.10 and 0.13, or 0.11 and 0.15

`documentation/guide/optical-conductivity.md`, minor.

Case: Python block of line 447 as it is: np.random.seed(1), honeycomb supercell(40), Anderson disorder 3.0*(random-0.5), get_dc_conductivity(fermi=[0.,1.],delta=0.05,mode='singleshot',component='xx',ntries=16,seed=1)

Measured: sigma_xx = 0.110398 and 0.151825, the same digits in the frozen tree and in the unchanged HEAD, so it is not from the repairs of this night

Repair: The numbers of the page stay at 0.10 and 0.13. The snippet in a new process gives 0.0985 and 0.1327, in the code before and after the sweep. The finder had run it after another call, where the same seed gives another disorder (see What stays open). The sentence on the Dirac point is corrected. Three seeds of the random vectors: 0.099, 0.100, 0.112 at E_F=0 and 0.133, 0.137, 0.139 at E_F=1. At delta=0.02 and E_F=0: 0.073 with this disorder, 0.104 with the other one.

#### main-1, the surface Green's function of a lead that never ended

greentk/rg.py: the most iterations of the decimation was 100/delta, although every iteration doubles the length of the lead. It is 1000 now, and the check of the Dyson equation at the end judges the result. Plain chain at E=0 and delta=1e-8: no result in 60 s before, 0.01 s and -0.999999995i now, the exact value to 1e-9.

#### main-2, the bands of a Wannier Hamiltonian between the mesh points

h.get_wannier_hamiltonian() measures the largest error of the bands halfway between the mesh points, stores it as wannier_interpolation_error and gives a warning when it is above a tenth of the width of the widest band. Every point halfway is read; the first version read 200 of them along a regular step, which could fall on one plane of the mesh, and the second reading of the sweep found it. Three-site superconducting chain, bands=[3,8]: 1.08 at nk=8 with a warning, 0.02 at nk=20.

#### main-3, get_qpi(integrate=True)

The running average over the energy left out the last energy of each row, and the first row was the mean of nothing. NaN in the first row before; equal to the average of the maps now, to rounding.

#### main-4, smaller cases

generate_spin_spiral and the spiral of the hoppings act in the Nambu basis. h.get_tails() takes a sparse Hamiltonian. The classical coupling "DM" is zero for a bond along v, "XYZ" keeps small couplings and applies fr= with a function v. h.get_spin_chern() with no occupied state and remove_sites that takes every Kondo moment raise a clear error. The dead body of rkky_pm is removed. 

#### main-5, a spin spiral on a Hamiltonian with Rashba coupling

h.generate_spin_spiral() raises for a bond that changes under a spin rotation about the axis of the spiral, since the spiral frame has no unit cell then. A field that is there before the call still turns with the spiral. Triangular lattice, Rashba 0.4, q=[1/3,0,0]: the bands were off by up to 1.27 from the 3x1 supercell, and without Rashba they agree to 1.8e-15. This is older than the sweep.

### Group: Left open

#### diff-single-3. The purely relative tolerance of the dIdV integrals makes gapped junctions refine values of 1e-13 and below

Case: hm = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); hi = hm.copy(); hi.add_sublattice_imbalance(1.); heterostructures.build(hi,hm).didv(energy=0. or 0.5,delta=1e-6). Also a gapped bichain (sublattice imbalance 1) with itself at temp=0.05

Measured: Energy 0: 2982 slices and 11.4 s for 7.4e-14, before the commit 63 slices and 0.28 s for 3.4e-14. Energy 0.5: 945 slices against 63, for 2.08e-13 against 2.07e-13. Bichain at temp=0.05: 2499 evaluations and 6.1 s against 63 and 0.29 s, for a value of -7e-25. No physical number changes.

Repair: OPEN, left open on purpose. An absolute floor hides the closed channels that lead the average over k to a narrow open window, which is a wrong number of the last sweep.
