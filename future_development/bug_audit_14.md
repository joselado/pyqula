# The fourteenth sweep: the whole package, bugs and speed, 23 December 2026

This sweep read most of the package again, for wrong numbers and for slow code. Twelve
finders read by area (superconductivity, responses, integration kernels, single-particle
speed, speed of the interacting methods, mean field) and by property: two routes to one
quantity that have to agree, invariance under a change of cell, origin or unit of energy,
state that a Hamiltonian carries after an operation, the kinds of input a routine accepts,
the repairs of the last sweeps read again, and the ultracell with the Keldysh transport.
A verifier measured every finding with a script of its own before it counted. The repairs
were written by one agent, read by another one, and corrected where the second one found
a problem. The committed code read here is e9460c30. Every run was on one workstation.

There are 83 findings, with a few duplicates of one case seen from two sides, and none was
refuted. One of them was already recorded, and is built now. The main session found one more case, the
eigensolver, which comes first below. The wrong numbers come next, then the crashes and the
silent misuse, then the speed. A finding marked OPEN is not repaired.

## What users will see

Numbers that change, always toward the value of an independent route:

- Eigenvectors of large real cells with levels of many copies, see the first case below.
- `h.get_gap()`: a metal with a small pocket has gap 0, and so has a system with a level at
  the Fermi level.
- `h.get_dos(mode="adaptive")` reaches its target. It costs more and can raise in 2D.
- `h.add_pairing()` with a small amplitude keeps its bonds, and the in-plane harmonics give
  nothing on vertical bonds.
- The readouts after a mean field with `integration="triangle"` or `"qtci"` hold the filling
  of the loop on its mesh.
- `h.set_filling()` with one filling per site, with a temperature, with `mode="KPM"` and
  `delta=`, and for a Nambu Hamiltonian with extra electrons.
- The supercell of a Hamiltonian after `h.set_filling()` keeps its filling.
- `2*h` and `h1+h2` of converged Hamiltonians carry the interaction with the right scale. The
  temperature does not add: it is kept when only one term has it or when both agree.
- dI/dV of 2D junctions near a Dirac point, of a 1D lead on a 2D lead, of leads with Rashba
  coupling, in the tunneling limit at finite temperature, and with a small pairing.
- An embedded mean field at a Fermi level different from zero, or inside a superconductor.
- The DOS of a superconductor on a metallic lead, and the atomic density and LDOS maps of a
  Nambu Hamiltonian.
- `h.get_rkky(mode="pm")` maps on lattices with several sites, `ldos1d`, now divided by pi, the
  valley Berry density of a supercell, the crystal field of a supercell, and the relaxation
  energies of graphene multilayers.
- The optical conductivity of a small pocket with `integration="qtci"`.
- `minimize_energy()` of a classical spin model starts from 30 random states and not from 10. One start
  is much faster and stops slightly higher on average: on a flake of 256 spins with a
  Dzyaloshinskii-Moriya coupling, 0.3 s and about 20 s per start, and a mean energy of -1109.0 and
  -1110.6 over the same six seeds. The lowest state of 16 new starts is at -1114.39.

Calls that raise now:

- The gap, the conductivities, the responses, the excitons, the magnons, the entanglement and
  the Berry phase of a non-Hermitian Hamiltonian, which used one triangle of H(k) before.
- Excitons on a mean field with an exchange J and no `V=`, except with `kernel="none"`.
- `h.get_supercell()` of a Kondo or an Anderson lattice, `filling=` for an embedded cell, a
  keyword that `h.set_filling()` does not use, and the dc current of a 1D superconductor on a
  2D one.
- `num_waves=` of `h.get_qpi_impurity()` is gone, since every state counts now.

A call that crashed returns now: `solver="qtt"` with `kernel="exchange"` for excitons whose first
pairs flip the spin.


## What stays open

- `nk` given one per direction crashes on the triangle and Green's function routes
  (route-agreement-7). It is a loud error, over about ten files.
- The averaged pairing readouts by a sum in real space, 1.92 to 0.036 s in a prototype
  (superconductivity-6). `nk` would have no effect there, so the README, the guide and the
  examples change with it.
- The scattering matrices of a finite-temperature dI/dV in one batch, 6.90 to 2.82 s in a
  prototype (ultracell-keldysh-7).
- The exciton kernel with the three exchange channels of a J. Only the refusal is built
  (invariances-2).
- `shgsimplex.sigma_qtci` interpolates weights that hold the occupations, the form that lost a small
  pocket in the linear conductivity. Two doped pockets agree with the triangle route to 5e-6, so no
  failing case is known, and a lower temperature was not tried.
- The rotor of the Anderson lattice, 3.76 to 0.88 s in a prototype (speed-interacting-6).
- `krylov.partial_eigh` picks ARPACK also for small matrices, where the dense solver is faster.
  Only `h.get_gap()` chooses by size now, with 200 orbitals as the limit.
- `algebra.partial_eigh(H,60,sigma=1.0,solver="block")` does not end within 200 s on the spinful
  honeycomb 12x12 cell at Gamma, with the shift exactly on a level of many copies. With
  sigma=1.03 it takes 1.2 s. The default solver is right in both cases.
- A mean field with `integration="triangle"` at a fixed `fermi=` keeps no filling, so its readouts
  sum the points: square lattice, U=4, `fermi=-1`, nk=10, T=1e-3, 0.2003 in the loop and 0.2100
  in `h.get_filling(nk=10)`.
- The default voltage step of the Keldysh dI/dV is not converged close to V=2 Delta/n, where the
  structure has the width of `delta`: 1.793 with the default step and 1.636 with half of it, for
  two s-wave chains at V=Delta/2.
- The dI/dV of a junction in Nambu form accepts an unknown keyword with no error.
- `h.get_ldos()` in its default mode ignores an unknown keyword with no error.
- `Heterostructure.landauer` of a 2D junction raises an AttributeError and not a clear refusal.
- `minimize_energy` of a classical spin model with `calle=` (the Powell branch) stops up to 7e-3
  per spin above the ground state with one start.
- The 2D adaptive DOS takes minutes at `delta=1e-2`.
- Decision for the maintainer: `h1 + 0.3*h2` of two states converged at T=0.5 has terms at 0.5 and
  0.15, and the sum is then at T=0 with no message. It could raise, or keep the temperature of
  the first term, which depends on the order.
- The example `2d/triangular_spiral_scf` stops at 1000 iterations and raises, on the code before
  this sweep too. The other 326 quick examples run on the repaired code. With more threads its message says
  that an error of 6.36e-06 is above `tol=1.0e-05`, which reads wrong and was not looked into.

## The speed, measured on the repaired code

The same public call was timed on the code before the sweep and on the repaired code, two
threads, on the fast cores of one workstation, the best of a few repetitions. The timings that
stand with the single findings below were taken without holding the process to one kind of core,
and there one reading can be off by a factor of two.

| calculation | before (s) | after (s) |
|---|---|---|
| QPI of an impurity, honeycomb, `nsuper=8` | 3.02 | 0.084 |
| superfluid weight | 2.36 | 0.066 |
| energy minimization of classical spins (speed-interacting-2) | 0.89 | 0.025 |
| the same with the repaired poles (speed-interacting-1) | 2.47 | 0.20 |
| orbital magnetization, `mode="ED"` | 4.23 | 0.35 |
| KPM optical conductivity (speed-interacting-8) | 6.36 | 0.82 |
| SHG with `integration="triangle"`, bands degenerate in pairs | 9.95 | 1.52 |
| surface spectral function, 100 energies | 3.05 | 0.78 |
| Chebyshev coefficients of the Fermi function | 2.03 | 0.65 |
| velocity-gauge SHG | 1.79 | 0.63 |
| DOS of a 5x5 supercell, `nk=30` | 2.52 | 1.04 |
| exciton density of states | 4.64 | 2.33 |
| optical conductivity with `integration="triangle"`, bands degenerate in pairs | 2.94 | 1.60 |
| bands with the valley operator, 5x5 supercell | 2.83 | 2.17 |

The Wannierization and the nonlinear response have no timing of this kind, since their timing
scripts replace a function that has another signature now. The QPI takes every state now, and its
numbers change with that, see speed-single-particle-11. The transport example of graphene takes
longer than before, because dI/dV was exactly 0 near the Dirac point before, at E=0.02, and is
0.0294 now. A mesh of 2000 k-points gives 0.0280.

## The findings

### eigensolver. The dense diagonalization could return a state twice and miss another

`algebra.py` and 16 other modules, wrong number. Found by the main session while it checked a
timing, and measured with a separate script.

Every full dense diagonalization that went through `scipy.linalg.eigh` used its default
LAPACK driver, `evr`. On a matrix with levels of many copies this driver can return
eigenvectors that are not orthogonal. Each vector is a correct eigenvector and each energy is
right, so the residual does not show it, but one state of the level appears twice and another
one is missing. Any sum over states is then wrong: a density, an LDOS, a density matrix, an
expectation value.

Case: spinful honeycomb lattice, `get_supercell(16)`, first-neighbor hopping, H(k) at Gamma,
a real matrix of 1024 orbitals.

Measured: the largest entry of U^dagger U - 1 is 1.0 with `evr`, with a residual of 2e-15. It
is at most 1.5e-14 with `evd`, with `ev` and with `numpy.linalg.eigh`. The two drivers that
take a part of the spectrum, `evr` and `evx`, fail on the same matrix, 0.8 to 1.0 in most
windows, also with one impurity in the cell. The nine other matrices tried gave at most
7e-13, and the complex form of the same matrices at most 3e-13. Measured with scipy 1.18.0 and MKL 2025.0.
Another LAPACK can behave differently.

Repair: one helper, `algebratk/lapackeigh.py`, calls the divide and conquer driver `evd`, and
every full diagonalization with scipy uses it. It is 1.2 to 1.9 times faster on this matrix.
The band window of `conductivitytk/kubowindow.py` takes the full set and keeps the bands of
the range. Test: `tests/algebra/test_eigh_orthogonal_vectors.py`, which fails before the
repair.

### builders-repairs-1. Omega_rmap(nk=..., operator="valley") moves the operator to the canonical gauge twice, so the valley Berry density of a supercell is wrong

`topology.py`, wrong number. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_supercell(N).get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(0.6); b = topology.Omega_rmap(h,nk=nk,operator="valley",delta=0.05,integral=True), with (N,nk) = (1,12), (2,6), (3,4), which are the same k-points of the same crystal. Also with integral=False, energy=-0.8, delta=0.1.

Measured: Sum of the density over the sites, integral=True: N=1 gives 2.70235, N=2 gives 0.15165, N=3 gives 1.37654. The spread among the equivalent sites of one sublattice is 0, 0.443 and 0.110. With integral=False: 0.80136, -0.08689 and -0.98414, with a spread of 0, 1.457 and 0.385. For the Nambu helper: max|h.to_canonical_gauge(m,k) - U^dagger m U| = 1.73 for a random 8x8 matrix m on a honeycomb with add_swave(0.2) at k=(0.1,0.23,0), and 1e-16 for the normal spinful one.

Repair: Omega_rmap passes the operator of the cell gauge to berry_green_rmap_kpoint, which moves it once; gauge.Operator2canonical_gauge and canonical_gauge_transformation removed; to_canonical_gauge uses canonical_phases, right for Nambu; htk/canonicalphase.py, never called, removed honeycomb, mass 0.6, valley, energy=-0.8, delta=0.1: the 2x2 cell gave -0.08689 where the 1x1 cell gives 0.80136, now they agree to 1e-3 relative and equivalent sites are equal. The 1x1 honeycomb cell and operators diagonal in the sites keep their numbers

### builders-repairs-2. The metallic selfenergy of a boundary embedding has the wrong sign on the holes of a Nambu Hamiltonian, so the density of states is negative

`embeddingtk/boundaryembedding.py`, wrong number. Verdict: confirmed.

Case: (a) g = geometry.chain().get_supercell(12); g.set_finite(); h = g.get_hamiltonian(); h.add_onsite(0.3); hb = h.copy(); hb.setup_nambu_spinor(); optionally hb.add_swave(0.3); EB = embedding.Embedding(hb,selfenergy=0.5); EB.get_gf(energy=e,delta=1e-3), EB.get_ldos(energy=e,delta=1e-3). (b) h = geometry.square_lattice().get_supercell(2).get_hamiltonian(); h.add_onsite(0.5); h.add_swave(0.2); S = embedding.get_selfenergy_from_potential(h,lambda r: 0.4); embedding.embed_hamiltonian(h,selfenergy=S).get_ldos(energy=e,delta=1e-2)

Measured: (a) Without pairing at e=0 the total DOS is -0.014 (4.5098 from the electrons and -4.5238 from the holes). With pairing 0.3 it is 0.0306, -2.5508 and 2.4900 at e=0, 0.5 and -0.5, and the lowest eigenvalue of the spectral function is -0.86, -3.02 and -1.60. (b) The diagonal of S on one site is [-0.4i,-0.4i,+0.4i,+0.4i], and the sum of the LDOS is 0.1365, 0.5506 and 3.0524 at e=0, 0.1 and 0.5.

Repair: selfe_generator and selfenergies.metal use operators._site_diagonal, the same damping on the four Nambu components; the holes of a complex or callable boundary selfenergy get -conj(Sigma(-conj z)) (boundary_selfenergy_matrix, shared by the Green function and the contour bounds); semimetal gives |E+zero| to the holes Nambu chain without pairing: DOS(E) is DOS(E)+DOS(-E) of the normal chain to 1e-8, before it was negative (-0.014 against 9.0196 at E=0); with pairing the spectral function is positive. Normal Hamiltonians keep their numbers

### builders-repairs-3. A pairing on the bonds (p-wave, d-wave, extended s-wave) below 1e-4 is silently dropped, and the superconductor comes out gapless

`superconductivity.py`, wrong number. Verdict: same case as another finding, see there.

Case: h = geometry.chain().get_hamiltonian(); h.add_pairing(delta=d,mode="px"); h.get_gap(). The same with h = geometry.chain().get_hamiltonian()*s; h.add_pairing(delta=0.3*s,mode="px"). On the square lattice with modes dx2y2, extended_swave, px, chiral_dwave, pwave and nodal_dwave at k=(0.13,0.31,0).

Measured: Chain, px: gap/d = 4.0 at d=1.1e-4, and 2.7e-12 at d=0.9e-4. In units s=1e-4 the gap/s is 2e-16. Square lattice: max|Delta(k)|/d of dx2y2 is 2.105 at d=2e-4 and exactly 0 at d=9e-5, and the other five bond modes are also exactly 0 at 9e-5. A honeycomb with tij=[1.0,9e-7] has 7 hopping cells before add_pairing(delta=0.1,mode="px") and 5 after it.

Repair: superconductivity.add_pairing_to_hamiltonian adds every block between cells that has a paired bond. multicell gets one helper, _above_roundoff, that drops a hopping only below 1e-13 of the largest entry of the Hamiltonian, and collect_hopping (was 1e-6), hk_gen (was a sum of 1e-7) and get_hopping_dict (was 1e-7) use it. sctk/fastdeltaud.updn_block has no cut any more. Square lattice, extended_swave, D(k)/delta at delta=1e-4, 1e-6 and 1e-8: 0 before, 1.8687 after, equal to 2cos kx+2cos ky. Honeycomb superfluid weight with everything in units s=1e-3, D/s: (-0.3815, 0.1007) before, (0.09991, 0.09991) after. Third-neighbor normal hopping 5e-7 survives add_pairing. Unchanged: 12 modes on 5 lattices plus a 3x3 supercell at delta=0.1, bit for bit, but dxy and nodal_fwave on lattices where they vanish, which move by at most 4.3e-17.

### builders-repairs-4. The graphene relaxation assumes one orientation of the lattice, so AB stacking gets a high energy and a rotated twisted bilayer relaxes to another structure

`graphenetk/relax.py`, wrong number. Verdict: confirmed.

Case: from pyqula.graphenetk import relax; g = specialgeometry.multilayer_graphene(l=[0,1]); relax.energy_function(relax.build_topology(g))(zeros(2*len(g.r))). And g = specialgeometry.twisted_bilayer(12); GrapheneGeometry(g).relax() against GrapheneGeometry(g.rotate(30.)).relax().rotate(-30.)

Measured: AB bilayer: 3.9577 meV per cell. The same geometry after g.rotate(30.): -0.2435, and after g.rotate(10.): 2.9323. Twisted bilayer m0=12: the rigid energy per cell of one layer is 6.8339, and 7.0058 after a rotation by 30 degrees. The relaxed positions of the rotated one, turned back, differ by 0.00259 from the unrotated ones, where the largest displacement is 0.0164.

Repair: relax.build_topology takes the orientation of each pair of layers from their bonds (_pair_angle) and turns the monolayer vectors of the GSFE phase matrix with it, one matrix per interlayer cell; gsfe_of_registry takes one matrix or one per vector. relax_structure ends with get_fractional(). AB bilayer 3.9577 meV per cell (2.9323 after a rotation by 10 degrees) -> -0.2435 at any angle. tdbg(8) rigid 6.4346 -> 6.3450 per cell, relaxed positions move by up to 1.9e-4. twisted_bilayer(12) and twisted_trilayer(4): energy and relaxed positions bit for bit the same.

### builders-repairs-5. Twisted multilayers of a lattice given with a1 and a2 at 60 degrees (kagome, tripartite triangular, honeycomb C6) are built with broken bonds and a wrong number of sites

`specialgeometry.py`, wrong number. Verdict: confirmed.

Case: g = geometry.kagome_lattice(); specialgeometry.generalized_twisted_multilayer(m0=2,rot=[1,0],gf=[g,g]); specialgeometry.twisted_multimultilayer(m0=2,rot=[1,0],g=[g,g]); specialgeometry.twisted_multilayer(m0=2,rot=[1,0],g=g,dz=3.). In-plane neighbors at distance 1 are counted with the periodic images. The same with triangular_lattice_tripartite and honeycomb_lattice_C6. Also m0=3, rot=[0,1] with a first-neighbor hopping 1 inside each layer.

Measured: Kagome, m0=2: both functions give 114 sites, of which 2, 10, 14 and 88 have 1, 2, 3 and 4 neighbors. Tripartite triangular, generalized: 32 of 114 sites have fewer than 6 neighbors. Honeycomb C6: 227 sites, 35 of them with fewer than 3 neighbors. Kagome, m0=3, both functions: 223 sites, 61 states in the flat band at E=-2, and Tr(H^2)/N = 3.740.

Repair: specialgeometry.sixty_degree_layer_cell brings every layer to the pair of lattice vectors that the commensurate supercell is written for (60 or 120 degrees, right or left-handed), used by twisted_supercell (generalized_twisted_multilayer) and twisted_multimultilayer. Kagome m0=2: 88 of 114 sites with 4 neighbors -> 114 of 114; m0=3 223 -> 222 sites, all with 4. Honeycomb C6 m0=2: 227 -> 228 sites, all with 3. Tripartite triangular 82 -> 114 of 114 with 6. Buckled honeycomb 78 -> 76 sites. Right-handed honeycomb layers (generalized, ABBA, ABC+A, multimultilayer, supercell layers): positions, lattice vectors and sublattice bit for bit the same.

After the review: The finding holds. non_orthogonal_supercell centers each layer, so a shift of one layer with respect to the other is lost. The clause on the registry is removed from the docstring of sixty_degree_layer_cell, which now says only that the helper does not rotate the layer, and that a layer that is not hexagonal is refused up to the rounding of vectors read from a file. Docstring only, no number changes. Two honeycomb layers, the second shifted by (0.3,0.1), rot=[0,0], m0=1: in-plane distance 1e-15 where 0.3162 was asked, in both builders, and the same in the base tree. So the behaviour is old.

### builders-repairs-6. The operator "ldos" is -1 on the holes of a Nambu Hamiltonian, the same defect that was repaired in the layer operator

`ldos.py`, wrong number. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(); h.add_sublattice_imbalance(0.5); h.shift_fermi(1.0); h.add_swave(0.2); O = h.get_operator("ldos",e=0.6,delta=0.1); h.get_bands(kpath=[[0.13,0.31,0.]],operator=O)

Measured: The diagonal of O is [0.3229,0.3229,-0.3229,-0.3229,0.6771,0.6771,-0.6771,-0.6771]. The weights of the states at E=-2.4307, -0.4674, 0.4674 and 2.4307 are -0.4363, 0.5082, -0.5082 and 0.4363 (each one twice).

Repair: ldos_projector is built with operators._site_diagonal; the operator potential goes through the Potential branch of the registry, so the name and the object agree. Also ldos.ldos1d has the 1/pi of the other LDOS routes (extra-V2) weights of the operator ldos between the smallest and the largest value of the profile, before -0.4363 and -0.5082. potential is +V on the holes where it was -V. Only Nambu Hamiltonians move. ldos1d of the chain at 0.5: 0.5162 before, 0.1643 now

### input-kinds-1. set_filling with one filling per site, or average=False, can return a Hamiltonian at another filling with no notice

`filling.py`, wrong number. Verdict: confirmed.

Case: (a) h = geometry.chain().get_hamiltonian(); h.set_filling([0.3]), and also h.set_filling(0.3, average=False), every other argument at its default. (b) geometry.kagome_lattice(), h.set_filling([0.1,0.1,0.1], nk=10). (c) geometry.honeycomb_lattice().get_hamiltonian(has_spin=False, tij=[1.,0.23]), h.set_filling([0.4,0.4], nk=4). (d) geometry.bichain(), h.set_filling([0.3,0.3], nk=10). Read with h.get_filling(nk=...) and h.get_vev(delta=1e-2, nk=...).

Measured: (a) h.get_filling() = 0.5 for the targets 0.2, 0.3 and 0.4, with an onsite energy of 0. (b) filling 0.0 for 0.1. (c) 0.5 for 0.4. (d) the occupation is off by 0.30 electrons per site. For the chain, fsolve called by hand gives ier=5 and a residual of 0.4 electrons.

Repair: filling.py set_individual_filling: starts at the Fermi level of the average filling, follows the solution from wide occupations down to the final width where the first search does not reach, tests the error of the filling and raises a ValueError when it is not reached. Occupations at max(0.01, h.temperature), explicit nk=30 (as before) and T=None. Chain [0.3] with every default: onsite 0 (filling 0.5) to 1.16913 (0.3); all the failing cases of the verdict reach the target below 1e-5, honeycomb [0.2,0.9] nk=10 included; h.temperature=0.3 gives the onsite of the scalar route. Cases that worked keep the onsite energies to the old solver tolerance (at most 1e-6 on honeycomb, square, triangular; 2e-6 on kagome [0.2,0.3,0.95]), not bit for bit.

### input-kinds-2. get_supercell of a Kondo or Anderson lattice keeps the Kondo pairs of the unit cell, so only one moment of the supercell is treated

`hamiltonians.py`, wrong number. Verdict: confirmed.

Case: hc = geometry.chain().get_hamiltonian(has_spin=True). Kondo: KondoLatticeHamiltonian(hc).get_supercell(2).get_mean_field_hamiltonian(J=3., filling=0.5, nk=20, T=0.05, mf=(0.5,0.), return_total_energy=True). Anderson: AndersonLatticeHamiltonian(hc).get_supercell(2).get_mean_field_hamiltonian(U=6., V=0.6, ef=-3., T=0.05, nk=20, return_total_energy=True). Response: KondoLatticeHamiltonian(hc).get_mean_field_hamiltonian(J=1.5, filling=0.5, nk=40, T=0.05), then .get_supercell(2).get_moment_spinchi(q=[0,0,0], energies=[0.1,0.5], nk=20, delta=0.1).

Measured: Kondo: energy per unit cell -1.414412, gap 0.0, a single hybridization 0.93092. Anderson: energy per unit cell -2.892641. Moment response: shape (2,1,1).

Repair: KondoLatticeHamiltonian and AndersonLatticeHamiltonian refuse a supercell with more sites than the cell they were built on (kondolattice.require_unit_cell), by number, tuple, matrix, and through set_finite_system; the message names the right construction, the class on hc.get_supercell(n). Not mapped, under the fourth rule of open_items.md get_supercell(2) before: one of two moments hybridizes, gap 0. After: NotImplementedError. get_supercell(1) works as before

After the review: The review holds. require_unit_cell accepts a cell only with the same lattice vectors and the same sites in the same order, up to a common shift, and raises the same NotImplementedError otherwise. It serves the Kondo and the Anderson lattice. Honeycomb: [[1,0],[0,1]] and [[1,1],[0,1]] are refused. They gave -4.755080 and -5.425892 (numbers of the reviewer). get_supercell(1) and (1,1) give -3.949841, the energy of the unit cell. set_finite_system(n=1) still works.

### input-kinds-3. align_magnetism rotates the azimuth with the wrong sign, so a moment with a y component is not brought to z

`rotate_spin.py`, wrong number. Verdict: confirmed.

Case: h = geometry.chain().get_hamiltonian(has_spin=True); h.add_exchange(v); h.align_magnetism(); h.get_magnetization(nk=20), for v = [0.3,0,0.1], [0,0.3,0] and [0.3,0.2,0.1]. Also an antiferromagnet: honeycomb, get_mean_field_hamiltonian(U=4., nk=6, filling=0.5, mf='antiferro'), global_spin_rotation(vector=[1,0,0], angle=0.25), then align_magnetism().

Measured: After the call: [0,0,0.1] for the first (right), [0,0,-0.1] for the second (reversed), [0.0158,0.0889,0.0429] for the third (not along z). The antiferromagnet, with moments (0,-0.4749,-0.4749) and its opposite, ends with moments along x, (0.6717,0,0) and its opposite.

Repair: rotate_spin.rotation_matrix takes expm(-i phi sz/2) expm(-i theta sy/2), the rotation from z to (theta,phi); vectors is converted with np.asarray (a list of lists works) and the size read from m.shape[0] (csc matrices work); dead import removed honeycomb with fields (0.1,0.5,0.2) and (-0.4,0.2,-0.3): transverse moments after align_magnetism up to 0.247 before, below 1e-8 after. Moments in the xz plane keep their numbers up to a global sign of the spinor

### input-kinds-4. h.get_density() of a Nambu Hamiltonian integrates to the number of BdG states below zero and not to the number of electrons

`ldostk/atomicmultildos.py`, wrong number. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True); h.add_onsite(mu); h.add_swave(D); x,y,d = h.get_density(nk=6, nrep=1). The integral is sum(d) times the area of a grid cell.

Measured: mu=4, D=0.01 (an empty band): 4.0 electrons per cell. mu=1.5, D=0.3: 4.0. mu=1.5, D=0.01: 4.0. mu=1.5, D=0: 2.0556.

Repair: the atomic map projects each spin and Nambu component of a state apart; the density of a Nambu Hamiltonian takes the two electron components and normalizes to their weight, the LDOS takes the four, as projection=TB honeycomb, onsite 4, pairing 0.01: 4.0 electrons before, the sum of h.get_vev now (1e-8). The LDOS map without pairing is the electron map at e plus the one at -e. Hamiltonians without Nambu keep their numbers to roundoff (the spinless ones bit for bit)

### input-kinds-5. get_1dh returns a chain that runs along a2 but keeps a1 as the lattice vector of its geometry

`hamiltonians.py`, wrong number. Verdict: confirmed.

Case: h = geometry.square_lattice().get_supercell((1,2)).get_hamiltonian(has_spin=False), with a1=[1,0,0] and a2=[0,2,0]; h1 = h.get_1dh(k=0.1); h1.get_drude_weight(nk=200, T=0.05); h.get_1dh(k=0.).get_supercell(2).geometry.r

Measured: Diagonal of the Drude weight: (0.18534, 0, 0), along x. h1.geometry.a1 = [1,0,0]. The supercell of the chain has its sites at x=-0.5 and 0.5, y=-0.5 and 0.5, so it repeats along x.

Repair: get_1dh gives the chain the a2 of the 2d cell as its a1 (and -a1 as a2, as the axis switch of lattices.py), drops the primal cell and the supercell record and recomputes the fractional coordinates and reciprocal vectors. The 1d fractional coordinates (geometrytk/fractional.py) refused a lattice vector out of x; they take any direction in the plane, same numbers along x. geometry.supercell1d replicated along x after rotating the cell; it replicates along a1, without the rotation and the print. transporttk/ldos.py reads the positions of the 2d leads and only the matrices of the slices, so its result does not change square cell 1x2, get_1dh(0.1), Drude weight nk=200 T=0.05: (0.18534,0,0) before, (0,0.370679,0) after, the value of the chain with the same bands. The matrices and bands do not change

### input-kinds-6. The optical conductivity, the entanglement entropy, the Zak phase and the quantum metric of a non-Hermitian Hamiltonian ignore its gain and loss, with no error

`conductivitytk/kubo.py`, wrong number. Verdict: confirmed.

Case: g = geometry.bichain(); h = g.get_hamiltonian(has_spin=False); h.add_onsite(lambda r: 0.3*np.sign(r[0])). The non-Hermitian one adds h.non_hermitian=True and h.add_onsite(lambda r: 0.5j*np.sign(r[0])). Calls: get_optical_conductivity(energies=[2.5], nk=40, T=0.05), get_sum_rule_weight(nk=40, T=0.05), get_drude_weight(nk=40, T=0.05), get_entanglement_entropy(nk=40), get_topological_invariant(nk=40), get_quantum_metric(k=[0.13,0,0]).

Measured: Same numbers with and without gain and loss: optical 0.0314805+0.2830742j, sum rule 0.6168097, Drude 0.0013697, entropy 1.0485361, Zak phase -1.0732052, metric 0.0117091.

Repair: check.require_hermitian (name, signature and text of the responses repair, check.py is the same file) is called where the current operator or the Hermitian eigenstates are built: kubo._orbital_positions (optical, sum rule, Drude, SHG, nonlinear and DC responses, shift and injection currents, anomalous Hall, device and simplex routes), kpmkubo._positions, nonlineardrude._spin_channels, bsetk PairBasis (excitons, magnons, excitonic optics), entanglement.get_correlation_generator, topology.berry_phase, wannier_centers, berry_curvature and the three meshes of topologytk/berry.py (mode='Wilson'; mode='Green' keeps its biorthogonal route), qgt._multicell_and_orders, and gap.optimize_energy (gap and bandwidth). The guide page non-hermitian.md lists what is refused. Bichain with onsite +-0.3 and gain and loss +-0.5i: optical 0.0315+0.2831i, sum rule 0.6168, entropy 1.0486, Zak phase -1.0732, metric 0.0117 and gap 0.6, the numbers of the Hermitian chain, before; NotImplementedError now. Hermitian Hamiltonians are not changed.

### invariances-1. add_crystal_field gives equivalent sites of a honeycomb or triangular supercell different onsite energies, since the default cutoff rcut=6.0 falls exactly on a shell of neighbors

`crystalfield.py`, wrong number. Verdict: confirmed.

Case: g=geometry.honeycomb_lattice().get_supercell(3); h=g.get_hamiltonian(has_spin=False); h.add_crystal_field(0.2). Same for geometry.triangular_lattice().get_supercell(4), and for geometry.honeycomb_lattice().get_supercell(6).remove(0).

Measured: Honeycomb 3x3: onsite energies -0.155556 and +0.044444 instead of 0 on all 18 sites; with rcut=5.9 or 6.05 they are all 0. After moving the origin by (0.37,-0.61,0) they are -0.122222, -0.022222 and +0.077778. The bands of the pristine 3x3 cell move by up to 0.035t at five random k. Triangular 4x4: -0.1875 and +0.0125 instead of 0. Honeycomb 6x6 with one vacancy, v=0.2: largest error 0.105 against the sum written by hand with the shell at 6 counted for every site (spread 0.2), with 33 different onsite values where the hand sum has 15. The 4x4 and 5x5 cells with a vacancy agree with the hand sum.

Repair: crystalfield.cf_potential counts a pair at rcut within 1e-6 for every site; normalized_profile (new, shared by hartree, bulkedge_function and potentials.stacking_potential) compares the spread with the size of the profile; a flat profile gives no field, all bulk, and zero stacking potential honeycomb 3x3, add_crystal_field(0.2): onsite -0.1556/+0.0444 before, 0 after; bulkedge_function on it: 0, 1/3, 2/3, 1 before, all bulk after. A profile with no pair on the cut keeps its numbers (cut at 6.3 test passes)

### invariances-2. The excitons of a mean field with an isotropic exchange J1 use only its Sz Sz part, so they depend on the direction of the moment and lose the Goldstone mode, with no error

`bsetk/solve.py`, wrong number. Verdict: confirmed.

Case: h0=geometry.honeycomb_lattice().get_hamiltonian(); h=h0.get_mean_field_hamiltonian(U=5.,J1=0.4,filling=0.5,nk=4,T=0.02,tol=1e-10,mf=1.5*kron(diag(-1,1),m.sigma)) with m along z, x and y; h.get_exciton_energies(nk=4,Q=q) and h.get_magnon_energies(q=q,channel='all') at q=(0,0,0) and (0.25,0,0).

Measured: The three states have the same total energy (-5.72873871) and gap (4.516413). Lowest excitons at Q=0: 1.10337, 1.10337, 4.47732 for m along z, and 0, 1.20409, 4.58811 for m along x or y; get_magnon_energies gives 0, 0, 4.47664 for the three. At Q=(0.25,0,0): 1.33380, 1.33380 (z) and 0.96853, 1.42831 (x, y), against 1.05302, 1.05302 (TDHF, all three directions). With J1=-0.4 at Q=(0.25,0,0) the two lowest are 0, 0 for every direction, against 0.40633, 0.40633. With J1=0 the two routes and the three directions agree to all printed digits.

Repair: New bsetk.interaction.exciton_interaction, used by every route that builds an exciton kernel (BSE dense, iterative and qtt, the Chebyshev spectral function, the screening, the excitonic optics and SHG): with V=None it raises NotImplementedError when the mean field has a nonzero x or y exchange channel (interaction.transverse_channels, shared with interaction_channels). The guide (excitons.md, h.get_bse()) says that an exchange J S.S is not a density-density interaction and points to get_magnon_energies(channel='all'). The full kernel summed over the three channels is not built. Honeycomb U=5, J1=0.4: lowest excitons at Q=0 1.103, 1.103 (moment along z) and 0, 1.204 (along x) before, refused now. J1z alone, U, V1 and a given V= are taken as before.

After the review: The reviewer is right, and the unrepaired code did give numbers here. exciton_interaction takes kernel= now, and it refuses only when the kernel has an interaction term. BSE (dense, iterative and qtt), get_direct_interaction, the Chebyshev spectral function and the excitonic optics and SHG pass their kernel= to it. With kernel='none' and screening='rpa' the screened interaction is built from the same bare interaction, so this case works again too. The guide pages excitons.md and reference-hamiltonian.md say that kernel='none' works for any mean field. Honeycomb, U=4, J1=0.3, nk=4, kernel='none'. I ran the dense and iterative excitons, screening='rpa', the optics (dense and kpm), the SHG, the exciton bands and the structure factor. All eight were refused, and now give the numbers of the unrepaired code digit for digit (the sum of the dense energies is 299.2143357452179 in both). For U alone and for U with J1z, all kernels are also identical to the unrepaired code. With J1, kernel='full' and 'exchange' stay refused.

### invariances-3. get_gap of a metal with a small Fermi pocket at a generic k can return the gap of the bands around it, up to 0.87t, instead of zero

`gap.py`, wrong number. Verdict: confirmed.

Case: h=geometry.honeycomb_lattice().get_hamiltonian(); h.add_sublattice_imbalance(0.5); h.add_rashba(0.3); h.add_zeeman([0.3,0.05,0.1]); h.add_onsite(-0.21864365199320154); h.get_gap(). Same with add_onsite(-0.22564365199320155) and with add_onsite(0.2684216582916662); and with add_zeeman([0.2,0.05,0.1]) and add_onsite(-0.29250322006988977).

Measured: At k=(0.2953,0.2948) the four levels of the first case are -1.33966, -0.78118, -0.00300, 1.24926, so three states are below zero there and two over most of the zone: a metal. get_gap returns 0.48407. The other three cases give 0.49107 (pocket 0.01 deep), 0.48407 (hole pocket) and 0.60847. Of 36 cases tried (three lattice models with two parameters each, both edges, pockets 0.003, 0.01 and 0.03 deep) 5 were wrong, the largest 0.870. Of 31 metals with random hoppings on the honeycomb lattice one gave 0.396 and one 8e-5.

Repair: gap.optimize_energy searches the edges of the gap by band index on the dense path (_dense_gap_edges): the number of states below zero is counted on the coarse grid, a count that changes or a band edge that crosses zero gives a gap of zero, also for mode='valence' and 'conduction'. On the sparse path (_sparse_gap_edges) one edge at zero (1e-8 of the other) gives zero. The legacy routines with the same search and no caller (minimize_gap, gap_line, raw_gap, gap2d, optimize_gap_single, optimize_gap, and the alias indirect_gap) are removed. optimize_energy (get_gap, get_bandwidth) refuses a non-Hermitian Hamiltonian (input-kinds-6). Honeycomb, imbalance 0.5, Rashba 0.3, Zeeman (0.3,0.05,0.1): onsite -0.21864 (electron pocket) 0.484 before, 0 now, dense and sparse; -0.22564 0.491 to 0; +0.26842 (hole pocket) 0.484 to 0; Zeeman (0.2,0.05,0.1) with -0.2925 0.608 to 0; robust=False on the pocket at -0.3, 0.024 to 0. Seventeen gapped or gapless cases (graphene, Kane-Mele, Rashba, s-wave and d-wave, diamond, bichain, 1D metal, bandwidth) are bit for bit; a zero level of a finite cluster gives 0.0 instead of 9e-19.

After the review: The reviewer is right. get_gap(robust=False) on a sparse Hamiltonian now raises NotImplementedError. The message points to robust=True, or to h.get_dense() for a small Hamiltonian. The docstring of optimize_energy says the same. I tried first to keep the local search, by minimizing the continuous |E| nearest to zero, and it is not reliable: on 24 small-pocket metals it stops at 3e-3 to 1e-2 in 4 of them, inside the pocket. The sparse search has no band index, so I found no cheap correct local search. 0d Hamiltonians have no search and are not refused. I took 8 random 8-band honeycomb supercells with three metals each, 24 in all. Sparse with robust=False gave a nonzero gap in 14 of them, for example 2.2e-2, 1.6e-2, 1.4e-2 and 1.2e-2. Dense with robust=False gives 0 in all 24. Sparse with robust=False is refused now. Sparse with the default robust=True gave 0 on the 4 metals that ran before the 200 s cap, and 0.4540 on the one insulator, equal to dense. The default was not changed.

### invariances-4. get_rkky(mode='LR', R=, ii=, jj=) puts site ii in the cell R and not site jj, so between different sublattices it gives the coupling of another pair of sites

`chitk/magneticresponse.py`, wrong number. Verdict: same case as another finding, see there.

Case: h=geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(0.2); h.get_rkky(mode='LR',R=R,ii=0,jj=1,T=0.3,nk=10) for R=[0,0,0],[-1,0,0],[0,1,0],[1,0,0].

Measured: Site 1 at R=[0,0,0], [-1,0,0] and [0,1,0] is a first neighbor of site 0 (distance 1), so the three couplings must be equal by C3. The code gives -0.033423, -0.000623 and -0.000623, and it gives the first-neighbor value -0.033423 for R=[1,0,0], where the distance is 2.646. A double sum over the eigenstates in numpy with the documented formula gives -0.033423 for the three first neighbors and -0.000623 for R=[1,0,0]; evaluated at -R it agrees with the code to all printed digits.

Repair: The same case as route-agreement-4, repaired there. 

### kernels-1. The optical conductivity with integration='qtci' loses a small Fermi pocket: the Drude peak of weakly doped graphene comes out 40 to 900 times too small, with no notice

`conductivitytk/kubosimplex.py`, wrong number. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); h.shift_fermi(-0.03); h.get_optical_conductivity(energies=[0.,0.05,0.1],T=0.001,delta=0.01,nk=512 or 1024,integration='qtci')[1][:,0,0]. Also with interband=False, with tolerance=1e-8, and with T at its default and delta=0.002. Also geometry.triangular_lattice().get_hamiltonian(has_spin=False) with shift_fermi(-5.9885), T=0.0005, delta=0.01, nk=512, energies=[0.].

Measured: Honeycomb, w=0, nk=512: qtci 0.0133, triangle on the same mesh 0.578. nk=1024: qtci 0.0133 (the same with tolerance=1e-8), triangle 0.511. At w=0.05 and nk=512, qtci gives 0.0402-0.0759j and triangle 0.0619+0.0327j. Default T, delta=0.002, nk=512: qtci 0.0027, triangle 2.453. interband=False: qtci 0.0573 against triangle 0.5647 at nk=512, and 0.2513 against 0.4978 at nk=1024. Triangular lattice near the band top: qtci 0.0, triangle 0.2207. With the pruning switched off, the honeycomb calls with both terms agree with triangle to all printed digits, but the interband=False case and the triangular lattice near the band top stay wrong. A larger pocket (mu=0.1, nk=1024) gives qtci 1.557 against the analytic 1.592, and the massive honeycomb with mu 0.005 to 0.03 above the band edge at T=0.002 agrees with triangle.

Repair: kubosimplex.sigma_qtci interpolates only smooth fields: first the band energies (centred, one per set of bands degenerate at every k-point), then the multiplet-averaged velocity products of the pairs that have an occupation factor on the FINE mesh. The factor (f_n-f_m)/(E_m-E_n) or -df/dE is formed on the fine mesh. With a Fermi surface the energies are interpolated again with tolerance*max(T/width,1/n). Docstrings and guide follow. doped graphene mu=0.03, T=0.001, delta=0.01, nk=512: before sigma_xx(0)=0.0133 (0.057 with interband=False), after equal to triangle (0.578, 0.565) within 1e-3 relative. Cases that worked keep their numbers within the interpolation tolerance, NOT to roundoff: difference against triangle 9.7e-8 (before 5.4e-7), 3.9e-8 (2.4e-7), 5.0e-6 (5.6e-6), 9.9e-5 (2.1e-4 at delta=1e-3).

### mean-field-1. The convergence check ignores the bonds that the guess does not hold, so a loop started from an onsite guess can stop after one pass and be marked converged

`scftk/densitydensity.py`, wrong number. Verdict: confirmed.

Case: h = geometry.chain().get_hamiltonian(tij=[1.0,0.6]); h.get_mean_field_hamiltonian(J1=2.0, mf=np.zeros((2,2),dtype=complex), nk=24, filling=0.3, tol=1e-6, return_total_energy=True). Reference: the same call with mf={d: np.zeros((2,2),dtype=complex) for d in h.get_dict()}. Second case: the same chain with has_spin=False, scftk.densitydensity.Vinteraction(h, V1=2.0, constraints=['no_charge'], nk=24, filling=0.3, tol=1e-6), with the two guesses. Paired case: geometry.chain().get_hamiltonian(tij=[1.0,0.5]) with setup_nambu_spinor(), VJinteraction(J1=2.0, nk=24, filling=0.3, tol=1e-6).

Measured: J1 case: the onsite guess gives converged=True after 0 iterations, E=-0.914197 and first-neighbor hopping 1.183241; the guess on every direction gives E=-0.957185 and 1.248193. Restarting from the returned mean field moves the energy from -0.914197 to -0.957185. integration='kpm': -0.916941 against -0.957041. use_jax=True from the onsite guess gives the right -0.957188. Spinless V1 case: -0.463622 (hopping 1.244321) against -0.492281 (1.330924). Paired case: -0.870487 after 0 iterations against -0.944226. Square lattice, tij=[1.0,-0.3], J1=1.5, filling 0.4, nk=16, T=0.02: -1.905473 against -1.906535.

Repair: diff_mf of scftk/densitydensity.py loops over the directions that either mean field holds and takes a missing one as zero, for the plain, KPM and exchange loops; the comment of the random guess in spinspin.py follows. DenseStart.diff_correction read, its start holds every direction so it needs nothing chain t1=1,t2=0.6, onsite zero guess, V1=2 without Hartree, T=0.02: hopping 1.2502 before (0 iterations, converged), 1.352594 after, the closed scalar loop gives 1.352594; KPM 1.2576 before, within 3e-3 after; J1=2: 1.18765 before, 1.248300 after. Loops whose guess holds every direction, or whose onsite part moves first, keep their iterates bit for bit

### responses-1. The static response with delta=0 loses the Fermi-surface term of the degenerate pairs: zero on the pair route, NaN on the site grid, zero on the device

`chitk/pairchi.py`, wrong number. Verdict: confirmed.

Case: def state(b): h = geometry.chain().get_hamiltonian(); h.add_onsite(0.4); h.add_exchange([0.,0.,0.3+b]); return h.get_mean_field_hamiltonian(U=2., V1=0.4, mf='ferro', nk=20, T=0.1, tol=1e-11, fermi=0.). Call: state(0.).get_spinchi_full(q=[0.,0.,0.], energies=[0.], delta=0.)[1][0][2,2]. Same with V1=0.4 alone, and with U=2. alone. Site route on the bare response: chain with onsite 0.4, exchange [0.1,0.2,0.3], rashba 0.2, get_chi(q=[0.,0.,0.], energies=[0.], delta=0., T=0.1, nk=20); and get_densitychi_RPA of the same call under gpu.set_gpu(True) with chi_prec='double'.

Measured: U=2, V1=0.4: zz = 0.0 at delta=0 and -0.337116683 at delta=1e-9; the finite difference of the converged loop is -0.337116786. V1=0.4 alone: 0.0 against -0.131899650 (finite difference -0.131899647). h.get_transverse_spinchi(delta=0.) is 0.0 as well. U=2 alone, CPU site route: NaN at delta=0, -0.237611089 at 1e-9 (finite difference -0.237611070); the same call on the device returns 0.0. Bare get_chi at q=0: NaN on the CPU, -0.323459614 at delta=1e-12; the density response on the device gives -2e-33. localspinchi.bare_spin_chi on the U=2 state: 0.0 against -0.122263044. At q=0.25 on the mesh the pairs cancel on this state and delta=0 is right (-0.295636617 on both).

Repair: The limit delta -> 0 of the degenerate pairs is taken in one place: gridchi.degenerate_factor (f' at delta=0), gridchi.contributing_pairs (the mask) and gridchi.lindhard_terms (f' at omega=0, zero elsewhere), used by gridchi, pairchi, localspinchi, with chijax._denominators on the device (pairchijax uses it too) and chiAB.lindhard_pair/_resolvent for the numba kernel of ij_mode='accelerated'. The copies _pair_factors, _occupations and pair_survivors of chijax were removed. One-site square metal in a field, T=0.1, nk=8, q=0, w=0, delta=0: NaN on the CPU site grid and accelerated kernel, 0 on the pair route, localspinchi and the device; now the mesh sum of f' to 1e-12 on all of them. At delta>0 191 of 200 arrays (all CPU routes, Mermin and Nambu included) are bit for bit, the jax ones agree to 5e-16.

### responses-2. The kernels of the magnon Chern routes ignore the k-mesh of the mean-field loop: the Goldstone mode gets a gap and the magnon energies are off

`chitk/kernelchern.py`, wrong number. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(); H = h.get_mean_field_hamiltonian(U=4., filling=0.5, mf='antiferro', nk=nk, tol=1e-10) for nk = 3, 4, 5, 7; K = kernelchern.spin_rpa_kernel(H) against kernelchern.spin_rpa_kernel(H, nk=nk); kernelchern.kernel_modes(K, q, (1e-3, 1.2))[0] at q=[0,0,0] and q=[0.05,0.02,0]; reference H.get_magnon_energies(q=q).

Measured: q=0, default call: a mode at 0.20179 for the loop at nk=3 and at 0.05945 for nk=5, where the magnon is gapless (time-dependent Hartree-Fock 9e-6, and no zero in the window with nk=h.nk). q=[0.05,0.02,0]: default 0.314505, 0.202753, 0.249307, 0.241982 for nk=3, 4, 5, 7; with nk=h.nk 0.254921, 0.231738, 0.245058, 0.242062, equal to the TDHF energies to all printed digits. So the default is off by 23% at nk=3 and 12% at nk=4.

Repair: nk=None is the default of kernelchern.spin_rpa_kernel and of responsewinding.bare_spin_chi_complex, spin_kernel and spin_response_chern, and is the mesh of the mean-field loop (channelchi.spin_vertex_nk, own_nk). With the vertex of the loop another mesh is refused by loop_nk; the bond-only spinon saddle, a vertex V given by the caller and the bare bubble keep an nk given. moment_rpa_kernel keeps its nk=10. Honeycomb antiferromagnet U=4 converged at nk=3: smallest eigenvalue of K(q=0, w=1e-7) 2.5e-2 before, below 1e-8 now; the magnon at q=[0.05,0.02,0] 0.3145 before, 0.2549 now, the TDHF energy. Same numbers when nk is the mesh of the loop.

### route-agreement-1. A normal Nambu lead with Rashba or Haldane hopping is taken as superconducting in every k-slice of a 2D junction: didv raises, and the slice alone gives a wrong conductance

`transporttk/didv.py`, wrong number. Verdict: confirmed.

Case: g=geometry.square_lattice(); h=g.get_hamiltonian(); h.add_onsite(0.7); h.add_rashba(0.2); n=h.copy(); n.turn_nambu(); s=h.copy(); s.add_swave(0.3); HT=heterostructures.build(n,s); HT.set_coupling(0.5); HT.delta=1e-4; (a) HT.didv(energy=0.15,imode="grid",nk=12); (b) HT.generate(0.2).didv(energy=0.15); (c) the same with build(n,n); (d) honeycomb lattice with add_haldane(0.1) in place of the Rashba. Also with the two leads exchanged.

Measured: (a) ValueError 'the normal-lead reflection matrix needs one of the two leads to be normal, and both of them are superconducting' (builder.py line 179); expected 0.412581. (b) 0.266976, expected 0.382642. (c) the same ValueError; the same junction without Nambu gives 0.783703. (d) ValueError; expected 0.139377. In the slice at k=0.2 the anomalous part has electron-hole blocks 0.0 and hole-hole block 0.761. Without Rashba didv gives 0.404015, equal to the hand sum.

Repair: src/pyqula/sctk/extract.py: get_anomalous_hamiltonian reads the electron-hole blocks of every hopping (extract_anomalous_dict) and sets the other two to zero, instead of rebuilding the Nambu matrix from the electron block at the same k. didv, builder, central.py, peierls.py and the Keldysh frozen lead inherit it. The 1e-6 threshold of is_zero is kept square lattice, Rashba 0.2, 2D N-S (grid, nk=12): ValueError -> 0.412581; slice k=0.2 N-S 0.266976 -> 0.382642, S-N 0.447946 -> 0.382642; N-N in Nambu form ValueError -> 0.783703, equal to the junction without Nambu; Haldane ValueError -> 0.139377; add_peierls on the normal Nambu slice raised, runs now. Without Rashba every number is bit for bit the same

### route-agreement-2. get_dos(mode="adaptive") at its defaults is wrong by order one, beyond its own target error, with no warning

`dostk/adaptivedos.py`, wrong number. Verdict: confirmed.

Case: h=geometry.chain().get_hamiltonian(has_spin=False); h.get_dos(energies=[0.5],mode="adaptive"); h.get_dos(energies=[1.3],mode="adaptive"); h.get_dos(energies=np.linspace(-2.5,2.5,2001),mode="adaptive"); the same with delta=0.03 and delta=0.1.

Measured: E=0.5: 0.85573, exact 0.16437. E=1.3: 0.04737, exact 0.20942. On the 2001 energies the maximum difference is 0.982 and the relative rms 0.86, while the integral is 0.99576. With delta=0.03: 0.3196 at E=0.5 and relative rms 0.32. With delta=0.1: relative rms 0.027. The documented target is error=1e-1. In 2D (honeycomb, delta=0.03 and 0.1) it agrees to better than 1%.

Repair: adaptive_dos has no cap from nk: up to 10^4 intervals in 1d, started from 32 panels, and in the inner integral of 2d; 32 intervals in the outer one of 2d. error= is relative to the DOS (with an operator to the weighted and the total DOS together), and a ValueError is raised when the target is not reached. Example 2d/dos_graphene takes delta=3e-2, guide page bands-and-dos updated chain at the default, E=0.5: 0.85573 before, 0.164372 now (exact to 3e-9), 2001 energies to 1.2e-8. Cost: 0.03 s to about 0.1 s at one energy, 2.3 s for 2001 energies. 2d honeycomb delta=0.03, 200 energies: 1.5e-6 relative, 24 to 37 s; at delta=0.01 it did not end in 170 s, so there the call is slow or refused

After the review: The review finding holds: the cost in the docstring of adaptive_dos was wrong. I corrected the docstring in src/pyqula/dostk/adaptivedos.py and the paragraph on mode="adaptive" in documentation/guide/bands-and-dos.md, both from measurements. I did not loosen the inner target, since the measurement shows it saves almost nothing. No executable line changed in this pass, so every number of the repair stays bit for bit. Docstring before: honeycomb at delta=0.1 in 8e4 diagonalizations and 10 s. Measured at delta=0.1, 31 energies over the whole band: honeycomb 1.41e5 diagonalizations, 17 to 22 s; square lattice 6.29e5, 79 s. At delta=0.03, 200 energies: honeycomb in [-0.5,0.5] 2.6e5 and 39 s, and over the whole band it did not end before the 200 s cap. The square lattice at delta=0.05 did not end before the cap either. All times are with 2 threads on a shared machine, so they are only a guide; the counts are exact. Loosening on the square lattice at delta=0.1: inner target 0.5 in place of 0.1 gives 5.80e5 in place of 6.29e5 diagonalizations (8 percent less), with a norm error of 1.1e-6 in place of 2.4e-7. Inner and outer target both 0.8 gives 4.12e5 (1.5 times less) at 1.6e-6, and on the honeycomb 6.7e4 (2.1 times less) at 1.4e-6. The gk15 rule at 0.8 gives 4.20e5. So the result stays about five orders below the target anyway: the scipy estimate is pessimistic and drops by orders of magnitude at each subdivision.

### route-agreement-3. rkky_map(mode="pm") stores couplings at the wrong positions on a lattice with several sites or in 2D

`rkky.py`, wrong number. Verdict: confirmed.

Case: h=geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); h.add_onsite(0.3); rkky.rkky_map(h,n=1,mode="pm",nk=2,fsuper=6)

Measured: At (-0.5,0.866), |r|=1: -0.000880, correct -0.038898. At (2.5,0.866), |r|=2.646: -0.038898, correct -0.000880. At (3,0) and (-3,0): 0.002980, correct 0.000590. At (4,0): -0.014217, correct -0.001304. The three first neighbors do not have the same coupling.

Repair: rkky_map(mode='pm') computes the pair whose separation it stores: site ii in the cell d (signed) and the reference site in the cell at the origin, with the position brought back into the supercell by its periodicity. chitk/pmrkky.explicit_rkky (h.get_rkky(mode='pm')) raises ValueError when ri or rj is on no site of the cell, where it returned -0.0. The unknown-mode message of rkky_map names 'pm' too. Honeycomb, onsite 0.3, n=1, nk=2, fsuper=6: r=1 at (-0.5,0.866) -0.000880 before, -0.038898 now; (3,0) 0.002980 to 0.000590; (4,0) -0.014217 to -0.001304. Chain and square lattice with one site keep their numbers to 1e-12 (roundoff of the energy difference).

### route-agreement-4. get_rkky(mode="LR",R=,ii=,jj=) puts R on the site ii, against its docstring

`chitk/magneticresponse.py`, wrong number. Verdict: confirmed.

Case: h=geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); h.add_onsite(0.3); h.get_rkky(mode="LR",R=[1,0,0],ii=1,jj=0,nk=12,T=0.3)

Measured: -0.00057955. By the docstring this pair is at distance 1.0 and the coupling is -0.03225505, which the code returns for R=[-1,0,0].

Repair: The docstring of rkky_generator and the guide entry h.get_rkky() say what the formula and the code do: site ii is in the cell at R and site jj in the cell at the origin. No number moves. Also invariances-4. no number changed

### speed-interacting-1. minimize_energy stops at the poles of the spin angles, so an antiferromagnet in a field along z comes out as the collinear state with no magnetization

`classicalspin.py`, wrong number. Verdict: confirmed.

Case: g = geometry.square_lattice().get_supercell(L); sm = classicalspin.SpinModel(g); sm.add_heisenberg(Jij=[1.0]); sm.add_field([0.,0.,h]); np.random.seed(s); sm.minimize_energy(tries=10, verbose=False), in this order, for L=4 and 6, h=0.1 and 0.5, s=0..19. One start: classicalspin.minimize_energy(sm,theta0=th,phi0=ph) with rng=np.random.default_rng(s); th=rng.random(n)*np.pi; ph=rng.random(n)*2*np.pi, s=0..19.

Measured: Default call (tries=10), seeds s=0..19: L=4 h=0.1 is wrong for s=2,6,9,10,17 and L=4 h=0.5 for s=6,18,19, 8 of 80 calls over the four cases (none of 20 at L=6 for h=0.1 and for h=0.5 with this seed order; with the seed set before the SpinModel is built, seeds 5 and 6 at h=0.1 and 5 at h=0.5 are wrong at L=6). The wrong calls give E/N=-4.0000000 and mz=0, against the exact canted state E/N=-4-h^2/32 (-4.0003125 and -4.0078125) with mz=-h/16 (-0.00625 and -0.03125). In the wrong states checked with the hand-made Hessian every spin has |mz|=1, the torque is below 5e-6 and the lowest tangent eigenvalue is -0.0006 at h=0.1 and -0.0156 at h=0.5, so it is a saddle and not a local minimum. One start: wrong in 17 of 20 at L=4 h=0.5, 13 of 20 at L=4 for h=2 and h=0.1, 15 of 20 at L=8 h=0.5, 10 of 20 at L=8 h=2. L-BFGS on the Cartesian spins from the same starts: 0 of 20 in every case, except 1 of 20 at L=8 h=2 with gtol=1e-5 (an early stop, 6.5e-3 too high), which is gone with gtol=1e-7 and 1e-9.

Repair: SpinModel.minimize_energy: tries=None by default, 30 starts, 10 with calle and 1 when both starting angles are given. 6x6 square cell with a Dzyaloshinskii-Moriya coupling: the lowest state in 12 of 12 seeds in both versions, 1.0 s against 1.7 s per call.

After the review: Both review problems hold and are repaired. (1) Early stop: energy_unnormalized in src/pyqula/classicalspin.py now adds scale*sum_i(|x_i|^2-1)^2, with scale the largest coupling or field of the model. The energy depends only on the directions and this term only on the lengths, so no minimum moves and |x_i| stays at 1 (to 5e-8). gtol is tol*scale, so the stop does not depend on the units of the couplings. The docstring says so, and also that a run can end when the energy cannot go down any more within its rounding. (2) A new test checks the torque from b and j on the 12-spin DM chain. Single starts with torque above 1e-3 (in units of the largest coupling), before this fix / now. DM chain of 12 spins, field 0.05: 23 of 60 / 0. Field 0.01: 19 of 40 / 0. 20 spins: 26 of 40 / 0. 30 spins: 9 of 12 / 0. Chain with all couplings times 1e-3: 18 of 20 / 0 (the base tree fails 20 of 20 there). Times 1e3: 2 of 20 / 0. One site in a field of 50: 4 of 20 / 0. The largest torque is now 6.3e-7, and every start on these chains reaches the same energy. The antiferromagnet with field along z has 0 of 80 default calls wrong (L=4,6, h=0.1,0.5), to 4e-12. The 120-degree state, a single spin in a field and one calle run agree with the base tree to its own convergence.

### speed-single-particle-10. get_multi_fermi_surface of any supercell sums only 20 states per k-point, so the maps away from the middle of the energy list lose almost all their weight

`fermisurface.py`, wrong number. Verdict: confirmed.

Case: g = geometry.honeycomb_lattice(); h = g.get_hamiltonian(has_spin=False); hs = h.get_supercell(5) (50 orbitals, sparse); hs.get_multi_fermi_surface(energies=[-2,-1,0,1,2],nk=6,delta=0.1,reciprocal=False,write=False)[:,2].sum(axis=1). For the QPI: h.get_supercell(4), get_qpi(mode="pm",energies=[-2,0,2],nk=6,nsuper=1,write=False).

Measured: Weight summed over the 36 k-points at E=-2,-1,0,1,2. Sparse supercell: 31.96, 1099.97, 169.73, 1273.40, 45.91. The same Hamiltonian after get_dense(): 855.35, 1364.78, 201.58, 1364.78, 855.35. So the map at |E|=2 is 19 to 27 times too small, it is not symmetric in E, and even E=0 is 16% low (also with energies=[0.]). numw=49 gives the dense numbers. h.get_qpi(mode="pm"), QPI summed over q at E=-2,0,2: sparse 18844, 13015, 28243; dense 300700, 14981, 300700.

Repair: fermi_surface_generator (get_multi_fermi_surface, get_qpi(mode=pm)) computes every state unless numw is given (numw=None is the default). With numw, and in h.get_fermi_surface(mode=lowest), the number of states is doubled until they reach 10 delta past the energies (new algebra.window_eigh). Sibling repaired: h.get_multildos has num_bands=None (every state) instead of 20, the same window rule when num_bands is given on a sparse Hamiltonian, and its maps are accumulated k-point by k-point instead of storing every state. The unused bandstructure.smalleig is removed. examples/2d/fermi_surface_tbg passes numw=20 honeycomb supercell 5x5, energies -2,-1,0,1,2: 31.96, 1099.97, 169.73, 1273.40, 45.91 before, 855.35, 1364.78, 201.58, 1364.78, 855.35 after, equal to the dense form. get_qpi(mode=pm) of the 4x4 cell: 18844, 13015, 28243 before, 300700, 14981, 300700 after. Dense Hamiltonians keep their numbers: get_multildos to 2e-16, get_multi_fermi_surface is unchanged code

After the review: The reviewer's problem holds. h.get_multildos(projection='atomic', num_bands=...) took the states nearest to zero energy, with no window check. It now follows the same rule as projection='TB': on a sparse Hamiltonian, the states nearest to the middle of energies, doubled until they reach 10 delta past the energies; on a dense Hamiltonian, every state. The window goes through a new keyword reach= of get_eigenvectors (src/pyqula/htk/eigenvectors.py), which calls algebra.window_eigh, so the refusal of a non-Hermitian H(k) stays. h.get_ldos(projection='atomic', num_bands=...) had the same defect and has the same repair. h.get_density refuses num_bands with a ValueError, because it sums every state below the energy. The num_bands entry of the reference is now true for both projections, so I did not change its text. Honeycomb 4x4 supercell, delta=0.05, nk=3, nrep=1, num_bands=6, map summed over the grid. Spinless, energies=[2.0]: 1.255 before, 184.565 after, 187.339 with every state (1.5% of tails missing, the same as TB: 7.879 against 7.997). Spinful at 2.0: 0.907 before, 369.130 after, 374.678 exact. Spinful at -0.5 and 0.5: 180.2 and 358.5 before, 366.0 and 370.6 after, 383.3 exact. h.get_ldos(e=2.0) atomic gives the same spinful numbers. get_density(e=2.0, num_bands=6) returned 140.6 where every state gives 1291.0, and is now refused. Without num_bands the printed sums and sums of squares of the maps do not change in any digit.

### speed-single-particle-11. The LDOS and QPI of get_qpi_impurity depend on num_waves and miss up to 39% of the weight, while the documentation says that num_waves only costs time

`qpitk/ldosmap.py`, wrong number. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(); h.get_qpi_impurity(nsuper=5,impurities=[{"index":0,"onsite":1.0}],energies=0.0,delta=0.05,nk=2,write=False) with the default num_waves=20 and with num_waves=10, 30, 40, 60, 99; the same with nsuper=8, energies=0.3.

Measured: Sum of ldos_r over the sites, nsuper=5, exact 1.63206: num_waves=10 gives 0.98883 (39% low), 20 (default) 1.57893 (3.3% low), 30 gives 1.41425, 40 gives 1.59895, 60 gives 1.54036, 99 gives 1.63206. With num_waves=10 the largest QPI away from q=0 is 0.02345 against 0.00970. nsuper=8 at E=0.3 with the defaults: 13.827 against 14.989 (7.8% low), and up to 0.0100 on a site where the largest LDOS is 0.125. margin=40 reaches the whole spectrum here and gives the exact numbers to 6e-17.

Repair: the LDOS of get_qpi_impurity is summed over every eigenstate, from one batched dense diagonalization per k-point (qpitk/ldosmap.real_space_ldos). _eigenstates_for_energy_window and the keywords num_waves, margin and gap_tol are removed, since they have no meaning left. Docstrings, reference entry, qpi.md, the figure script (same numbers, it took every state), the example and the source cell of the notebook 07_qpi_maps follow honeycomb nsuper=5, onsite 1.0, E=0, delta=0.05, nk=2, sum of the LDOS 1.57893 (0.98883 at num_waves=10) before, 1.63206 after, the exact value; nsuper=8, E=0.3: 13.827 before, 14.989 after. Equal to the old code with every state kept to 9e-14 for values of 30, also with several energies and for a superconductor

### state-and-caches-1. get_dos(mode="adaptive") stops at 3 subintervals without reaching error=, and returns a DOS up to 2.75 times off with no notice

`dostk/adaptivedos.py`, wrong number. Verdict: same case as another finding, see there.

Case: h = geometry.chain().get_hamiltonian(has_spin=False); h.get_dos(energies=np.array([-1.5,-0.5,0.,1.]), delta=0.02, mode="adaptive"), also with error=1e-4, nk=300 and nk=3000. 2D: geometry.square_lattice().get_hamiltonian(has_spin=False,tij=[s]), energies=s*[-3.3,-1,0.5,2], delta=0.02*s, s=1e-3, 1, 1e3.

Measured: Chain, defaults: 0.0938, 0.4525, 0.1597, 0.0948. Same with error=0.1 and error=1e-4. nk=300: 0.2464, 0.1977, 0.1592, 0.1785. nk=3000: 0.2405, 0.1644, 0.1591, 0.1838. quad_vec called with the same integrand and limit=3 reports success=False, 'Target precision not reached.', error estimate 1.03 for a target of 0.1. Chain at delta=0.05: 0.1848, 0.2227, 0.1590, 0.1619 against 0.2398, 0.1643, 0.1591, 0.1836. Square lattice: 0.0758, 0.1138, 0.1351, 0.0795 at s=1 and s=1e-3 (DOS times s), and 0.1362, 0.1296, 0.1931, 0.2445 at s=1e3.

Repair: adaptive_dos has no cap from nk: up to 10^4 intervals in 1d, started from 32 panels, and in the inner integral of 2d; 32 intervals in the outer one of 2d. error= is relative to the DOS (with an operator to the weighted and the total DOS together), and a ValueError is raised when the target is not reached. Example 2d/dos_graphene takes delta=3e-2, guide page bands-and-dos updated chain at the default, E=0.5: 0.85573 before, 0.164372 now (exact to 3e-9), 2001 energies to 1.2e-8. Cost: 0.03 s to about 0.1 s at one energy, 2.3 s for 2001 energies. 2d honeycomb delta=0.03, 200 energies: 1.5e-6 relative, 24 to 37 s; at delta=0.01 it did not end in 170 s, so there the call is slow or refused

### state-and-caches-2. The time-reversal test compares a squared norm with an absolute 1e-7, so a Chern insulator written in small energy units gets a Z2 index

`htk/symmetry.py`, wrong number. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False, tij=[s]); h.add_haldane(0.05*s); h.has_time_reversal_symmetry(); h.get_topological_invariant(nk=20); h.get_chern(nk=20), for s=1 and s=1e-3. The same with has_spin=True and add_haldane(0.02*s).

Measured: Spinless, t2=0.05: s=1 gives TRS False and invariant 1. s=1e-3 gives TRS True and invariant -1. Spinful, t2=0.02: s=1 gives False and 2, s=1e-3 gives True and 1.

Repair: has_time_reversal_symmetry compares the largest element of H - T H T^-1 with 1e-10 times the largest element of H without its trace, plus 10 times the noise h.matrix_error. A mean-field loop writes its tol there (record_loop_state(h,tol), the Kondo and Anderson loops), a wannier hr file 1e-6 for its six decimals, None otherwise. It is an energy: a*h scales it and h1+h2 adds it. The a2<1e-14 test of _remove_pairing_phase is a2==0. MultiHopping.is_hermitian is left as it is, it was only read spinless Haldane t2=0.05t at t=1e-3: get_topological_invariant -1 before, the Chern number now, as at t=1. A Kane-Mele mean field U=1.5 at tol=1e-3 counts as time-reversal symmetric, before it was called broken

After the review: The review holds. A loop now writes h.matrix_error = loop_error(tol) = 10*tol, a new function of scftk/superscf.py used by record_loop_state and by the Kondo and Anderson loops. has_time_reversal_symmetry still allows 10 times matrix_error, so 100 tol after a loop, and the limit of the Wannier files stays at 1e-5. I did not take the contraction estimate, since it has no meaning for the Krylov, Broyden and Newton solvers, nor for a loop that stops at its first iteration. Kane-Mele 0.1, nk=4, antiferro guess, residual of H-THT^-1 over tol: 1.1 at U=1.5, 14 at 2.7, 20 at 2.75, 32 at 2.8 and 74 at 2.85 for tol=1e-5; 14, 19 and 31 at U=2.7, 2.75 and 2.8 for tol=1e-9. All are inside the limit of 100 now. The invariant at U=2.7, tol=1e-9 is -1 (0 in the reviewed tree). The other U and tol were checked through the residual, not by running the invariant. The KPM loop (31 at U=2.8) and the jax loop (7) are recognized too.

### state-and-caches-3. add_pairing drops every pairing between cells whose amplitude is at or below 1e-4, so a p-wave or d-wave superconductor becomes a normal metal in silence

`superconductivity.py`, wrong number. Verdict: same case as another finding, see there.

Case: h = geometry.chain().get_hamiltonian(); h.add_onsite(0.5); hn = h.copy(); hn.setup_nambu_spinor(); h.add_pairing(delta=d,mode="px"); heterostructures.build(hn,h).didv(energy=0.2*d,delta=1e-4*d), for d=1e-2, 2e-4, 1e-4, 5e-5. Square lattice: h.add_onsite(1.); h.add_pairing(delta=d,mode="extended_swave"); h.get_gap().

Measured: dI/dV inside the gap: 4.000 at d=1e-2 and 2e-4, 2.000 at d=1e-4 and 5e-5. Largest pairing element over delta: 1 at d=1e-2 and 2e-4, 0 at d=1e-4 and 5e-5. Extended s-wave: gap/delta = 2.0 at d=1e-2 and 2e-4, and 0.0 at 9e-5 and 5e-5. The dx2y2 pairing block of H(k) at k=(0.5,0) over delta is 4 at d=1e-2 and 0 at d=1e-4 and 5e-5.

Repair: superconductivity.add_pairing_to_hamiltonian adds every block between cells that has a paired bond. multicell gets one helper, _above_roundoff, that drops a hopping only below 1e-13 of the largest entry of the Hamiltonian, and collect_hopping (was 1e-6), hk_gen (was a sum of 1e-7) and get_hopping_dict (was 1e-7) use it. sctk/fastdeltaud.updn_block has no cut any more. Square lattice, extended_swave, D(k)/delta at delta=1e-4, 1e-6 and 1e-8: 0 before, 1.8687 after, equal to 2cos kx+2cos ky. Honeycomb superfluid weight with everything in units s=1e-3, D/s: (-0.3815, 0.1007) before, (0.09991, 0.09991) after. Third-neighbor normal hopping 5e-7 survives add_pairing. Unchanged: 12 modes on 5 lattices plus a 3x3 supercell at delta=0.1, bit for bit, but dxy and nodal_fwave on lattices where they vanish, which move by at most 4.3e-17.

### state-and-caches-4. The partly filled level is recognized with absolute tolerances of 1e-12, so set_filling and its readouts give the wrong charge and moment when t is of the order of 1000 (meV)

`temperaturetk/occupations.py`, wrong number. Verdict: confirmed.

Case: h = geometry.triangular_lattice().get_hamiltonian(tij=[s]); h.add_zeeman([0,0,0.5*s]); h.set_filling(0.31,nk=12); h.get_filling(nk=12); h.get_vev(nk=12)[0]/2; h.get_magnetization(nk=12)[0,2], for s=1, 10, 30, 100, 300, 1000, 2700.

Measured: s=1 to 300: filling 0.31, charge per state 0.31, mz=-0.237519. s=1000: get_filling 0.32856, charge 0.31, mz=-0.237519. s=2700: get_filling 0.3125, charge 0.35243, mz=-0.197917. Second case, honeycomb_lattice().get_supercell(2) made 0D with g.dimensionality=0, set_filling(0.3): get_filling 0.3 at s=1 and 1000, and 0.25 with a charge of 0.3125 from get_vev at s=2700. On a honeycomb mesh the effect depends on the rounding.

Repair: temperaturetk/occupations.py: SNAP_TOL, CHECK_WINDOW and the window floor are multiplied by max|es|, the step of the check too, and LoopOccupations keeps the snap energy of its loop. Triangular lattice, field 0.5t, filling 0.31, nk=12, t=2700: get_filling 0.3125 to 0.31, charge per state 0.3524 to 0.31, mz -0.1979 to -0.2375185, equal to t=1; right from t=1e-3 to 1e5. At t=1 the numbers are the same bit for bit.

After the review: The review point holds and is repaired. In build_occupations (temperaturetk/occupations.py) the energy scale of the tolerances is now max(1, max|es|), so the old absolute tolerances are the floor. The special case of a spectrum with every level at zero is gone, since the floor covers it. The comment on the constants says why the floor is there. Scan of 105 cases: chain (0.35, nk=10), triangular (0.31, nk=12) and honeycomb (0.31, nk=9) lattices, t=1 to 1e-4, onsite 0 to 251.3. Wrong in 19 cases before this step, in 0 now, with errors at 1e-16. Chain with t=1e-3 and onsite 37.7: get_filling 0.5 to 0.35, charge per state 0.40 to 0.35. The triangular lattice in a field 0.5t still gives 0.31, 0.31 and -0.2375185 at t=1e-3, 1, 1e3, 2700 and 1e5. A chain with onsite up to 1e5 gives 0.35, as on base.

### state-and-caches-5. get_supercell divides h.nk but keeps h.filling_nk of the unit cell, so the supercell of a Hamiltonian after set_filling holds another charge

`htk/supercell.py`, wrong number. Verdict: confirmed.

Case: h = geometry.chain().get_hamiltonian(has_spin=False); h.set_filling(0.35,nk=10); hs = h.get_supercell(2); np.sum(hs.get_vev(nk=5))/2. Also (filling, nk, n) = (0.25,10,2), (0.3,8,2), (0.3,12,3).

Measured: Charge per site of the supercell: 0.300000 for a filling of 0.35, 0.300000 for 0.25, 0.350000 for 0.3 with nk=8, 0.333333 for 0.3 with nk=12 and n=3. The trace of get_density_matrix(nk=5) and get_filling(nk=5) of the first case also give 0.3. h.get_supercell([[2]]) gives the same 0.3. hs.filling_nk is 10.

Repair: htk/supercell.py set_supercell_nk divides h.filling_nk by the repetitions as it does h.nk, also when h has no nk, and drops h.filling and h.filling_nk where the mesh does not divide, for a non-diagonal matrix, a ribbon and a film. Spinless chain, charge per site of the supercell for (filling,nk,n): (0.35,10,2) 0.30 to 0.35, (0.25,10,2) 0.30 to 0.25, (0.3,8,2) 0.35 to 0.30, (0.3,12,3) 0.333 to 0.30. Unit cells keep their numbers bit for bit.

### state-and-caches-6. a*h of a mean-field Hamiltonian scales the hoppings and not the interaction it carries, so its magnons lose the Goldstone mode

`algebratk/hamiltonianalgebra.py`, wrong number. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian().get_mean_field_hamiltonian(U=4.,filling=0.5,nk=6,mf="antiferro"); h2 = 1000.*h; h2.get_magnon_energies(nk=6)[0]/1000; h2.get_goldstone_residual(nk=6).

Measured: Lowest magnon energy in units of t: 0 for h (residual imaginary part 3e-3), 2.6864 for 1000*h, 2.10 for 2*h. Goldstone residual: 1e-6 for h, 0.591 for 1000*h, 0.296 for 2*h. The largest element of h2.V is still 2.0.

Repair: algebratk/hamiltonianalgebra.py: a*h and h*a with a>0 scale V, Vchannels and the temperature with the matrices, another a drops the interaction and the loop record; h1+h2 adds V, Vchannels and the temperatures and keeps filling, nk, integration and the other entries when one term has them or both agree. The temperature adds (and is not kept when equal) so that h+h is 2*h and 0.5*h1+0.5*h2 has the temperature of both honeycomb antiferromagnet U=4 nk=4: Goldstone residual of 2*h, h*2 and h+h 0.297 before, below 1e-6 after, magnons at q twice those of h to 1e-6; 0*h+h keeps V, filling and nk like h+0*h. The matrices do not change

After the review: The review holds. a*h has the temperature abs(a)*T for any number a. For a not positive the interaction and the loop record are still dropped. I also closed a crash seen on the way: a*h and h1+h2 of an older pickle, with no matrix_error, raised AttributeError. Bichain, onsite 0.4, T=0.5, nk=400: filling 0.428301 for h and 0.571699 for -h, sum 1, as on base (0.56375 for -h in the reviewed tree).

After the review: The review holds. The sum follows the verdict: the temperature is kept when only one term has it or both agree, up to roundoff, and dropped to 0 otherwise. The docstring states the choice and its cost, that h+h is at T and 2*h at 2T. h1-h2 follows with no special case. Bichain with onsite 0.4 plus a bichain, both at 0.5: T=0.5 and filling 0.467079, as on base (1.0 and 0.464313 in the reviewed tree).

### state-and-caches-7. The voltage step of the Keldysh dI/dV has an absolute floor of 1e-3, larger than the gap when the energies are small

`transporttk/didv.py`, wrong number. Verdict: confirmed.

Case: h = geometry.chain().get_hamiltonian(tij=[s]); h.add_onsite(0.3*s); h.add_swave(0.1*s); ht = heterostructures.build(h,h.copy()); ht.set_coupling(0.6); ht.didv(energy=x*s,delta=1e-3*s), for s=1 and 1e-3, x=0.15, 0.2, 0.25.

Measured: s=1: 2.272644, 2.332394, 1.635694 at x=0.15, 0.2, 0.25. s=1e-3: 1.587160, 1.578451, 1.567117.

Repair: didv.py: one helper voltage_step(ht,voltage) = max(1e-2|V|, floor), floor = the smaller of 1e-3 and 1e-2 of the smaller nonzero pairing of the two leads; used by keldysh_didv, thermaldidv.finite_T_didv and keldyshtk/current.build_shared_selfenergy. _lead_is_superconducting reads the same amplitude (_lead_pairing), with the same 1e-6 threshold. The step close to V=2 Delta/n is still not converged, as recorded in the extras two s-wave chains, Delta=0.1 t, V=1.5, 2, 2.5 Delta: at t=1e-3 1.58716, 1.57845, 1.56712 -> 2.272644, 2.332394, 1.635694, the numbers of t=1 to 1e-11; t=1, Delta=1e-3, V=1.2 and 2.5 Delta: 2.72853, 1.86172 -> 2.00329, 1.63747. With Delta>=0.1 (run at 0.1 and 0.3) bit for bit the same

### superconductivity-1. add_pairing drops every pairing between unit cells whose largest entry is 1e-4 or less, while the pairing inside the cell is kept

`superconductivity.py`, wrong number. Verdict: confirmed.

Case: (a) g=geometry.square_lattice() or geometry.honeycomb_lattice(); h=g.get_hamiltonian(); h.add_onsite(0.7); h.add_pairing(delta=d,mode='extended_swave') with d=1.01e-4 and d=1.0e-4; the up-down block D=H(k)[0::4,2::4] at k=(0.1,0.23,0). (b) the same physical model in two units: h=geometry.honeycomb_lattice().get_hamiltonian()*s; h.add_pairing(delta=0.05*s,mode='extended_swave') for s=1 and s=1e-3; h.get_superfluid_weight(nk=12)/s. (c) geometry.chain().get_hamiltonian(), add_pairing(delta=1e-4,mode='pwave'), the levels at k=1/4.

Measured: (a) max|D(k)|/delta: square 1.8687 at d=1.01e-4 and 0.0 at d=1.0e-4; honeycomb 1.9762 at 1.01e-4 and 1.0 at 1.0e-4 (only the bond inside the cell is left). (b) D_xx/s, D_yy/s = 0.09991, 0.09991 at s=1, and -0.38150, 0.10066 at s=1e-3, a negative and anisotropic superfluid weight. (c) |E|/delta = 1e-12. hopping2deltaud with an amplitude of 5e-7 also gives zero, against 2.149 times the amplitude at 1e-6.

Repair: superconductivity.add_pairing_to_hamiltonian adds every block between cells that has a paired bond. multicell gets one helper, _above_roundoff, that drops a hopping only below 1e-13 of the largest entry of the Hamiltonian, and collect_hopping (was 1e-6), hk_gen (was a sum of 1e-7) and get_hopping_dict (was 1e-7) use it. sctk/fastdeltaud.updn_block has no cut any more. Square lattice, extended_swave, D(k)/delta at delta=1e-4, 1e-6 and 1e-8: 0 before, 1.8687 after, equal to 2cos kx+2cos ky. Honeycomb superfluid weight with everything in units s=1e-3, D/s: (-0.3815, 0.1007) before, (0.09991, 0.09991) after. Third-neighbor normal hopping 5e-7 survives add_pairing. Unchanged: 12 modes on 5 lattices plus a 3x3 supercell at delta=0.1, bit for bit, but dxy and nodal_fwave on lattices where they vanish, which move by at most 4.3e-17.

### superconductivity-2. The d-wave modes pair the vertical bonds of a 3D lattice as if they were along x, and the chiral triplets are refused there

`sctk/pairing.py`, wrong number. Verdict: confirmed.

Case: g=geometry.cubic_lattice(); h=g.get_hamiltonian(); h.add_pairing(delta=0.1,mode='dx2y2'); D(k)=H(k)[0,2] at k=(0.125,0.125,0), (0.1,0.23,0.3) and (-0.23,0.1,0.3). The same with mode='chiral_dwave', 'chiral_gwave' and 'chiral_pwave'. Slab: g2=g.get_supercell([1,1,2]); g2.dimensionality=2; add_pairing(delta=0.1,mode='dx2y2'); h.intra[0,6].

Measured: dx2y2: D = 0.2000, 0.0749 and -0.1985 at the three k. chiral_dwave: D(0.125,0.125,0)=0.2000. chiral_gwave: 0.4828. Slab: interlayer pairing 0.1. chiral_pwave: ValueError 'the pairing breaks Fermi antisymmetry between unit cells ... at R=(0, 0, -1) differs by 0.2'.

Repair: sctk/pairing.py: one helper _angular_factor(dr,L,phi0) for singlet_weights, triplet_weights and C3nn_weights; for L!=0 a bond along z has the factor zero, for L=0 every bond keeps 1. Cubic lattice, dx2y2, delta=0.1, at k=(0.125,0.125,0), (0.1,0.23,0.3), (-0.23,0.1,0.3): 0.2000, 0.0749, -0.1985 before, 0, 0.1367, -0.1367 after, equal to 2 delta (cos kx - cos ky). chiral_pwave on the cubic lattice raised a ValueError before and gives 2 delta |sin kx + i sin ky| after. Unchanged bit for bit: 12 modes on 5 lattices in 1D and 2D and a 3x3 supercell.

### ultracell-keldysh-1. Embedding.shift_fermi moves the bulk and not the defect cell, so an embedded mean field at a chemical potential other than zero is wrong, and depends on the number of iterations

`embedding.py`, wrong number. Verdict: confirmed.

Case: h = geometry.chain().get_hamiltonian(has_spin=True); hd = h.copy(); hd.add_onsite(0.8); s = meanfield.hubbardscf(embedding.Embedding(h,m=hd), U=0., mf={(0,0,0): zeros((2,2))}, fermi=0.6, tol=1e-6); np.diag(s.dm[(0,0,0)]). Direct call: eb = embedding.Embedding(h,m=hd); eb.shift_fermi(-0.6); eb.get_density_matrix().

Measured: Occupation per spin of the defect site: 0.24153 from the mean field at fermi=0.6, 0.27769 from the direct shift, 0.39755 expected. At fermi=0.1 the mean field gives 0.30188, below the 0.31430 of fermi=0, so the charge goes down when mu goes up. The bulk onsite of s.hamiltonian.H is -1.2 after the loop at fermi=0.6 (two shifts), and with maxiter=5 the successive shifts leave it at -0.6, -1.2, -1.8, -2.4, -3.0, -3.6. With U=1 and a guess diag(0.1,-0.1): 4.9e-5 per spin at fermi=0.6, against 0.32749 for the shifted Hamiltonians.

Repair: Embedding.shift_fermi replaces the crystal H by a shifted copy and shifts the cell m by the same onsite term (also nsuper and Nambu); a callable boundary selfenergy moves with the levels. boundary_embedding_gf reads m, so a mean field of a system with selfenergy= now acts on it chain, onsite 0.8 on the defect, hubbardscf(U=0, fermi=0.6): 0.24153 per spin before, 0.397546 after, equal to the analytic value. fermi=0 keeps its numbers bit for bit (the shift is zero)

### ultracell-keldysh-2. The dI/dV of a 2D junction is zero when its open channels fill a narrow window of k: the adaptive integral samples 21 points and stops

`transporttk/didv.py`, wrong number. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); ht = heterostructures.build(h,h); ht.delta = 1e-6; ht.didv(energy=e) with e = 0.02, 0.04, 0.05.

Measured: ht.didv gives 1.6e-23, 7.9e-18 and 8.7e-17 at e=0.02, 0.04, 0.05, where the exact values are 0.014700, 0.029410 and 0.036765. At e=0.06 it gives 0.044143, against 0.044149.

Repair: didv.py zero_T_didv_2D: scipy quad with a purely relative tolerance (epsabs=0), and when quad reports that it did not converge, the bisection of keldyshtk.quadrature.adaptive_quad_batch with up to 200 panels, with a warning if that does not converge either. imode='simpson' is left as it is (absolute error 1e-4, stated in the docstring) graphene, delta=1e-6: e=0.02 1.6e-23 -> 0.014705 (exact 0.014703); e=0.05 8.7e-17 -> 0.036765 (exact 0.036765); e=0.002 -> 0.0014699 (exact 0.0014700). Values that quad converged before (e=0.06, 0.2, 0.5, 1.7, square lattice 0.7, 3.5, 3.99) are bit for bit the same; a gapped junction still ends at 8e-26 in 0.2 s

### ultracell-keldysh-3. The dI/dV of a 1D lead on a 2D lead puts the k=0 slice energy of the 2D lead on the contact site

`transporttk/builder.py`, wrong number. Verdict: confirmed.

Case: h1 = geometry.chain().get_hamiltonian(has_spin=False); h2 = geometry.square_lattice().get_hamiltonian(has_spin=False); ht = heterostructures.build(h1,h2); ht.delta = 1e-4; smatrix.delta_smatrix = 1e-4; ht.didv(energy=0.7), ht.landauer(energy=0.7).

Measured: didv = 0.33026 and landauer = 0.90365 with both onsites at 0; ht.right_intra = 2.0. With h2.add_onsite(1.): didv = 0.28884, landauer = 0.83988. With h1.add_onsite(0.4) and h2.add_onsite(1.): 0.33554 against 0.89734. With h1.add_onsite(0.4) and h2.add_onsite(-0.5): 0.48179 against 0.83079. With ht.right_intra set to h1.intra by hand didv gives 0.83987, 0.89733 and 0.83084 in the last three cases. Setting it to h2.intra does not repair it: 0.90405, 0.93776 and 0.63372.

Repair: builder.py: in the 1D to 2D branch right_intra is the onsite matrix of the 1D lead; the junction carries integrated_lead=True, for which smatrix.get_smatrix takes the broadening of the junction for the lead selfenergies instead of 1e-12, as landauer does. get_selfenergy_batch of this junction, which returned the k=0 slice to the Floquet-Keldysh current, raises NotImplementedError chain on square lattice at E=0.7, onsites (0,0),(0,1),(0.4,1),(0.4,-0.5): didv 0.33026, 0.28884, 0.33554, 0.48179 (with delta_smatrix=1e-4, the default call did not end) -> 0.90364, 0.83987, 0.89733, 0.83084 with the default call in 0.2 s; landauer unchanged 0.90365, 0.83988, 0.89734, 0.83079. Spinful with Rashba and Zeeman 0.4912 -> 1.75972 (landauer 1.75974). Two superconducting leads: 0.00743 in 116 s, the current of the k=0 slice -> NotImplementedError

After the review: The problem of the reviewer holds, and it is repaired by removing the loss, not by documenting it. The cause is not the broadening of the leads. The delta of the central cells is a sink coupled to no lead. In every other junction smatrix.get_smatrix gives this current back by making the S-matrix unitary, with a tolerance of 100*1e-12. With integrated_lead that tolerance had become 100*delta, so the loss was accepted. In src/pyqula/transporttk/smatrix.py the lead selfenergies still take the delta of the junction, and the unitarity check keeps 100*delta_smatrix. The new test also showed a second defect in the same branch of src/pyqula/transporttk/builder.py: a 1D lead with sparse matrices raised TypeError (sparse array length is ambiguous) in didv and landauer. A spinless lead made spinful is such a lead, so a spinless chain on a spinful lattice reaches it through make_compatible. The branch now turns its two leads, which are already copies, dense. I also wrapped one overlong docstring line in didv.py. Spinful chain (onsite 0.2) on square lattice (onsite 0.3), E=-0.9, exact value at delta=0 1.685883. delta=1e-3: plain 1.683539 -> 1.685420, Nambu 1.679308 -> 1.685420. delta=1e-4: plain 1.685664 -> 1.685853, Nambu 1.685242 -> 1.685855. delta=1e-5: plain 1.685873 -> 1.685892, Nambu 1.685837 -> 1.685898. The difference between the two forms goes from 4.2e-3, 4.2e-4, 3.6e-5 to 3e-7, 2e-6, 6e-6, and what remains does not grow with delta. Second case (onsites 0.4 and -0.5, E=0.7, exact 1.661764), delta=1e-3: the error of the Nambu form goes from -5.3e-3 to 3.3e-4, and of the plain one from -1.0e-3 to 3.3e-4. N-S with pairing 0.3 at E=0.1, first onsites: delta=1e-3 3.04752 -> 3.06844, delta=1e-5 3.07357 -> 3.07378. Sparse 1D lead: TypeError -> 0.831047 spinless and 1.662094 spinful. landauer is unchanged for dense leads. The new tolerance applies only to a junction with integrated_lead, the 1D lead on a 2D lead, so by the code no other junction changes.

### ultracell-keldysh-5. The finite-temperature dI/dV of a weakly coupled junction comes out orders of magnitude too small, or negative: the thermal integral keeps the absolute error 1.49e-8 of scipy and starts on one panel of 21 points

`transporttk/thermaldidv.py`, wrong number. Verdict: confirmed.

Case: hn = geometry.chain().get_hamiltonian(has_spin=False); hc = hn.copy(); hc.add_onsite(0.3); ht = heterostructures.build(hn,hn,central=[hc]); ht.delta = 1e-12; ht.set_coupling(1e-6) (each hopping 1e-3); ht.didv(energy=0.3, temp=0.01). Also set_coupling(1e-8), didv(energy=0.3013, temp=0.002). N-S: chain leads, spinful, add_swave(0.1) on the right one, delta=1e-7, set_coupling(1e-3), didv(energy=0.05, temp=0.004).

Measured: Level at resonance: -1.65e-8, where the exact value is 1.553e-4. Second case: 5.2e-9 against 7.0e-6. N-S: 1.889e-10 against 2.092e-10 (ratio 0.903), and 2.827e-9 against 2.994e-9 at energy=0, temp=0.01 (0.944); at set_coupling(1e-2) the ratios are 0.998 and 0.999. get_kappa(energy=0.05, temp=0.004, T=1e-3) of the N-S junction gives 1.1060 against 1.0957.

Repair: thermaldidv.py finite_T_didv: the thermal quad has a purely relative tolerance (epsabs=0), and keeps its IntegrationWarning level at 0.3 with set_coupling(1e-6), temp=0.01: -1.652e-8 -> 1.552859e-4 (exact 1.552859e-4); N-S set_coupling(1e-3): 1.88913e-10 -> 2.09233e-10 (exact 2.09237e-10) and 2.82726e-9 -> 2.99400e-9 (exact 2.99406e-9); its kappa 1.10597 -> 1.09568; set_coupling(1e-8), temp=0.002: 5.2e-9 -> 6.80e-6 with a warning (exact 7.00e-6). Conductances above 1.5e-4 are bit for bit the same (coupling 1e-2, N-S at coupling 1, band edge)

### builders-repairs-7. Stacked geometries keep the fractional coordinates, or the sublattice, of a single layer, and the Berry and sublattice routines raise on them

`multilayers.py`, crash. Verdict: confirmed.

Case: g = multilayers.bilayer_geometry(geometry.honeycomb_lattice(),mvl=[0.,0.],dz=3.), or g0+(g0+np.array([0.,0.,3.])) with g0 the honeycomb lattice; h = g.get_hamiltonian(has_spin=False); h.add_haldane(0.1); topology.chern_density(h,nk=4,es=np.linspace(-1,1,3)); topology.dOmega_dE(h,k=[0.1,0.2,0],e=-1.,delta=0.1); topology.spatial_berry_density(h,k=[0.1,0.2,0],delta=0.1); h.get_wannier_hamiltonian(bands=[0,1],nk=4). And h = geometry.honeycomb_lattice().get_supercell(2).get_hamiltonian(has_spin=False); hb = multilayers.build_honeycomb_bilayer(h,t=0.1); hb.add_sublattice_imbalance(0.3)

Measured: For both geometries the first three calls raise ValueError: operands could not be broadcast together with shapes (2,1) (4,4). The Wannier call raises NotImplementedError saying that it only supports spinless, spinful or Nambu Hamiltonians, although h is spinless. The bilayer of the 2x2 cell has 16 sites and a sublattice of 8 values +-2, and add_sublattice_imbalance and add_antiferromagnetism raise IndexError: index 8 is out of bounds for axis 0 with size 8.

Repair: sculpt.drop_fractional (has_fractional False, frac_r, frac_x, frac_y, frac_z deleted) is called by every builder that changes the number of sites or moves them: apilate, sum_geometries (both branches), specialgeometry.multilayer, sculpt.remove, remove_sites and add. bilayer_geometry, build_honeycomb_bilayer and build_honeycomb_trilayer go through apilate, so the sublattice is repeated and not multiplied. get_fractional sets has_fractional after storing frac_r, and get_fractional_function alone no longer sets it. relax_structure recomputes frac_r of the relaxed positions. dOmega_dE of a triangular bilayer at k=(0.13,0.27), e=0.3, delta=0.2: 0.0335 -> 0.0891, the value after get_fractional(), for bilayer_geometry, the sum, apilate and multilayer. Honeycomb stacks: ValueError -> finite. build_honeycomb_bilayer and trilayer of a 2x2 cell with a sublattice imbalance: IndexError -> the levels of the primitive cell. Positions, sublattice of the primitive cell and Bloch matrices of all these builders bit for bit the same.

### input-kinds-8. The sparse matrices of a supercell, or of a dense Hamiltonian that turned spinful, reach dense-only code: landauer, get_dc_current, align_magnetism and the symmetry invariants raise

`transporttk/landauer.py`, crash. Verdict: confirmed.

Case: (a) h = geometry.chain().get_hamiltonian().get_supercell(2), or h = geometry.chain().get_hamiltonian(has_spin=False) followed by h.add_exchange([0,0,0.3]); heterostructures.build(h,h,central=[h,h]).landauer(energy=0.3). (b) the same h: h2=h.copy(); h2.turn_nambu(); h.add_swave(0.2); H=heterostructures.build(h2,h); H.set_coupling(0.3); H.delta=1e-2; H.get_dc_current(0.15). (c) geometry.chain().get_hamiltonian(has_spin=False), add_exchange([0.3,0,0.1]), align_magnetism(). (d) honeycomb with add_haldane(0.1), or spinful with add_kane_mele(0.1), then get_supercell(3): get_chern_mod_n(), get_parity_z2(), get_mirror_chern(nk=8).

Measured: (a) TypeError: sparse array length is ambiguous. (b) ValueError: matmul: Input operand 0 does not have enough dimensions. (c) the TypeError of (a). (d) TypeError: must be real number, not csc_matrix, in the three calls.

Repair: increase_hilbert.spinful returns a dense matrix for a dense one (dead m2spin removed); landauer, get_selfenergy_batch, rotation_matrix and pointgroup.compile_symmetry take sparse blocks. green.py line 66 already converts them and is unchanged landauer with two central cells, get_dc_current and get_chern_mod_n of a sparse supercell, and of a dense chain made spinful by an exchange, raised; now equal to the dense systems to 1e-8. Dense inputs keep their numbers

After the review: The 38 s are the compilation of numba and not the calculation, but I made the test lighter anyway. Both leads now compare landauer and the selfenergies (many energies at once against one by one, sparse against dense), and the dc current runs only for the chain with an exchange. The supercell case took 49.9 s in the first run after the edit and is below 4 s in the next one, so it no longer appears among the five slowest. With the compiled code in place, a separate script takes 0.5 s for the first landauer and 0.06 s for the batch.

### kernels-2. get_bse(solver='qtt', kernel='exchange') raises 'maxsamplevalue is zero!' for a spinful insulator without magnetism

`bsetk/qtt.py`, crash. Verdict: confirmed.

Case: h=geometry.bichain().get_hamiltonian(); h.add_sublattice_imbalance(0.5); V={(0,0,0): np.kron([[0,0.6],[0.6,0]],np.ones((2,2)))+np.kron(np.eye(2),[[0,1],[1,0]])}; h.get_bse(nk=16,V=V,solver='qtt',kernel='exchange',tda=True)

Measured: ValueError('maxsamplevalue is zero!') from the public call at nk=16. The kernel builder alone raises the same at nk=16, 64 and 256, for the onsite term, the first-neighbor term and both, and at nk=4 with a Zeeman field and nv=nc=1. solver='dense' and solver='iterative' give a lowest energy of 1.0. With spinless bands, or with a Zeeman field and all the bands, the qtt kernel agrees with the exact elements to 1e-8 or better.

Repair: bsetk/qtt._kernel_cores seeds the cross interpolation at the largest kernel element of a scan over all the band pairs of a coarse k-mesh (_largest_element), for every kernel=; when the whole scan vanishes it returns the zero cores of kernel='none'. ionic chain, attractive U=-8, nk=8, kernel='exchange', solver='qtt': before ValueError('maxsamplevalue is zero!'), after 1.0144324359637 as solver='dense'; Zeeman field with nv=nc=1: 1.4 as dense. kernel='direct' and 'full' start at another pivot, so their numbers move inside the tolerance.

### mean-field-2. set_filling(mode='KPM', delta=...) raises whenever the Fermi level has to move by more than the margin of the scale

`filling.py`, crash. Verdict: confirmed.

Case: h = geometry.square_lattice().get_hamiltonian(has_spin=False); h.set_filling(0.3, nk=20, mode='KPM', delta=0.1). Also chain, honeycomb_lattice and triangular_lattice, at fillings 0.5, 0.4, 0.3 and 0.1, with nk=20 and delta=0.1.

Measured: 13 of the 16 calls raise ValueError. The three that work are the chain, the honeycomb and the square lattice at half filling, where mu=0. Without delta, the square lattice at 0.3 gives a shift of 1.126304.

Repair: kpmtk/densitymatrix_kpm.py get_fermi4filling_kpm and _kpm_trace take delta, turned into polynomials at the scale of each expansion; filling.py passes only the scale of the caller. Also route-agreement-5. set_filling(mode='KPM',delta=0.1) on chain, square, honeycomb, triangular away from mu=0: ValueError to a level within 5e-4 of the one with scale=12. Without delta, with a scale given and at mu=0 bit for bit.

### route-agreement-5. set_filling(mode="KPM",delta=...) raises on a plain chain, since the KPM scale is estimated before the Fermi level shift

`filling.py`, crash. Verdict: same case as another finding, see there.

Case: h=geometry.chain().get_hamiltonian(has_spin=False); h.set_filling(0.3,nk=20,mode="KPM",delta=0.02). Also g=geometry.honeycomb_lattice(), add_rashba(0.2), add_onsite(0.5), h.set_filling(f,nk=10,mode="KPM",delta=0.05) for f=0.1, 0.3, 0.7.

Measured: ValueError 'the KPM scale=2.2 does not cover the spectrum of H(k)' for the chain at fillings 0.1, 0.3 and 0.7, and the same with scale=3.85 for the three fillings of the honeycomb. Without delta the honeycomb gives a mean onsite of 1.27465 at filling 0.3, and mode="ED" gives 1.25511.

Repair: The same case as mean-field-2, repaired there. 

### route-agreement-7. nk given one per direction works on the grid routes and crashes on the triangle, Green and Wannier routes of the same methods

`dostk/simplexdos.py`, crash. Verdict: confirmed.

Case: Spinful honeycomb with add_haldane(0.11), add_rashba(0.23), add_exchange([0.31,-0.17,0.4]): h.get_chi(energies=[0.,0.7],q=[0.21,0.13],nk=[14,14],delta=0.15,T=0.1,integration="triangle"); h.get_optical_conductivity(energies=[0.,0.7],nk=[60,60],delta=0.15,T=0.1,integration="triangle"); h.get_dos(energies=[0.],nk=[20,20]); h.get_dos(energies=[0.],nk=[20,20],delta=0.1,integration="triangle").

Measured: TypeError in each, for instance "unsupported operand type(s) for -: 'list' and 'int'". The same calls with a number run, and integration="grid" with the list equals the number exactly (chi and optical conductivity: difference 0.0).

Repair: OPEN

### route-agreement-8. green.green_generator imports scipy simps, removed from scipy, so every call raises

`green.py`, crash. Verdict: confirmed.

Case: h a spinful honeycomb Hamiltonian with add_rashba(0.23), m=h.intra.copy(); m[0,0]+=1.3; embedding.dos_impurity(h,vc=m,energies=[0.3],delta=0.1,use_generator=True); or directly green.green_generator(h,nk=20).

Measured: ImportError: cannot import name 'simps' from 'scipy.integrate' (scipy >= 1.14).

Repair: green_generator without the import of simps, and G and not its transpose ImportError before; now every element of G and of the selfenergy equals bloch_selfenergy(mode=full) on the same mesh to 1e-10

### superconductivity-3. h.extract('deltak') and the mode='all' of absolute_delta and absolute_spatial_delta crash on a sparse Hamiltonian, so on every supercell of get_supercell

`extract.py`, crash. Verdict: confirmed.

Case: h=geometry.square_lattice().get_hamiltonian(is_sparse=True); h.add_swave(0.1); h.extract('deltak',nk=3); h.extract('absolute_delta',mode='all',nk=3); h.extract('absolute_spatial_delta',mode='all',nk=3). Also h=geometry.square_lattice().get_hamiltonian().get_supercell(2); h.add_swave(0.1); h.extract('deltak',nk=3).

Measured: ValueError 'diag requires an array of at least two dimensions' for deltak (sparse lattice and supercell) and for absolute_delta with mode='all'; ValueError 'Input must be 1- or 2-d.' for absolute_spatial_delta with mode='all'.

Repair: extract_pairing_kmap, extract_absolute_pairing and extract_absolute_spatial_pairing of sctk/extract.py turn the anomalous Hamiltonian dense at their entry, which covers h.extract and a direct call. On h.get_supercell(2) with an s-wave, h.extract('deltak'), and 'absolute_delta' and 'absolute_spatial_delta' with mode='all' raised a ValueError; now they give the numbers of the dense cell. The two older tests of these readouts, on a dense Hamiltonian, pass as before.

### ultracell-keldysh-4. The mean field of an ultracell raises after converging at any filling that is not a whole number of states of the mesh, which the supercell loop takes

`ultracelltk/meanfield.py`, crash. Verdict: confirmed.

Case: h = geometry.chain().get_hamiltonian(has_spin=True); hs = h.get_supercell(6); hs.add_onsite(lambda r: 0.5*np.cos(2*np.pi*r[0]/6)); h.get_ultracell(hs).get_mean_field_hamiltonian(U=2.0, V1=0.4, filling=0.4, nk=4, mf='ferro', mix=0.5, tol=1e-6, T=0.02, return_total_energy=True). Spinless: chain, supercell of 5 with onsite 0.5*cos(2 pi x/5), V1=1.0, filling=0.33, nk=4, mf='random', T=0.02.

Measured: MeanFieldConvergenceError in both, 4.75 electrons for 4.8 and 1.75 for 1.65; the spinful case raises at T=1e-7 too. hs.get_mean_field_hamiltonian with the same keywords converges, E=-4.3092391 with 4.8 electrons, and E=-2.6172102 with 1.65. At filling 5/12, a whole number of states, the two agree (E=-4.1423755 and -4.1423754).

Repair: ultracelltk.meanfield.fermi_level takes fractional=, and SparseBackend.fermi asks for the charge total*filling itself, with the multiplets at the Fermi level given one energy (densitymatrix.group_degenerate_levels), as the ed loop does. Its two guards compare the unrounded count with the kept and frozen states. normal_fermi and normal_compressibility of a Nambu supercell keep the rounding. Spinful chain, 6-site cell, U=2, V1=0.4, filling 0.4, nk=4, T=0.02: MeanFieldConvergenceError (4.75 electrons for 4.8) before, the energy (to 1e-6) and the density of the supercell now; spinless 5-site cell, V1=1, filling 0.33: 1.75 for 1.65 before, converged now, also at T=1e-7. The tests of the ultracell at whole numbers of states pass unchanged.

### ultracell-keldysh-6. The mean field of an Embedding in a superconductor converges and then raises AttributeError: 'Embedding' object has no attribute 'intra'

`scftk/superscf.py`, crash. Verdict: confirmed.

Case: h = geometry.chain().get_hamiltonian(); h.add_swave(0.3); hd = h.copy(); hd.add_exchange([0.,0.,0.5]); meanfield.hubbardscf(embedding.Embedding(h,m=hd), U=1.0, fermi=0., mf={(0,0,0): np.zeros((4,4))}, tol=1e-5).

Measured: AttributeError: 'Embedding' object has no attribute 'intra'.

Repair: Embedding.intra (read only, the cell m); get_hk_gen and get_fermi4filling of an Embedding raise a ValueError that names fermi=, so a loop with filling= stops before its first density matrix; record_loop_state (superscf.py) counts the pairing of the crystal for an Embedding AttributeError after convergence before, now the converged state, a fixed point to 1e-5; hubbardscf(Embedding(h),U=1.) raises a ValueError naming fermi=, normal and Nambu

### input-kinds-7. A position-dependent Haldane, Kane-Mele, Rashba or strain coupling on a periodic cell gives a non-Hermitian Hamiltonian with no notice

`kanemele.py`, silent misuse. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False).get_supercell((6,1)).get_dense() (has_spin=True for Kane-Mele and Rashba); x0 = mean of h.geometry.r[:,0]; h.add_haldane(lambda r: 0.1*np.sign(r[0]-x0)), the same function for add_kane_mele and add_rashba, and lambda r: 1.+0.2*np.sign(r[0]-x0) for add_strain. H(k) at k=(0.13,0.37), h.get_total_energy(nk=6). The second storage is h.get_no_multicell() before adding the term.

Measured: Largest entry of H-H^dagger: 0.318 Haldane, 0.318 Kane-Mele, 0.2 Rashba, 0.4 strain. For the strain the lowest positive eigenvalue is 0.25075 from the lower triangle and 0.32914 from the upper one, and the eigenvalues have imaginary parts up to 0.043. Haldane, the two storages: lowest positive level 0.28598 and 0.27619, total energy -9.515219 and -9.515603.

Repair: a Haldane, modified Haldane, Kane-Mele, anti-Kane-Mele or Rashba coupling is evaluated on one cell of each pair d,-d (htk.g2h.is_forward, the convention of add_kekule and of the single-cell storage) and stored at -d as the adjoint. The strain reads both hoppings of a pair at the same middle of the bond, the one of the forward drawing, so each stored hopping gets the same factor and an already non-Hermitian H keeps both honeycomb (6,1), f=0.1 sign(x-x0), nk=6: energies haldane -9.5152187 before, -9.5156027 after, kane_mele -19.0304374 and -19.0312053, rashba -18.9354818 and -18.9346635, the after values equal to the single-cell storage; largest H-H^dagger 0.2 to 0.4 before, 0 after. A constant coupling gives the same numbers bit for bit (honeycomb 2x2, kagome, diamond), and a function with the period of the cell to roundoff

### invariances-5. didv of a 2D junction accepts nk and ignores it, since the default integration over the transverse momentum is an adaptive quadrature with a fixed tolerance of 1e-2

`transporttk/didv.py`, silent misuse. Verdict: confirmed.

Case: h: spinless honeycomb Hamiltonian with add_sublattice_imbalance(0.2), add_haldane(0.05), random complex hoppings (seed 4, amplitude 0.3) in the cells (0,0,0),(1,0,0),(0,1,0) and add_onsite(-0.1), built by spinless(gap=False,mu=0.1) of the script; ht=heterostructures.build(h,h); ht.delta=1e-5; ht.didv(energy=e,nk=nk) for nk=6,12,40 and e=0.9,1.7.

Measured: 0.3586314492852675 and 0.9460415948810827 for nk=6, 12 and 40, equal to all digits. With imode='grid', nk=200 the value at e=0.9 is 0.360, and the number of open channels counted from the bands at 400 transverse momenta is 0.3575.

Repair: didv.py zero_T_didv_2D: nk=None and imode=None by default; a given nk selects the uniform mesh (imode='grid'), neither selects the adaptive average, imode='grid' alone keeps 10 points, nk with imode='quad' or 'simpson' raises ValueError. The relative error 1e-2 is in the docstring. The two examples that passed the inert nk no longer pass it and compute what they computed square lattice, didv(energy=0.5,nk=5): 0.591942 (nk ignored) -> 0.457130, the mean over 5 k-points; without nk no change

### mean-field-3. After a mean field with integration='triangle' the readouts do not hold the filling of the loop

`temperaturetk/occupations.py`, silent misuse. Verdict: confirmed.

Case: h = geometry.square_lattice().get_hamiltonian(); s = scftk.densitydensity.Vinteraction(h, U=6., mf='ferro', filling=0.3, nk=nk, tol=1e-7, T=1e-7, integration='triangle'); s.hamiltonian.get_filling(nk=nk) and the trace of s.hamiltonian.get_density_matrix(nk=nk), for nk=12, 24 and 48.

Measured: The trace of scf.dm gives 0.300000 at every nk. get_filling and the density matrix of the returned Hamiltonian give 0.25694 at nk=12, 0.28646 at nk=24 and 0.29905 at nk=48. At T=0.05 and nk=24 they give 0.29565. With integration='ed' both give 0.300000.

Repair: get_filling and the density matrix (full_dm, so get_vev, get_magnetization and the readers built on it) of a normal state from a loop of integration=triangle or qtci at a filling take the simplex weights of the loop on its mesh (nk equal to the one of the loop, or not given), temperaturetk/occupations.loop_simplex and loop_simplex_dm; at another T the Fermi level is searched on the simplices so the filling is held. A Hamiltonian changed after its loop, set_filling and another nk are read as before. A loop of these two at T=0 records its filling, and a qtci loop its tolerance (h.integration_tolerance). A qtci readout interpolates the bands again, so it accepts and holds the filling to the tolerance of the interpolation. A supercell or a ribbon of the converged state (h.nk no longer the mesh of the loop) is read with the grid sum square ferromagnet U=6 filling 0.3 T=1e-7 triangle: get_filling 0.256944 (nk=12) and 0.286458 (nk=24) before, 0.300000 after; density matrix off scf.dm by 0.043 and 0.0135 before, 0 and 6e-17 after. The numbers of a loop of ed, of another nk, of a changed h and after set_filling are the same bit for bit

### mean-field-4. set_filling accepts any keyword and ignores it, T= and npol= included

`filling.py`, silent misuse. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); h.set_filling(0.3, nk=20, T=0.5); the same with nkk=50 in place of T; and with mode='KPM', npol=20 or npol=400 in place of T.

Measured: The Fermi level is -1.2866326139 with T=0.5, with nkk=50 and without any extra keyword. At T=0.5 the Hamiltonian then holds a filling of 0.299504 and not 0.3. On the KPM route npol=20 and npol=400 give the same level, -1.2629646173, to every digit.

Repair: filling.py set_average_filling has explicit keywords T, scale, delta and no **kwargs: an unknown keyword (npol too) is a TypeError, delta or scale with mode='ED' a ValueError, and T is honoured in the ED, KPM and Nambu routes (None is h.temperature). With a T that is not the one of h no h.filling is kept. Chain set_filling(0.3,nk=40,T=0.5): shift 1.17557 (T dropped) to 1.08099, the Fermi-Dirac level. Calls without these keywords bit for bit.

After the review: The review point holds and is repaired. For T>0 the Nambu branch of set_average_filling (filling.py) now takes the Fermi-Dirac level of the normal state with the fractional count: Nambu removed, get_fermi4filling(..., fractional=True). T=0 keeps bdg_start. Chain, onsite 0.4, Nambu without pairing, T=0.5. set_filling(0.33,nk=10): onsite 0.821447 to 0.925234, filling 0.35 to 0.33. set_filling(0.31,nk=4): onsite 1.200038 to 0.823101, filling 0.25 to 0.31. Honeycomb (0.31, nk=4): filling 0.3125 to 0.31. I ran 60 cases: two lattices, five pairs of filling and nk, T=1e-7, 1e-2 and 0.5, given as T= or as h.temperature. The largest onsite difference from the normal state goes from 0.377 to exactly 0, and the largest filling error from 0.06 to 1.4e-11. The whole-count cases printed at T=0.5 have the same digits as before, and so do three paired cases at T=0.

### responses-3. The response of a non-Hermitian Hamiltonian is computed with a Hermitian solver, and the gain and loss are ignored with no error

`chitk/chiAB.py`, silent misuse. Verdict: confirmed.

Case: g = geometry.chain().get_supercell(2); x0 = mean(g.r[:,0]); h = g.get_hamiltonian(has_spin=False); h.add_onsite(0.4); hn = h.copy(); hn.non_hermitian = True; hn.add_onsite(lambda r: 0.5j*np.sign(r[0]-x0)); X.get_chi(q=[0.1,0.,0.], energies=[0.5], nk=20, delta=0.1) for X = h and hn; X.get_densitychi_RPA(V1=0.5, same arguments); X.get_kpm_chi(q=[0.1,0,0], energies=[0.5], nk=4, trace='exact').

Measured: get_chi: -0.3754028007360839+0.1710691498953496j for h and the same 16 digits for hn. get_densitychi_RPA [0,1]: 0.2091904178-0.1749311658j for both. get_kpm_chi: -2.0978+1.0299j for h, -1.21e6+1.21e6j for hn. The bands of hn have an imaginary part up to 0.47, and its biorthogonal site densities are 0.3968+-0.1666j against 0.4353, so the two states are different.

Repair: New guard check.require_hermitian(h, what), a NotImplementedError, called at the entry of chiAB_q (every integration, broadening and backend), pairchi.pair_chi0, localspinchi._require_normal_spinful, kpmchi._PairSetup, kernelchern.LocalSpinKernel, simplexchi.check_hamiltonian, epsilon.epsilonk, static.single_chargechi, chi.chargechi, chi.chargechi_row (so chargechi_reciprocal) and pmrkky.rkky_atom, rkky_atom_v1 (so rkky0d). get_chi, get_densitychi_RPA and bare_spin_chi of a chain with onsite +-0.5i gave the numbers of the chain without them, get_kpm_chi a number of order 1e6; now all of them refuse. Hermitian Hamiltonians are unchanged.

After the review: The reviewer's finding holds, and I repaired it. The list in documentation/guide/non-hermitian.md now says that h.get_chi(), h.get_kpm_chi() and the RPA responses built on them raise NotImplementedError for a non-Hermitian Hamiltonian. The entries of h.get_chi() and h.get_kpm_chi() in reference-hamiltonian.md and the docstring of chiAB_q say it too. No code line changed, only text. Before, the guide listed no response function among the refusals. I checked the new sentence by calling the public methods on a non-Hermitian chain. get_chi and get_kpm_chi refuse. On a non-Hermitian mean field (U=3, two sites), get_spinchi_ladder, get_spinchi_full, get_transverse_spinchi, get_densitychi_RPA, get_iets_ldos, get_qdos_iets, get_magnon_bands (rpa and pair) and get_plasmon_bands refuse as well.

### route-agreement-6. set_filling of a Nambu Hamiltonian ignores extrae, mode and delta, an unknown mode included

`filling.py`, silent misuse. Verdict: confirmed.

Case: h=geometry.chain().get_hamiltonian(); h.add_onsite(0.4); h.add_swave(0.2); h.set_filling(0.3,nk=40,extrae=0.5), then h.set_filling(0.3,nk=40,mode="nonsense") on a fresh copy; the same without add_swave as reference.

Measured: Nambu: onsite 1.175571 and filling 0.29704 for no extra keyword, for extrae=0.5 and for mode="nonsense", identical. Normal state: extrae=0.5 gives onsite -0.312869 and filling 0.55, and mode="nonsense" raises ValueError.

Repair: filling.py set_average_filling checks mode (any case) and adds extrae before the Nambu branch, divided by the electron orbitals; mode='KPM', delta and scale of a Nambu h raise NotImplementedError. Nambu chain without pairing, filling 0.3, extrae=0.5: onsite 1.175571 (extrae dropped) to -0.312869 and filling 0.55, the normal state. A Nambu call without these keywords bit for bit at T=0.

After the review: The review point holds and is repaired. For T>0 the Nambu branch of set_average_filling (filling.py) now takes the Fermi-Dirac level of the normal state with the fractional count: Nambu removed, get_fermi4filling(..., fractional=True). T=0 keeps bdg_start. Chain, onsite 0.4, Nambu without pairing, T=0.5. set_filling(0.33,nk=10): onsite 0.821447 to 0.925234, filling 0.35 to 0.33. set_filling(0.31,nk=4): onsite 1.200038 to 0.823101, filling 0.25 to 0.31. Honeycomb (0.31, nk=4): filling 0.3125 to 0.31. I ran 60 cases: two lattices, five pairs of filling and nk, T=1e-7, 1e-2 and 0.5, given as T= or as h.temperature. The largest onsite difference from the normal state goes from 0.377 to exactly 0, and the largest filling error from 0.06 to 1.4e-11. The whole-count cases printed at T=0.5 have the same digits as before, and so do three paired cases at T=0.

### state-and-caches-8. The Hamiltonian keeps the geometry of the caller and not a copy, so changing g afterwards changes h

`hamiltonians.py`, silent misuse. Verdict: confirmed.

Case: g = geometry.honeycomb_lattice(); h = g.get_hamiltonian(has_spin=False); g.add_strain(0.2); h.add_haldane(0.1); h.get_gap(). And g = geometry.honeycomb_lattice(); h = g.get_hamiltonian(has_spin=False); g.dimensionality = 0; h.get_bands(nk=8).

Measured: The gap of h is 9e-16: the Haldane term finds no second neighbors on the strained positions and adds nothing, with no error. In the second case h.get_bands raises IndexError: too many indices for array, since h.dimensionality is 2 and h.geometry.dimensionality is 0.

Repair: Hamiltonian.__init__ keeps a copy of the geometry; examples/2d/tbg_frustrated moves its shift before the build. h.get_dense() of a dense h still shares the geometry with h: it runs once per energy in the Keldysh sweep and no caller changes it honeycomb, g.add_strain(0.2) after h, then add_haldane: gap 9e-16 before, 9 t2 after

### builders-repairs-8. embedding.bulk_and_surface and the LDOS of a 2D junction count the end of the Brillouin zone twice

`embedding.py`, minor. Verdict: confirmed.

Case: h = geometry.square_lattice().get_hamiltonian(has_spin=False); embedding.bulk_and_surface(h,energies=np.array([E]),delta=0.05); ht = heterostructures.build(h,h,central=[h,h]); ht.get_ldos(energy=E,delta=0.05), at E=0.4, -3.5 and -3.8

Measured: bulk_and_surface, bulk: 0.58934, 0.25786, 0.23599. Surface: 0.61181, 0.12249, 0.05590. LDOS of the junction on the first site: 0.187166, 0.082441, 0.075563.

Repair: endpoint=False in the k-mesh of embedding.bulk_and_surface and of the LDOS of a 2d junction square lattice, E=-3.5, delta=0.1: junction LDOS off by 0.5 percent before, below 0.1 percent now. nk is not tied to delta (8 times the cost at delta=0.01)

### mean-field-5. scf.residual of the jax fixed-point loop with constraints is the residual without the constraint

`scftk/densitydensity_jax.py`, minor. Verdict: confirmed.

Case: h = geometry.chain(4).get_hamiltonian(); h.add_exchange([0.,0.,.4]); scftk.densitydensity.Vinteraction(h, U=2., V1=.5, nk=4, mf='ferro', constraints=['no_magnetism'], tol=1e-6, use_jax=True, solver='fixed_point')

Measured: converged=True after 41 iterations with scf.residual=0.12500 at tol=1e-6. The numpy engine at T=1e-4 gives residual=7.95e-7. The energies agree, -1.6222496 and -1.6222480.

Repair: solve_scf of scftk/densitydensity_jax.py applies callback_mf to the last evaluation before it takes the residual; the conversion is one helper, _apply_callback, shared with fixed_point_solve chain(4) in an exchange field with no_magnetism, tol=1e-6: scf.residual 0.12500 before, below 1e-6 after; state and energy unchanged

### ultracell-keldysh-8. get_energy_ingap_state returns the end of its search window, 0.95 of the gap edge, when the defect has no in-gap state

`embeddingtk/ingap.py`, minor. Verdict: confirmed.

Case: h = geometry.bichain().get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(0.5); hd = h.copy(); add V to hd.intra[0,0]; embedding.Embedding(h,m=hd).get_energy_ingap_state().

Measured: V = 1, 2 and 5 all give -0.475, which is -0.95*0.5. V=-1.5, which has a state, gives 0.15227.

Repair: energy_ingap_state raises a ValueError when the maximum of the DOS sits at an end of its window (0.95 of the gap) repulsive impurity on the gapped chain: -0.475 before, ValueError now; the state of V=-1.5 keeps its number

### speed-interacting-2. The classical spin minimizer uses BFGS, which keeps and updates a dense 2N x 2N inverse Hessian at every step

`classicalspin.py`, opt high. Verdict: confirmed.

Case: g = geometry.triangular_lattice().get_supercell(15) (225 spins); sm = classicalspin.SpinModel(g); sm.add_heisenberg(Jij=[1.0]); one start of classicalspin.minimize_energy per random angles; also N=36 triangular and a 10x10 square lattice with add_field([0.,0.,0.5]).

Measured: Preliminary ratios per start, from a machine that was not idle: about 4 at N=36, 3 to 9 at N=100 and 17 to 24 at N=225, growing with N; the isolated timing decides. Results: the same energy per spin, -3.0000000 on the triangular lattice, with best energies equal to 1.6e-13. On the 10x10 square lattice in a field, 8 random starts: the current path gives -4.0000000 in 6 of them, the proposed one the exact -4.0078125 in all 8 (gtol=1e-7).

Timing: Alone on the machine, per start: triangular N=36 0.056 s against 0.0098 s (5.7x), square N=100 in a field 0.117 s against 0.0353 s (3.3x), triangular N=225 1.373 s against 0.0695 s (19.8x). TIMING speed-interacting-2 current=1.37344 proposed=0.0694775 maxdiff=3.36176e-13. The script was not changed. The ten default tries at N=225 take 14 s now.

Repair: same change as speed-interacting-1: L-BFGS-B with value and gradient from one jitted call in place of BFGS with its dense 2N x 2N matrix, and the exchange energy as one einsum One start, alone on the machine with 4 threads: triangular N=36 0.071 s to 0.013 s (5.3x), square N=100 in a field 0.147 s to 0.024 s (6.1x), triangular N=225 1.48 s to 0.148 s (10x). Best energies per spin equal to 1e-11

### speed-interacting-8. The KPM optical conductivity and get_kpm_chi spend nearly all their time in a scalar Chebyshev recursion, called once per frequency of the Kramers-Kronig grid

`conductivitytk/kpmkubo.py`, opt high. Verdict: confirmed.

Case: g = geometry.square_lattice().get_supercell(14); g.dimensionality = 0; h = g.get_hamiltonian(has_spin=False); A = np.diag(np.exp(1j*np.pi*(g.r[:,0]+g.r[:,1])).real); h.get_kpm_chi(A=A, B=A, energies=np.linspace(0,3,50), delta=0.15, seed=1). Also geometry.honeycomb_lattice().get_supercell(8).get_hamiltonian(has_spin=False).get_optical_conductivity(energies=np.linspace(0.1,4,50), delta=0.15, integration='kpm', nk=1, ntries=2, seed=1).

Measured: Ratio of the whole call in the script, preliminary, on a machine that was not idle: 7.7 for get_kpm_chi and 5.5 for the optical conductivity. The results are equal bit for bit (maximum difference 0 for a response of 110 and of 0.74), since the order of the operations is the same. In a profile of get_kpm_chi at delta=0.1 most of the time is the own time of absorptive, and the weights of _box_weights are the next part.

Timing: Alone on the machine: get_kpm_chi of a 14x14 flake at delta=0.15, 50 frequencies, 12.095 s against 1.065 s (11.4x); optical conductivity of an 8x8 honeycomb cell at delta=0.15, 4.753 s against 0.511 s (9.3x). TIMING speed-interacting-8 current=12.0953 proposed=1.06473 maxdiff=0. The script was not changed.

Repair: kpmkubo._contract runs one parallel loop over the frequencies with the recursion of T_n vectorized over the energy nodes, and absorptive prepares the weights in batches of M frequencies (at most half of the memory of Y); absorptive takes one Fermi level per frequency, so bastin does its Fermi levels in one call (entry 65 of bug_audit_12.md, Y was built once per level); kpmchi.response computes the grid and the asked energies in one call Alone on the machine: get_kpm_chi of a 14x14 flake 10.6 s to 0.77 s (13.7x), optical conductivity of an 8x8 honeycomb cell 4.01 s to 0.42 s (9.6x), DC conductivity at 20 Fermi levels 1.12 s to 0.15 s (7.6x). Results equal bit for bit (difference 0) for T=0, 0.001, 0.2 and the default, both kernels, and get_kpm_chi with a non-Hermitian A at finite q, error bars included

### speed-single-particle-1. Bands and DOS of every supercell diagonalize one k-point at a time, since the batched kernel is only taken when h is not sparse

`bandstructure.py`, opt high. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(); h.add_haldane(0.05); h.add_exchange([0,0,0.2]); hs = h.get_supercell(5) (100 orbitals); hs.get_dos(energies=np.linspace(-4,4,400),nk=40,delta=0.05,write=False). Second line of the script: geometry.cubic_lattice(), spinless, get_bands(kpath=kmesh(3,nk=60)).

Measured: nk^2 serial scipy diagonalizations, against one batched call on the same H(k). At AUDIT_SMALL=1 (36 orbitals, 36 k-points) maxdiff 1.8e-15 on the DOS. The packing of the rows as one array has maxdiff 0 on 3375 k-points. On a flake of 1176 sites (one matrix) the bands of the dense and the sparse form agree to 1.2e-14, and the two took about the same time on a shared machine, so a finite system should not lose.

Timing: TIMING speed-single-particle-1 current=8.3185 proposed=3.4784 maxdiff=3.553e-15 (h.get_dos of the 100-orbital sparse supercell, 1600 k-points, 4 threads, alone): 2.4 times. Second line, rows of a dense spinless cubic lattice with 216000 k-points: 0.7750 against 0.1111, maxdiff 0.

Repair: get_bands_nd (bands, DOS) takes the batched kernel for every band of a sparse Hamiltonian too, and builds the rows of all k-points as one array when there is no callback and no ewindow. The dead full-diagonalization branch of the per-k route is removed. The sparse Bloch builder, #64 of bug_audit_12.md, is not built no operator: bit for bit; operators, ewindow with an operator, Nambu: 1e-14. Checked on honeycomb 2x2 and 3x3 with Rashba, Haldane and tilted exchange, chain of 6, cubic 2x2x2, Nambu, callback, DOS

### speed-single-particle-2. The gap of a small supercell runs about 1100 ARPACK solves with a completeness check on a matrix of a few tens of orbitals

`gap.py`, opt high. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(0.5); h.add_onsite(0.3); h.get_supercell(4).get_gap() (32 orbitals), against h.get_supercell(4).get_dense().get_gap()

Measured: 1104 calls of smalleig in the sparse route, 806 calls of eigvalsh in the dense one. Both give 1.0, the analytic gap. At AUDIT_SMALL=1 (8 orbitals) maxdiff 1.3e-15. A diagnosis on a shared machine, not a timing: for 4 states without an operator the dense solve is cheaper than ARPACK up to about 200 orbitals and dearer above about 300, and for 20 states it is cheaper up to 392, the largest size tried. The levels agree to 5e-15.

Timing: TIMING speed-single-particle-2 current=14.6745 proposed=0.2183 maxdiff=0.000e+00 (32 orbitals, 4 threads, alone): 67 times.

Repair: gap.py: a sparse Hamiltonian of up to 200 orbitals takes the dense branch, where the edges are searched by band index with one eigvalsh per k-point. In the dense branch a band edge within 1e-10 of the largest level counts as zero, as the sparse branch had it. Same gaps on insulators, a Chern insulator and a metal; honeycomb 3x3 with mass 0.5 and onsite 0.3: 14.7 to 0.32 s, the 2x2 metal 28 to 0.01 s, on a shared machine at 2 threads. Open chain of 3, 5 and 7 sites, with a level at zero: gap 1.414, 1.0 and 0.765 before, 0 now.

### speed-single-particle-9. The impurity QPI starts ARPACK again from nothing at every growth of num_waves, about 7 times per k-point, on a matrix of 400 orbitals

`qpitk/ldosmap.py`, opt high. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(); h.get_qpi_impurity(nsuper=10,impurities=[{"index":0,"onsite":1.0}],write=False). The script passes margin=40 to both paths, so that both keep every state and the numbers can be compared (see finding 11 for what the default margin does).

Measured: 28 partial diagonalizations for 4 k-points at the default size, against 4 dense ones. At AUDIT_SMALL=1 (nsuper=5, 100 orbitals): 20 partial diagonalizations, maxdiff 2.2e-16 on the LDOS and the QPI. No timing quoted.

Timing: Own script, alone, 4 threads, honeycomb spinful, one onsite 1.0, all defaults: nsuper=10 (400 orbitals, 4 k-points) current 28.5613, proposed 0.2034, 140 times; nsuper=16 (1024 orbitals) current 50.2452, proposed 1.7011, 30 times.

Repair: Closed by speed-single-particle-11: one dense diagonalization per k-point replaces the repeated ARPACK solves. 

### superconductivity-5. The superfluid weight is a Python pass per k-point, and the BKT bisection repeats that pass over the mesh at every temperature

`sctk/superfluidweight.py`, opt high. Verdict: confirmed.

Case: h=geometry.honeycomb_lattice().get_hamiltonian(); h.add_onsite(0.6); h.add_swave(0.3); h.get_bkt_temperature(nk=30), and h.get_superfluid_weight(nk=30,T=0.02).

Measured: Same numbers: T_BKT=0.0896782909489702 against 0.0896782909489703 (maxdiff 1.9e-16), and a maximum difference of 8.9e-16 in the superfluid weight tensor. The script prints one line for the single weight and the TIMING line for the BKT temperature; the times are for the verifier.

Timing: Honeycomb, onsite 0.6, s-wave 0.3 (8x8 BdG matrix), nk=30, alone on the machine at 4 threads. TIMING superconductivity-5 current=3.1454 proposed=0.0447 maxdiff=1.94e-16, 70 times for h.get_bkt_temperature. One h.get_superfluid_weight(nk=30,T=0.02): current=0.8594 proposed=0.0364 maxdiff=8.88e-16, 24 times.

Repair: sctk/superfluidweight.py: _kubo_ingredients takes a batch of k-points (one product of the phases with the hoppings, parallel_diagonalization, stacked products) and _kubo_sum evaluates one temperature on the batch. superfluid_weight and superfluid_weight_function share them. The batch holds 2^18 matrix entries at most, one k-point for a large cell. The memory= budget now counts whole batches, and what is stored is 24 n^2 bytes per k-point in 2D. Same numbers to 1.1e-15 (weight at T=0, 0.03 and 0.2 on kagome with Rashba, exchange, s-wave and chiral p-wave in both gauges, chain, cubic, honeycomb 2x2) and 1.1e-16 (BKT temperature, the same at memory=2, 1e-3 and 0); the decomposition is bit for bit the same. Timed alone at 4 threads, base to new: BKT honeycomb nk=30 2.73 to 0.093 s, one weight 0.43 to 0.053 s, one weight at n=128 1.03 to 0.39 s and at n=648 4.77 to 3.85 s, BKT at n=128 with memory=0 7.2 to 2.3 s.

After the review: The reviewer's finding holds and is repaired in src/pyqula/sctk/superfluidweight.py. TwistOperators has a new method snap_zero_levels(es): a level below 1e-9 of the largest entry of the Hamiltonian is put at exactly zero. The scale is the one of the whole Hamiltonian, since the 8x8 matrix vanishes at the Dirac point. _kubo_ingredients applies it before anything is cached, so superfluid_weight, superfluid_weight_function and bkt_temperature all have it for every memory= budget. At T=0 such a level is then half filled, and its contribution does not depend on the eigenvectors that the solver returned. The conventional/geometric split had the same defect already on the base tree, for a zero level of the normal state at zero pairing. _split_at now uses the same method. The batching of the k-points stays as the author wrote it. Honeycomb, extended_swave delta=0.05, T=0, D/s as (xx, xy, yy). s=1, nk=6: base (0.2118340191347, 1e-17, 0.2118340191347), first repair (0.2118340186647, 9.7e-7, 0.2118340196047), now the base value. s=1, nk=12: 0.0999074621483 on both axes, as base. s=1e-3, nk=6: base (0.21184036, 0, 0.21182768), first repair (0.21180534, -1.5e-3, 0.21186270), now 0.2118340191347 on both axes with xy=2e-17, equal to s=1. BKT temperature at nk=6: base 0.10205669508876, first repair 0.10205669508769, now 0.10205669508876. Split of the unpaired honeycomb lattice at nk=6, total (xx, yy): base (0.21875, 0.21210) at s=1 and (0.19836, 0.21210) at s=1e-3, now 0.2120986463698 on both axes at both scales, equal to the Kubo weight. Kept: kagome with Rashba, exchange, s-wave and chiral p-wave in both gauges, chain, cubic and honeycomb 2x2 at T=0, 0.03 and 0.2, and the BKT temperatures for three memory budgets, agree with base to 1.1e-15. The split at finite pairing is bit for bit the same. nk=11, where no mesh point is a node, agrees with base to roundoff.

### kernels-3. The triangle SHG builds its sources once per term, although with bands degenerate in pairs 769 terms have only 115 different resonant factors

`conductivitytk/shgsimplex.py`, opt medium. Verdict: confirmed.

Case: timings/kernels_3.py: honeycomb with sublattice imbalance 0.4, supercell (2,1,1), an onsite ramp 0.2*x, spinful (8 bands), set_filling(0.5,nk=20), get_shg_conductivity(energies=20 points on [0.5,4],nk=48,T=0.02,delta=0.05,components='xxx',integration='triangle')

Measured: 769 terms merge to 115. Largest difference 1.1e-13 on a maximum of 0.352. The script was run at nk=16, 32 and 48; the timing is left to the verifier.

Timing: TIMING kernels-3 current=3.964 proposed=0.709 maxdiff=1.82e-13 (alone on the machine, 4 threads; 8 bands, nk=32, 20 energies on [0.5,4], T=0.02, delta=0.05, component xxx, 769 terms to 115; nk=32 and not the 48 of the finder, so that the script ends in a minute)

Repair: band_labels and merge_equal in kubosimplex.py; shgsimplex._merge_terms adds the weights of the terms whose bands are degenerate at every k-point (equal to 1e-12 of the energy scale), in sigma_triangle (labels from the whole mesh, second _prune) and sigma_qtci (labels from the scan, before the fields are listed). 8-band cell, nk=32, 20 energies: 7.51 s to 1.14 s, not isolated, 2 threads; max difference 1.8e-13 of 0.344. Without degenerate bands bit for bit.

### mean-field-6. The dense KPM density matrix does its bookkeeping with Python sets and one Python sum per entry at every iteration

`kpmtk/densitymatrix_kpm.py`, opt medium. Verdict: confirmed.

Case: islands.get_geometry(name='honeycomb', n=7, nedges=6), spinful with add_exchange([0.,0.1,0.3]), Vr = 1/(1+|r1-r2|) on every pair, _dm_kpm(h, v, nk=1, npol=100, T=1e-3, trace=True, slope=True), which is one iteration of the loop.

Measured: 532 orbitals and 281960 entries of v at n=7, 192 orbitals and 36480 entries at n=4. The largest difference between the two density matrices, and between the two derivatives, is 0.0 in both sizes. The timing is left to the verifier.

Timing: TIMING mean-field-6 current=5.8874 proposed=2.0283 maxdiff=0.00e+00 (the finder's script alone on the machine, four threads, 532 orbitals, 281960 entries of v, 2.90 times). My extended script ran out of the 240 s of the timing mode in its whole-loop part, so its numbers are from the ordinary mode with two threads.

Repair: the dense KPM density matrix takes its entries as index arrays (sparsemeanfield.needed_entries, built once per loop in densitydensity_kpm, sparse_pairs in spinspin) and _dm_kpm_from_needed assembles dense or sparse output with one product per direction. _dm_kpm, _dm_kpm_sparse and _sparse_pairs_to_needed are gone, get_dm_kpm_sparse takes slope. required_elements and required_elements_eh stay, since the qtci density matrix reads them alone on the machine, 4 threads, honeycomb island with Vr on every pair, npol=100: get_dm_kpm 5.09 s before and 1.96 s after at 532 orbitals, 0.81 and 0.27 s at 192; Vinteraction_kpm at 192 orbitals with maxiter=3, 11.3 s before and 5.5 s after, same energy to all digits. Loops of 3 iterations against the base: bit for bit on an island (Vr, and with no_net_moment), 1.8e-12 on a honeycomb lattice at nk=4, 1.4e-13 for VJinteraction, 3.6e-15 in the mean field and energy with Nambu. scf.dm of a dense Nambu KPM loop no longer holds the raw positions that nothing read

### responses-4. get_chi of a large cell holds one dense n x n matrix per site for A, for B and for their matrix elements, O(N n^2) memory for one number per energy

`chitk/chiAB.py`, opt medium. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_supercell(9).get_hamiltonian() (162 sites, 324 bands); h.add_sublattice_imbalance(0.2); h.get_chi(q=[0.1,0.05,0.], nk=2, delta=0.05, T=0.05, energies=np.linspace(0,3,100)).

Measured: The result is the same to 1.5e-15. Peak memory of the process 2.26 GB for the current route and 0.46 GB for the prototype, at 162 sites. One unloaded-machine timing is needed from the verifier; the script fits the limits (about 50 s in all). The prototype covers the density (A=B=None) with mode='trace'.

Timing: TIMING responses-4 current=20.0253 proposed=2.6245 maxdiff=1.06e-15, alone on the machine at 4 threads; 162 sites, 324 bands, 4 k-points, 100 energies, best of 3. The ratio is 7.6.

Repair: With the default site projectors chiAB_q hands the rows of every site to the grid sum (gridchi.site_rows) and builds the dense stack only for integration='triangle' and the device (gridchi.dense_operators). gridchi.kernel takes mode= in place of diagonal=, and for mode='trace' it sums <a|A_i|b><b|B_i|a> over the sites, in blocks of sites bounded by _BATCH_ENTRIES, before the frequencies. The diagonal and matrix modes gain only from the dense stack that is gone; sites in blocks for the diagonal were tried and left out, since it took 15.0 s against 8.4 s. 162 sites, 324 bands, 4 k-points, 100 energies, alone at 4 threads: trace 8.06 s and a peak of 2.27 GB before, 3.11 s and 0.69 GB now; diagonal 8.38 s before, 6.33 s now. The trace agrees to roundoff (2e-15), the diagonal and matrix modes on the CPU are bit for bit.

### responses-5. kernel_chern builds and diagonalizes H(k+q) one k-point at a time in Python at every q

`chitk/kernelchern.py`, opt medium. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(tij=[1.0,0.3]); h.add_kane_mele(0.15); h.add_zeeman([0.,0.,3.]); H = h.get_mean_field_hamiltonian(U=8., filling=0.5, mf='ferro', nk=20, tol=1e-8); K = kernelchern.spin_rpa_kernel(H, nk=20); kernelchern.kernel_chern(K, (3.5,4.98), nq=12, full_output=True).

Measured: Same Chern number (1.0), and the energies and the fluxes agree to 2.3e-15 between the current route and the batched prototype. The timing is left to the verifier; the script fits the limits (about 45 s in all).

Timing: TIMING responses-5 current=5.5821 proposed=1.3720 maxdiff=2.28e-15, alone on the machine at 4 threads; honeycomb cell of 2 sites (4x4 Bloch matrices), nk=20 (400 k-points), nq=12, best of 3. The ratio is 4.1.

Repair: LocalSpinKernel builds the Bloch matrices of a batch of k-points with hk_matrix_batch and diagonalizes them in one call, at k and at k+q, and the matrix elements and the masks are array operations over (k, a, b), in batches bounded by gridchi._BATCH_ENTRIES. The pairs of equal occupation, which have no weight, are dropped inside the batch. kernel_chern of the honeycomb magnet at nk=20, nq=12, alone on the machine with 4 threads: 5.74 s before, 0.70 s now. Chern number, energies and fluxes equal to 2e-15; bare response and eigenvalues of the kernel equal to roundoff on an antiferromagnet, a Rashba metal at T=0 and T=0.05 and a sparse chain.

### speed-interacting-3. The velocity-gauge second harmonic calls BLAS on one 2 x 2 matrix at a time, for every k-point, frequency and pair of directions

`conductivitytk/shg.py`, opt medium. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(1.0); h.get_shg_conductivity(energies=np.linspace(0.,4.,200), nk=60, delta=0.05), every other keyword at its default. Also the spinful cell at nk=40, and 3x3 and 4x4 supercells.

Measured: Ratio current over proposed in the script, preliminary, on a machine that was not idle: about 4.7 at n=2, 3.6 at n=4 (the spinful default), 1.3 at n=18, 1.6 at n=32. Largest difference 3.2e-14 for a response of 0.11.

Timing: Alone on the machine, 200 frequencies: n=2 nk=60 1.976 s against 0.517 s (3.8x), n=4 nk=40 1.175 s against 0.483 s (2.4x), n=18 nk=10 0.483 s against 0.464 s (1.0x), n=32 nk=6 with xxx only 0.427 s against 0.191 s (2.2x). TIMING speed-interacting-3 current=1.97623 proposed=0.517002 maxdiff=3.17613e-14. The finder gave 4.7, 3.6, 1.3 and 1.6. The script was not changed.

Repair: shg._sigma2_velocity_jit runs in parallel over 32 fixed groups of k-points, with blocks of 16 frequencies stacked in one matrix product and work arrays allocated once per group. n=2, nk=60, 200 frequencies: 3.02 s to 1.17 s, one frequency 0.087 s to 0.088 s, not isolated, 2 threads; max difference 3.8e-14 of 0.106 (roundoff).

### speed-interacting-4. The exciton density of states makes one BSE matvec per Chebyshev moment, where the product identity gives two moments per matvec

`bsetk/spectral.py`, opt medium. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(1.0); V = density_interaction(h,Vr=lambda r1,r2: 0. if np.allclose(r1,r2) else 0.8/np.sqrt((r1-r2).dot(r1-r2)+0.25)); h.get_exciton_kdos_bands(V=V, nk=18, nq=4, energies=np.linspace(1.5,3.,200), delta=0.05). Also nk=10 with nq=4, and the spinful cell with nk=10 and nq=2.

Measured: Ratio current over proposed in the script, preliminary, on a machine that was not idle: 1.7 to 2.0. Largest difference 2.0e-15 for a density of 0.87 (6.7e-15 of 3.8 in the spinful case).

Timing: Alone on the machine: nk=10 nq=4 1.955 s against 1.071 s (1.83x), spinful nk=10 nq=2 3.806 s against 1.663 s (2.29x), nk=18 nq=4 delta=0.05 7.355 s against 3.931 s (1.87x). TIMING speed-interacting-4 current=7.35486 proposed=3.93145 maxdiff=1.22125e-15. The script was not changed.

Repair: _Chebyshev.trace without an operator (P is R) takes the moments from the product identity, two per matvec, through the new chebyshev.resolvent_trace; its recursion and the check of the diagonal moments are shared with resolvent_braket (_product_moments), with the products of equal columns only (_column_inner); with an operator the full recursion stays Alone on the machine, get_exciton_kdos_bands: nk=10 nq=4 2.30 s to 1.50 s (1.5x), spinful nk=8 nq=2 2.02 s to 1.18 s (1.7x), nk=18 nq=3 5.65 s to 2.96 s (1.9x), exact trace at nk=5 0.23 s to 0.12 s. The density of states agrees to roundoff (1.2e-15 of 0.87, 5.3e-15 of 3.5); with an operator and for the structure factor the numbers are the same bit for bit

### speed-interacting-5. The nonlinear response (shift current, harmonic generation, third order) does one numpy sweep over all the k-points per frequency

`conductivitytk/nonlinearkernel.py`, opt medium. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(0.5); h.add_haldane(0.03); h.get_shift_current(energies=np.linspace(0.,4.,201), nk=50, T=0., delta=0.05, components=['xxx','xyy','yyy']). Also h.get_nonlinear_conductivity(order=3, energies=np.linspace(0.,4.,201)[1:101], nk=30, components=['xxxx']), and the 3x3 supercell with get_nonlinear_conductivity(order=2, frequencies=(1,-1), energies=np.linspace(0.,4.,201)[1:51], nk=10, components=['xxx']).

Measured: Ratio current over proposed in the script, preliminary, on a machine that was not idle: 3.4 for the shift current, 4.2 for the third order, 1.2 for the 3x3 supercell. Largest difference 3.5e-14 for a response of 0.065, and 1.2e-13 for one of 1.7.

Timing: Alone on the machine: shift current n=2 nk=50, 201 frequencies, 1.938 s against 0.436 s (4.4x); third order xxxx nk=30, 100 frequencies, 0.229 s against 0.044 s (5.2x); second order xxx of the 3x3 cell nk=10, 0.216 s against 0.096 s (2.2x). TIMING speed-interacting-5 current=1.93799 proposed=0.435884 maxdiff=3.53532e-14. The script was not changed.

Repair: nonlinearkernel._recursion_jit, a numba kernel that reads the plan of _program as arrays, replaces the numpy sweep of _batch_sum on the CPU; _row stays for the device. shift current n=2, nk=50, 200 frequencies: 3.45 s to 0.62 s, not isolated, 2 threads; max difference 4.1e-15 of 0.062 (roundoff). One frequency at nk=60: 0.062 s to 0.095 s, a single noisy reading.

### speed-interacting-6. The Anderson lattice solves one small rotor eigenproblem per moment in Python at every point of the search on the multipliers

`scftk/andersonlattice.py`, opt medium. Verdict: confirmed.

Case: L=20; g = geometry.chain().get_supercell(L); g.dimensionality = 0; h = AndersonLatticeHamiltonian(g.get_hamiltonian(has_spin=True)); h.get_mean_field_hamiltonian(U=4., V=1.0, electrons=2*L-1, T=5e-3)

Measured: Ratio of the whole mean field in the script, preliminary, on a machine that was not idle: 3.1 at 20 moments and 2.3 at 6. The quasiparticle weights are equal (0 difference at L=20, 1.5e-13 at L=6). The batched rotor against rotor_state for 20 random (U,h,A): free energy, L and chi equal to 1e-15, X to 1.1e-16.

Timing: Alone on the machine: chain of 20 moments (finite), U=4, V=1, 39 electrons, T=0.005, 3.756 s against 0.876 s (4.3x). TIMING speed-interacting-6 current=3.75636 proposed=0.875884 maxdiff=0. The script was not changed; it serves the calls of the loop from a batch, so a direct repair can only be a little faster.

Repair: OPEN

### speed-interacting-7. A Wannierization spends most of its time searching the neighbours of every k-point among 1331 copies of the whole mesh

`wanniertk/wannierpy/_engine/kmesh.py`, opt medium. Verdict: known.

Case: h = geometry.kagome_lattice().get_hamiltonian(has_spin=False); h.get_wannier_hamiltonian(bands=[0,2], nk=14, num_iter=100); and h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(0.8); h.get_wannier_hamiltonian(bands=[0,0], nk=12, num_iter=100).

Measured: Ratio of the whole get_wannier_hamiltonian call in the script, preliminary, on a machine that was not idle: 6.2 for the kagome lattice at nk=14 and 5.7 for the honeycomb at nk=12. The search is quadratic in the number of k-points, so the gain grows with nk. The neighbour lists (k2, G, b, weight) are identical at every k-point, 0 difference, with the padded shifts included (nntot=8). The bands of the Wannier Hamiltonian at five random k-points differ by 3.7e-13.

Timing: Alone on the machine, the whole get_wannier_hamiltonian call: honeycomb one band nk=12 3.052 s against 0.408 s (7.5x), kagome three bands nk=14 6.693 s against 1.133 s (5.9x). TIMING speed-interacting-7 current=6.69258 proposed=1.13343 maxdiff=3.65263e-13 (bands of the Wannier Hamiltonian at five k-points). The script was not changed.

Repair: kmesh_get takes the shifts b at the first k-point only and finds k+b of every k-point with one lookup in a periodic KD tree of the mesh (_neighbours), G as the integer part, in every branch (automatic shells, fixed shells, gamma_only); bk, wb, bka and neigh are the same for every k-point; the error of a mesh that is not regular stays and gives the distance of the neighbor to the mesh Alone on the machine, the whole get_wannier_hamiltonian: honeycomb one band nk=12 3.54 s to 0.39 s (9.2x), kagome three bands nk=14 6.65 s to 0.97 s (6.9x). The neighbor lists (k2,G,b,weight) are the same sets at every k-point, difference 0, for chain, bichain, zigzag ribbon, square, oblique, cubic, diamond, honeycomb with an anisotropic mesh, fixed shells and gamma_only; their order changes at the k-points after the first, so the bands of the Wannier Hamiltonian agree to roundoff (3.7e-13)

### speed-single-particle-3. The LDOS map at one energy diagonalizes H(k) with all its eigenvectors, where one inversion per k-point gives the same map

`ldos.py`, opt medium. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(); add_haldane(0.05); add_exchange([0,0,0.2]); h = h.get_supercell(9) (324 orbitals); h.add_onsite(lambda r: 0.3*cos(r[0])*sin(1.3*r[1])); h.get_ldos(e=0.2,delta=0.02,nk=4,nrep=1,write=False)

Measured: One eigh with vectors per k-point now, one inversion per k-point in the prototype. At AUDIT_SMALL=1 (36 orbitals, 9 k-points) maxdiff 1.2e-16 for a largest LDOS of 0.021.

Timing: TIMING speed-single-particle-3 current=0.9229 proposed=0.2465 maxdiff=5.773e-15 (324 orbitals, 16 k-points, 4 threads, alone): 3.7 times.

Repair: ldos.py and ldostk/ldoswaves.py: h.get_ldos() at one energy with every state takes the diagonal of one inverse per k-point, ldos_green, and not the eigenvectors. An option such as num_bands, a non-Hermitian Hamiltonian or an operator that is not linear keeps the diagonalization. Equal to 5e-15 for a spinless, spinful, Nambu and sparse honeycomb Hamiltonian, without an operator and with valley, sx, sy and sz. Honeycomb 12x12, nk=4: 1.78 to 0.39 s, on a shared machine at 2 threads.

### speed-single-particle-4. The surface spectral function builds and checks the chain at transverse k again at every energy

`greentk/kchain.py`, opt medium. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(); h.add_haldane(0.05); h.add_exchange([0,0,0.2]); h.get_surface_kdos(energies=np.linspace(-1,1,100),delta=0.02,write=False), so 100 k-points (nk is the number of energies) times 100 energies

Measured: 10^4 preparations and 10^4 Bloch sums now, against 100 of each in the prototype. At AUDIT_SMALL=1 (10 k-points, 10 energies) maxdiff 0 on the surface and the bulk spectral functions, for a largest value of 44.

Timing: TIMING speed-single-particle-4 current=3.3569 proposed=1.4641 maxdiff=0.000e+00 (100 k-points times 100 energies, dimension 4, 4 threads, alone): 2.3 times.

Repair: green_kchain_evaluator prepares the chain once per k-point and only decimates at every energy (greentk/kchain.green_chain, shared with green_kchain_NN); green.interface_multienergy makes its chains once too. The commented-out old evaluator is removed bit for bit: surface_multienergy with both reverse, hs as a matrix and as a function, interface_multienergy with dh1, a cubic lattice, chains with second and third neighbor cells

### speed-single-particle-5. Bands with an operator on a folded supercell do one operator product and one small eigh per degenerate level, and one product per state for the valley

`operatortk/degenerate.py`, opt medium. Verdict: confirmed.

Case: h = geometry.honeycomb_lattice().get_hamiltonian().get_supercell(5).get_dense() (100 orbitals); h.get_bands(operator="valley",nk=200,write=False)

Measured: Profile of the same cell with a Haldane term and an exchange at the default nk=400: 15968 calls of _diagonalize, and 72032 calls of the valley function on single states. The prototype does one product and one stacked eigh per level size and k-point. At AUDIT_SMALL=1 (36 orbitals, 20 k-points) maxdiff 1.2e-15 on the energies and on the valley of every state.

Timing: TIMING speed-single-particle-5 current=1.4478 proposed=0.8369 maxdiff=2.331e-15 (100 orbitals, 200 k-points, 4 threads, alone): 1.7 times. The same bands with no operator take 0.3429.

Repair: the named operators valley, valley_x, valley_y, valley_upper and valley_lower are applied to all the states of a k-point in one product (columns=True, set in the registry). The stacked diagonalization of the degenerate levels in degenerate.resolve is not built bands and valley values equal to 2e-14, 3e-13 at most for valley_x and valley_y, on folded cells, a bilayer and generic cells

### superconductivity-6. The averaged pairing readouts build and square the full Bloch matrix at every k-point, when the average is a sum over the real-space bonds

`sctk/dvector.py`, opt medium. Verdict: confirmed.

Case: g=geometry.triangular_lattice().get_supercell(9) (81 sites); h=g.get_hamiltonian(is_sparse=False); h.add_onsite(0.6); h.add_swave(0.2); h.add_pairing(delta=0.1,mode='pwave',d=[1.,0.5j,0.3]); orderparameter.singlet(h,nk=10), h.get_dvector_non_unitarity(nk=10), h.get_average_dvector(nk=10).

Measured: Same numbers to 5.3e-15: singlet 12.96, non-unitarity per site (-0.018, 0, 0.06), averaged squared d-vector (0.06, 0.015, 0.0054). The prototype works on the hoppings only and holds no k-mesh.

Timing: Triangular 9x9 supercell (81 sites, 324x324 Nambu, dense), onsite 0.6, s-wave 0.2, pwave 0.1 with d=[1,0.5j,0.3], nk=10, the three calls orderparameter.singlet, get_dvector_non_unitarity and get_average_dvector together, alone on the machine at 4 threads. TIMING superconductivity-6 current=1.9206 proposed=0.0357 maxdiff=5.33e-15, 54 times.

Repair: OPEN

### superconductivity-7. mode='ED' of the orbital magnetization takes the diagonal of U^dag m_z U with a three-operand einsum that never reaches BLAS

`topologytk/orbitalmagnetization.py`, opt medium. Verdict: confirmed.

Case: g=islands.get_geometry(name='honeycomb',n=12,nedges=6) (864 sites); h=g.get_hamiltonian(has_spin=False); h.add_haldane(0.1); h.get_orbital_magnetization(fermi=np.linspace(-0.2,0.2,5),mode='ED').

Measured: Same magnetization, (-33.852, -17.604, 0, 17.604, 33.852), with a maximum difference of 3.2e-13.

Timing: Honeycomb flake n=12, nedges=6, 864 orbitals, spinless, add_haldane(0.1), five Fermi levels, alone on the machine at 4 threads. TIMING superconductivity-7 current=5.3059 proposed=0.5066 maxdiff=7.82e-14, 10.5 times.

Repair: _magnetization_ed keeps m_z sparse and takes the diagonal as sum(conj(U)*(mz@U)). Same numbers to 3.1e-14 on values up to 6.6 (flake of 96 sites at T=0 and T=0.07) and 2.7e-15 on a spinful flake with Rashba and exchange. The verifier measured 5.31 s to 0.51 s at 864 orbitals.

### superconductivity-8. The Chebyshev coefficients of the Fermi function come from a dense table of M by 4M cosines, whose memory grows as 1/delta^2

`topologytk/orbitalmagnetization.py`, opt medium. Verdict: confirmed.

Case: g=islands.get_geometry(name='honeycomb',n=10,nedges=6) (600 sites); h=g.get_hamiltonian(has_spin=False,is_sparse=True); h.add_haldane(0.1); h.get_orbital_magnetization(fermi=np.linspace(-0.2,0.2,5),delta=0.003,ntries=4,seed=1,scale=3.3), M=4070.

Measured: Table of 0.53 GB at M=4070, against 16280 numbers per Fermi level for the transform. Same magnetization, with a maximum difference of 2.6e-12.

Timing: Honeycomb flake n=10, nedges=6 (600 sites), spinless, sparse, add_haldane(0.1), delta=0.003, ntries=4, seed=1, scale=3.3 (M=4070), alone on the machine at 4 threads. TIMING superconductivity-8 current=2.3350 proposed=1.0350 maxdiff=2.66e-12, 2.3 times.

Repair: kpmkubo._chebyshev_coefficients(f,M), a discrete cosine transform on its own 4M nodes, replaces the dense table of cosines in _magnetization_kpm and in kpmkubo.sum_rule_weight. absorptive keeps _phi. Same numbers to 7.1e-14 on values up to 10.7 (KPM magnetization, delta=0.02, T=0 and 0.07, and a scalar Fermi level) and 1.1e-16 for sum_rule_weight. The verifier measured 2.3 s to 1.0 s at 600 sites and delta=0.003, and a peak memory of 1.06 GB to 0.002 GB on 96 sites.

### ultracell-keldysh-7. The finite-temperature dI/dV solves one scattering matrix per call of scipy's quad, where the selfenergies and the matrices of a whole round of panels can be computed at once

`transporttk/thermaldidv.py`, opt medium. Verdict: confirmed.

Case: g = geometry.square_ribbon(4); hn = g.get_hamiltonian(); hn.add_onsite(0.3); hs = hn.copy(); hs.add_swave(0.1); ht = heterostructures.build(hn,hs); ht.delta = 1e-6; ht.set_coupling(0.3); ht.didv(energy=0.05, temp=0.01).

Measured: The script timings/ultracell-keldysh_7.py times both on this case; it was only tried on a loaded machine, so no timing is quoted. At zero temperature the batched scattering matrix equals ht.didv to the printed 8 digits at three energies. At temp=0.01 the results are 0.3853827 and 0.3853820. The difference of 7e-7 is inside epsrel=1e-4, and probably comes from the panels at the gap edge, where the prototype raises the broadening of the leads for the whole round and not for the one energy that needs it.

Timing: TIMING ultracell-keldysh-7 current=6.9025 proposed=2.8194 maxdiff=7.17e-07 (alone, 4 threads; square ribbon of width 4, spinful with Nambu, 16 orbitals per lead cell, a 32x32 matrix per energy, 525 energies in the current route). 2.4 times.

Repair: OPEN

### kernels-4. The triangle optical conductivity sums the band pairs of the spin copies one by one: 30 pairs of 8 bands have 8 different transition energies

`conductivitytk/kubosimplex.py`, opt low. Verdict: confirmed.

Case: timings/kernels_4.py: honeycomb supercell (2,1) with sublattice imbalance 0.4 and an onsite ramp 0.2*x, spinful (8 bands), set_filling(0.5,nk=20), get_optical_conductivity(energies=200 points on [0,4],nk=128,T=0.02,delta=0.02,integration='triangle')

Measured: 30 pairs merge to 8. Largest difference 2.8e-15 on a maximum of 1.084 at nk=128, and 1.5e-14 at nk=32. The timing is left to the verifier.

Timing: TIMING kernels-4 current=3.360 proposed=1.633 maxdiff=2.77e-15 (alone on the machine, 4 threads; 8 bands, nk=128, 200 energies on [0,4], T=0.02, delta=0.02, 30 pairs to 8)

Repair: kubosimplex.merge_pairs, the same step for the band pairs of the linear conductivity, in sigma_triangle and, by sets of bands, in sigma_qtci. 8-band cell, nk=128, 200 energies: 5.13 s to 2.41 s, not isolated, 2 threads; max difference 2.6e-15 of 1.08. Without degenerate bands bit for bit.

## Cases met on the way

These have no entry above. The verifiers, the authors of the repairs and the reviewers met them,
and each one was measured before its repair.

### extras-3

check.require_hermitian is called where the electron-hole pairs are built: PairBasis (magnons, excitons, Goldstone residual, excitonic optics), PairOracle (solver qtt), screening.static_polarizability (get_polarizability, get_screened_interaction) and TruncatedTDHF. Gapped two-site chain with gain and loss +-0.5i: polarizability, exciton energies, oracle transition energies and magnon energies were those of the chain without them, difference 0.0; NotImplementedError now. The real-space operator took H with the gain and the density matrix of a Hermitian solver, it refuses too. Hermitian Hamiltonians are not changed.

### extras-1

multicell.hk_gen of a sparse Hamiltonian is one closure for 1D, 2D and 3D and carries its matrices and lattice vectors as sparse_bloch_data; htk.eigenvectors.bloch_sum_batch scatters the entries of each matrix times its phases into the dense stack. bloch_data is left to the dense arrays that other routines read. 2 threads, shared machine, same script: 100 orbitals and 900 k-points 0.685 s to 0.071 s, 16 orbitals and 900 k-points 0.477 s to 0.0066 s, 784 orbitals and 36 k-points 0.270 s to 0.070 s. The stack agrees with f(k) to 6e-17 in 1D, 2D, 3D, Nambu and non-Hermitian, at k-points on and off the mesh.

### extras-2

superconductivity.time_reversal_dense exchanges up and down with four index slices instead of a three-operand einsum 2 threads, shared machine: add_swave of a dense honeycomb cell of 200 sites 0.417 s to 0.110 s, difference 0.0

### extra-relax-sublattice-labels

relax.py takes the two sublattices of each layer from the direction of its bonds (_bond_sublattice), not from g.sublattice, whose labels specialgeometry.multilayer flips from layer to layer. multilayer_graphene, per cell: l=[0,0] 3.9577 -> 17.617 (the AA maximum), l=[0,2] -> -0.2435 (AB minimum; it was 8.6868 with the orientation already right).

### extra-multimultilayer-no-sublattice

twisted_multimultilayer joins the sublattice only when every layer has one, and has_sublattice is False otherwise. AttributeError -> a periodic twisted cell for triangular_lattice and triangular_lattice_tripartite (m0=2: 38 and 114 sites, all with 6 neighbors).

### extra-generalized-not-hexagonal

sixty_degree_layer_cell refuses with a ValueError a layer whose lattice vectors are not of equal length at 60 or 120 degrees, in generalized_twisted_multilayer and twisted_multimultilayer. Two square layers, m0=2: 36 sites with broken bonds and no message -> ValueError.

### extra-apilate-sublattice

apilate repeats the sublattice in every layer and drops the supercell record of the single layer. get_zigzag_bilayer(): 160 sublattice values for 320 sites -> 320.

### extra-V3 bulkedge_function

with invariances-1 see invariances-1

### extra-V3 set_finite_system 3D

set_finite_system leaves a single-cell 0d Hamiltonian, with no hopping to other cells cubic n=2: 6 hoppings left before, none after; the levels are the same

### extra-V3 Geometry.remove

g.remove(i) takes a list, tuple, array or range of indices, negative ones from the end, and raises IndexError out of range remove((0,1)), remove(range(2)), remove(-1) and remove([-1]) removed nothing, an array raised; an index and a list as before

