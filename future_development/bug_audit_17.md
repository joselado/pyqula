# The seventeenth sweep: twenty areas read for wrong numbers, 24 December 2026

This sweep looked for bugs, and a second pass on 25 December repaired them (next section). Twenty agents read one area of the package each, with a preference for the
files that the earlier records name least, and ten other agents tried to refute what was reported, each
with a check of its own by another route. The code read is 1549d917, the merge of the qtci work of the same
day. The runs were small, on one workstation.

The second readers confirmed 104 candidates and refuted 2. Five of them were found twice, so there are 99
different findings. All of them are closed: `new-fermi-1` and `new-fermi-2` on the same day, the others in the pass of
25 December. The repairs written with each finding are the proposals of the hunt.

## The repair pass of 25 December 2026

The findings that the hunt left open are closed. In each group one agent wrote the repair, another one
read it with scripts of its own, and the first one corrected what was found. The second reading was needed: it
found an error in most of the groups. The findings below are left as they were written, so "Now" is the code
23878d97 and "Repair" is the proposal of the hunt. Where the repair in the code is another one, it is
listed here.

### What users will see

Numbers that change, always toward the value of an independent route:

- The Chern number with an operator, `h.get_chern(operator=)`, and the operator-weighted curvature. The derivatives of H are
  taken at fixed positions of the sites, so the number does not depend on the cell in which a site is written.
- `delta=None` in the Green's function route of the topology follows the largest hopping, so the number does not depend on
  the unit of energy.
- `h.get_transverse_spinchi()` without `q` is the average over the mesh and not the response at Gamma.
- The RKKY interaction in `mode="pm"` of a magnetic or Rashba host. It is taken from four energies. In a metal with a
  partly filled shell it grows as 1/dj, so check that it does not change with `dj`.
- `evolve_local_state` and `evolve_chi` go forward in time, with exp(-iHt). With a flux the packet of
  `examples/0d/timeevolution` turns the other way.
- Excitons and magnons of a state from `meanfield.hubbardscf`, whose interaction is stored on one side.
- The labels of `h.identify_symmetry_breaking()` and of the pairing. They do not depend on the axis of the moment, on the phase of
  the pairing, on the cell or on the unit of energy. The keyword `tol` is in units of the largest hopping.
- The scattering matrix and the surface Green's functions with a hopping that reaches two cells, and in small or large
  units of energy.
- `extra_delta_central` acts on the central region only.
- The Floquet-Keldysh current with a pairing on the bonds, such as a p-wave lead, and an island of several sites.
- `didv` with a list of energies and a temperature.
- The Chern number modulo n, the corner charge and every quantity that reads fractional coordinates, after `g.set_origin()`,
  `g.center()` or a rotation.
- `h.get_wannier_hamiltonian()` in small units of energy. The default `cutoff=None` is 1e-6 of the width of the widest band.
  Functions that sit far apart in the cell get their right centers also on a mesh of one k-point.
- `wannier.read_hamiltonian` and its supercell keep every hopping of the file, and the spin-orbit coupling of p orbitals from a
  file has the order of the file.
- V1, V2, V3, J1, J2, J3, `tij=[...]` and the pairings on the nn-th shell, for positions that are rounded. A shell is 0.4% of
  the shortest distance wide.
- The Haldane and Kane-Mele terms when the bond length is not exactly one, as after a rounding of the positions.
- The entanglement of a region, which is made of whole cells.
- The spin susceptibility of the Anderson lattice (see below).
- `h.add_strain()` leaves the onsite terms alone, and the buckling pattern has the period of an n x n supercell.
- `image2island` gives the island with the top of the image towards +y, and does not cut a tall image.
- `classicalspin`: a site is not coupled with itself, the minimum is chosen with the field included, and `vspiral`
  turns counterclockwise for a positive wavevector. `anneal()` keeps the lowest state that it visited.
- The composite-fermion Hall conductivity of a left-handed cell, and of a gapless filling, which has no value.
- `three_band_tmdc_multilayer` with "H" repeats after two layers and with "R" after three, `tdbg` and `multilayer_graphene` use the
  given distance in the positions and in the hopping, and `H2HFH` couples each orbital with its own localized site.
- The nonlinear Drude and dc conductivities of a crystal that is not along x. `components=None` returns the axes that the
  lattice reaches, so a chain along y has the key `yyyy`.
- `h.get_total_energy(use_kpm=True)`, whose scale and center are the ones of the spectrum. `kpm.ldos(x=)` is evaluated at x.
- The atomic LDOS maps, of a flake and of a periodic system. They do not depend on the drawn window (see below).
- The LDOS of an embedding at the images of a site, its `DOS.OUT`, its `get_kdos` (a factor 1/pi), and the energy of the in-gap
  state with two impurities.
- `commensurate_potential` in 1D uses `n=`. The skyrmions and the vortices have the period of the cell. The radius of a skyrmion is
  at most a third of the shortest lattice vector, which changes elongated cells, such as 12x8, where the old texture was only
  different and not wrong.
- The average non-unitarity of a pairing, which was zero in a supercell.

Calls that raise now, with what the message asks for:

- `window=`, `max_waves=` and the selection of states in the Green's function routes and in a sector.
- The linear response RKKY of a spin-split host, the winding kernel with an interaction between sites, and the charge response of a
  Nambu cluster.
- `neig` below the number of excitons asked.
- `add_modified_haldane`, `add_anti_kane_mele`, the valley operator and the valley exchange without two sublattices, and
  every term of this family when no bond has length one. At zero strength they do nothing.
- A Kondo or Anderson lattice with a Nambu, spinless or non-Hermitian host.
- `generate_spin_spiral` of a finite system.
- `vspiral` with a coupling or a field that changes under its rotation, such as a Dzyaloshinskii-Moriya vector in the plane.
- A relaxation of graphene that is not converged (`RelaxationConvergenceError`), and the relaxation of a geometry that is already relaxed.
- Keywords that a mode does not read in `h.get_dos()` and `h.get_kdos_bands()`, unknown keywords of the twisted multilayers, and
  `d=` together with a pairing given as a function.
- The Berry curvature dipole of a layer out of the xy plane.
- A pairing set by hand on the coupling between two normal leads, or on the left coupling of a junction with a central region when
  only the right lead is superconducting. The potential of that condensate is not defined there.
- A commensurate potential, a vortex or a harmonic skyrmion that does not have the period of the cell or vanishes on every site.
- `xyz` and VASP files with a wrong number of names, and hopping files whose size is not the one of `wannier.win`.

Removed, since nothing called them: six functions of `multilayers.py`, `sculpt.center`, `multicell.rotate`, `wannier.rotate90`,
`get_indexes`, `get_projected_atom_names` and `convert`, `angular.angular_momentum`, `strain.simple_strain_matrix`, the jax functions of
`classicalspintk/align.py`, and the keywords `nrep=` of `relax`, `dl=` of the atomic LDOS, `random=` of the KPM energy and `n0=`,
`normalize=` of `aahf1d`.

### Decisions, with the reason

- Anderson lattice, `kondo-anderson-4`. The response is chi = L + (X - L) i delta/(i delta - w) iG/(iG - w), with L the
  Lindhard sum, X the static isothermal response and G=5T. A smooth weight of the pairs was tried first. It gave a slope of Im chi at
  small frequency 1.6 times too large and lost the commutator sum rule in a field. Without the factor G the spin weight
  grows with the largest frequency. With it, chi(0) is the derivative of the magnetization for every delta, and U=0 is the same as
  no U. For delta much larger than T the response at finite frequency depends on G: at T=0.01 and delta=0.05 the spin
  weight at q=1/4 goes from 0.31 to 0.37 between G=3T and 10T, and the exact one is 0.313.
- Atomic LDOS, `embedding-ldos-8`. For a flat layer in the plane z=0 the integral over one unit cell is the DOS. For sites out of the
  plane the states are normalized over the volume, so the map decays with the height as in STM, and the map is multiplied by a
  constant that keeps the one of an isolated orbital. The two rules do not join: when a honeycomb layer buckles by 0.01 the
  intensity changes by a factor between 0.8 and 3.5 that depends on the energy, and the shape by at most 5%. One rule for both,
  the volume, has no jump, but the map of a flat layer does not integrate to the DOS then.
- Symmetries of a mean field, `topology-rest-2`. An indicator (parity Z2, Z4, Chern modulo n, corner charge) of a state that has the
  symmetry only up to the error of the loop is given when the direct gap over the zone is above twice the term that breaks it, since
  no level moves more than that. `symmetries=` of the Wannierization takes only strict symmetries, since the average over a broken
  one closes a real gap.
- Width of a shell, `geometry-hoppings-2`: 0.4%. A wider one joins the two bonds of a honeycomb with 1% strain. Equal bonds that
  spread by more than this still split. For bonds 0.997, 0.997 and 1.003 the default hopping keeps three neighbors and V1 two.
- Conductance with a projector, `transport-3`: the Landauer formula reads the scattering matrix as it is, and `didv` the unitary
  one. The two differ when the matrix loses current (0.939 and 0.741 in one case), and the docstring says so.
- `generate_spin_spiral` stays clockwise, as `global_spin_rotation` is documented, and `vspiral` is counterclockwise. The same
  spiral is `qspiral=-vspiral/2`.
- J of `H2HFH` joins only localized sites of the same rank at their positions, so every localized band disperses.
- A KPM keyword without effect is refused and not ignored.

### What stays open

- The curvature path and map of the Green's function route are wrong for an onsite energy of 1e4 t, and no delta cures
  it. `berry_green_batch` is the route to use there. At the point tested they are 0.5% from the Wilson loop.
- `dos.surface_dos` in 2D refuses a hopping that reaches two cells.
- The causality check of `greentk/rg.py` has an absolute scale (read, not run).
- The KPM total energy keeps its stochastic error of 1 to 2 percent.
- `evolve_chi` for one site is the sum of the moduli over the spin, as its docstring says.
- `h.identify_symmetry_breaking()`: the test of "No symmetry breaking" and the labels from the guesses sum over the sites, so close to
  `tol` they depend on the cell. The first two labels of a magnet are found with a random projection.
- The skyrmion profile has a jump at its radius, and the harmonic skyrmion has charge -5 on cells with too few sites.
- `get_wannier_hamiltonian` of a 2x1 square lattice with Rashba, exchange and pairing at `nk=4`: 16 overlaps are exactly negative
  and roundoff picks the branch, so the spread goes from 2.46 to 2.61 with the way the crystal is written. Interpolated bands
  move when a site is written in a far cell (up to 0.13 for kagome), since the hoppings do not use the minimum distance.
- The edge of a frozen window that is exactly on a level is decided by roundoff.
- The jump of the atomic LDOS between a flat and a buckled layer, see the decision above. The map of an operator such as `sy` does not
  integrate to the DOS weighted with that operator, since the overlap of the orbitals enters it.
- The bubble of the Kondo lattice, `get_moment_spinchi`, keeps the broadened static part.
- The sum of a geometry that has no sublattice attribute and one that has it raises an `AttributeError`.
- `skeleton.image2island` cannot run and has no caller.
- States very close to a transition are refused by the rule of the gap, although their invariant would be right.
- Closed in `bug_audit_18.md`: `topology.z2_invariant` gave -1 for a trivial Kane-Mele state with a small gap at K (spin-orbit 2e-3,
  staggered mass 1.5e-2), up to `nk=900`.
- Closed in `bug_audit_18.md`, where the call is refused: `KondoLatticeHamiltonian.get_mean_field_hamiltonian()` called on a state that is
  already converged gave an energy of -2.752 where the loop from the host gives -1.024, with no message.
- `h.has_time_reversal_symmetry()` takes its tolerance from the largest element of H, so with a huge onsite energy a small term that breaks the
  symmetry can pass.
- A commensurate wave that is not along the lattice vector on `triangular_ribbon` was not settled.
- In the atomic LDOS, levels that are equal to 1e-8 are treated together and the others one by one. A splitting of 1e-7 changes the map by up to
  38% for that reason, as the docstring says.

A correction to an older record: `bug_audit_2.md` clears an interaction that is stored on one side, v[i,j]=U without v[j,i]. That holds for
the mean field. The response routines read v as it is, which was `bse-1` and `bse-3`.

### Tests

The suite collects 1944 tests, 125 more than before. The whole suite ran on the merged code in four parts: 1944 passed, 1 skipped, no
failure. After it only a refusal, a threshold and three texts of the LDOS changed, and the folders that see them ran again, 138 passed.
15 examples whose output moves ran to the end, 8 of them also on the old code. `examples/2d/kdos_tbg` did not finish in about eight
minutes and was not run on the old code. Its only change is a keyword without effect. Five notebooks were run again. The time of the suite was not measured on an idle machine, and
nothing ran on a card.

## The ones that were repaired first

These give a wrong number with common calls, and no warning:

- `bse-3`: the excitons and magnons of a state from `meanfield.hubbardscf`. The lowest exciton of the honeycomb
  antiferromagnet at U=4 is -1.91 instead of 0.88. A state of `h.get_mean_field_hamiltonian()` is right.
- `chi-1`, `chi-2`: the RKKY interaction of a magnetic or Rashba host, in both modes.
- `chi-5`: `h.get_transverse_spinchi()` without `q` is the response at Gamma and not the local one.
- `geometry-hoppings-1`: `evolve_local_state` runs backward in time when H is complex, for example with a flux.
- `graphene-strain-1`: `h.add_strain()` multiplies the onsite energies, the exchange and the mass too.
- `keldysh-1`: the Floquet-Keldysh current when the pairing of a lead is on the bonds, as in a p-wave.
- `kondo-anderson-4`: the spin susceptibility of the Anderson lattice changes with the unit cell, by a factor
  of up to 2.2.
- `new-green-1`: the Chern number with an operator, when the lattice has no C3 symmetry.
- `optics-1`: the nonlinear Drude conductivity when the lattice vectors are not along the first axes.
- `topology-rest-1`: the Chern number modulo n after `g.set_origin()` or `g.center()`.
- `transport-5`: conductances of 2D leads depend on the unit of energy.
- `transport-6`: `h.get_surface_kdos()` shows the opposite edge when a hopping reaches two cells.
- `wannier-symmetry-1`: `h.get_wannier_hamiltonian()` with hoppings below about 1e-3 in the chosen unit.

A pattern comes back in several areas: a tolerance that is absolute, so the result depends on the unit of energy
or on a rounding of the positions (`transport-5`, `wannier-symmetry-1`, `wannier-symmetry-8`, `topology-rest-2`,
`geometry-hoppings-2`, `geometry-hoppings-3`, `kpm-4`, `new-green-7`).

## Wrong numbers with the default options

### new-green-1. The operator-weighted Chern number depends on which cell a site is folded into, since H(k) and its derivatives are in the cell gauge

It is older than the closed form of the curvature: at 5ac054c2 the first two numbers below are 0.60978 and
0.63847.

`topologytk/green.py:164 and :267` (found also as orbital-magnetism-1)

Now: Valley number of one crystal, nk=24, bonds changed by 40 and 20 percent: 0.60990, 0.63860 and 0.58120
with site B moved by 0, +a1 and -a1. With 10 and 5 percent: 0.60281 and 0.61039 for 0 and +a1. Strained
Kane-Mele with Rashba, operator='sz' (does not commute): 0.30228 and 0.35284. The two cells have the same
spectrum at the k-point checked, and without an operator the integral is the same in every cell.

Right: 0.60034 for the valley in all three cells, and 0.28543 for sz in both, from the same closed form with
H(k), its derivatives and the operator in the canonical gauge of the site positions. A second route of the
package, chern_density(operator='valley',exact_at=[0.]) at nk=8, gives 0.64688 for both cells. At nk=8 the
canonical closed form gives 0.64768 for both and chern gives 0.64945 and 0.65477.

Who meets it: Default options of h.get_chern(operator=...), when the operator does not commute with H or its
eigenvalue changes with k (valley, sz with Rashba) and the crystal has low symmetry. On the unstrained
honeycomb the term cancels (0.596194 in both cells, difference 2e-7). A moire or Kekule cell, where most sites
are not on a C3 axis, may show it too, this was not run. The records already say that the curvature map
without an operator is in the lattice gauge (bug_audit_12 topology-4). This finding is only the zone integral
with an operator, which the docstrings call well defined. The same defect was repaired on 14 December 2026 for
chern_density, dOmega_dE and Omega_rmap only.

Repair: In topologytk/green.py add canonical_generator(h,operator). Without an operator it returns
(h.get_hk_gen(),None). With one it returns the generator u^* H(k) u, with u=canonical_phases(h,k), together
with canonical_operator(h,operator). Use it for hk and operator in berry_green_kfunction (after hermitize is
computed from the original operator) and in berry_green_batch (after closed_form_applies and after contour is
built from the original operator). Checked in the copy verify1/fix: 0.594465 in the four cells and 0.651073 in
the three 2x2 cells. Two consequences. The operator-weighted curvature at each k-point also changes, not only
the integral. And tests/topology/test_green_curvature_kfunction.py [random] then fails, because its reference
_circle takes H(k) in the cell gauge with a random operator; with _circle in the same canonical gauge it
passes (verify1/v5.py). The other 13 tests of the five files I ran on the patched copy pass.

### graphene-strain-1. add_strain multiplies the onsite energies too, so the result depends on the zero of energy and on the order of the calls

`strain.py:6`

Now: Honeycomb (4,1): the levels move by 0.7117, 0.5626, 0.5996, 0.5214, 0.5214, 0.5775, 0.5894, 0.7163
instead of rigidly. Chain with onsite 0.5 and strain 1.2: onsite 0.6 (hopping 1.2).

Right: A rigid shift of 0.6 for all levels, since a constant onsite energy only moves the zero of energy;
onsite 0.5 in the chain, which is what strain first and onsite after gives. The docstring says 'every hopping
multiplied by a factor' and the guide 'multiplies each hopping by sr(r)'. uniaxial_strain and the nematic
functions of FeSe in specialhamiltonian.py return 1 by hand at dr=0, so the intent is to leave the onsite
alone.

Who meets it: The default mode="scalar" (and "non_uniform") on any Hamiltonian that already has an onsite
energy, a Fermi shift, an exchange field, a sublattice mass or an s-wave pairing. No warning is given.

Repair: In strain_matrix, after dr0: if dr0.dot(dr0)<1e-4: continue. The test on zero bond length alone is
better than also asking for the same site, since the onsite terms between orbitals of one atom (three-band
TMDC) are not hoppings either. Checked in verify2/fix: 2.321278 to all digits, Zeeman 0.3, order difference
0.0. The files test_position_dependent_couplings.py and test_complex_terms.py pass.

### graphene-strain-2. graphene_buckling uses the factor sqrt(3/2) where periodicity needs 2/sqrt(3), so the strain jumps at the border of the supercell

`strain.py:109`

Now: The factor of the same bond in the cells 0,1,2,3 is 1.0, 1.0744, 1.1381, 1.1820. The levels change by up
to 0.0233 when the pattern moves by one primitive lattice vector.

Right: The factor must be equal in every cell and the levels must not change. Analytic route: the bond
g1=(1,0) and a1=(3/2,sqrt3/2) give g1.a1=3/2 and |a1|=sqrt3, so omega=2pi/|A1| gives a phase 2pi per supercell
only with the factor 2/sqrt3=1.1547. The code has sqrt(3/2)=1.2247, which gives 1.0607 times 2pi. With 2/sqrt3
the same script gives 7e-16 and 3e-15.

Who meets it: Every use with omega=2pi/|A1|, which is what the two examples (2d/strained_honeycomb,
2d/berry_map_buckling) and both tests of tests/strain do. The comment of the line says 'redefine so that it is
periodic in 2D'.

Repair: strain.py: omega0 = omega0*2./np.sqrt(3.). Checked in verify2/fix: the supercell differences drop to
3e-15 and 7e-15. Two tests move with it. The LDOS sum pinned in tests/strain/test_berry_map_buckling.py goes
from 0.0136649 to 0.0136862. The DOS sum rule of tests/strain/test_strained_honeycomb.py fails with its 60
energies (19.35 of 18), because the spacing 0.119 is much larger than delta=0.01. With 300 and 1500 energies
it gives 17.92 and 17.95, so that test needs a finer energy mesh.

### graphene-strain-5. image2island cuts a tall image silently, since the block of the lattice does not follow the shape of the image

`sculpt.py:341`

Now: Square lattice, all-black image, size=10: 400, 800, 800, 800 sites for a height over width of 1, 2, 3, 4.
Honeycomb at a ratio of 4: 989 sites.

Right: 400, 800, 1200, 1600 sites, the area times the density of one site per unit area. Honeycomb at a ratio
of 4: about 1232.

Who meets it: The default nsuper=4 with an image more than 2 times taller than wide on the square lattice, and
between 3 and 4 times on the honeycomb lattice. A larger nsuper avoids it, but nothing says that the island is
cut.

Repair: sculpt.py: go = g.supercell(int(np.ceil(nsuper*size*max(1.,ny/nx)))). Checked in verify2/fix: 432
sites with nsuper=4 and 8. tests/geometry/test_pseudocurrent_image_island.py passes.

### composite-spinon-2. A gapless composite fermion state is returned as a quantized plateau that depends on nk, since the gap is only the one on the k-mesh

`compositefermion.py:104-119 and 140`

Now: Graphene at half filling: sigma_xy = 0.0 at nk=10 and at the default nk=20, 1.0 at nk=40, with gaps
0.764, 0.351 and 0.184. Only nk=21 and nk=30 give nan, with gap 9e-16.

Right: nan at every nk, as the docstring and the guide state for a closed gap. Two routes: at half filling the
attached flux is 2 flux quanta per cell, an integer per hexagon, so the first-neighbor model is gauge
equivalent to graphene and keeps its Dirac points; and h.get_gap() of the same composite fermion Hamiltonian,
which minimizes over k, gives 0.0.

Who meets it: Default options (nk=20), when the composite fermion bands touch at points that are not on the
mesh, as Dirac points at K for nk not a multiple of 3. The measured case is graphene; a Chern band close to a
transition where its composite fermion gap closes is exposed in the same way by reading. A gap far above the
mesh spacing is not affected.

Repair: In compositefermion._gap_above, keep the band nocc-1 and the band nocc on the mesh, and refine the
lowest local minima (up to 4) of the upper band and the highest maxima of the lower band with Nelder-Mead
inside one mesh step (xatol=fatol=1e-9, well below gaptol). h.get_gap() cannot replace it, since
composite_fermion_gap must be negative for overlapping bands. Applied in verify3/fix/compositefermion.py: nan
at nk=10, 20, 40 (gap 1e-9 to 3e-9). Unchanged are sigma=1/3, 2/5 and 2/3, and nan with gap -1.9825 at nu=1/2.
tests/topology/test_composite_fermion.py passes. A Hall call goes from about 0.6 to 1.1 s to 1.9 to 3.3 s on a
shared laptop. composite_fermion_hall and composite_fermion_gap compute the same gap twice, so passing it on
would recover part of this.

### kondo-anderson-4. The spin susceptibility of the Anderson lattice depends on the choice of the unit cell, by up to a factor of 2.2

`kondotk/spinonchi.py`

Now: Default T=0.01 and delta=0.05, chi^{+-}(q=1/4, w=0): -3.4116 on the 1-site cell and -4.3341 on the 4-site
cell, on the same k-points. With T=0.05, delta=0.05: q=1/8 gives -1.2554 (1 site) and -2.8049 (8 sites), and
q=1/4 gives -1.8434 (1 site) and -2.6772 (4 and 8 sites). The local response (q=None) of a honeycomb lattice
at T=0.1 in a field gives -0.95274 on the primitive cell with nk=(6,4) and -0.96986 on the (3,2) supercell
with nk=(2,2).

Right: The two cells are the same crystal on the same mesh, so chi must agree. The quasiparticle weight Z of
the loop does agree between the cells in t7, and so does the energy in the honeycomb case. The second route of
the package, the same call with U=0. (momentchi.moment_spinchi, the plain Lindhard sum), gives -3.4116,
-1.2554 and -1.8434 in every cell. At delta=1e-5 both cells of the spinonchi route give -7.4515. The cause is
the rule that takes a pair of levels of one Bloch momentum closer than eta=min(delta,T) as a zero-frequency
weight with its exact static value. In a supercell, k and k+G/n have the same folded momentum, so pairs that
are broadened by delta in the primitive cell are counted as degenerate there.

Who meets it: Default options, for any supercell of a metallic Anderson lattice at a q that folds to zero, and
for the local response q=None. A small jump of chi close to q=0 has the same origin. With one site per cell
and q different from zero the rule does nothing. The rule itself is described in anderson_lattice.md and in
the docstring, but its dependence on the cell is not recorded.

Repair: A maintainer decision, since neither simple repair is free. Option A, the one of the finder
(h.dimensionality==0 only for at_zero, and False for the mesh pairs in _add_pairs): checked in verify4/fix,
every cell equals the hand sum and tests/kondolattice/test_anderson_spinchi.py passes. But it breaks what the
rule was built for: the q=0 response of a free moment on a periodic chain (V about 0, T=delta=0.05) falls from
-5 to -8e-9 in a Zeeman field of 1e-6, and the existing tests do not see it. Option B, the eta rule for every
pair whatever its k (checked in verify4/fixb): also independent of the cell and keeps -5, but it changes the
1-site numbers (q=1/8: -0.63357 to -1.25967) and is the version that anderson_lattice.md rejected for jumps up
to 3% in the local response. If nothing is changed, the docstring should say that chi depends on the cell
unless delta is well below the level splittings.

### constraints-scf-1. h.write_hopping() / groundstate.hopping of a spinful Hamiltonian writes only the spin-up hopping, so the file depends on the spin quantization axis

`groundstate.py:66-68`

Now: A chain with hopping 1 only in the spin-down channel writes an empty file, while the same chain with
hopping only in spin up writes its 4 bonds with strength 1.0. For a bond t = 1 + 0.5 s.n the written strength
is 1.5 for n=+z, 0.5 for n=-z and 1.0 for n=x.

Right: The three Hamiltonians with n=+z, -z and x are the same up to a global spin rotation, so the strength
of the bond must be the same number. The sister routine extract.hopping_spinful was already given the
rotation-invariant norm sqrt(sum|t|^2/2), which is sqrt(1.25)=1.118 for the three. The spin average (Tr t)/2 =
1.0 is also invariant, and it keeps a sign and a phase for mode='real' and 'imag'.

Who meets it: Default options of h.write_hopping() on a spinful Hamiltonian with a spin-dependent bond: the
Fock term of an intersite V in a magnet, spin-orbit coupling, a spin-dependent hopping.
examples/2d/spontaneous_rashba does this (Zeeman field plus V1 and V2). Spin-independent hoppings are written
correctly. It is an output file, and no other observable reads it.

Repair: In groundstate.hopping, for a spinful Hamiltonian: mode='abs' takes extract.hopping_spinful(h.intra),
with both orders of each pair to keep the file as it is now, and mode='real' or 'imag' takes the spin average
(m[0::2,0::2]+m[1::2,1::2])/2. Checked for 'abs' in verify4/fix: 1.077 = sqrt(1+0.4^2) for the four axes. The
'real' and 'imag' branches were written and not run.

### constraints-scf-2. identify_symmetry_breaking depends on the phase of the pairing and on the spin axis of an antiferromagnet

`meanfield.py:426-431`

Now: Square lattice, U=-2.5, filling 0.3, nk=8. Seeded with an s-wave pairing 0.3, the list is ['s-wave
superconductivity','up-down pairing','Spin-singlet superconductivity']. Seeded with 0.3j, the converged gap is
0.41287j and 's-wave superconductivity' is missing. The total energy is the same in both, -1.6762018628.
Honeycomb, U=3, nk=6: the Neel state along z gives ['magnetic','antiferro'], and along x or y it gives only
['magnetic'], with the same energy -1.68091601.

Right: A global phase of the pairing is a gauge, and without spin-orbit coupling the direction of the Neel
vector is free. The equal total energies confirm that these are the same states, so the lists must be equal.
The reason is that the difference is projected on one real s-wave matrix: the pairing block and its Hermitian
conjugate then add -i and +i and cancel. The antiferro reference is only along z.

Who meets it: scf.identify_symmetry_breaking() with default options. It is documented by about ten examples.
For the pairing it needs a purely imaginary gap (a phase within the tolerance of pi/2), for instance from an
imaginary seed. For the antiferromagnet it happens for every in-plane Neel state.

Repair: In meanfield.identify_symmetry_breaking take the norm of the projections on more than one reference:
for 'antiferro' the staggered field along x, y and z (fun=[[v]*nsites for v in np.eye(3)]), for 's-wave
superconductivity' fun=1.0 and fun=1j. Checked in verify4/fix: the entry appears for every axis and phase
tried; tests/scf/test_spontaneous_symmetry_breaking.py and
tests/superconductivity/test_identify_superconductivity.py pass.

### topology-rest-1. set_origin, center and center_in_atom move the sites and keep the old fractional coordinates, so the Chern number modulo n is silently wrong, and the parity Z2 of a topological insulator raises

`geometry.py:135`

Now: chern_mod_n(n=4) = 2 for m=5, 1 for m=1, 3 for m=-1, after set_origin([1,0,0]) and also after
set_origin([1,1,0]). On the honeycomb supercell get_parity_z2() raises 'no inversion center was found' after
center_in_atom, set_origin, or shift followed by center; frac_r is off by 0.333, 0.333 and 0.079.

Right: h.get_chern(nk=16) gives 0, -1 and +1 for m=5, 1, -1, so C modulo 4 is 0, 3 and 1. chern_mod_n gives
exactly these before the move and after a fresh g.get_fractional(). A rigid translation cannot change them.
The parity Z2 is 1 before the move and after get_fractional().

Who meets it: has_fractional is already True right after geometry.honeycomb_lattice(), so any public
recentering of a periodic geometry before the Hamiltonian is enough; the default is hit. The crash is the
usual outcome. The silent wrong integer needs a move that puts sites on other sites of the lattice, as in a
3x3 square supercell. Audit 14 made other builders drop frac_r (sculpt.drop_fractional), but not these three
methods.

Repair: Core repair: in symmetrytk/pointgroup._match_geometry compute the fractions of the sites from g.r with
the function already built there, fs=[frac(x) for x in r], and use fs[j] instead of g.frac_r[j]. I also added
'if self.has_fractional: self.get_fractional()' at the end of Geometry.set_origin, Geometry.center and
sculpt.shift. With both together in my copy (verify5/fix) all cases above are right, and
tests/symmetry/test_pointgroup.py, the symmetry Wannierization, test_symmetry_eigenvalues and test_z2_3d pass.
The core repair alone was not run separately. Caveat of the second part: get_fractional raises for a 2d
geometry whose lattice vectors leave the xy plane, so center() could newly raise there. drop_fractional is the
alternative, but then the callers of fractional2real(center=True) have to be checked.

### transport-6. The surface spectral function is computed for the opposite edge as soon as any hopping reaches two cells: reverse= is dropped without a message

`greentk/kchain.py:91-99`

Now: Case A: A_s(E=-0.2, 0.2) goes from (84.01, 0.066) at fx=0 to (0.067, 80.78) at fx=1e-3, and reverse=True
and reverse=False give the same numbers. Case B: the edge mode sits at k=(0.45, 0.55) for fx=0 and at k=(0.55,
0.45) for fx=1e-3, so its chirality flips while h.get_chern() stays +1. interface_multienergy(h,h), the
crystal joined to itself, gives 50.96 and 0.155 at E=0.2 and 0.5 with fx=1e-3. With a two-cell hopping along
the chain, interface_multienergy raises 'too many values to unpack (expected 2, got 3)'.

Right: A hopping of 1e-3 can only change the numbers a little. The explicit inverse of a finite chain of 300
cells gives (80.78, 0.066) on the last cell, the edge that reverse=True selects, and (0.067, 80.78) on the
first one. For the interface of a crystal with itself the result has to be close to the bulk one, 0.0539 and
0.2187, which is what the code gives at fx=0.

Who meets it: Default options of h.get_surface_kdos() for every 2D or 3D Hamiltonian with a hopping of range 2
cells or more in any direction, also only across the chain (tij with several neighbors on a small cell). The
bulk part is right. What is wrong is which edge is reported, so it shows when the two edges differ, as for a
chiral edge mode.

Repair: greentk/kchain.py: add reverse=False to the signature of green_kchain_NNN and green_kchain_LR. After
the chain matrices are read, when reverse is set use (t1,t2)=(dagger(t1),dagger(t2)) in the first one and
hops=[hops[0]]+[dagger(t) for t in hops[1:]] in the second one. Checked in verify6/fix: every case above then
equals the strip and the supercell to all printed digits. The same NNN change, patched in v4.py, makes the
self-interface equal to the bulk (0.04284 and 0.04269). The crash of interface_multienergy for nchain>=2 is
separate and stays: it needs the principal layer or a clear NotImplementedError.

### transport-5. The default 2D Green's function has an absolute tolerance in units of 1/energy, so conductances and embedded DOS depend on the unit of energy

`greentk/selfenergy.py:222`

Now: With s=1000 (hoppings in meV): s*h.get_gf() of the square lattice is 0.21044-0.57576i; h.didv(energy=0.5
s,T=0.5) is 0.43922 on the square lattice and 0.11913 on the honeycomb; the 1D-2D junction gives 0.93479; the
DOS of an Embedding with an onsite impurity 2t is 0.07188.

Right: The exact square lattice value is G=2/(pi z) K(16/z^2)=0.25067-0.55313i. With s=1 the code gives
0.25070-0.55318i, and with s=1e-3 it gives 0.250672-0.553130i. The dimensionless conductances cannot depend on
s: at s=1 they are 0.42580, 0.11090 and 0.92561, and the embedding DOS is 0.06254, so the error at s=1000 is 1
to 15 percent.

Who meets it: Default mode ('adaptive') of h.get_gf, h.didv on a 2D sample, get_ldos(mode='green'), 2D
embeddings and 1D-2D junctions, for a Hamiltonian written with large numbers (meV, t of order 1000). In the
opposite limit, small units, it is only slower. The same unit problem was accepted as a bug for set_filling in
bug_audit_14.md (state-and-caches-4).

Repair: greentk/selfenergy.py, adaptive 2D branch: scale = largest absolute element of h.get_multihopping(),
and eps=error/scale (error if scale is 0). With t=1 and no larger onsite term nothing changes. Checked in
verify6/fix (v2f.out): s=1, 27 and 1000 all give 0.25070-0.55318i and -0.20061-0.11775i, didv is 0.425797 at
the three, and the 1D-2D junction gives 0.925611 at s=1 and s=1000 at the same time per call. The mode
full_adaptive has the same absolute eps, by reading only, and it can take the same scale.

### transport-4. multiterminal.Device builds both leads towards -a1, so a right lead with several sites along the transport direction is folded back on the device

`multiterminal.py:31-34`

Now: d.transmission(energy=0.3) and (0.9) give 0.2603 and 0.7209. The hopping of the right lead is
[[0,1],[0,0]], equal to that of the left one: the site of the contact couples to the rest of the lead and the
second site is left hanging.

Right: 1 at every energy inside the band, since it is a perfect chain. With a1 of the right lead reversed by
hand the code gives 0.99996, and with one-site lead cells 0.99998.

Who meets it: Any right lead whose cell has more than one site along a1 (a two-site chain, a ribbon). The
guide example has one-site cells, where the direction does not matter, and no docstring says that a1 has to
point to the device.

Repair: multiterminal.py, biterminal: displace the cell of each lead by a1 or -a1, the one with a positive
projection on mean(lead positions)-mean(central positions), in place of the fixed -a1. Checked in verify6/fix:
every combination of 1, 2 and 3 sites gives 0.99996, whatever the sign of a1.

### keldysh-1. The Floquet-Keldysh current is wrong when a lead has its pairing on the bonds (px, extended s, by reading also d-wave): the pairing on the biased bond always gets the voltage phase of the left side, and its charge is always counted on the left

`keldyshtk/current.py:553`

Now: Coupling 1, V=0.02: P-N gives I=0.065445, 18% low. Extended s gives 0.075275 (N-X) and 0.075936 (X-N), 5
to 6% low. N-P is right there (0.079974), but at coupling 0.5, V=0.1, delta=1e-4 it is 0.349601 against
0.367386. LocalProbe(normal chain, lead=px chain, T=0.5, delta=1e-3) at V=0.1 gives 0.2083 against 0.3131.
Between two superconductors, px 0.2 / px 0.1, coupling 0.5, delta=1e-3, the plain call get_dc_current(0.25)
gives 0.513788.

Right: The integral of the BTK conductance (didv, scattering matrix) up to V: 0.080000 for P-N and N-P at
V=0.02, which is the perfect Andreev value 4V, and 0.079873 for extended s. The s-wave control agrees to 0.1%
at V=0.02 (0.079121 and 0.079126 against 0.079172), and to about 1% at V=0.1 and coupling 0.5. A dense Floquet
solve written by hand, where the pairing that each lead puts on the bond has the phase of that lead and its
charge is counted on the other side, gives the pyqula number for s-wave (0.077353 and 0.344681, all digits)
and for V=0.1, coupling 0.5, delta=1e-3: N-P 0.364973, P-N 0.365560, BTK 0.367386 (pyqula 0.347650 and
0.299811). For px 0.2 / px 0.1 at V=0.25 it gives 0.616705, so pyqula is 17% low. It obeys the mirror
symmetry: -I(-V) of px 0.2/0.1 is 0.604761 and I(V) of px 0.1/0.2 is 0.604761, where pyqula gives 0.505313 and
0.521120.

Who meets it: Default options: get_dc_current and get_iv_curve of any 1D junction whose lead has pairing on
the bond along the junction (Kitaev-like or p-wave wires, extended s), and didv with method='auto' between two
such superconductors, which takes the derivative of this current. Onsite s-wave leads are not affected. The
scattering-matrix didv is not affected.

Repair: Split the bond matrix v0 into its normal part vn, the pairing of the left lead AL and the pairing of
the right lead AR, before the two couplings are averaged. Then n to n+1 carries pe(vn+AL)+ph AR, and n to n-1
carries ph(vn+AL)+pe AR. The charge of AL must be counted on the right side and that of AR on the left side,
meaning that the current is the present one minus 2 Re Tr[tauz (AL part of H_LR) G^<_RL], which needs the
off-diagonal lesser function between neighboring sites of the chain. I checked only the phase part, patched in
_prepare_chain_consts for N-X, where the read-out is already right: px goes from 0.347650 to 0.364973, against
BTK 0.367394. The read-out part for X-N and for two superconductors is not built or checked by me. The same
change belongs in floquet_hamiltonian, _dense_floquet_integrand and current_jax. If this is not built now, a
NotImplementedError for a lead with pairing on its inter-cell matrix avoids the silent wrong number.

### optics-1. The nonlinear Drude conductivity (any order) and the order=3 dc Drude term are silently zero or incomplete when the lattice vectors are not along the first Cartesian axes

`conductivitytk/nonlineardrude.py:279`

Now: Chain with a1 along y (nk=60, T=0.2, onsite 0.7): dc3 drude yyyy = 0.0, nonlinear Drude y;y (l=1) = 0.0
and yyy;y (l=3) = 0.0. Chain with a1 at 0.6 rad from x: y;y = 0.0. Two-dimensional layer turned to the xz
plane (nk=24, T=0.3): nonlinear Drude z;z = 0.0. Generic two-site layer rotated out of the xy plane: the dc3
drude tensor is off by 100% of its maximum. No message in any case.

Right: The same chain along x gives xxxx = -1.16488 and x;x = 1.16488, so the chain along y must give yyyy =
-1.16488 and y;y = 1.16488. Independent routes: h.get_drude_weight(), which must equal the l=1 charge response
at tau=1, gives yy = 1.16488 for the chain along y, yy = 0.37139 for the chain at 0.6 rad, and zz = 0.54511
for the xz layer (the unrotated layer gives y;y = 0.54508). Rotation covariance of the tensor is the second
check: on the same rotated models order=2 (drude, bcd, qmd), the order=3 term 'bcp', and the optical, SHG,
shift and injection responses are covariant to 1e-14, only the order=3 Drude term is not.

Who meets it: Default options, but only for a 1D crystal whose lattice vector is not along x, or a 2D layer
out of the xy plane. The package builds the first one itself: h.get_1dh(k) of the square lattice returns a
chain with a1=(0,1,0), and there get_drude_weight yy = 0.0143 while the nonlinear Drude response is 0. Chains
and layers along x and in the xy plane are right, also when rotated inside the plane, and 3D is right. The
spin sweep get_nonlinear_drude_orders uses the same derivative and the same x,y directions, so from reading it
returns zeros for a chain along y.

Repair: In nonlineardrude._Channel set self.axes to the Cartesian axes where some column of rcart is nonzero
(relative tolerance 1e-9). _alphas keeps the multi-indices that are zero outside self.axes, and derivative()
returns zero only for an axis outside self.axes. In nonlineardc._drude3_tensor drop the test
i>=h.dimensionality, since derivative() already returns the zeros. _default_labels takes the axes along which
a periodic lattice vector has a component, and _directions adds z when a channel has it. Usual cells keep
their keys. Checked in a patched copy (verify7/repair.diff): every case above gives the hand value (the xz
layer gives -0.758721, the same as the unrotated layer, against -0.758688 of my stencil), and
test_nonlineardrude.py, test_nonlineardrude_3d_sweep.py, test_nonlinear_dc3.py and test_flat_axes.py pass.

### bse-3. The excitons of a state from meanfield.hubbardscf (and hubbardscf_kpm) are silently wrong, because the stored h.V has U only on the (up,dn) entry and the BSE kernel takes it as a symmetric W

`scftk/densitydensity.py:1286 and scftk/densitydensity_kpm.py:693`

Now: 0d chain of 4 sites, U=4, hubbardscf, tda=True, default h.V: -3.08506, -2.21059, 3.02502, 3.27764,
3.55986. Honeycomb antiferromagnet, U=4, nk=6: lowest TDA exciton -1.90773, and the full BSE gives
-2.95879+1.55016j, so a stable state looks unstable. Bichain U=4, nk=8: -3.29566+1.19371j (hubbardscf) and
-3.29565+1.19376j (hubbardscf_kpm). On the same honeycomb state get_magnon_bands(method='pair') returns empty
arrays with no message, and get_magnon_energies and get_goldstone_residual raise that the interaction is not
invariant under a spin rotation. The excitonic conductivity of the bichain at w=4 is 0.26188+0.33115j instead
of 0.23681+0.28355j.

Right: A two-particle TDA matrix written by hand from the eigenvectors of the same 4-site state, with W the
symmetric matrix of U n_up n_dn, gives 0.42483486 (x2), 0.91670944 (x2), 3.37001476. The package gives exactly
these numbers with V= the symmetric matrix, and with the state of get_mean_field_hamiltonian(U=4). On the
honeycomb lattice the two loops give the same H to 9e-16, and the state of get_mean_field_hamiltonian has the
lowest TDA exciton 0.88065 (x2), the Goldstone modes at zero (3e-5j) and a magnon at 0.6167 at q=(1/6,0).

Who meets it: Everyone who converges a Hubbard state with the public meanfield.hubbardscf or hubbardscf_kpm
(used in several examples of the repository) and then asks for excitons with the default V.
h.get_mean_field_hamiltonian(U=...) stores U/2+U/2 and is not affected. The site-basis spin RPA gave the same
numbers for both states. Note that bug_audit_2.md:3365 lists this asymmetric v as CLEARED: that record checked
only the mean field (Hartree, Fock, anomalous), which is indeed identical, and not the routines that read h.V
afterwards.

Repair: In bsetk/interaction.py, bare_interaction returns the symmetrized interaction, W(d) ->
(W(d)+W(-d)^T)/2, with the missing -d keys added and csr kept for sparse=True, after the shape and real
checks. This alone repairs bse-3 and bse-1. Checked in a patched copy (verify7/repair.diff): the hubbardscf
state then gives the many-body numbers, the honeycomb zero modes and the magnon at 0.616847, and
tests/bse/test_bse_interaction.py and test_bse_iterative.py pass. Storing U/2 on both entries in hubbard and
hubbard_kpm is optional and I did not test it. The x and y channels of interaction_channels did not need the
change in what I ran.

### chi-1. The linear-response RKKY keeps only the up block of a spinful host without a message, so the coupling of a magnetic or Rashba host is wrong and depends on the spin axis

`chitk/magneticresponse.py:58`

Now: R=1,2,3. Zeeman 1 along z: 0.04383, -0.03767, -0.01563. The same field along x: -0.05612, 0.02011,
0.00198, which is exactly the number of the host without field. Rashba 0.5: again the number without Rashba,
-0.05612, 0.02011, 0.00198.

Right: Independent route: second mixed derivative of the grand potential of the explicit 24-site spinful ring
with two local fields, same T. Zeeman along z: J_zz = -0.00615, -0.00878, -0.00682 and J_xx = -0.05734,
0.00939, 0.00653. Zeeman along x gives the same numbers with x and z exchanged. Rashba: J_zz = J_xx =
-0.03453, -0.00556, 0.00233. Control without field: LR agrees with the ring to 2e-6.

Who meets it: Default mode of rkky_map with any spinful host that has an exchange field, a mean-field
magnetization or a spin-orbit coupling that mixes the spins. A host that is the same for the two spins is
correct.

Repair: In chitk/magneticresponse.py rkky_generator, before h.remove_spin(): if h.has_spin and not h.has_eh
and not localspinchi.is_spin_degenerate(h): raise NotImplementedError naming the exchange field or the
spin-orbit coupling. Checked in verify8/fix: the plain spinful host keeps -0.05612, the Zeeman host raises in
get_rkky and in rkky_map. The existing test test_rkky_generator_matches_the_double_sum then fails, since its
host has a Zeeman field, and has to move to a spinless or spin-degenerate host. The tolerance of
is_spin_degenerate is 1e-10, so a nonmagnetic mean field with a larger residual moment would be refused; I did
not test this. The larger alternative is the spinful product of Green functions that returns the tensor.

### chi-2. The total-energy RKKY of a magnetized host keeps the term linear in the test field, so J is about m_j/dj, the same at every distance, and diverges for a small field

`chitk/pmrkky.py:32-51`

Now: At R=1: 0.807, 1.641, 3.307 for dj=0.2, 0.1, 0.05. At R=6: 0.802, 1.637, 3.304. The value doubles when dj
is halved and does not decay with the distance.

Right: The coupling must converge with dj and decay with the distance. On the explicit 24-site ring (T=0.1,
Zeeman 1 along z) the four-energy combination -(E(++)-E(+-)-E(-+)+E(--))/(8 dj^2) gives -0.00615, -0.00878,
-0.00682 at R=1,2,3, while the two-energy formula on the same ring gives 17.7 at every R (dj=0.01). Without
Zeeman field the routine converges: -0.0687, -0.0692, -0.0694.

Who meets it: mode="pm" on any host with a finite moment along z on the second site. A nonmagnetic host is not
affected.

Repair: In chitk/pmrkky.py explicit_rkky compute the four energies E(s_i,s_j), each at its own Fermi energy
for the same filling, and return -(E(++)-E(+-)-E(-+)+E(--))/(8 dj^2). The formula of h.get_rkky() in
documentation/guide/reference-hamiltonian.md has to follow. Checked in verify8/fix (f1.py): 12-site chain
cell, nk=4, Zeeman 1, R=1: -0.0264, -0.0262, -0.0261 for dj=0.2, 0.1, 0.05; without field -0.0687, -0.0692,
-0.0694 as before. What stays: in a magnetized metal the result has a finite-size error, because the filling
is fixed and the fields repeat in every supercell. At R=1,2,3 it is -0.0318, -0.0166, -0.0147 with 12 cells
and -0.0166, -0.0166, -0.0117 with 48 cells, against -0.0093, -0.0147, -0.0099 of a hand sum on 960 k-points
at T=0.01 (f2.py). A fixed chemical potential has a similar error.

### chi-5. h.get_transverse_spinchi() without q returns the response at Gamma, while the guide says it is the local response, as in h.get_chi(), and h.get_spinchi_full() averages over q

`chitk/pairchi.py pair_chi0`

Now: U=4: q=None gives 4.88654+1.00774j, identical to q=[0,0,0]. U=3, J1=0.5: 6.53745+1.36624j, identical to
q=[0,0,0].

Right: The mean of the same routine over the 6 q of the mesh gives 0.70182+9.12356j and -0.95901+0.39184j.
h.get_spinchi_full(q=None) gives these same numbers, with a largest difference of 4e-14 and 0.
reference-hamiltonian.md lists q=None of get_transverse_spinchi "as in h.get_chi()", whose entry says that
None is the average over all q of the mesh.

Who meets it: Default call, since q=None is the default. It matters for every periodic Hamiltonian with nk>1.

Repair: In chi.transverse_spinchi, when q is None: resolve nk with channelchi.loop_nk(h,nk,20), call
pair_chi_rpa at every q of h.geometry.get_kmesh(nk=nk), with fixed_number = holds_number(h) and
is_uniform(h,q) per q unless it is given in the call, and return the mean. Checked in verify8/fix: equal to
get_spinchi_full(q=None) to 4e-14 on the U=4 state and to 2e-11 on a doped one (U=3, filling 0.4), and
component= works. My version diagonalizes the mesh again for every q; the final one should pass a shared
simplexchi.MeshEigen when gridchi.cache_fits and the GPU is off, as chitk.spinchi._pair_route_response does.

### embedding-ldos-8. The atomic LDOS of a periodic crystal depends on the drawn window (nrep, deltax, deltay): the margins of the grid are full of replicas, and the normalization counts only the nrep cells

`ldostk/atomicmultildos.py:255-285`

Now: Value at the same point next to the central site: 0.8735 (deltax=0.01, nrep=2); 0.1005, 0.2368, 0.3297
(deltax=1, nrep=1,2,4); 0.0263, 0.1069, 0.2120 (deltax=2, nrep=1,2,4). With the default margins
(deltax=deltay=ratomic=1.5), honeycomb, e=0.7, delta=0.1, nk=12: site 0 gives 0.0540, 0.0801, 0.0982 for
nrep=1,2,4, and mean(map) times the cell area is 0.0545 at nrep=1 against 0.2841 for the DOS per cell.

Right: 0.437 to 0.440 for every window: Bloch states written by hand on the same grid points, each normalized
to one over one unit cell. The package agrees only when the window tiles whole cells (deltax=0.5: 0.4145,
0.4319, 0.4369). The LDOS at a point of an infinite crystal cannot depend on the plotted area.

Who meets it: Default options of get_ldos, get_multildos and get_density with projection='atomic' in 1d and
2d. A 0d island is not affected. The guide (ldos.md) and tests/ldos/test_atomic_ldos_per_state.py state that
the integral over the whole grid is the TB DOS, so the repair changes a documented convention and needs a
decision. The docstring says 'times the number of unit cells the grid covers', which the code does not do,
because the margins are not counted.

Repair: Needs a decision, do not apply it together with the others. The repair I tested: in 1d and 2d compute
the density of the states also on a uniform mesh of one unit cell (the parallelogram of a1 and a2 in 2d, the
strip |a1| times the width plus 10 ratomic on each side in 1d) and take scale = weight / integral over that
cell, with no ncells, so the drawn grid only draws. It is in
verify9/repair_ldos8_with_ldos1_NEEDS_DECISION.diff (cell_grid and the new scale_per_state). With it the mean
over the central cell is 0.1127 to 0.1176 for every nrep and margin against 0.1187 (the rest is the coarse
sampling of the cell in the drawn grid), and the honeycomb disc mean is 0.0750, 0.0755, 0.0753 for nrep=1,2,3
at dr=.1. The four tests test_atomic_map_integrates_to_the_tb_map_on_a_ribbon,
test_the_density_of_a_superconductor_integrates_to_its_electrons,
test_the_atomic_map_counts_the_holes_of_a_nambu_hamiltonian and
test_the_atomic_map_of_an_operator_is_its_local_matrix_element then fail, since they integrate over the drawn
grid, and they and the guide paragraph have to move to the integral over one cell. The cheap alternative is to
keep the convention and to say in the docstring and in the guide that the value at a point depends on nrep,
deltax and deltay.

### embedding-ldos-1. The atomic LDOS of a degenerate level depends on the basis that eigh returns, because each eigenstate is normalized on its own

`ldostk/atomicmultildos.py:255-285`

Now: One 1e-9 perturbation gives 2.49, 3.08, 3.48, 3.95 on the four equivalent leaves, another gives 4.27,
2.65, 2.59, 4.96. Between perturbations the map moves by 19 to 45% of its maximum. On the island
islands.get_geometry(name='honeycomb',n=3,nedges=3), 61 sites and 5 zero modes, a permutation of the site
order alone moves the map by 1.8% of its maximum.

Right: The four leaves are equal by symmetry, also on this grid. The TB map of the same calls gives 4.7756 on
all four for every perturbation. A sum over a degenerate level has to be a trace.

Who meets it: Default options, projection='atomic', at any accidental or sublattice-imbalance degeneracy where
the overlap of the states is not proportional to the identity (zero modes of islands, flat bands). Spin
degeneracy alone is safe. The normalization per state was itself a recorded repair
(guide_figures_followups.md); this consequence is not recorded.

Repair: Keep the documented normalization and give the states of one degenerate level at one k-point a common
factor, a ratio of two traces. In ldostk/atomicmultildos.py pass evals and ks to scale_per_state and replace
the three lines of nonzero by from ..operatortk.degenerate import split,level_tolerance starts = [0]+[i for i
in range(1,len(ks)) if np.any(ks[i]!=ks[i-1])] for (i,j) in zip(starts,starts[1:]+[len(ks)]): for level in
split(evals[i:j],level_tolerance(evals)): inds = i + np.array(level) total = np.sum(integrals[inds]) if
total>0.: scale[inds] = np.sum(weights[inds])/total Checked in a copy with only this change
(verify9/repair_ldos1_alone.diff): both arms 3.09378, mirror error 6e-16, change under the perturbations below
1e-9, and test_atomic_ldos_per_state.py and test_multildos_normalization.py pass (7 tests). It is independent
of embedding-ldos-8. A splitting above the 1e-8 tolerance of a level and far below delta is still normalized
state by state.

### embedding-ldos-6. Embedding.multildos writes in MULTILDOS/DOS.OUT the mean over the sites and not the DOS

`embeddingtk/ldos.py:27-28`

Now: DOS.OUT: 0.18317 0.16411 0.15896 0.16411 0.18317

Right: eb.get_dos(energies=es): 1.09901 0.98467 0.95374 0.98467 1.09901, six times larger for the six sites.
h.get_multildos writes 1.09901 in the file of the same name and h.get_dos gives the same values. The comment
in the code says 'total DOS'.

Who meets it: Default options, every call of eb.multildos() that writes files. With nsuper the factor is the
number of sites of the supercell. The returned arrays are right.

Repair: In embeddingtk/ldos.py, multildos: ds = [np.sum(d) for d in ldos] # total DOS. Checked in the patched
copy: 0.65645 and 0.64303.

### embedding-ldos-2. ldosr_generator in a periodic crystal only uses the sites of the home cell, so the LDOS as a function of the position is not periodic

`ldostk/ldosr.py:20-26`

Now: At the image of site B, r_B - a1, it gives [0.0531, 0.5355], which is the LDOS of site A. In the same way
the image r_A + a1 gives the LDOS of B.

Right: At r_B it gives [0.5355, 0.0531], and the crystal is invariant under a1, so the image must give the
same. h.get_ldos at e=-1.2 gives 0.0498 on A and 0.5387 on B.

Who meets it: Default options, any periodic Hamiltonian and any position closer to a site of a neighboring
cell than to the ones of the home cell, near the edge of the cell too. 0d islands and the shipped ribbon
example (positions at x=0 across the ribbon) are fine.

Repair: In ldostk/ldosr.py, before fun: dl = g.neighbor_directions() if g.dimensionality>0 else [[0,0,0]]; rs0
= np.concatenate([np.array(g.r)+d[0]*g.a1+d[1]*g.a2+d[2]*g.a3 for d in dl]); parent =
np.tile(np.arange(len(g.r)),len(dl)); A = np.array([g.a1,g.a2,g.a3][:g.dimensionality]).reshape(-1,3); Ai =
np.linalg.pinv(A) if len(A)>0 else np.zeros((3,0)); r00 = np.mean(g.r,axis=0). Inside fun, in place of
get_closest and the distances: r = r - np.round((r-r00)@Ai)@A; dr = np.sqrt(np.sum((rs0-r)**2,axis=1)); inds =
np.argsort(dr,kind='stable')[:nn]; dr = dr[inds]; inds = parent[inds]. Checked in the patched copy: the cell,
both its images and the supercell agree to all printed digits at six positions, and the three test_ldosr_*.py
files pass. In verify9/repairs_all.diff.

### embedding-ldos-7. Embedded_Hamiltonian.get_kdos is pi times the k-resolved DOS of the rest of the package

`embeddingtk/embedded.py:331`

Now: 0.89972 2.31956 1.00000 0.15385 (no selfenergy)

Right: h.get_kdos_bands gives 0.28639 0.73834 0.31831 0.04897, a ratio of pi. A single level needs
delta/pi/((E-e)^2+delta^2), which is 0.31831 at k=0.25, E=0.3, delta=0.1. Embedded_Hamiltonian.get_ldos of the
same object has the 1/pi.

Who meets it: Default options, every call of get_kdos of embed_hamiltonian. The docstring says 'k-resolved
DOS' with no note on the factor. The same defect was repaired in dos_impurity and device_dos (bug_audit_12
#15). bulk_and_surface also lacks the 1/pi, but the surface family is documented without it, so it is not
reported here. bug_audit_12 #76 on get_kdos is only about its speed.

Repair: In embeddingtk/embedded.py, get_kdos: return -np.trace(gf).imag/np.pi. Checked in the patched copy:
the integral is 1.9979, the rest is the Lorentzian tail outside the window. The example
embedding/embedded_ribbon only plots it, so its color scale changes by pi.

### embedding-ldos-5. get_energy_ingap_state returns a local maximum of the DOS and not the maximum, when there is more than one in-gap level

`embeddingtk/ingap.py:25-29`

Now: V=-3: returns -0.2115, where the DOS at the broadening the routine uses is 9.80. V=-1.5: returns 0.1249
with DOS 11.70.

Right: V=-3: the levels of a long ring with the same defect are -0.2138 and -0.0374, and the DOS at the second
one is 15.43. V=-1.5: levels 0.1240 and 0.2930, DOS 14.86 at the second. The docstring says 'the maximum of
the DOS of the embedded cell in a window'.

Who meets it: Default options, but only for a defect cell with two or more in-gap levels. A single impurity
(five strengths checked) and a Shiba impurity are right. The returned energy is a real level, only not the one
documented.

Repair: In embeddingtk/ingap.py replace the Powell search from 0 by: i = np.argmax(ds); e =
minimize_scalar(fd,bounds=(es[max(i-1,0)],es[min(i+1,ne-1)]),method='bounded',options=dict(xatol=1e-8)).x; if
i in (0,ne-1): e = es[i]; and import minimize_scalar. The ValueError at the end of the window stays. Checked
in the patched copy: -0.0378, 0.2910 and -0.4038, the right level in the three cases, within about 2e-3
because of the interpolation of the 51 energies as before; the single impurity keeps 0.15227 and
tests/embedding/test_embedding_ingap_state.py passes.

### wannier-symmetry-1. get_wannier_hamiltonian gives wrong bands when the hoppings are small in the chosen unit of energy, since _smooth_degenerate_gauge uses an absolute 1e-5 to call two bands degenerate

`wanniertk/wannierize.py:752`

Now: Largest band error divided by s: 6.6e-4 at s=1e-3, 0.052 at s=1e-4, 0.236 at s=1e-5. No warning at 1e-3
and 1e-4, a warning of the interpolation error at 1e-5. Two-band honeycomb, nk=6, s=1e-6: 0.0132. For the
valence band at s=1e-6, nk=8, <w|h|w>=-1.098e-6 while the returned onsite is -1.710e-6, and the spread is
0.236 instead of 0.388, so the functions do not belong to the Hamiltonian.

Right: All the bands are Wannierized, so the result has to be exact at every k, and the unit of energy cannot
matter: the error is 1e-14 at s=1. With the tolerance scaled by hand to 1e-5*s the error is 5e-15 at s=1e-3,
1e-4 and 1e-5. Mechanism: bands closer than 1e-5 are chained into one cluster and rotated into each other,
while each column keeps its old eigenvalue.

Who meets it: Default options. It needs neighbouring bands closer than about 1e-5 that are not degenerate:
hoppings of 1 meV written in eV with some tens of orbitals, or smaller units with few bands.

Repair: In _smooth_degenerate_gauge use tol = max(1e-5*(emax-emin), 1e-12*max|e|), with emax-emin the width of
the spectrum over the mesh. Run by monkeypatch: 2.4e-15 at s=1e-4, 1.1e-11 with an onsite offset of 1 added,
Kramers pairs of the Kane-Mele model unchanged. The version with 1e-5*max|e| is not enough: with the offset of
1 the error 0.0156 comes back.

### wannier-symmetry-3. wannier.rotate90 does not transform the (1,-1) hopping, since the result is written to h.tmy and not to h.txmy

`wannier.py:689`

Now: [0.681, 5.797]

Right: [-1.503, 4.763], the spectrum of the original matrix written by hand at (k2,k1), since the routine
exchanges the two axes. With h.txmy=h.tmy set by hand the result is exactly that.

Who meets it: Every model with a (1,-1) hopping. I found no caller in src, examples or tests, so only a direct
call meets it.

Repair: Line 689 of wannier.py: h.txy, h.txmy = h.txy, algebra.dagger(h.txmy). Setting h.txmy to that matrix
by hand gives -.08263, the analytic level.

### wannier-symmetry-4. wannier.read_hamiltonian drops every hopping beyond the cells (1,0),(0,1),(1,1),(1,-1) without a message

`wannier.py:206 to :238`

Now: Largest error of H(k) is 3.57 for hoppings of order 1.

Right: The matrix summed by hand from the file. read_multicell_hamiltonian agrees with it to 2e-10, and
read_hamiltonian does too (2e-10) for a file without the far cells.

Who meets it: Default options, for any Wannier90 file with range beyond one cell, which is the usual case. The
bundled example uses the multicell reader, and I found no caller of this one. read_supercell_hamiltonian also
keeps only the first neighbouring supercells (read, not run with far cells).

Repair: Raise a ValueError in read_hamiltonian when the file has a nonzero element outside the cells 0, (1,0),
(0,1), (1,1), (1,-1) and their opposites, and name read_multicell_hamiltonian in the message. This is safer
than delegating, since a multicell Hamiltonian would break code that reads h.tx or h.txmy, as rotate90 does.
The same check in read_supercell_hamiltonian for hoppings beyond the first neighboring supercells. Not run.

### geometry-hoppings-1. evolve_local_state runs backward in time, in both modes, when the Hamiltonian is complex (flux, Peierls, Haldane)

`timeevolution.py:62-72`

Now: mode='green' at t=2 pi/(3 sqrt3): density [0,0,1], the particle has gone to site 2. mode='chi' at t=0.5:
[0.20171,0.02010,0.18161]. On a 3x3 honeycomb flake with add_haldane(0.2) the density differs from the exact
one by up to 0.189, where the largest density is 0.180, and it equals |exp(+iHt)|^2 to 1e-15.

Right: [0,1,0] from the integration of i dpsi/dt = H psi (solve_ivp). [0.20171,0.18161,0.02010] for |<n_j(t)
n_0>_c| from the exact Fock space of the three sites, which is what the docstring defines. The states need
exp(-i e t). In mode 'chi' the code gives |<n_i(t) n_j(0)>_c|, with i and j exchanged.

Who meets it: Default options of evolve_local_state, for any Hamiltonian that breaks time reversal in its
orbital part. examples/0d/timeevolution uses mode='green' with add_peierls(0.1), so its chiral motion is
reversed. A real H is not affected.

Repair: exp(-1j*es*t) in evolve_green (line 66) and in evolve_chi (line 97). Run in a patched copy: both modes
then agree with the exact numbers of a 3-site ring with flux to the 5 decimals printed. Change also
tests/chi/test_time_evolution.py to expm(-1j*m*ti), and the formula of the evolve_chi docstring, which
describes <n_i(t) n_j>, to exp(-i(e_a-e_b)t).

### geometry-hoppings-6. Entanglement with an odd nsuper cuts through a unit cell, although the region is documented as a number of cells

`entanglementtk/region.py:66-76`

Now: nsuper=11 and 13 give S=0.72880, against 0.07098 for nsuper=10 and 12. The half of 11 cells is 5.5 cells,
so one of the two boundaries cuts the strong bond inside a cell and adds about ln2.

Right: By hand on the ring of 11 cells: 5 or 6 whole cells give S=0.07098, and 5.5 cells give 0.72880. The
docstring says 'the first half of the cells along the cut direction' and, for a fraction, 'the cells whose
fractional coordinate is below f'.

Who meets it: region=None or a fraction whenever region*nsuper is not a whole number, with more than one site
per cell. The default nsuper=10 with region=None is right. It matters most for a dimerized or topological
chain, where the entropy tells the two phases apart.

Repair: For region=None or a fraction on a periodic system, select whole cells with the record of the ring: c
= supercell_replica[:,direction] % nsuper, keep c/nsuper < f-1e-6 (nsuper has to be passed to site_indices).
Run as a prototype: 0 for the asymmetric cell at 9, 10 and 11. With a rounded cell count the dimers give 0 and
the honeycomb 0.4846 at nsuper=11, and nsuper=10 and 12 keep their values. The audit 15 test with
honeycomb_lattice_C6 and nsuper=7 (22 sites) will probably move, not run.


## Wrong numbers with an option or a special input

### new-green-7. The Chern number of the Green and operator route changes with the unit of energy, through the absolute default delta (low)

`topology.py:429`

Now: 0.95658 for f=0.001, where the gap is about 1e-3 and the broadened contour replaces the closed form

Right: 1.00691 for f=1, 0.1 and 0.01 (the value of this mesh). The Wilson mode gives 1.00000 for the four
units.

Who meets it: Default options with an operator or mode='Green', for a gap below about 1e-3 in the unit used,
for example a meV gap written in eV. delta is a documented parameter and delta=0 is a workaround by reading,
so this can also be taken as a decision.

Repair: Make the default delta=None in mesh_chern, chern_qtci and precise_chern, resolved as 1e-4 times the
largest matrix element of the hoppings and onsite terms; a delta given in the call is kept as it is. For a
model with t=1 and smaller onsite terms this is the present 1e-4. Checked in verify1/fix: 1.00691 in the four
units, with and without the operator. By reading, get_berry_curvature_path and get_berry_curvature_master have
the same kind of absolute default, delta=0.001, and always use the contour; I did not change them or measure
them.

### new-fermi-1. get_fermi_surface(mode='full', operator='ipr') of a non-Hermitian Hamiltonian silently drops the gain and loss

`fermisurfacetk/singlefs.py:149-156`. **Repaired on 24 December 2026.**

Now: The nk=6 map starts with [0.05897441 0.73418754 0.01969756 0.01969756], identical in all printed digits
to the map of the Hamiltonian without gain and loss. At k=(0.21,0.07) the code gives 0.02357187. mode='eigen'
and 'lowest' correctly refuse this Hamiltonian.

Right: At k=(0.21,0.07) the energies are real, +-2.2005, and np.linalg.eig gives right eigenvectors with IPR
0.5 each. So the weight is half of the weight without operator, 0.5*0.0481553=0.0240777. The same rule on the
second point of the map gives about 0.5*2.3408=1.170 against 0.734. That map value assumes the energies are
real there too, which I inferred from the weights and did not compute. mode='full' with operator=None does see
the gain and loss (0.1243 against 0.1179 at the first point).

Who meets it: Rare: a non-Hermitian Hamiltonian with a non-linear operator ('ipr', the velocity in 2d) and
mode='full', which is the mode that the error message of the other two recommends.

Repair: In _batch_weight_function of fermisurfacetk/singlefs.py, inside the branch 'operator is not linear and
mode=="full"', raise a ValueError when h.non_hermitian, saying that a non-linear operator such as the IPR
needs the eigenstates of a Hermitian H(k). Checked in verify1/fix: the call raises. The same switch in
_weight_function is reached only after this one through fermi_weights and fermi_surface, so I left it.

### new-fermi-2. backend='qtci' silently loses points of a contour wider than 8 mesh points when delta is below the level spacing of the mesh, and two identical calls give different maps

`fermisurfacetk/singlefs.py:315-366`. **Repaired on 24 December 2026.**

Now: Lost means more than half of the weight is missing at a point above 5% of the maximum. Honeycomb in meV
(t=2700), e=0.3t, nk=128, default delta: random.seed(0) loses 9 of 16 points with relative error 1, seeds 1
and 2 lose none (error 9e-11). Square e=-3.8, nk=256, delta=1e-3: six calls in a row lose 10, 10, 10, 0, 0, 10
of 80 points, with relative error 1. Honeycomb t=1, e=0.3, delta=5e-4, nk=256: 12 of 28 lost. In the lossy
square map of e.py the inversion asymmetry is of order 1. No warning is given.

Right: backend='grid' on the same mesh, which diagonalizes every point. Its maps are symmetric under k to -k
to 1e-14 (square) and 1e-12 (honeycomb), and the qtci map should have the same symmetry. The docstring says
that the largest error is usually 1 to 3 times the tolerance 1e-3, and that only a pocket smaller than eight
points can be missed. I estimate the square contour at about 18 points across, so that caveat does not cover
it.

Who meets it: Not the default delta at t of order one: there the scans at t=1, 2.7 and 10 lost no point, with
a largest error of 0.037. It is met with an explicit delta of about 1e-3 or below (or a large refine_delta) at
nk=128 to 256, and with the default delta=6/nk when the energies are in a small unit such as meV. At
delta=2e-3 one point of 92 was lost with an error of 6% of the maximum, and at delta=3e-3 and above I saw none
lost for t=1, nk=256.

Repair: In fermi_surface, before the qtci branch, compare delta with the largest change of a level between
neighbouring mesh points, bounded by the norm of H(k+step)-H(k) on 8x8 points (Weyl), and take backend='grid'
when delta is below 1/20 of it, since the bright points are then isolated and follow_contour cannot go from
one to the next. Checked in verify1/fix (v4.py) against the analytic result, 10 cases with 6 seeds each: no
point lost, largest error 9e-4, and the qtci backend still runs for delta/step from 0.051 to 0.24, which
includes the default delta at t=1, 2.7 and 4. The four tests of test_fermi_surface_examples.py pass on the
copy. The threshold 1/20 is empirical, from the square lattice only, and the price is the full mesh in the
cases below it. A fixed random generator in the pivot search would make repeated calls identical, but it does
not recover lost points by itself; I did not build it.

### tmdc-models-1. With three or more layers, stacking='H' is not the 2H crystal: the metal atoms go to 0, delta, 2 delta instead of 0, delta, 0

`specialhamiltoniantk/threebandtmdc.py`

Now: Distance from the three monolayer levels to the nearest trilayer level: 2.25, 0.27, 2.27 meV at
K=(1/3,1/3), up to 6.6 meV at (0.3,0.15). The trilayer bands differ from the hand-built 2H trilayer by up to
4.8 meV at K, 37 meV at (0.2,0.1) and 27 meV at (0.3,0.15).

Right: A 2H homotrilayer has the mirror z to -z and the three orbitals are even under it, so (layer 1 - layer
3)/sqrt2 decouples and every monolayer energy at k is in the trilayer spectrum at the same k. The hand-built
matrix, with the 2-3 block equal to M(k)^dagger and the 1-2 block M(k), gives this to 1e-15. At M=(1/2,0) both
agree, as they must.

Who meets it: stacking='H' is the default and the guide says 'as in the 2H crystals', with a four-layer
example. The bands are wrong for 3 or more layers with interlayer='slater_koster'. With the default 'dz2' the
phases of the bonds can be gauged away layer by layer, so the bands at each k stay correct (by argument, not
run); the atomic positions are wrong there too. Bilayers are correct. The internal docstring does state 'c_l +
delta', which contradicts the 2H claim beyond two layers.

Repair: threebandtmdc.py: c.append(c[-1] + orient[l]*delta). orient[l] is the lower layer of interface l, also
after the append of the line before. Checked in verify2/fix: all differences drop to 5e-15, |H12-H32|=5e-18,
positions 0, d, 0, d. tests/bandstructure/test_three_band_tmdc.py passes. Correct also the sentence 'puts the
next layer at c_l + delta' of the internal docstring.

### tmdc-models-2. dl (or dz) in tdbg and multilayer_graphene changes the hopping law but not the layer positions, so the interlayer hopping is 55 times too large or exactly zero

`specialhamiltonian.py:25-28`

Now: At 3.5 the layers of tdbg and multilayer_graphene stay 3.0 apart. tdbg(dl=3.5): largest interlayer
hopping 6.55 t for ti=0.12. multilayer_graphene(real=True,dl=3.5): 16.38 t for ti=0.3.
multilayer_graphene(dz=3.5): 0.0, two decoupled layers. No message in any case.

Right: dl is the distance at which the vertical hopping equals ti (t_perp = ti*exp(-lambi*(r-dl))).
twisted_bilayer_graphene(1,dl=3.5) moves the layers to z=+-1.75 and gives 0.118, close to ti=0.12. The factor
exp(8*0.5)=54.6 explains the wrong numbers.

Who meets it: Only when dl or dz is given, the default 3.0 is consistent. A user who changes the interlayer
distance of a double bilayer or of an aligned multilayer meets it.

Repair: Give the distance to the geometry. specialgeometry.multilayer_graphene takes dz=[0,0,3] as an
argument. specialhamiltonian.multilayer_graphene passes [0,0,dl] (real) or [0,0,dz]. specialgeometry.tdbg
takes dl, builds the AB bilayer with it, and uses dz=2*dl for the twisted stack. Note that the repair proposed
by the reporter (dz=dl for the twisted stack) is wrong: that dz is between the centers of the two bilayers, so
dz=dl puts two layers at the same height. Checked in verify2/fix: at 3.5 the level at K is 0.272 and 0.300,
tdbg gives 0.12 with layers at +-1.75 and +-5.25, and nothing changes at 3.0.

### classical-spins-1. minimize_energy(calle=...) minimizes energy+calle in every start, but picks the best start with the energy alone, so it returns the wrong state

`classicalspin.py:85`

Now: Total energy of the returned state is -2.0 for seeds 0, 1, 2 and 3 (the antiparallel state, which
minimizes the exchange alone).

Right: -4.0. By hand the total is -c-3c^2 with c=S1.S2, minimum -4 at c=1. The same ten starts run one by one
with the same seed reach -4.0 in 6 to 8 of the 10, and these are discarded.

Who meets it: Any use of the documented calle= with more than one start (10 is its default) when the total has
more than one local minimum. With one minimum the choice does not matter.

Repair: In the loop of SpinModel.minimize_energy: self.update_magnetization() after setting theta and phi,
then e = self.energy(), and if calle is not None: e = e + calle(self). The printed minimum is then the total.
Checked in verify3/fix: -3.5 for the 5 seeds.

### classical-spins-2. add_tensor and add_tensor_2d couple every site with itself, fun(r_i,r_i), which acts as a spurious single-ion anisotropy

`classicalspin.py:286 and :324`

Now: All spins along z: 25.2895 with add_tensor. Periodic, with add_tensor_2d(ncells=3,cutoff=3.01): 47.4833.
The excess is +1.0*(S^z_i)^2 per site at theta=0 and 0 at theta=pi/2, so it is an easy-plane anisotropy of
size J(0). For the Heisenberg type it is a constant +1.0 per site.

Right: 16.2895 and 38.4833, from add_heisenberg with the same function of the distance and the same cut. The
guide defines E as a sum over i != j, and add_heisenberg and the add_tensor of the lattice gas and Ising
models leave the site itself out. The same defect was repaired for add_heisenberg after sweep 8
(folded_interaction); add_tensor was not touched.

Who meets it: Any coupling function that is finite and nonzero at zero distance, for example an exponential or
Gaussian fc= with 'ZZ', 'XYZ' or 'Heisenberg', or a function of the user. Not met with the default fc or with
1/r^n tails (nan or zero there).

Repair: In add_tensor: if i1==i2: continue. In add_tensor_2d: if ia==0 and ja==0 and i1==i2: continue, which
keeps the pairs of a site with its own images. Checked in verify3/fix: 0 and 2.01286, equal to the hand sum at
three angles, tests pass.

### classical-spins-3. vspiral of add_tensor_2d turns the spins clockwise, so with a Dzyaloshinskii-Moriya coupling the energy is that of the spiral with the opposite wavevector

`classicalspin.py:293-303`

Now: Primitive cell with vspiral: E=-3.2 at v=+0.5 and -0.8 at v=-0.5. So a scan over vspiral puts the minimum
at the wrong chirality.

Right: Explicit 4x1 supercell with phi=+pi*v*x: -0.8 per site at v=+0.5 and -3.2 at v=-0.5, exactly the two
values exchanged. The documentation says a rotation around z by the angle pi*(v0*ia+v1*ja), which is
counterclockwise with [[c,-s],[s,c]]; rotatez has [[c,s],[-s,c]].

Who meets it: vspiral with a coupling that is odd in the bond (DM). For a symmetric exchange the energies of
+v and -v are equal and nothing changes. Note that
test_the_energy_is_linear_in_the_unit_of_a_long_range_coupling writes the same clockwise matrix by hand as its
reference, so it moves with the repair. If the sense is meant, the guide has to state it.

Repair: In rotatez: m[0,1] = -sp and m[1,0] = sp, and in that test R = [[c,-s,0],[s,c,0],[0,0,1]]. State in
the docstring and in the guide that the spin of the image (ia,ja) is turned counterclockwise by
pi*(v0*ia+v1*ja). Checked in verify3/fix: equal to the hand sum at the four v. Without the change of the test
it fails, with the change the file passes. The alternative is to leave the code and document the clockwise
sense.

### classical-spins-4. anneal() keeps the best of the final states of the temperature stages, and not the lowest-energy configuration of the whole schedule as documented

`latticeising.py:135 and latticegas.py:100`

Now: get_energy() after anneal is -39.0, while the returned trajectory reached -54.2. With temps=[6.,4.5] the
six seeds keep -29.4 to -48.6. With the default temperatures and ntries=300, 2 of 6 seeds keep -51.0 and
-51.8.

Right: -54.2, the minimum of the returned es, in all these runs. The docstring and the guide say that the
lowest-energy configuration of the whole schedule is kept.

Who meets it: A schedule that does not end cold, or short stages. With the default temperatures and
ntries=2000 the kept state was the best one in 6 of 6 seeds. In the lattice gas the same line is present, but
the runs I made (36 sites, one third filling) did not show a difference.

Repair: In optimize_discrete and optimize_ising keep x_best = x.copy() whenever e<e_best, and return
(e_best,x_best) as one more output. optimize_energy stores it in self._best, the multistart ignores it, and
anneal uses: if self._best[0]<best_e: best_e,best_state = self._best. The callers to change are
optimize_energy and optimize_energy_multistart of each class. Checked in verify3/fix: the kept energy equals
the visited one in every case, and test_latticegas.py and test_latticeising.py pass.

### classical-spins-5. most_perpendicular_vector stops at its random starting point when the vectors are small, since its tolerance 1e-5 is absolute

`classicalspintk/align.py:15`

Now: sc=1e-3: |v.n| = 0.07, 0.20, 0.34, 0.07, 0.26, 0.37, 0.11, 0.50 for seeds 0 to 7, a random direction.
most_perp_basis then leaves an out-of-plane part of 0.87 of the length of the vectors.

Right: 1 for every seed and every scale, since the direction does not depend on the length of the vectors.
sc=1 and 0.1 give 1.0000, with out-of-plane parts of 4e-7 and 6e-5 of the length, and at sc=0.01 this part is
already 4e-3.

Who meets it: The guide offers it for a set of vectors, for example a magnetization. Unit spins of SpinModel
are fine. It is met with the small moments of a mean-field state, of order 1e-3.

Repair: Replace the body of most_perpendicular_vector by vs = np.asarray(vs); return
np.linalg.eigh(vs.T@vs)[1][:,0], the direction of least weight. It is exact and has no random start; tp2v, the
jax functions and tol are then unused. Checked in verify3/fix: |v.n|=1 and out-of-plane part 0 at every scale
down to 1e-6. tests/classicalspin/test_classicalspin.py passes.

### composite-spinon-1. The Hall conductivity of the composite fermions takes a wrong plateau (not only a wrong sign) when a1,a2 are left-handed

`compositefermion.py:141-142`

Now: With a1 and a2 exchanged, sigma_xy = 1.0 at nu=1/3 (filling 5/6) and 0.4 at nu=2/3 (filling 2/3). Filling
1/6 also gives 1.0.

Right: 0.3333 and 0.6667, the values of the primitive cell. The composite fermion gap is the same in both
cells (0.86459 and 0.65972), so it is the same state. Independent route: the Streda count, the number of
states below the gap of the composite fermion Hamiltonian on 12 cells when add_periodic_peierls(1) is added,
gives C_cf=+1 on both cells, so sigma=1/3 on both. get_chern gives +1 on the first and -1 on the second. The
attached flux follows the Cartesian z axis (peierls.py uses the sign of a1 x a2) and get_chern follows a1,a2,
which is a recorded convention. C/(1+nflux*C) is not odd in C, so the mismatch gives -1/(1-2)=1 and not -1/3.

Who meets it: Default options, but only on a left-handed 2D cell: a geometry with user lattice vectors, or a
supercell matrix with negative determinant. All built-in 2D lattices the script could build, and the searched
supercells since 14 December 2026, are right-handed.

Repair: In composite_fermion_hall, after c = int(np.round(hcf.get_chern(nk=nk))), add: a1,a2 =
hcf.geometry.a1,hcf.geometry.a2; if a1[0]*a2[1]-a1[1]*a2[0]<0.: c = -c. The docstring should say that the
result is in the Cartesian frame, as the attached flux. Checked in verify3/fix: 1/3 and 2/3 in the three
cells, tests pass.

### kondo-anderson-1. The Kondo lattice loop runs on a Nambu Hamiltonian and puts the constraint and the hybridization on wrong orbitals

`kondolattice.py:275 KondoLatticeHamiltonian.get_mean_field_hamiltonian and scftk/kondolattice.py
kondo_lattice_mean_field`

Now: With a pairing of exactly 0 the loop converges without a message to energy -3.690199, V=0.930951,
lam=0.99990 and 2.99996 conduction electrons. With a pairing of 0.3 it also converges, to -4.271933.

Right: A pairing of zero adds nothing, so the result must be the one without Nambu: energy -0.824490,
V=1.333164, lam=-0.02041, 0.99301 conduction electrons. The constructor already refuses a Hamiltonian with
Nambu, so a refusal is the consistent answer. The indices 2*fi and 2*fi+1 are the f orbitals only with two
components per site, and the Nambu matrix has four.

Who meets it: A user who adds pairing (add_swave, setup_nambu_spinor) to the Kondo lattice after building it.
This is a rare combination, but the wrong number is silent. AndersonLatticeHamiltonian does raise in this
case, with a message that speaks of a hopping of an f orbital and not of Nambu.

Repair: At the start of get_mean_field_hamiltonian of both classes: check.require_spin(self, ...) and the
ValueError of fuse_localized_orbitals when self.has_eh. Checked in verify4/fix: both classes refuse with a
clear message, the spinless case gives the message of require_spin, and the normal case is unchanged.

### kondo-anderson-2. A non-Hermitian conduction Hamiltonian is silently read as Hermitian by the Kondo and the Anderson lattice

`kondolattice.py:538`

Now: KondoLatticeHamiltonian(h).non_hermitian is False. The energy per site of the Kondo lattice is -0.824490
with 1 site, equal to the one of the Hermitian chain with t=1, and -0.880837 with 2 sites. The Anderson
lattice gives -0.533503 and -0.633201. K(h).get_bands() at k=0.13 gives the real value 1.3691. An onsite loss
of -0.2i also changes nothing in the energy.

Right: The energy per site cannot depend on the cell. The ordinary mean field of the package (U=2, mf='ferro',
filling 0.3) on the same Hamiltonians gives -0.846586 per site for both cells. The exact eigenvalue of the
Bloch matrix at k=0.13 is 1.3691+0.5832i. The matrices of the fused Hamiltonian keep the non-Hermitian part,
only the flag is lost, so eigh reads half of the matrix.

Who meets it: Any non-Hermitian hc given to the two classes, a rare combination. The ordinary mean field and
the bands accept a non-Hermitian Hamiltonian.

Repair: check.require_hermitian(hc, 'the mean field of a '+name) at the start of fuse_localized_orbitals.
Checked in verify4/fix: both constructors raise NotImplementedError.

### orbital-magnetism-3. operator_berry, operator_berry_bands and topology.spin_chern ignore the gain and loss of a non-Hermitian Hamiltonian, with no error

`topology.py:1030`

Now: operator_berry = 147.45640149893617 with the gain and loss and 147.45640149893617 without, the same to
every digit. operator_berry_bands returns the real energies +-0.4739, and topology.spin_chern(nk=6) returns
-1e-16 with no error.

Right: The eigenvalues of H(k) there are +-(0.4566-0.5864i). A Kubo sum written by hand with the left and
right eigenvectors, over the states with Re E<0, gives -14.66+61.66i with the gain and loss, and 147.4564
without, so the hand sum is right in the Hermitian limit. The sibling topology.mesh_chern in the Wilson mode
refuses the same Hamiltonian with NotImplementedError.

Who meets it: Only non-Hermitian Hamiltonians, in calls to topology.operator_berry, operator_berry_bands,
spin_chern, and by reading also precise_spin_chern, write_spin_berry and bandstructure.berry_bands. Audit 14
(input-kinds-6) repaired this class for the other routines, and its list does not have these.

Repair: check.require_hermitian(hin,'the operator-resolved Berry curvature') as the first line of
topology.operator_berry and operator_berry_bands. Checked in my copy: operator_berry, operator_berry_bands and
spin_chern raise NotImplementedError. The guard looks at h.non_hermitian, so a Hamiltonian built with
non_hermitian=True is refused also when its gain is zero, as in the sibling routines.
test_operator_berry_oracle and test_operator_berry_ewindow pass.

### transport-1. HT.surface_dos(lead="l") gives the wrong end of the left lead

`transporttk/sdos.py:3-8`

Now: lead='l' gives (0.0663, 84.01), identical to lead='r'.

Right: The left lead extends to the left, so its surface at the junction is the last cell. The explicit
inverse of an 800-site chain gives (84.01, 0.0663) there, and
heterostructures.get_surface_green(HT,energy=-0.2,delta=1e-2) of the package gives 84.01 for the left lead and
0.0663 for the right one.

Who meets it: Every call with lead='l' whose lead has two different ends: end states, chiral edge modes of a
2D lead, or a cell without inversion. The default lead='r' is right.

Repair: dos.surface_dos: new keyword reverse=False, which takes algebra.dagger(h.inter) in 1D and passes
reverse=reverse to green_kchain in 2D. transporttk/sdos.py: return
surface_dos(H,reverse=(lead!='r'),**kwargs). Checked in verify6/fix: lead='l' gives (84.01,0.0663) in 1D, and
for a 2D Haldane junction at k=0.45 (46.08,0.225), equal to the last cell of the strip; lead='r' is unchanged.
In 2D with a hopping of range 2 or more it also needs the repair of transport-6.

### keldysh-3. didv(energies=[...], nk=...) of a 2D junction returns one number, the average over the energies too, with no message; with temp= the array form crashes in every geometry

`transporttk/didv.py:25-27` (found also as transport-2)

Now: h2.didv(energies=[0.3,2.5],nk=6) returns the single number 0.139202. Without nk it raises TypeError 'only
0-dimensional arrays can be converted to Python scalars', and with imode='simpson' a ValueError.
didv(energies=..., temp=0.05) raises the same TypeError for the 1D junction, the 2D one, the N-S one and the
LocalProbe.

Right: One energy at a time gives 0.176879 and 0.101525, and didv_curve gives the same two numbers; 0.139202
is their mean. The reference page (documentation/guide/reference-other.md, HT.didv_curve) says that
didv(energies=...) is the same as didv_curve and lists temp and nk. didv_curve([0.3,2.5],temp=0.05) works:
0.297767 and 9.24e-7 for the 1D junction.

Who meets it: A documented call form. The silent wrong number needs a 2D junction with nk (imode='grid'); the
crash comes with any finite temperature, and with the default momentum average in 2D.

Repair: The repair of transport-2 covers it: the dispatch to didv_curve in generic_didv, placed after the
temperature aliases so that T= and temperature= also work for a Heterostructure. Checked in verify6/fix
(v6.out).

### bse-1. An interaction V= given in one orientation of each pair (W(d) different from W(-d)^T) is taken with no message and gives wrong excitons and magnons

`bsetk/interaction.py:78-80`

Now: Spinless bichain, V1=1, nk=12, Q=0: lowest exciton 1.74540 with the intercell bond in one direction, and
1.20603 with both bonds in one direction. On the U=4, V1=0.5 antiferromagnetic bichain the Goldstone residual
is 1.0e-2 and the zero-energy excitons become 0.0327j. The dense and iterative solvers are both silent.

Right: The three dictionaries are the same operator in the documented convention H=(1/2) sum W_ij(d) n_i n_j,
so they must give the same energies: 1.55017, from the symmetric one. The symmetric one on the antiferromagnet
has the Goldstone residual 9e-11.

Who meets it: A user who writes V= by hand and lists each bond once, with the factor of two of the convention.
The docstring says that both orderings are present in the sum, so one can also read this as a misuse that is
not refused, in the class of the undersized V= of bug_audit_12 (item 40). density_interaction always gives the
symmetric form. It is the same root cause as bse-3.

Repair: The symmetrization in bare_interaction of bse-3, nothing else. Checked in the patched copy: the three
writings give 1.656302 on the chain and 1.550172 on the bichain (1.556294 for the iterative solver), and a
symmetric W gives the same numbers as before.

### chi-4. The 0D charge response routines take a Nambu Hamiltonian and give a wrong density response: the anomalous part is missing, and chargechi_reciprocal adds the holes with the sign of the electrons

`chi.py: chargechi`

Now: Static response of site 3 to site 2, chargechi summed over the electron orbitals: 0.105776.
chargechi_reciprocal(i=2, E=0.7, delta=0.1): [0, 0.6356, 0.8617, 1.2119, 0.8520, 0.6318], with an exact zero
at k=0 because electrons plus holes of a site is the identity.

Right: The finite difference of the electron density of site 3 against the onsite energy of site 2 is
0.0824107, and chiAB_q gives 0.0824107. For the reciprocal form, the Fourier transform of the chiAB_q row with
tau_z, without the degenerate-pair term: [1.3265, 0.4560, 0.5792, 0.9312, 0.9399, 0.2745]. Without pairing,
the static values all agree (-0.0253719) and the reciprocal ones agree to 5 digits.

Who meets it: Any 0D superconducting island passed to these functions. It is the sibling of finding 5 of
bug_audit_12.md, which was repaired in chiAB_q only. chargechi documents i and j as orbitals, so there it is
the missing pair contraction; in chargechi_reciprocal the documented quantity is the density of every site.

Repair: In chi.chargechi and chi.chargechi_row, after require_hermitian: if h.has_eh, raise
NotImplementedError that names h.get_chi(). chargechi_reciprocal goes through chargechi_row, so two checks are
enough. Checked in verify8/fix: the three routines raise for a Nambu Hamiltonian and the normal one runs.
timeevolution.evolve_chi has the same operator and no check; I read it and did not run it.

### chi-3. The winding kernel accepts a mean field with exchange between neighbors and drops its Fock rung, where the sister route refuses it

`chitk/responsewinding.py`

Now: Lowest mode 1.1293 for J1=-1 and 2.1555 for J1=-2, with no message.

Right: The pair basis and TDHF both give 1.11587 and 2.13076. Control with U alone: 0.62852 from the three
routes. kernelchern.spin_rpa_kernel raises NotImplementedError on the same Hamiltonian, and the docstring of
spin_kernel says that the default vertex "takes an onsite interaction only". The check inside _full_spin_U
lets a recorded neighbor exchange (h.Vchannels) through.

Who meets it: Rare: a direct call of chitk.responsewinding with a J1, J2 or J3 mean field. The mode energies
are off by 1 percent here. I did not find a case where the Chern number itself changes.

Repair: In responsewinding.spin_kernel, inside 'if V is None', before _full_spin_U(h): if
spinchi._use_pair_basis(h), raise NotImplementedError as kernelchern.spin_rpa_kernel does. The spinon saddle
passes, since _use_pair_basis is False for site_spin_vertex, by reading. Checked in verify8/fix: U alone runs,
J1=-1 raises, and tests/chi/test_response_winding.py and tests/chi/test_pair_basis_reroute.py pass.

### kpm-4. h.get_total_energy(use_kpm=True) has a fixed scale=10 and npol=100, so the result depends on the unit of energy, and a spectrum beyond 10 cannot be done at all

`spectrum.py:360`

Now: Energy divided by the unit u, mean over 5 seeds with a seed-to-seed spread of 0.020: -1.666 at u=1,
-1.936 at u=0.1 (16% off, 13 times the spread), -12.21 at u=0.01 (7 times too large). At u=4 it raises 'Pass a
scale at least as large as the largest eigenvalue', but total_energy has no scale argument (scale=20. gives
TypeError: unexpected keyword).

Right: -1.67162 for every u, from the diagonalization on the same nk=12 mesh (H is linear in u, so E/u is
constant). The size of the error agrees with an estimate by hand: the Jackson width is sigma = pi*scale/(2
npol) = 0.157, and a level near zero cut at zero gives -sigma/sqrt(2 pi) per state, -0.125 for the two states,
which is -12.5 u at u=0.01.

Who meets it: The documented option use_kpm=True (documentation/guide/reference-hamiltonian.md:187) with its
only possible parameters, for a Hamiltonian in eV with small hoppings, a moire model, or any spectrum beyond
10. bug_audit_16.md:98 records as open only the stochastic error of 0.6 to 2.3 percent of the fixed 20 vectors
and 100 polynomials. The systematic error of the fixed scale and the missing scale argument are not in that
record.

Repair: In spectrum.total_energy, enek: scale = 1.1*max(kpmtk.bandwidth.estimate_bandwidth(hk),abs(fermi)) per
k-point, and 1 for a zero matrix, in place of scale=10. Checked in verify8/fix on the honeycomb with
sublattice imbalance 0.5u, nk=12, 5 seeds: E/u = -1.6661 with a spread of 0.0203 for u=0.01, 0.1, 1, 4 and 12,
against the exact -1.6716. tests/kpm/test_kpm_total_energy.py passes. The stochastic error of the 20 vectors
stays, as recorded. Letting ntries and npol be given in the call is an addition and not needed for the repair.

### superconductivity-1. get_average_dvector(non_unitarity=True) and the label 'Non-unitary superconductivity' depend on the choice of the unit cell

`sctk/dvector.py:110`

Now: Square lattice: 1x1 cell gives [0,0,0.1296] and the label is present. The 2x2 and 3x3 supercells of the
same h give [0,0,0] and the label is absent. Honeycomb with pwave d=[0.3,0.5j,0.2], delta=0.3 and an s-wave
0.2: [0.00486,0,0.010935] in the 1x1 cell, [0.000972,0,0.002187] in the 2x2 and 3x3 supercells, a factor 5.

Right: The same number in every cell, since the supercell is the same Hamiltonian. The code squares i d_ij(k)
x d_ij*(k) element by element, which is not a trace, so it changes when the bonds are split over more sites.
With the matrix product Q_ij(k) = i sum_l d_il x d_jl^* and sum_j |Q_ij|^2 I get 0.1296 (square) and
[0.00486,0,0.010935] (honeycomb) in the 1x1, 2x2 and 3x3 cells. For one site per cell it is the present
number.

Who meets it: Default options of a documented method, for any triplet pairing with a complex d-vector in a
cell with more than one site. Through identify_superconductivity it reaches scf.identify_symmetry_breaking(),
where the label is lost in a supercell.

Repair: In sctk/dvector.py add def nonunitarity_matrix(d): dc = np.conjugate(np.transpose(d,(0,2,1))) return
1j*np.array([d[a]@dc[b] - d[b]@dc[a] for (a,b) in ((1,2),(2,0),(0,1))]) and in average_hamiltonian_dvector use
out = np.mean([np.abs(nonunitarity_matrix(f(k)))**2 for k in ks],axis=0). The rest of the function stays.
Checked in the patched copy: equal to the hand-made number in all nine cells, the label is there in the 1x1,
2x2 and 3x3 square cells, and tests/superconductivity/test_dvector_convention.py,
test_dvector_hilbert_space.py and tests/scf/test_nonunitarity_triangular.py pass. In verify9/repairs_all.diff.

### superconductivity-2. generate_spin_spiral sets a wavevector with |q|<3.16e-4 to zero without a message

`rotate_spin.py:286`

Now: q=3e-4 gives the bands of q=0, [0.118034, 1.118034]. The spiral stiffness (E(q)-E(0))/q^2 of a chain in a
turning field 0.5 (onsite 0.4, nk=400) is exactly 0.0 at q=1e-4 and at q=3e-4.

Right: The analytic bands 2cos(2 pi (k+q/2))+0.5 and 2cos(2 pi (k-q/2))-0.5 are 1.116241 and 0.119826, an
error of 1.8e-3. At q=3.3e-4 the code and the formula agree to all digits. The stiffness is -0.16688 at
q=3.2e-4 and -0.16667 at q=1e-3.

Who meets it: Default options, only for small wavevectors: a spin stiffness by finite differences, or a spiral
of period longer than about 3160 cells. The records of audit 15 repaired other parts of this routine and do
not mention the cut.

Repair: In rotate_spin.py, generate_spin_spiral, replace the line with qspiral.dot(qspiral)<1e-7 by: if not
np.any(qspiral): pass # no spiral, any bond is allowed; and keep the elif with _require_symmetric_bonds.
Checked in the patched copy: q and q+2 agree to nine digits for every q, q=0 is unchanged, and
tests/magnon/test_spin_spiral.py and tests/chi/test_local_rotation_channels.py pass.

### embedding-ldos-9. commensurate_skyrmion with r0= is not commensurate: the distance to the center is not folded to the lattice, so a center near the edge of the cell gives a cut skyrmion

`potentials.py:391-411`

Now: r0=g.r[0] (a site at the corner of the cell): 10 sites in the texture, mean mz -0.833.
f(q)=[0.15,0.10,0.98] and f(q+a1)=[0,0,-1].

Right: All sites of the triangular supercell are equivalent, so the texture on the crystal must be the same
for every r0: 29 sites and mean mz -0.588, as for r0=g.r[27] in the middle. A commensurate texture needs
f(q+a1)=f(q).

Who meets it: Only with r0= given closer than about 3|a1|/8 to the edge of the cell. The default center is
fine, and the shipped example 2d/vortex_lattice looks unaffected.

Repair: In potentials.py, commensurate_skyrmion, fold the vector to the center to the shortest one of the
lattice. Before fun: A = np.array([g.a1,g.a2,g.a3][:g.dimensionality]).reshape(-1,3); Ai = np.linalg.pinv(A)
if len(A)>0 else np.zeros((3,0)); ls = [np.array(d[:len(A)])@A for d in g.neighbor_directions(1)] if len(A)>0
else [np.zeros(3)]. In fun after r = r - rc: r = r - np.round(r@Ai)@A; r = min([r+l for l in ls],key=lambda x:
x.dot(x)). Checked in the patched copy: mean mz is -0.611 (triangular) and -0.662 to -0.668 (square, the
sampling) for the four centers, and f(r+a)=f(r) to 3e-15.

### embedding-ldos-3. In 1d commensurate_potential accepts a phi (or a non integer k) that breaks the period of the cell, which the 2d branch refuses

`potentials.py:117-118`

Now: phi=0.5: -0.0287 at r and -0.3719 at r+a1. k=0.5: 0.0599 at r and -0.0599 at r+a1. In 1d phi rotates the
wavevector out of the chain, so it changes the wavelength and not the phase.

Right: The same value at r and r+a1, as for phi=0, k=1 (0.12634 at both). The docstring says commensurate with
the lattice, and in 2d _cn_is_periodic raises a ValueError for such a k or phi.

Who meets it: Rare: only with phi= or a non integer k= in 1d. The onsite values on the cell are then a
potential with a jump at the edge of the cell, without a message.

Repair: In potentials.py, at the start of the 1d branch: if not
_cn_is_periodic(g,1,k*b1,kwargs.get('phi',0.)): raise ValueError with the message of the 2d branch (use an
integer k and no phi). In _cn_is_periodic loop over (g.a1,g.a2)[:g.dimensionality], since a2 is not a period
in 1d. Checked in the patched copy: phi=.5 and k=1.5 raise, k=1, k=3 and phi=pi keep their numbers, and
tests/geometry/test_reciprocal_vectors.py passes.

### wannier-symmetry-2. The spread, the centres and sometimes the functions of get_wannier_hamiltonian depend on the origin of the geometry

`wanniertk/wannierize.py:874 and :909`

Now: Gapped honeycomb (mass 0.6), bands=[0,0]: nk=6, shift (3,1): spread 3.2125; nk=8, shift (-3,2): 32.44.
Kagome (onsite -2,0.3,2.5), bands=[0,1], nk=6, shift (2,1): 24.33, and one centre at (-0.50,-2.02).
One-orbital graphene by disentanglement, nk=6, shift (3,1): 3.95. 3x3 honeycomb supercell, bands=[0,8], nk=2,
shift (1,1): 55.5. No warning is given in the honeycomb and kagome cases.

Right: A shift by whole cells changes nothing. Without it the spreads are 0.3628, 0.3876, 0.3294, 0.652 and
1.427. The kagome centre taken directly from wannier_functions is (5.50,1.445), and the reported one is off by
2(a1+a2), which is not a vector of the nk=6 supercell. In the honeycomb case (3,1) the function itself is
wider (direct spread 3.43 against 0.41), in the case (-3,2) only the reported numbers are wrong. When one
common integer shift is removed from the fractional positions before the overlaps, the spreads 0.3628, 0.3876
and 0.3294 come back.

Who meets it: Default options, but the sites have to be far from the origin compared with nk: 2 pi b.tau/nk
above pi for some b-vector. The default centred cells and supercells that I ran are right. For one band the
band error does not move (0.0175 at every shift at nk=6), so there the wrong parts are the spread, the
centres, the geometry of the result and sometimes the function. For kagome the off-mesh error goes from 0.0368
to 0.0389.

Repair: Subtract one common integer vector, round(mean of the fractional positions) along the periodic
directions, from the positions used in _build_overlaps, and add it times the lattice vectors to wann_centres
before _centres_with_padded_components, also in the split-group branch. The subtraction was run: spread 0 and
a delta function at the three shifts for nk=6, with the centres off by exactly the removed vector. Adding it
back was not run.

### wannier-symmetry-5. wannier.read_supercell_hamiltonian(nsuper>1) returns a geometry with nsuper^2 times too many sites

`wannier.py:668`

Now: nsuper=2: 32 sites for 8 orbitals. nsuper=3: 162 sites for 18 orbitals. The routine only prints
'Dimensions do not match' and goes on.

Right: 8 and 18 sites. The spectrum itself is right, it agrees with the folded primitive one to 3e-10. The
geometry of the primitive cell is compared with the matrix of the supercell, so it always looks wrong, the
dummy geometry of the supercell is taken, and get_supercell is applied to it a second time.

Who meets it: Every call with nsuper>1, also with a good wannier.win. Everything that uses positions is
affected. I found no caller in the repository.

Repair: Compare the sites of the primitive geometry with the dimension of the primitive matrix,
len(h.intra)/nsuper^2, build the dummy geometry of that primitive size, then call get_supercell(nsuper) once,
and raise if the sizes still differ. The order of the cells is right: in h.py read_geometry().get_supercell(2)
puts the hopping 0.2 on the steps along a1 and 0.3 on those along a2, as in the matrix. The full repair was
not run.

### geometry-hoppings-2. Shell couplings tij=[t1,t2,..] and V1, V2, V3 go to the wrong neighbors when the positions have a rounding of 1e-6 or more

`neighbor.py:232-263`

Now: Displacements of 1e-6: lowest level -0.5433, largest entry of H-H_exact 0.8. File with 4 decimals: the
three shells are 1, 1.000035 and 1.000061, so tij=[1,0.2] writes 0.2 on the 76 first-neighbor entries and
nothing on the second neighbors. shell_interaction(g,[1,0.5,0]) loses V1 completely (16 entries of 0.5 are
left). Mean field with V1=2: energy -21.560, gap 0.372. No message in any case.

Right: Lowest level -1.8243 from the matrix written by hand (1 for |d-1|<0.1, 0.2 for |d-sqrt3|<0.1), which
the code gives at zero displacement. Exact positions: 1.0 on 76 entries and 0.2 on 124; mean field with V1=2:
energy -31.148, gap 0.654. The default hopping keeps its 76 entries in every file.

Who meets it: Any geometry whose equal bonds differ by 1e-6 or more: files read with read_xyz and, by reading,
relaxed structures, with the documented tij list or V1, V2, V3. The built-in lattices are exact and not
affected.

Repair: Group the sorted distances in shells of bounded width: a new shell starts when the distance is more
than about 1e-2 above the first member of the shell, not above the previous distance, so that the dense
distances of a twisted bilayer do not chain into one shell. Return the mean, and match a pair to the nearest
shell within the same width, in distance_hopping_matrix and in scftk/sparsemeanfield.py, and enlarge the
radius of the pair search and of cells_within by that width. Prototype run on the flake: exact matrix at 0, 6,
5, 4 and 3 decimals, and the shells of the perfect honeycomb do not change. The other users of
neighbor_distances were not run.

### geometry-hoppings-3. Haldane and Kane-Mele couplings vanish without a message when the bond length is off 1 by 5e-6 or more

`kanemele.py:259-283`

Now: eps=1e-5, 1e-4, 1e-3 and 4e-3: gap 0.0 for both terms. Flake from a file: 32 Haldane entries with 5
decimals and 0 with 4 or 3 decimals. No error.

Right: Gap 9*t2=0.9, as at eps=0 and 1e-6, since the first-neighbor hopping is unchanged (76 entries in every
file). The flake has 124 Haldane entries with exact positions. On the same files add_rashba keeps its 152
entries, since it uses the window 0.99<d^2<1.01.

Who meets it: Same geometries as the previous finding: files with 3 to 5 decimals and, by reading, relaxed or
slightly strained lattices. With 5 decimals only part of the bonds get the term, which is harder to notice.
Built-in lattices are not affected.

Repair: In km_vector_jit replace abs(dr1m-1.)<tol and abs(dr2m-1.)<tol by 0.99<dr1m<1.01 and 0.99<dr2m<1.01.
Run in a patched copy: Haldane gap .90002 and .90180 with Chern 1 at eps=1e-5 and 1e-3, Kane-Mele .90018 and
.90180 at 1e-4 and 1e-3, nothing changes at eps=0. If check.require_bonds is added, put it in the public
add_haldane and add_kane_mele and not in the shared add_haldane_like, since the valley operator accepts a
geometry with no first neighbors (not run).

### geometry-hoppings-4. add_modified_haldane and add_anti_kane_mele do nothing on a lattice without sublattice, and on kagome they multiply by the site labels 0,1,2

`kanemele.py:300-313`

Now: Triangular lattice: the matrices do not change and there is no message (`if not has_sublattice: return`).
Kagome with add_modified_haldane(0.1): the bonds get the weights 0.5, 1 and 1.5 from (label_i+label_j)/2, and
the top band at the three M points is 2.0298, 2.0075 and 2.0664. Relabeling the sublattices as [1,2,0]
permutes these three numbers.

Right: The three M points of kagome are equivalent under the threefold rotation, and plain add_haldane gives
2.0298 at all three. The guide defines the term with a sign tau_i=+-1, which three sublattices do not have.
add_sublattice_imbalance raises a ValueError on both lattices for this same reason (bug_audit.md 2.4).

Who meets it: Default call on the triangular, kagome or pyrochlore lattices. The honeycomb lattice is right.
On the triangular lattice the plain Haldane term is also zero, because its two paths cancel, so there the loss
is only the missing message.

Repair: In add_modified_haldane and add_anti_kane_mele call check.require_sublattice and raise a ValueError
when geometry.sublattice_number is not 2, as Hamiltonian.add_sublattice_imbalance does. The valley operator,
add_valley_exchange and the antihaldane guess use this function, so they will raise on these lattices too. Not
run; the tests that use a valley option on triangular or kagome lattices have to be run after it.

### geometry-hoppings-5. HoppingGenerator.apply on a sparse generator does a matrix product instead of the product of the entries, and scaling or adding one raises

`specialhopping.py`

Now: AB bilayer at k=(0.13,0.27): levels [-7.955,-0.183,0.118,0.560]. Monolayer with ti=0: band edges -6.002
and 2.001. 2*G and G+0.*NNG(g,[1.]) raise 'The truth value of an array with more than one element is
ambiguous'.

Right: A modulation equal to 1 is the identity: [-1.902,-1.266,1.495,1.674] for the bilayer, -3.001 and 2.999
for the monolayer, as G alone gives. A dense generator (NNG) under apply agrees with the explicit function to
1e-5.

Who meets it: twisted_matrix, the only sparse generator in the package, wrapped in a HoppingGenerator to
modulate or scale it. NNG and ILG return dense matrices and are right.

Repair: Turn the matrix dense in the operations of HoppingGenerator: algebra.todense(self.f(rs1,rs2))*p in
apply, and algebra.todense in place of np.array in __mul__ and __add__. Checked with a generator that returns
the dense matrix: apply, 2*G and G+G agree with the explicit matrices exactly.


## Calls that stop with an error and should work

### new-green-3. h.get_berry_curvature(mode='Green') crashes for a non-Hermitian Hamiltonian

`nonhermitiantk/topology.py:6`

Now: TypeError: get_berry_curvature_master() got multiple values for keyword argument 'mode'. The same
TypeError comes with mode='Wilson'.

Right: mode='Green' is the mode the routine uses when none is given, so it should return the same map as the
call without mode (map mean 0.656 at nk=8 with reciprocal=False). mode='Wilson' should give the
NotImplementedError that h.get_chern gives, that the Wilson curvature needs a Hermitian Hamiltonian.

Who meets it: Non-Hermitian Hamiltonian with an explicit mode=.

Repair: In nonhermitiantk/topology.py: def get_berry_curvature(self,mode="Green",**kwargs), and return
BC(self,mode=mode,**kwargs). Checked in verify1/fix: mode='Green' gives the same 1.5185 as the default, and
'Wilson' gives the NotImplementedError that a Hermitian Hamiltonian is needed.

### new-green-6. get_chern_operator_sector and get_berry_curvature_operator_sector do not accept an operator by name (low)

`topologytk/topologicalsector.py:8 and :19`

Now: TypeError: 'str' object is not callable, raised in filter_state (occstates.py:145)

Right: 1.0, the value with operator=h.get_operator('sz'). The sibling get_chern_operator_sign_sector takes
names and matrices through topology.get_operator.

Who meets it: Any call with a name, and by reading also with a plain matrix. bug_audit_2 repaired the same
error in h.get_chern, h.get_berry_curvature, chern_density and chern_qtci, but does not name these two.

Repair: In topologytk/topologicalsector.py add operator = _hermitian_operator(H,operator) as the first step of
both functions, the helper that the sign-sector function already uses. It takes names, matrices and callables,
and refuses None and a non-Hermitian Hamiltonian. Checked in verify1/fix: operator='sz' gives 1.0 for sector
1, the same as the Operator object, and test_survey_loose_ends.py passes.

### graphene-strain-3. g.add_strain raises AttributeError on the square, Lieb and zigzag honeycomb lattices and after g.remove(), and leaves the reciprocal vectors of the unstrained lattice

`geometrytk/strain.py:3` (found also as geometry-hoppings-7)

Now: AttributeError: 'Geometry' object has no attribute 'frac_x' in the four cases. For the twisted bilayer
a1.b1 = 1.05 after the strain, and the kagome lattice at s=0.1 keeps b1=(0.5,-0.2887,0) with a1=(2.2,0,0).

Right: The strained square lattice with a1*(1+s), a2*(1-s), as kagome and honeycomb give; and a1.b1=1 by the
definition ai.bj=delta_ij of get_reciprocal.

Who meets it: The crash: default options on the simplest 2d lattice. The old b1,b2 are read by the closest
k-replica of the k-paths and by the labels; I found no wrong observable from them, the labels K and M of the
strained honeycomb came out equal.

Repair: geometrytk/strain.py: call g.get_fractional() before scaling the lattice vectors, and again after
g.fractional2real(). Checked in verify2/fix: the seven lattices run, with a1.b1=a2.b2=1 and lengths scaled by
1.1 and 0.9. tests/hopping/test_hamiltonian_owns_its_geometry.py passes.

### graphene-strain-4. The relaxation refuses an AB bilayer given in another unit cell, with a false message about the bond length

`graphenetk/relax.py:174`

Now: ValueError: 'relax_structure assumes geometry.honeycomb_lattice()'s bond length (1.0); got a
nearest-neighbor distance of 2.0000 in layer 0' for the cell [[1,0],[1,1]], and 1.3660 for [[2,0],[1,1]].

Right: The crystal is the same and all its bonds are 1, so the energy must be the -0.2435 meV per cell of the
primitive cell. The check looks for neighbors inside the cell only, without the periodic images.

Who meets it: Small cells where the bonds cross the border. Twisted cells pass: the m0=3 bilayer gives the
same energy and displacement in six different cells.

Repair: Compute owner_intra, nbr_intra, d0_intra first and take the bond lengths from
np.linalg.norm(d0_intra[0],axis=2), which has the periodic images. Checked in verify2/fix: the five cells all
give -0.2435 meV, and tests/moire/test_graphene_relax.py passes.

### classical-spins-6. load_magnetism() and read() fail on a model with one site, although write() saved it

`classicalspin.py:124`

Now: LatticeIsing.read raises 'TypeError: object of type len() of unsized object' (LatticeGas.read has the
same line, not run). After SpinModel.load_magnetism the angles are scalars and energy() raises an einsum
error.

Right: The round trip gives back the same single spin, as it does for more sites (checked on a 2x2x2 cubic
cell).

Who meets it: Rare and of low importance: only the one-site primitive cell. np.genfromtxt gives a 1D array for
a file with one row.

Repair: np.atleast_2d(np.genfromtxt(name)).transpose() in SpinModel.load_magnetism, LatticeGas.read and
LatticeIsing.read. Checked in verify3/fix: the three round trips give back the state, and the energy of the
spin model is the same to all digits (0.36153330386809357).

### composite-spinon-3. get_moment_spinchi of the Anderson lattice raises a broadcast error for a q of two components on a 2D lattice, while the same call with U= runs

`kondotk/spinonchi.py:155`

Now: ValueError: operands could not be broadcast together with shapes (64,3) (2,), for both components zz and
+-. With U=0.1 the same q runs and gives shape (8,1,1).

Right: The response at q=[0.3,0.1,0.], which agrees with localspinchi.spin_chi to 4e-15. localspinchi and
chiAB pad q with chiAB._q_vector. Finding 31 of bug_audit_12 repaired this same crash in localspinchi, and
this file was not covered.

Who meets it: Any 2D Anderson lattice with q given by two components and no U. It is a crash and not a wrong
number, so low severity.

Repair: In spinon_spinchi, before q is used: if q is not None: q = _q_vector(q), with from ..chitk.chiAB
import _q_vector. q=None must stay None, since _q_vector(None) is q=0 and would replace the local response.
This single line covers _kpoints, at_zero and _check_rpa_stability. Checked in verify3/fix: two and three
components give identical arrays, the q=None result does not change, and
tests/kondolattice/test_anderson_spinchi.py passes.

### kondo-anderson-3. A junction or an embedding of a converged Kondo or Anderson mean field crashes when a hopping reaches two cells

`transporttk/layers.py:22`

Now: Both calls raise NotImplementedError, 'the supercell of the converged mean field of a
KondoLatticeHamiltonian is not implemented ... Take the supercell before get_mean_field_hamiltonian'. The user
asked for no supercell of the mean field, the routine builds it inside. The junction of an Anderson lattice
raises the same.

Right: The same matrices as an ordinary Hamiltonian, kondolattice.bands_of_mean_field(h2), give a dI/dV of
2.0000 at E=-1.5 and at E=2.0, and an embedded DOS of 0.201249. The same crystal written with a 2-site cell,
where the hoppings reach one cell only, gives 2.0000 with the Kondo class itself. With t2=0 the embedding of
the Kondo class works and agrees with the ordinary Hamiltonian.

Who meets it: Converged Kondo or Anderson lattices with a second-neighbor hopping in the conduction electrons
(measured), and by reading also with a coupling or a form factor that reaches two cells. The refusal of
h.get_supercell() for a converged state is a recorded decision (bug_audit_14, 15 and 16). The ribbon and the
film were already moved to bands_of_mean_field in audit 15, and these internal callers were not.

Repair: Use htk.supercell.uncut_supercell(h, ...) in place of h.get_supercell(...) in transporttk/layers.py
lead_supercell, in the two places of greentk/supercell.py supercell_green, and in
embedding.onsite_supercell_multicell. Checked in verify4/fix: the Kondo class then gives didv 2.0000 and the
embedded DOS 7.16005, the same as the ordinary Hamiltonian; test_supercell_of_the_lattice.py passes.
kdos.surface_kdos and qpitk/impurity.py have the same call by reading, I did not run or change them.

### constraints-scf-3. scf.identify_symmetry_breaking(tol=...) raises TypeError, the tolerance is given twice

`scftk/densitydensity.py:1491-1493`

Now: TypeError: pyqula.meanfield.identify_symmetry_breaking() got multiple values for keyword argument 'tol'

Right: ['magnetic','antiferro'], as the call without tol gives. The function
meanfield.identify_symmetry_breaking(h0,h,as_string=False,tol=1e-3) takes tol, and the method forwards
**kwargs to it, so tol is one of the only two keywords it can take.

Who meets it: Any user who passes a tolerance to the method. The default call works.

Repair: kwargs.setdefault('tol',10*self.tol) before the call, and remove the explicit tol. Checked in
verify4/fix: the call with tol=0.01 gives ['magnetic','antiferro'] and the default is unchanged.

### topology-rest-2. The symmetry check uses an absolute 1e-6, so the parity Z2 and the mirror Chern number refuse a mean-field Hamiltonian at the default tolerance, and in a small unit of energy a broken mirror is accepted

This is also the cause of wannier-symmetry-8 below.

`symmetrytk/pointgroup.py:294 and :344`

Now: (a) get_parity_z2() raises 'no inversion center was found ... this Hamiltonian has no inversion symmetry'
and get_mirror_chern() raises 'no mirror symmetry z -> -z', with hs.matrix_error=1e-4. The same with tol=1e-5
passed to the loop. (b) get_mirror_chern() returns -1.0 at a hopping of 1e-6 and 1e-7.

Right: (a) The same loop with tol=1e-8 gives parity Z2 = 1 and mirror Chern = -1, so the state has both
symmetries and only the noise of the loop is seen. On the default-tolerance state has_time_reversal_symmetry()
is True and get_spin_chern() is 1.0. (b) The same model at hopping 1 and 1e-3 raises, since the Rashba
coupling breaks the mirror. The answer must not depend on the unit of energy.

Who meets it: (a) Default options: any symmetric insulator out of get_mean_field_hamiltonian() followed by
get_parity_z2() or get_mirror_chern(). By reading, chern_mod_n, corner_charge and z4_indicator go through the
same check, and so does a Hamiltonian read from a Wannier file, whose matrix_error is 1e-6. (b) Rare, only for
hoppings around 1e-6.

Repair: In compile_symmetry compare with limit = op_tol*_largest_element(h) + 10*(h.matrix_error or 0), the
rule of has_time_reversal_symmetry. In symmetry_eigenvalues the representation check needs the same allowance,
tol + noise/gap with noise = 10*matrix_error and gap the distance between the last occupied and first empty
level at k. In my copy this gives Z2=1 and mirror Chern -1.0 for the random state, refuses the broken mirror
and the broken inversion at 1e-6 and 1e-7, and leaves Kane-Mele at scales 1 to 1e11 unchanged;
test_symmetry_eigenvalues, test_spin_mirror_chern, test_invariant_energy_unit and test_pointgroup pass. I ran
noise/max(gap,noise), which is too loose: when the gap at k is of the size of the noise the check is switched
off. It is better to raise when gap <= 10*noise; this variant was not run. After a loop at the default
tolerance a symmetry breaking below about 1e-3 is then accepted, as for time reversal.

### keldysh-2. didv_curve and the finite-temperature get_kappa of a 2D junction between two superconductors raise, while didv of the same junction works

`keldyshtk/current.py`

Now: didv_curve raises NotImplementedError 'keldysh.dc_current only supports 1D leads'.
get_kappa(energy=0.7,temp=0.1,T=0.3,...) raises the same.

Right: didv_curve is documented as [ht.didv(energy=e) for e in es], with nk for two 2D leads, and
didv(energy=0.7) of this junction returns a number (6.65e-07 at these very loose settings) by averaging the 1D
junctions at each transverse momentum. The docstring of build_shared_selfenergy says 'Returns None (never
raises)' for a junction it cannot take.

Who meets it: Default options of didv_curve for any 2D junction with two superconducting leads. With
use_aaa=False the shared fit is skipped.

Repair: keldyshtk/current.py, build_shared_selfenergy: return None also when
getattr(ht,'dimensionality',1)!=1. Checked in verify6/fix (v6.out): didv_curve([0.7]) and didv(energies=[0.7])
give 6.6525e-07.

### keldysh-4. get_dc_current of a junction made with get_central_heterostructure crashes with a numpy broadcast error when the island has more than one site

`keldyshtk/current.py`

Now: ValueError: operands could not be broadcast together with shapes (12,12) (4,4)

Right: The docstring of get_central_heterostructure says that all the existing methods of a Heterostructure
apply unmodified, and landauer of the same junction gives 0.99970. The Floquet assembly takes blocks of the
lead size only, and the size check in _prepare_system compares only the two leads. I did not compute the
correct current independently.

Who meets it: Rare: an island of several sites from get_central_heterostructure together with the Floquet
current. It is a crash with an unclear message, not a wrong number.

Repair: The smallest repair is a check in _prepare_system: when a diagonal block of hlist has a size different
from dim, raise NotImplementedError saying that the Floquet current needs central blocks of the size of the
lead cell. The full repair is offsets per block in floquet_hamiltonian and _dense_floquet_integrand, with the
projectors kept on the right lead cell. Neither one was built or checked by me.

### superconductivity-6. The p-block list has 'An' where 'Sb' should be, so the spin-orbit coupling of antimony is refused

`angular.py:47`

Now: names_soc_orbitals('Sb') raises ValueError 'no spin-orbit orbital basis is tabulated for this element;
only p-block and d-block elements are', and 'An' returns ['px','py','pz'].

Right: The fifth row of the p block is In, Sn, Sb, Te, I, so Sb gives ['px','py','pz'] as Sn and Te do.

Who meets it: h.get_soc('Sb',soc) of a Hamiltonian read from Wannier90 files (wannier.py:317 calls
generate_soc, which calls this function). I ran names_soc_orbitals, and only read the path from get_soc. In
the same file, with no caller in the package: angular_momentum(['s']) raises UnboundLocalError, and a list
that mixes p and d orbitals gives <px|Lz|py>=0 in place of -1j.

Repair: In angular.py, names_soc_orbitals: patoms += ["In","Sn","Sb","Te","I"]. Checked in the patched copy:
Sb gives -1, -1, 0.5 (four times). I did not check the side remark on angular_momentum, which has no caller.

### wannier-symmetry-7. wannier.save raises AttributeError for 1D and 2D Hamiltonians, and it ignores output_file

`wannier.py:725`

Now: 2D, from read_multicell_hamiltonian: AttributeError, Geometry has no attribute frac_z. Chain: no
attribute frac_y. Cubic lattice without a previous get_fractional(): no attribute frac_x. By reading, line 793
writes 'wannier.xml' whatever output_file is. This second part was not run, since the crash comes first.

Right: The xml file under the name given in output_file. get_fractional sets frac_x, frac_y and frac_z only
for the periodic directions, while frac_r always has the three columns.

Who meets it: Every 1D and 2D Hamiltonian, the default call without arguments included, since it reads a 2D
Hamiltonian. I found no caller in the repository.

Repair: Call geo.get_fractional() and take the columns of geo.frac_r in place of geo.frac_x, frac_y and
frac_z, and use output_file in the last three statements (tree.write, parse, open). The first part was run by
setting the attributes from frac_r, the second was not run.


## Options that are dropped without a message

### new-green-2. window= is dropped without a message when mode='Green' or an operator is given

`topology.py:40`

Now: Path at two k-points: [0.99853, 1.05038] with mode='Green' and with the identity operator, the same as
with window=None. Mean of the map over 2 pi: 0.33150, the same as with window=None.

Right: [0, 0] on the path and 0.00265 for the map, from the Wilson mode, which honours the window. At the
second k-point the levels are -0.658, 0.080, 1.660 and 2.418 (a6.py), so no state is inside the window and the
curvature is zero.

Who meets it: Any call with window= together with operator= (which switches to Green silently) or
mode='Green'. By default window is None. max_waves is dropped in the same way, this was only read.

Repair: The same helper berry_green_check(h,window,max_waves) in get_berry_curvature_path and
get_berry_curvature_master, raising a ValueError when window or max_waves is given and the mode is Green, also
when operator= switched to it. Checked in verify1/fix: the Green and operator calls raise, Wilson is
unchanged.

### tmdc-models-3. tdbg, and twisted_multilayer_graphene with g given, silently drop every geometry keyword and any misspelled one

`specialhamiltonian.py:13`

Now: The change of the intracell matrix and of the positions is exactly 0.0 for the three keywords, with no
message.

Right: twisted_bilayer_graphene takes shift, and raises TypeError 'got an unexpected keyword argument' for t
and nonsense. specialgeometry.tdbg accepts shift and the other geometry keywords.

Who meets it: Any keyword of tdbg besides ti, lambi, lamb, dl, is_sparse and has_spin; shift, the registry of
the two bilayers, is the physical one.

Repair: tdbg(n=4,dl=3.0,shift=None,**kwargs) passes shift and dl to specialgeometry.tdbg, and
twisted_multilayer_graphene raises TypeError when g is given together with leftover kwargs. Checked in
verify2/fix: the shift now gives the same 1.8e-3 as the geometry route. The new TypeError was not exercised by
a run. A grep of src, examples and tests found no call that passes g together with an extra geometry keyword.

### topology-rest-3. With mode='Green' the Chern number and the Berry curvature of an operator sector are the ones of all the occupied states, without a message

`topologytk/topologicalsector.py:14-16` (found also as new-green-4, and in part as orbital-magnetism-2)

Now: 1.0e-16 for sector +1 and also for sector -1, in the two Chern routines, and an average curvature over 2
pi of 1e-17 in the third. This is the total Chern number of the Kane-Mele model.

Right: +1.0 for spin up and -1.0 for spin down, from the default Wilson mode of the same routines (the
curvature map integrates to +1.04 and -1.04 at nk=12). Each spin of the Kane-Mele model is a Haldane model
with C=+1 or -1.

Who meets it: Rare: mode= is passed on through **kwargs to mesh_chern and get_berry_curvature, where it is
documented, but the default mode is right. h.get_spin_chern() and h.get_mirror_chern() do not take mode= and
are not affected. By reading, the sector states are kept in H.os_gen and the Green route never reads it.

Repair: In topology.mesh_chern and get_berry_curvature_master raise ValueError when h.os_gen is set and mode
is 'Green' or an operator= is given (the operator switches to Green), with a message that a sector needs
mode='Wilson'. Checked in my copy: the Green calls raise, the Wilson numbers do not change, and
test_split_chern_corner_mesh and test_spin_mirror_chern pass. The other siblings that take mode= were not
checked.

The finding new-green-4 shows that the reach is wider: any Hamiltonian with its own `h.os_gen` loses it in the
Green mode. So the refusal belongs in all five routines that build this curvature,
`get_berry_curvature_path`, `precise_chern`, `mesh_chern`, `chern_qtci` and `get_berry_curvature_master`.

### orbital-magnetism-2. The curvature of an operator sector drops window= in the default mode

`topologytk/occstates.py`, `occ_states_generator`

Now: `get_berry_curvature_operator_sector(sector=1, nk=4, window=(5.,6.))` of the Kane-Mele model returns
-0.258, 0, 19.377 at the first three points, the values without a window. There is no state between 5 and 6.

Right: 0 at every point, from one spin block written as a spinless Haldane model with the same window.

Who meets it: a sector together with `window=`, in the default Wilson mode. By reading, `max_waves` is dropped by
the same line.

Repair: `occ_states_generator` returns `h.os_gen` and forgets its keywords. Raise a ValueError there when
`h.os_gen` is set and `window`, `max_waves` or `nocc` is given. Tried in a copy: the window call raises, and the
calls without a window do not change.

### transport-3. HT.landauer() ignores extra_delta_central, which didv, get_dos and get_ldos read

`transporttk/landauer.py:64 and 75-76`

Now: HT.landauer(energy=0.5)=0.937498, the value without the extra broadening. With one central cell it is
0.789473.

Right: Tr[Gamma_R G Gamma_L G^dagger] with 0.1i on the central cells, written by hand with the analytic
selfenergy of the chain, is 0.7411 for two cells and 0.7285 for one.

Who meets it: Rare: only with the attribute extra_delta_central. The same omission in
smatrix.get_central_gmatrix was repaired in bug_audit_9.md, finding 18, and landauer was not part of it.

Repair: transporttk/landauer.py: use delta+HT.extra_delta_central in gc of the dense branch and in the call of
effective_tridiagonal_hamiltonian of the block-diagonal branch, and keep delta in the selfenergies of the
leads. Checked in verify6/fix: 0.728537 and 0.741146.

### transport-7. HT.eigenvalues(effective=True) ignores set_coupling

`heterostructures.py:572-600`

Now: The lowest eigenvalue is -0.0291-0.7429i for both c=1 and c=0.01.

Right: Eigenvalues of the 4x4 matrix with the exact surface selfenergy -i c at E=0: -0.0291-0.7429i for c=1
and -0.1180-0.0072i for c=0.01. The level width, twice the imaginary part, has to go to zero with the
coupling.

Who meets it: Rare: the effective option of eigenvalues after set_coupling. The effective matrix is also kept
in HT.heff, so by reading the code a later set_coupling would not refresh it either.

Repair: heterostructures.py, effective_central_hamiltonian:
selfl=HT.get_selfenergy(energy,lead=0,delta=delta,pristine=False), and the same with lead=1 for selfr. In
eigenvalues call effective_central_hamiltonian always, not only when HT.heff is None. Checked in verify6/fix:
c=1 is unchanged and c=0.01 gives -0.11803-0.00724i and -1.11803-0.00276i. get_surface_selfenergies has the
same omission only with pristine=False, and its one caller in the package uses pristine=True.

### bse-4. n= above 4 is silently cut to 4 excitons with solver='iterative' in get_exciton_energies, get_exciton_states and get_exciton_binding_energies

`bse.py:75-96`

Now: n=8 returns 4 energies (1.55757, 2.01795, 2.02259, 2.15143), 4 binding energies and 4 amplitudes, with no
message.

Right: 8 energies. solver='dense' with n=8 gives 1.55757, 2.01795, 2.02259, 2.15143, 2.18586, 2.38587,
2.45373, 2.67961, and get_exciton_bands(n=8,solver='iterative') at Q=0 gives the same 8, since bands.py passes
neig=n for exactly this reason.

Who meets it: solver='iterative' with n larger than the default neig=4 and no neig given. The returned
energies are right, the rest is missing.

Repair: In bse.py, in exciton_energies, exciton_states and exciton_binding_energies, before the solve: if n is
not None, kwargs.get('neig') is None and check_solver(kwargs.get('solver','dense'))=='iterative', set
kwargs['neig']=n. Checked in the patched copy (verify7/repair.diff): n=8 gives the 8 dense energies, 8 binding
energies and amplitudes (8,24). With only 6 pairs (nk=6) it returns 6 without error, and n=2 with neig=6 still
returns 2.

### kpm-1. h.get_dos(mode="KPM") and h.get_kdos_bands(mode="KPM") accept and drop any unknown keyword without a message

`dos.py:328 and dos.py:343`

Now: At a fixed seed the arrays with foo=3, ntry=300 (misspelled ntries), integration='triangle', T=0.1 and
info=True are bit-identical to the ones without the keyword, for get_dos and for get_kdos_bands.
mode='adaptive' of get_dos also accepts foo=3 (shown accepted only, t2.log).

Right: mode='ED' and mode='Green' raise TypeError for foo=3 on the same Hamiltonian, and so does
get_kdos_bands(mode='ED'). future_development/bug_audit_15.md:64 lists 'an unknown keyword of h.get_dos()'
among the calls that raise now, so the KPM and adaptive modes were missed. dos_kpm already refuses npol= by
hand for this reason.

Who meets it: Default options of the public methods in mode='KPM': any misspelled or misplaced keyword. The
number returned is a valid DOS, but not with the option that was asked for.

Repair: In kpmtk/kpmnumba.py, in kpm_moments_batch and kpm_moments_A_batch, after gpu.check_removed_arguments:
raise TypeError for every leftover keyword that is not gpu_batch_size. In dostk/adaptivedos.generate_function,
in the branch without operator: raise TypeError when kwargs is not empty (with an operator get_bands gets
them). Checked in verify8/fix: the misspelled keywords raise in get_dos (KPM, adaptive) and get_kdos_bands
(KPM), ntries= and kpm_prec= still work, and the KPM, DOS, unfolding and LDOS test files that I ran pass.
info= then raises too; moving the renamed_keywords decorator from default_kpm_nk to dos_kpm gives it the
message that names verbose=.

### kpm-5. h.get_total_energy(random=True) is an argument of the signature that is never read

`spectrum.py:278`

Now: random=True gives -3.3855112346556933, bit-identical to the uniform mesh, with no message.

Right: The random k-points are mode='random', which gives -2.3099 with its nk=6 random points. In h.get_dos
and h.get_ldos the same keyword random=True does select random k-points.

Who meets it: Low: an argument not described in the docstring or in the guide, but accepted by the public
method. No caller in the repository passes it.

Repair: Remove random=False from the signature of spectrum.total_energy. Checked in verify8/fix: random=True
raises TypeError (unexpected keyword argument 'random'), and mode='random' is not touched by the change.

### superconductivity-3. h.add_pairing(mode=function, d=...) drops the d-vector without a message

`sctk/pairing.py:154-168`

Now: No error. The result has an average d-vector [0,0,0] and the s-wave 0.2 of the function alone, so
d=[1,0,0] has no effect.

Right: A TypeError, as for any other keyword. The message of the code itself says that a callable mode takes
only delta and rcut, and that the function sets the symmetry. d escapes the check because it is a named
argument and not in kwargs.

Who meets it: Rare: a pairing given as a function together with d. Low severity.

Repair: In sctk/pairing.py, pairing_generator: default d=None; in the callable branch, before the test on
kwargs, add if d is not None: kwargs = dict(kwargs,d=d), so the existing TypeError names it; in the registered
branch, before the builder is called, if d is None: d = [0.,0.,1.]. Checked in the patched copy: TypeError for
the callable with d, and test_pairing_keywords, test_pairing_modes, test_callable_pairing_antisymmetry,
test_periodic_pairing and test_pairing_cells pass. The line d=[0.,0.,1.] of h.add_pairing() in
documentation/guide/reference-hamiltonian.md should say that d is only for a registered mode.

### embedding-ldos-10. aahf1d drops n0= and normalize= without a message

`potentials.py:70`

Now: 0.55687 with and without n0=2, normalize=True. The two names are not read anywhere in the body.

Right: An origin n0 has to move the potential: a shift by two sites gives 1.35653 (the value at x=5). In
fibonacci and thue_morse of the same file n0 is the offset of the sequence. What normalize should do is not
documented.

Who meets it: Only when n0= or normalize= is passed. The shipped example 0d/aahf passes neither.

Repair: Remove both names, since they have no effect and what they should do is written nowhere: def
aahf1d(beta=1e-7,k=None,b=None,v=1.0). Passing them is then a TypeError. In verify9/repairs_all.diff. If an
origin is wanted, ns = r[0] + n0 gives 1.356527 at x=3 for n0=2, which I also ran, but the phase k= already
does the same.


## Small ones

### tmdc-models-4. The ribbon bilayers ignore the width n, and their two layers are not coupled

`multilayers.py:198-213`

Now: n=2 and n=10 both give 240 sites (armchair, width fixed to 30) and 320 sites (zigzag, fixed to 40). The
interlayer block of H(k) is exactly 0.0, so the result is two independent monolayer ribbons.

Right: The width has to follow n, and a bilayer needs an interlayer hopping: the layers are 2 apart and
get_hamiltonian() has only first neighbors at distance 1. honeycomb_ribbon(stype='AB') of the same file
couples such layers with t=0.1.

Who meets it: Every call of these two functions. No example, test or guide page calls them.

Repair: Remove both functions, since they have no callers (by reading, not run in the copy). Otherwise use n
and an interlayer hopping.

### tmdc-models-5. honeycomb_ribbon with a stype other than 'AB' or 'ABC' returns a monolayer without a message

`multilayers.py:21-24`

Now: stype='AA' and stype='ABA' give 12x12 matrices, a single layer, and t is ignored.

Right: 'AB' gives 24x24 and 'ABC' 36x36. An unknown rtype already raises ValueError in the same function.

Who meets it: A rare option of a legacy function; 'AA' and 'ABA' are natural stackings to ask for.

Repair: Add an else that raises ValueError naming 'AB' and 'ABC'. Put in verify2/fix, where 'AB' and 'ABC'
still run; the new raise itself was not exercised.

### tmdc-models-6. bilayer_aa cannot run for any input

`multilayers.py:31-86`

Now: TypeError: 'float' object cannot be interpreted as an integer, from norb = norb/2 followed by
range(norb).

Right: The spinful 1d case is the only one the function says it implements. The spinless one raises
NotImplementedError, with a message that speaks about the dimensionality (read only).

Who meets it: Every call, but it has no callers in the package, examples or tests, so this is dead code.

Repair: Remove the function, it is dead code (by reading, not run in the copy).

### tmdc-models-7. H2HFH on a lattice with several orbitals at one position couples every orbital with every localized site of that position

`specialhamiltoniantk/heavyfermion.py`

Now: The 3x3 block is 0.2 in all nine entries, a matrix of rank one, so two combinations of the three
localized sites stay unhybridized.

Right: The docstring says one localized site on top of every site, 'coupled to it' with JK, and add_kondo
'between the two sites of every pair'. This is 0.2 times the 3x3 identity.

Who meets it: Rare and weak: only geometries with coincident sites, which in this area is the three-band TMDC.

Repair: In add_kondo keep the coupling only between the n-th site at one position and the n-th localized site
on top of it (a mask on ht.intra from the rank among coincident sites). Checked in verify2/fix: 0 levels stay
at zero, and tests/kondolattice/test_hybridized_layer.py passes. For lattices without coincident sites the
mask is one everywhere.

### graphene-strain-6. relax() returns a structure that is not converged with no notice unless verbose=True

`graphenetk/relax.py:298`

Now: maxiter=5: 861.2066 meV and max|u|=0.004139, returned with no message.

Right: 860.9607 meV and max|u|=0.004307 (converged after 55 iterations). res.success is only read inside the
verbose print.

Who meets it: Rare. The default maxiter=500 is enough at 5.1 degrees (55 iterations), 2.6 degrees (110) and
1.47 degrees (218). Whether it is reached at smaller angles was not measured.

Repair: After minimize: if not res.success, warnings.warn with res.message. Checked in verify2/fix: the
warning appears for maxiter=3, and tests/moire/test_graphene_relax.py passes.

### graphene-strain-7. Relaxing an already relaxed geometry takes it as the rigid one, and the displacement doubles silently

`graphenetk/relax.py:267`

Now: m0=12: the second call gives max|u|=0.03271 and an energy of 3201.95 meV, almost the 3205.12 meV of the
rigid bilayer.

Right: The minimum is a fixed point: max|u|=0.01643 and 3091.31 meV, the values after one call. The elastic
energy is measured from the bonds of the input, which are already strained in the second call.

Who meets it: Low. Only g.relax().relax(), for example to continue a run that stopped at maxiter. The
docstring of build_topology asks for the rigid geometry, but relax() does not say it, and the bond-length
check (a median within 1e-3) lets the relaxed one pass.

Repair: Refuse an input whose bonds are not all 1: replace the median test by np.max(np.abs(d_nn-1.))>1e-5,
with d_nn from d0_intra as in graphene-strain-4, and say in the message that a relaxed geometry is not a valid
input. The largest deviation is below 2e-14 for the rigid bilayers and at least 1e-4 for the relaxed ones
(m0=1). Checked in verify2/fix: the second call is refused for m0=1, 2, 4, 8 and
tests/moire/test_graphene_relax.py passes (8 tests). The tolerance could refuse positions read from a file
with few decimals.

### graphene-strain-8. image2island gives the island upside down

`sculpt.py:353`

Now: The mean position of the sites is (-5,-5): a block at the top left of the image ends at the bottom left.

Right: (-5,+5), since the rows of an image go down and y goes up. The island is the mirror image, so the
handedness of a shape is reversed.

Who meets it: Low. Every image without an up-down symmetry. The routine has no docstring, so it can be a
convention that is not written down.

Repair: sculpt.py: yi = (ny-1)*(1.-y). Checked in verify2/fix: 57 sites at y>5 and 12 at y<-5, and
tests/geometry/test_pseudocurrent_image_island.py passes. The alternative is to write the orientation in a
docstring.

### graphene-strain-9. g.rotate(0) returns the same object and not a copy

`sculpt.py:139`

Now: True, [5. 5.]: moving the rotated geometry moves the original one too.

Right: False, [0. 0.], as for any other angle. The docstring of Geometry.rotate says that it leaves the
geometry as it is.

Who meets it: Low. A sweep over angles that includes 0 and then changes the result in place (shift, center).

Repair: return g.copy() in the early return of sculpt.rotate. Checked in verify2/fix: False for both angles,
and the test files that I ran on the copy show no failure from it.

### constraints-scf-4. Alloy: the neighbor shells are split by floating-point noise, so the second-neighbor energy is put on the first neighbors

`energeticstk/alloytk.py:78-94 and 209-218`

Now: Energy per site 303 on the honeycomb lattice for n=2, 3 and 4. The list of squared distances is
d2=[0,1,1,1,1,3,...], where the entries 1 differ by 1e-16, so the shells 1 and 2 are both the first neighbors.

Right: 3 first neighbors x 1 + 6 second neighbors x 100 = 603, by counting neighbors. The square lattice,
whose distances are exact, gives the right 4 + 4x100 = 404. The triangular (606) and kagome (404) lattices
agree with the count only because there the first and second shells have the same number of sites; their d2
lists have the same duplicates.

Who meets it: Low. The Alloy class with interactions beyond first neighbors given as a dictionary or an array,
on any lattice with irrational coordinates. Nothing in src, examples or tests imports the module: bug_audit_2
item 35 recorded another defect of it, and bug_audit_12 noted that it is unreferenced.

Repair: In setup_distances merge the distances closer than 1e-4: ds = np.sort(ds); ds =
ds[np.append(True,np.diff(ds)>1e-4)] in place of np.unique(ds). Checked in verify4/fix: 603, 404 and 606. The
other option is to delete the module, since it has no caller.

### constraints-scf-5. Mean field with solver='anderson' and constraints=['no_charge'] ends in a raw scipy OverflowError

`scftk/densitydensity.py:966-976`

Now: OverflowError: (34, 'Numerical result out of range'), raised inside the line search of scipy.optimize
(_nonlin.py, phi). It names neither the solver nor the loop.

Right: The same problem has a solution that the other solvers find: total energy -3.378350437 (plain),
-3.378350403 (broyden_mixing), -3.378350680 (broyden1), -3.378350438 (krylov) and -3.378350245 (linear). An
iteration that diverges should give MeanFieldConvergenceError, as run_scipy already does for NoConvergence.

Who meets it: Low. Only solver='anderson' in this one combination. Without the constraint the same solver
converges to -0.896040259, the energy of the plain loop. I did not look for the reason of the divergence,
which is that of the scipy solver and not a wrong mean field.

Repair: In run_scipy catch OverflowError as well and return the last finite iterate, which fsol stores in a
small dictionary that starts at x0. Checked in verify4/fix: the call then raises MeanFieldConvergenceError.
The message says 'an unrecorded number of iterations' and an error of 1.2e154, which is correct but not
pretty.

### transport-8. HT.get_dos(ic=None) adds the two lead cells to the DOS of the central region

`transporttk/fullgreen.py:35-36 with dos.py:73-79`

Now: 0.95955.

Right: 0.66826, the sum of get_dos(ic=0..3), equal to get_dos(ic=range(4)) and to the sum of
HT.get_ldos(energy=0.3).

Who meets it: Low: ic=None is described only in the comments of the code as all the cells, and it is not in
the guide. The default ic=0 is right.

Repair: transporttk/fullgreen.py: return diagonal_blocks(gmatrix)[1:-1] for ic=None. Checked in verify6/fix:
0.66826.

### kpm-2. kpm.ldos(m,i,x=energies) interpolates a grid of ne points that does not resolve the peaks, instead of evaluating the series at the energies

`kpmtk/ldos.py:19-23`

Now: Dimer, scale=10, at E=0.995, 1, 1.005: npol=1000, ne=500 gives 6.72, 7.66, 8.59. With the default
npol=ne=5000: 22.1, 63.9, 21.6. For the 6-level matrix with the defaults the value at a level is 0.82 to 0.95
of the right one, and 0.46 to 0.98 at npol=1000, ne=500.

Right: The same Jackson series evaluated at those energies, from the analytic moments of the dimer
mu_n=[T_n(0.1)+T_n(-0.1)]/2 contracted with kpmtk.ldosmap.kpm_ldos_basis: 12.36, 12.97, 12.36 and 17.4, 64.8,
17.4.

Who meets it: Only a direct call kpm.ldos(...,x=). There is no such call with x= in src, examples or the
guide. It is the same defect that bug_audit_12 #54 repaired in ldos.dos_site_kpm (f38dd70e); this routine kept
the interpolation.

Repair: In kpmtk/ldos.get_ldos, after check_scale: if x is not None, return x and
generate_profile(mus,np.asarray(x,dtype=float).reshape(-1)/scale,kernel=kernel)/scale in the shape of x, and
drop the interp1d branch. Checked in verify8/fix: the values are the ones of the series for both (npol,ne),
and the call without x keeps its grid.

### superconductivity-4. The labels 'dx SC', 'dy SC' and 'dz SC' compare |d|^2 with tol, so they disappear for a small gap while the triplet label stays

`superconductivity.py:525-527`

Now: Hopping 0.1 and delta=0.02: identify_symmetry_breaking gives ['up-down pairing','Spin-triplet
superconductivity'], with no 'dz SC'.

Right: The same Hamiltonian multiplied by 10 (hopping 1, delta=0.2) gives ['dz SC','up-down
pairing','Spin-triplet superconductivity']. The other labels compare a pairing with tol, and this one compares
its square, so for tol=1e-3 the d-vector is missed below a gap of roughly 0.02.

Who meets it: scf.identify_symmetry_breaking() with the default tol=1e-3 and a small triplet gap. Only a label
is wrong, low severity.

Repair: In superconductivity.py, identify_superconductivity: dv = np.sqrt(h.get_average_dvector()); and for
the other label q2 = np.sum(h.get_average_dvector(non_unitarity=True)) followed by if q2**0.25>tol. Checked in
the patched copy: all the labels are the same for the factors 1, .1 and .05.

### embedding-ldos-4. commensurate_vortex_harmonic accepts a rectangular cell with |a1| != |a2| as a square lattice and returns a texture without the period of the cell

`potentials.py:320-329`

Now: f(r)=[1.498,-0.710,0] and f(r+a2)=[-1.164,-0.710,0], for a1=(10.39,0) and a2=(0,18).

Right: f(r)=f(r+a2), as it holds for the square and the triangular supercells in the same script. By reading,
the test normalizes a1.a2 by |a1| twice, so |a2| is never checked, and an oblique cell with a1.a2=0.5|a1|^2
would also pass as triangular (not run).

Who meets it: Rare: a non square orthogonal cell. The docstring only says that it may work only for triangular
and square lattices, and other angles are refused. bug_audit_12.md:2278 notes the same |a1| pattern in
commensurate_potential, which is since rewritten, and not here.

Repair: In potentials.py, commensurate_vortex_harmonic: (n1,n2) =
(np.sqrt(g.a1.dot(g.a1)),np.sqrt(g.a2.dot(g.a2))); a12 = g.a2.dot(g.a1)/(n1*n2); if abs(n1-n2)>1e-6*n1: a12 =
np.nan, so that the existing NotImplementedError is raised. Checked in the patched copy: 4x5 raises it, the
square and the triangular 6x6 keep their texture.

### wannier-symmetry-6. The orbital names and indexes read from wannier.win do not match the rows of the Hamiltonian

`wannier.py:108`

Now: get_all_orbitals gives [Se0 px, Se1 px, Se0 py, Se1 py, Se0 pz, Se1 pz, Nb0 dz2], so the third row is
called Se0 py. get_indexes gives the index 0 for every orbital of every atom.

Right: The third row is Nb dz2 and Se0 py is the fourth. get_index_orbital gives 1, 2, 3, 4 for Se1 px, Se2
px, Nb1 dz2, Se1 py, and the sites of read_geometry have the same order. For get_indexes the index of each
orbital is that of get_index_orbital minus 1.

Who meets it: get_all_orbitals: only when the projection lines of one species are not next to each other; it
sets h.orbitals in read_multicell_hamiltonian(skip_win=False) and the names in save. get_indexes: always
wrong, but I found no caller in the repository.

Repair: In both functions loop over the projection lines first and over the atoms of that species second, with
one running index, as get_index_orbital does. Not run.

### wannier-symmetry-8. The check that an operation is a symmetry of the Hamiltonian has an absolute tolerance in energy, so in small units broken symmetries are accepted and symmetries="auto" averages over them

The same absolute tolerance as in topology-rest-2, with another consequence, so it is counted there. One repair
has to serve both: relative to the scale of H, with an allowance for the error of a mean-field loop.

`symmetrytk/pointgroup.py:344`

Now: find_point_group(g,h=h) gives 7 operations and a group of 8, and the bands of the Wannier Hamiltonian are
off by 0.263 in units of t. A warning of the interpolation error is given in this case.

Right: 3 operations and a group of 4 at t=1, since the imbalance breaks the exchange of the two sublattices,
and a band error of 3e-15.

Who meets it: Rare: the terms that break the symmetry have to be below 1e-6 in the unit used. In topology the
Chern number modulo n and the parity Z2 raised by their own checks in the cases I ran, so no wrong invariant
was found. The printed output of symmetry.commuting_matrices has the same problem with its 1e-5: 3 generators
for 1e-3*diag(1,2,4), and 0 for diag(1,2,4).

Repair: In compile_symmetry compare with op_tol times the scale of H(k), after its mean onsite energy
(trace/n) is removed, so that the test does not depend on the zero of energy, with a floor at the rounding of
max|H(k)|. Not run.

### geometry-hoppings-8. The names of the atoms are not carried by a matrix supercell nor by the removal of a site, so write_vasp writes every atom as carbon

`supercell.py:43-170`

Now: write_vasp writes one species, 'C 6', with no message. After get_supercell(2).remove(0) it writes 'C 7'.
write_xyz raises that the names and the positions do not match.

Right: Three B and three N. The diagonal get_supercell(2) carries the names and writes 'B N' with 4 and 4.

Who meets it: Minor. Only a geometry with names set by the user (as examples/2d/twisted_hBN_structure sets
atoms_names) or by the Wannier reader, followed by a matrix supercell or a removed site. It changes the
written file and no calculation.

Repair: When atoms_have_names is True, set go.atoms_names to the names of g at supercell_primal_index in
non_orthogonal_supercell (fill mode), and at the kept sites in sculpt.remove and remove_sites. In write_vasp
raise when names were given and their number is not the number of sites. Not run.


## Refuted by the second reader

- graphene-strain-10, xcut and ycut do not reach the width of the Gaussians with smooth_nxny=True. The
behavior is as described, but I find no wrong number in it. In a.py, sites at x=y=0, +-4, +-9 with xcut=5 and
xcut=8 keep the same three sites on the same grid and give the same map (sum 1.4936 in both). That is
consistent: without xcut in compute_interpolation the grid and the width both come from the extent of the kept
sites, so the width follows the grid spacing, which is what smooth_nxny is for. With the proposed change two
identical sets of sites on an identical grid would give different maps because of the value of xcut. The width
is only a drawing parameter, smooth_nxny is in no docstring, guide page, test or example, so there is no
stated right value. The branch nx/xcut of compute_interpolation is just never reached from
atomic_interpolation, its only caller in the package.

- embedding-ldos-11, Embedding(h,selfenergy=) with a periodic h drops the hopping between cells without a
message. The number is reproduced, but it is the intended reading of h. With selfenergy= the cell of h is the
finite system, and the shipped examples embedding/boundary_embedding (a 20x20 triangular supercell) and
embedding/boundary_embedding_chain (a chain supercell of 10) both pass a periodic h on purpose and draw the
island with its lossy edge. I compared with a matrix written by hand, the open chain with -1j on its two end
sites (verify9/c4.py): for 6 and 10 sites the periodic h gives exactly the hand-made LDOS, difference 0.0, and
so does the same geometry after set_finite(). So the selfenergy is not lost in general. In the reported case
the cell has one site and no neighbor inside the cell, so it has no edge site, and a finite system of one site
gives the same. The docstring says that h is the finite system. The proposed ValueError would break the two
shipped examples, which tests/examples/examples_status.tsv lists as run.

## What was not covered

In the words of the readers of each area.

- `new-green`: The separate numpy contour for Nambu and for sparse H (a1.py was cut by the time limit before
it, so these two rest on the supercell comparison only). precise_chern was read and not run, the claim for it
in new-green-1 follows from the shared berry_green_kfunction. max_waves in the Green mode was only read. The
effect of new-green-1 on moire or Kekule cells, and the energy-weighted or Nambu valley operators there. The
interpolation of chern_qtci above nk=64 and with very sharp peaks (gap below 0.02), and non-default maxbonddim
or ncoarse. The GPU branch of peigh_bloch. More than one parallel core.
- `new-fermi`: - nk=512 and larger for the qtci backend, and cells of more than 4 orbitals with it. -
mode='det', 'lowest' and 'full' together with backend='qtci', and user values of maxbonddim and tolerance. -
The last cases of the scan b.py (square with nk different per direction at delta=0.02, and the triangular
lattice): I did not read an output for them. - get_qpi modes 'pm' and 'response' were only read, since audit
15 covers them. swarmfs.py was only read: from the code, its loop looks endless for a single spinless band,
and the records already call it a prototype whose loop can fail to end. -
get_multi_fermi_surface(nsuper=(1,2)) raises a bare TypeError, while get_fermi_surface accepts a pair. I left
it out of the findings because no documentation promises a pair there. - GPU paths and the dependence on the
number of threads.
- `tmdc-models`: Not run: the xwave models, flux2d, triangular_pi_flux, decorated_triangular, doped_MoS2, the
filling of H2HFH and its supercells (audit 16 covers H2HFH), and the effect of finding 1 on the
second-harmonic response, where the wrong positions could matter also with interlayer='dz2'.
build_honeycomb_bilayer assumes that no new intercell hoppings appear in 2d; I tested one supercell only, so a
cell cut differently could lose interlayer bonds. The docstring of three_band_tmdc_multilayer describes 2Ha as
metal above the hollow site, while from memory 2Ha has the metal atoms on top of each other; I did not check
this against a reference. highorderTI.py, TI.py, topologicalheavyfermion.py and altermagnets.py were not read.
- `graphene-strain`: Read but not run: GrapheneHamiltonian, the amorphous Chern Hamiltonian (its hopping is
Hermitian by reading), the elastic energy against an affine strain, and the GSFE and elastic coefficients
against Table 1 of arXiv:1805.06972 (the paper was not opened). Also not run: periodic=True and npristine of
image2island, islands built with geo= from skewed cells, indexes_line, set_xy_plane, add_strain on a Nambu
Hamiltonian with pairing, layer_pairs= in the relaxation, and twist angles below 1.47 degrees. The effect of
the old b1,b2 after g.add_strain on a k-path was not measured.
- `classical-spins`: - The absolute floors max(1.,...) in lsw.py (check_positive, stationary state,
reciprocity) were read only. They depend on the unit of energy, and check_positive raises an error, so I did
not count them. - get_structure_factor was read and not run. - The parallel branch of
optimize_energy_multistart (set_cores above 1), LatticeGas.read on one site, checkpoint_at and patience were
read and not run. - generating_profiles, and the prefactors of 'RKKYTI' against the paper, were not checked. -
The analytic formula for the 120-degree magnons was not compared, since my script reused a variable and
raised; only the rotation invariance of that state was tested. - The GPU path was not run.
- `composite-spinon`: - compositefermion: spinful and sparse Hamiltonians, and nflux other than 2. - spinon:
the anisotropic J1x, J1y, J1z, a V or U added to the exchange, magnon bands, and GPU routes. - spinonspectrum:
no new brute-force many-body check, since the tests already have one for both orders. The case where the
default grid step is much larger than T was only read. - rotorspectrum: hubbard_widths in 2D and 3D beyond one
run on the square lattice, and moments with different U in one cell. - spinonchi: the exceptional-point
average and the instability check of U were only read. - compositespectrum: the form_factor branch was only
read, and the bond comparison with J(rc,rm) converged to a state where only the onsite field is finite, so the
Bloch phases of several finite bonds were not tested here (the test suite has such a case). - The Kondo
lattice loop went to V=0 from its default seed at J=3 on the primitive chain, while mf=(1.0,0) gives V=1.338.
This belongs to scftk/kondolattice.py, outside my area, and I did not look into it.
- `kondo-anderson`: I did not run the magnon Chern number, the cotunneling, the composite spectral function
and the rotor spectral function, and I did not read their files. The widths gamma_c and gamma_f and curie=True
of the Anderson susceptibility were read and not run. 3D lattices were not run. The placement of free moments
at very low T was read only, since earlier sweeps measured it. Running the Kondo loop a second time on a
converged h2 adds a new hybridization on top of the one already there (energy -2.3606 against -0.8245). I do
not report it as a bug, since an ordinary mean field run on a converged Hamiltonian also gives another energy,
but the Anderson class refuses it and the Kondo class does not. For finding 4 I did not test which of the two
repairs is closer to the isothermal response at finite delta. For finding 3 the other callers of get_supercell
in the list were read and not run.
- `constraints-scf`: phasediagram.py was only read, since bug_audit_15 repaired its interpolation.
fieldacceleration.py was only read; the Kondo and Anderson loops that use it were not run. The restart branch
of the Broyden solver was not triggered on purpose. Constraints were not compared on the KPM, jax, triangle,
qtci and ultracell engines. With Nambu, no_offplane_magnetism was not run, nor were the two cases no_charge
and no_magnetism with V1 and J1. set_filling was not run with mode='KPM', with Nambu or for a non-Hermitian
Hamiltonian, which bug audits 13 and 14 cover. The Monte Carlo minimization of alloytk was read and not run.
All runs were small systems with nk of at most 12.
- `topology-rest`: Not run: the 3D invariants (z4_indicator, the 3D parity Z2), the operator= branch of the
KPM marker, the atomic gauge of the nested Wilson loop, multipole numbers with a chiral operator given by hand
or with spin, a BdG state with a nonzero spin Bott index, and corner charges of C4 models (the C4 center I
tried on square_2OTI is not a symmetry of the matrix, so it raised). Seen and not written as findings:
get_chern_operator_sector with the operator given by its name ('sz') fails with TypeError 'str' object is not
callable, while the sign sector takes names. The dense marker of topology.real_space_chern changes from 0.9927
to 0.9916 at a hopping of 1e-6, since the projector has a fixed smearing of 1e-7
(densitymatrix.occupied_projector); this is outside the area and only matters at tiny units. I did not check
whether other readers of frac_r (Wannierization, the canonical gauge of topologytk/green.py) give wrong
numbers after set_origin or center.
- `orbital-magnetism`: thermalhall.py was read and not run. The 3D cases of the anomalous Hall conductivity
and of the quantum geometric tensor, the Nambu case of the quantum geometric tensor, projected_ginv and the
self-energy route of greenwinding.py were not run. For finding 1, the qtci route of
get_chern(operator="valley"), the operator curvature map and h.get_operator("valleyberry") use the same
lattice-gauge derivatives by reading, and were not run. The proposed fixes were not tested. The stochastic
trace of the magnetization was not run, only the exact one.
- `transport`: Not run: the Floquet-Keldysh branch of didv and kappa (two superconducting leads), the jax path
of kappa, finite-temperature kappa, dyson.py and greentk/supercell.py (read only), slicing with unequal
central supercells, junctions between leads of different cell size, principal layers with long-range leads, 2D
get_ldos positions, get_kdos and kdidv of 2D junctions, the model selfenergy (use_minimal_selfenergy),
current.weighted_current in 2D and in the Nambu basis, and the last 136 lines of greentk/rg.py (the batched
decimation). For transport-6 the 3D case and dos.bulkandsurface follow from the shared routine by reading.
bulkandsurface was run, but on random k-points, so its numbers were not compared. The effect of transport-5 at
t of order 1 and very small delta was checked only on the square lattice down to delta=1e-3.
- `keldysh`: current_jax.py was read and not run, so its share of keldysh-1 is by reading; the same holds for
the central-region (dense) path and for d-wave leads. The AAA fit was checked only by one sweep of two
voltages. The finite-temperature Keldysh dI/dV between two superconductors, the finite-temperature kappa
between two superconductors and kappa_jax have no independent check from me in this pass.
keldyshtk/boundary.py and qtcitk were not read. The Keldysh path does not read extra_delta_central by reading
(the scattering matrix does); I did not run it and do not report it as a finding. The repair of keldysh-1 was
tested only as a hand-written dense solve outside the package, not as a patch.
- `optics`: - integration="triangle" and "qtci" of the SHG were not run: the numba compilation of shgsimplex
did not finish in 80 s, so I only read its first 330 lines. - integration="qtci" of the optical conductivity
was not run. The triangle optical integration had no rotation or cell check in 1D and 2D, only in 3D. - The
GPU paths were not run, and the KPM conductivity was only read in part, not run. - The sparse band window
above limits.densedimension was run only by lowering that limit, on one 16-band metal. There a window wider
than the spectrum raises a clear error. With ewindow=3 or nv=5, nc=3 it differs from the dense window, which
the docstring announces for metals, and I did not analyse the size of the difference. - The excitonic response
of a converged mean field with an exchange channel, with a screened interaction, or with nv, nc below the full
set was not tested. - Third-order components other than xxxx were not checked for invariance at finite
frequency.
- `bse`: solver='qtt', qtt.py and oracle.py (not read or run), the GPU kernels (screeningjax.py only read,
chebyshevjax.py not read), realspace.py and chebyshev.py (not read), and the magnons of a metal. The exciton
density of states projected with an operator was not really tested, since the sz projection I compared
vanishes by symmetry. The exciton Chern number was only run on a degenerate band, which it refuses. The
thermal Hall of an antiferromagnet and a sheared cell were not run. The symmetrization proposed for bse-1 and
bse-3 was not implemented, only its result was checked by passing the symmetric V=.
- `chi`: - simplexchi.py: only the header and the list of functions were read, nothing was run on
integration="triangle". - The device files chijax.py, pairchijax.py and rpadressjax.py were not opened. No GPU
or jax path was run. - gridchi.py was read only in its first part. - Not run: plasmon_bands, get_qdos_iets,
get_iets_ldos, the Mermin broadening, qpi, epsilon, pmchi, kernelchern beyond its refusal of J1, and the Chern
number of spin_response_chern. - rkky_atom and rkky_atom_v1 were read and not run. - rkky_map(mode="pm") was
not run. That it has the defect of chi-2 follows from reading, since it calls explicit_rkky. - KPM against the
grid was not converged in delta or in the number of polynomials. - The advisor was rate-limited, so nobody
else has read these findings.
- `kpm`: I read these but did not run them: doublemomentsjax.py and its CPU reference in
conductivitytk/kpmkubo.py, the single-precision routes, factored_dos with the unfolding operator, kpmchern.py,
the dos1d_sites, dos0d_sites and dos0d_kpm routines, and random_trace_A and full_trace_A (no caller found).
densitymatrix_kpm.py I read only in part, and it was not my area. write_surface_kpm was run in 1D and 2D only
to see that it does not crash; its numbers were not checked. The memory splitting of large blocks (more than
2^23 entries) and the tiles in groups above 512 need systems larger than the limits here. The dependence on
the number of threads was not measured, since every run had two.
- `superconductivity`: h.get_soc() end to end with Wannier90 files; the mean-field side of the pairing
(scftk/superscf.py); the BKT temperature beyond reading it; the conventional and geometric split on a
supercell, which raised its documented error on the one mesh I tried; the written map files (write_swave,
write_non_unitarity, anomalous hopping), only read; non-Hermitian Nambu Hamiltonians.
- `embedding-ldos`: Not run: dostk/simplexdos.py was only read, not tested on its own beyond the triangle
calls above, and its qtci variants not at all; the density matrix and the mean field of an Embedding; 3d
embeddings with the tetrahedra; didv and kappa of an Embedding; the callable and semimetal selfenergies; a
non-Hermitian Hamiltonian in the LDOS routines; the TBRS interpolation; tbgAA, stacking_potential,
array2potential and radial_vector_decay (read only); a KPM LDOS converged to a common line shape. ldos_finite
has no 1/(pi delta) in its Lorentzian weight (read only); it has no caller and was already audited twice, so
it is not reported.
- `wannier-symmetry`: - Findings 1 and 2 were not run for a Nambu Hamiltonian. The same functions are used
there, so they are probably affected too. - sitesym.py and projections.py were only read.
get_wannier_hamiltonian never passes a .dmn file or projections, so no public route reaches them. - kmesh.py,
ws_vectors.py, io_helpers.py and _worker.py were not read in this sweep. - localsymmetry.py was run on two
small models with only_permutation=True. The case only_permutation=False was not run. - Guiding centres and
selective localization through win_keywords were not run. - Meshes with one k-point along a direction were not
run, since the sixteenth sweep covers them. - In read_supercell_hamiltonian, the order of the sites of
get_supercell against the blocks of the matrix was not checked, since the geometry is already wrong in size.
- `geometry-hoppings`: ultracelltk/meanfield.py was not read. The Peierls, unfolding and ultracell routines
were read and not run. chiral_kekule, the in-plane field and the non-uniform field were read only. The lattice
builders were read, without checking the ribbons, hyperhoneycomb or pyrochlore numerically. The jax and KPM
mean-field routes of the shell problem (finding 2) were not run; they take the same shell distances by
reading, and the mean-field energy quoted there comes from the default route on one flake. Relaxed structures
of the package were not run for findings 2 and 3, only files with rounded positions and small random
displacements. In sum_geometries, adding a geometry without sublattice to one that has it was not followed up.
