# Internal consistency of the public keywords and defaults

The bug audits made the errors, the `write=` switch and the copy contract of
`get_*` uniform across the package. This file records what is still not
uniform: the same keyword that gives a different number in different routines,
the same choice that is spelled in different ways, and the spellings that only
cost time. Nothing here was changed. Each item is a decision for the
maintainer, and the last section says where we would start. The default
temperature has been decided since, see its own section.

The survey was made on 13 November 2026, at `9bcf52d`. It has three parts.
An `ast` walk collected every parameter name and default of every function in
`src/pyqula` (12495 parameters). Each public `Hamiltonian` method was then
resolved to the function it delegates to, and only those signatures are quoted
below, since the raw count includes private helpers. About thirty public calls
were run on the gapped honeycomb lattice to read what they return.

## What is already uniform

Every mutator returns None, and modifies the Hamiltonian in place. This was run
for `add_exchange`, `add_onsite`, `add_sublattice_imbalance`, `add_haldane`,
`global_spin_rotation`, `turn_dense`, `setup_nambu_spinor` and `g.shift`.
`get_supercell` returns a new object and never its receiver, as `ccdee4a`
requires. The density of states has the same normalization in its three
modes: on the spinless honeycomb lattice with a sublattice mass 0.2 it
integrates to 1.98, 2.00 and 1.98 states per cell in `"ED"`, `"KPM"` and
`"Green"`. The missing 1% of the first and last is the Lorentzian tail outside
the window from -4 to 4.

## The same keyword gives a different number

- **The default temperature.** `T=None` had five meanings. Decided on 28
  November 2026, see the section on the default temperature below.

- **The default broadening.** `delta=None` gives 5/nk in the DOS
  (`dos.py:210`), 0.001 in the LDOS (`ldos.py:453`), zero in the exact-limit
  routes (`ldos.py:470` and `624`), the energy spacing in `get_kdos_bands`
  (`kdos.py:81`), 1/nk in the magnetic response
  (`chitk/magneticresponse.py:20`) and 6/nk in `get_fermi_surface`
  (`fermisurfacetk/singlefs.py:69`). The explicit defaults run from 1e-5 in
  `get_gf` to 0.1 in the optics and the QPI. Different physics wants different
  broadenings, so what is open is the rule for None rather than one number.
  The resolution of a KPM expansion is set by `delta` in `get_dos`, by `npol` in
  `get_kpm_chern_marker`, and by both in `get_dc_conductivity`.

- **`ewindow` has four meanings.** It is a half width in `get_kdos_bands`
  (default 4.0) and in the KPM DOS, a callable predicate on the energy in
  `get_bands` (`bandstructure.py:159`) and in `operator_berry`, a band window
  given as W or as a pair in `get_optical_conductivity`
  (`conductivity.py:202`), and a pair (emin,emax) in the state writers of
  `states.py`.

- **The channel.** `get_nonlinear_drude_conductivity` defaults to
  `channel="spin"` (`conductivity.py:569`), while its neighbours
  `get_nonlinear_dc_conductivity` and `get_berry_curvature_dipole` default to
  `"charge"`. The spin channel itself is normalized the same way, (up-dn)/2,
  in the nonlinear Drude and dc conductivities, which share
  `nonlineardrude._combine`.

- **The chemical potential.** It is `fermi=` in
  `get_anomalous_hall_conductivity`, `get_dc_conductivity` and
  `get_total_energy`, and `mu=` in `get_nonlinear_drude_conductivity` and in
  the mean field. The optics, the SHG and the nonlinear conductivities take
  neither, and their docstrings ask for `h.shift_fermi()`.

## The same choice has a different call shape

- **Choosing the formalism.** The DOS, the LDOS and the k-resolved DOS use
  `mode=` (`"ED"`, `"KPM"`, `"Green"`, `"adaptive"`, registry at `dos.py:536`).
  The mean field uses `integration=` (`"ed"`, `"kpm"`, `"qtci"`,
  `"triangle"`), and so do the topology and the optics (`"grid"`,
  `"triangle"`, `"qtci"`). The DOS takes both levels, so the same choice is
  `h.get_dos(mode="ED",integration="triangle")` against
  `h.get_mean_field_hamiltonian(integration="triangle")`. `get_fermi_surface`
  takes `mode="eigen"` and `backend="grid"` side by side. The flag
  `use_kpm=True` repeats `mode="KPM"` in `get_dos`, `get_kdos_bands` and
  `get_total_energy`. No routine lowercases these names, so `"KPM"` and
  `"kpm"`, `"ED"` and `"ed"`, and `"Green"` in the topology
  (`topology.py:37`) against `"green"` in the LDOS (`ldos.py:455`) are all
  required spellings. The registries reject a wrong name with the list of the
  accepted ones, so this costs time, not correctness.

- **Return containers.** `get_bands` returns one stacked array of shape
  (2,N), and `get_kdos_bands` one of shape (3,N). `get_dos` returns a tuple
  (e,d), `get_ldos` a tuple (x,y,d), `get_fermi_surface` a tuple (kx,ky,d),
  and `get_berry_curvature` a list of three arrays. The response tensors come
  as an (ne,3,3) array from `get_optical_conductivity` and a (3,3) array from
  `get_drude_weight`, but as a dict keyed by component strings such as
  `"xxx"` from `get_shg_conductivity`. The keyword that selects components is
  `component=` in the optics and `get_dc_conductivity`, `components=` in the
  SHG and the nonlinear routines, and `direction=` in the anomalous Hall
  conductivity.

- **Mutators in the guidance.** The code is uniform, every mutator returns
  None. The project `CLAUDE.md` said the opposite twice; both lines were
  corrected on 28 November 2026.

- **Interactions.** The same anisotropic exchange is `J1x`, `J1y`, `J1z` in
  `get_combined_mean_field_hamiltonian` (`scftk/spinspin.py:393`) and `Jx1`,
  `Jy1`, `Jz1` in `get_exchange_mean_field_hamiltonian`
  (`scftk/spinspin.py:284`). The mean field and `get_densitychi_RPA` take
  `U`, `V1`, `V2`, `V3`, `Vr`, while the BSE, the RPA poles and the magnons
  take a `V=` dictionary W, or read `h.V` from the converged mean field. That
  `h.V` stores W/2, a factor of two that `bsetk/interaction.py` explains at
  length because it is easy to miss.

## Spellings

These only cost time, and could go in one sweep with the old names kept as
deprecated aliases.

- `constrains=`, a public keyword of the mean field, in 76 places.
- `verbose=`, `info=`, `silent=` and `verbosity=` for the same switch, and
  `get_multildos` and `get_qpi` print their progress with none of them set.
- `tol=`, `tolerance=` and `maxerror=` for a tolerance, `maxite=` and
  `maxiter=` for an iteration limit.
- `nsuper=`, `nrep=` and `n=` for a number of cells, `ntries=` and `nrand=`
  for a number of random vectors.
- A single energy is `e=` in `get_density`, `get_fermi_surface` and
  `get_iets_ldos`, and `energy=` in `get_gf` and `get_eigenvectors`. Arrays are
  `energies=`, with `frequencies=` next to it in `get_nonlinear_conductivity`
  and `omega=` in `get_nonlinear_drude_conductivity`.
- `get_multihopping` was defined twice in the `Hamiltonian` class, and the
  second definition won. The first, dead one was removed on 28 November
  2026.
- `get_topological_invariant` returns a Berry phase (`topology.berry_phase`).

## The default temperature, decided

The survey found that `T=None` had five meanings. It was zero in
`get_anomalous_hall_conductivity`, in the simplex density matrix and in
`pair_chi0`. It was `delta` in the optics, the SHG, the photocurrents and the
spin susceptibility, `h.temperature` in the density-matrix routines, and the
nonlinear dc conductivity refused it. The explicit defaults were 0.05 in
`get_drude_weight`, `get_sum_rule_weight`, `get_berry_curvature_dipole` and
`get_nonlinear_dc_conductivity`, 0.01 in `get_nonlinear_drude_conductivity`,
0 in `get_fermi4filling` and 1e-7 in `get_exchange_mean_field_hamiltonian`.
`tetrahedron_susceptibility.md` recorded that `chiAB_q` and `pair_chi0`, two
routes to one response, defaulted to T=delta and to a step.

On 28 November 2026 the maintainer chose the second rule of the list below
(a default per family), and rejected the other two: reading `h.temperature`
in the response routines, and a mandatory T. What was built:

- `src/pyqula/temperaturetk/defaults.py` holds the default of each family,
  with no pyqula import: `kubo_temperature(T,delta)`, `FERMI_SURFACE_T = 0.05`
  with `fermi_surface_temperature(T)`, and `FERMI_SEA_T = 0` with
  `fermi_sea_temperature(T)`. Every routine of a family resolves `T=None`
  through its helper, and the signatures of the Fermi-surface routines,
  wrappers in `conductivity.py` included, are `T=None`, so no literal is
  passed down past the helper.
- The Kubo family (a broadening `delta`), T=None is T=delta: the optical
  conductivity on the grid, the triangles, qtci and KPM, the KPM dc
  conductivity (`mode="bastin"`; in `mode="singleshot"` T=None is T=0, and
  another T averages the formula since 24 December 2026), the SHG, the nonlinear conductivity, the
  injection, rectified and shift currents, `chiAB_q` (the triangle route gets
  T=delta, not its own None to 0), the local spin susceptibility, the KPM
  susceptibility, and the pair-basis route of `spinchi` (which already set
  T=delta).
- One exception in the Kubo family keeps its step: `pair_chi0`, and with it
  `pair_rpa_kernel`, `pair_chi_rpa`, `pair_rpa_poles`, `magnon_bands_pair`,
  `h.get_transverse_spinchi()` and `h.get_magnon_bands(method="pair")`.
  It was moved to T=delta first, and
  `tests/chi/test_pair_basis_rpa.py::test_goldstone_of_a_metal_ordered_by_v1_alone`
  failed. Every caller builds the ladder 1 + K chi0 on a converged mean
  field, and its Goldstone zero is exact only when chi0 has the occupations
  the loop was converged with. On that ferromagnetic V1 chain metal (nk=200,
  `h.temperature` = 1e-7) the smallest eigenvalue of 1 + K chi0 at q=0 and
  w=0 is 4.6e-3, 4.6e-4 and 4.6e-5 at delta = 1e-3, 1e-4 and 1e-5 for a
  bubble at T = 0, 1e-7 or 1e-5, strictly proportional to delta. At T=1e-4
  it is 4.6e-3, 7.2e-4 and 5.6e-4, and at T=1e-3 it is 0.044 at every
  delta. So the residual is set by the mismatch of temperatures, and the
  step is right because the loop runs at almost zero temperature. The price
  is the one `tetrahedron_susceptibility.md` records: a step has f'=0, so
  in a metal at q=0 the pair basis at T=None has no Pauli term from the
  degenerate pairs, while `chiAB_q` at T=None has it. The two agree when the
  same T is given to both.
- The Fermi-surface family (weighted by -df/dE, no `delta`), T=None is 0.05:
  `drude_weight`, `sum_rule_weight` (band and KPM), `berry_curvature_dipole`,
  `nonlinear_dc_conductivity` (it accepts None now, and an explicit T<=0 is
  still refused), `laurent_coefficients`, the nonlinear Drude conductivity,
  its components and orders, `fermi_volume`, and `rkky_generator`.
  `sum_rule_weight` is a Fermi-sea sum, but it is the right-hand side of the
  sum rule that the Drude weight is compared with, so it follows the Drude
  weight. `fermi_volume` is a Fermi-sea sum too, and follows the nonlinear
  Drude conductivity that it normalizes. `rkky_generator` was 0.05 already.
- The Fermi-sea family, T=None is 0: `anomalous_hall_conductivity` and
  `spectrum.get_fermi4filling`. The internal T=0 defaults of
  `dmtk/simplexdm.py` are backends of the mean field, which always passes its
  own T, and were left.
- The density-matrix family reads `h.temperature`, through
  `densitymatrix.default_smearing` and `spectrum._filling_temperature`,
  unchanged.

The numbers a call without T returns changed in these places. The nonlinear
Drude conductivity, `nonlinear_drude_components`, `nonlinear_drude_orders`
and `fermi_volume` went from T=0.01 to 0.05. `kpmkubo.sum_rule_weight` went
from 0 to 0.05. The nonlinear dc conductivity and the Berry curvature dipole
give their 0.05 value for an explicit `T=None` instead of raising. No number
of the Kubo family and of the Fermi-sea family moved: their routines had
these defaults already, and only the place where the default is written
changed.

The tests are `tests/conductivity/test_default_temperature.py` and
`tests/chi/test_default_temperature.py`. Each routine gives with `T=None`
exactly what it gives with the family default written out, `chiAB_q` at
its default equals `pair_chi0` at T=delta with the projectors on a
square-lattice metal at q=0 (to 1e-12, while `pair_chi0` at its default, the
step, has no Pauli term there at all), and two pairs of routes agree at
their defaults: the band against the KPM sum-rule weight (2e-4, where
the old KPM default T=0 was 1.6e-2 away), and the nonlinear Drude
conductivity against the Drude term of the nonlinear dc conductivity on an
f-wave magnet at nk=480 (2e-8 of the largest component, where 0.01 against
0.05 gave 1.1e-3). The user guide has the table of the four families in
`documentation/guide/optical-conductivity.md`, section "The temperature of a
response".

Left for the maintainer. The site-basis route reaches the same pair-basis
ladder at T=delta: `h.get_magnon_bands(method="rpa")` and
`h.get_spinchi_full()` on an interaction between different sites go through
`spinchi._pair_route_kwargs`, which set T=delta before this change and
still does, so on a metal their Goldstone residual is limited by T=delta
and not by the broadening, while `method="pair"` has the step. The clean
rule for the responses dressed on a mean field (the RPA, the ladders and
the magnons) would be to read `h.temperature`, which is the first rule of
the list below for one sub-family, and so a decision for the maintainer.

Decided by the maintainer on 28 November 2026: the pair-basis ladder reads
`h.temperature`. `temperaturetk.defaults.mean_field_temperature(h,T,default)`
gives T if passed, else the temperature the loop of h was converged at,
else the routine's own default. `pairchi.pair_chi0` uses it with a step as
the default, so every pair-basis caller (`get_transverse_spinchi`,
`get_magnon_bands(method="pair")`, the pair poles) follows the loop, and
`spinchi._pair_route_kwargs` uses it with T=delta as the default, so
`get_magnon_bands(method="rpa")`, `get_spinchi_full` and
`get_spinchi_ladder` on an interaction between different sites follow it
too. For a loop at the default T=1e-7 the bubble is the step it was, so the
Goldstone measurement above is unchanged. The test is
`tests/chi/test_pair_ladder_mean_field_temperature.py`.

Measured and decided on 28 November 2026: the site-basis RPA of an onsite
U has the same limit, and follows the same rule. The quantity is the
smallest |eigenvalue| of the full spin kernel 1 - U chi0 at q=0 and w=0
(`chitk.rpa.rpa_kernel_ops` with `_full_spin_U`, the measure of
`tests/chi/test_magnon_goldstone_doped_chain.py`), on mean fields with U
only, converged by `get_mean_field_hamiltonian` at the default T=1e-7:

| state | nk | delta | T=None (=delta) | T=h.temperature |
|---|---|---|---|---|
| square metal, U=8, filling 0.2, mz=0.038 | 30 | 1e-2 | 3.36e-2 | 3.31e-2 |
| | | 1e-3 | 5.89e-2 | 3.31e-3 |
| | | 1e-4 | 5.88e-2 | 3.31e-4 |
| square metal, same, mz=0.061 | 40 | 1e-2 | 4.83e-2 | 2.04e-2 |
| | | 1e-3 | 2.05e-2 | 2.04e-3 |
| | | 1e-4 | 2.04e-2 | 2.04e-4 |
| square metal, same, mz=0.045 | 60 | 1e-2 | 5.71e-2 | 2.78e-2 |
| | | 1e-3 | 1.71e-2 | 2.78e-3 |
| | | 1e-4 | 1.23e-2 | 2.78e-4 |
| chain metal, U=3, filling 0.1, saturated | 200 | 1e-2 | 1.667e-2 | 1.666e-2 |
| | | 1e-3 | 1.667e-3 | 1.667e-3 |
| | | 1e-4 | 1.667e-4 | 1.667e-4 |
| chain metal, same | 2000 | 1e-2, 1e-3, 1e-4 | 1.6666 delta | 1.6664 delta |
| chain insulator, U=10, half filling, saturated | 200 | 1e-2, 1e-3, 1e-4 | 0.1 delta | 0.1 delta |
| honeycomb Neel insulator, U=3 | 6 | 1e-2, 1e-3, 1e-4 | 2.6e-5, 2.6e-7, 2.2e-9 | the same |

At the temperature of the loop the residual is delta/(U m) in every
ferromagnet (3.31, 2.04, 2.78 and 1.667 times delta are 1/(U m)), and
delta^2 in the Neel state, whose zero is double. At T=delta the square
metal keeps a plateau, and the plateau is the closed form
|1 - m(T)/m + i delta/(U m)| to four digits, with m(T) the moment of the
occupations at T and the Fermi level of the loop (`get_vev("sz",T=delta)`):
5.876e-2 against 5.876e-2 at nk=30, 2.039e-2 against 2.039e-2 at nk=40.
For an onsite U the spin-flip pairs at q=0 are split by U m, so
U chi0 = m(T)/m exactly. The mechanism is the mesh: the loop at T=1e-7
leaves a shell of 8 degenerate k-points, 1.1e-7 from the Fermi level,
partly filled, and any bubble temperature above 1e-7 fills it differently,
a change of the moment of order 1/nk^2. The chains show nothing because
their level spacing at the Fermi level (3.7e-2 at nk=200) is above every
delta, and they are saturated; at nk=2000 a bubble at T=1e-2 gives 3.1e-4
at delta=1e-4, against 1.67e-4. The analogue of the 0.044 of the pair
basis is T=1e-2 on the square metal at nk=60: 5.0e-2 at delta = 1e-3 and 1e-4. The
square moment is not converged in nk (0.038, 0.061, 0.045), which does not
matter here: the rule is about the bubble matching its own loop. Through
the public route, the lowest pole of `h.get_magnon_bands()` at q=0 on the
square metal at nk=30 is 1.8e-2 at T=delta for delta = 1e-3 and 1e-4, a
gap, and 3.3e-6 and 3.3e-8 at the T of the loop, delta^2/(U m).

What was built. `chitk.spinchi._site_route_kwargs` resolves T=None with
`mean_field_temperature(H,T,None)` and passes the result down, so a
Hamiltonian without a loop still reaches `chiAB_q` with T=None, which is
T=delta, and the delta default is not written twice. It is applied in the
dressed site-basis branches only: `spinchi_full` and `spinchi_ladder` with
RPA=True and an interaction, and `magnon_bands`. `get_iets_ldos` and
`get_qdos_iets` call `get_spinchi_full`, so they follow. The test is
`tests/chi/test_site_rpa_mean_field_temperature.py`. It checks the closed
forms above on the square metal at nk=30, the magnon gap at T=delta, that
T=None is T=h.temperature, that RPA=False and a Hamiltonian without a loop
keep T=delta, and the insulator control.

Not changed, and why:

- The bare responses (`get_chi`, RPA=False). The measurement says keep
  T=delta. On the square metal at nk=30, the bare chi_zz at q=0 and w=0 is
  -0.096 at T=delta and -4.2e3 at T=1e-7: the shell at the Fermi level gives
  -df/dE of order 1/T. A bare response has no zero to protect, and at
  T=delta the mesh resolves its Pauli term.
- That same term is the price of the new default on the dressed response,
  and it is not only static. The 8 shell points at the Fermi level are
  degenerate pairs at q=0 and at every q joining two of them, (0,2/15) for
  one, and their weight f' i delta/(i delta - w) falls only as delta/w. On
  the square metal at nk=30, delta=1e-2 and w = 0, 0.05, 0.3, the bare
  chi_zz at q=0 is -0.096, -0.004+0.018i, -1e-4+0.003i at T=delta and
  -4.2e3, -160+801i, -4.6+139i at T=1e-7; at q=(0,2/15) -1.0e3, -40+200i,
  -1.2+35i at T=1e-7. The dressed chi_zz at both q is then 0.0625 = 1/(2U)
  at every w (0.18, 0.002+0.019i, 1e-4+0.003i at q=0 and 0.53, -0.55+0.36i,
  0.25+0.07i at (0,2/15) at T=delta): the RPA returns a constant in place of
  the longitudinal response there. The transverse chi_xx at (0,2/15) moves
  by 1 percent. The local response (q=None) averages over these q: its bare
  chi_zz at w=0 is -0.064 at T=delta and -37 at T=1e-7. At a q that joins no
  two shell points the change is small: the dressed chi_zz at q=(0.1,0) and
  w=0 is 2.27 at T=delta and 1.88 at T=1e-7, and the magnon poles there
  move by 4 percent (0.2058 to 0.1968). The guide tells the reader to pass
  T=delta for the longitudinal response of a metal.
- The bond-only spinon saddle (`h.site_spin_vertex`), on both of its
  branches (`localspinchi.spin_chi` and the site basis): its loop has no
  magnetic channel and no Goldstone zero ties the bubble to it, and the
  local branch of `SpinonHamiltonian.get_spinchi_full` would otherwise give
  another number than the generic one for the same call.
- `get_rpa_kernel_poles` and `chitk.rpa` themselves (a generic kernel with
  an explicit V, charge by default), the density RPA and the plasmons (an
  explicit V1, no Goldstone mode), `moment_spinchi` of the Kondo lattice
  (its own vertex, T=delta), `kernelchern` and `responsewinding`.

A test that moved: `tests/chi/test_chi_gpu.py` compared the CPU and the
jax backend on a doped ferromagnetic chain (nk=4) at the default T, and at
the loop temperature the dressed comparison failed its 1e-10 (double) and
1e-3 (single) tolerances. That chain has levels at the Fermi energy, so at
T=1e-7 its bare response at q=0 is 7.7e4 and the RPA cancels it to 0.6. The
bare responses of the two backends agree to 2.8e-14 at every T, and the
dressed ones to 3.7e-8 at T=1e-7, 3.7e-11 at 1e-4, 3.7e-12 at 1e-3 and 7e-14
at 0.05, the 1/T of the condition of the dressing, not a defect of either
kernel. In single precision, the GPU default, the dressed response at q=0
and T=1e-7 is up to 4.9e-3 from double, 8e-3 of the largest
entry. The two comparison tests now pass T=delta for both systems (a
judgment call: the gapped one would pass at its default, but the tests are
about the kernels, and T=delta keeps them so), and a new one checks the
double agreement at the default to 1e-11 times that condition number.

Open, not fixed: TDHF has the same limit on this state.
`h.get_goldstone_residual(nk=30,metal=True)` on the square metal is
1.78e-2, the gap of the RPA pole at T=delta, because `metal=True` decides
the occupied set per k-point with integer occupations, while the loop
filled the shell at the Fermi level partly. On a mesh whose loop leaves a
partly filled shell, the TDHF metal mode is not a reference.

Changed on 1 December 2026, with the occupations of the loop
(`temperaturetk/occupations.py`, `sparse_kpm_mean_field.md`, "The
occupations of the loop"). The converged h keeps the filling of its loop,
and the dressed site-basis responses read the occupations of the loop at
their T, the shell snapped to one energy and the Fermi level solved on the
charge of the loop. So a T given by hand through the public routes no
longer changes the charge: on the square metal at nk=30 the lowest pole of
`h.get_magnon_bands(T=1e-4)` at q=0 and delta=1e-4 is 3.3e-8, the same as
at the T of the loop, where it was a gap. A direct call of the kernel
(`chitk.rpa`, `chiAB_q`) with T given keeps the Fermi level at zero, and
there the plateau |1 - m(T)/m| stays, 5.89e-2, with m(T) now the moment
of a copy of h without the filling of the loop: `get_vev("sz",T=delta)` of
h itself gives m to 3e-7. The TDHF metal mode on that state now refuses,
with a ValueError that names the partly filled shell, instead of returning
1.78e-2. On the 6-site island at filling 0.3 the summed trace of the
dressed `get_spinchi_full` moves by 1.2e-8 to 6.5e-8 of 107.32 under two
spin rotations and under shifts of h by 1e-15 and 1e-13, 0.14 to 0.28 eps/T
relative at T=1e-7, against 19 to 93 eps/T and 1e-3 for the shift by
1e-13 before. The floor of about 0.3 eps/T stays.

What was not placed in a family, and was left as it is: the topological
invariants of response kernels (`chitk/kernelchern.py`, T=0, and
`chitk/responsewinding.py`, T=1e-3), the Kondo routines
(`cotunneling_didv`, T=0 with a `delta`, `moment_spinchi`, already
T=delta; `kondo_spectrum` keeps T=0.01 for the electrodes, and since
14 December 2026 its spinons take the temperature of the loop through
`mean_field_temperature`, finding 39 of `bug_audit_12.md`), the old static charge susceptibility of
`chi.py` and `chitk/static.py` (`temp=1e-7`), `orbital_magnetization` and
`superfluid_weight` (T=0, Fermi-sea quantities in all but name; since
24 December 2026 `superfluid_weight` takes the temperature and the k-mesh of the loop
through `mean_field_temperature`, `kondo-entangle-1` of `bug_audit_16.md`), the
mean-field loops (`get_exchange_mean_field_hamiltonian` at 1e-7, the Kondo
lattice at 0.02, the ultracell), and the internal `nonlinear_response`
(T=0.1, always called with a T). In `transporttk` and `embeddingtk` the
keyword `T` of the dI/dV and the thermal conductance is a transparency, not
a temperature, so it is outside this question.

## Decided, with a spread left

`get_chern` and the Bott index follow the orientation of a1 and a2, while the
anomalous Hall conductivity follows the Cartesian z axis, so the two differ in
sign on a left-handed basis (the comment at `topologytk/anomaloushall.py:68`).
The quantum geometric tensor stays in reduced coordinates, while the velocities
and the optics are Cartesian. Both were chosen on purpose; what is left is that
a user has to know which observable uses which frame.

## The handedness of the built-in lattices

Measured on 29 November 2026. The sign is that of $(a_1\times a_2)_z$ for a 2D
lattice and of $a_1\cdot(a_2\times a_3)$ for a 3D one.

Every factory of `geometrytk/lattices.py` with its default arguments is
right-handed in 2D: `honeycomb_lattice`, its zigzag, armchair, C6 and square
cells, `buckled_honeycomb_lattice`, `triangular_lattice` and its tripartite
cell, `square_lattice` and its bipartite cell, `kagome_lattice`,
`rectangular_kagome_lattice`, `lieb_lattice` and `tetrahedral_lattice`. The
films of `films.geometry_film`, the multilayers of `specialgeometry.multilayer`
and `multilayers.get_geometry` are right-handed as well. In 3D,
`diamond_lattice` (the minimal cell, the default) and `pyrochlore_lattice` are
left-handed; the cubic, cubic diamond, cubic Lieb, bipartite cubic and
hyperhoneycomb lattices are right-handed. A film of diamond or pyrochlore is
right-handed in the plane, since `sculpt.set_xy_plane` puts $a_1\times a_2$
along $+z$.

Every left-handed 2D cell found here but one comes from
`supercell.target_angle_volume`. Its search fixes the angle, the lengths and
the area of the new pair, but not its orientation, and the tie-break between
candidates decides it. So:

- `honeycomb_lattice(n)`, `triangular_lattice(n)` and `kagome_lattice(n)` are
  right-handed for n=3 and 12, and left-handed for n=4, 7, 9 and 13. The other
  n up to 13 raise, since no pair of equal length at 60 degrees has that area
  (`same_length=True`; without it a cell of area 2 at 60 degrees exists).
- `g.get_supercell(np.sqrt(7))` is left-handed on the honeycomb, triangular,
  kagome, square and Lieb lattices. `g.get_supercell(np.sqrt(3))` is
  left-handed on the square and Lieb lattices, right-handed on the other
  three. An integer `get_supercell(n)` keeps the orientation.
- Every `specialgeometry.twisted_bilayer(m0)`, and so every twisted bilayer
  graphene of `specialhamiltonian` with its default geometry, is left-handed: `twisted_multilayer` first
  calls `target_angle_volume(g,angle=1./3.,volume=1)`, which returns the
  primitive honeycomb cell with $(a_1\times a_2)_z=-2.598$. The same holds for
  `tdbg` and `twisted_multimultilayer`.
- The one exception: `specialgeometry.twisted_supercell` is left-handed too,
  but through its first supercell matrix `[[-1,0,0],[0,1,0],[0,0,1]]`, of
  determinant -1, not through `target_angle_volume`.
- `mismatched_lattice()` is right-handed. `generalized_twisted_multilayer()`
  raised a `TypeError` with its defaults and was not measured then; repaired
  (next section), it is left-handed, through `twisted_supercell`.

That `honeycomb_lattice(4)`, (7), (9) and (13) are left-handed, with
`get_chern()=-1` for the Haldane model, was already in `bug_audit_7.md` and in
`topological_invariants.md` (the repair of `chern_mod_n`). What is new here is
the comparison with the Hall conductivity, the cause, the non-integer supercells
and the twisted cells.

The sign split shows on these cells. The Haldane model with $t_2=0.1$, with
`get_chern(nk=30)` and `get_anomalous_hall_conductivity(nk=30)` (nk=20 for the
twisted bilayer), and the Bott index of `h.get_supercell(4)` for the cells of
fewer than 18 sites:

| cell | $(a_1\times a_2)_z$ | `get_chern` | Hall conductivity | Bott index |
|---|---|---|---|---|
| `honeycomb_lattice()` | +2.60 | +1 | +1 | +1 |
| `honeycomb_lattice(3)` | +7.79 | +1 | +1 | +1 |
| `honeycomb_lattice(4)` | -10.39 | -1 | +1 | -1 |
| `honeycomb_lattice().get_supercell(np.sqrt(7))` | -18.19 | -1 | +1 | -1 |
| `honeycomb_lattice().get_supercell(2)` | +10.39 | +1 | +1 | +1 |
| `specialgeometry.twisted_bilayer(1)`, decoupled layers | -18.19 | -2 | +2 | |

The Hall conductivity is the same physical number in every cell, as it should
be. `get_chern` and the Bott index change sign with the cell, as the decision of
4 November 2026 says they do. So the same insulator gives $C=+1$ in its
primitive cell and $C=-1$ in its $n=4$ cell, and a twisted bilayer reports the
opposite Chern number of a Cartesian convention. The Berry-curvature maps of
`examples/2d/berry_map_tbg` and `examples/2d/berry_valley_map_tbg` are on such
cells; their sign was not measured.

Open, for the maintainer, and not changed: whether `target_angle_volume` should
return a right-handed pair, or whether this stays as it is and is documented.
A right-handed search would flip the sign of `get_chern`, of the Bott index and
of every reduced-coordinate curvature that users now get on `honeycomb_lattice(n)`
for n=4, 7, 9, 13, on the non-integer supercells and on every twisted bilayer.
The user guide says nowhere which cells are left-handed, so the second choice
would need a sentence there.
`tests/geometry/test_lattice_handedness.py` pins the present state: the table of
the factories (a new 2D or 3D factory fails until it is added), the cells of
`target_angle_volume` above, and the Haldane check that `get_chern` equals the
sign of $(a_1\times a_2)_z$ times the Hall conductivity, and the Bott index
equals `get_chern`, on `honeycomb_lattice(1)` and (4).

Found on the way, and repaired the same day (next section): four factories
that raised with their defaults, the hexagonal supercells of some n, and
`h.get_supercell(np.sqrt(7))` on a Hamiltonian.

## The factories that raised

Repaired on 29 November 2026. A survey of the lattice factories found these
raising with their own defaults or with reasonable inputs. The tests are in
`tests/geometry/test_factories_that_raised.py`. Each one checks an invariant
of what is built: the number of sites, the lattice vectors, the spectrum.

- `geometry.sierpinski()`. The mode "triangle" was renamed "triangular" in
  2022, and the default kept the old name. The default is now "triangular".
  No alias for "triangle" was added. The error names the mode it got.
- `geometry.triangular_lattice_pentapartite()`. It asked for two vectors of
  equal length at 60 degrees spanning five cells. Such a pair spans
  $i^2+ij+j^2$ cells, and 5 is not of that form, so it always raised. The
  angle condition is dropped and the equal length kept. The cell has two
  vectors of length $\sqrt{7}$ at 38.2 degrees, five sites, and is
  right-handed. It is in the handedness table now.
- `honeycomb_lattice(n)`, `triangular_lattice(n)` and `kagome_lattice(n)`.
  Here n is the number of unit cells of the supercell, so 2n, n and 3n
  sites. The cell has two vectors of equal length at 60 degrees, which
  exists only for $n=i^2+ij+j^2$. For n=2, 5, 6, 8, 10, 11, ... the search
  of `target_angle_volume` found nothing and said "increase n", which does
  not help. These n now raise a `ValueError` naming the rule and the
  accepted n. A second failure was found: the n of that form beyond 25
  (27, 28, 31, ...) exist, but they are outside the default search window
  (entries from -5 to 5). The window is now widened to the length of the
  vectors, but only when the default window finds nothing. So the cell of
  every n up to 25 is the one of before; this was compared site by site,
  with the $\sqrt{3}$ and $\sqrt{7}$ supercells of five lattices. The
  handedness of the new cells follows the same tie-break. On
  `honeycomb_lattice`, n=27 and 75 are right-handed, n=28, 49 and 100
  left-handed; the other two lattices were not measured beyond 25. The
  search costs $(2w+1)^4$ candidates for a window w; n=100 takes 0.2 s.
- `specialgeometry.twisted_trilayer()`. It passed `shift=[-1.,0.,1.]`, three
  numbers, where `twisted_multilayer` wants one pair per layer, and kept the
  default four layers. This was already broken in 2021. It now builds what
  `examples/2d/twisted_trilayer_graphene` builds by hand, `rot=[0,1,0]`: three
  layers, the middle one rotated, in the cell of `twisted_bilayer(m0)`.
- `specialgeometry.generalized_twisted_multilayer()`. The list of layer
  geometries `gf` defaulted to None and was indexed at once. A missing `gf`
  is now graphene in every layer, as `twisted_multilayer` does. A `gf` of
  another length than `rot` raises a `ValueError` with both lengths.
  `twisted_supercell` now works on a copy: before, it switched off the
  sublattice of the geometry the caller passed.
- `h.get_supercell(np.sqrt(7))` on a Hamiltonian. The geometry method sends a
  non-integer factor to `target_angle_volume`, the Hamiltonian method sent it
  to the builder of repetitions, which raised a `TypeError`. The search is now
  `supercell.target_angle_volume_matrix`, which returns the integer matrix
  M, and `htk.supercell.volume_supercell` builds the Hamiltonian with
  `matrix_supercell(h,M)`. The cell has the lengths, the angle and the
  handedness of `g.get_supercell(np.sqrt(7))`, but it is not rotated to put
  $a_1$ along x, since a Rashba term or an in-plane field of h would then
  point the wrong way. The spectrum at a generic k is the one of the unit
  cell at the seven folded k, on a Haldane model with a sublattice mass,
  where $E(k)\neq E(-k)$. Outside 2D a non-integer factor raises a
  `NotImplementedError`.

Two more, closed later the same day (29 November 2026):

- `g.get_supercell(np.sqrt(n))` and `h.get_supercell(np.sqrt(n))` searched
  the entries of M only from -5 to 5, so n=52 and 53 said "increase n",
  which the caller cannot pass. With a volume and no angle, the search of
  `supercell.target_angle_volume_matrix` is now widened to 2 sqrt(n)+1
  when the default window finds nothing. That window always holds a cell,
  [[m,1],[m^2-n,m]] with m the integer just above sqrt(n). The default
  window still decides every cell it finds, so no cell that was built
  before moves. The search runs over one value of the first entry at a
  time, so the memory is (2w+1)^3 candidates for a window w. Measured on one core: n=52
  in 0.24 s, n=101 in 0.9 s, n=200 in 3.2 s, with lattice vectors of 0.8
  to 1.1 sqrt(n) primitive lengths on the honeycomb and square lattices. A
  factor whose square is not whole (1.5) is refused with a `ValueError`
  that says so, where it said "increase n".
- A whole number given as a float, `7.0` or `np.sqrt(49)`, raised a
  `TypeError` in the builder of repetitions, in 1D, 2D and 3D, on a
  geometry and on a Hamiltonian. It is now that integer. In 1D a
  non-integer factor raises a `NotImplementedError`, as in 3D.

Tests: `tests/geometry/test_supercell_factor.py`, and the folding test of
`test_factories_that_raised.py` at sqrt(52) and sqrt(53).

## The KPM density of states, repaired

The survey found two bugs in `dos.dos_kpm`, outside the consistency question,
and both were repaired in the working tree (not committed when this was
written).

The first is that the value at one energy depended on which other energies
were asked. The routine evaluated the Chebyshev series on `ne=len(energies)`
points spread over max|E| and interpolated from them. On the honeycomb lattice
with a sublattice mass 0.2 and `delta=0.05`, the DOS at E=0.5 was 0.15 to 0.24
on an 801-point grid, 0.05 to 0.07 when three energies were asked, and exactly
zero for one energy. ED gives 0.21. The spread of the dense value comes from
the random k-points of the default `random=True`. Now `kpm.moments_to_dos`
evaluates the series at exactly the energies asked, with no grid and no
interpolation, which also removes the interpolation error of the KPM
k-resolved DOS, the other caller that passes energies.

The second is that `h.get_dos(mode="KPM",npol=400)` raised a `TypeError`,
since `npol` was computed from `delta` and then passed a second time. On 14
November 2026 the maintainer chose that `npol` is not an input of
`get_dos(mode="KPM")`: the number of polynomials always follows from `scale`
and `delta`, and an `npol=` raises a `TypeError` that says to pass `delta`.

The test is `tests/kpm/test_kpm_dos_energies.py`. It fails on the unfixed
source, where three energies gave 0.042 against 0.327 on the dense grid of the
same fixed mesh. With the repair, `tests/kpm`, `tests/dos`, `tests/kdos`,
`tests/ldos`, `tests/nonhermitian`, `tests/unfolding`, `tests/operators` and
`tests/filewrite` pass, 362 tests.

## What was not checked

The handedness of the built-in lattices is now measured (the section on
them), and the sign split is measured in 2D. In 3D it is not: `diamond_lattice`
and `pyrochlore_lattice` are left-handed, but `get_chern` is 2D only, and the
sign of `topology.chern_vector` against the 3D Hall conductivity on these two
lattices was not compared. The return shapes were read on about thirty methods, not all of
them. The case of the mode strings was compared by a grep of the `==`
comparisons, not by calling every routine.

## Where to start

The default temperature was the first decision, because it changes a number
silently on the most common chain, a mean field followed by an observable, and
half of a rule already existed in `h.temperature`. Three rules were possible;
the second was chosen on 28 November 2026 (see the section on the default
temperature above).

- Read `h.temperature` when h comes from a mean field, and the routine's own
  default otherwise. One state is then read at one temperature, but a mean
  field converged at the default T=1e-7 loses the Drude channel of its optics.
- Keep a default per family and align each family: the Kubo routines (optics,
  SHG, photocurrents, Drude weight, sum rule) at T=delta, the Fermi-surface
  routines (anomalous Hall, Berry curvature dipole, nonlinear dc and Drude) at
  one value, and the density-matrix routines at `h.temperature`, all in one
  table of the user guide. This changes the fewest numbers.
- Make T explicit in every response routine, so that `T=None` raises as it
  already does in the nonlinear dc conductivity. Nothing is hidden, but every
  call without T breaks.

After it, the formalism keyword is the largest surface a user types, and the
return containers are the item that most affects scripts written against the
package.

## Decided on 28 November 2026: one name per keyword, old names kept

The maintainer approved one rule for the spellings and the call shapes above:
nothing breaks now, every old name keeps working as a deprecated alias, and no
return type changes. The temperature defaults were left to a separate change.
What was done:

- **One helper, `src/pyqula/keywords.py`.** `keywords.canonical(name,names)`
  gives the spelling of a string option as its registry writes it, ignoring
  case; an exact match wins, and an unknown or ambiguous name is returned as
  it was, so the routine's own error, which lists the canonical names, still
  fires. `keywords.deprecated_keywords(old="new")` is the decorator of a
  renamed keyword: it maps the old name to the new one, warns with a
  `PyqulaDeprecationWarning` (a subclass of `DeprecationWarning`) that names
  both and points at the user's line, and raises `TypeError` when both are
  passed. `keywords.Alias` converts the value where the meaning is inverted
  (`silent=`) or the old name was a flag (`use_kpm=`). The mean-field loops
  share three decorators of `scftk/oldnames.py`, so an old name is mapped
  at whichever loop receives it first.
- **Case.** The registry checks of the formalism names the users type most
  now call `canonical` first: `mode=` of the DOS, LDOS, multi-LDOS, k-resolved DOS,
  Berry curvature, dc conductivity, orbital magnetization, QPI, real-space
  Chern number and the self-energies; `integration=` of the DOS, LDOS, mean
  field, Chern number, optics, SHG, anomalous Hall conductivity and response
  functions; `backend=` and `mode=` of the Fermi surface; `kernel=` of the KPM,
  of the simplex optics and response, of the BSE and of the response
  winding; `mode=` of the exciton topology; `gauge=` of the SHG and the BSE;
  `method=` of the excitonic optics; `mode=` of the total energy. So `"KPM"`,
  `"kpm"` and `"Kpm"`, or `"Green"` and `"green"`, are the same.
  `tests/guards/test_option_case.py` checks that no registry has two names
  that differ only in case. The registries of physical objects were left
  exact: operator names, k-point labels, mean-field guesses (`mf=`), pairing
  symmetries and `h.extract()` quantities, since a name such as `"Sx"` or
  `"K"` is a symbol rather than a formalism. Not folded yet, as options
  without a registry of their own: `solver=` of the mean field, `gmode=` of
  the Green's functions, and the `mode=` of `superfluid_weight`, `dos_site`,
  `restricted_dm`, `set_average_filling` and `dos_impurity`.
- **The canonical names**, with the old one in brackets:
  `constraints=` (`constrains=`) in every mean-field loop, the internal
  functions and the module `mfconstrains` keeping their names;
  `J1x=`...`J3z=` (`Jx1=`...`Jz3=`) in `get_exchange_mean_field_hamiltonian`,
  the order of `get_combined_mean_field_hamiltonian`; `fermi=` (`mu=`) in the
  mean field and in the nonlinear Drude conductivity, its components, orders
  and Fermi volume, because about ten public routines took `fermi=` (anomalous
  Hall, KPM dc and optical conductivity, orbital magnetization, sum rule,
  total energy, KPM density and total energy, the correlation matrix, the
  orbital expectation values) against five that took `mu=`; `maxiter=`
  (`maxite=`) in the mean field and `bkt_temperature`; `tol=` (`maxerror=`)
  in the mean field, the name the SCF object already stored it under
  (`scf.tol`) and the jax solvers took it as; `verbose=` for `info=` (the same
  meaning), `silent=` (the opposite) and `verbosity=` (the same integer
  level); `mode="KPM"` (`use_kpm=True`) in `get_dos` and `get_kdos_bands`;
  `ntries=` (`nrand=`) in `get_exciton_kdos_bands`, the number of random
  vectors as every KPM routine calls it. `get_multildos` now takes
  `verbose=True` and `get_qpi` `verbose=None`, both keeping what they printed
  before, and `verbose=False` silences them.
- **Moved to the new names**: every call inside the package, the guide
  pages, the examples, the code cells of the notebooks (not re-executed) and
  most of the tests. `tests/documentation/test_no_deprecated_keywords.py`
  parses all of them and fails on an old name; `mu=` is not in
  its list, since it is also a current name of other routines. The tests of
  the aliases are `tests/guards/test_keyword_helpers.py`,
  `tests/guards/test_verbose_aliases.py`, `tests/scf/test_keyword_aliases.py`,
  `tests/conductivity/test_fermi_keyword_alias.py`,
  `tests/kdos/test_kdos_use_kpm_alias.py`, the `use_kpm` test of `tests/dos`
  and the `nrand` test of `tests/bse/test_bse_spectral.py`.

Skipped, and why:

- `tolerance=` is the tolerance of a quantics cross interpolation (and of
  the Fermi-level search of the mean field), not the convergence threshold
  that `tol=` is, so it keeps its name; the mean field takes both.
- `use_kpm=` of `get_total_energy` stays: its `mode=` is the k-sampling
  (`"mesh"`, `"random"`, `"integrate"`) and has no `"KPM"` value.
- `info=` of `generic_densitydensity` is a second switch beside its integer
  `verbose=` level, not a spelling of it. The `silent=` of `timing.Testimator`,
  the progress bar, is internal. The vendored `qutecipytk` and `wannierpy`
  keep their `verbosity=` and `maxiter=`.
- `mu=` of the classical lattice gas is its own chemical potential, of a
  model with no Fermi level, and stays.
- `Jxr=`, `Jyr=`, `Jzr=` of `get_exchange_mean_field_hamiltonian` have no
  counterpart in the combined mean field, so they keep their names.
- `nsuper=`, `nrep=` and `n=` are three quantities, not one: the number of
  Brillouin zones a k-map spans, the copies of the cell drawn in a real-space
  map, and the size of a supercell.
- `e=` against `energy=`: both are used by large families (the LDOS and the
  Fermi surface against the Green's functions), and an alias on either side
  would leave the other spelling in place in the routines below it.
- `component=` against `components=` and `direction=` (the return containers
  item) and `mode=` against `integration=` as two levels of one choice were
  not touched: they change call shapes, not spellings.

Two side effects:

- The internal parameters were renamed with the public ones. The jax
  solvers (`newton_solve` and the others), `broyden_mixing_solve` and
  `enforce_constrains` keep their old name as an alias too; the progress bar
  `timing.Testimator` takes `maxiter=` with no alias, since only the package
  calls it.
- `h.get_dos(use_kpm=True,mode="KPM")` used to run, and now raises
  `TypeError`, as any call that gives an old and a new name together.

Decided by the maintainer the same day, 28 November 2026: the aliases are
removed, and the new names are the only valid ones. An old name is not just
dropped, though: many routines take `**kwargs`, so `maxerror=1e-10` would
have been swallowed and the loop would have run at its default tolerance
without a word. So `keywords.deprecated_keywords` became
`keywords.renamed_keywords`, which raises a `TypeError` naming the new
keyword ("get_mean_field_hamiltonian() got the keyword maxerror=, which was
renamed tol=; pass tol= instead"), with a note where the value changes too
(`silent=True is verbose=False`, `use_kpm=True is mode='KPM'`), and
`PyqulaDeprecationWarning` is gone. The alias tests now assert the refusal.
The tests that still passed an old name through a `dict(...)` or `**kw`
were found from the warnings of a test run and moved to the new names first,
and `h.get_magnon_energies` takes `q=` (the old `Q=` is refused the same
way). The temperature conflict expected above did happen, on the nonlinear
Drude conductivity and `fermi_volume`, and was resolved by keeping both
changes.
