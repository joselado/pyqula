# The eleventh sweep: areas no sweep had read, 30 November 2026

The areas of item 19 of `open_items.md`, in this order: `chitk/simplexchi.py`,
`chitk/responsewinding.py`, then `keldyshtk/` (`floquet.py`, `quadrature.py`,
`current_jax.py`, the jitted RGF kernels of `current.py`, and whether
anything reaches the quarantined `boundary.py`), then lines 1-230 of
`symmetrytk/pointgroup.py`. The Wannier code and the GPU paths were left out.
Every finding was run on the workstation against an independent oracle; a
defect seen only by reading is listed as a candidate. The scripts lived in the
session scratchpad and are not kept, so each case is stated with its inputs.
HEAD was 0d6dba4a when the sweep started.

The findings are numbered in the order they were found, not by severity:
6, a decision, is the most serious one. Each has a status, a commit or
"decision".

## 1. bug, medium: `keldyshtk/current.py` (the broadening of the Floquet sites is an empty bath)

Status: fixed in 647a7d28.

Every Floquet site, a block at a sideband of energy e, carries (e + i delta)
in its inverse Green's function, in the RGF chain (`_assemble_chain_jit`,
`_assemble_chain_batch_jit`) and in the dense inversion of a junction with a
central region (`_dense_floquet_integrand`). That i delta is a retarded
self-energy -i delta, a bath coupled to the site, but it had no lesser part.
So it was a bath with no particles in it: the occupied states of every
sideband leak into it, and the current read at the left lead takes the leak,
of order delta per occupied sideband. The docstring of
`_prepare_system_localprobe` said that the blocks of a LocalProbe carry no
i delta of their own; they did.

Two exact statements catch it. A normal junction (`turn_nambu`, no pairing)
has electrons and holes that do not mix, so only one pair of sidebands has
different occupations, and the current cannot depend on nmax once nmax >= 1.
An insulating junction biased inside its gap carries no current as delta
goes to zero, and never a current against the bias.

Reproduction, `quadrature="fixed"` (so that the quadrature is the same at
every nmax), `fixed_nmax` as given:

- normal chain, `set_coupling(0.6)`, V=0.3. At delta=1e-3, nmax 1, 2, 4, 8,
  16, 32 give 0.46283113, 0.46283795, 0.46286053, 0.46210787, 0.46210778,
  0.46210778; at delta=1e-4 the drift is 7.6e-5 (0.46414933 to 0.46407644).
  A chain with a two-site cell and onsite 0.3 on one site, shifted by -0.8,
  at delta=1e-4 and V=-0.3, gives -0.42178 at nmax=1 and -0.42109 at nmax=12,
  the same with every quadrature, while the static bias reference is -0.42200;
  the sideband loop of `dc_current` warns that it did not converge.
- insulator: chain with a two-site cell, onsite +0.3 and -0.3, a gap of 0.6
  around zero, `set_coupling(0.6)`, V=+0.3 inside the gap. At delta = 1e-3,
  1e-4, 1e-5 the current is -1.1e-3, -1.1e-4, -1.1e-5 at nmax=8 (-1.5e-3,
  -1.6e-4, -1.6e-5 at nmax=2): linear in delta, against the bias, and
  dependent on nmax. At V=-0.3 it is -8.9e-4, -8.8e-5, -8.8e-6.
- N-S chain, Delta=0.05, `set_coupling(0.3)`, the slope I/V at V=1e-3 at
  delta=1e-4: 0.1226491, 0.1226479, 0.1226425, 0.1226064 at nmax 4, 8, 16,
  32.

Oracle: the two exact statements above, and two repairs that satisfy them.
(a) The bath gets the lesser part 2i delta f(e) of an equilibrium bath at the
energy of the site (in the gauge of the code the leads are at zero chemical
potential, and the site at sideband n has energy e = quasienergy + nV). The
retarded Green's function does not change. (b) No i delta on the Floquet
sites at all, the leads keeping theirs, as `localprobe.get_central_gmatrix`
did for the same kind of sink in the S-matrix path.

| case | delta | before | (a) | (b) |
|---|---|---|---|---|
| normal chain V=0.3, nmax 1 to 32 | 1e-4 | 0.4640764 to 0.4641523 | 0.4642274 at every nmax | 0.4643171 at every nmax |
| normal chain V=0.3, nmax 1 to 32 | 1e-3 | 0.4621078 to 0.4628605 | 0.4636107 at every nmax | 0.4645066 at every nmax |
| insulator I(+0.3), nmax 2 and 8 | 1e-3 | -1.5e-3, -1.1e-3 | +4.1e-6, +4.1e-6 | +2.6e-6, +2.6e-6 |
| insulator I(+0.3), nmax 2 and 8 | 1e-4 | -1.6e-4, -1.1e-4 | +4.3e-8, +4.3e-8 | +2.8e-8, +2.8e-8 |
| insulator I(+0.3), nmax 2 and 8 | 1e-5 | -1.6e-5, -1.1e-5 | +4.3e-10, +4.3e-10 | +2.8e-10, +2.8e-10 |
| insulator I(-0.3), nmax 2 and 8 | 1e-4 | -2.4e-4, -8.8e-5 | -2.5e-7, -2.5e-7 | -1.7e-7, -1.7e-7 |
| N-S slope, nmax 4 to 32 (Andreev 0.1214024) | 1e-4 | 0.1226491 to 0.1226064 | 0.1227020 at every nmax | |
| N-S slope, nmax 4 to 32 | 1e-5 | 0.1215411 to 0.1215368 | 0.1215464 at every nmax | |
| SC-SC chain, Delta=0.1, c=0.5, V=0.15, nmax 12 | 1e-3 | 0.2097141 | 0.2100260 | 0.2102085 |
| SC-SC chain, same | 1e-4 | 0.2101045 | 0.2101349 | 0.2101524 |

Both repairs make the normal current independent of nmax to every digit and
give the insulator a current of order delta^2 with the sign of the bias; they
differ from each other at order delta (2e-4 relative at delta=1e-4), the
size of the broadening itself. The change of the numbers is of the order of
delta times the number of occupied sidebands: at the default delta=1e-4 of a
Heterostructure it is 3.3e-4 on the normal chain, 4e-4 on the N-S slope and
1.4e-4 on the SC-SC chain, below the default `tol=1e-3`; at delta=1e-3 the
SC-SC chain moves by 1.5e-3. The superconducting tip of
`documentation/figures/transport_stmtip.py` (delta=1e-3, `nmax_max=60`,
`tol=5e-4`) moves more, since deep below the gap the multiple Andreev
reflections visit many sidebands: G and kappa at eV=0.1375 go from 0.092158
and 1.918662 to 0.094505 and 1.891296, and at 2 Delta from 1.983448 and
0.338837 to 1.992607 and 0.336464. The guide quotes kappa 1.92 at eV=0.1375,
now 1.89, and 0.34 at 2 Delta, which holds; the figure was not recomputed
(25 minutes on four cores, past the time of this sweep). It was recomputed
after the read at the biased bond, see "The values of the guide on the
superconducting tip". This shift is
inside the error of the method at that broadening: G(0.1375) at delta =
1e-3, 3e-4, 1e-4 is 0.092150, 0.083763, 0.081168 before and 0.094498,
0.084415, 0.081361 after, so both go to the same delta -> 0 limit, about
0.080, from 15% (before) and 18% (after) above it at delta=1e-3, and the two
differ by 2.3e-3, 6.5e-4, 1.9e-4, linear in delta. At this point the
broadening of the leads dominates the error, and the repair does not reduce
it; what it removes is the dependence on nmax and the wrong sign. The kappa
the guide quotes behaves the same way: at eV=0.1375 it is 1.918662, 2.002186,
2.028345 before and 1.891296, 1.991627, 2.024909 after at delta = 1e-3, 3e-4,
1e-4, so the shift of 0.027 at delta=1e-3 is a fifth of the change of kappa
itself between delta=1e-3 and 1e-4, and both go to about 2.03, the Andreev
value 2 within the error of the secant. The junction with a central region
gains: a dot detuned by 0.5 tauz at transparency 0.1, V=0.3, against the
static bias reference, is off by 2.84e-3, 2.85e-4, 2.85e-5 at delta = 1e-3,
1e-4, 1e-5 after, against the 9.4e-2, 9.5e-3, 9.5e-4 recorded in
`documentation/keldysh_sideband_decimation_plan.md` and the header of
`current.py` before, so most of that "O(delta) artifact" was this sink. The
header and the docstring of the scaling test now say so. The distance of the N-S slope from the Andreev
conductance, 1.1e-2 at delta=1e-4 and 1.2e-3 at delta=1e-5, is the Dynes
broadening of the leads and is the same for both.

Repair (a) is the one committed, since it changes only the lesser part and
leaves every retarded quantity as it was: `SigLess` of every site gets
2i delta f(e) in both chain kernels, in the dense inversion (every block of a
sideband) and in the jax mirror `current_jax._current_integrand`.
`boundary.py`, quarantined, is not touched. Choosing (b) instead is the
maintainer's call; it moves the numbers by another O(delta).
`tests/keldysh/test_floquet_broadening_lesser.py` checks the two exact
statements on the chain path and on the dense path. On 0d6dba4a its four
tests fail: the normal chain drifts from 0.46286 to 0.46211 over nmax 1 to
12 against a bound of 1e-9 relative, the dense inversion with a detuned dot
by 2.6e-4 between nmax 1 and 6, the insulator at V=+0.3 has I*V < 0, and at
V=-0.3 the current falls only tenfold from delta=1e-3 to 1e-4 (-2.5e-3 to
-2.5e-4), not by the factor of 33 the bound asks.

## 2. bug, low: `chitk/chiAB.py` (`chiAB_q` with a q of fewer than three components)

Status: fixed in 71a0dcc6.

The grid route adds q to the mesh points, which are 3-vectors, so
`chiAB_q(h,q=[0.2,0.1])`, and with it `h.get_chi(q=[0.2,0.1])`, raised
`ValueError: operands could not be broadcast together with shapes (3,) (2,)`
on the honeycomb lattice, while `integration="triangle"` reads the missing
components as zero and returns -0.203219 at nk=20. A single number was added
to every component of k, so `q=0.2` in 2D meant (0.2,0.2) on the grid and
(0.2,0,0) in the triangle route. Oracle: the same call with q written with
three components. `chiAB_q` now reads q as the triangle route does, and a q
of more than three components raises. `tests/chi/test_chi_q_vector.py`
fails on 0d6dba4a with the broadcast error and with a difference of 0.0616
against a bound of 1e-14 of 0.232 for the scalar q.

## 3. optimization, low: `chitk/chiAB.py` (`chiAB` reads `integration=` in one case only)

Status: fixed in ee9fd8d6.

`chiAB_q` reads `integration=` in any case, but `chiAB` with q=None compared
it with `"triangle"` as written to decide whether the q of the mesh share one
diagonalization (`MeshEigen`). With `integration="Triangle"` the local
response was right (the same array to the last bit, honeycomb, nk=6) and
diagonalized the mesh twice per q instead of once in all.
`tests/chi/test_chi_integration_case.py` counts the diagonalizations on a
spinful square lattice at nk=4: 256 on 0d6dba4a, 16 now.

## 4. bug, low: `chitk/kernelchern.py` (`channel=` of the spin response kernels in one case only)

Status: fixed in b175a580.

`spin_kernel` and `spin_response_chern` read `kernel="Dyson"` in any case
but refused `channel="Raising"` with `unknown channel 'Raising'`, the same
for `spin_rpa_kernel` and `moment_rpa_kernel`. The channel names are
selectors of a formalism, as the `channel=` of the screening and of the
magnons, which the ninth sweep put on `keywords.canonical`. Oracle: the
kernel of `channel="raising"`, which `channel="Raising"` and `"RAISING"`
now give to the last bit. `tests/chi/test_spin_channel_names.py` fails on
0d6dba4a with `unknown channel 'Raising'`.

## 5. documentation, low: two stale docstrings of the Keldysh code

Status: fixed in 647a7d28, with 1. `Heterostructure.get_dc_current` said that only a
junction with no explicit central region is supported; the dense Floquet
inversion has taken one since the central-region work recorded in
`documentation/keldysh_sideband_decimation_plan.md`. The header of
`keldyshtk/current_jax.py` said it is imported when a caller asks for
`method="keldysh_jax"`; no `method=` of `didv` has that name, and nothing in
the package imports the module (checked with a search over `src/`: only
`tests/keldysh/test_current_jax.py` and
`examples/transport/keldysh_jax_benchmark` import it).

## 6. bug, high: `keldyshtk/current.py` (the current is read inside a superconducting left lead)

Status: fixed in db135626, by the decision of a Fable review on 1 December
2026: option (a), the current is read at the biased bond. In the chain it
is the read at the left lead plus two terms of block 0, its bath and the
charge its pairing takes (`_weak_link_terms_jit`), an identity measured to
3e-15 on S-N, N-S and S-S junctions with 0, 1, 2 central cells, at T=0 and
T=0.03, and on a LocalProbe with a superconducting tip; the dense inversion
reads the bond directly, Re Tr{tauz H_LR G^<_RL}; the jax mirror adds the
same two terms. `tests/keldysh/test_floquet_weak_link.py`: N-S and S-N
agree to 1e-10 at V = 0.07, -0.07, 0.12 (0.1065055642 and 0.1784771016;
S-N was 0.10422 against 0.10649 at V=0.07), chain, dense and the scalar
kernel agree to 1e-10 on the same two-block junction at T=0 and 0.03, the
jax integrand agrees with numba to 1e-10 on the same AAA self-energies, the
S-N slope is within 3e-3 of the Andreev conductance (0.1156382 against
0.1155716 at Delta=0.1; 9.5% low before), and one or two central copies of
the lead change S-S and S-N by less than 2e-4. At the base of the branch,
66e059f4, six of its nine tests fail: the mirror at the three voltages
(S-N 0.10422 against 0.10649 at V=0.07), the Andreev slope (9.5e-2 low),
and the central copies (3.5e-2 for S-S, 4.9e-2 for S-N); the chain against
the dense and the jax against numba agree there too, as the two routes of
the same read. The superconducting tip of the guide moves by 3% to 7% (below),
and with a superconducting central cell under a normal left lead the
current now includes what the pairing of that cell takes. The text below
is the record of the sweep, before the decision.

The current is the trace Re sum_n Tr{[G^r Sigma_L^< + G^< Sigma_L^a] tauz}
of the left lead self-energy, so it is the current through the bond between
the rest of the left lead and its last explicit cell L0, one cell before the
weak link (and one more per central cell, which sits at the left potential).
With a fixed pairing the charge of the BdG Hamiltonian is not conserved on a
superconducting cell: the pairing takes part of the quasiparticle current
into the condensate. So when the left lead is superconducting the current
read there misses what the pairing of L0, and of every central cell, takes,
while the current that the bias drives is the one at the weak link. A normal
left lead has no such term, and the current is right there.

Reproduction: N-S and S-N chains, Delta on the superconducting side,
`set_coupling(0.3)`, delta=1e-5, the slope I/V at V=1e-3 (`fixed_nmax=8`,
`quadrature="fixed"`), against the Andreev conductance `HT.didv(energy=1e-4)`
of the same junction, which is the same for N-S and S-N by the mirror:

| Delta | Andreev | N-S | S-N | S-N, one central cell copy of S |
|---|---|---|---|---|
| 0.1 | 0.1155716 | +5.7e-4 | -9.5e-2 | -1.8e-1 |
| 0.05 | 0.1214024 | +1.2e-3 | -4.8e-2 | -9.4e-2 |
| 0.025 | 0.1244285 | +2.6e-3 | -2.2e-2 | -4.6e-2 |

The S-N to N-S ratio is exp(-(n+1) Delta/t) for n central cells to about
1e-4 (0.95125, 0.90487, 0.86076 against 0.95123, 0.90484, 0.86071 at
Delta=0.05), the decay of a quasiparticle current over n+1 cells of a
superconductor of coherence length t/Delta. Above the gap, V=0.5, the two
differ by 2.1e-3. On SC-SC chains (Delta=0.1, the right coupling 0.5,
V=0.15, delta=1e-4, nmax=12) every superconducting cell added at the left
lowers the current by 3.6%: 0.2101349, 0.2027396, 0.1952011 for 0, 1, 2
central cells that are copies of the lead, a junction that does not change.
The current at the weak link (below) is 0.2190264 for all three, to every
printed digit, so the default two-block junction is 4.2% low there. At
0d6dba4a, before 1, S-N at Delta=0.05 was the same 4.77% low (0.1156128
against N-S 0.1215410).

Oracle: the current at the weak link itself, Tr{tauz (H_LR G^<_RL - G^<_LR
H_RL)} summed over the sidebands of the blocks left of the AC bond, from the
dense Floquet inversion. It is twice the code's integrand where the left
lead is normal (0.24309 against 0.12154 at both nodes run), it is the same
for N-S and S-N with any number of central cells (half of it 0.1215476 in
all four cases, the mirror symmetry exact), and it equals the code's
integrand minus half of sum_n Tr{tauz [h_ii, G^<_ii]} over the same blocks,
the charge the pairing takes, to 6e-6 (the bath of 1).

Options:
- (a) read the current at the weak link: add -(1/2) sum_n Tr{tauz [h_00,
  G^<_00(n)]} to the integrand of the chain kernels, whose diagonal G^< of
  block 0 is already computed, and the same over every block left of the AC
  bond in the dense inversion. The S-N, N-S and central-cell checks above
  are the tests it would need.
- (b) read the current at the normal lead when there is one; this leaves
  SC-SC junctions and a superconducting tip as they are.
- (c) keep the code and document that the current of a superconducting left
  lead is the one one cell inside it.

What moves with (a): every Keldysh current of a junction or LocalProbe whose
left lead (the probe of a LocalProbe) is superconducting, by about Delta/t
per superconducting cell, so the SC-SC MAR currents, `didv(temp=...)` on such
junctions, the finite-temperature kappa, and the superconducting tip of
`documentation/guide/transport.md`. `tests/keldysh` passes with a 5%
tolerance in its Andreev checks, which is why it did not show.

## 7. bug, medium: `keldyshtk/current.py` (`_dense_floquet_integrand`, the bath on the central blocks)

Status: fixed in 0d065f37, found by the Fable review of 647a7d28.

647a7d28 put the bath i*delta, with its lesser part 2i*delta*f(e), on every
block of the dense inversion. On the two lead cells it stands for the
leads, but a central block sits at the potential of the left lead, so there
it is a third terminal at that potential, whose error grows as delta/c with
the coupling c of the contacts. Now the central blocks carry no broadening,
neither i*delta nor its lesser part, as the S-matrix path of a LocalProbe.

Reproduction (Fable, `fable_runs/wl.py`, section 5): a dot detuned by
eps*tauz between normal chains, V=0.3, nmax=3, against the static bias
Landauer reference at delta=1e-8; relative errors with the bath on every
block (647a7d28), on the lead cells only (this fix), and on none, read at
the biased bond and, for the first two, at the left lead as the code did
before 6:

| eps | c | delta | every block, bond | every block, lead read | lead cells, bond | lead cells, lead read | none, bond |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.1 | 1e-3 | +8.17e-3 | -2.84e-3 | -9.06e-4 | -1.91e-3 | +8.71e-4 |
| 0.5 | 0.02 | 1e-3 | +4.89e-2 | -2.21e-3 | -9.98e-4 | -2.00e-3 | +9.66e-4 |
| 0.05 | 0.1 | 1e-3 | +3.57e-3 | -7.39e-3 | -3.95e-4 | -1.40e-3 | +3.73e-4 |
| 0.05 | 0.02 | 1e-3 | +4.11e-2 | -9.55e-3 | -8.33e-4 | -1.83e-3 | +7.74e-4 |

Each error is linear in delta (the same at delta=1e-4 times 0.1). The bath of
the central block alone, read at the bond, is 1e-2 of the current at c=0.1
and 5e-2 at c=0.02, so delta/c. `tests/keldysh/test_floquet_central_
broadening.py` (eps=0.05, c=0.1, delta=1e-3, within 2e-3 of the reference)
fails at the base of the branch with 7.39e-3. The scaling test of
`test_normal_junction_gauge_invariance.py` now runs with a fixed quadrature
and nmax, since the residual, 1.9e-3 at delta=1e-3 read at the lead and
9e-4 at the bond, is below the 1e-3 of the adaptive quadrature. Known and
not tested: a central state coupled to nothing is now singular where a
quasienergy lands on its level (`LinAlgError`, `fable_runs/wl4.py`), and an
S-dot-S junction at c=0.02 is not converged in the panels of the fixed
quadrature.

Decided on 1 December 2026 for the first of the two: the dense inversion
adds a regulator i 1e-12 on the central blocks (`_CENTRAL_REGULATOR`), with
no lesser part. A state coupled to nothing then has a retarded Green's
function of 1/(i 1e-12) on its level and no lesser one, so it carries no
current; on a state coupled to the leads it is an empty bath of rate
1e-12. `tests/keldysh/test_floquet_central_regulator.py` checks both. The
spinful Nambu chain in the normal state splits into the two sectors
(c_up, c^dag_dn) and (c_dn, -c^dag_up), related by the spin flip, so each
carries half of the current. With the second sector of a dot at level
0.05 cut from both leads, the integrand at the quasienergy 0.05, on the
level of the cut sector, is finite and half of the integrand of the dot
with both sectors coupled, to the last bit (0.5432 against 1.0864, and
the same at 0.05+1e-13 and at 0.093); it raised `LinAlgError` before. The
whole current with the cut sector is 0.5 of the full one. On the dot of
`test_floquet_central_broadening.py` (c=0.1, delta=1e-3, V=0.3, fixed
quadrature, nmax=3), the current with the regulator and with it set to
zero is 0.318209496 in both, a relative difference of 7.1e-12. `tests/keldysh`:
172 passed.

## Candidates, seen by reading or run only in part

- `symmetrytk/pointgroup.py:71` (`spin_matrix`): the spin rotation is built
  from `as_rotvec`, whose angle is folded into [0, pi], so an operation of
  angle above pi gets minus the spin matrix of the power it stands for.
  Run: D(C3) = diag(0.5+0.866i, 0.5-0.866i), while D(C3)^2 =
  diag(-0.5-0.866i, -0.5+0.866i). The same holds for C4^3, C6^4 and C6^5, which
  `_candidate_operations` names that way. `compile_symmetry` and the
  Wannier averaging do not see the sign (P H P^dagger), and `chern_mod_n`
  builds only rotations of angle 2 pi/n. Run after the sweep, on a spinful
  triangular lattice (Rashba 0.3, exchange 0.4 along z) and on a spinful
  honeycomb lattice with Kane-Mele 0.05 added, C3 about a site, at Gamma,
  K and K' (nocc=1 and 2 on the triangular lattice, 2 on the honeycomb): for the operation of angle 2 pi/3,
  `symmetry_eigenvalues` gives the eigenvalues of the explicit SU(2)
  rotation exp(-i pi sz/3) to four digits everywhere, and the explicit P
  commutes with H(k) to 1.5e-15. For the operation of angle 4 pi/3 it gives
  the eigenvalues of the rotation by -2 pi/3, 0.5-0.866i at Gamma on the
  triangular lattice where the explicit exp(-i 2 pi sz/3) gives
  -0.5+0.866i, minus the square of the C3 eigenvalue 0.5+0.866i. That is
  the other lift of the same 3x3 matrix, so it is a convention and not a
  wrong value: an operation given as a matrix does not fix the sign. The
  same run shows that at exactly pi the sign follows the roundoff of the
  matrix: C2 built from the rotation vector, as diag(-1,-1,1), as C4 C4 or
  as C6^3 gives D = diag(-i, i), as C6^-3 or C4^-2 gives diag(i, -i), so
  the labels +i and -i of the bands would swap (seen on the spin matrix, not
  run through `symmetry_eigenvalues`). `close_group` of C3 closes to 3
  elements on both lattices, and the spin matrices of the group close up
  to a sign. No routine of the library is affected: `chern_mod_n` and the
  parity use `rotation_operation`, of angle 2 pi/n, and the C2 product of
  the Chern number modulo 2 does not see a sign common to all its momenta.
  `rotation_operation(n)` gives D = exp(-i pi sz/n) for n = 2, 3, 4, 6 and
  the inverse for -n, so its C2 is -i sz, stable. P enters linearly in two
  places, both checked: the Wannier induced matrix D(R,k) = W^dagger P W is
  used only as D H D^dagger, and `topologicalsector.mirror_operator` takes
  the mirror z -> -z, whose proper part is the exact matrix diag(-1,-1,1),
  a rotation by exactly pi. It gets -i sz on scipy 1.18, the sign its
  docstring states, and `tests/topology/test_spin_mirror_chern.py` asserts
  C_M = -C_s, so a change of the axis convention of `as_rotvec` would
  show there. `tests/symmetry/test_pointgroup.py`,
  `tests/topology/test_symmetry_eigenvalues.py`, `test_spin_mirror_chern.py`,
  `test_z2_3d.py` and `tests/wannier/test_symmetry_wannierization.py`: 85
  passed. So nothing was changed in the code; the convention is now written
  in the docstrings of `spin_matrix` and `symmetry_eigenvalues`, with the
  advice to use the rotations of `rotation_operation` for labels with a
  fixed sign. Left to the maintainer: whether the sign at exactly pi should
  be made deterministic (for instance the axis with a positive first
  nonzero component), which would change nothing for the rotations the
  library builds. Settled on 1 December 2026, by the rule that a
  convention is deterministic: at an angle within 1e-6 of pi, the
  orthogonality tolerance of `SymmetryOperation`, `spin_matrix` takes the
  axis with its first nonzero component (above 1e-6) positive. Flipping
  the axis alone is what changes the lift, -i n.sigma against +i n.sigma;
  flipping the axis and the angle together gives the same SU(2) matrix. C2
  about z now gives -i sz built as the rotation vector about z or about -z,
  as diag(-1,-1,1), as C4 C4, C4^-2, C6^3 and C6^-3, where C4^-2 and
  C6^-3 gave +i sz before; in-plane and tilted C2 axes give the same
  matrix for both signs of the axis, and the mirror z -> -z keeps -i sz
  (`tests/symmetry/test_spin_matrix_at_pi.py`). Of the operations the
  library builds, two change. `find_point_group` on the spinful
  triangular lattice finds a C2 about the in-plane axis (-0.5, 0.866, 0),
  which gave +i n.sigma and now gives -i n.sigma, with the axis
  (0.5, -0.866, 0); its two `symmetry_eigenvalues` labels swap, and
  P H P^dagger does not change. And `rotation_operation(-2)` gave +i sz
  and now gives -i sz, the matrix of `rotation_operation(2)`; no routine
  builds it. The 11 detected and 16 closed operations of the square
  lattice, the 7 and 8 of the honeycomb lattice and the other 16 and 23 of
  the triangular lattice keep their spin matrix, those at pi to 2e-16.
  Away from pi nothing changes.
- Finding 6 was measured on Heterostructures only in this sweep; the Fable
  review then measured the identity on a LocalProbe with a superconducting
  tip (3e-15) and the shift of its conductance, see the next section.
- `chitk/chiAB.py`, the grid route, `q=None` given to `chiAB_q` directly
  crashed before 71a0dcc6 and is now q=0, as the triangle route already
  read it.

## The values of the guide on the superconducting tip

`documentation/guide/transport.md`, the paragraph of
`transport_stmtip.png`, after 647a7d28 (delta=1e-3, the snippet's
settings): the largest conductance peak, 1.98 at eV=0.2, is 1.9926 and holds;
kappa 1.92 at eV about 0.13 is 1.891 at eV=0.1375 and moved; kappa 0.34 at
2 Delta is 0.3365 and holds. The peak 0.75 at eV=Delta, the range 0.07 to
0.41 between the peaks, 0.26 at eV=0.4 and kappa 0.99 to 1.02 above
eV=0.22 were not rerun. The repair of 6 moves the figure again: the Fable
review measured the conductance of the tip (delta=1e-3, T=0.3, fixed nmax)
read at the bond against the read at the lead, a ratio of 1.0730 at
eV=0.1375, 1.0725 at 0.2, 1.0504 at 0.25 and 1.0261 at 0.4, so the peak of
1.98 at 2 Delta is about 2.14 now. Every value of that paragraph is stale
until `documentation/figures/transport_stmtip.py` is run again (25 minutes
on four cores), which was not done tonight.

Recomputed on 1 December at 94f15327, with the figure and the guide updated
in the same commit. The script took 5.5 minutes on four cores, against 25
the time before, and it no longer warns that the sidebands at eV=0.101 did
not converge by `nmax_max=60`. Old and new values of the paragraph:

| quoted | before | now |
|---|---|---|
| largest peak, eV=0.2 | 1.98 | 2.14 (2.136288) |
| peak at eV=Delta | 0.75 | 0.83 (0.830486) |
| between the peaks | 0.07 to 0.41 | 0.08 to 0.45 (0.076209 at 0.115, 0.446172 at 0.1825) |
| at eV=0.4 | 0.26 | 0.27 (0.268919) |
| half width of the peak | about 0.008 | about 0.008 (FWHM 0.0157) |
| kappa above eV=0.22 | 0.99 to 1.02 | 0.99 to 1.02 (0.991299 to 1.018800) |
| largest kappa below 2 Delta | 1.92 at eV about 0.13 | 1.88 (1.883512 at 0.1375, 1.881057 at 0.13) |
| kappa at 2 Delta | 0.34 | 0.31 (0.309804) |
| run time | about 20 minutes | about 5 minutes |

The peak moved by 1.077, against the 1.0725 of the review at fixed nmax.
The convergence sentences of the section were rerun on the same grid, one
voltage per call. `tol=2e-3`, `nmax_max=40` differs from the figure by at
most 0.11% in G (eV=0.204) and 0.02% in kappa (eV=0.34), so the guide now
says less than 0.2%, where it said 0.5%. `tol=5e-2`, `nmax_max=12` gives
exactly the values of `tol=2e-3` at every voltage and `get_kappa` never
raised, so the old sentences (G 7% low at eV=0.25, kappa up to 6 in the
gap, eV=0.2725 at half its value at `tol=2e-3`) no longer hold and are
replaced by one that says so. A likely reason, not checked: since the
quadrature tolerance is min(1e-3, tol), a loose `tol` changes only the
sideband loop, and from Delta up it stops at the same nmax for both. "The
snippet takes about a minute" was not rerun.

## Seen and left

Five tests of `tests/chi` fail on the workstation at 0d6dba4a as on the tree
of the fixes, so none of them comes from this sweep: `test_magnon_bands.py::
test_magnon_bands_matches_direct_kernel_poles` (get_magnon_bands finds 10
poles on the island, the direct `rpa_kernel_poles_ops` call 4, which looks
like the temperature of the mean field that `magnon_bands` passes and the
test does not; not checked), three cases of `test_pairchi_gpu.py` (the jax
kernel on the CPU against numba, 6e-9 to 8e-9 against a tolerance of 1e-10
relative) and `test_spinchi_rotation.py::
test_spinchi_full_is_rotationally_symmetric[True]` (1e-5 against its
tolerance). Not investigated in this sweep. Traced on 1 December 2026, with
nothing in `src/` changed: all five come from the fractional charge of the
normal-state mean field (17743041), which puts the island and the doped chain
on a level partly filled at T=1e-7. The magnon test now passes the loop
temperature to the direct call, the rotation test runs at filling 1/3, and the
`test_pairchi_gpu` cases are bounded by the roundoff of the eigensolvers.
`overnight_2026_12_01.md`, "Open after the night", has the numbers.

## Checked and consistent

Every item below was run on the workstation, at 0d6dba4a or on the tree of
the fixes where it says so.

- `keldyshtk/boundary.py` is reached by nothing: no module of `src/`, no test,
  no example and no notebook imports it. `current_jax.py` is reached only by
  its test and its benchmark example.
- The RGF chain path on leads whose `inter` is not Hermitian, which no test
  had: a chain with a two-site cell (onsite 0.3 on one site, shifted by
  -0.8), V=0.3 and -0.3, against the static bias Landauer reference, 3.0e-4
  and 2.2e-3 (the second within the drift of 1); a spinful chain with Rashba
  0.3 and exchange (0.2,0,0.1), 4.6e-4 at both signs, with I(-V) = -I(V) to
  every printed digit.
- The quasienergy quadrature: its absolute floor `epsabs=1.49e-8` against
  the fixed rule with panels of 2e-4 and 24 nodes, SC-SC chain, Delta=0.1,
  delta=1e-4, nmax=16: relative errors 1.7e-9, 8.5e-9, 3.5e-7 for currents
  of 1.7e-5, 3.3e-6, 3.4e-6 (c=0.1 V=0.07, c=0.05 V=0.07, c=0.05 V=0.045).
  A current below about 1e-8 would be limited by the floor; none was run.
  `quadrature="fixed"`, `"adaptive"` and `"adaptive_scipy"` agree to 1e-5 on
  the two-site chain at every nmax.
- `simplexchi`: the triangle against the converged grid on a spinful chain
  with Rashba and exchange, A="sx", B="sy", q=0.13, T=0.05, delta=0.1, in the
  modes matrix, diagonal and trace: 7.4e-5 at nk=300 against a largest entry
  of 0.30 (grid at nk=6000). A scalar q and a q of one component give the
  same. On a spinful diamond magnet in 3D (exchange (0.1,0.25,0.3),
  q=(0.13,0.31,0.07), T=0.15, delta=0.2), A=B="sz" converges at second order
  to the grid (absolute error 1.8e-2, 5.2e-3, 2.2e-3 at nk=6, 10, 14 on
  entries of 0.37); A="sx", B="sz", whose entries are 5e-3 to 2.6e-2, has
  absolute errors of the same 1e-3, so the relative error of the small
  entries is large at these meshes, as the mesh error is set by the largest
  response and not by each entry. nk = 1, 2, 3 run, a sparse Hamiltonian gives
  the dense result to the last bit.
- `responsewinding`: on the magnet of `tests/chi/test_response_winding.py`
  at nq=8, nz=6, shift (0.03,0.07), the windows [4.0,4.964] and
  [4.964,6.687] give 0.995394 and -0.993468, whose sum 0.0019 is the window
  [4.0,6.687] (1.3e-5) to the error of the mesh; the count of
  `full_output` is 1 to 2e-5 at every q of the lower window.
- `pointgroup.py` lines 1-230: the spin matrices of C2, C3, C4, C6 about z
  satisfy D^n = -1, D(C4)^2 = D(C2) and D(C6)^3 = D(C2), for C2 built from
  the rotation, from the exact matrix diag(-1,-1,1), as C4@C4 and as C6^3,
  the last three with a roundoff of 1e-16 in the matrix. `chern_mod_n` with
  n=4 and n=2 on a spinful QWZ model with C4 and one occupied band gives
  3, 1, 0 (mod 4) for get_chern -1, +1, 0, and 0 on a trivial Rashba-exchange
  square lattice.

## Not covered

The Wannier code and the GPU paths, as the task said. `floquet.py` was read
and run only through the dense inversion. The finite-temperature Keldysh
path ran after the fix of 1 only through `tests/keldysh` (158 passed). `kernelchern.py` beyond its channel
registry. `simplexchi` at T=0 and delta=0 in 3D off q=0.
