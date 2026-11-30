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

This record is written as the sweep goes; a section without a status is still
being checked.

## 1. bug, medium: `keldyshtk/current.py` (the broadening of the Floquet sites is an empty bath)

Status: fixed (commit below).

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
SC-SC chain moves by 1.5e-3. The distance of the N-S slope from the Andreev
conductance, 1.1e-2 at delta=1e-4 and 1.2e-3 at delta=1e-5, is the Dynes
broadening of the leads and is the same for both.

Repair (a) is the one committed, since it changes only the lesser part and
leaves every retarded quantity as it was: `SigLess` of every site gets
2i delta f(e) in both chain kernels, in the dense inversion (every block of a
sideband) and in the jax mirror `current_jax._current_integrand`.
`boundary.py`, quarantined, is not touched. Choosing (b) instead is the
maintainer's call; it moves the numbers by another O(delta).
`tests/keldysh/test_floquet_broadening_lesser.py` checks the two exact
statements on the chain path and on the dense path.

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
of more than three components raises. `tests/chi/test_chi_q_vector.py`.

## 3. optimization, low: `chitk/chiAB.py` (`chiAB` reads `integration=` in one case only)

Status: fixed in ee9fd8d6.

`chiAB_q` reads `integration=` in any case, but `chiAB` with q=None compared
it with `"triangle"` as written to decide whether the q of the mesh share one
diagonalization (`MeshEigen`). With `integration="Triangle"` the local
response was right (the same array to the last bit, square lattice, nk=6)
and diagonalized the mesh twice per q instead of once in all.
`tests/chi/test_chi_integration_case.py` counts the diagonalizations.

## 4. bug, low: `chitk/kernelchern.py` (`channel=` of the spin response kernels in one case only)

Status: fixed in b175a580.

`spin_kernel` and `spin_response_chern` read `kernel="Dyson"` in any case
but refused `channel="Raising"` with `unknown channel 'Raising'`, the same
for `spin_rpa_kernel` and `moment_rpa_kernel`. The channel names are
selectors of a formalism, as the `channel=` of the screening and of the
magnons, which the ninth sweep put on `keywords.canonical`. Oracle: the
kernel of `channel="raising"`, which `channel="Raising"` and `"RAISING"`
now give to the last bit. `tests/chi/test_spin_channel_names.py`.

## 5. documentation, low: two stale docstrings of the Keldysh code

Status: fixed with 1. `Heterostructure.get_dc_current` said that only a
junction with no explicit central region is supported; the dense Floquet
inversion has taken one since the central-region work recorded in
`documentation/keldysh_sideband_decimation_plan.md`. The header of
`keldyshtk/current_jax.py` said it is imported when a caller asks for
`method="keldysh_jax"`; no `method=` of `didv` has that name, and nothing in
the package imports the module (checked with a search over `src/`: only
`tests/keldysh/test_current_jax.py` and
`examples/transport/keldysh_jax_benchmark` import it).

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
  `quadrature="fixed"`, `"adaptive"` and `"adaptive_scipy"` agree to 2e-6 on
  the normal chain at every nmax.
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
path was not run after the fix of 1. `kernelchern.py` beyond its channel
registry. `simplexchi` at T=0 and delta=0 in 3D off q=0.
