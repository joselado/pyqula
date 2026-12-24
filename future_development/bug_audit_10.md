# The tenth sweep: the Andreev ratio kappa, 29 November 2026

One area, reviewed by running: `transporttk/kappa.py` (all of it; the ninth
sweep had left its second half, `generate_HT` and the finite-temperature path,
unread), `transporttk/kappa_jax.py` (run on the CPU against the numpy path,
jax 0.11.1), and its callers (`Heterostructure.get_kappa`,
`LocalProbe.get_kappa`, `DualLocalProbe`, `Embedding.get_kappa`). Every
finding has a reproduction and an oracle. The scripts lived in the session
scratchpad and are not kept; each case below is stated with its inputs so it
can be rebuilt. HEAD was e778d439 for the whole run. The same evening every
finding was fixed, one commit each; each section opens with its status, and
the user-visible changes are listed at the end.

Finding 77 of `bug_audit_9.md` holds: `Embedding.get_kappa(T=0.02,
delta=1e-3)` on the s-wave chain gives 1.106571, as `LocalProbe.get_kappa`,
at nsuper=1 and 2.

## 1. bug, high: `transporttk/kappa.py:159-165` (`generate_HT`, Heterostructure branch)

Status: fixed in 6fe17afc. The superconducting branch is a copy of the
junction, and the normal branch is the copy with the electron-hole entries
of every block set to zero (leads, central part, couplings, `Hl`/`Hr`); a 2D
junction gets a generator that reads the coupling of the branch, since the
one it carries reads the original. Every row of the table now gives the
`didv` of `ht`, and `get_kappa(E=0,T=0.3)` is 2.3622, 2.1563, 2.9547 for
no, one and three barrier cells (after 8). The central.py island gives
2.0467 at T=0.01 and 7.79 at T=0.3, where its normal conductance saturates
(exponent 0.084): `set_coupling` scales both contacts there, so both
exponents are twice those of a single contact (3.99 and 1.95 at T=0.01).
A junction whose pairing sits in
a function set on the object raises `NotImplementedError` on its normal
branch: the `get_selfenergy` of the 1D-to-2D build, whose `get_kappa` raised
until 24 December 2026 (it works since then, `bug_audit_15.md`), and the `H.get_gf` of a `LocalProbe` used directly (a
`DualLocalProbe` is how `Embedding.get_kappa` gives the normal one).
`Heterostructure.copy()` of a 2D junction kept a generator
(`transporttk/builder.py`, `create_generator`) that read the coupling of
the original, so `set_coupling` on the copy did nothing to its `didv`;
fixed in c6311cb2. The generator was a closure over the junction it was
built for, and a deepcopy keeps a function as it is, so the copy and
`with_delta` shared it. `Heterostructure.generate(k)` is now a method,
`builder.junction_at_k`, that builds the 1D junction from the `Hl`, `Hr`
and `central_hamiltonians` of the object it is called on, with its
`delta` and coupling scales. The wrapper in `generate_HT` is gone: the
normal branch removes the pairing from those Hamiltonians of the copy.
Square lattice, onsite 0.4 on the right lead, E=0.5, nk=4 grid: the copy
set to c=0.2 gives 0.080363 (a fresh junction at 0.2), the original at
0.7 keeps 0.571590; before, both gave 0.571590.
`tests/transport/test_2d_junction_copy.py` fails on the old tree in all
four tests. A 2D N-S junction with a central barrier (onsite 2.5) gives
the didv of the same junction built without pairing on its normal branch
at c=0.2 and 0.4, to every printed digit. This changes one behaviour: an
edit of `ht.Hl`, `ht.Hr` or `ht.central_hamiltonians` after `build` now
reaches the k-slices, and an edit of the lead object passed to `build`
does not, since `build` stores copies. `with_delta` stays a shallow copy,
so it shares `Hl`, `Hr`, `central_hamiltonians`, `build_kwargs` and the
1D blocks with the original, and an in-place edit of `with_delta(...).Hl`
reaches the original. Its two callers do not edit: `kappa.py` calls it on
the two branches, which are deep copies, and `smatrix.py` only reads. A
deep copy there would copy the leads at every call with a new `delta`, so
it is recorded in the docstring and not changed.

A review of c6311cb2 found two more gaps, fixed in 142dc125. The normal
branch removed the pairing from `Hl`, `Hr` and the central Hamiltonians
but not from the coupling matrices given to `build` (`right_coupling=`,
`left_coupling=`), which the deleted wrapper had cleaned with every block
of the slice: a 2D N-S junction with a `right_coupling` with electron-hole
entries gave a normal-branch dI/dV 0.29 off the junction built without
pairing in the review's case, and 0.379693 against 0.371603 in the case
of the test. `_remove_junction_pairing`
now cleans them in `build_kwargs` too. And the slices carried only `delta`
and the coupling scales, so `extra_delta_*` and the model selfenergy
(`use_minimal_selfenergy`, `minimal_selfenergy_gamma`) set on a 2D junction
did nothing; this predates c6311cb2. `builder.slice_settings` lists every
setting of the object that the selfenergies and the Green's functions of a
1D junction read, and `junction_at_k` copies them. The interpolated
selfenergy is among them, and a slice with it raises as a 1D junction
does ("not maintained anymore"). `tests/transport/test_2d_junction_slices.py`
checks a 2D junction against the k-average of 1D junctions built by hand
(central part with extra broadenings, the model selfenergy, two central
cells with `coupling=` and `scale_left_coupling=`), the coupling matrix
with pairing, and pairing only in the central part. The first three fail
on the tree before 142dc125; the last two, coverage the review asked for,
pass there too.

`generate_HT` rebuilds the junction as `build(f(ht.Hl), f(ht.Hr))` and copies
only `delta`. It drops the central region, `extra_delta_*`, the self-energy
override of the 1D-to-2D build (where `ht.Hr` is the k=0 slice) and the whole
`transporttk/central.py` junction. So `get_kappa` of any junction but a bare
two-lead contact is the kappa of the bare contact, although `central.py` and
`documentation/guide/transport.md` say `get_kappa` works there.

Oracle: `generate_HT(ht,SC=True)` must give the `didv` of `ht` (E=0.05, c=0.3).

| junction | didv of ht | didv after generate_HT |
|---|---|---|
| N-S, no central region (control) | 0.153797 | 0.153797 |
| N-B-S, onsite -1.5 barrier | 0.027271 | 0.153797 |
| N-BBB-S | 1.076447 | 0.153797 |
| `extra_delta_right=1e-2` | 0.234785 | 0.153797 |
| 1D chain to 2D square superconductor | 0.0725868 | 3.75e-5 |
| central.py, 6-site island to SC lead, E=0.02 | 2.42638 | 0.120387 |

`get_kappa(E=0,T=0.3)` is 2.358626 for no barrier, one and three barrier cells.

Suggested fix: the SC branch is `ht.copy()`; the normal branch removes the
pairing from every block the junction holds (leads, central part, couplings),
and a junction it cannot rebuild (the overridden self-energy of the 1D-2D
build) raises instead of being simplified.

## 2. bug, high: `transporttk/kappa.py:136-141` (the jax path drops keywords)

Status: fixed in 9d37d5f9. The jax path is taken only when the keywords are
among `energy`, `T`, `delta`, `method` "auto"/"smatrix" and `component=None`;
a `delta` that differs from the probe's own is applied to both branches with
`with_delta`, as `didv(delta=)` does (`Embedding.get_kappa` passes the delta
it built the probe with, so it keeps its warm cache and the jax path). A
finite `temp` is dispatched in `get_kappa_ratio`, so `DualLocalProbe` and
`Embedding.get_kappa` get it; `Heterostructure.get_kappa` and
`LocalProbe.get_kappa` call it instead of repeating the dispatch.
`lp.get_kappa(delta=1e-2)` is 1.296601 (= `LocalProbe(delta=1e-2)`),
`delta=1e-5` 2.075880, `component="hole"` raises (see 10), and
`Embedding.get_kappa(T=0.02,delta=1e-3,temp=0.05)` and
`DualLocalProbe.get_kappa(temp=0.05)` are 1.022029 (=
`LocalProbe.get_kappa(temp=0.05)`; 1.021814 before 7 and 8). Giving both
`energy` and `energies` with a finite `temp` now raises, as at zero
temperature.

`get_kappa_ratio` passes only `energy` and `T` to `get_kappa_ratio_jax`, so
`delta=`, `temp=` (which reaches it through `DualLocalProbe` and
`Embedding.get_kappa`), `method=` and `component=` are ignored in silence.
Oracle: the same call with the jax path off, and `LocalProbe(h,delta=X)`.
s-wave chain, Delta=0.1, T=0.2, E=0.05: `lp.get_kappa(delta=1e-2)` gives
1.844460, against 1.295078 (secant) and 1.296601 (`LocalProbe(delta=1e-2)`);
`delta=1e-5` gives 1.844460 against 2.075512; `component="hole"` gives
1.844460 too. `Embedding.get_kappa(T=0.02,delta=1e-3,temp=0.05)` returns the
T=0 value 1.106571, and 1.021814 (= `LocalProbe.get_kappa(temp=0.05)`) with
the jax path off; `DualLocalProbe.get_kappa(temp=0.05)` the same.

Suggested fix: take the jax path only when nothing but `energy` and `T` is
given, or apply `delta` and route `temp` before it.

## 3. bug, medium: `transporttk/thermaldidv.py:83` (the finite-T step `dv`)

Status: fixed in 3c9ed7ba. An explicit `dv` is kept; the default is still
clamped to 0.1*temp, and then the `tol` of the current is multiplied by
dv/dv_default, which keeps the error of G where the default step has it
(`tol*dv/|V|` would reach about 1e-8 here, the floor of the quasienergy
integral). G(temp=1e-3, tol=1e-4) is 0.649023 (3.7 s against 1.9 s), and
kappa(temp=1e-3, `selfenergy_method="direct"`, tol=1e-4) 0.854868 (9 s
against 6 s), with the default shared AAA 0.854874.

At finite temperature `dv=min(dv,0.1*temp)` overrides an explicit `dv=` too.
At temp=1e-3 the finite difference runs over 1e-4, which the `tol` of the
current integral does not resolve, and the secant of kappa amplifies it about
5 times. SC-SC chain, Delta=0.3, E=0.9: G(temp=0, c=0.33) = 0.649024,
G(temp=1e-3, tol=1e-4) = 0.635297, G(temp=1e-3, tol=1e-6) = 0.649007;
kappa(temp=0) = 0.854810, kappa(temp=1e-3, `selfenergy_method="direct"`,
tol=1e-4) = 0.795011, with the default shared AAA 0.854919. Oracle: temp to 0,
since temp/Delta is 3e-3.

Suggested fix: honour an explicit `dv`, and when clamping tighten the
tolerance of the current to about `tol*dv/|V|`, or warn.

## 4. bug, medium: `transporttk/kappa.py:109` (`_with_shared_selfenergy` window)

Status: fixed in 428e8b69. The window is max|e| over `energies`, or `|energy|`;
`get_kappa_ratio(energies=[0.9])` is 0.854950, the value of `energy=0.9`.

With `selfenergy_method="aaa"` and `energies=[...]` the shared AAA window is
sized from `kwargs["energy"]`, 0 by default, not from `energies`: the fit
covers [-0.007,0.007] and is extrapolated to [-1.8,2.7]. A warning fires once,
and the wrong number is returned. SC-SC chain, Delta=0.3, T=0.3, E=0.9:
`get_kappa_ratio(energies=[0.9])` = 1.06032, `energy=0.9` = 0.854950,
`selfenergy_method="direct"` = 0.854786.

Suggested fix: `max(|e|)` over `energies`, as `_shared_selfenergy_for_branch`
already does.

## 5. bug, medium: `transporttk/kappa.py:166-171` (`LocalProbe` with a warm `reuse_gf` cache)

Status: fixed in 3abff81a. Both branches of a probe start with empty `gf`
and `_selfenergy_cache`; the warm probe gives the cold 0.329772 and
2.159737.

`generate_HT` deep-copies the probe with its Green's function cache. With
`reuse_gf=True` and a warm cache, the normal branch reuses the superconducting
Green's function and kappa is exactly 1. Delta=0.1, T=0.3, E=0.05: the normal
didv is 0.329772 cold and 0.043374 warm, and `get_kappa` 2.159737 cold and
1.000000 warm. `Embedding.get_kappa` builds a fresh probe and is not affected.

Suggested fix: reset `gf` and `_selfenergy_cache` of the copy.

## 6. optimization, medium: `transporttk/kappa_jax.py:138-141` (`_reference_G` cache key)

Status: done in bd1bdf6e. `LocalProbe.selfenergy_key` builds the key for
the lookup and for the seed, so one sample solve per branch, 2 per
`get_kappa`, as the secant. The maintainer decided to keep the jax path as
the default where it applies. One core, process time, interleaved runs,
after the jit, on the tree after this commit: chain, 21 energies, jax 0.52
s, secant 0.74 s (1.4x); 2D d-wave, 2 energies, jax 0.56 s, secant 0.59 s
(1.05x). Re-measured on the tree after 10: 0.57 s against 0.80 s (1.4x),
and 0.58 s against 0.59 s (1.02x). These replace the 1.25x of the
`kappa_jax` docstring and the 3.7x of the comment in `get_kappa_ratio`.

The seeded key of lead 1 is `(energy,1,delta,None)`, while
`LocalProbe.get_selfenergy` appends `self.i`, so the lookup misses and the
sample Green's function is solved again: 4 solves per jax `get_kappa` against
2 for the secant. One core, process time: s-wave chain, 21 energies: secant
0.842 s, jax 0.627 s, jax with the key fixed 0.603 s; 2D d-wave square
(`localprobe_kappa_2D` example, delta=1e-2), 2 energies: secant 0.62 s, jax
1.15 s, fixed 0.60 s (1.93x from the fix). The docstrings claim 1.25x and
about 3.7x; both are stale. Even fixed, the jax path is at most 1.39x the
secant, so whether to keep it is a decision.

## 7. bug, low: `transporttk/didv.py` `didv_BdG` (G = N - Ree + Reh), and `kappa_jax.py:174`

Status: fixed in 5af70ac5. `didv_BdG` and the jax tail compute G = 2 Reh +
Te (`didv.btk_probabilities`), with t_e the electron rows of the
transmission into the normal lead (`s[0][1]` or, when the normal lead is the
right one, `s[1][0]`), and `component="electron"` is Te. It equals the old
G to 1e-8 wherever G > 1e-11 on N-S, S-N, N-BB-S, N-B-S at the default
delta and with `extra_delta_central`, the central.py island and two
LocalProbes; the electron component moves there by the 2e-15 roundoff of
the old subtraction. The cross-check of `kappa_jax` is relative (atol=0).
At delta=1e-12, T=1e-4: G=3.913e-16 and kappa 1.9997.

Deep in the gap G ~ T^4 comes from cancelling terms of order one, so below
about 1e-13 it is roundoff, and the cross-check of kappa_jax with
`atol=1e-10` checks nothing once G < 1e-10. Seen only at a small broadening,
delta below about 1e-9; at the default 1e-6 the Dynes term hides it. Delta=0.3,
delta=1e-12, E=0: T=3e-4 gives G=3.27e-14, 2Reh=3.17e-14, kappa 1.937; T=1e-4
gives G=1.96e-16, 2Reh=3.91e-16, kappa 4.0006, where the Andreev value is 2.
A prototype, G = 2Reh + Tr(t_e t_e^dag) with t_e the electron rows of
`s[0][1]`, equals the library value wherever G > 1e-11 and gives the exponent
3.9994 at T=1e-4.

## 8. bug, low: `transporttk/kappa.py:40` and `:203` (secant window)

Status: fixed in ca262ec7. Both secants take `secant_couplings(T)` =
T*exp(+-0.1), the same width; the errors are the ones of the centred window
quoted below. The jax and the secant kappa of a LocalProbe (Delta=0.1,
T=0.2, E=0.05) now differ by 2.7e-4, against 2.8e-3. Every kappa from the
secant moves by this bias, at most about 1e-2. The superconducting tip of
`documentation/guide/transport.md` was recomputed in 64cd8ccf with
`documentation/figures/transport_stmtip.py` (25 minutes on 4 cores). Every
value the guide reads from the figure holds at its precision: kappa is
1.9187 at eV=0.1375 (1.9186 at 0.13, quoted 1.92), 0.3388 at 2 Delta
(quoted 0.34), and between 0.9916 and 1.0178 above eV=0.22 (quoted 0.99 to
1.02); the conductance is 1.9827 at 2 Delta and 0.7512 at Delta. Only the
two images changed. The convergence statements of that section (0.5%
against tol=2e-3, 7% and kappa up to 6 at tol=5e-2) were not rerun.

The window [0.9T,1.1T] is not centred in log T. Against Richardson and
jax.grad: N-S c=0.6 -1.9e-2 (T e^(+-0.1): -9.1e-3), c=0.4 -5.2e-3 (7.7e-4),
LocalProbe T=0.6 -6.2e-3 (2.5e-4); the centred window is better in 4 of 6
cases and slightly worse in 2 (8.8e-4 against 7.1e-4, 4.9e-4 against
3.2e-4). On a LocalProbe `get_kappa(energies=[e])[0]` (secant) and
`get_kappa(energy=e)` (jax) differ by this, 2.69112 against 2.69736 at T=0.6.
Keep the width: the Keldysh and finite-T paths amplify their tolerance by its
inverse.

## 9. bug, low: `heterostructures.py:187` (`Heterostructure.get_kappa` ignores the coupling)

Status: fixed in 2afa03c6, by the maintainer's decision. `set_coupling(c)`
records c, and `get_kappa()` with no `T` uses it; a junction never given a
coupling keeps 1e-2, not the scale 1 it is built with, because at full
coupling the normal conductance saturates and the ratio means nothing (N-S
chain, Delta=0.1, delta=1e-6: 2.000399 at T=1e-2, 23.627934 at T=1). After
`set_coupling(0.4)`, `get_kappa()` and `get_kappa(T=0.4)` are both 2.637892.
`self.transparency` is removed (nothing read it), and the reference page
gives the default.

With no `T` it uses a fixed 1e-2, whatever `set_coupling` gave, while
`LocalProbe.get_kappa` uses `self.T`; `self.transparency` (line 27) is unused.
After `set_coupling(0.4)`: `get_kappa()` 2.00040, `get_kappa(T=0.4)` 2.62020.

## 10. bug, low: `transporttk/kappa.py:57` (`get_power` message)

Status: fixed in fa9123ca. A conductance zero at both couplings raises a
message that says so and names the Andreev component of the normal branch;
a sign change keeps the sideband hint.

A zero conductance on the S-matrix path (`component="hole"` on the normal
branch) raises an error that blames unconverged Floquet sidebands.

## User-visible changes of the fixes

- `get_kappa` of a junction with a central region, a barrier,
  `extra_delta_*` or a central.py island is the kappa of that junction, no
  longer of the bare contact (1). The 1D lead to 2D superconductor
  junction raises `NotImplementedError` in `get_kappa`.
- `Heterostructure.get_kappa()` with no `T` takes the coupling of the last
  `set_coupling`, and 1e-2 without one (9).
- `LocalProbe.get_kappa(delta=...)`, `component=` and `method="keldysh"`
  are honoured; `component="hole"` raises with a message that says the
  normal branch has no Andreev reflection (2, 10).
- `DualLocalProbe.get_kappa(temp=...)` and `Embedding.get_kappa(temp=...)`
  are the finite-temperature kappa (2).
- The finite-temperature Keldysh `didv` keeps an explicit `dv`, and is
  slower by up to 2x at the default one, with a tighter `tol` (3).
- Every secant kappa moves by its first-order bias, at most about 1e-2 (8),
  and the BdG conductance by roundoff, visible only below G ~ 1e-13 (7).
  The kappa values quoted in `documentation/guide/transport.md` for the
  superconducting tip were recomputed and hold at their precision (8).
- `set_coupling` on a copy of a 2D junction, and the `delta` of
  `with_delta`, now reach its 1D junctions at each k; `generate` of a 1D
  junction raises `ValueError` (1). An edit of `ht.Hl`, `ht.Hr` or
  `ht.central_hamiltonians` after `build` reaches the k-slices (1).
- `extra_delta_*` and the model selfenergy set on a 2D junction reach its
  k-slices, and the normal branch of kappa removes the pairing from the
  coupling matrices given to `build` (1).

## Checked and consistent

Checked at e778d439. After the fixes the Beenakker and above-the-gap
limits, the jax.grad cross-check, the 2D N-S junction, the finite-T
reference and the temp to 0 limit were run again and still hold, moved
only by the secant bias of 8: the N-S Heterostructure is now within 7e-5,
1.0e-3, 2.1e-3, 5.5e-4 of 4/(2-tau) at c=0.05 to 0.6; the 2D N-S kappa is
2.008121 on every grid (2.008040 before); the finite-T LocalProbe kappa
1.234095 equals the reference quadrature taken at the new couplings; the
jax path is taken and agrees with Richardson to 1e-9 on the Rashba chain,
the two-site cell at i=1 and the honeycomb sample, and in the deep gap at
T=1e-3 it now agrees too (3.993282, where Richardson gave 3.967829 with the
old G).

- The Beenakker ratio 4/(2-tau), tau from the normal branch: LocalProbe on a
  bulk site (Delta=0.01, delta=1e-7, T 0.05 to 0.6) to 1e-4 for T >= 0.2;
  N-S Heterostructure c=0.05 to 0.6 to 3e-3, the secant error of 8.
- Ratio 1 above the gap (E/Delta 3, 10, 50) and exactly 1 without pairing, at
  temp 0 and 0.02.
- Finite temperature on the S-matrix paths: the temp to 0 limit (LocalProbe
  2.048756, 2.048727, 2.048755 at temp 0, 1e-3, 1e-4; N-S 2.329530,
  2.329528), LocalProbe at temp=0.02 against an independent quadrature with
  breakpoints at +-Delta (1.232139 against 1.232138), batched LocalProbe
  against DualLocalProbe.
- jax.grad against a Richardson secant to about 1e-9 (chain with Rashba and
  exchange, a two-site cell with i=1, a honeycomb 2D sample with i=1).
- `generate_HT` of a LocalProbe for `mode="surface"` and i=1.
- 2D N-S Heterostructure: the default quadrature and grids nk=50, 100, 200
  agree to 7e-6.
- AAA against direct, at the right window, to 2e-4.

## Not covered

The first-call jit cost of jax, the GPU, probe leads with several orbitals,
`DualLocalProbe` on a warm probe (read only), a finite-T SC-SC scan beyond
the point E=0.9, `keldysh_thermal_mode="convolution"`, and whether the AAA
default of the finite-T kappa is accurate in general (it was in the one tight
case run).
