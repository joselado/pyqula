# The tenth sweep: the Andreev ratio kappa, 29 November 2026

One area, reviewed by running: `transporttk/kappa.py` (all of it; the ninth
sweep had left its second half, `generate_HT` and the finite-temperature path,
unread), `transporttk/kappa_jax.py` (run on the CPU against the numpy path,
jax 0.11.1), and its callers (`Heterostructure.get_kappa`,
`LocalProbe.get_kappa`, `DualLocalProbe`, `Embedding.get_kappa`). Every
finding has a reproduction and an oracle. The scripts lived in the session
scratchpad and are not kept; each case below is stated with its inputs so it
can be rebuilt. HEAD was e778d439 for the whole run. Nothing here is fixed
yet.

Finding 77 of `bug_audit_9.md` holds: `Embedding.get_kappa(T=0.02,
delta=1e-3)` on the s-wave chain gives 1.106571, as `LocalProbe.get_kappa`,
at nsuper=1 and 2.

## 1. bug, high: `transporttk/kappa.py:159-165` (`generate_HT`, Heterostructure branch)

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

With `selfenergy_method="aaa"` and `energies=[...]` the shared AAA window is
sized from `kwargs["energy"]`, 0 by default, not from `energies`: the fit
covers [-0.007,0.007] and is extrapolated to [-1.8,2.7]. A warning fires once,
and the wrong number is returned. SC-SC chain, Delta=0.3, T=0.3, E=0.9:
`get_kappa_ratio(energies=[0.9])` = 1.06032, `energy=0.9` = 0.854950,
`selfenergy_method="direct"` = 0.854786.

Suggested fix: `max(|e|)` over `energies`, as `_shared_selfenergy_for_branch`
already does.

## 5. bug, medium: `transporttk/kappa.py:166-171` (`LocalProbe` with a warm `reuse_gf` cache)

`generate_HT` deep-copies the probe with its Green's function cache. With
`reuse_gf=True` and a warm cache, the normal branch reuses the superconducting
Green's function and kappa is exactly 1. Delta=0.1, T=0.3, E=0.05: the normal
didv is 0.329772 cold and 0.043374 warm, and `get_kappa` 2.159737 cold and
1.000000 warm. `Embedding.get_kappa` builds a fresh probe and is not affected.

Suggested fix: reset `gf` and `_selfenergy_cache` of the copy.

## 6. optimization, medium: `transporttk/kappa_jax.py:138-141` (`_reference_G` cache key)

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

The window [0.9T,1.1T] is not centred in log T. Against Richardson and
jax.grad: N-S c=0.6 -1.9e-2 (T e^(+-0.1): -9.1e-3), c=0.4 -5.2e-3 (7.7e-4),
LocalProbe T=0.6 -6.2e-3 (2.5e-4); the centred window is better in 4 of 6
cases and slightly worse in 2 (8.8e-4 against 7.1e-4, 4.9e-4 against
3.2e-4). On a LocalProbe `get_kappa(energies=[e])[0]` (secant) and
`get_kappa(energy=e)` (jax) differ by this, 2.69112 against 2.69736 at T=0.6.
Keep the width: the Keldysh and finite-T paths amplify their tolerance by its
inverse.

## 9. bug, low: `heterostructures.py:187` (`Heterostructure.get_kappa` ignores the coupling)

With no `T` it uses a fixed 1e-2, whatever `set_coupling` gave, while
`LocalProbe.get_kappa` uses `self.T`; `self.transparency` (line 27) is unused.
After `set_coupling(0.4)`: `get_kappa()` 2.00040, `get_kappa(T=0.4)` 2.62020.

## 10. bug, low: `transporttk/kappa.py:57` (`get_power` message)

A zero conductance on the S-matrix path (`component="hole"` on the normal
branch) raises an error that blames unconverged Floquet sidebands.

## Checked and consistent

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
