# Bug audit 5: the KPM mean field, the density matrix and the BSE, 2026-09-25

The fifth sweep started where the lenses of the second one said they had
stopped, at four places that no sweep had run against an independent oracle:
the mean-field loop with the kernel polynomial method as its density-matrix
engine (`integration="kpm"`), every routine outside `magnetism.py` and
`scftk/kondolattice.py` that consumes a density matrix, the different code
paths that compute the same density matrix, and the Bethe-Salpeter package
`bsetk/`, which only the static scanners of the second sweep had seen. One
auditing agent per area ran real calculations against a reference that shares
no code with what it checks, a closed form, an exact diagonalization or a
construction from eigenvectors written in plain numpy, and a second agent per
area then tried to refute every finding, by re-running it and by writing a
check of its own on a different system. Every run was on the CPU, against
`dd3818e`. The reproduction scripts lived in a session scratchpad and are not
preserved here; each entry says what was run and what it printed.

| Area | What it covers |
| --- | --- |
| KPM mean field | `scftk/densitydensity_kpm.py`, `kpmtk/densitymatrix_kpm.py`, the KPM branch of `spinspin._run_anisotropic_scf`, `get_total_energy_kpm` |
| Density-matrix consumers | `vev.py`, the expectation-value methods of `hamiltonians.py`, `spectrum.py`, `spinon.py`, `entanglementtk/`, `embedding.py`, `embeddingtk/`, `topologytk/realspace.py`, `kpmtk/density.py` |
| Density-matrix backends | `densitymatrix.py` (accumulate, simultaneous, sparse, with-Fermi and local-Fermi routes and their fallbacks), `dmtk/fulldm.py`, `dmtk/fulldmjax.py` on jax's CPU backend |
| BSE | `bse.py` and `bsetk/`: the dense, iterative and quantics solvers, the gauges, the screening, the spin-flip magnons |

## Status

**Sixteen findings, all closed.** Ten were repairs, and six were decisions
the maintainer took on 25 September 2026: #1 (rotate the projection gauge
inside degenerate multiplets only), #3 and with it #2 (drop the hole-hole
block of the operator), #6 (transpose the embedding density matrix to the
full_dm convention), #8 (fix `kpmtk/density` and keep it) and #15 (remove
the embedding mean-field examples). The repairs were made by one agent per
file-disjoint group, each in its own git worktree, and each group was then
checked by a further agent that re-ran the original reproductions against
the fix and ran every new test on a `git archive` copy of the unfixed source,
where each test of a code fix fails; the decisions were carried out the same
way in a second pass on top of the first, and the verifying agents of that
pass also checked each fix on a system of their own. The whole suite on the
ten repairs (`9a54246`) collects 2113 tests and all 2113 pass; on the final
result (`01d20bd`), with the decisions, it collects 2129 and all 2129 pass.

The auditors filed fifteen and the
refuting agents confirmed all fifteen; the sixteenth (#9) is a crash one
refuting agent ran into on the way, re-run afterwards. Three were reproduced
again by hand after the sweep, on systems neither agent had used: the
projection gauge (#1) gives a lowest exciton of 1.8346 where the raw gauge
gives 1.8629 on a second Rashba chain at `nk=6`, and 1.8286 against 1.8612 at
`nk=12`; `get_single_vev("sy")` on a three-site Rashba island with an s-wave
term of zero gives -1.8015 where the normal Hamiltonian and `get_vev` give
-0.9008 (#2); and `get_vev("spair")` returns `[0,0,0]` on the same island at
$\Delta=0.4$, where `get_single_vev` gives -0.502 (#3).

The sweep also closes the note the second audit left open on this engine,
whether the doubled BdG total energy it fixed in the exact-diagonalization
engine also lives in `get_total_energy_kpm`. It does not, since that function
is unreachable for a Nambu Hamiltonian: both `get_total_energy_kpm` and the
KPM branch of `_run_anisotropic_scf` raise `NotImplementedError` on `has_eh`,
and the Nambu energy of `Vinteraction_kpm` goes through `h.get_total_energy`,
which carries the correction.

## User-visible changes

- **Breaking:** `Vinteraction_kpm`, and a spinless
  `h.get_mean_field_hamiltonian(integration="kpm")`, raise `TypeError` on a
  keyword nothing in the chain reads (a misspelt `filing=`, `kernel=`,
  `solver=`, `use_jax=`) and on the old `selfconsistency` keywords (`g=`,
  `mode=`, `vfun=`, `vc=`), and `ValueError` on a local $U$ on a spinless
  Hamiltonian, as the exact engine already did; `nkp=` is taken as `nk=`
  (#10).
- **Breaking:** `h.get_bse()`, the `h.get_exciton_*()` methods and
  `h.get_exciton_bands()` raise `TypeError` on a keyword the chosen solver
  does not read, on the dense and on the quantics solver, `metal=` included
  (#12).
- A KPM mean-field call whose `scale` does not cover the spectrum after the
  Fermi shift raises `ValueError` naming the requirement, where it used to
  stop with a NaN message from scipy or iterate a NaN residual to `maxite`
  (#11).
- A spinful KPM mean field at finite temperature holds the requested
  filling, and its total energy moves with it (#4). A KPM mean field no
  longer diverges from its own roundoff, and a converged one is Hermitian
  exactly; results that were not affected do not move (#5).
- The default embedding density matrix is converged to about 1e-4 instead
  of 1e-2, so its entries move at the level of 3e-3 on the audit's chain and
  the default call costs two to three times as many Green's function
  evaluations in 2D; `eps=` sets the tolerance (#7).
  `Embedded_Hamiltonian.get_density_matrix(delta=...)` works (#9).
- `h.get_density_matrix(nk=[n1,n2], dm_mode="simultaneous")` works (#13),
  and `occupied_projector(m, delta=d)` smears with a Fermi-Dirac width `d`,
  its default being unchanged (#14).
- The guide and the `SpinonHamiltonian` docstring give $\vec h = -2\vec b$
  for `add_zeeman(b)` (#16).
- **Breaking:** on a BdG Hamiltonian, `get_single_vev`, `get_several_vev`
  and `get_dm_vev` of a normal observable return half what they returned,
  the value of the normal-state description of the same state, and
  `get_vev` of a pairing operator returns its anomalous expectation value
  per site instead of zero (#2, #3).
- **Breaking:** `Embedding.get_density_matrix()` and
  `Embedded_Hamiltonian.get_density_matrix()` return the transpose of what
  they returned, the convention of `Hamiltonian.get_density_matrix()`: the
  diagonal is the same and the imaginary part of the off-diagonal flips
  (#6).
- `solver="qtt"`, and an explicit `gauge="projection"` on the other solvers,
  give the exciton spectrum of the raw gauge on windows of non-degenerate
  bands, where they were off by up to 0.06 (#1).
- `kpmtk.density.get_density` is right at every Fermi energy, and `npol`
  and `kernel` take effect (#8). `examples/embedding/scf` and
  `examples/embedding/scf_chain` are gone (#15).
- **Breaking**, after the sweep: every KPM density of states, local density
  of states and correlator routine, `h.get_dos(mode="KPM")` among them,
  raises `ValueError` when its `scale` (10 by default) does not cover the
  spectrum, where it used to return a profile that means nothing; and
  `dos.dos0d_kpm`, `dos.dos0d_sites`, `dos.dos1d_sites`,
  `kdos.kdos1d_sites` and the 1D branch of `kdos.write_surface_kpm` write a
  density per unit energy, `1/scale` times what the two that ran wrote
  before.
- After the sweep: `meanfield.hubbardscf` and `meanfield.hubbardscf_kpm`
  raise `ValueError` on a local $U$ on a spinless Hamiltonian, and an `nk`
  given as a numpy array works wherever a list does. A keyword that the
  `use_jax=True` engine does not read raises `TypeError` on the
  `Vinteraction` route too, as it already did on `VJinteraction`'s.

## What to read first

By the ordering the first sweep settled on, a silently wrong number before a
crash (all of them are fixed now):

1. **#1, the projection gauge of the BSE.** `solver="qtt"` uses it by
   default, and on any model whose valence or conduction window holds more
   than one non-degenerate band it returns a lowest exciton that is wrong by
   a fixed amount, which lies below the exact one.
2. **#2 and #3, expectation values on a Nambu Hamiltonian.** Three of the
   expectation-value methods count every normal observable twice, and the one
   that counts them once returns zero for every pairing operator.
3. **#4, the KPM Fermi level in `VJinteraction`.** At a finite temperature
   the spinful KPM mean field converges to the wrong number of electrons.
4. **#5, the KPM mean-field loop amplifies its own roundoff.** A Hermitian
   start does not prevent the divergence.

## Findings

### 1. The projection gauge mixes non-degenerate bands but keeps their energies diagonal

**Cause.** `bsetk/gauge.py:127-139` (`_projection_gauge`) rotates the whole
valence window and the whole conduction window as one block each,
`out[ik][grp] = (u@vh).T@P`, whether or not the bands inside are degenerate.
`PairBasis.build` (`pairbasis.py:123-124`) and `PairOracle` then pair the
rotated vectors with the unrotated energies, `dE[m] = ekq[ik][ic] -
ek[ik][iv]`. The one-body part in the rotated states,
$\langle w_c|H(k+Q)|w_{c'}\rangle\delta_{vv'} - \langle w_{v'}|H(k)|w_v\rangle\delta_{cc'}$,
is diagonal only if the rotation stays inside a degenerate multiplet, so the
matrix that gets diagonalized is not a unitary transform of the BSE block.
The docstrings of `gauge.py`, `pairbasis.py` and `solve.py` state that the
gauge is a block-diagonal unitary on the pair index and leaves the spectrum
invariant, which is exactly the claim that fails. `gauge="auto"` switches the
projection gauge on for `solver="qtt"` only, so the dense and iterative
solvers are right by default and wrong with an explicit `gauge="projection"`,
which also hands the rotated states to `static_polarizability` when
screening is on.

**Oracle.** Three references. The raw gauge and the phase gauge (a diagonal
phase, which cannot mix bands) agree to 4e-15 and with `solver="iterative"`
to 1e-15. A Tamm-Dancoff CIS written from scratch on the $N$-cell ring in
real space, from `h.intra`, `h.hopping` and the real-space interaction, with
no Bloch conventions and no `bsetk` code, reproduces the union over the $N$
values of $Q$ of the raw-gauge spectrum to 2e-14 and misses the projection
one by 0.078. The mechanism check: replacing `diag(dE)` by the rotated
one-body matrix above brings the projection spectrum back onto the raw one to
1.2e-14, and the off-diagonal part of that matrix is 0.906.

**Reproduction.** A spinful two-site chain with a staggered onsite 0.9,
Rashba 0.3 and an exchange field along [0.3,0.5,0.2], which leaves no band
degenerate, with $U=1$ and $V_1=0.3$, in the Tamm-Dancoff approximation:

```
nk= 8 lowest exciton: raw 0.9480658375 phase 0.9480658375 projection 0.9344269323
nk=16 lowest exciton: raw 0.9464208867 phase 0.9464208867 projection 0.9324769537
nk=32 lowest exciton: raw 0.9464430001 phase 0.9464430001 projection 0.9324957062
nk=16 solver=qtt (default gauge) 0.9324769538   solver=iterative 0.9464208867
nk=32 solver=qtt (default gauge) 0.9324957062   solver=iterative 0.9464430001
nk=16 solver=qtt gauge=phase     0.9464208867
```

With one band per window (`nv=nc=1`) the projection gauge agrees with the raw
one to 2e-15, and on the z-collinear ferromagnetic chain it swaps the up and
down valence labels at every k and moves the spectrum by 0.09. The suite does
not see it because every gauge and qtt test uses a model whose windows are
either exactly degenerate or one band wide.

**Fix.** Restrict the projection rotation to the degenerate multiplets inside
each window, with the grouping `spinflip._degenerate_groups` already uses and
a tolerance on the energies; on a non-degenerate band it then reduces to a
phase, which is exact. The alternative is to carry the rotated one-body
matrix in place of `diag(dE)`, which removes the diagonal structure the
quantics and iterative solvers are built on. Whether the first choice costs
the quantics solver any rank is measured nowhere yet (`bse_excitons.md` has
the rank table for the models it tried). The docstrings need correcting in
either case. A regression test: the dense spectrum with
`gauge="projection"` equals the one with `gauge=None` on the chain above, and
`solver="qtt"` matches `solver="iterative"` on its lowest exciton.

**Status.** Decided by the maintainer on 25 September 2026, the first fix
above, and fixed in `f464a83`. At every k, `_projection_gauge` splits each
window into degenerate multiplets (bands within 1e-8 in energy, grouped by
`gauge.degenerate_groups`, which `spinflip` now imports instead of keeping its
own copy) and rotates each multiplet onto the trial orbitals at its positions
in the window, the diagonal block of the old rotation, so a non-degenerate
band gets a phase only and `dE` stays diagonal. `fix_gauge` needs the band
energies for this (`ek=`), and `default_trials` now gives each band one
distinct orbital by its largest mesh-averaged weight, since with the old
column order a z-collinear ferromagnetic chain had an overlap of exactly zero.
Where two non-degenerate bands of one window cross between mesh points, the
pair basis jumps there whatever the trials; only a rotation across the
crossing could smooth it, and that is the rotation that changes the spectrum.
The quantics solver is now exact on the finding's chain (error 1.39e-2 before,
5.6e-16 after at `nk=16`), on a Rashba chain (5.8e-2 before, 4.9e-15 after at
`nk=64`) and on the $3\times 3$ honeycomb supercell of `bse_excitons.md`
(1.5e-3 before, 8.9e-16 after), where the error the roadmap reported was this
bug. The price is in rank on those models: the kernel MPO at `nk=64` and
tolerance 1e-8 grows by 25 and 48 percent, still saturating with the mesh,
while every model whose windows are degenerate or one band wide keeps its rank
digit for digit. A torus CIS on a spinful Kane-Mele honeycomb with a generic
exchange agrees with the projection gauge to 3e-14 (6.9e-2 before), full and
Tamm-Dancoff and with RPA screening. `tests/bse/test_bse_gauge_multiplet.py`;
the docstrings, the guide's `gauge` bullet and `bse_excitons.md` now say when
the gauge leaves the spectrum alone.

### 2. get_single_vev, get_several_vev and get_dm_vev count twice on a Nambu Hamiltonian

**Cause.** `get_single_vev` and `get_several_vev` (`hamiltonians.py:1144-1159`)
hand the operator straight to `spectrum.ev` or `vev.kresolved_orbital_vev`,
and `vev.get_dm_vev` (`vev.py:6-19`) contracts it with the full Nambu density
matrix. None of them restricts it to the electron sector, as `get_vev`
(`hamiltonians.py:1004-1006`) and `real_space_vev` do since `bug_audit.md`
1.3, so the sum over every negative-energy BdG state counts each physical
one-body observable twice. `bug_audit.md` 1.3 repaired the two methods it
found and not these siblings.

**Oracle.** The occupied eigenvectors of the normal Hamiltonian summed by
hand with `numpy.linalg.eigh`, and the normal description of the same state,
since a BdG copy at zero pairing describes exactly the same state. A second
check read the electron block of the BdG correlation matrix $C=V^*V^T$ by
hand at $\Delta=0$ and $\Delta=0.3$.

**Reproduction.** A honeycomb lattice with Rashba and an exchange field along
[0.3,0.5,0.2], `nk=12`:

```
sy normal single -0.17076542 | BdG single -0.34153084 | BdG several [-0.34153084] | BdG get_vev -0.17076542
sz normal single -0.09091630 | BdG single -0.18183260 | BdG several [-0.1818326]  | BdG get_vev -0.09091630
BdG get_single_vev(matrix-free sy) -0.3415308420049085
```

On a six-site island `get_dm_vev` gives -2.19215 for `sy` where the normal
one gives -1.09608. The factor is exactly 2 at finite pairing as well.

**Fix.** The same electron-sector branch as `get_vev`, shared rather than
copied three times, and in a form that keeps the anomalous block, since
copying `pe*op*pe` would carry #3 into the three siblings. A regression test:
for `h` with `add_swave(0.0)` and a random Hermitian matrix as well as
`sx`, `sy`, `sz`, all three agree with the normal Hamiltonian.

**Status.** Fixed with #3 in `51542fc`, by the rule decided there.
`tests/vev/test_nambu_vev.py` compares all four methods on the BdG copy at
zero pairing with the normal Hamiltonian, on a periodic model and on an
island, and fails on the unfixed source with exactly twice the value.
`get_dm_vev` also takes an operator defined only by its action now, which it
refused even on a normal Hamiltonian.

### 3. get_vev of a pairing operator on a BdG Hamiltonian is identically zero

**Cause.** The same line that fixes the double counting of #2 for `get_vev`,
`op = pe*op*pe` for every operator when `has_eh` is set
(`hamiltonians.py:1004-1006`), annihilates any operator that lives only in
the electron-hole off-diagonal block, so `spair`, `deltax`, `deltay`,
`deltaz` and `singlet` all come back as a silent zero from the method the
guide recommends for site-resolved expectation values.

**Oracle.** On a single site with $\epsilon=0.3$ and $\Delta=0.4$, the exact
ground state of $\epsilon(n_\uparrow+n_\downarrow) + \Delta
c^\dagger_\uparrow c^\dagger_\downarrow + h.c.$ in its four-state Fock space
gives $|\langle c_\downarrow c_\uparrow\rangle| = \Delta/2E = 0.4$; on a
chain, the Nambu correlation matrix built by hand from the negative-energy
eigenvectors gives $\langle c_\downarrow c_\uparrow\rangle = -0.190$.

**Reproduction.**

```
single site:  get_vev spair [0.]   get_vev deltax [0.]   get_single_vev spair -0.8
s-wave chain: get_vev spair [0.]   get_single_vev spair -0.3802   oracle <c_dn c_up> -0.1901
```

`get_single_vev` gives twice the correlator, and that factor 2 is the
singlet structure of `spair` (both $P_{02}$ and $P_{13}$ pick the same
correlator in the spinor $(c_\uparrow, c_\downarrow, c^\dagger_\downarrow,
-c^\dagger_\uparrow)$), not a Nambu double count, so a fix for #2 must not
halve it.

**Fix.** Either restrict to the electron sector only the operators that
conserve particle number, or replace the projection by the general Nambu rule
(half the full Nambu trace, plus the constant from the hole block), which
counts a normal observable once and keeps the anomalous block. Which of the
two is the maintainer's call, and it decides the shape of #2's fix as well. A
regression test: `get_vev("spair")` on an s-wave chain equals the correlator
built by hand, per site, and is zero at zero pairing.

**Status.** Decided by the maintainer on 25 September 2026: drop the hole-hole
block. Fixed in `51542fc` by one helper, `operators.vev_operator`, which
returns `op - ph*op*ph` with `ph` the hole projector (the electron projector
for `op=None`, so the occupation keeps its value), and which `get_vev`,
`get_single_vev`, `get_several_vev`, `get_magnetization`, `vev.get_dm_vev` and
`spectrum.real_space_vev` all go through. `get_vev("spair")` on the chain
above is now -0.38024 on the site, equal to `get_single_vev("spair")`, which
did not move, and a single site gives -0.8, twice the correlator of its Fock
space. An operator with a normal and a pairing part keeps both, the normal
part once. Two Nambu-structural operators change value under the rule:
`get_single_vev("hole")` is now 0 and `get_single_vev("tauz")` the electron
count, as `get_vev` already gave; nothing in the package reads them this way.

### 4. VJinteraction with integration="kpm" finds the Fermi level at T=0

**Cause.** `spinspin.py:1234` calls `get_fermi4filling_kpm(h, filling, nk=nk,
scale=scale, npol=npol, ne=ne, cores=cores)` without `T=`, so it takes the
$T=0$ step count, while `_get_dm_kpm` builds the density matrix with the
Fermi-Dirac weight at `T`. `bug_audit_2.md` #19 gave `get_fermi4filling_kpm`
its finite-temperature inversion and made `densitydensity_kpm`'s callback
pass `T`; this second call site was never listed. It is the route of every
spinful `h.get_mean_field_hamiltonian(integration="kpm")`, and the electron
count enters the total energy too, which adds `fermi*N*filling` with the
requested filling.

**Oracle.** The electron count of the returned Hamiltonian from an
exact-diagonalization density matrix, and from a Fermi-Dirac sum over
`eigvalsh` on a k-grid built by hand, against twice the filling. The exact
engine and `Vinteraction_kpm`, whose callback does pass `T`, both land on the
right count on identical inputs, and every engine is exact at $T=10^{-7}$.

**Reproduction.** A spinful chain, `filling=0.1`, `T=0.05`, $U=0.2$,
`nk=30`:

```
VJ kpm  T=0.05  npol=300 N=0.191455   npol=900 N=0.191900   requested 0.200000
VJ ed   T=0.05  N=0.200000
V_kpm   T=0.05  npol=300 N=0.200011   npol=900 N=0.200001
VJ kpm  T=1e-7  N=0.200000
```

The error does not close with `npol` and does not depend on $U$ (0.1910 at
$U=0$). Passing `T` to that one call brings the count to 0.20000.

**Fix.** Pass `T=T` at `spinspin.py:1234`. A regression test: the trace of
the onsite density matrix of the returned Hamiltonian at `T=0.05` equals 0.2
to 1e-3.

**Status.** Fixed in `aa4fc9c`; `tests/scf/test_kpm_fermi_temperature.py`
holds the requested filling at `T=0.05`, and fails on the unfixed source with
0.19145. The other callers of `get_fermi4filling_kpm` already passed `T`.

### 5. The KPM mean-field map amplifies the anti-Hermitian part of the mean field

**Cause.** `_dm_kpm_from_needed` (`kpmtk/densitymatrix_kpm.py:286-317`)
evaluates every requested entry $(d,i,j)$ from its own Chebyshev moments, and
`required_elements` asks for both $(d,i,j)$ and $(-d,j,i)$, so the two members
of a Hermitian pair are computed independently and nothing forces
$\rho_{-d}[j,i] = \rho_d[i,j]^*$. Once $H(k)$ carries any anti-Hermitian
part, $T_n(H(k))$ is not Hermitian, and the mean field feeds that part back
with a gain above one, meaning that roundoff at 1e-18 grows by a fixed factor
per iteration until the Hamiltonian is non-Hermitian at order one and the
Chebyshev recursion overflows. The docstring of `random_hermitian_guess`
(`scftk/densitydensity.py:143`) attributes the KPM blow-up to a
non-Hermitian initial guess, which a Hermitian one cures; roundoff reseeds it
every iteration, so that cure does not reach this.

**Oracle.** The exact Hermiticity of the mean field of a Hermitian
Hamiltonian, $\mathrm{mf}_d = \mathrm{mf}_{-d}^\dagger$, which needs no
reference code. The exact engine keeps the anti-Hermitian part at 1e-18,
since `eigh` builds a Hermitian density matrix by construction, and a control
that changes only one thing, symmetrizing the KPM density matrix through the
public `callback_dm` hook, makes the same runs converge with an
anti-Hermitian part of exactly zero.

**Reproduction.** A spinless Haldane honeycomb, $t_2=0.15$, $V_1=1.5$,
$V_2=0.5$, `filling=0.3`, `nk=8`, `npol=300`, from a random Hermitian guess at
the default `mix=0.1`:

```
exact engine          converged, E=-0.768363
KPM as it is          not converged after 600 iterations, E=1.9e302
                      anti-Hermitian part of the dm at it 0, 50, 100, 150, 200:
                      5.7e-17 6.7e-16 1.8e-13 8.0e-11 3.6e-08
KPM, dm symmetrized   converged in 450 iterations, E=-0.768087
```

The growth per iteration, measured by seeding 1e-10 at the exact fixed point,
is 1.64 and 1.83 at `npol=300` and 900 on this model, 1.73 and 1.58 at
`npol=300` and 600 on a Haldane honeycomb at $V_1=1$, and 1.23 and 1.20 on a
real spinless square lattice, so it is above one at every `npol` and appears
on a real Hamiltonian too; the symmetrized control has a growth of 0.66 to
0.74. `VJinteraction(integration="kpm")` on a spinful Haldane lattice goes
from 6e-9 after 5 iterations to 1.55 after 25. On a Rashba chain with $U$ and $V_1$ the
same seed decays, so whether a given run diverges depends on the system, and
a run that does converge, as one at `npol=900` from the exact fixed point
did, still returns a Hamiltonian with an anti-Hermitian part of 2.8e-9. The
gap of 3e-4 left between the symmetrized KPM energy and the exact one is
attributed to the Jackson kernel not yet resolving the discrete k-levels at
`nk=8`, roughly halving from `npol=300` to 900; a run at `npol=2500` did not
finish.

**Fix.** Symmetrize once per call inside `get_dm_kpm` or
`_dm_kpm_from_needed`, or compute one member of each pair and set the other by
conjugation, which also halves the work, so that both KPM engines inherit it.
The docstring of `random_hermitian_guess` should say what it does and does
not cover. A regression test: from the exact fixed point plus a 1e-10
anti-Hermitian seed, 30 iterations of `Vinteraction_kpm` on the Haldane
model above keep $\max|\mathrm{mf}_d - \mathrm{mf}_{-d}^\dagger|$ below
1e-12, and the same for `VJinteraction(integration="kpm")`.

**Status.** Fixed in `da7bba0`, at the root rather than by symmetrizing
afterwards: `_dm_kpm_from_needed` computes the per-k values only for the
canonical pairs $(\min(i,j),\max(i,j))$, sets the other member by conjugation
and takes a diagonal entry real, so the density matrix is Hermitian exactly
whatever $H(k)$ is, and the Chebyshev work drops by about half. On a generic
complex spinful Hamiltonian and on a Nambu one the new and old `get_dm_kpm`
agree to 6e-17, so no result that was not affected moves. The docstring of
`random_hermitian_guess` now says a Hermitian guess covers the first step
only. `tests/scf/test_kpm_hermitian_density_matrix.py` seeds 1e-10 at the
exact fixed point and asks for an anti-Hermitian part below 1e-12 after 30
iterations of `Vinteraction_kpm` and 20 of `VJinteraction(integration="kpm")`;
on the unfixed source it reaches 6.4e-4 and 4.3e-2.

### 6. The embedding density matrix is the transpose of every other one

**Cause.** `embeddingtk/embedded.get_dm` (`embedded.py:59-66`), reached as
`Embedding.get_density_matrix` and `Embedded_Hamiltonian.get_density_matrix`,
integrates the resolvent, whose spectral weight is $\sum|n\rangle\langle n|$,
so it returns the one-body projector $\rho_{ij} = \sum_{occ}\psi_i\psi_j^*$.
`Hamiltonian.get_density_matrix` returns $\rho^T$, the full_dm convention,
and its docstring prescribes `sum(dm*A)` for an expectation value. Neither
convention is wrong by itself; three methods with the same name and opposite
conventions, with nothing saying so, are the defect. Nothing inside the
package consumes an embedding density matrix today (see #15).

**Oracle.** A single spin in a field along [0.2,0.7,-0.3], where the closed
form is $\rho = (1-\hat b\cdot\sigma)/2$, and a finite chain of up to 2401
sites with the same defect in the middle, diagonalized with `eigh`.

**Reproduction.**

```
single spin: closed-form rho offdiag -0.127+0.4445j   h.get_density_matrix -0.127-0.4445j
             Embedded_Hamiltonian -0.12703+0.4446j
Rashba island, sum(dm*sy) the documented way: oracle -0.97277, embedded dm +0.97280
defect in an infinite chain: Embedding -0.0835+0.1285j, finite-chain rho -0.0838+0.1284j,
                             full_dm block -0.0838-0.1284j
```

**Fix.** Transpose in `get_dm`, so that every `get_density_matrix` shares
full_dm's convention, or document the convention in both embedding
docstrings; the maintainer's call. A regression test: for a 0d complex
Hamiltonian, `Embedded_Hamiltonian(h).get_density_matrix()` agrees with
`h.get_density_matrix()` to the broadening.

**Status.** Decided by the maintainer on 25 September 2026: transpose. Fixed
in `c33e8dc`; both embedding objects now return the full_dm convention and
their docstrings say so, and `sum(dm*sy)` on the Rashba island gives -0.97279
against -0.97277 from `full_dm`.
`tests/embedding/test_embedding_density_matrix.py` compares with
`h.get_density_matrix()` on an island and, off-diagonal included, with the
block of a finite chain.

### 7. The quadrature tolerance of the embedding density matrix is fixed and swallowed

**Cause.** `get_dm` calls `integration.complex128contour` without `eps`, so
its adaptive Simpson rule runs at an absolute tolerance of 1e-2 on a matrix
whose entries are of order 0.1 to 1. An `eps=` passed by the caller goes
through `**kwargs` into `get_gf` and is dropped there without a word.

**Oracle.** The finite chain of #6 at 601, 1201 and 2401 sites, converging to
0.20898 and 0.35529 on the diagonal of the defect block, and a 400-point
Gauss-Legendre integration of the same `get_gf` on the same contour, which
gives 0.20902 and 0.35532 at `delta=1e-3`.

**Reproduction.**

```
eps 1e-2 (the fixed default), delta 1e-3  diag [0.21229 0.35802]
eps 1e-3,                     delta 1e-3  diag [0.20901 0.35531]
eps 1e-4,                     delta 1e-3  diag [0.20902 0.35532]
get_density_matrix(delta=1e-3, eps=1e-4)  diag [0.21229 0.35802]   (eps swallowed)
default call at nk=100 and nk=400         identical
```

The error is quadrature noise rather than a fixed offset: scanning the lower
end of the contour, `emin`, hardcoded at -10, moves it erratically between
7e-4 and 1e-2, and it vanishes at `emin=-20`. On a second chain it was 5e-4
or less. Neither `delta` nor `nk` converges it away.

**Fix.** Give `get_dm` an `eps` keyword with a default around 1e-4, passed to
`complex128contour` and kept apart from what goes to `get_gf`. A regression
test: the defect block agrees with a large finite chain to 1e-3 at
`delta=1e-3`.

**Status.** Fixed in `f54b4fa`: `get_dm` takes `eps=1e-4`, passed to both
contour integrals and no longer forwarded to `get_gf`. At `eps` of 1e-3 and
below the error against the finite chain stays at 6e-5 or less for every
`emin` from -5 to -20. The price is in Green's function evaluations: 20, 36
and 60 at `eps` 1e-2, 1e-3 and 1e-4 on the chain, and 44, 60 and 116 on a
honeycomb defect at `nk=100`, so the default call in 2D costs roughly two to
three times what it did. `tests/embedding/test_embedding_density_matrix.py`
compares the defect block with a finite chain built in the test.

### 8. kpmtk.density.get_density is right only at fermi=0

**Cause.** `kpmtk/density.py:12-35` passes `fermi` to the arccos without
dividing it by `scale`, while the moments are those of `m/scale`, and the
constant term of the Chebyshev integral uses $\arccos(-x)$ where the final
$1-\rho$ needs $\arccos(x)$, so even with $x$ scaled the result is off by
exactly $2\arccos(x)/\pi - 1$. The second audit already noted that `npol`
and `kernel` are computed or accepted and never used; the two defects above
are new.

**Oracle.** The exact occupation $\sum_{E<f}|\psi_i|^2$ from `eigh`, and the
closed-form integral $N(x) = (\mu_0\arccos(-x) - 2\sum_n g_n\mu_n\sin(n\arccos
x)/n)/\pi$ with Jackson damping written by hand, which matches the exact
occupation to 1e-3 at every $f$.

**Reproduction.** A 400-site chain:

```
fermi -1.0  exact 0.2715  get_density 1.0
fermi -0.5  exact 0.3692  get_density 0.574 (scale 3: 0.4579, scale 6: 0.3334)
fermi  0.0  exact 0.4532  get_density 0.4531
fermi  0.5  exact 0.5321  get_density 0.3075 (scale 3: 0.3786, scale 6: 0.6667)
fermi  1.0  exact 0.6122  get_density 0.0
```

**Fix.** Scale the Fermi energy, fix the sign of the constant term and apply
the kernel, or delete the module, since nothing in `src`, `tests` or
`examples` calls it; the maintainer's call.

**Status.** Decided by the maintainer on 25 September 2026: fix it and keep
it. Fixed in `e1a1ffb`: the Fermi energy is divided by the scale, the constant
term is $\mu_0\arccos(-x)$ with the sum entering with a minus sign, `npol`
moments are computed and damped by the chosen kernel, and an unknown `kernel`
raises `ValueError` listing `jackson`, `lorentz` and `fejer`. On the 400-site
chain the largest error is 1.9e-3 at every Fermi energy and scale, and the
three kernels agree to 3e-4. `tests/kpm/test_kpm_density_occupation.py`. The
kernels are a small dict in `kpmtk/density.py`, while
`momenttoprofile.generate_profile` keeps its own chain of `if`; merging the
two into one registry is left.

### 9. Embedded_Hamiltonian.get_density_matrix(delta=...) raises TypeError

**Cause.** `embedded.py:12-13` passes `delta=self.delta` together with
`**kwargs`, so a caller's `delta` arrives twice.

**Reproduction.**

```
TypeError: get_dm() got multiple values for keyword argument 'delta'
```

**Fix.** Take the caller's value when there is one, falling back to
`self.delta`.

**Status.** Fixed in `89883a3`;
`test_embedded_hamiltonian_takes_the_callers_delta`.

### 10. Vinteraction_kpm swallows keywords that its exact sibling refuses

**Cause.** `generic_densitydensity_kpm` (`densitydensity_kpm.py:43-48`) ends
in `**kwargs` and its body never reads them, and `Vinteraction_kpm` has
neither the refusal of the old `selfconsistency` keywords nor the refusal of a
spinless $U$ that `3b43557` gave `Vinteraction`: it builds $U$ only inside `if
h.has_spin:`. A spinless `h.get_mean_field_hamiltonian(integration="kpm")`
goes straight there.

**Oracle.** The exact sibling on the identical call, and the bit identity of
the result with and without the keyword.

**Reproduction.** A spinless two-site chain at $V_1=1$:

```
KPM filling=0.25              : E=-0.8745119120
KPM filing=0.25 (typo)        : E=-0.9772559373   (half filling)
KPM U=2 spinless              : E=-0.9772559373
KPM kernel=lorentz            : E=-0.9772559373
KPM solver=broyden_mixing     : E=-0.9772559373
KPM integration=qtci          : E=-0.9772559373
KPM g=1 mode=V (old keywords) : E=-1.2707566137   (no interaction at all)
ED  filing=0.25               : TypeError unexpected keyword argument(s) ['filing']
ED  U=2 spinless              : ValueError a local Hubbard U requires the spin degree of freedom
```

The public route returns `None` on a spinless call with `solver="newton"` or
`filing=0.25`, where `integration="ed"` raises. There is no kernel keyword
anywhere in the KPM mean field (the Jackson kernel is hardcoded).

**Fix.** Raise `TypeError` on leftover keywords at the top of
`generic_densitydensity_kpm`, and give `Vinteraction_kpm` the refusals of
`Vinteraction`, sharing that code rather than copying it.

**Status.** Fixed in `b76d457`. The three refusals moved out of
`densitydensity.py` into `reject_leftover_kwargs`, `reject_legacy_kwargs` and
`reject_spinless_U`, with their messages unchanged, and both engines call
them. `solver=` and `use_jax=` are refused by the KPM route rather than
consumed, since the KPM loop only mixes.
`tests/scf/test_densitydensity_kpm_kwargs.py`, seven cases, all of which run
the calculation on the unfixed source.

### 11. A KPM scale below the extent of the expanded spectrum is not checked

**Cause.** `_dm_kpm_from_needed` and `_kpm_dos_moments`
(`densitymatrix_kpm.py:256-264` and `391-397`) refuse only `scale<=0`. The
loop expands the Hamiltonian after the Fermi shift, so a scale reasoned from
the bare bandwidth is short by the shift: on a spinful chain with the
spectrum in $[-2,2]$ at `filling=0.1`, the shift of about 1.9 moves it to
about $[-0.1, 3.9]$.

**Reproduction.**

```
scale 1.0  Vinteraction_kpm  ValueError The function value at x=-0.990004 is NaN; solver cannot continue.
scale 1.0  VJ kpm            converged=False E=nan   (every iteration with a NaN residual)
scale 2.5  both as above
scale 3.0  both as above
scale 5.0  both run
```

The guide describes `scale` only as the energy rescaling, estimated when not
given; the post-shift requirement is written in a comment at
`spinspin.py:1088-1105`. `kpm.tdos` and the other KPM DOS routines take a
user scale unchecked as well.

**Fix.** Compare a given scale against the Gershgorin bound
`_estimate_kpm_scale` already computes, on the shifted Hamiltonian, and raise
a `ValueError` naming the minimum.

**Status.** Fixed in `554f7e4`, with a sharper guard than the Gershgorin
comparison suggested above, which would refuse a valid scale between the
spectral radius and the bound: `_check_scale_covers_spectrum` checks the
Chebyshev moments themselves, since $|\langle a|T_n(H)|b\rangle| \le 1$ holds
exactly when the spectrum lies in $[-1,1]$, and raises a `ValueError` naming
the requirement on a moment above 1, a NaN or an inf. On the chain with
spectrum $[-2,2]$ a scale of 2.0 is accepted and 1.999 refused; on a gapped
honeycomb of spectral radius 3.1623 and Gershgorin bound 4, 3.17 is accepted
and 3.16 refused. It runs in both moment routines, so `get_fermi4filling_kpm`
and `get_total_energy_kpm` are covered as well.
`tests/scf/test_kpm_scale_guard.py`; the guide's catalogue entry for `scale`
gained a sentence.

### 12. The dense BSE path swallows unknown keywords

**Cause.** `BSE.__init__` (`bsetk/solve.py:94-97`) takes `**kwargs` and
forwards them only to `solve_iterative` and `solve_qtt`; the dense branch
never reads them, so `h.get_bse(nkk=40, kernal="none")` runs `nk=10` with
`kernel="full"`, and `metal=True`, which `PairBasis` supports, is ignored.
`solver="iterative"` raises `TypeError` on the same misspelling.

**Reproduction.** The misspelt call and the plain one both give 1.6414636882,
while `kernel="none"` spelt right gives 1.8 and `nk=6` gives 1.6865307364.

**Fix.** Raise `TypeError` in the dense branch when `kwargs` is not empty.

**Status.** Fixed in `2b777ed`, and the same slip in `qtt.solve_qtt`, whose
own `**kwargs` nothing read, in `79fa271`. `metal=True` is refused rather than
forwarded: `PairBasis` would build every $(k,v,c)$ triple and leave the
occupancy filter to the caller, and `build_blocks` has none, so honouring it
would put pairs between two occupied or two empty states into the kernel.
`tests/bse/test_bse_dense_kwargs.py`.

### 13. full_dm_simultaneous crashes on a list-valued k-mesh

**Cause.** `densitymatrix.py:391-394` normalizes by `1./nk**2` or `1./nk**3`
from the raw argument, where every other route uses `1./len(ks)`.

**Reproduction.** `h.get_density_matrix(nk=[3,5], dm_mode="simultaneous")`
raises `TypeError: unsupported operand type(s) for ** or pow(): 'list' and
'int'`, and so does any list or tuple, even `[4,4]` or `(3,3,3)`, while the
accumulate route agrees with a real-space supercell oracle to 4e-16.
`dm_mode="simultaneous"` is not the default and nothing in the tree passes it
a list.

**Fix.** Normalize by the number of k-points actually used.

**Status.** Fixed in `a9e7429`, normalizing by the mesh `get_eigenvectors`
diagonalizes; a scalar `nk` gives the same factor as before.
`tests/densitymatrix/test_simultaneous_kmesh.py` compares with a real-space
supercell.

### 14. occupied_projector ignores delta

**Cause.** `densitymatrix.py:459-463` calls `full_dm_python(es,np.array(vs))`
without its `delta`, so any smearing returns the $T=0$ projector. The second
audit listed it among its unchased unused parameters. The only caller,
`topologytk/realspace.py:15`, uses the default, so no shipped number changes.

**Reproduction.** On a two-level matrix with levels at $\pm 0.01$, the
occupations are [0, 1] at `delta=1` and `delta=100` where Fermi-Dirac gives
[0.4975, 0.5025] and [0.499975, 0.500025].

**Fix.** Forward it, with the $T=0$ guard `full_dm` uses, or drop the keyword
so that passing it raises.

**Status.** Fixed in `a700cd2`. The default is now `delta=None`, which makes
exactly the old call, so the default output is bit-identical (same sha256 on
both trees) and so is the real-space Chern number; an explicit `delta` is the
Fermi-Dirac width. The docstring says the result is the transpose of the
projector. `tests/densitymatrix/test_occupied_projector.py`.

### 15. The embedding mean-field examples call a removed method

**Cause.** `c1be61a` removed `get_mean_field_hamiltonian` from both embedding
classes, saying that nothing in the examples called it, but
`examples/embedding/scf/main.py:33` and
`examples/embedding/scf_chain/main.py:38` both do, and stop with
`AttributeError`. These two scripts are the only place in the repository that
would consume an embedding density matrix, which is why #6 and #7 have no
victim today.

**Fix.** Remove the two examples, or rebuild an embedding mean field, which
would need #6 and #7 first; the maintainer's call.

**Status.** Decided by the maintainer on 25 September 2026: remove. Removed in
`3f0714a`, and the guide's embedding section no longer lists self-consistent
defects among the scenarios under `examples/embedding/`. The embedding mean
field is unbuilt: a self-consistent Hubbard mean field of an embedded region
would take the density matrix of #6 and #7, and has neither code nor a
roadmap.

### 16. The sign of the physical field of a spinon add_zeeman

**Cause.** `add_zeeman(b)` writes $+\vec b\cdot\vec\sigma = +2\vec b\cdot\vec
S$, so in the convention $H=-\vec h\cdot\vec S$ the physical field is
$\vec h = -2\vec b$ and the induced moment points against $\vec b$. The
docstring of `SpinonHamiltonian` (`spinon.py:80-83`) and
`documentation/user_guide.md:2065` both say $\vec h = 2\vec b$. The code is
consistent; the two texts have the sign wrong.

**Reproduction.** The moment of a converged spinon chain under a field along
[0.3,0.5,0.2] is exactly antiparallel to it, and a single spinful site with
`add_zeeman([0.2,-0.5,0.4])` has $\langle\vec S\rangle\cdot\hat b = -1$.

**Status.** Fixed in `76976b3` (the docstring and the guide) and `9a54246`
(the same slip in a comment of
`examples/spinon/heisenberg_chain_zeeman_field`).
`tests/spinon/test_spinon_zeeman.py` pins the convention the code already had,
so it passes on the unfixed source as well, as a test of a documentation fix
can.

## Chased and cleared

- **The KPM mean field against the exact engine.** On an s-wave attractive
  Hubbard Rashba chain at fixed $\mu$ and at fixed filling, a spinless charge
  density wave, a metal at fixed filling, and an anisotropic exchange
  ($J_1$, $J_{1x}$, $J_{1z}$) with $U$ on a two-site Rashba chain with a
  staggered field along a generic direction, energies, gaps, magnetizations
  and fillings agree with the exact engine and close with `npol`. The
  absolute energy of `get_total_energy_kpm` passes Hellmann-Feynman
  ($dE/dU$ at fixed $\mu$ against $\sum_i \langle n_\uparrow\rangle\langle
  n_\downarrow\rangle - |\langle c^\dagger_\uparrow c_\downarrow\rangle|^2$,
  0.147041 against 0.147039), and the KPM density matrix of a frozen
  honeycomb with Haldane, Rashba and a generic exchange converges onto the
  exact one with `npol`, while its complex conjugate stays 0.14 away. An
  offset of 3.9e-3 on a 33-site flake that did not close with `npol` turned
  out to be a second, lower fixed point near a soft mode, which the exact
  engine also reaches when run tighter.
- **The normal expectation values.** `spectrum.ev`, `get_vev`,
  `get_single_vev`, `get_several_vev`, the matrix-free route and
  `get_magnetization` on a non-Nambu Kane-Mele, Rashba and generic-exchange
  honeycomb agree with the occupied-eigenvector sum to 1e-15 for `sy` and a
  random complex Hermitian operator; `get_dm_vev` and `real_space_vev` on a
  0d island, and `real_space_vev`, `get_vev` and `get_filling` on Nambu, are
  right. The transpose class of `bug_audit.md` 1.2 has no sibling left among
  the normal consumers.
- **The entanglement entropy**, normal and BdG at finite pairing on a
  four-site Rashba chain with a generic exchange, against the reduced density
  matrix of the exact many-body ground state in the $2^8$ Fock space, to
  1e-15.
- **The local Chern marker.** On a 384-site Haldane flake it gives 1.0128 in
  the bulk against a k-space Chern number of 1, and exactly -1.0128 for the
  complex-conjugated Hamiltonian; the excess of 1.3 percent is the area per
  site estimated from the sites inside `rcut`, as `bug_audit_2.md` #65 says.
- **The spinon mean field** under a field along a generic direction: the
  constraint holds and the induced moment and the mean field are collinear
  with the field to 1e-8, so its use of the density matrix carries no flipped
  `sy`.
- **Every k-integrated density-matrix route** at fixed filling, on an
  insulator and on a metal, at $T=10^{-15}$ and $0.05$, against a real-space
  supercell oracle that shares no Bloch generator, mesh or eigensolver with
  pyqula: accumulate at every `batch_size`, simultaneous, the sparse routes at
  `dense_fraction` 0 and 1 on every pair and on a random subset, the
  with-Fermi route and its `max_memory_gb` fallback, sparse Hamiltonians on
  each, Nambu, 0d and 3D, and the jax route on jax's CPU backend. The error
  is at most 7e-15 (7e-14 on the local-Fermi variant) and the Fermi level
  agrees to brentq's tolerance. The
  local-Fermi variant holds the same electron count as the global search,
  and forcing every direction onto the dense kernel reproduces the shipped
  mean field bit for bit, so the sparse pair masks are complete.
- **The dense BSE at every Q**, full and Tamm-Dancoff, bare and with the RPA
  screening, the spin-flip magnons on a collinear ferrimagnet and the
  non-collinear branch selection, all against a ring TDHF written from
  scratch (Casida's A and B blocks on the $N$-cell ring), to 7e-14 and
  better; the static polarizability and the screened interaction on
  Haldane and on Kane-Mele with Rashba and a generic exchange against a numpy
  construction, to 4e-16; the non-interacting limit; and the iterative
  solver against the dense one for every kernel.
- **Two scanner flags from the second audit**, `qtt.solve_qtt` swallowing
  `nkW` and `channel` (inert, since `solve_qtt` refuses any screening at its
  first statement and they are read only under screening) and
  `bsetk/screening.py:484` reassigning `exclude` (the documented behaviour
  for the RPA). `bsetk/oracle.py` is the lazily evaluated pair basis of the
  quantics solver, not an independent oracle.

## Closed after the sweep

The things the fix pass found and left were closed on 25 September 2026,
each with a test that fails on the source before the change:

- An `nk` given as a numpy array crashed every density-matrix route at the
  `nk==1` test of `kpointstk/kmesh.py`, an array compared with a number
  being an array whose truth value is ambiguous. `kmesh` now reads `nk`
  through `np.asarray`: a scalar or a 0-d array is used in every direction,
  a single entry is broadcast, and too few entries raise `ValueError`. The
  same change makes `kmesh(1,nk=[6])` work, which died with a `TypeError`
  because the 1D branch never read a list. `tests/densitymatrix/test_numpy_array_nk.py`.
- The five `examples/*/kpm_scf_benchmark*/main.py` passed `load_mf=False` to
  both engines, and only the KPM one has it: the exact engine behind
  `get_mean_field_hamiltonian`, `VJinteraction`, never reads `MF.pkl` and
  refuses the keyword, so the fix is in the examples, which now pass it to
  the KPM call alone. Four of the five now run to the end. The fifth,
  `examples/2d/kpm_scf_benchmark_SC`, gets past the `TypeError` and then
  stops on a `None`, since neither of its KPM halves reaches the example's
  `maxerror=1e-4`: each falls fast and then sits on a floor, which
  more iterations do not lower. The s-wave case (`U=-1`, `filling=0.05`,
  `npol=600`) drops to 4e-4 in eleven cycles and then repeats a three-cycle
  between 3.3e-4 and 6.2e-4 for the next 990; the triplet case (`V1=-1`,
  `filling=0.3`) cycles between 2.4e-3 and 8e-3 at `npol=400` and between
  1e-3 and 3.3e-3 at `npol=1000`, a floor falling roughly as `1/npol`. The
  s-wave case fails the same way on `df6def0`, the source before this
  audit's fixes, so the floor is the example's, not a regression. Two ways
  out were measured on the s-wave case: `maxerror=1e-3` on the KPM half
  converges in 12 s to a gap 3.4e-4 from the exact one, and `npol=1500`
  converges at 1e-4 in 69 s to a gap 2.5e-4 from it, while a temperature of
  1e-2 on both halves converges but puts the two gaps 4.5e-3 apart. On the
  triplet case, whose floor would need `npol` near 10000 to fall below
  1e-4, `maxerror=5e-3` at `npol=400` stops in 11 cycles with a gap of
  0.1351 against the exact 0.1472, and `maxerror=2e-3` at `npol=1000` in 17
  cycles with 0.1449, the d-vector non-unitarity agreeing with the exact
  2.291e-3 to 2e-5 in both. The maintainer's call on 25 September 2026 was
  the finer expansion for the s-wave case and the looser tolerance for the
  triplet one, so the example now runs the s-wave case at `npol=1500` and
  `maxerror=1e-4`, and the triplet case at `npol=1000` with a KPM
  `maxerror=2e-3`, and runs to the end: gaps 2.5e-4 and 2.3e-3 from the
  exact ones, the non-unitarity 2.2890e-3 against 2.2909e-3.
  **Corrected on 5 October 2026: the floor was not the KPM resolution.**
  It was the Fermi level, pinned to the energy grid of
  `get_fermi4filling_kpm`. At the mean field's default `T=1e-7` its
  finite-temperature inversion (`bug_audit_2.md` #19) evaluated the
  Fermi-Dirac weight on that grid, where it is a step, so the electron
  count was a staircase in $\mu$: the Fermi level stayed on one grid point
  while the mean field moved and then jumped by a whole grid step,
  $2\cdot 0.99\,s/(4\,n_{pol}-1)$ for a scale $s$, which is why the floor
  fell as $1/n_{pol}$ and why a temperature of 1e-2 converged. The count is
  now the cumulative density of states convolved with the derivative of the
  Fermi function, continuous in $\mu$ at any $T$ and equal to the $T=0$
  inversion below the grid spacing
  (`tests/scf/test_kpm_fermi_temperature.py`, which fails on the source
  before the change). With it the s-wave case converges at `npol=600` to
  1e-5 in 16 cycles, to a gap of 0.12919 against the exact 0.13005 (0.13002
  since the exact loop holds the charge on this mesh, 1 December 2026,
  `bug_audit_6.md`; the example run gives 0.130019 against 0.130042 before), and the
  triplet case at `npol=400` to 1e-4 in 30 cycles, to a gap of 0.1359
  against 0.1477 and a non-unitarity of 2.421e-3 against 2.291e-3. The
  example's `npol=1500` therefore buys only the accuracy of the gap, and
  its looser triplet tolerance is no longer needed.
- `hubbard_kpm` accepted a local $U$ on a spinless Hamiltonian, and so did
  the exact `densitydensity.hubbard` behind `meanfield.hubbardscf`, both
  building a spinless onsite term that only shifts the chemical potential.
  Both now call `reject_spinless_U`, as `Vinteraction` and
  `Vinteraction_kpm` did. `tests/scf/test_spinless_hubbard_refused.py`.
- The KPM density of states routines took a user `scale` on trust. The
  moment test of #11 moved to `kpmtk/scaleguard.py`, which
  `densitymatrix_kpm` now imports too, and `check_scale` runs after the
  moments in `kpm.tdos` (and so `pdos` and `total_energy`), `kpm.dos`,
  `kpm.correlator0d`, `kpm.dm_ij_energy`, `kpm.dm_vivj_energy`,
  `kpmtk/ldos.get_ldos` (and so `edge_dos`), `kpmtk/density.get_density`,
  `dos.dos0d_kpm`, the three `_sites` routines and `kdos.write_surface_kpm`.
  The bound on a moment is one for a unit vector or an average over them,
  $|v_i||v_j|$ for `dm_vivj_energy`, the number of sites for a sum over
  sites, and $\sqrt{\|A\|_1\|A\|_\infty}$, an upper bound on the norm, for
  the operator-weighted trace of `tdos(operator=A)`; the tolerance is 1e-6
  in double precision and 1e-3 in single, where the recursion drifts by
  roughly `npol` times the machine epsilon. On a matrix whose spectrum is
  exactly $[-2,2]$ every route accepts `scale=2` and refuses 1.999, in both
  precisions, and `h.get_dos(mode="KPM")` on a chain with onsite energies of
  $\pm 12$ raises at the default `scale=10`, where it used to return a
  density of states. `tests/kpm/test_kpm_dos_scale_guard.py`.
- Found on the way: `dos0d_sites`, `dos1d_sites` and `kdos1d_sites` called
  `kpm.local_dos`, which does not exist, so they died with an
  `AttributeError`; they call `kpm.moments_local_dos` now. They and
  `dos0d_kpm` wrote the profile per unit of the reduced energy $E/{\rm scale}$,
  integrating to `scale` times the number of states, as did the 1D branch of
  `write_surface_kpm` while its 2D branch, through `edge_dos`, wrote one per
  unit energy; all of them divide by the scale now, so the site-resolved
  ones integrate to the number of sites. None of them has a caller.
- Found while exposing `kick_steps`: `generic_densitydensity_jax`, the end
  of the `use_jax=True` route of `Vinteraction`, `hubbard` and the spin-spin
  loops, took `**kwargs` and never read them, the shape of #10, so a
  misspelled keyword ran with the default. The leftovers now raise
  `TypeError`; `integration="ed"`, which the spinless
  `get_mean_field_hamiltonian` always passes, is accepted, and any other
  integration raises `NotImplementedError`.
  `tests/scf/test_densitydensity_jax_leftover_kwargs.py`.
- `documentation/user_guide.pdf` was rebuilt in `c02c455`, and again with the
  guide sentences these changes needed.

Each new test was also run on a `git archive` copy of the source before
these changes, where every test of a fix fails (32 of the 49; the other 17
pin cases that already worked, a scalar `nk` or a valid scale). The whole
suite on the result collects 2178 tests and all 2178 pass. The `kick_steps`
keyword recorded in `bug_audit_3.md` #3 came after that run and adds ten
more, and the refusal of unread keywords in the jax engine five, 2193 in
all; those fifteen and the 49 jax SCF tests pass, and the full suite was not
run again on the last two commits.

## Left for the next sweep

- The anti-Hermitian growth of #5 with a Hubbard interaction alone on a 2D
  lattice; a bond pairing through `Vinteraction_kpm`; `hubbard_kpm` called
  directly and `constrains=` through the KPM engines; `cores=`, which sets a
  package-wide core count that outlives the call; and the finite-temperature
  total energy, where both engines add a $T=0$ band energy to a
  finite-temperature density matrix, so neither is a free energy.
- `spectrum.ev2d` and `selected_bands2d` on a Nambu Hamiltonian, which have
  the shape of #2 and no callers; current, velocity and valley operators
  through `get_vev` against an independent construction; `real_space_chern`
  with `operator=` or on a spinful or Nambu flake; the embedding with
  `nsuper>1`, in 2D, with Nambu, or with a nonzero self-energy; the
  finite-temperature agreement of `kresolved_orbital_vev` with `full_dm`
  (only the default smearing was compared); and the entanglement spectrum of
  the 2D Li-Haldane cut and the ring entropies of periodic 1D and 2D
  Hamiltonians against an independent oracle (only 0d cuts were checked
  against exact diagonalization).
- The sparse density-matrix routes called directly with `delta=0` and a level exactly at the Fermi energy;
  k-meshes with `nsuper` other than 1, and the jax route in single precision,
  which `full_dm_accumulate` never requests. Whether
  `full_dm(dm_mode="simultaneous", batch_size=...)` refuses the forwarded
  keyword clearly was checked on 16 October 2026: Python's own `TypeError`
  named `full_dm_simultaneous`, which the caller never called, and not the
  mode, so `full_dm` now refuses it in its own name, with the accepted
  keywords read from the signature
  (`tests/densitymatrix/test_simultaneous_kmesh.py`).
- cRPA against an independent oracle, `nkW>nk` and the truncation of
  `ScreenedInteraction.get_dict`, the GPU screening path
  (`bsetk/screeningjax.py`), the exciton amplitudes, `exciton_bands` with
  `cores>1` and on 3D models, `metal=True` magnons and the transverse rung of
  `Vchannels` against the ring oracle, the quantics solver on a spinful 2D
  model, the iterative solver near a
  degenerate cluster at large `nk` (its LOBPCG warnings are suppressed), and
  whether an explicit `gauge="projection"` with screening moves the static
  polarizability measurably, which is the root cause of #1 and was reasoned,
  not run.
- From the second pass: the degeneracy tolerance of the projection gauge is
  fixed at 1e-8 and not exposed, while `pairbasis` warns about a nearly
  degenerate window at 1e-6, and a pair split by less than the tolerance
  moves the spectrum by at most its splitting. Decided on 1 December 2026:
  the projection gauge groups bands within 1e-6, the tolerance of the
  warning (`gauge.DEGENERACY_TOL`, the default of `_projection_gauge` and
  of `degenerate_groups`), with no new keyword. `spinflip.spin_diagonalize`
  passes its own 1e-8 and does not change, and no other caller of
  `degenerate_groups` relies on the default. A doublet of the spinful
  ionic chain split by 2e-7 with an exchange along x is now one multiplet,
  and its gauged states equal those of the unsplit chain with the same
  trials, where at 1e-8 they stayed the Sx states, at a distance of order
  one (`test_bse_gauge_multiplet.py`); the quantics rank on
  windows of non-degenerate bands grew (#1); the kernels of
  `kpmtk/density` were a dict of their own rather than one registry with
  `momenttoprofile` (#8), closed on 28 November 2026: the three damping
  kernels are one registry in `kpmtk/kernels.py` (`get_kernel_names()`,
  `damp()`), read by the profile, the Green's function and the density,
  with the same numbers to the last bit; `spectrum.ev2d` is not Nambu-aware
  and does not go through `vev_operator`.
- Nothing here ran on a GPU.

## The checks of 1 December 2026

Item 18 of `open_items.md` repeats the BSE checks of "Left for the next
sweep" above, and on 1 December 2026 we ran them on the workstation
against `e2bb317d`. Each has an oracle of one of these kinds: a
construction in plain numpy (the ring TDHF, the polarizability), the
dense solver, an exact symmetry ($E(Q)=E(-Q)$, a decoupled stack), or the
same call on another route (one core against four, the CPU against the
card). Only the first kind shares no code with what it checks, and the
table says which one each check used. The quantics runs imported a
checkout of dmrgpy of unknown version, since the workstation has none
installed. The models are the spinful ionic chain (stagger 0.9) and the
spinful gapped honeycomb (mass 1), with `density_interaction(U=1, V1=0.5)`
unless said otherwise. The rest of item 18 is in `bug_audit_6.md`, under
the same heading.

| Check | Oracle | Largest difference | Verdict |
|---|---|---|---|
| `get_exciton_bands` with 4 cores, 1D and 2D, dense full and TDA, `screening="rpa"`, iterative, $Q$ off the mesh | the same with 1 core | $2.2\times10^{-14}$, bit for bit in 1D | agrees |
| exciton bands of a stack of decoupled honeycomb layers, $n_k=[6,6,4]$ | the 2D BSE plus three copies of the 2D spectrum without kernel | $5.4\times10^{-14}$, flat in $q_z$ to 0 | agrees |
| a coupled stack (interlayer hopping 0.2, a $1/r$ tail across the layers) | $E(Q)=E(-Q)$, $E(Q)=E(Q+G)$, `get_bse` at $Q=0$ | $8.1\times10^{-14}$ | agrees |
| exciton amplitudes, full and TDA, $Q=0$ and off the mesh | residual against the BSE matrix, $\vert X\vert^2-\vert Y\vert^2=1$ | $2.1\times10^{-14}$, $6.7\times10^{-16}$ | agrees |
| the same | a ring TDHF with Casida's A and B written from scratch, three chains, one with a generic exchange | energies $1.2\times10^{-14}$, transition densities equal as projectors on every multiplet (up to 6-fold) | agrees |
| quantics solver, spinful honeycomb with and without Rashba 0.3 and exchange (0.1,0.05,0.15), $n_k=4$ to 16, also $Q=(0.13,0.07)$ | the dense solver | $8.3\times10^{-11}$ at $n_k=16$ | agrees; $n_k=32$ did not fit in 6 GB |
| iterative solver near degenerate clusters, honeycomb at $n_k=24$ and 32 (multiplets of 8, 3, 4 and 28), `neig` inside and just above a cluster | the dense solver | $2.3\times10^{-14}$, no level missed or doubled | agrees |
| the same on the chain at $n_k=1024$, `neig` 5 to 9 | the dense solver, and one unchunked LOBPCG | stalls at a residual $4\times10^{-6}$, energies off by up to $1.7\times10^{-8}$ | **finding 1** |
| `gauge="projection"` with `screening="rpa"` and `"crpa"`, four models with degenerate windows | the raw gauge | $\chi_0$ $1.4\times10^{-16}$, $W$ $1.3\times10^{-15}$, energies $3.2\times10^{-14}$ | agrees |
| GPU screening, double precision on the card | the numba kernel | $\chi_0$ $6\times10^{-15}$ relative, energies $4.4\times10^{-14}$ | agrees |
| GPU screening, single precision on the card | the numba kernel | $\chi_0$ $3\times10^{-5}$ to $2\times10^{-4}$ relative | **finding 2** |

So the projection gauge does not move the static polarizability, which
answers the question #1 left reasoned and not run: with `nkW=nk` the
screening reuses the gauged eigenvectors, and a polarizability is a sum
over whole multiplets, so a rotation inside one does not change it. Two
smaller observations. `get_exciton_bands` takes no `cores=`: the keyword
is passed on to the BSE, which refuses it with a `TypeError` that names
only its own options, so the pool is set with `parallel.set_cores`. And
`get_bse` has no `chi_prec`, so with the GPU switch on,
`get_bse(screening="rpa")` always screens in single precision, as
`gpu.resolve_prec` decides; a double-precision screening on the card
needs a `ScreenedInteraction` built with `chi_prec="double"` and passed as
`screening=`.

Two more checks of the list. The constrained RPA against a static
polarizability written in plain numpy from the eigenvectors of
`h.get_hk_gen()`, with the excluded transitions dropped by hand, on the
spinful honeycomb with a mass 1, Rashba 0.2 and an exchange
(0.1,0.05,0.15) at $n_k=6$: with `exclude` = ([1],[2]), ([1],[2,3]) and
([0],[2]) the largest difference is $2.8\times10^{-17}$, on a $\chi_0$ of
0.07 to 0.09, so the window removes exactly the transitions it names. A
window of the whole spectrum is refused with a `ValueError`, as the code
says. And `nkW>nk`: the coarse mesh points are points of the fine mesh,
so the direct (ladder) kernel with `screening="rpa", nkW=2nk` must give
what `V=W.get_dict()` of the fine $W$ gives. On the honeycomb with a mass 1
($U=0.6$, $V_1=0.4$), at $n_k=4$ and 6 with $n_k^W=8$ and 12, at $Q=0$ and
$Q=(0.13,0.07)$, the two agree to $10^{-14}$. The finer screening moves
the lowest exciton by $2.7\times10^{-4}$ at $n_k=4$ and $3\times10^{-5}$ at
$n_k=6$.

### Finding 1: the chunked restart of the iterative solver stalls on a dense cluster

On the chain at $n_k=1024$ (4096 pairs) the lowest exciton is a 4-fold
bound level, and above it sits a quasi-continuum of 4-fold levels spaced
by about $3\times10^{-5}$. With `neig` from 5 to 9 the block has 12
columns and `_lobpcg_lowest` (`bsetk/iterative.py`) stops at a fixed
residual, $4.0\times10^{-6}$ at `neig=5` and $5.8\times10^{-6}$ at
`neig=8`. The energies are then $8.3\times10^{-9}$ and $1.7\times10^{-8}$
off, and the 4-fold level comes back split. Raising `maxiter` from 800 to
4000 gives the same residual, so the advice of the warning does not help.
The cause is the restart: the solver runs LOBPCG in chunks of 20
iterations, each started from the Ritz vectors of the last, so that it can
stop on the residual of the wanted levels alone, and every restart throws
away the search directions. One unchunked call from the same block, with
the same preconditioner, reaches a residual of $1.8\times10^{-12}$ and an
energy error of $4\times10^{-15}$ in the same 2.6 s. No level was missed
or doubled anywhere.

Repair: each chunk is twice as long as the one before, so the restarts
become rare while the stop on the wanted residuals stays. On the chain
the energies at `neig` 5, 8 and 9 are now $4\times10^{-15}$ to
$8\times10^{-15}$ from the dense ones, with no warning, in 1.6 s instead
of 2.7 s; `neig` 1, 4 and 17 and the honeycomb at $n_k=24$ do not change
(at `neig=17` the error falls from $8.5\times10^{-13}$ to
$3.3\times10^{-14}$, in 4.4 s instead of 3.7 s). At $n_k=4096$, with no
dense reference, the runs at `neig` 4, 5, 8 and 13 give no warning, agree
on the bound level to $2.4\times10^{-15}$ and on the next one (`neig` 8
against 13) to $8.5\times10^{-13}$, and the 4-fold level at 1.80000066
comes out degenerate to $7\times10^{-13}$; before, it was split by
$4\times10^{-8}$ and the runs differed by up to $1.5\times10^{-7}$.
`tests/bse/test_bse_iterative_dense_cluster.py` fails on `e2bb317d` with
the stall warning,

```
UserWarning: LOBPCG stopped after 800 iterations with a residual 4.0e-06 on the 5 lowest excitons, above 1.0e-06: the energies are only accurate to about the residual squared over the level spacing. Raise maxiter
```

and passes after it.

### Finding 2: the single-precision screening on the card runs in TF32

The product of `_chi0_one_q` (`bsetk/screeningjax.py`) asked for no
precision, and jax runs a float32 product on an Ampere card in TF32. With
`jax_default_matmul_precision="highest"` the relative error of $\chi_0$
falls from $1.97\times10^{-4}$, $1.27\times10^{-4}$ and
$3.07\times10^{-5}$ (chain $n_k=16$, honeycomb $n_k=8$, its $2\times2$
supercell) to $1.2\times10^{-7}$ to $2.3\times10^{-7}$, the same as jax on
the CPU, and well inside the $10^{-5}$ of `tests/bse/test_screening_gpu.py`,
which failed on the card for this reason. `bsetk/chebyshevjax.py` and
`conductivitytk/nonlinearkernel.py` already ask for
`Precision.HIGHEST`. The products of `chitk/chijax.py` and
`chitk/pairchijax.py` ask for none either, and the single-precision tests
of the spin response fail on the card too, so the same cause is likely
there.

Repair: the product of `_chi0_one_q` asks for `Precision.HIGHEST`, and so
do the products of `dmtk/fulldmjax.py` (see `bug_audit_6.md`) and of
`chitk/chijax.py` and `chitk/pairchijax.py`. On the card the
single-precision tests of `tests/bse/test_screening_gpu.py` fail on
`e2bb317d`,

```
AssertionError: relative error 0.0001356603952415574
```

and pass after it. Of `tests/chi/test_chi_gpu.py`,
`test_pairchi_gpu.py`, `test_chi_backend_agreement.py` and
`test_pair_basis_reroute.py`, 15 fail on the card on `e2bb317d` and 3
after the change. The three left are the metallic case of the pair-basis
kernel, one of them in double precision (an error of $6\times10^{-9}$
against a tolerance of $9\times10^{-11}$), so TF32 is not their cause.
They fail on jax's CPU backend of the workstation too, on `e2bb317d` and
after the change alike; they were not chased. On the CPU both trees pass
every other test named here, since TF32 exists only on the card. The
price of `HIGHEST`, timed on the card after a warm-up: the
single-precision $\chi_0$ of the honeycomb $3\times3$ and $4\times4$
supercells with a mass (36 and 64 orbitals, $n_k=12$) takes 0.270 s and
0.992 s against 0.209 s and 0.889 s in TF32, 29% and 12% more, and stays
9 and 12 times faster than double precision (2.35 s and 12.4 s); the
single-precision density matrix of a 256-orbital supercell at $n_k=8$
takes 0.077 s on both trees. Not surveyed for the same
cause: the other jax modules that ask for no precision,
`scftk/vjinteraction_jax.py`, `scftk/densitydensity_jax.py`,
`kpmtk/kpmjax.py`, `kpmtk/pairmomentsjax.py`, `htk/eigenvectorsjax.py`,
`algebratk/chebfilterjax.py`, `keldyshtk/current_jax.py` and
`transporttk/kappa_jax.py`. Several run in double precision only, where
TF32 does not apply, but none was checked.
