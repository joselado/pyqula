# Combinations of existing methods worth a prototype

Status, 28 November 2026: **a plan; candidate 2 is now built as an internal engine and
measured** (see "Built and measured" under it), candidates 1 and 3 are not. Every gain
quoted for 1 and 3 is an estimate. This file records which pairings of pieces the package already
has could give a method that reaches a new regime, what was checked in the code and in the
literature, and the smallest measurement that decides each one.

## Summary

Three combinations of existing pieces could open new regimes. (1) An AAA rational fit on a
Chebyshev resolvent taken at a wide broadening, for in-gap states on $10^5$ to $10^6$
sites: the cheapest to decide, with one Yu-Shiba-Rusinov test. (2) Time-dependent
Hartree-Fock applied as an operator on the truncated density matrix of the sparse KPM mean
field, for magnons and excitons of large non-periodic itinerant states: the largest
payoff, and a new engine. It was built the same day as `bsetk/realspace.py` and measured:
it converges with the radius on chains and needs about 7 hops on the honeycomb lattice. (3) The Kondo and spinon mean fields on the sparse KPM engine: a
port. Novelty was checked with eight web searches only.

## How the candidates were chosen

A pairing was kept only if three things hold. The cheap piece is the bottleneck after
combining (a linear-scaling ground state under a dense kernel opens nothing). A physical
regime that is out of reach today opens. A dense route at small size, already in the
package, can serve as the oracle.

The recommended order is 1, then 2, then 3. Candidate 1 needs no new engine and is decided
in an afternoon. Candidate 2 is the real project.

Before any of them is built as a feature, the rule of the `new-feature` skill applies: a
formalism that is not in the codebase starts from an arXiv paper read from its source and
an open-source benchmark. The papers below are the starting points found so far, not yet
read in full.

## 1. AAA rational fit on a Chebyshev resolvent

**Idea.** Compute the local Green's function $G_{ii}(E+i\eta)$ at a wide broadening $\eta$
with a Chebyshev expansion at complex energy. The coefficients fall as $|q|^n$, so no
kernel is needed and about $\ln(1/\mathrm{tol})\,W/\eta$ moments are enough, with $W$ the
bandwidth. Then fit the samples along $E$ with the AAA rational interpolant and read the
poles and the residues. An isolated pole is the exact ansatz of the fit, so its energy
comes out at a resolution far below $\eta$.

**What exists.**

- `aaatk/aaa.py`, the AAA fit. It is used today only for lead self-energies
  (`keldyshtk/current.py`, `transporttk/didv.py`, `qtcitk/selfenergy_qtci.py`).
- `bsetk/chebyshev.py`, the complex-energy Chebyshev resolvent, for the Tamm-Dancoff BSE
  block only.
- `kpmtk/ldosmap.py`, the block recursion that gives the diagonal moments of every site at
  once.

**What is new.** The complex-energy resolvent of $H$ itself. It is the open item "an exact
Lorentzian for the KPM DOS" of [`chebyshev_methods.md`](chebyshev_methods.md), so half of
this candidate is already on the list.

**Regime.** In-gap states (Yu-Shiba-Rusinov, Majorana, vortex cores, impurity levels, flat
bands) on $10^5$ to $10^6$ sites. With the Jackson kernel, two levels split by
$\varepsilon$ need about $W/\varepsilon$ moments. Here $\eta$ is set by the gap $\Delta$,
so the estimate of the saving is $\Delta/\varepsilon$.

**Incumbents.** ARPACK gives a few states of one matrix. `embeddingtk/ingap.py` minimizes
a DOS scan. This route would give the poles on every site from one recursion, and it may
give resonances inside a continuum, which neither of the two does.

**Most likely killers.**

- The continuation is ill-conditioned when the poles are close to a continuum or to each
  other, compared with $\eta$. A dense in-gap band is not resolvable.
- The fit cost per site. The header of `aaatk/selfenergy_aaa.py` records that fewer solves
  did not give less wall time for the lead self-energies.
- The moments must be deterministic (one start vector per site), since a stochastic trace
  puts a noise floor on the continuation.

**Deciding measurement.** One Yu-Shiba-Rusinov impurity in a 2D s-wave superconductor: the
energy of the bound state against the number of moments, for AAA on the resolvent, for the
Jackson KPM and for ARPACK on the same sparse matrix. Then two impurities, to see at which
splitting the fit stops separating the two levels.

**Novelty.** A known idea. Poles from Chebyshev moments is the low-storage filter
diagonalization of Mandelshtam and Taylor (J. Chem. Phys. 106, 5085, 1997). No AAA variant
and no use in a tight-binding code was found in two searches.

## 2. Matrix-free TDHF on the truncated density matrix

**Idea.** The linearized time-dependent Hartree-Fock equation needs only the mean-field
Hamiltonian and the ground-state density matrix,

$$L[X] = [H_{MF}, X] + [V[X], \rho_0] ,$$

with $X$ the change of the density matrix and $V[X]$ the mean field it induces. In a
gapped or finite-temperature state $X_{ij}$ decays with $|r_i-r_j|$, even when the mode is
extended, so $X$ is a banded matrix and one application of $L$ costs the number of sites
times the volume of the ball. The response of a probe then follows from a Chebyshev
resolvent of $L$, with no eigenstate.

**What exists.**

- The sparse KPM mean field with `kpm_radius`
  ([`sparse_kpm_mean_field.md`](sparse_kpm_mean_field.md)) gives $H_{MF}$ and $\rho_0$ as
  sparse matrices at $10^5$ sites.
- The pair-basis TDHF and its Casida metric ([`magnons_tdhf.md`](magnons_tdhf.md)), the
  oracle at small size.
- The operator-on-vector Chebyshev resolvent of `bsetk/chebyshev.py`, Tamm-Dancoff only.
  The non-Tamm-Dancoff case is open in
  [`kpm_excitonic_optics.md`](kpm_excitonic_optics.md).

**What limits today.** The pair-basis ladder has $N(z+1)$ pairs, linear in the sites, but
its bubble comes from a diagonalization and its inversion is dense in the pairs.
`h.get_kpm_chi()` gives only the bare response of total operators, from two-index moments,
so a site-resolved dressing built on it is not linear. This candidate is therefore a new
engine, not a new option of an existing one.

**Regime.** Magnons, excitons and plasmons of itinerant states with no small unit cell:
skyrmions, domain walls, atomistic moiré magnets, quasicrystals, disorder. Linear spin-wave
theory needs a spin model there, and a flat-band or itinerant magnet does not have one.

**Expected scaling.** Sites times ball volume times $W/\delta$ moments, per probe. In a
metal at low temperature $X$ is not short ranged and the truncation does not apply.

**Most likely killers.**

- A truncated $\rho_0$ is not idempotent, so the projection on particle-hole pairs leaks
  near $\omega=0$, which is where the Goldstone mode lives.
- The truncation can break the Casida metric and give complex frequencies, on which a
  Chebyshev recursion diverges. A complex-energy expansion tolerates an imaginary part
  below $\delta$ only.
- The exchange term of an extended interaction makes $V[X]$ as wide as the interaction.

**Deciding measurement.** The Goldstone residual, the acceptance test of every magnon
route in the package, against the truncation radius of $X$ and of $\rho_0$. On a small
gapped antiferromagnet (a Hubbard chain or a honeycomb cell of about 100 sites), with a
dense $L$ masked to a band and the pair-basis route as oracle. No sparse engineering is
needed for it. If the residual falls exponentially with the radius, the method works.

**Novelty.** The ingredients are known, the combination was not found.

- Linear-scaling TDHF and TDDFT with a localized density matrix: quantum chemistry, 1999
  to 2015 (Liang, Yokojima and Chen; Yam, Yokojima and Chen; Challacombe,
  arXiv:1001.2586; O'Rourke and Bowler for the real-time form). arXiv:1303.0259 notes
  that truncating the response matrix removes long-range charge-transfer states.
- Liouville-Lanczos magnons in plane-wave TDDFT: turboMagnon (arXiv:2203.01120) and
  arXiv:2409.19504.
- KPM for linear spin waves: arXiv:2312.08349, in Sunny.jl. How it handles the indefinite
  metric was not verified; read it from the source before using it as the starting paper.
- Real-space TDHF of a quasiperiodic 1D moiré system: arXiv:2510.04132.
- No linear-scaling version for itinerant tight-binding magnets was found in three
  searches.

### Built and measured, 28 November 2026

The measurements below can be repeated with
[`realspace_tdhf_measure.py`](realspace_tdhf_measure.py) (`chain`, `honeycomb`, `cost`).

**What was built.** `src/pyqula/bsetk/realspace.py`, class `TruncatedTDHF`, an internal
engine with no `Hamiltonian` method and no user documentation yet. It takes a converged
spinful mean field, 0D or a supercell converged at the Gamma point only, and stores $X$ and
$\rho_0$ on the pairs of sites within `radius` hops of the site graph of $H$ (the hops of
`kpmtk/truncation.py`). $V[X]$ is the linear Hartree-Fock functional of every channel of
`interaction_channels`, so U, V1 and the transverse rung of an exchange J are all in. The
response $\chi_{AB}(\omega)=\mathrm{Tr}[A(\omega+i\delta-L)^{-1}f([B,\rho_0])]$ is a
Chebyshev expansion of $L$ at complex energy, with the series of `bsetk/chebyshev.py`, one
recursion for all the frequencies. $L$ is not Hermitian, so the recursion stops with an
error if its vectors grow by more than $10^3$, which is what a complex frequency does.
$\rho_0$ comes from a dense diagonalization (`rho="exact"`) or from the truncated KPM
density matrix (`rho="kpm"`, `get_dm_kpm_sparse`), which never forms a dense matrix. The
source paper is Challacombe, arXiv:1001.2586 (read from its TeX). It writes the same
operator, $L[v]=[F,v]+[G[v],P]$, and keeps the particle-hole structure with the
annihilation $f(X)=PXQ+QXP$, which is the option `project=True` here. The Chebyshev
expansion of a non-Hermitian matrix with a real spectrum is the one of arXiv:2312.08349
(KPM for linear spin waves), which expands $f(\tilde I D)$ directly.

**Checks without truncation** (`tests/magnon/test_realspace_tdhf.py`, 14 tests, about one
minute on one core):

- $H_0+V[\rho_0]$ gives back the converged Hamiltonian to 1e-12, for U, U+V1 and U+J1.
- The spectrum of $L$ on the pattern is the pair-basis TDHF spectrum of
  `spinflip.magnon_energies(channel="all")` to 1e-13 on a 10-site Neel ring, with the
  moments along z and tilted. In the prototype it also matched the brute-force Casida
  matrix of `tests/magnon/test_exchange_rung.py` to 1e-11 to 6e-10.
- The Goldstone residual of the exact operator is 3e-12 on the ring, 2.7e-10 and 6.3e-10
  on the 72- and 200-site honeycomb cells.
- The Chebyshev resolvent of the non-Hermitian $L$ gives the response of its dense
  eigendecomposition to 3e-8 of a peak of 28.
- `rho="kpm"` (npol 300) gives $\rho_0$ to 7.5e-8 and the response to 5e-5 on a 200-site
  ring at 4 hops. On a 40-site ring with U=4, J1=1, tilted off the z axis, where $\rho_0$
  is not symmetric, it gives $\rho_0$ to 8.5e-8; its transpose would be off by 0.7.

**Cost.** On chains of 200 and 800 sites at 4 hops (36 stored entries per site), one
application of $L$ costs 0.11 to 0.16 µs per entry without the projection and 0.7 µs with
it, the same at both sizes, so it is linear in the number of sites. The projection
multiplies by $\rho_0$ on both sides, and the intermediate $\rho_0 X \rho_0$ reaches three
radii. On the 200-site honeycomb cell it made a whole response 20 to 30 times slower
(287 s against 10 s at 6 hops, 520 s against 16 s at 8). A $10^5$-site chain at 4 hops
has $3.6\times10^6$ entries, so about 2.6 s per application with the projection. A whole
response needs about $21\,s/\delta$ applications, with $s$ the spectral radius of $L$
(6 to 7.4 here), which is about 1300 to 1500 at $\delta=0.1$. All the times were taken on
one pinned core while other single-core runs used neighbouring cores, so they give the
scaling, not a rate. The 2D cost was not measured beyond 200 sites.

**The response converges with the radius below the particle-hole gap, and not above it.**
On a Neel ring of 40 sites with a second-neighbour hopping $t_2=0.3$ (not bipartite),
U=4, gap 2.86, $q=2\pi/40$, $\delta=0.05$, error relative to the peak of the exact
response:

| radius (hops) | 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| error of $\rho_0$ | 4.4e-3 | 1.9e-4 | 9.0e-6 | 4.5e-7 |
| response, $\omega$ below the gap | 4.3e-2 | 2.4e-4 | 1.4e-5 | 7.3e-7 |
| response, $\omega$ in the continuum | 4.2e-3 | 4.0e-3 | 3.3e-3 | 2.2e-3 |

Below the gap, the error of the response follows the error of $\rho_0$, within a factor of
1.2 to 1.6 from 4 hops on (ten at 2 hops). Inside the Stoner continuum, $X$ is long ranged in the electron-hole distance. It
decays only through the broadening, over about $v/\delta$, which is 20 sites here. So the
error there is set by $\delta$ and falls slowly with the radius. With $\delta=0.2$ it is
2.3e-3, 1.1e-3 and 3.7e-4 at 4, 6 and 8 hops, while below the gap it reaches 1e-8 at 8.
This is the plan's "X decays in a gapped state" with its condition stated: it holds for the frequencies inside the gap, which is where an
insulator's magnons are.

**The projection is needed, and it is not enough in 2D.** Without it, the truncated $L$
has complex frequencies: on the U=4 Neel chain of 40 sites, Im 8.9e-2 at 3 hops and
4.5e-4 at 6; at U=2.5 (gap 1.25) at 3, 4, 8 and 10 hops; with $t_2=0.3$, Im 9.7e-2 at 2
hops and 8.2e-4 at 6. On the honeycomb cell the recursion diverged at 3 and 5 hops. With
the projection, no frequency had an imaginary part above 1e-14 on any chain at any radius.
On the 72-site honeycomb cell (U=4, gap 2.69) it still had Im 1.2e-2, 2.2e-3 and 5.5e-3
at 2, 3 and 4 hops. On the 200-site cell Im was not measured (the dense spectrum is too
large); the recursion went through only because those values are below $\delta=0.1$. So
in 2D, Im sets a lower bound on the usable $\delta$. McWeeny purification of the truncated
$\rho_0$ ($3\rho^2-2\rho^3$, truncated again) did not cure it: at 3 hops it lowered the
error from 0.35 to 2.8e-2 after three steps, and at 2 hops it made the recursion diverge.

On the honeycomb, the ball of $R$ hops holds 10, 19, 31, 46 and 64 sites at $R=2$ to 6,
against $2R+1$ on a chain, while $\rho_0$ falls per hop about as on the chain (3.9e-2,
9.8e-3, 7.4e-3, 2.4e-3, 2.4e-3; it falls in steps of two hops). On the 200-site cell
(U=4, gap 2.79, $\delta=0.1$, $q$ the smallest of the cell), maximum over $\omega$ from 0
to 4, continuum included:

| radius (hops) | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| with the projection | 1.0 | 0.81 | 0.37 | 6.5e-2 | 4.4e-2 |
| without | 0.75 | diverges | 5.7e-2 | diverges | 2.5e-2 |

The same cell with the error split at $\omega=2.48$, three broadenings below the gap, and
the scale of the expansion fixed to the one of the untruncated operator:

| radius (hops) | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| sites in the ball | 31 | 46 | 64 | 85 | 109 |
| error of $\rho_0$ | 7.4e-3 | 2.4e-3 | 2.4e-3 | 6.9e-4 | 5.6e-4 |
| with the projection, below the gap | 0.37 | 6.5e-2 | 4.4e-2 | 3.5e-3 | 4.6e-3 |
| with the projection, in the continuum | 9.3e-3 | 1.7e-2 | 1.8e-2 | 4.9e-3 | 5.3e-3 |
| without, below the gap | 5.7e-2 | diverges | 2.5e-2 | 1.9e-2 | 3.7e-3 |
| time of one response with / without the projection (s) | 102 / 5 | 185 / 7 | 287 / 10 | 391 / 13 | 520 / 16 |

So on the honeycomb the error below the gap is not a continuum effect, unlike on the chain.
It converges with the radius, from 7 hops on at about 5 to 8 times the error of $\rho_0$,
where on the chain the factor is 1.2 to 1.6. It also starts from much higher up: at 4 hops it is 0.37, where the chain
is at 2.4e-4. At 8 hops the ball holds 109 of the 200 sites, so this cell cannot go
further.

**The Goldstone residual is not the acceptance test.** The plan named it as the deciding
measurement. Without the projection it is exact (1e-11 to 6e-10) at every radius on the
Neel chain with $t_2$, and at every even radius on the bipartite chain and honeycomb,
while the same operators have complex frequencies and wrong responses. The reason is that
$V$ reads $\rho_0$ only within the range of the interaction, so $V[\rho_R]=V[\rho_0]$. The
residual then reduces to $[G,[T,\rho_{\rm out}]]$ on the edge of the ball, with $T$ the
spin-independent hopping and $\rho_{\rm out}$ the entries dropped. On the bipartite
lattices at an even radius the dropped entries next to the edge connect the two
sublattices and carry no spin, which is why the residual vanishes there. On the chain with
$t_2$ the dropped entries between sites of the same sublattice do carry spin, and the
residual still vanishes at every radius. This is a symmetry of the state: the translation by
two sites and an inversion make the two dropped entries in each term of $[T,\rho_{\rm out}]$
equal, so they cancel. The derivation, and a disordered ring where it fails, are in
"Non-collinear states and the charge response" below. With the projection the residual follows the error of $\rho_0$ (1.3e-3, 2.8e-4,
6.2e-5 and 7e-7 at 3, 4, 5 and 8 hops with $t_2$), which is honest but adds nothing to the
response error. The test that decides is the response below the gap against the untruncated
operator, together with the imaginary part of the spectrum.

**Verdict.** On chains the method works as the plan hoped, with the projection: the error
below the gap is exponential in the radius at about the error of $\rho_0$, with no complex
frequency, at a cost linear in the number of sites. On the honeycomb lattice at a gap of
2.8 it needs 7 hops (85 sites in the ball) for 4e-3 below the gap, keeps small complex
frequencies at small radius, and the projection that it needs costs 20 to 30 times the bare
operator. A
smaller gap makes all of this worse: on the U=2.5 chain (gap 1.25) the error of $\rho_0$
is still 2.5e-3 at 10 hops, against 4e-5 at U=4. So the 2D
targets of the plan (skyrmions, moiré magnets) are not reached yet. What would change that:
a projection that does not form $\rho_0X\rho_0$ on three radii (for example a polynomial
purification of $\rho_0$ applied as an operator), and a measurement of Im on a 2D cell
large enough to pass 8 hops.

**Not done.** No `Hamiltonian` method, no user guide section, no example. Not tried: Nambu
Hamiltonians (refused), the exciton response, and a system with more than 200 sites in 2D.
The charge response and a non-collinear state, and finite temperature and metals, were
measured the next day, in the subsections below.

### Non-collinear states and the charge response

Measured on 29 November 2026. The tests are in `tests/magnon/test_realspace_tdhf.py`.

**The 120-degree state, untruncated.** The triangular lattice at half filling, U=8, and
also U=6 with J1=1. It is converged from a seeded spiral at the Gamma point of a 3x3 cell
(nk=1), and then the plane of the spiral is tilted off every axis. No spin frame makes this
state collinear. So every spin rotation moves it: the three Goldstone drives $[G,\rho_0]$
have norms 1.49, 1.87 and 1.54, where on a collinear state one of them is zero.

- The spectrum of $L$ is the one of `spinflip.magnon_energies(channel="all")` to 4e-14 for
  U and to 1.1e-13 for U+J1. Both routes give 78 positive frequencies and three zero modes.
- The Goldstone residual is 2.9e-11 (U) and 2.0e-11 (U+J1), with the SCF at tol 1e-11. On
  a 6x6 cell converged at tol 1e-9 it is 1.0e-8. It sits at the SCF tolerance.

**The 120-degree state, truncated.** The 6x6 cell, 36 sites, U=8, gap 3.09. The probe is
the transverse spin response at the first reciprocal vector of the cell, $\delta=0.1$, with
$\omega$ from 0.05 to 0.3 below the gap, and the scale of the expansion fixed to the one of
the untruncated operator:

| radius (hops) | 1 | 2 |
|---|---|---|
| sites in the ball | 7 | 19 |
| error of $\rho_0$ | 1.6e-2 | 4.6e-3 |
| with the projection, response below the gap | 0.43 | 2.2e-2 |
| with the projection, largest Im of the spectrum | 2.6e-9 | 1.6e-5 |
| without, response below the gap | diverges | 0.41 |
| without, largest Im of the spectrum | 0.19 | 2.6e-2 |

At three hops the ball (37 sites) already holds the whole cell. A 9x9 cell would reach four
hops, but its mean field did not converge at nk=1 (the error stayed at 5e-5 after 3000
iterations at mix 0.2). So the spiral behaves like the honeycomb Neel state: the projection
is needed and it lowers Im by three to eight orders of magnitude, but two hops still leave
an error of 2e-2.

**The charge response, untruncated.** The response $\chi_{n(-q)n(q)}$, with
$n(q)=\sum_i e^{iqr_i}n_i$. The reference shares no code with the engine. It is a
four-index tensor of U and V1 written from scratch, first checked to give back the
converged mean field (to 1e-11), then the Casida matrix $[[A,B],[-B^*,-A^*]]$ in the
eigenbasis of $H$, solved at each frequency. On rings of 12 sites, $q=2\pi\cdot2/12$,
$\delta=0.1$, $\omega$ from 0.05 to 6, relative to the peak:

| state | gap | difference |
|---|---|---|
| Neel, U=4 | 3.08 | 9.5e-10 |
| Neel, U=4, V1=0.5, along z | 2.87 | 8.7e-10 |
| the same, tilted | 2.87 | 8.7e-10 |
| nonmagnetic, staggered potential $\pm1$, U=2, V1=0.8 | 2.83 | 1.0e-9 |

The density response of the Neel ring is the same with the moments along z and tilted, as it
must be.

**The charge response, truncated.** Rings of 40 sites, $\delta=0.1$, the scale fixed, error
relative to the peak of the exact response in each window. Below the gap the charge
response has no pole: on a 16-site ring, for U, U+V1 and the staggered state, at two
momenta, no mode below the gap carries a weight above 1e-6 of the largest (the magnons
carry none). There is only the tail of the continuum, and near the gap edge that tail has a
long-ranged $X$, as the spin response has inside the continuum. Small $q$ makes it worse:
the response there is small, since it vanishes at $q=0$ where the density is conserved. So
three windows are shown. The Neel ring (U=4, V1=0.5, tilted, gap 2.87):

| radius (hops) | 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| error of $\rho_0$ | 3.3e-2 | 7.1e-3 | 1.7e-3 | 4.5e-4 |
| $q=2\pi/20$, $\omega$ up to the gap minus 0.3 | 0.48 | 0.16 | 5.1e-2 | 1.5e-2 |
| $q=2\pi/20$, $\omega$ up to half the gap | 0.23 | 3.4e-2 | 4.3e-3 | |
| $q=\pi/2$, $\omega$ up to the gap minus 0.3 | 4.6e-2 | 3.5e-3 | 2.5e-4 | |
| $q=\pi/2$, continuum (gap plus 0.3 to 2) | 0.93 | 0.30 | 5.0e-2 | |
| without the projection, $q=2\pi/20$, up to half the gap | 12 | 2.0 | 0.77 | |

The nonmagnetic ring (staggered potential $\pm1$, U=2, V1=0.8, gap 2.83):

| radius (hops) | 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| error of $\rho_0$ | 3.6e-2 | 8.6e-3 | 2.3e-3 | 6.5e-4 |
| $q=2\pi/20$, $\omega$ up to the gap minus 0.3 | 0.68 | 0.28 | 9.9e-2 | 3.2e-2 |
| $q=2\pi/20$, $\omega$ up to half the gap | 0.28 | 4.5e-2 | 6.3e-3 | |
| $q=\pi/2$, $\omega$ up to the gap minus 0.3 | 7.4e-2 | 5.0e-3 | 5.4e-4 | |
| $q=\pi/2$, continuum (gap plus 0.3 to 2) | 0.94 | 0.42 | 5.7e-2 | |
| without the projection, $q=2\pi/20$, up to half the gap | 12 | 2.0 | 0.89 | |

So the charge response converges with the radius, magnetic or not, but not as well as the
spin response. Deep in the gap, or at a large $q$, the error falls by 7 to 14 per two hops,
as fast as or faster than the error of $\rho_0$. Near the gap edge at small $q$ it falls by
3, and at 8 hops it is still 1.5e-2 to 3e-2, 30 to 50 times the error of $\rho_0$, where
the spin response was at 1.2 to 1.6 times. Without the projection the error is above 0.7 at
6 hops. The magnon pole is what makes the spin response easy: its $X$ is a bound
particle-hole pair. A charge probe without an exciton below the gap sees only the
continuum.

**The Goldstone residual without the projection, derived.** Write $R$ for the restriction
to the pattern, $\rho_R=R(\rho_0)$ and $\rho_{\rm out}=\rho_0-\rho_R$. If the interaction
reaches no farther than the pattern, $V[\rho_R]=V[\rho_0]=V_0$. The interaction has no
spin-orbit coupling, so $V[[G,X]]=[G,V[X]]$ for a spin generator $G$, and $[H,G]=[V_0,G]$
since the hopping $T$ is spin independent. With the Jacobi identity,

$$L_R[[G,\rho_R]] = R\big([[H,G],\rho_R] + [G,[H,\rho_R]] + [[G,V_0],\rho_R]\big)
= -[G, R([H,\rho_{\rm out}])] .$$

This identity holds to 1e-11 on every state tried, with U, V1 and J1. $[G,\cdot]$ keeps only
the spin part of $R([H,\rho_{\rm out}])$. On a chain with $t_1$ and $t_2$ the pattern of $R$
hops holds the distances up to $2R$, and $R([T,\rho_{\rm out}])$ lives at the distances $2R$
and $2R-1$. Write $m(a,b)$ for the spin part of $\rho_{ab}$. At the distance $2R$,

$$t_1\,[m(i-1,i+2R)-m(i,i+2R+1)] + t_2\,[m(i-2,i+2R)-m(i,i+2R+2)] ,$$

and at $2R-1$ the term $t_2\,[m(i-2,i+2R-1)-m(i,i+2R+1)]$. The $t_2$ terms are differences
of two entries one magnetic cell apart, so the translation by two sites cancels them. The
$t_1$ term is a difference of two entries at the odd distance $2R+1$ that start on the two
sublattices. An inversion about a site, with Hermiticity and a real $m$ (a collinear state
of a real Hamiltonian), maps one onto the other, so they are equal and cancel. In the Neel
state there is more: the inversion about a bond centre exchanges the sublattices and flips
the spin, so $m$ vanishes at every odd distance. Without $t_2$ the edge is at the distance
$R$, and at an odd radius the $t_1$ term is $2t_1m$ at an even distance, which is not zero.
That is the odd-radius failure on the bipartite chain.

This takes the hopping $T$ for $H$. The bond part of $V_0$, the Fock term of V1 and J1, is
spin independent on the Neel states (its spin part is 2e-16), so it only renormalizes
$t_1$. On the state with a staggered potential and J1 it carries spin (1.1e-2), and the
residual still vanishes. $H$ has the same translation and inversion as $\rho_0$, so the
same argument should apply; that step was measured, not written out.

On rings of 24 sites with $t_2=0.3$ and U=4, tilted off every axis, the residual without
the projection (relative to the bandwidth) at 1 to 4 hops:

| state | spin part at odd distances | its difference between the sublattices | residual |
|---|---|---|---|
| Neel | 8e-16 | 8e-16 | 7.5e-12 at every radius |
| Neel, U+J1=1 | 6e-16 | 6e-16 | 5.6e-12 |
| Neel, U+V1=0.5 | 4e-16 | 7e-16 | 8.1e-12 |
| Neel, staggered potential $\pm0.5$ | 5.0e-2 | 8e-16 | 7.0e-12 |
| the same with J1=1 | | | 5.5e-12 |
| dimerized $t_1$, $1\pm0.2$ | 6e-16 | 7e-16 | 8.4e-12 |
| random potential in $[-0.3,0.3]$ | 2.8e-2 | 3.3e-2 | 1.2e-3, 3.0e-4, 6.4e-5, 1.1e-5 |
| Neel without $t_2$ | 9e-16 | 1e-15 | 6.8e-2, 8e-12, 1.2e-2, 8e-12 |

The staggered potential puts spin at odd distances, but the site inversion makes it the
same on both sublattices. Its moments stay equal on the two sublattices (0.75), so it is a
Neel state, not a ferrimagnet. The dimerized chain has no site inversion, but its bond
inversions make the odd-distance spin vanish. Only the random potential, with no symmetry
at all, gives a residual, and it falls with the radius as the error of $\rho_0$. A
non-collinear state breaks it too: on the 3x3 spiral at one hop the residual without the
projection is 5.3e-2 (2.9e-2 with it). So the vanishing residual says that the state is
symmetric, not that the truncated operator is right, which is why it is not an acceptance
test.

**Not tried.** A true ferrimagnet (unequal sublattices), a doped state, the exciton
response, and the spiral beyond two hops (the 9x9 cell did not converge).

**Tests added.** Fourteen, in seven functions; the file now has 28. The spiral spectrum and
its Goldstone mode (U and U+J1), the real spectrum of the projected spiral at one hop on the
3x3 cell (Im 3e-15 with the projection, 0.30 without), the convergence of the spiral
response from one to two hops on the 6x6 cell (marked slow, 55 s on one core of a busy machine; its untruncated
reference leaves out the projection, which with the exact $\rho_0$ changes the response by
7e-15 and costs seven times more), the charge response against
the Casida matrix, its convergence with the radius on a tilted Neel ring and on the
staggered one (24 sites, $\delta=0.2$, half the gap), the identity above, and the
symmetric and the disordered rings of the last table.

### Finite temperature and metals

Measured on 29 November 2026. The scripts are not kept. The tests are
`tests/magnon/test_realspace_tdhf_temperature.py`.

**What was added.** A keyword `T` of `TruncatedTDHF`, default 0. At $T>0$ the density
matrix is $\rho_0=f(H)$, with $f$ the Fermi function at the Fermi level zero, from the
eigenvalues (`rho="exact"`) or from the KPM density matrix at the same $T$ (`rho="kpm"`,
`get_dm_kpm_sparse(T=...)`). $T=0$ runs the code of before. $T$ has to be the
temperature the mean field was converged at. On a ring converged at $T=0.1$ the
Goldstone residual is 1.5e-11 with $\rho_0$ at $T=0.1$, and 2.2e-2 and 4.2e-2 with $\rho_0$ at
0.05 and 0.2.

**The projection is refused at $T>0$.** In the eigenbasis of $H$, $PXQ+QXP$ multiplies
$X_{ab}$ by $f_a+f_b-2f_af_b$. At $T=0$ this is 0 or 1, a projector. At $T>0$ it is
neither, so it changes the operator even with no truncation. Forced on the untruncated
operator of the paramagnetic ring below, it gives an error of 0.72, 0.85 and 0.86 of the
peak at $T=0.05$, 0.1 and 0.2. At $T>0$ the response space is spanned by $|a\rangle\langle
b|$ with $f_a\neq f_b$. The drive $[B,\rho_0]$ lies in it and $L$ keeps it invariant, so
with no truncation `project=False` is exact. The default, `project=None`, projects at
$T=0$ and not at $T>0$; `project=True` with $T>0$ raises a `ValueError` that names
`project=False`. The exact projection on the range of
$[\cdot,\rho_0]$ needs a pseudo-inverse of that map, which is not local. It was not tried.

**Validation against the pair-basis ladder.** A ring of 12 sites, U=3, filling 0.2, a
random onsite energy of 0.05 so that no two levels are degenerate, converged at $T$ from a
ferromagnetic guess, and rotated. The loop ends in a spin spiral (site moments of 0.1, a
total moment of 1e-2 at $T=0.1$), so the state is not collinear. $\chi_{S^-S^+}(q=4\pi/12,\omega)$ for $\omega$ from 0.1 to 3,
$\delta=0.1$, against `pair_chi_rpa` at the same $T$ (whose pole of $e_a-e_b$ sits at
$-\omega$). `pair_chi0` gives every degenerate pair, a state with itself among them, the
weight $i\delta f'$. It stands for the intraband continuum of a k-mesh. The equation of
motion of an isolated system has no such term: a diagonal $X_{aa}$ does not move. With
that weight switched off:

| $T$ | 0 | 0.02 | 0.05 | 0.1 |
|---|---|---|---|---|
| difference, relative to the peak | 7.9e-9 | 7.9e-9 | 2.2e-8 | 1.3e-8 |
| with the $i\delta f'$ weight kept | 7.9e-9 | 3.9e-5 | 4.9e-3 | 4.8e-2 |

With the weight kept, the difference is largest at the lowest frequency, $\omega=0.1$, and
is 4.6e-4 and 1.6e-3 above $\omega=1$ at $T=0.05$ and 0.1. In a non-collinear state
$S^+$ has an element between a state and itself, which is how the weight enters. On a
collinear saturated ferromagnet (U=3, 40 sites at $T=0.05$ and 20 sites at $T=0.1$) the
unchanged ladder agrees to 1.0e-9 and 1.2e-9. The Goldstone residual of the thermal operator is 1e-11 at every $T$.
`rho="kpm"` at $T=0.1$, on the 12-site ring at 3 hops, gives $\rho_0$ to 8.6e-4, 2.2e-4, 5.7e-5 and 1.4e-5 at npol 150,
300, 600 and 1200: the Jackson kernel smooths the Fermi function and the error falls as
$1/n_{pol}^2$. The response with `rho="kpm"` at $T>0$ was not measured.

**Two metallic rings.** Both have a closed shell at $T=0$, so that $\rho_0$ is defined
there. The momentum is $q=4\pi/N$, $\delta=0.1$ unless stated, the ferromagnet has its
moments along z, and the error is relative to the peak of the untruncated response at the same $T$. "Low
$\omega$" is 0 to 0.5, which holds the continuum (around $v_Fq\approx0.19$ for the
paramagnet, smeared by $T$), "high $\omega$" is above 0.55. The frequencies go from 0 to 4 in steps of 0.05. A finite
ring has a level spacing at the Fermi level, 0.097 on the 80-site ring, so $T=0.05$ is
below it and $T=0.1$ and 0.2 are above.

The paramagnet: 80 sites, 34 electrons, U=2, $v_F=1.24$. $\rho_0$ decays as a power law at
$T=0$ ("dropped" is the largest entry outside the pattern):

| radius (hops) | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| $T=0$, $\rho_0$ dropped | 9.7e-2 | 4.6e-2 | 4.6e-2 | 2.7e-2 | 2.0e-2 | 1.9e-2 |
| $T=0$, low $\omega$ | 0.62 | 7.6e-2 | 0.21 | 3.3e-2 | 2.0e-2 | 6.5e-3 |
| $T=0$, high $\omega$ | 1.3e-2 | 2.5e-4 | 1.2e-4 | 2.8e-6 | 5.7e-8 | 6.4e-9 |
| $T=0$, with the projection, low $\omega$ | 0.99 | 0.97 | diverges | 0.95 | 0.89 | 0.80 |
| $T=0.05$, $\rho_0$ dropped | 9.4e-2 | 4.0e-2 | 4.0e-2 | 1.9e-2 | 1.1e-2 | 8.6e-3 |
| $T=0.05$, low $\omega$ | 0.62 | 5.4e-2 | 0.18 | 3.3e-2 | 1.3e-2 | 3.1e-3 |
| $T=0.1$, $\rho_0$ dropped | 8.6e-2 | 3.0e-2 | 2.8e-2 | 1.0e-2 | 3.6e-3 | 1.5e-3 |
| $T=0.1$, low $\omega$ | 0.59 | 6.6e-2 | 0.13 | 2.0e-2 | 4.5e-3 | 6.7e-4 |
| $T=0.2$, $\rho_0$ dropped | 6.2e-2 | 1.8e-2 | 1.0e-2 | 3.4e-3 | 6.3e-4 | 1.2e-4 |
| $T=0.2$, low $\omega$ | 0.50 | 9.8e-2 | 5.8e-2 | 8.9e-3 | 5.5e-4 | 3.2e-5 |

At high $\omega$ the error falls exponentially at every $T$, $T=0$ included, to 1e-10 at
16 hops. At low $\omega$ it is not monotonic at small radius (6 hops is worse than 4 up
to $T=0.1$), and from 8 hops on it falls as $e^{-R/\ell}$. The rate $1/\ell$, from 8 and
16 hops:

| | $T=0$ | $T=0.05$ | $T=0.1$ | $T=0.2$ |
|---|---|---|---|---|
| $\delta=0.05$ | | | 0.29 | |
| $\delta=0.1$ | 0.20 | 0.30 | 0.43 | 0.70 |
| $\delta=0.2$ | 0.48 | | 0.65 | |
| $\pi T/v_F$ | 0 | 0.13 | 0.25 | 0.51 |
| decay rate of $\rho_0$ | 0.04 | 0.10 | 0.24 | 0.42 |

So at $T=0$ the error does decay, but only through the broadening, as inside the
continuum of the insulator. $T$ adds a rate close to $\pi T/v_F$, the decay rate of the
thermal $\rho_0$: at $\delta=0.1$ the added rate is 0.10, 0.23 and 0.50 at $T=0.05$, 0.1
and 0.2. At $\delta=0.2$ it is 0.17 at $T=0.1$, the one point that fits $\pi T/v_F=0.25$
poorly. These rates come from one ring and one $q$. On 40 sites ($q$ twice as large) the
error at the same $T$, $\delta$ and radius is 3 to 8 times larger: 7.1e-2 at 9 hops,
$T=0.2$ and $\delta=0.1$. The plan's "X decays at finite temperature" holds, with the length
$v_F/(\pi T)$, 4 sites at $T=0.1$. At $\delta=0.05$ and $T=0.1$ the error is still 1.3e-2
at 16 hops. The worst frequency is 0.05 to 0.2, at the continuum.

The projection does not work in a metal. At $T=0$ it gives errors of 0.8 to 1 at low
$\omega$ and 7e-2 at high $\omega$ at every radius, and diverged at 6 hops, because the
truncated $\rho_0$ is far from idempotent (it misses 2e-2 at 16 hops).

The saturated ferromagnet: 100 sites, 21 electrons, all in the majority band, U=3,
continuum from 0.495 to 0.790 at $T=0$. Without the projection the error falls
exponentially at $T=0$, at every frequency, although $\rho_0$ does not:

| radius (hops) | 2 | 4 | 6 | 8 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|---|
| $\rho_0$ dropped | 9.8e-2 | 4.6e-2 | 4.6e-2 | 2.7e-2 | 1.9e-2 | 1.9e-2 | 1.6e-2 |
| below the continuum | 3.5e-3 | 4.9e-4 | 3.0e-5 | 4.7e-7 | 6.9e-9 | 6.3e-11 | 7.1e-13 |
| in the continuum | 1.3e-2 | 5.0e-3 | 9.7e-4 | 3.3e-4 | 2.9e-5 | 5.6e-6 | 1.1e-6 |
| with the projection, below | 0.32 | 0.49 | 0.24 | 0.18 | 7.1e-2 | 8.7e-2 | 0.11 |

The minority band is empty, so the spin-flip electron has no Fermi surface. A probable
reason is that below the continuum it propagates at energies below its band, where its
propagator decays exponentially. That is not derived. The 40-site ring of the same model
(9 electrons, $q=4\pi/40$) does not show it. Without the projection its error below the
continuum is 0.22, diverges, 0.10 and 1.4e-2 at 2, 4, 6 and 8 hops at $T=0$, and at
$T=0.05$ the recursion diverged at 4 hops too. Why the two rings differ is not known.
The 100-site ring at $T=0.05$, without the projection, below the continuum:

| radius (hops) | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| $\rho_0$ dropped | 9.5e-2 | 3.9e-2 | 3.9e-2 | 1.8e-2 | 1.2e-2 | 9.1e-3 |
| below the continuum | 3.8e-3 | 4.6e-4 | 2.3e-5 | 2.7e-7 | 2.2e-9 | 1.0e-11 |
| in the continuum | 1.3e-2 | 4.9e-3 | 9.7e-4 | 3.1e-4 | 2.2e-5 | 3.1e-6 |
| largest Im | 5.5e-15 | 5.4e-2 | | | | |

So at $T=0.05$ it converges as at $T=0$. At 4 hops its spectrum has Im 5.4e-2, as on the
40-site ring, but here the response does not see it. So the complex modes are on both
rings, and what differs is their weight in this response.

**Complex frequencies.** The dense spectrum of the truncated $L$, on rings of 40 sites
(the 80-site ring is too large for it), largest $|{\rm Im}\,\omega|$:

| ring, $T$ | operator | 2 hops | 4 hops | 6 hops | 8 hops |
|---|---|---|---|---|---|
| paramagnet (18 electrons, U=2), $T=0$ | projected | 6.7e-4 | 4.2e-5 | 2.5e-15 | |
| paramagnet, $T=0$ | not projected | 4.3e-15 | 3.0e-15 | 1.9e-2 | |
| paramagnet, $T=0.1$ | not projected | 2.6e-15 | 3.4e-15 | 3.7e-15 | |
| paramagnet, $T=0.1$ | projection forced (wrong, 0.78 off untruncated) | 1.1e-15 | 1.8e-15 | 3.6e-15 | |
| saturated ferromagnet (9 electrons, U=3), $T=0$ | projected | 1.3e-15 | 5.6e-5 | 1.5e-3 | 5.7e-4 |
| saturated ferromagnet, $T=0$ | not projected | 5.0e-8 | 4.7e-2, diverges | 9.5e-2 | 2.0e-2 |
| saturated ferromagnet, $T=0.05$ | not projected | 2.9e-15 | 4.5e-2, diverges | 8.5e-2 | 1.2e-2 |

In the paramagnet the operator without the projection had complex frequencies only once
(6 hops at $T=0$), and none at $T=0.1$. In the ferromagnet it had them at 4 to 8 hops,
at $T=0$ and at $T=0.05$, with Im up to 9.5e-2, about $\delta$. The projection lowers them
to 1.5e-3 at $T=0$, but at $T>0$ it is refused, so a thermal ferromagnet keeps them: the
recursion diverged at 4 hops on the 40-site ring, and at 6 and 8 hops it went through only
because Im is below $\delta=0.1$. On the 100-site ring none of the recursions without the
projection diverged, at $T=0$ or 0.05, although Im is 5.4e-2 at 4 hops there too.

**Verdict.** Finite temperature works as the plan said, with the length $v_F/(\pi T)$,
and with `project=False`, which is the only meaningful choice at $T>0$. At low
temperature that length is long: at $T=0.05$ and $\delta=0.1$ the error at low
frequency is still 3e-3 at 16 hops. Far from the continuum the response of a metal
converges with the radius even at $T=0$. The projection, which the insulators needed,
fails in a metal. In a ferromagnet the operator without it has complex frequencies of the
order of $\delta$ at 4 to 8 hops, at $T=0$ and at $T>0$, and at $T>0$ nothing removes
them. Not tried: a partially polarized ferromagnet, a tilted state in the
radius study (the validation is tilted), 2D metals, and the cost at $T>0$ (no projection,
so it is the bare operator's 0.11 to 0.16 µs per entry).

### The cost of the projection

Measured on 29 November 2026, on the honeycomb Neel state of above (U=4), on one pinned
core while other single-core jobs ran, so the times are upper bounds and only their ratios
count. The responses are those of the tables above: $\delta=0.1$, the smallest $q$ of the
cell, the error relative to the peak of the untruncated response, below the gap meaning
$\omega$ up to three broadenings under it.

**What was slow.** The code formed $PXQ+QXP$ with four sparse products. Two of them give
$PXQ$ and $QXP$ on three radii, and only the pattern (one radius) was kept at the end.

**What was tried.**

- *Masked.* $f(X)=PX+XP-2PXP$, with $PX$ and $XP$ by scipy (two radii) and $PXP$ summed
  only on the pattern by a numba loop. The same operator, to 5e-16.
- *Kernel.* $f(X)=PX+(1-2P)XP$ in one numba loop over the rows: row $i$ of $PX$ goes into
  a work array, and for each pattern entry $(i,j)$ one sum over the ball of $j$ gives
  $((1-2P)XP)_{ij}$. No matrix on two or three radii is stored. The same operator, to
  5e-16. It costs two multiplications per orbital of the ball, per stored entry.
- *Truncated.* $PX$ cut to the pattern before the second product. Not the same operator
  (6e-2 on a random vector).
- *Once.* The projection after $L$ only, $f\circ L_0$ instead of $f\circ L_0\circ f$.
- *Twice*, $f\circ f$ on each side, and the McWeeny polish $3f^2-2f^3$ of the
  superoperator, to push $f$ nearer to a projector.

Time of one application, in µs per stored entry:

| cell, radius | 72, 4 | 200, 4 | 200, 6 | 200, 8 | 800, 4 | 800, 6 |
|---|---|---|---|---|---|---|
| stored entries | 8928 | 24800 | 51200 | 87200 | 99200 | 204800 |
| explicit products (before) | 1.7 | 2.6 | 3.5 | 3.7 | 6.2 | 10.4 |
| masked | 1.0 | 1.2 | 1.7 | 2.2 | 2.7 | 3.9 |
| kernel | 0.68 | 0.69 | 1.2 | 3.5 | 0.87 | 2.9 |
| kernel, once | 0.40 | 0.40 | 0.66 | 1.8 | 0.50 | 1.5 |
| no projection | 0.15 | 0.12 | 0.11 | 0.19 | 0.27 | 0.25 |

The explicit products grow with the three-radii ball, so they get worse as the cell grows:
from 2.6 to 6.2 µs at 4 hops between 200 and 800 sites, where the kernel stays at 0.7 to
0.9. On the 800-site cell the kernel is 7 times faster at 4 hops and 3.6 times at 6. At 8
hops on the 200-site cell three radii already cover the whole cell, the explicit products
are cheap there, and the kernel is not faster; that cell is too small to judge 8 hops. The
kernel still costs 3 to 12 times the operator without the projection at 4 to 6 hops,
since $PXP$ formed this way is $N b^2$ work for a ball of $b$ orbitals.

A whole response on the 200-site cell with the kernel, against the times of the record.
The rows of the explicit products and of no projection are from the run of 28 November,
under another load; the table per application above is the comparison within one run.

| radius (hops) | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| explicit products (s) | 102 | 185 | 287 | 391 | 520 |
| kernel (s) | 36 | 73 | 139 | 220 | 439 |
| no projection (s) | 5 | 7 | 10 | 13 | 16 |
| below the gap, kernel | 0.37 | 6.5e-2 | 4.4e-2 | 3.5e-3 | 4.6e-3 |

So a whole response is 2 to 3 times faster at 4 to 7 hops on this cell, and 1.2 times at
8, where three radii cover the cell. On a larger cell the gain is the one per application
on 800 sites. The errors are those of the record to the digits shown, as they must be for
the same operator. The untruncated reference does not need the projection: with an exact $\rho_0$
the drive stays in the particle-hole space, and on the 72-site cell the two references
agree to 3e-15. Without it the reference took 30 s on the 200-site cell, against 1213 s.

**The approximate variants are not better.** On the 72-site cell (gap 2.69, below the gap
means $\omega<2.38$), with the largest $|\mathrm{Im}\,\omega|$ of the dense spectrum at 2
and 3 hops (a blank is not measured):

| radius | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| kernel (exact $f\circ L_0\circ f$), below the gap | 1.0 | 0.35 | 0.51 | 4.6e-3 |
| Im | 1.2e-2 | 2.2e-3 | 5.5e-3 (record) | |
| truncated, below the gap | 0.98 | 0.19 | 0.44 | 1.4e-2 |
| Im | 4.2e-2 | 1.4e-2 | | |
| once, below the gap | 1.0 | 0.40 | 0.36 | 8.1e-3 |
| Im | 2.2e-2 | 1.5e-2 | | |
| truncated and once, below the gap | 0.98 | 0.27 | 0.31 | 4.2e-3 |
| Im | 3.9e-2 | 1.3e-2 | | |
| no projection, below the gap | 0.99 | diverges | 5.6e-2 | 0.17 |
| Im | 5e-15 | 0.13 | | |
| twice, below the gap | diverges | 0.25 | | |
| Im | 2.8e-2 | 4.9e-3 | | |
| McWeeny polish, below the gap | 1.1 | 0.43 | | |
| Im | 9.6e-3 | 1.6e-3 | | |

The 72-site cell is too small for the error below the gap to be smooth in the radius (8
hops would hold the whole cell), so the ranking of the errors means little below 5 hops.
The imaginary parts are clearer: every approximation raises the largest Im by 2 to 7
times, at the radii where the exact projection already has too much. Applying the
projection once halves the cost and raises Im by 2 to 7 times. Applying it twice on each
side makes Im worse too (2.8e-2 and 4.9e-3). The McWeeny polish $3f^2-2f^3$ is the only
one that lowers Im, by 20 to 30 percent (9.6e-3 and 1.6e-3), at three times the cost of
the projection, and the error below the gap does not improve. So the exact projection
stays, now as the kernel, and no keyword was added.

**A cheap probe of Im does not work.** The largest $\|T_n(L/s)b\|/\|b\|$ over 4000
Chebyshev steps from the spin drive was 1.0 to 1.9 for every projected variant, also for
the ones with Im 1.3e-2 to 4.2e-2, and $10^{29}$ without the projection at 3 hops (Im
0.13). Presumably the drive has little weight on the complex modes. Either way, a bounded
recursion does not prove a real spectrum. Im on the 200-site cell is still not measured; it needs a dense eig of
36800 to 51200 entries, or a shift-and-invert Arnoldi.

**Still open.** The kernel is serial; its rows are independent, so a numba `prange` over
rows with a work array per thread is the obvious next step. A projection whose cost does
not grow as $b^2$ per row would need a structure that the truncation keeps by itself, for
example writing the truncated operator as $L=JK$ with $J$ the commutator with $\rho_0$ and
$K$ Hermitian, which would also give a real spectrum whenever $K$ is positive. Not tried.

## 3. Kondo and spinon mean fields on the sparse KPM engine

**Idea.** The Read-Newns mean field of the Kondo lattice is a quadratic Hamiltonian with
one hybridization $V_j$ and one Lagrange multiplier $\lambda_j$ per moment. Its
self-consistency reads only local elements of the density matrix,
$\langle c^\dagger_j f_j\rangle$ and $\langle f^\dagger_j f_j\rangle$, which is what the
truncated recursion returns.

**What exists.** The Kondo loop calls `h0.get_dense()` (`scftk/kondolattice.py:329`), and
[`kondo_tunneling.md`](kondo_tunneling.md) and [`spinon_response.md`](spinon_response.md)
quote their costs at about 200 sites. `spinon.py` is partly sparse.

**Regime.** Kondo holes, moiré heavy-fermion bilayers and Kondo quasicrystals at $10^4$ to
$10^5$ sites, with the cotunneling spectra already built on top.

**Most likely killers.**

- The hybridization gap is small, so the number of moments and the radius of the light
  cone grow as $W/T_K$.
- One constraint per moment. Whether the sparse engine takes it was not verified: a grep
  for constraints in `scftk/sparsemeanfield.py` found nothing.

**Deciding measurement.** One KPM evaluation of the density matrix on the converged dense
mean field of a 200-site Kondo cell: the error of $V_j$ and of the f occupation against
the number of moments and `kpm_radius`.

**Novelty.** A new regime, not a new method. One search found no real-space KPM Kondo
lattice. The tensor-network KPM mean field (arXiv:2512.18397 and the billion-site
self-consistent method of the same line) already reaches far larger ground states on
simpler models, so what this adds is the heavy-fermion decoupling and its spectra.

## Left out, and why

- **QTCI pairings.** Measured to lose on disordered supercells, in wall time in 3D and
  against AAA for lead self-energies ([`qtci_dos_green.md`](qtci_dos_green.md),
  [`qtci_optical_response.md`](qtci_optical_response.md)). The quantics BSE wins only for
  a narrow band window on a fine mesh ([`bse_excitons.md`](bse_excitons.md)).
- **Embedding with a mean field.** Already built (`examples/2d/embedding_scf`,
  `tests/embedding/test_embedding_mean_field.py`).
- **Ultracell with response.** It is stage 4 of
  [`ultra_long_range.md`](ultra_long_range.md).
- **The Chebyshev propagator.** Already surveyed in
  [`sparse_kpm_mean_field.md`](sparse_kpm_mean_field.md).
- **Collective modes bound to a defect, through the embedding.** Not checked. Nothing in
  `chitk` or `bsetk` uses the embedding today.

## Sources

Found by web search on 28 November 2026 and read only as search excerpts.

- Low-storage filter diagonalization: https://www.osti.gov/biblio/495857
- Green's functions from the Chebyshev expansion: https://arxiv.org/abs/1310.2724
- Hybrid kernel polynomial method: https://arxiv.org/abs/1909.09649
- KPM for linear spin-wave theory: https://arxiv.org/abs/2312.08349
- turboMagnon: https://arxiv.org/abs/2203.01120
- Magnons from TDDFPT with Hubbard functionals: https://arxiv.org/abs/2409.19504
- Linear-scaling time-dependent SCF equations: https://arxiv.org/abs/1001.2586
- Linear-scaling TDDFT in linear response: https://arxiv.org/abs/1303.0259
- Real-space TDHF of quasiperiodic 1D moiré systems: https://arxiv.org/abs/2510.04132
- Tensor networks for spectroscopy of super-moiré systems: https://arxiv.org/abs/2512.18397
