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
residual still vanishes at every radius. That case is observed, not derived. With the projection the residual follows the error of $\rho_0$ (1.3e-3, 2.8e-4,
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

**Not done.** No `Hamiltonian` method, no user guide section, no example. Not tried: finite
temperature (the projection needs an idempotent $\rho_0$, so at $T>0$ only `project=False`
makes sense), metals, Nambu Hamiltonians (refused), the charge and exciton responses (the
engine takes any one-body $A$ and $B$, but only the spin response was measured), a
non-collinear state, and a system with more than 200 sites in 2D.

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
